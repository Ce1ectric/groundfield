r"""The LV network layout builder (front-end of :mod:`groundfield.generators.layout`).

Where :class:`~groundfield.generators.tn_network.TnNetworkGenerator`
generates *stochastic* reference networks from population parameters,
the layout builder composes a *single* deterministic network in the order
an engineer draws it on a plan:

1. ingest building footprints (:mod:`groundfield.geo.osm` or any other
   :class:`~groundfield.geo.footprint.BuildingFootprint` source); they are
   house positions and hard obstacles for the PEN router at once;
2. place the substation and, optionally, cable cabinets;
3. lay PEN cables (:meth:`add_pen_cable`, Manhattan A\* around the
   footprints) and tap every house to the nearest cable
   (:meth:`connect_buildings`, :meth:`connect_all_buildings`);
4. optionally add the measurement set-up (auxiliary electrode and voltage
   probe);
5. export: :meth:`plan` returns the
   :class:`~groundfield.generators.plan.NetworkPlan`, :meth:`to_world`
   materialises it through the shared materialiser
   (:func:`~groundfield.generators.materialise.materialise_plan`).

The layout itself is a Pydantic snapshot (JSON-serialisable). The
routing, measurement, penetration-mask and plotting methods live in the
sibling modules of this package.
"""

from __future__ import annotations

import math
from collections.abc import Collection
from typing import ClassVar, Optional, cast

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from groundfield.generators._compat import (
    PickleUpgrade,
    rename_input_keys,
    take_renamed_kwargs,
    warn_renamed,
)
from groundfield.generators.electrode_specs import (
    FoundationElectrodeSpec,
    RingElectrodeSpec,
    RodElectrodeSpec,
    rod_circle,
)
from groundfield.generators.grounding import FoundationOutline, GroundingSystemSpec
from groundfield.generators.layout.measurement import (
    AuxiliaryElectrodePlacement,
    VoltageProbePlacement,
    _MeasurementMixin,
)
from groundfield.generators.layout.penetration import _PenetrationMixin
from groundfield.generators.layout.plot import _PlotMixin
from groundfield.generators.layout.routing import (
    BuildingConnection,
    PenCable,
    _RoutingMixin,
)
from groundfield.generators._contact import (
    FoundationWire,
    Outline,
    closest_pair,
    inside_outlines,
    join,
    nearest_point,
    segment_enters,
)
from groundfield.generators._pen_routing import min_section_length
from groundfield.generators.materialise import _site_geometry, materialise_plan
from groundfield.generators.plan import (
    ConductorParameters,
    NetworkPlan,
    PlannedBranch,
    PlannedContact,
    PlannedJunction,
    PlannedMeasurement,
    PlannedSite,
    PlannedSource,
)
from groundfield.geo.footprint import BuildingFootprint
from groundfield.geo.projection import Projector
from groundfield.soil.models import HomogeneousSoil, SoilModel
from groundfield.world import World

__all__ = [
    "CabinetPlacement",
    "LvNetworkLayout",
]


# ---------------------------------------------------------------------
# Default grounding factories (kept in sync with the TnNetwork
# generator defaults so the two pipelines compose with each other).
# ---------------------------------------------------------------------


def _default_substation_grounding() -> GroundingSystemSpec:
    """Ring (4 m) + 4 driven rods on a 2 m inner circle."""
    return GroundingSystemSpec(
        electrodes=[
            RingElectrodeSpec(radius_m=4.0, depth_m=0.6),
            *rod_circle(n=4, radius_m=2.0, length_m=2.5),
        ],
    )


def _default_cabinet_grounding() -> GroundingSystemSpec:
    """Single 1.5 m driven rod."""
    return GroundingSystemSpec(
        electrodes=[RodElectrodeSpec(length_m=1.5, depth_m=0.0)],
    )


def _default_house_grounding() -> GroundingSystemSpec:
    """10 m foundation electrode with a 2 x 2 mesh."""
    return GroundingSystemSpec(
        electrodes=[
            FoundationElectrodeSpec(
                size_m=10.0,
                depth_m=0.8,
                n_x=2,
                n_y=2,
            ),
        ],
    )


# ---------------------------------------------------------------------
# Snapshot data classes
# ---------------------------------------------------------------------


class CabinetPlacement(PickleUpgrade, BaseModel):
    """One user-placed cable cabinet (German *KVS*).

    Attributes
    ----------
    name
        Cabinet name; also the name of its grounding site.
    position_xy
        Cabinet position ``(x, y)`` in m.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    position_xy: tuple[float, float]


class KvsPlacement(CabinetPlacement):
    """Deprecated alias of :class:`CabinetPlacement`."""

    _unpickle_as: ClassVar[type] = CabinetPlacement

    def model_post_init(self, context: object, /) -> None:
        warn_renamed("KvsPlacement", "CabinetPlacement", stacklevel=5)
        super().model_post_init(context)


# ---------------------------------------------------------------------
# Layout builder
# ---------------------------------------------------------------------


class LvNetworkLayout(
    _RoutingMixin,
    _MeasurementMixin,
    _PenetrationMixin,
    _PlotMixin,
    PickleUpgrade,
    BaseModel,
):
    r"""Imperative LV network layout builder.

    The builder is constructed empty (no buildings, no substation,
    no cables) and filled up by calling its methods in the order
    a planner would naturally take. Every state-changing method
    returns the new object (or its key) so the calls can be
    chained or stored:

    >>> layout = LvNetworkLayout.from_footprints(footprints,
    ...                                         substation_xy=(0, 0))
    >>> cabinet_1 = layout.add_cabinet((120, 0))
    >>> cable = layout.add_pen_cable(start="substation",
    ...                              end_xy=(250, 0))
    >>> layout.connect_buildings()
    >>> ax = layout.plot()

    Attributes
    ----------
    footprints
        Building footprints (already projected into the local
        ENU frame). Their axis-aligned bounding rectangles serve
        both as house positions *and* as PEN-routing obstacles.
    substation_xy
        Substation centre in metres.
    substation_name
        Substation anchor id used everywhere else (default
        ``"substation"``).
    cabinet_placements
        Optional pre-populated cabinet list. Most callers leave this
        empty and use :meth:`add_cabinet`.
    pen_cables
        Optional pre-populated PEN cables. Most callers leave
        this empty and use :meth:`add_pen_cable` /
        :meth:`add_pen_trunk`.
    connections
        Optional pre-populated building connections. Most callers
        leave this empty and use :meth:`connect_buildings`.
    obstacle_clearance_m
        Inflation applied to every footprint AABB before routing.
        Defaults to 1 m so cables keep a small visible distance
        from the foundation walls.
    """

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=False)

    footprints: list[BuildingFootprint]
    substation_xy: tuple[float, float]
    substation_name: str = "substation"
    cabinet_placements: list[CabinetPlacement] = Field(default_factory=list)
    pen_cables: list[PenCable] = Field(default_factory=list)
    connections: list[BuildingConnection] = Field(default_factory=list)
    auxiliary_electrode: Optional[AuxiliaryElectrodePlacement] = Field(
        default=None,
        description=(
            "Optional auxiliary current electrode (Hilfserder) used "
            "for the simulated fall-of-potential measurement. Set "
            "via :meth:`add_auxiliary_electrode`; when present, "
            ":meth:`to_world` wires the substation-side current "
            "source to return through this electrode instead of the "
            "remote-earth boundary."
        ),
    )
    voltage_probe: Optional[VoltageProbePlacement] = Field(
        default=None,
        description=(
            "Optional voltage probe (Spannungssonde) used as the "
            "ground-potential reference in the simulated measurement. "
            "Configured via :meth:`add_voltage_probe`; consumed by "
            ":meth:`measured_grounding_impedance` to compute "
            ":math:`Z_\\text{meas} = (\\varphi_\\text{sub} - "
            "\\varphi_\\text{probe}) / I_\\text{src}`. The probe is a "
            "pure sampling point (no electrode in the world) so the "
            "ideal-voltmeter assumption is preserved."
        ),
    )
    obstacle_clearance_m: float = Field(default=1.0, ge=0.0)
    frame_origin_lat_lon: Optional[tuple[float, float]] = Field(
        default=None,
        description=(
            "WGS84 origin (lat, lon) of the local ENU projection frame "
            "that the footprints and the substation are expressed in. "
            "Set automatically by :meth:`from_osm`; pass it explicitly "
            "when constructing the layout from already-projected data "
            "if you want to add cabinets or PEN endpoints via lat/lon later."
        ),
    )

    _field_renames: ClassVar[dict[str, str]] = {"kvs_placements": "cabinet_placements"}

    @model_validator(mode="before")
    @classmethod
    def _renamed_fields(cls, data: object) -> object:
        return rename_input_keys(data, cls._field_renames, "LvNetworkLayout")

    @property
    def kvs_placements(self) -> list[CabinetPlacement]:
        """Deprecated alias of :attr:`cabinet_placements`."""
        warn_renamed(
            "LvNetworkLayout.kvs_placements", "LvNetworkLayout.cabinet_placements"
        )
        return self.cabinet_placements

    @classmethod
    def from_footprints(
        cls,
        footprints: list[BuildingFootprint],
        *,
        substation_xy: tuple[float, float],
        substation_name: str = "substation",
        obstacle_clearance_m: float = 1.0,
        frame_origin_lat_lon: Optional[tuple[float, float]] = None,
    ) -> "LvNetworkLayout":
        """Build an empty layout from a list of footprints.

        ``frame_origin_lat_lon`` is optional; pass it when the
        footprints were projected by an external pipeline and you
        still want to add cabinets / PEN endpoints by lat / lon later.
        """
        return cls(
            footprints=list(footprints),
            substation_xy=substation_xy,
            substation_name=substation_name,
            obstacle_clearance_m=obstacle_clearance_m,
            frame_origin_lat_lon=frame_origin_lat_lon,
        )

    @classmethod
    def from_osm(
        cls,
        *,
        center_lat_deg: float,
        center_lon_deg: float,
        radius_m: float,
        substation_lat_lon: Optional[tuple[float, float]] = None,
        substation_xy: Optional[tuple[float, float]] = None,
        cabinet_lat_lons: Optional[list[tuple[float, float]]] = None,
        cabinet_xys: Optional[list[tuple[float, float]]] = None,
        substation_name: str = "substation",
        obstacle_clearance_m: float = 1.0,
        min_area_m2: float = 16.0,
        cache_dir=None,
        force_refresh: bool = False,
        endpoint: Optional[str] = None,
        timeout_s: Optional[int] = None,
        max_retries: int = 1,
        exclude_building_tags: Optional[Collection[str]] = None,
        **deprecated: object,
    ) -> "LvNetworkLayout":
        """One-shot constructor: query OSM and pre-place anchors.

        Parameters
        ----------
        center_lat_deg, center_lon_deg
            Centre of the buildings-in-radius Overpass query. Also
            the WGS84 origin of the local ENU frame
            :attr:`frame_origin_lat_lon` so subsequent
            ``position_lat_lon`` arguments stay consistent.
        radius_m
            Search radius in metres.
        substation_lat_lon
            Optional substation location as WGS84 ``(lat, lon)``.
            Mutually exclusive with ``substation_xy``. When both
            are omitted the substation defaults to the local
            origin ``(0, 0)``.
        substation_xy
            Substation location in already-projected metres.
            Mutually exclusive with ``substation_lat_lon``.
        cabinet_lat_lons
            Optional list of cabinet locations in WGS84 ``(lat, lon)``.
            Each entry is projected and appended to
            :attr:`cabinet_placements`. Names are auto-generated.
        cabinet_xys
            Optional list of cabinet locations in already-projected
            metres. Mutually exclusive with ``cabinet_lat_lons``.
        substation_name
            Anchor id for the substation. Default ``"substation"``.
        obstacle_clearance_m, min_area_m2
            Forwarded to the layout / OSM query respectively.
        cache_dir, force_refresh, endpoint, timeout_s, max_retries
            Forwarded to :func:`groundfield.geo.osm.query_and_project`.
        exclude_building_tags
            ``building=*`` values to drop, e.g.
            :data:`groundfield.geo.osm.NON_SERVICE_BUILDING_TAGS`
            (garages, sheds, carports, ...). ``None`` (default) keeps
            every element with a ``building`` tag.

        Returns
        -------
        LvNetworkLayout
            Layout with footprints loaded, projector seeded, and
            substation / cabinets pre-placed. Routing and connections
            are still up to the caller.

        Examples
        --------
        Build the layout for Mulmke (Heudeber / Nordharz) in a
        300 m radius around the village centre, with the
        substation at a chosen lat / lon and two cabinets along the
        main road:

        >>> layout = LvNetworkLayout.from_osm(
        ...     center_lat_deg=51.9136, center_lon_deg=10.8432,
        ...     radius_m=300.0,
        ...     substation_lat_lon=(51.9138, 10.8418),
        ...     cabinet_lat_lons=[
        ...         (51.9133, 10.8445),
        ...         (51.9140, 10.8460),
        ...     ],
        ... )
        """
        from groundfield.geo.osm import query_and_project

        renamed = take_renamed_kwargs(
            "LvNetworkLayout.from_osm",
            deprecated,
            {"kvs_lat_lons": "cabinet_lat_lons", "kvs_xys": "cabinet_xys"},
        )
        cabinet_lat_lons = renamed.get("cabinet_lat_lons", cabinet_lat_lons)
        cabinet_xys = renamed.get("cabinet_xys", cabinet_xys)
        if substation_lat_lon is not None and substation_xy is not None:
            raise ValueError(
                "LvNetworkLayout.from_osm: substation_lat_lon and "
                "substation_xy are mutually exclusive."
            )
        if cabinet_lat_lons is not None and cabinet_xys is not None:
            raise ValueError(
                "LvNetworkLayout.from_osm: cabinet_lat_lons and cabinet_xys "
                "are mutually exclusive."
            )

        query_kwargs: dict = {
            "min_area_m2": min_area_m2,
            "force_refresh": force_refresh,
            "max_retries": max_retries,
        }
        if exclude_building_tags is not None:
            query_kwargs["exclude_building_tags"] = exclude_building_tags
        if cache_dir is not None:
            query_kwargs["cache_dir"] = cache_dir
        if endpoint is not None:
            query_kwargs["endpoint"] = endpoint
        if timeout_s is not None:
            query_kwargs["timeout_s"] = timeout_s

        footprints, projector = query_and_project(
            lat0_deg=center_lat_deg,
            lon0_deg=center_lon_deg,
            radius_m=radius_m,
            **query_kwargs,
        )

        if substation_lat_lon is not None:
            sub_xy = projector.to_xy_m(*substation_lat_lon)
        elif substation_xy is not None:
            # ``tuple`` of a pair is a pair (mypy loses the length).
            sub_xy = cast(tuple[float, float], tuple(substation_xy))
        else:
            sub_xy = (0.0, 0.0)

        layout = cls(
            footprints=footprints,
            substation_xy=sub_xy,
            substation_name=substation_name,
            obstacle_clearance_m=obstacle_clearance_m,
            frame_origin_lat_lon=(center_lat_deg, center_lon_deg),
        )

        if cabinet_lat_lons:
            for lat, lon in cabinet_lat_lons:
                layout.add_cabinet(position_lat_lon=(lat, lon))
        elif cabinet_xys:
            for xy in cabinet_xys:
                layout.add_cabinet(position_xy=xy)

        return layout

    @property
    def projector(self) -> Optional[Projector]:
        """Lazy :class:`Projector` for the layout's ENU frame.

        Returns ``None`` when :attr:`frame_origin_lat_lon` is not
        set (the layout is in an anonymous local frame). The
        projector is reconstructed on every access; pyproj caches
        the underlying CRS objects so this stays cheap.
        """
        if self.frame_origin_lat_lon is None:
            return None
        lat, lon = self.frame_origin_lat_lon
        return Projector(lat0_deg=lat, lon0_deg=lon)

    def lat_lon_to_xy(
        self,
        lat_deg: float,
        lon_deg: float,
    ) -> tuple[float, float]:
        """Project a WGS84 ``(lat, lon)`` to the layout's local frame.

        Raises :class:`RuntimeError` when no
        :attr:`frame_origin_lat_lon` has been set (i.e. the layout
        was not built via :meth:`from_osm`).
        """
        projector = self.projector
        if projector is None:
            raise RuntimeError(
                "LvNetworkLayout.lat_lon_to_xy: layout has no "
                "frame_origin_lat_lon. Build via ``from_osm`` or "
                "pass ``frame_origin_lat_lon`` to ``from_footprints`` "
                "to enable lat / lon based placement."
            )
        return projector.to_xy_m(lat_deg, lon_deg)

    def xy_to_lat_lon(
        self,
        x_m: float,
        y_m: float,
    ) -> tuple[float, float]:
        """Inverse projection: local frame ``(x, y)`` → WGS84.

        Mirrors :meth:`lat_lon_to_xy`.
        """
        projector = self.projector
        if projector is None:
            raise RuntimeError(
                "LvNetworkLayout.xy_to_lat_lon: layout has no "
                "frame_origin_lat_lon. Build via ``from_osm`` first."
            )
        return projector.to_lat_lon(x_m, y_m)

    def add_cabinet(
        self,
        position_xy: Optional[tuple[float, float]] = None,
        *,
        position_lat_lon: Optional[tuple[float, float]] = None,
        name: Optional[str] = None,
    ) -> str:
        """Place a cable cabinet at ``position_xy`` or ``position_lat_lon``.

        Exactly one of ``position_xy`` (local ENU metres) or
        ``position_lat_lon`` (WGS84 degrees) must be set. The lat /
        lon variant projects through the layout's
        :attr:`frame_origin_lat_lon`; if no frame origin is set, a
        :class:`RuntimeError` is raised.

        Returns the assigned cabinet name (auto-generated when ``name``
        is ``None``). The returned name is what callers pass to
        :meth:`add_pen_cable` as ``start=...``.
        """
        if (position_xy is None) == (position_lat_lon is None):
            raise ValueError(
                "LvNetworkLayout.add_cabinet: exactly one of "
                "``position_xy`` and ``position_lat_lon`` must be set."
            )
        if position_lat_lon is not None:
            position_xy = self.lat_lon_to_xy(*position_lat_lon)
        if name is None:
            name = f"kvs_{len(self.cabinet_placements)}"
        if any(k.name == name for k in self.cabinet_placements):
            raise ValueError(
                f"LvNetworkLayout.add_cabinet: name {name!r} is already taken."
            )
        if name == self.substation_name:
            raise ValueError(
                f"LvNetworkLayout.add_cabinet: name {name!r} clashes with "
                "the substation name."
            )
        assert position_xy is not None
        self.cabinet_placements.append(
            CabinetPlacement(name=name, position_xy=tuple(position_xy)),
        )
        return name

    def add_kvs(
        self,
        position_xy: Optional[tuple[float, float]] = None,
        *,
        position_lat_lon: Optional[tuple[float, float]] = None,
        name: Optional[str] = None,
    ) -> str:
        """Deprecated alias of :meth:`add_cabinet`."""
        warn_renamed("LvNetworkLayout.add_kvs", "LvNetworkLayout.add_cabinet")
        return self.add_cabinet(
            position_xy, position_lat_lon=position_lat_lon, name=name
        )

    def _anchor_position(self, name: str) -> tuple[float, float]:
        if name == self.substation_name:
            return cast(tuple[float, float], tuple(self.substation_xy))
        for k in self.cabinet_placements:
            if k.name == name:
                return cast(tuple[float, float], tuple(k.position_xy))
        raise KeyError(
            f"LvNetworkLayout: anchor {name!r} is unknown. "
            f"Known anchors: [{self.substation_name!r}] + "
            f"{[k.name for k in self.cabinet_placements]!r}."
        )

    # ------------------------------------------------------------------
    # Export: network plan and world
    # ------------------------------------------------------------------

    def plan(
        self,
        *,
        name: str = "ortsnetz_layout",
        soil: Optional[SoilModel] = None,
        substation_grounding: Optional[GroundingSystemSpec] = None,
        cabinet_grounding: Optional[GroundingSystemSpec] = None,
        house_grounding: Optional[GroundingSystemSpec] = None,
        pen_wire_radius_m: float = 0.005,
        pen_segment_length_m: Optional[float] = 5.0,
        include_source: bool = True,
        source_magnitude_a: float = 1.0,
        seed: int = 0,
        foundation_mask: Optional[list[bool]] = None,
        foundation_outline: FoundationOutline = "ombr",
        **deprecated: object,
    ) -> NetworkPlan:
        """Resolve the layout into a :class:`~groundfield.generators.plan.NetworkPlan`.

        Parameters are those of :meth:`to_world`. Random draws (presence
        probabilities and distributions in the grounding specs) use
        ``numpy.random.default_rng(seed)`` in the order substation,
        cabinets, houses, auxiliary electrode. Each house's foundation
        electrodes are shaped after its footprint once its draws are made
        (see ``foundation_outline`` in :meth:`to_world`), so the outline
        does not change which optional electrodes a seed produces.

        Returns
        -------
        NetworkPlan
            The concrete network. Every PEN cable becomes a chain of
            branches between junctions at its corners and tap points;
            cable ends at the substation or a cabinet attach to that
            site.

        Raises
        ------
        ValueError
            If ``foundation_mask`` has the wrong length.
        RuntimeError
            If the substation, a cabinet or the auxiliary electrode
            grounding produces zero electrodes.
        """
        renamed = take_renamed_kwargs(
            "LvNetworkLayout.plan",
            deprecated,
            {
                "kvs_grounding": "cabinet_grounding",
                "source_magnitude_A": "source_magnitude_a",
            },
        )
        cabinet_grounding = renamed.get("cabinet_grounding", cabinet_grounding)
        source_magnitude_a = renamed.get("source_magnitude_a", source_magnitude_a)
        if foundation_mask is not None and len(foundation_mask) != len(
            self.footprints,
        ):
            raise ValueError(
                "LvNetworkLayout.to_world: foundation_mask length "
                f"{len(foundation_mask)} does not match footprints "
                f"count {len(self.footprints)}."
            )
        rng = np.random.default_rng(seed)

        # 1. Substation grounding.
        substation_spec = substation_grounding or _default_substation_grounding()
        substation = substation_spec.plan_site(
            self.substation_name,
            role="substation",
            position_xy=self.substation_xy,
            rng=rng,
        )
        if substation.anchor is None:
            raise RuntimeError(
                "LvNetworkLayout.to_world: substation grounding "
                "produced zero electrodes."
            )
        sites: list[PlannedSite] = [substation]

        # 2. Cable-cabinet groundings.
        cabinet_spec = cabinet_grounding or _default_cabinet_grounding()
        for k in self.cabinet_placements:
            cabinet = cabinet_spec.plan_site(
                k.name, role="cabinet", position_xy=k.position_xy, rng=rng
            )
            if cabinet.anchor is None:
                raise RuntimeError(
                    "LvNetworkLayout.to_world: cabinet "
                    f"{k.name!r} grounding produced zero electrodes."
                )
            sites.append(cabinet)

        # 3. House groundings, shaped after the footprint
        #    (``GroundingSystemSpec.with_footprint``). Houses outside
        #    ``foundation_mask`` stay in the layout (plots) but not in the
        #    network.
        house_spec = house_grounding or _default_house_grounding()
        houses: dict[int, PlannedSite] = {}
        for i, fp in enumerate(self.footprints):
            if foundation_mask is not None and not foundation_mask[i]:
                continue
            centroid = fp.centroid_xy_m()
            house = house_spec.plan_site(
                f"house_{i:03d}",
                role="building",
                position_xy=centroid,
                rng=rng,
                footprint=fp,
                outline=foundation_outline,
            )
            sites.append(house)
            houses[i] = house

        # 4. Auxiliary current electrode, if configured.
        measurement: Optional[PlannedMeasurement] = None
        if self.auxiliary_electrode is not None:
            aux = self.auxiliary_electrode
            aux_site = aux.grounding.plan_site(
                aux.name, role="auxiliary", position_xy=aux.position_xy, rng=rng
            )
            if aux_site.anchor is None:
                raise RuntimeError(
                    "LvNetworkLayout.to_world: auxiliary electrode "
                    "grounding produced zero electrodes "
                    f"({aux.name!r}). Increase presence_prob."
                )
            measurement = PlannedMeasurement(auxiliary=aux_site)

        # 5. PEN cables: a junction at every interior corner and tap
        #    point, one branch between consecutive nodes. Nodes closer
        #    than the shortest cable section are merged (a tap a few
        #    millimetres from a corner or from another tap left a section
        #    the Conductor model refuses, audit A3SG-01). A cable or drop
        #    ends at the point of a site's horizontal electrodes nearest to
        #    it (user decisions Q41, Q43): a house with a foundation, ring
        #    or strip is tapped at the closest pair between its cable and
        #    their wires. Corners inside a site's foundation are part of the
        #    site (audit R6A-01), and a cable that passes through the
        #    foundation of the substation or a cabinet is joined to it there
        #    (audits W1B-03, W1B-04).
        conductor = ConductorParameters(
            conductor_type="pen",
            wire_radius_m=pen_wire_radius_m,
            cross_section="from_radius",
            coupling_to_soil="isolated",
            segment_length_m=pen_segment_length_m,
        )
        min_length = min_section_length(conductor)
        geometry = {site.name: _site_geometry(site) for site in sites}
        anchor_points = {
            site.name: geometry[site.name][0]
            for site in sites
            if site.role in ("substation", "cabinet")
        }
        wires = {name: g.wires for name, g in geometry.items() if g.wires}
        outlines = {name: g.outlines for name, g in geometry.items() if g.outlines}
        meet = _Meeting({name: g.point for name, g in geometry.items()}, wires)
        built = {
            cable.name: self._built_segments(
                cable, wires, outlines, passing=list(anchor_points)
            )
            for cable in self.pen_cables
        }
        taps = self._service_taps(houses, wires, min_length, built)
        junctions: list[PlannedJunction] = []
        branches: list[PlannedBranch] = []
        cable_nodes: dict[str, list[tuple[str, tuple[float, float]]]] = {}
        for cable in self.pen_cables:
            nodes = self._merge_close_nodes(
                cable.name,
                self._cable_nodes(
                    cable,
                    junctions,
                    taps,
                    built[cable.name].merged,
                    built[cable.name].passages,
                ),
                junctions,
                anchor_points,
                min_length,
                meet,
            )
            cable_nodes[cable.name] = nodes
            meet.junctions(junctions)
            for j, ((a0, p0), (a1, p1)) in enumerate(
                zip(nodes[:-1], nodes[1:], strict=True)
            ):
                if a0 == a1:
                    continue
                c0, c1 = meet.contacts(a0, p0, a1, p1)
                branches.append(
                    PlannedBranch(
                        name=f"{cable.name}_seg_{j}",
                        role="pen",
                        start=a0,
                        end=a1,
                        conductor=conductor,
                        cable=cable.name,
                        start_contact=c0,
                        end_contact=c1,
                    )
                )

        # 6. Service drops: tap node on the cable -> house (its foundation
        #    point nearest to the tap node, user decision Q41).
        for c in self.connections:
            served = houses.get(c.house_idx)
            if served is None or served.anchor is None:
                continue
            tap = self._tap_anchor_for(c, cable_nodes, taps.get(c.house_idx))
            if tap is None:
                continue
            tap_xy = dict(cable_nodes[c.cable_name])[tap]
            # A tap at the substation or a cabinet with a foundation leaves
            # it at its point nearest to the house (two foundations: their
            # closest pair).
            start_contact, end_contact = meet.contacts(tap, tap_xy, served.name, None)
            branches.append(
                PlannedBranch(
                    name=f"service_{c.house_idx:03d}",
                    role="service_drop",
                    start=tap,
                    end=served.name,
                    conductor=conductor,
                    cable=c.cable_name,
                    start_contact=start_contact,
                    end_contact=end_contact,
                )
            )

        # 7. Sources. With an auxiliary electrode the source takes its
        #    current back there (``Source.return_to``, honoured by the
        #    solver since 2026.11, finding 10.16).
        sources: list[PlannedSource] = []
        if include_source:
            sources.append(
                PlannedSource(
                    attached_to=substation.name,
                    return_to=None
                    if measurement is None
                    else measurement.auxiliary.name,
                    magnitude=source_magnitude_a,
                )
            )

        return NetworkPlan(
            name=name,
            soil=soil or HomogeneousSoil(rho=100.0),
            sites=sites,
            junctions=junctions,
            branches=branches,
            measurement=measurement,
            sources=sources,
        )

    def to_world(
        self,
        *,
        name: str = "ortsnetz_layout",
        soil: Optional[SoilModel] = None,
        substation_grounding: Optional[GroundingSystemSpec] = None,
        cabinet_grounding: Optional[GroundingSystemSpec] = None,
        house_grounding: Optional[GroundingSystemSpec] = None,
        pen_wire_radius_m: float = 0.005,
        pen_segment_length_m: Optional[float] = 5.0,
        include_source: bool = True,
        source_magnitude_a: float = 1.0,
        seed: int = 0,
        foundation_mask: Optional[list[bool]] = None,
        foundation_outline: FoundationOutline = "ombr",
        **deprecated: object,
    ) -> World:
        """Materialise the layout into a :class:`groundfield.World`.

        Equivalent to ``materialise_plan(self.plan(...))``. Each
        :class:`PenCable` becomes a chain of straight conductors between
        junctions at its corners and tap points, so the cable follows its
        Manhattan polyline; each :class:`BuildingConnection` becomes one
        conductor from the tap junction to the house foundation. A
        conductor routed to a site with a horizontal earth electrode (a
        foundation, since user decision Q43 also a circular ring or a
        strip) ends at the point of that electrode nearest to it (user
        decision Q41): such a house is tapped at the closest pair in plan of
        its cable and its horizontal wires (not at the tap point of its
        :class:`BuildingConnection`, the cable point nearest to the
        centroid), and its drop ends there, at the wire's depth, attached to
        that wire; a cable leaves a substation or a cabinet with horizontal
        electrodes (the default substation ring) at their point nearest to
        the cable's next node. Taps lie on the layout polyline where the
        cable is built: the leading run of its waypoints inside the start
        site's closed electrodes (a rectangle, a building outline, a circle)
        and the trailing run inside the end site's are part of those sites
        (audit R6A-01: a router corner inside a small cabinet ring was a
        node that houses tapped), and the segment that leaves (reaches) the
        site is clipped at the projection onto it of the site's point
        nearest to its far waypoint; a cable that passes through the closed
        electrodes of the substation or a cabinet elsewhere — another
        cabinet, or its own start or end site again — is clipped there the
        same way and joined to that site where it enters and where it
        leaves it (audits W1B-03, W1B-04). So no tap and no corner lies
        inside the foundation of the substation or a cabinet, and a rotated,
        polygon or offset site foundation leaves the taps of the houses on
        the cable (audits R4A-03, R5A-02); a tap at a clip point, or at the
        site's waypoint, is the site itself. A site with rods only keeps the
        connection point of its anchor.

        Parameters
        ----------
        name
            World name.
        soil
            Soil model; default homogeneous 100 Ω·m.
        substation_grounding, cabinet_grounding, house_grounding
            Grounding specs of the substation, every cabinet and every
            house (defaults: ring + 4 rods, one 1.5 m rod, 2 × 2
            foundation mesh shaped after the footprint).
        pen_wire_radius_m
            PEN wire radius in m.
        pen_segment_length_m
            Discretisation length in m of the PEN conductors (``None``:
            lumped).
        include_source
            Add the current source at the substation. With an
            auxiliary electrode it is a two-terminal source that
            returns its current through that electrode
            (``Source.return_to``; up to 0.15.0 a second, 180° source on
            the auxiliary electrode stood in for it).
        source_magnitude_a
            Source current in A.
        seed
            Seed of the random draws in the grounding specs.
        foundation_mask
            Optional per-house bool list. Only houses with ``True``
            receive a foundation electrode (and a service drop); the
            others stay in the layout for plotting. Combine with
            :meth:`foundation_mask` for a reproducible penetration sweep.
        foundation_outline
            How each footprint shapes the foundation electrodes of
            ``house_grounding`` (see
            :meth:`GroundingSystemSpec.with_footprint
            <groundfield.generators.grounding.GroundingSystemSpec.with_footprint>`):
            ``"ombr"`` (default) — the oriented minimum bounding
            rectangle of the footprint (size, orientation and centre),
            the same rule as the OSM placement of
            :class:`~groundfield.generators.tn_network.TnNetworkGenerator`;
            ``"polygon"`` — the real outline as a closed ring
            (``style="ring"`` foundations only; DIN 18014); ``"spec"`` —
            the spec geometry at the footprint centroid (every house got
            the same foundation before 2026.11).

        Returns
        -------
        World
            The materialised network.
        """
        renamed = take_renamed_kwargs(
            "LvNetworkLayout.to_world",
            deprecated,
            {
                "kvs_grounding": "cabinet_grounding",
                "source_magnitude_A": "source_magnitude_a",
            },
        )
        cabinet_grounding = renamed.get("cabinet_grounding", cabinet_grounding)
        source_magnitude_a = renamed.get("source_magnitude_a", source_magnitude_a)
        return materialise_plan(
            self.plan(
                name=name,
                soil=soil,
                substation_grounding=substation_grounding,
                cabinet_grounding=cabinet_grounding,
                house_grounding=house_grounding,
                pen_wire_radius_m=pen_wire_radius_m,
                pen_segment_length_m=pen_segment_length_m,
                include_source=include_source,
                source_magnitude_a=source_magnitude_a,
                seed=seed,
                foundation_mask=foundation_mask,
                foundation_outline=foundation_outline,
            )
        )

    # ------------------------------------------------------------------
    # Cable decomposition (plan helpers)
    # ------------------------------------------------------------------

    def _service_taps(
        self,
        houses: dict[int, PlannedSite],
        wires: dict[str, list[FoundationWire]],
        min_length: float = 0.0,
        built: Optional[dict[str, "_BuiltCable"]] = None,
    ) -> dict[int, tuple[float, float]]:
        """Tap point of every connection on its cable (user decisions Q41, Q43).

        A house with horizontal earth electrodes (a foundation, a ring, a
        strip) is tapped at the closest pair in plan between its cable and
        their wires; any other house at the tap point of its
        :class:`BuildingConnection` (the cable point nearest to the footprint
        centroid). Taps lie on the waypoint line, where the cable's junctions
        are, and only where the cable is built (:meth:`_built_segments`):
        where it starts or ends at a site with horizontal electrodes, the
        leading (trailing) run of waypoints inside the site's closed
        electrodes is merged into the site (audits R6A-01, W1B-04), and
        where it passes the closed electrodes of the substation or a cabinet
        the part inside is the site's (audit W1B-03); the segment that leaves
        or reaches a site is clipped at the projection onto it of the site's
        point nearest to the segment's far waypoint, so no tap lies inside a
        site foundation (audit R4A-03) and a rotated, polygon or offset site
        foundation still lets the houses tap the cable (audit R5A-02). A tap
        that the pair (or the connection) puts where the cable is not built
        moves to the nearest built point; a tap closer than ``min_length``
        (m) to a clip point is the site itself (or the segment's far
        waypoint, when the clip lies there).
        """
        cables = {cable.name: cable for cable in self.pen_cables}
        if built is None:
            built = {
                name: self._built_segments(c, wires, {}) for name, c in cables.items()
            }
        out: dict[int, tuple[float, float]] = {}
        for c in self.connections:
            house = houses.get(c.house_idx)
            cable = cables.get(c.cable_name)
            foundation = wires.get(house.name) if house is not None else None
            if cable is None or not cable.segments():
                out[c.house_idx] = (float(c.tap_point_xy[0]), float(c.tap_point_xy[1]))
                continue
            segments = cable.segments()
            clipped = built[cable.name]
            if foundation:
                i, t, _ = closest_pair(segments, foundation)
                tap = _point_at(segments[i], t)
            else:
                tap = (float(c.tap_point_xy[0]), float(c.tap_point_xy[1]))
                i = None
            if clipped.sites and clipped.off(tap, i):
                # The pair (or the connection's tap) lies where the built
                # cable does not run: inside a site, or on the part of a
                # segment the clip cut off.
                kept = clipped.kept()
                if foundation:
                    j, t, _ = closest_pair(kept, foundation)
                    tap = _point_at(kept[j], t)
                else:
                    tap = min(
                        (_foot_on_segment(tap, seg) for seg in kept),
                        key=lambda q: math.dist(q, tap),
                    )
            if not foundation and tap == tuple(c.tap_point_xy):
                out[c.house_idx] = (float(tap[0]), float(tap[1]))
                continue
            for point, waypoint, other in clipped.sites:
                if math.dist(tap, point) < min_length:
                    # The site, unless the clip lies at the segment's
                    # other waypoint (a site foundation beyond it): then
                    # the cable reaches the house there.
                    tap = other if math.dist(point, other) < min_length else waypoint
            out[c.house_idx] = tap
        return out

    def _built_segments(
        self,
        cable: PenCable,
        wires: dict[str, list[FoundationWire]],
        outlines: Optional[dict[str, list[Outline]]] = None,
        passing: Collection[str] = (),
    ) -> "_BuiltCable":
        """Segments of ``cable`` where taps may lie, and where it meets its sites.

        The cable leaves a site with horizontal electrodes at their point
        nearest to the next node (user decisions Q41, Q43), which lies off the
        waypoint line when the site foundation is rotated, a polygon or
        offset. The taps stay on the waypoint line, where the cable's
        junctions are. The leading run of waypoints inside the start site's
        closed electrodes (``outlines``: a rectangle, a building outline, a
        circle) is merged into the site — a corner of a router-made cable
        inside a small station ring (audit R6A-01) — and the segment that
        leaves the site after it is clipped at the projection onto it of the
        site's point nearest to its far waypoint (audit R5A-02). The clipped
        part lies outside the site: every point between the projection and
        the outside waypoint is closer to that waypoint than the contact,
        the nearest point of the site to it (audit R4A-03). For an
        axis-aligned site foundation centred on its waypoint, whose next
        waypoint lies outside, the projection is the contact itself and
        nothing is merged. The same, mirrored, at the cable's end site for
        the trailing run of waypoints inside it. Only these runs are merged:
        a leg that leaves a site and comes back keeps its taps (audit
        W1B-04; up to then the waypoints before the last passage through the
        start site, and after the first entry into the end site, were merged,
        and the legs between them lost their taps).

        Every other passage of the built cable through the closed electrodes
        of a site in ``passing`` (the substation and the cabinets of the
        layout; also the cable's own start and end site when it comes back
        through them) is clipped the same way (audit W1B-03): the cable
        reaches the site on the segment where it enters, at the projection
        of the site's point nearest to that segment's first waypoint, and
        leaves it on the segment where it leaves, at the projection of the
        site's point nearest to that segment's second waypoint; the
        waypoints in between lie inside the site and are part of it; a cable
        whose free end lies inside such a site ends at it. A segment that
        only touches a site (along a side, through a corner) does not pass
        inside it.
        """
        segments = [((x0, y0), (x1, y1)) for (x0, y0), (x1, y1) in cable.segments()]
        outlines = outlines or {}
        built = _BuiltCable([[seg] for seg in segments], [], frozenset())
        if not segments:
            return built
        points = [(float(x), float(y)) for x, y in cable.waypoints]
        m = len(points) - 1
        start = wires.get(cable.start_anchor)
        end = wires.get(cable.end_anchor) if cable.end_anchor is not None else None
        merged: set[int] = set()
        # The leading run of waypoints inside the start site, the trailing
        # run inside the end site (not before the start site's): the cable
        # leaves the start site on segment k_start - 1 and reaches the end
        # site on segment k_end.
        k_start = 1
        if start:
            inside = outlines.get(cable.start_anchor, [])
            while k_start < m and inside_outlines(points[k_start], inside):
                k_start += 1
        k_end = m - 1
        if end:
            inside = outlines.get(cable.end_anchor, [])  # type: ignore[arg-type]
            while k_end > k_start - 1 and inside_outlines(points[k_end], inside):
                k_end -= 1
        # Cuts per segment of the waypoint line: (from, to) points, the part
        # between them is not built. The clips are taken on the segments of
        # the waypoint line.
        cuts: dict[int, list[tuple[tuple[float, float], tuple[float, float]]]] = {}
        lo: dict[int, tuple[float, float]] = {}
        hi: dict[int, tuple[float, float]] = {}
        if start:
            seg = segments[k_start - 1]
            clip = _foot_on_segment(nearest_point(points[k_start], start).xy, seg)
            built.sites.append((clip, points[0], points[k_start]))
            lo[k_start - 1] = clip
            merged.update(range(1, k_start))
        if end:
            seg = segments[k_end]
            clip = _foot_on_segment(nearest_point(points[k_end], end).xy, seg)
            built.sites.append((clip, points[m], points[k_end]))
            hi[k_end] = clip
            merged.update(range(k_end + 1, m))
        first = k_start - 1 if start else 0
        last = k_end if end else m - 1
        for name in passing:
            passed = outlines.get(name)
            site_wires = wires.get(name)
            if not passed or not site_wires:
                continue
            j = first
            while j <= last:
                a, b = segments[j]
                if not segment_enters(lo.get(j, a), hi.get(j, b), passed):
                    j += 1
                    continue
                # A passage: in on segment j, out on the first segment l >= j
                # whose second waypoint lies outside the site. A free end
                # inside the site ends the cable there.
                l = j
                while l < last and inside_outlines(points[l + 1], passed):
                    l += 1
                enter = _foot_on_segment(
                    nearest_point(points[j], site_wires).xy, segments[j]
                )
                built.sites.append((enter, enter, points[j]))
                if (
                    cable.end_anchor is None
                    and l == m - 1
                    and inside_outlines(points[m], passed)
                ):
                    leave: Optional[tuple[float, float]] = None
                    cuts.setdefault(j, []).append((enter, segments[j][1]))
                    for k in range(j + 1, m):
                        cuts.setdefault(k, []).append(segments[k])
                    merged.update(range(j + 1, m + 1))
                else:
                    leave = _foot_on_segment(
                        nearest_point(points[l + 1], site_wires).xy, segments[l]
                    )
                    built.sites.append((leave, leave, points[l + 1]))
                    if l == j:
                        cuts.setdefault(j, []).append((enter, leave))
                    else:
                        cuts.setdefault(j, []).append((enter, segments[j][1]))
                        for k in range(j + 1, l):
                            cuts.setdefault(k, []).append(segments[k])
                        cuts.setdefault(l, []).append((segments[l][0], leave))
                        merged.update(range(j + 1, l + 1))
                built.passages.append((name, j, enter, l, leave))
                j = l + 1
        for j, (a, b) in enumerate(segments):
            if (start and j < k_start - 1) or (end and j > k_end):
                built.segments[j] = []
                continue
            a, b = lo.get(j, a), hi.get(j, b)
            built.segments[j] = _pieces((a, b), cuts.get(j, []))
        built.passages.sort(key=lambda p: (p[1], _along(segments[p[1]], p[2])))
        built.merged = frozenset(merged)
        return built

    def _cable_nodes(
        self,
        cable: PenCable,
        junctions: list[PlannedJunction],
        taps: Optional[dict[int, tuple[float, float]]] = None,
        merged: frozenset[int] = frozenset(),
        passages: Collection[
            tuple[str, int, tuple[float, float], int, Optional[tuple[float, float]]]
        ] = (),
    ) -> list[tuple[str, tuple[float, float]]]:
        """Ordered nodes of a cable; new junctions are appended to ``junctions``.

        The first waypoint is the start site; the last one is the end
        site when the cable ends at a cabinet; every other corner and
        every tap point on the cable is a junction
        (``f"{cable}_node_{k}"`` / ``f"{cable}_tap_{n}"``), except the
        corners in ``merged`` (waypoint indices inside a site's foundation,
        :meth:`_built_segments`), which are part of that site and no node
        (audit R6A-01). A site the cable passes (``passages``, audit
        W1B-03) is a node twice, at the points where the cable reaches and
        leaves it. ``taps`` maps a house index to its tap point
        (:meth:`_service_taps`); default the tap points of the connections.
        """
        taps_for_cable = sorted(
            {
                (
                    (c.tap_point_xy[0], c.tap_point_xy[1])
                    if taps is None or c.house_idx not in taps
                    else taps[c.house_idx]
                ): c.house_idx
                for c in self.connections
                if c.cable_name == cable.name
            }.items(),
            key=lambda kv: (kv[0][0], kv[0][1]),
        )
        tap_lookup = {pos: house_idx for pos, house_idx in taps_for_cable}
        segments = cable.segments()
        events: dict[int, list[tuple[float, str, tuple[float, float]]]] = {}
        for site, j_in, enter, j_out, leave in passages:
            events.setdefault(j_in, []).append(
                (_along(segments[j_in], enter), site, enter)
            )
            if leave is not None:
                events.setdefault(j_out, []).append(
                    (_along(segments[j_out], leave), site, leave)
                )
        nodes: list[tuple[str, tuple[float, float]]] = []
        for k, wp in enumerate(cable.waypoints):
            wp_t = (wp[0], wp[1])
            if k == 0:
                nodes.append((self._resolve_anchor(cable.start_anchor), wp_t))
            elif k == len(cable.waypoints) - 1 and cable.end_anchor is not None:
                nodes.append((self._resolve_anchor(cable.end_anchor), wp_t))
            elif k in merged:
                # A corner inside the site foundation: walked for the taps,
                # then dropped (part of the site).
                nodes.append(("", wp_t))
            else:
                node_name = f"{cable.name}_node_{k}"
                junctions.append(PlannedJunction(name=node_name, position_xy=wp_t))
                nodes.append((node_name, wp_t))
            # A site the cable passes on segment k: where it reaches the site
            # and where it leaves it (audit W1B-03).
            for _, site, xy in sorted(events.get(k, []), key=lambda e: e[0]):
                nodes.append((self._resolve_anchor(site), xy))
        out = self._insert_tap_nodes_on_cable(
            cable=cable, nodes=nodes, tap_lookup=tap_lookup, junctions=junctions
        )
        return [node for node in out if node[0]] if merged else out

    @staticmethod
    def _merge_close_nodes(
        cable: str,
        nodes: list[tuple[str, tuple[float, float]]],
        junctions: list[PlannedJunction],
        anchor_points: dict[str, Optional[tuple[float, float, float]]],
        min_length: float,
        meet: Optional["_Meeting"] = None,
    ) -> list[tuple[str, tuple[float, float]]]:
        """Merge the nodes of a cable that are closer than ``min_length``.

        A junction (corner or tap point) closer than ``min_length`` (m) to
        the node before it is dropped, so no cable section is shorter than
        ``min_length``; a tap of a dropped node resolves to the nearest
        remaining node (:meth:`_tap_anchor_for`). Junctions before a site
        anchor at the end of the cable give way to it. Distances are
        measured between the points the conductors attach to (the anchor's
        connection point, or the point of a site's foundation nearest to the
        other node, user decision Q41; a junction at its depth).

        Raises
        ------
        ValueError
            If the two site anchors at the ends of the cable are closer
            than ``min_length``.
        """
        if meet is None:
            meet = _Meeting(anchor_points, {})
        meet.junctions(junctions)
        node_xy = dict(nodes)

        def gap(a: str, b: str) -> float:
            pa, pb = meet.points(a, node_xy[a], b, node_xy[b])
            return math.dist(pa, pb)

        kept: list[tuple[str, tuple[float, float]]] = []
        dropped: set[str] = set()
        for name, xy in nodes:
            if kept and name == kept[-1][0]:
                # The cable leaves a site it passes (audit W1B-03): the same
                # node, no section between.
                kept.append((name, xy))
                continue
            if not kept or gap(name, kept[-1][0]) >= min_length:
                kept.append((name, xy))
                continue
            if name not in anchor_points:
                dropped.add(name)
                continue
            while (
                len(kept) > 1
                and kept[-1][0] not in anchor_points
                and gap(name, kept[-1][0]) < min_length
            ):
                dropped.add(kept.pop()[0])
            if gap(name, kept[-1][0]) < min_length:
                raise ValueError(
                    f"LvNetworkLayout: PEN cable {cable!r} joins {kept[-1][0]!r} "
                    f"and {name!r}, whose connection points are "
                    f"{gap(name, kept[-1][0]):.3g} m apart, less than the shortest "
                    f"cable section of {min_length:g} m. Move one of the two sites."
                )
            kept.append((name, xy))
        if dropped:
            junctions[:] = [j for j in junctions if j.name not in dropped]
        return kept

    def _resolve_anchor(self, name: str) -> str:
        """Validate that ``name`` is the substation or a cabinet (a plan site)."""
        if name == self.substation_name or any(
            k.name == name for k in self.cabinet_placements
        ):
            return name
        raise KeyError(f"LvNetworkLayout._resolve_anchor: unknown anchor {name!r}.")

    def _insert_tap_nodes_on_cable(
        self,
        *,
        cable: PenCable,
        nodes: list[tuple[str, tuple[float, float]]],
        tap_lookup: dict[tuple[float, float], int],
        junctions: list[PlannedJunction],
    ) -> list[tuple[str, tuple[float, float]]]:
        """Splice tap-point junctions into the corner-node list.

        Walks the cable in segment order and inserts every tap that
        falls inside the segment (sorted along the segment
        direction so adjacent stubs on a long bus segment stay in
        physical order). A tap at the waypoint of the cable's start or end
        site is that site, also where the polyline passes the waypoint on
        an earlier segment (a cable that overshoots its cabinet and turns
        back to it; audit R6A-01).
        """
        if not tap_lookup:
            return nodes
        taps_remaining = set(tap_lookup.keys())
        sites = [nodes[0][1]] + ([nodes[-1][1]] if cable.end_anchor is not None else [])
        for tap_pos in list(taps_remaining):
            if any(_approximately_equal(tap_pos, p) for p in sites):
                taps_remaining.discard(tap_pos)
        out: list[tuple[str, tuple[float, float]]] = []
        for j in range(len(nodes) - 1):
            a0, p0 = nodes[j]
            a1, p1 = nodes[j + 1]
            out.append((a0, p0))
            on_segment: list[tuple[float, float]] = []
            for tap_pos in list(taps_remaining):
                if _approximately_equal(tap_pos, p0) or _approximately_equal(
                    tap_pos, p1
                ):
                    taps_remaining.discard(tap_pos)
                    continue
                if _point_on_axis_segment(tap_pos, p0, p1):
                    on_segment.append(tap_pos)
                    taps_remaining.discard(tap_pos)
            if not on_segment:
                continue
            # Sort along the segment direction so the inserted
            # order matches the physical walk from p0 to p1.
            if math.isclose(p0[1], p1[1], abs_tol=1e-9):
                forward = p1[0] >= p0[0]
                on_segment.sort(key=lambda t: t[0] if forward else -t[0])
            else:
                forward = p1[1] >= p0[1]
                on_segment.sort(key=lambda t: t[1] if forward else -t[1])
            for tap_pos in on_segment:
                tap_name = f"{cable.name}_tap_{len(out)}"
                junctions.append(PlannedJunction(name=tap_name, position_xy=tap_pos))
                out.append((tap_name, tap_pos))
        out.append(nodes[-1])
        return out

    def _tap_anchor_for(
        self,
        connection: BuildingConnection,
        cable_node_map: dict[str, list[tuple[str, tuple[float, float]]]],
        tap_xy: Optional[tuple[float, float]] = None,
    ) -> Optional[str]:
        """Find the cable-node anchor closest to a connection's
        tap point (``tap_xy``, default the connection's own).
        """
        nodes = cable_node_map.get(connection.cable_name, [])
        if not nodes:
            return None
        tap = connection.tap_point_xy if tap_xy is None else tap_xy
        # Exact match first.
        for anchor, (x, y) in nodes:
            if math.isclose(x, tap[0], abs_tol=1e-6) and math.isclose(
                y, tap[1], abs_tol=1e-6
            ):
                return anchor
        # Fall back to nearest node (Manhattan).
        best_anchor: Optional[str] = None
        best_dist = math.inf
        for anchor, (x, y) in nodes:
            d = abs(x - tap[0]) + abs(y - tap[1])
            if d < best_dist:
                best_dist = d
                best_anchor = anchor
        return best_anchor


class OrtsnetzLayout(LvNetworkLayout):
    """Deprecated alias of :class:`LvNetworkLayout`."""

    _unpickle_as: ClassVar[type] = LvNetworkLayout

    def model_post_init(self, context: object, /) -> None:
        warn_renamed("OrtsnetzLayout", "LvNetworkLayout", stacklevel=5)
        super().model_post_init(context)


# ---------------------------------------------------------------------
# Free-floating helpers
# ---------------------------------------------------------------------


class _BuiltCable:
    """Where a layout cable is built (:meth:`LvNetworkLayout._built_segments`).

    Attributes
    ----------
    segments
        Per waypoint segment, the pieces where the cable is built: the
        segment itself, the part outside a site where the cable leaves or
        reaches one (clipped), none for a segment inside a site.
    sites
        For each place where the cable meets a site with horizontal
        electrodes: the clip point, the site's node position (its waypoint
        at an end of the cable, the clip point where the cable passes it)
        and the far waypoint of the clipped segment.
    merged
        Indices of the waypoints inside a site (part of the site, no node).
    passages
        Sites the cable passes (audit W1B-03): ``(site, j_in, enter, j_out,
        leave)``, the segments and points where it reaches and leaves them
        (``leave`` ``None``: the cable's free end lies inside the site, the
        cable ends there).
    """

    def __init__(
        self,
        segments: list,
        sites: list[
            tuple[tuple[float, float], tuple[float, float], tuple[float, float]]
        ],
        merged: frozenset[int],
    ) -> None:
        self.segments = segments
        self.sites = sites
        self.merged = merged
        self.passages: list[
            tuple[str, int, tuple[float, float], int, Optional[tuple[float, float]]]
        ] = []

    def kept(self) -> list[tuple[tuple[float, float], tuple[float, float]]]:
        """The pieces where the cable is built."""
        return [piece for pieces in self.segments for piece in pieces]

    def off(self, point: tuple[float, float], index: Optional[int]) -> bool:
        """Whether ``point`` (on segment ``index`` of the waypoint line, or
        anywhere for ``None``) lies where the cable is not built."""
        if index is not None:
            pieces = self.segments[index]
            return all(_off_segment(point, piece) for piece in pieces)
        return all(_off_segment(point, seg) for seg in self.kept())


def _along(
    segment: tuple[tuple[float, float], tuple[float, float]],
    point: tuple[float, float],
) -> float:
    """Position of ``point`` along the plan segment, 0 at its start, 1 at its end."""
    (x0, y0), (x1, y1) = segment
    dx, dy = x1 - x0, y1 - y0
    dd = dx * dx + dy * dy
    return 0.0 if dd == 0.0 else ((point[0] - x0) * dx + (point[1] - y0) * dy) / dd


def _pieces(
    segment: tuple[tuple[float, float], tuple[float, float]],
    cuts: list[tuple[tuple[float, float], tuple[float, float]]],
) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    """The parts of ``segment`` outside the ``cuts`` (pairs of points on it).

    Without cuts the segment itself; pieces of no length are dropped.
    """
    if not cuts:
        return [segment]
    a, b = segment
    out = []
    cur, cur_t = a, 0.0
    for p0, p1 in sorted(cuts, key=lambda cut: _along(segment, cut[0])):
        t0, t1 = _along(segment, p0), _along(segment, p1)
        if t1 <= cur_t:
            continue
        if t0 >= 1.0:
            break
        if t0 > cur_t:
            out.append((cur, p0))
        cur, cur_t = p1, t1
        if cur_t >= 1.0:
            break
    if cur_t < 1.0:
        out.append((cur, b))
    return [(p, q) for p, q in out if p != q]


class _Meeting:
    """Where the conductors of a layout meet its nodes (user decisions Q41, Q43).

    A junction is met at its position and depth, a site with rods only at
    the connection point of its anchor, a site with horizontal electrodes
    (foundation, ring, strip) at the point of their wires nearest to the
    conductor's other end (two such sites at their closest pair), at the
    wire's depth.
    """

    def __init__(
        self,
        anchor_points: dict[str, Optional[tuple[float, float, float]]],
        wires: dict[str, list[FoundationWire]],
    ) -> None:
        self.anchor_points = anchor_points
        self.wires = wires
        self.depth: dict[str, float] = {}
        self._wire_z = {w.electrode: w.z for ws in wires.values() for w in ws}

    def junctions(self, junctions: list[PlannedJunction]) -> None:
        """Register (more) junctions with their depths."""
        self.depth.update((j.name, j.depth_m) for j in junctions)

    def _connection(self, name: str, xy: Optional[tuple[float, float]]):
        """Plan point and depth of a node without a contact."""
        anchor = self.anchor_points.get(name)
        if anchor is not None:
            return (anchor[0], anchor[1]), anchor[2]
        if name in self.depth and xy is not None:
            return (float(xy[0]), float(xy[1])), self.depth[name]
        raise KeyError(name)

    def _ends(self, a, xa, b, xb):
        wa, wb = self.wires.get(a), self.wires.get(b)
        pa = xa if wa else self._connection(a, xa)[0]
        pb = xb if wb else self._connection(b, xb)[0]
        if pa is None and wa:
            pa = wa[0].xy[0]
        if pb is None and wb:
            pb = wb[0].xy[0]
        return join(pa, wa, pb, wb)

    def points(self, a, xa, b, xb) -> tuple[tuple[float, ...], tuple[float, ...]]:
        """3-D end points in m of a conductor between the nodes ``a``, ``b``.

        ``xa`` / ``xb`` are the plan positions of the nodes (the waypoint
        of a junction, ``None`` for a house).
        """
        (ca, ea), (cb, eb) = self._ends(a, xa, b, xb)
        za = self._wire_z[ea] if ea is not None else self._connection(a, xa)[1]
        zb = self._wire_z[eb] if eb is not None else self._connection(b, xb)[1]
        return (*ca, za), (*cb, zb)

    def contacts(
        self, a, xa, b, xb
    ) -> tuple[Optional[PlannedContact], Optional[PlannedContact]]:
        """Plan contacts of the two ends (``None`` at a connection point)."""
        (ca, ea), (cb, eb) = self._ends(a, xa, b, xb)
        return (
            None if ea is None else PlannedContact(electrode=ea, position_xy=ca),
            None if eb is None else PlannedContact(electrode=eb, position_xy=cb),
        )


def _point_at(
    segment: tuple[tuple[float, float], tuple[float, float]], t: float
) -> tuple[float, float]:
    """Point at the fraction ``t`` of a plan segment."""
    (x0, y0), (x1, y1) = segment
    return (x0 + t * (x1 - x0), y0 + t * (y1 - y0))


def _foot_on_segment(
    point: tuple[float, float],
    segment: tuple[tuple[float, float], tuple[float, float]],
) -> tuple[float, float]:
    """Point of the plan segment nearest to ``point`` (its clamped foot).

    Exact on an axis-aligned segment (one coordinate of the segment, the
    other of ``point``), so a point on such a segment is returned bit for
    bit.
    """
    (x0, y0), (x1, y1) = segment
    if y0 == y1:
        return (min(max(point[0], min(x0, x1)), max(x0, x1)), y0)
    if x0 == x1:
        return (x0, min(max(point[1], min(y0, y1)), max(y0, y1)))
    dx, dy = x1 - x0, y1 - y0
    t = ((point[0] - x0) * dx + (point[1] - y0) * dy) / (dx * dx + dy * dy)
    t = min(max(t, 0.0), 1.0)
    return (x0 + t * dx, y0 + t * dy)


def _off_segment(
    point: tuple[float, float],
    segment: tuple[tuple[float, float], tuple[float, float]],
    tol: float = 1e-9,
) -> bool:
    """Whether ``point`` lies farther than ``tol`` (m) from the segment."""
    (x0, y0), (x1, y1) = segment
    dx, dy = x1 - x0, y1 - y0
    length2 = dx * dx + dy * dy
    t = (
        0.0
        if length2 == 0.0
        else ((point[0] - x0) * dx + (point[1] - y0) * dy) / length2
    )
    t = min(max(t, 0.0), 1.0)
    return math.hypot(point[0] - (x0 + t * dx), point[1] - (y0 + t * dy)) > tol


def _approximately_equal(
    a: tuple[float, float],
    b: tuple[float, float],
    *,
    tol: float = 1e-6,
) -> bool:
    return math.isclose(a[0], b[0], abs_tol=tol) and math.isclose(
        a[1], b[1], abs_tol=tol
    )


def _point_on_axis_segment(
    point: tuple[float, float],
    seg_start: tuple[float, float],
    seg_end: tuple[float, float],
    *,
    tol: float = 1e-6,
) -> bool:
    """Whether ``point`` lies on the axis-aligned segment."""
    sx, sy = seg_start
    ex, ey = seg_end
    if math.isclose(sy, ey, abs_tol=tol):
        return (
            math.isclose(point[1], sy, abs_tol=tol)
            and min(sx, ex) - tol <= point[0] <= max(sx, ex) + tol
        )
    if math.isclose(sx, ex, abs_tol=tol):
        return (
            math.isclose(point[0], sx, abs_tol=tol)
            and min(sy, ey) - tol <= point[1] <= max(sy, ey) + tol
        )
    return False
