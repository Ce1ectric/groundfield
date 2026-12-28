"""Building footprints as projected polygons.

A :class:`BuildingFootprint` is the data class that bridges the
external GIS world (currently :mod:`groundfield.geo.osm`; later
also image-recognition based ingest) and the
:mod:`groundfield.generators` stack. It carries a polygon already
projected to the local ENU frame in metres, together with the
attribute metadata that is useful for placing a foundation
electrode (number of levels, building use, original OSM tags).

The model is intentionally lightweight:

* Pure Pydantic v2; no :mod:`shapely` dependency at construction
  or serialisation time. Downstream consumers
  (``OsmBuildingPlacement``, the generator) lift the polygon into
  Shapely when they actually need geometric operations.
* Coordinates are metres in a *user-supplied* local ENU frame.
  The frame definition (origin lat / lon) is recorded once on the
  caller side, not on every footprint, to keep the JSON compact
  and avoid floating-point round-trip drift on the origin.
* The model is JSON-roundtrip safe and can therefore be embedded
  inside a :class:`generators.placement.OsmBuildingPlacement`
  field and persisted alongside a generator configuration.

Notes
-----
The polygon is stored as an explicit list of vertices rather than a
WKT / GeoJSON string. This keeps validation cheap (Pydantic checks
each tuple) and avoids pulling Shapely into the import path of
plain model deserialisation.

For an :class:`BuildingFootprint`'s exterior ring the convention
is **counter-clockwise** (CCW) so that the signed area is
positive; for any interior holes the convention is **clockwise**
(CW). :func:`ensure_orientation` enforces this. The convention
matches GeoJSON RFC 7946 §3.1.6 and is what Shapely expects on
construction.
"""

from __future__ import annotations

import math
import warnings
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

Point2D = tuple[float, float]
"""Type alias for a 2-D point in the local ENU frame, ``(x_m, y_m)``."""

Ring = list[Point2D]
"""Type alias for a closed ring; the first and last vertex are equal
(or :func:`ensure_orientation` will close it)."""


__all__ = [
    "MIN_OUTLINE_WIDTH_M",
    "Point2D",
    "Ring",
    "BuildingFootprint",
    "mean_width",
    "signed_area",
    "ensure_orientation",
]


MIN_OUTLINE_WIDTH_M = 1e-3
r"""Mean width in m below which an outline encloses no area.

The mean width :math:`w = 2A/P` of a ring (twice its area over its
perimeter, :func:`mean_width`) is the width of a long thin rectangle and
0 for identical or collinear vertices. An outline narrower than 1 mm on
average is a digitising artefact, not a building:
:func:`groundfield.geo.osm.parse_overpass_payload` skips it
(:meth:`BuildingFootprint.is_degenerate`). A mapped wall of 5 mm is kept
(:math:`w \approx 5` mm); generators widen its foundation (audit L5)."""


# ---------------------------------------------------------------------
# Polygon helpers (no shapely dependency)
# ---------------------------------------------------------------------


def signed_area(ring: Ring) -> float:
    r"""Signed area of a polygon ring via the shoelace formula.

    Parameters
    ----------
    ring
        Vertex list. The ring may be open (last vertex != first); the
        shoelace formula closes it implicitly.

    Returns
    -------
    float
        Signed area in m². Positive for counter-clockwise rings,
        negative for clockwise rings, zero for degenerate rings.

    Notes
    -----
    Implements

    .. math::

       A \;=\; \tfrac{1}{2}\sum_{i=0}^{n-1}\bigl(x_i\,y_{i+1}\;-\;
                                                x_{i+1}\,y_i\bigr)

    with indices taken modulo *n*. The orientation convention used
    here (CCW positive) matches the right-hand rule with a
    z-axis pointing *out of the ground* in the local ENU frame.
    """
    n = len(ring)
    if n < 3:
        return 0.0
    s = 0.0
    for i in range(n):
        x0, y0 = ring[i]
        x1, y1 = ring[(i + 1) % n]
        s += x0 * y1 - x1 * y0
    return 0.5 * s


def mean_width(ring: Ring) -> float:
    r"""Mean width :math:`w = 2A/P` of a ring in m.

    Parameters
    ----------
    ring
        Vertex list in m (open or closed).

    Returns
    -------
    float
        Twice the absolute area :math:`A` over the perimeter :math:`P`:
        :math:`d_y` for a thin :math:`d_x \times d_y` rectangle
        (:math:`d_y \ll d_x`), :math:`d/2` for a square of side
        :math:`d`, and 0 for identical or collinear vertices (also for
        an empty ring).
    """
    n = len(ring)
    perimeter = 0.0
    for i in range(n):
        x0, y0 = ring[i]
        x1, y1 = ring[(i + 1) % n]
        perimeter += math.hypot(x1 - x0, y1 - y0)
    if perimeter <= 0.0:
        return 0.0
    return 2.0 * abs(signed_area(ring)) / perimeter


def ensure_orientation(ring: Ring, *, ccw: bool = True) -> Ring:
    """Return ``ring`` reordered so its signed area has the requested sign.

    Parameters
    ----------
    ring
        Input ring (open or closed).
    ccw
        If ``True`` (default), the returned ring is counter-clockwise
        (positive signed area); if ``False``, clockwise.

    Returns
    -------
    list[Point2D]
        A *new* list of vertices in the requested orientation. The
        ring is returned open (no duplicate final vertex) so that
        the caller can close it explicitly if needed.
    """
    cleaned: Ring = list(ring)
    if cleaned and cleaned[0] == cleaned[-1]:
        cleaned = cleaned[:-1]
    a = signed_area(cleaned)
    if (a > 0) != ccw:
        cleaned.reverse()
    return cleaned


# ---------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------


class BuildingFootprint(BaseModel):
    """A single building's footprint, projected to the local ENU frame.

    Attributes
    ----------
    polygon_xy_m
        Vertices of the *exterior* ring in metres, CCW. May be
        passed open or closed; on validation the ring is normalised
        to CCW and stored open (no duplicate final vertex).
    holes_xy_m
        Interior rings (holes) in metres, CW. Each hole is
        normalised on validation. Empty list means no holes (the
        typical residential case).
    levels
        ``building:levels`` tag if present (often missing in
        OSM). ``None`` denotes a missing value; downstream
        consumers default to a heuristic such as
        ``levels_default=2`` for residential.
    building_use
        Value of the ``building=*`` tag (e.g. ``"residential"``,
        ``"apartments"``, ``"industrial"``, ``"yes"``). Kept as the
        raw OSM string so the consumer can map it to a
        :class:`generators.building.BuildingTypeSpec` at will.
    osm_id
        Original OSM way / relation id. Useful for tracing back to
        the source feature for debugging.
    osm_tags
        Untouched OSM key/value tag dictionary. Lets consumers
        extract additional information (e.g. ``addr:housenumber``,
        ``building:material``) without going back to the source.

    Notes
    -----
    The instance is **immutable** (``frozen=True``) so that a
    :class:`generators.placement.OsmBuildingPlacement` can rely on
    the polygon not changing while the generator iterates over
    sites.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    polygon_xy_m: Ring = Field(..., description="Exterior ring (CCW), metres.")
    holes_xy_m: list[Ring] = Field(
        default_factory=list,
        description="Interior holes (each CW), metres.",
    )
    levels: Optional[float] = Field(
        default=None,
        description="``building:levels`` tag if present, else ``None``.",
    )
    building_use: Optional[str] = Field(
        default=None,
        description="Raw ``building=*`` tag value.",
    )
    osm_id: Optional[int] = Field(
        default=None,
        description="Original OSM way / relation id.",
    )
    osm_tags: dict[str, str] = Field(
        default_factory=dict,
        description="Untouched OSM tag dict.",
    )

    # -----------------------------------------------------------------
    # Validators
    # -----------------------------------------------------------------

    @field_validator("polygon_xy_m")
    @classmethod
    def _check_exterior(cls, value: Ring) -> Ring:
        if len(value) < 3:
            raise ValueError(
                "BuildingFootprint.polygon_xy_m: a polygon needs at "
                f"least 3 vertices, got {len(value)}."
            )
        return ensure_orientation(value, ccw=True)

    @field_validator("holes_xy_m")
    @classmethod
    def _check_holes(cls, value: list[Ring]) -> list[Ring]:
        out: list[Ring] = []
        for i, ring in enumerate(value):
            if len(ring) < 3:
                raise ValueError(
                    "BuildingFootprint.holes_xy_m: hole "
                    f"{i} has only {len(ring)} vertices."
                )
            out.append(ensure_orientation(ring, ccw=False))
        return out

    # -----------------------------------------------------------------
    # Convenience
    # -----------------------------------------------------------------

    def area_m2(self) -> float:
        """Signed-area-based polygon area in m² (holes subtracted).

        Returns
        -------
        float
            ``area(exterior) - sum(area(holes))``, always non-negative
            because the rings have been normalised to CCW / CW on
            validation.
        """
        outer = signed_area(self.polygon_xy_m)
        inner = sum(-signed_area(h) for h in self.holes_xy_m)
        return outer - inner

    def mean_width_m(self) -> float:
        """Mean width :math:`2A/P` of the exterior ring in m (:func:`mean_width`)."""
        return mean_width(self.polygon_xy_m)

    def is_degenerate(self) -> bool:
        """``True`` when the exterior ring encloses no area.

        That is, its mean width is below :data:`MIN_OUTLINE_WIDTH_M`
        (identical or collinear vertices, up to projection round-off).
        """
        return self.mean_width_m() < MIN_OUTLINE_WIDTH_M

    def centroid_xy_m(self) -> Point2D:
        r"""Geometric centroid of the *exterior* ring in metres.

        Notes
        -----
        Holes are ignored — for the residential / commercial
        building shapes we care about, the moment shift caused by
        a hole is at most a few centimetres and irrelevant to the
        soil-spreading calculation. Implements

        .. math::

           C_x = \frac{1}{6A}\sum_{i=0}^{n-1}
                 (x_i + x_{i+1})(x_i y_{i+1} - x_{i+1} y_i),

        analogously for :math:`C_y`.
        """
        ring = self.polygon_xy_m
        a = signed_area(ring)
        if a == 0.0:
            # Degenerate ring; fall back to the vertex mean.
            xs = [p[0] for p in ring]
            ys = [p[1] for p in ring]
            return (sum(xs) / len(xs), sum(ys) / len(ys))
        cx = cy = 0.0
        n = len(ring)
        for i in range(n):
            x0, y0 = ring[i]
            x1, y1 = ring[(i + 1) % n]
            cross = x0 * y1 - x1 * y0
            cx += (x0 + x1) * cross
            cy += (y0 + y1) * cross
        denom = 6.0 * a
        return (cx / denom, cy / denom)

    # -----------------------------------------------------------------
    # Bounding rectangles
    # -----------------------------------------------------------------

    def axis_aligned_bounding_rectangle(
        self,
    ) -> tuple[tuple[float, float], tuple[float, float]]:
        """Axis-aligned bounding rectangle of the exterior ring.

        Returns
        -------
        tuple
            ``((cx, cy), (dx, dy))`` — centre of the bounding box and
            its side lengths in metres. ``cx``, ``cy`` are the means
            of the min/max coordinates; ``dx``, ``dy`` are the
            absolute extents.

        Notes
        -----
        Pure-Python implementation; no :mod:`shapely` dependency.
        Used as a fall-back when the optional ``geo`` extra is not
        installed; for a fully rotated foundation electrode use
        :meth:`oriented_bounding_rectangle` instead.
        """
        xs = [p[0] for p in self.polygon_xy_m]
        ys = [p[1] for p in self.polygon_xy_m]
        x_min, x_max = min(xs), max(xs)
        y_min, y_max = min(ys), max(ys)
        return (
            (0.5 * (x_min + x_max), 0.5 * (y_min + y_max)),
            (x_max - x_min, y_max - y_min),
        )

    def oriented_bounding_rectangle(
        self,
    ) -> tuple[tuple[float, float], tuple[float, float], float]:
        r"""Oriented minimum bounding rectangle (OMBR) of the exterior
        ring.

        Returns
        -------
        tuple
            ``((cx, cy), (dx, dy), orientation_deg)`` — centre,
            side lengths (``dx`` along the local long axis, ``dy``
            perpendicular), and rotation of the long axis with
            respect to the world ``+x`` direction in degrees.
            ``orientation_deg`` lies in ``(-90, 90]``. For a square
            (equal sides within a relative ``1e-9``) the axis closest to
            ``+x`` is reported, i.e. ``orientation_deg`` lies in
            ``(-45, 45]`` — an axis-aligned square has angle 0 whatever
            the vertex order of the polygon. An outline without area
            (identical or collinear vertices) gives its covering segment:
            ``dy = 0`` (and ``dx = 0`` with angle 0 for a single point),
            so a caller can widen it (audit A2G-06; this raised
            ``IndexError`` or ``ValueError`` up to 0.15.0).

        Notes
        -----
        Uses Shapely's ``Polygon.minimum_rotated_rectangle``,
        which implements the rotating-calipers algorithm. Requires
        the optional ``geo`` extra; raises :class:`ImportError`
        with the install hint otherwise.

        Physical interpretation
        -----------------------
        The OMBR replaces the outline of a building by a rectangle
        for its foundation earth electrode (*Fundamenterder*): the
        foundation ring follows the OMBR's perimeter, so its
        side lengths fix the conductor length that contributes to
        the galvanic spreading admittance, and the orientation
        fixes the angle relative to the PEN trunk for the
        inductive-coupling calculation. For a typical residential
        L-shape the OMBR captures the dominant edge alignment
        within a few degrees; full polygonal Strip chains are
        deferred to Phase B (ADR-0011).
        """
        try:
            from shapely.geometry import Polygon  # noqa: F401
        except ImportError as exc:  # pragma: no cover - exercised in tests
            from groundfield.geo.projection import GEO_IMPORT_HINT

            raise ImportError(GEO_IMPORT_HINT) from exc
        from shapely.geometry import Polygon as _Polygon

        if len(self.polygon_xy_m) < 3:
            # A closed input of three vertices with a repeated first
            # vertex is stored as two (ensure_orientation).
            return _segment_ombr(self.polygon_xy_m)
        poly = _Polygon(self.polygon_xy_m, holes=self.holes_xy_m)
        if not poly.is_valid:
            # Buffer(0) is the Shapely idiom for cleaning up
            # self-intersections that occasionally show up in OSM data.
            poly = poly.buffer(0)
        if poly.is_empty or poly.area <= 0.0:
            # Identical or collinear vertices: buffer(0) leaves an empty
            # geometry (no corners to read below).
            return _segment_ombr(self.polygon_xy_m)
        # Shapely's ``oriented_envelope`` GEOS ufunc trips benign numpy
        # divide-by-zero / invalid-value floating-point flags on
        # axis-aligned footprints (the OMBR of an axis-aligned rectangle
        # is the rectangle itself; the returned geometry is correct).
        # Silence only that specific ``RuntimeWarning`` here so it does
        # not clutter a caller's — or pytest's — warning summary.
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="(divide by zero|invalid value) encountered",
                category=RuntimeWarning,
            )
            mrr = poly.minimum_rotated_rectangle
        coords = list(mrr.exterior.coords)
        # ``minimum_rotated_rectangle`` always returns five coords
        # (closed ring). The four sides connect coords[i] -> coords[i+1].
        # Pick the longer side direction as the OMBR long axis.
        import math as _math

        x0, y0 = coords[0]
        x1, y1 = coords[1]
        x2, y2 = coords[2]
        len_a = _math.hypot(x1 - x0, y1 - y0)
        len_b = _math.hypot(x2 - x1, y2 - y1)
        angle_a = _axis_angle_deg(x1 - x0, y1 - y0)
        angle_b = _axis_angle_deg(x2 - x1, y2 - y1)
        if abs(len_a - len_b) <= _SQUARE_RTOL * max(len_a, len_b):
            # A square: both sides are "the long axis". Pick the axis
            # closest to +x (ties at ±45° go to +45°), so the result does
            # not depend on GEOS's vertex order (10.39).
            angle = min((angle_a, angle_b), key=lambda a: (abs(a), -a))
            dx = dy = max(len_a, len_b)
        elif len_a > len_b:
            angle, dx, dy = angle_a, len_a, len_b
        else:
            angle, dx, dy = angle_b, len_b, len_a
        cx = sum(c[0] for c in coords[:4]) / 4.0
        cy = sum(c[1] for c in coords[:4]) / 4.0
        return ((cx, cy), (dx, dy), angle)


_SQUARE_RTOL = 1e-9
"""Relative side-length difference below which an OMBR counts as a square."""


def _segment_ombr(
    points: "list[Point2D]",
) -> tuple[tuple[float, float], tuple[float, float], float]:
    """OMBR of vertices without area: the segment covering them.

    The axis runs between the two vertices farthest apart (found from the
    first vertex and then from the farthest one); the side ``dx`` is the
    extent of the projections on that axis and ``dy`` the extent across
    it (0 for exactly collinear vertices). A single point gives
    ``((x, y), (0, 0), 0.0)``.
    """
    x0, y0 = points[0]
    a = max(points, key=lambda p: math.hypot(p[0] - x0, p[1] - y0))
    b = max(points, key=lambda p: math.hypot(p[0] - a[0], p[1] - a[1]))
    length = math.hypot(b[0] - a[0], b[1] - a[1])
    if length == 0.0:
        return (float(x0), float(y0)), (0.0, 0.0), 0.0
    ux, uy = (b[0] - a[0]) / length, (b[1] - a[1]) / length
    along = [(p[0] - a[0]) * ux + (p[1] - a[1]) * uy for p in points]
    across = [-(p[0] - a[0]) * uy + (p[1] - a[1]) * ux for p in points]
    t_mid = 0.5 * (min(along) + max(along))
    n_mid = 0.5 * (min(across) + max(across))
    centre = (a[0] + t_mid * ux - n_mid * uy, a[1] + t_mid * uy + n_mid * ux)
    size = (max(along) - min(along), max(across) - min(across))
    return centre, size, _axis_angle_deg(ux, uy)


def _axis_angle_deg(ux: float, uy: float) -> float:
    """Direction angle of the axis ``(ux, uy)`` in degrees, in ``(-90, 90]``.

    An axis has no sense of direction, so angles 180° apart are the same
    axis; the representative in ``(-90, 90]`` is returned.
    """
    import math as _math

    angle = _math.degrees(_math.atan2(uy, ux))
    while angle > 90.0:
        angle -= 180.0
    while angle <= -90.0:
        angle += 180.0
    return angle
