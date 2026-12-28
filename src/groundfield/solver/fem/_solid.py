"""Three-dimensional conforming model of arbitrary electrodes (private).

Part B of user decision Q37 (scope of 2026-11-15): every world that the
axisymmetric model (:mod:`groundfield.solver.fem._axisymmetric`) cannot
hold — strips, polylines, stars, meshes, grids, rods and rings side by
side, several clusters, galvanic distributed conductors — is solved in
three dimensions. The soil is meshed with linear tetrahedra
(:mod:`groundfield.solver.fem._mesh3d`: an isotropic bisection mesh, no
interface is a mesh plane; the elements a layer interface cuts are
partially penalised immersed elements), the electrodes enter as smoothed
line sources along their wire axes with an analytic radius correction
(:mod:`groundfield.solver.fem._wires3d`), a concrete shell either as its
per-length coefficient (each wire its own shell, ADR-0012) or — with
``concrete_resistivity`` — resolved as a volume of concrete around the
wire (user decision Q40), and the port conductance matrix comes from one
conjugate-gradient solve per port (:mod:`groundfield.solver.fem._assembly3d`).
Every electrode is one port, every leaking piece of a galvanic distributed
conductor one more; the network around them is the shared pipeline's
(:mod:`groundfield.solver.fem._network`).

Two nested meshes (the second the uniform refinement of the first) give
the port conductance matrix twice; it is extrapolated to zero mesh size
with the second order of linear elements, and the relative difference
between the extrapolated and the finer level is the error estimate
(``metadata["fem_error_estimate"]``, the largest over the diagonal
entries), as in the axisymmetric model; ``metadata["fem_error_estimate_transfer"]``
is the same for the transfer entries (:func:`transfer_estimate`, audit
W4R2B-05). With the ratio $r$ of the two levels' errors the extrapolated
value errs by $e_1(4 - r)/3$ and the estimate is $e_1(r - 1)/3$: a bound
while $r \\ge 2.5$ (rods run at 3.3 … 4.4, rings at 3.0 … 3.4; evidence
``f04`` of stream fw4fem3d), no bound for resolved concrete, which
converges at first order (audit W4B-02).

Before anything is meshed the solve checks the display segments against
``Engine.max_segments``, the number of ports against
``FemOptions.max_ports_3d`` (default :data:`MAX_PORTS_3D`; audit W4B-08),
the source radius (:func:`source_radius`: every disc in the soil and, but for
the crossing of an interface, in one layer, wires that run beside each other at
least 1.5 source radii apart; audits W4R2B-03, W4R2A-01) and the metal radius of resolved concrete
(:func:`_check_resolved_metal`, audit W4R2B-04).

The model needs the optional ``fem3d`` extra (``scikit-fem`` and
``pyamg``); without it the solve raises :class:`ImportError` naming the
extra.
"""

from __future__ import annotations

import math
import sys
import time
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from groundfield.solver._layered import as_layer_stack
from groundfield.solver.fem._ports import EarthPorts
from groundfield.solver.fem._wires3d import (
    BUMP_ENERGY_RADIUS,
    IN_LINE_FACTOR,
    NEAR_FACTOR,
    WireModel,
    WirePiece,
    axial_quadrature,
    axis_distances,
    beside_wires,
    frames,
    radius_correction,
    straight_runs,
    systems_beyond,
    world_pieces,
)

if TYPE_CHECKING:  # pragma: no cover
    from collections.abc import Callable

    from groundfield.diagnostics import ResourceLimitError
    from groundfield.solver.engine import Engine
    from groundfield.world import World

__all__: list[str] = []

#: Import hint of the optional extra.
FEM3D_IMPORT_HINT = (
    "Backend 'fem' solves this world with its three-dimensional model, which "
    "requires the optional 'fem3d' extra (scikit-fem, pyamg). Install with "
    "'pip install groundfield[fem3d]' or 'poetry install --extras fem3d'."
)

#: Default radius in m of the smoothed line sources.
DEFAULT_SOURCE_RADIUS = 0.06

#: Default growth of the 3-D mesh size per metre away from the wires.
DEFAULT_GROWTH = 0.5

#: An element that a layer interface cuts is no larger than this fraction
#: of its distance from the nearest wire.
INTERFACE_RATIO = 0.3

#: An element that a concrete prism face cuts is no larger than the
#: prism side divided by this.
PRISM_DIVISIONS = 8.0

#: Side of a square concrete prism per metre of conformal radius: a square
#: of side $s$ has the logarithmic capacity (outer conformal radius)
#: $0.59017\\,s$ (Pólya & Szegő 1951), so a circular shell of outer radius
#: $r_b$ becomes the square prism of side $r_b/0.59017$ with the same
#: resistance to the soil. The concrete between the bar and a nearly
#: equipotential prism surface ($\\rho_c \\gg \\rho$) is set by the square's
#: inner conformal radius at its centre, $0.539353\\,s = 0.9139\\,r_b$: in
#: that limit the prism's concrete is 3.8 % less resistive than the circular
#: shell (5 mm bar, 5 cm cover; audit W4B-04, evidence ``f03`` of stream
#: fw4fem3d). One side cannot match both radii; the prism keeps the outer one.
SQUARE_CONFORMAL_RADIUS = 0.5901702

#: Default of ``FemOptions.max_ports_3d``: the 3-D model refuses worlds with
#: more ports than this before meshing (audit W4B-08). Every electrode and every leaking piece of a galvanic
#: distributed conductor is a port, and every port costs one
#: conjugate-gradient solve per mesh level: 0.93 … 0.96 s per port and level
#: at 583 000 nodes of the finer mesh (a galvanic chain of 18 and 34 ports;
#: auditor W4B and evidence ``f14`` of stream fw4fem3d), growing with the
#: mesh. 100 ports are about 3 minutes of port solves at that size and about
#: 11 minutes at ``max_nodes_3d``.
MAX_PORTS_3D = 100

#: Default of ``FemOptions.max_nodes_3d`` and of :func:`solid_earth`: the node
#: count of the finer mesh above which the 3-D model refuses a world
#: (``ResourceLimitError``; about 6 GB, audit W4B-09).
MAX_NODES_3D = 2_000_000

#: Port-solve time in s per port and per node of the finer mesh, both levels
#: together (0.93 s per port and level at 583 073 nodes, auditor W4B): the
#: estimate the port refusal names.
PORT_SECONDS_PER_NODE = 2.0 * 0.93 / 583_073


def require_extra() -> None:
    """Import the optional dependencies or raise the hint."""
    try:
        import pyamg  # noqa: F401
        import skfem  # noqa: F401
    except ImportError as exc:
        raise ImportError(FEM3D_IMPORT_HINT) from exc


def _refuse(world: "World", engine: "Engine", why: str) -> None:
    from groundfield.solver.fem._guards import remedy
    from groundfield.solver.registry import BackendCapabilityError

    raise BackendCapabilityError(
        "Backend 'fem' cannot solve this world: " + why + " " + remedy(world, engine)
    )


def _peak_memory_gb() -> float:
    """Peak resident memory of the process so far in GB (``ru_maxrss``).

    ``nan`` where the :mod:`resource` module does not exist (Windows).
    """
    try:
        import resource
    except ImportError:  # pragma: no cover - Windows
        return math.nan
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return float(peak) / (2**30 if sys.platform == "darwin" else 2**20)


#: Smallest source radius in radii of the thickest bare wire: the energy
#: radius $0.5442\\,R$ exceeds 1.2 wire radii, so the correction of a bare
#: wire stays positive. The texts round it up to 2.205.
SMALLEST_RADIUS = 1.2 / BUMP_ENERGY_RADIUS

#: Smallest radial resistance per length between the metal and the disc
#: average, in units of $\\rho/(2\\pi)$ of the soil around the point. Where
#: next to nothing is left the line-source equation is ill-posed and the
#: impedance meaningless. From 0.01 to 0.2 the impedance of an encased strip
#: hardly depends on it (0.2 % in 400 and 1000 Ω·m: 1.5 m long, 5 mm bar in
#: 5 cm of 100 Ω·m concrete).
MIN_RADIAL = 0.02


def _smallest_radius(model: WireModel) -> float:
    """Smallest source radius in m that the bare wires allow (0 without any)."""
    bare = [p.radius for p in model.pieces if p.shell == 0.0]
    return SMALLEST_RADIUS * max(bare, default=0.0)


def encased_source_radius(
    model: WireModel,
    interfaces: list[float],
    rhos: np.ndarray,
    radial: "Callable[[float], np.ndarray]",
    too_fine: "Callable[[float], bool]",
    finest: float = 0.0,
) -> float:
    """Smallest source radius in m that the encased wires allow, 0 without any.

    The soil sees an encased wire at its outer shell radius $r_b$. The
    correction $\\frac{\\rho}{2\\pi}\\ln(r_\\eta/r_b)$ is negative for an energy
    radius $r_\\eta$ inside the shell and outweighs the shell coefficient $C$
    in resistive soil: the metal would be coupled to the soil by a negative
    resistance. A straight wire keeps :data:`MIN_RADIAL` at
    $R = \\frac{r_b}{0.5442}\\exp(0.02 - 2\\pi C/\\rho)$. At corners, crossings
    and star centres the corrections of several wires add up; there the
    radius is searched up to that of a bare wire of radius $r_b$, whose
    correction is positive everywhere. One radius serves the whole world and a
    larger one resolves the bare wires near a layer interface less well, so it
    is taken no larger than needed.

    Parameters
    ----------
    model, interfaces, rhos
        The wires, the interface depths in m and the layer resistivities in
        Ω·m, top down.
    radial
        Radial resistance at every axial point in units of $\\rho/(2\\pi)$ for a
        source radius in m (:func:`radial_resistance`).
    too_fine
        Whether the mesh for a source radius in m is refused as too large. The
        search is left out where even the widest source is refused.
    finest
        Smallest radius in m to look at, the one of the node limit.
    """
    straight = widest = 0.0
    depths = np.asarray(interfaces, dtype=float)
    for p in model.pieces:
        if p.shell <= 0.0:
            continue
        lo, hi = sorted((float(p.start[2]), float(p.end[2])))
        first = int(np.searchsorted(depths, lo, side="right"))
        last = int(np.searchsorted(depths, hi, side="right"))
        rho = float(np.max(rhos[first : last + 1]))
        inside = math.exp(MIN_RADIAL - 2.0 * math.pi * p.shell / rho)
        straight = max(straight, p.radius / BUMP_ENERGY_RADIUS * inside)
        widest = max(widest, SMALLEST_RADIUS * p.radius)
    if widest == 0.0:
        return 0.0
    low = max(finest, _smallest_radius(model), straight)
    if low >= widest or too_fine(widest) or _couples(radial(low)):
        return low
    while widest > 1.01 * low:
        r = math.sqrt(low * widest)
        if _couples(radial(r)):
            widest = r
        else:
            low = r
    return widest


def _couples(relative: np.ndarray) -> bool:
    """Whether every axial point keeps :data:`MIN_RADIAL` (to round-off)."""
    return bool(np.min(relative) >= MIN_RADIAL * (1.0 - 1e-6))


#: A free end of a bare wire a vertical distance $d$ beyond an interface, in a more
#: conductive layer, reads too high a resistance. The error of the straight wire
#: alone is about $(R/d)\\,F\\,(A\\,K\\,s^2 + B\\sqrt a\\,(c - 1)(1 - s^2))$ with
#: the share $F$ of its current that leaves beyond the interface, the ratio $c$ of
#: the resistivities, $K = (c - 1)/(c + 1)$, the wire radius $a$ and the slope $s$
#: of the wire (1: vertical). $A$: the smoothed source does not resolve the
#: crowding of the current at the tip (vertical rods against the axisymmetric
#: model). $B$ in m$^{-1/2}$: the disc of a sloping wire feeds a part of the
#: current into the resistive layer (sloping leads against the thin wire, $c$ =
#: 2 … 100, $a$ = 2 … 25 mm).
SHORT_END_CROWDING = 0.037
SHORT_END_STRADDLING = 0.018
#: Estimated error from which a short end warns, and from which the message calls
#: it 10 % or more.
SHORT_END_LIMIT = 0.01
SHORT_END_LARGE = 0.07
#: Wire radii in m for which the message quotes the estimate as a size.
SHORT_END_RADII = (0.004, 0.020)
#: An end goes on, and is none, where the wires it meets have this many times the
#: length of its own wire beyond the interface.
CONTINUED_FACTOR = 2.5
#: The source radius keeps the part $B$ of the error below the first value; where
#: the bare wires or the node limit do not allow that radius, below the second.
STRADDLE_LIMIT = 0.02
STRADDLE_REFUSED = 0.07


class ShortEnd(NamedTuple):
    """A free end of a bare wire beyond an interface (:func:`short_ends`)."""

    #: Port name of the piece at the end.
    port: str
    #: Depth in m of the interface, and how far below or above it the end lies.
    interface: float
    distance: float
    #: Estimated relative error of the resistance of the straight wire alone.
    error: float
    #: The part of ``error`` that the slope of the wire adds.
    straddling: float
    #: Whether the message quotes ``error``: a vertical rod of
    #: :data:`SHORT_END_RADII` that ends in the lower of two layers.
    fitted: bool


def _end_error(
    p: WirePiece,
    tip: np.ndarray,
    far: np.ndarray,
    interfaces: list[float],
    rhos: np.ndarray,
    r_src: float,
) -> tuple[float, float, float]:
    """Estimated error of the end ``tip`` of a straight wire that ends at ``far``.

    Parameters
    ----------
    p
        The piece at the end.
    tip, far
        The end and the other end of the straight wire.
    interfaces, rhos, r_src
        As for :func:`short_ends`.

    Returns
    -------
    error, straddling, interface
        The estimated relative error (0 where none), its part from the slope
        and the depth in m of the interface that gives it.

    Notes
    -----
    Seen from every interface that the wire crosses. The end counts as lying in
    the most resistive medium within half a source radius beyond it, air above
    the surface included: where the wire all but reaches a more resistive medium
    the current leaves it sideways. The share of the current follows from the
    rod formula $\\frac{\\rho}{2\\pi L}(\\ln\\frac{4L}{a} - 1)$ of the two
    parts with $L/\\rho$ summed over the layers.
    """
    z, z_far = float(tip[2]), float(far[2])
    found = (0.0, 0.0, math.nan)
    cuts = [h for h in interfaces if min(z, z_far) < h < max(z, z_far)]
    outside = z + math.copysign(0.5 * r_src, z - z_far)
    if not cuts or outside <= 0.0:
        return found
    if z > z_far:
        cuts.reverse()
    # length along the wire and resistivity of its stretches, from the tip on
    marks = np.array([z, *cuts, z_far])
    whole = float(np.linalg.norm(tip - far))
    part = whole * np.abs(np.diff(marks) / (z - z_far))
    rho = rhos[np.searchsorted(interfaces, 0.5 * (marks[1:] + marks[:-1]))]
    first, last = np.searchsorted(interfaces, sorted((z, outside)))
    at_tip = max(float(rho[0]), float(rhos[first : last + 1].max()))
    flat = 1.0 - min(1.0, ((z - z_far) / whole) ** 2)
    straddling = SHORT_END_STRADDLING * math.sqrt(p.radius) * flat
    # (at the smallest source radius a quarter of the crowding error is left)
    left = min(1.0, max(0.0, (r_src / p.radius - 1.9) / 1.1))
    crowding = SHORT_END_CROWDING * (1.0 - flat) * left

    def conductance(stretch: slice, floor: float = 0.0) -> float:
        length = max(float(part[stretch].sum()), p.radius)
        log = math.log(4.0 * length / p.radius) - 1.0
        return float((part[stretch] / np.maximum(rho[stretch], floor)).sum()) / log

    for k, h in enumerate(cuts, start=1):
        c = float(rho[k]) / at_tip
        if c <= 1.0:
            continue
        beyond = slice(0, k)
        total = conductance(beyond) + conductance(slice(k, None))
        share = conductance(beyond, at_tip) / total
        scale = r_src / max(abs(z - h), p.radius) * share
        crowd = scale * crowding * (c - 1.0) / (c + 1.0)
        straddle = scale * straddling * (c - 1.0)
        found = max(found, (crowd + straddle, straddle, float(h)))
    return found


def _length_beyond(model: WireModel, mask: np.ndarray, h: float, side: float) -> float:
    """Length in m of the pieces ``mask`` below (``side`` 1) or above (-1) ``h``."""
    pieces = [p for p, chosen in zip(model.pieces, mask, strict=True) if chosen]
    z = side * (np.array([(p.start[2], p.end[2]) for p in pieces]) - h)
    low, high = z.min(axis=1), z.max(axis=1)
    level = high - low < 1e-12
    share = np.clip(high, 0.0, None) - np.clip(low, 0.0, None)
    share = np.where(level, high > 0.0, share / np.where(level, 1.0, high - low))
    return float(share @ np.array([p.length for p in pieces]))


def _wire_ends(
    model: WireModel, interfaces: list[float], rhos: np.ndarray, r_src: float
) -> list[ShortEnd]:
    """The ends of :func:`short_ends` with any estimated error."""
    if not interfaces:
        return []
    runs = straight_runs(model)
    out = []
    for label in np.unique(runs):
        own = runs == label
        members = np.nonzero(own)[0]
        axis = model.pieces[members[0]].direction
        tips = np.array([(model.pieces[k].start, model.pieces[k].end) for k in members])
        along = tips @ axis
        t = int(np.argmin(along)), int(np.argmax(along))
        ends = [(members[i // 2], tips[i // 2, i % 2]) for i in t]
        for (k, tip), (_, far) in (ends, ends[::-1]):
            p = model.pieces[k]
            if p.shell > 0.0:
                continue
            error, straddling, h = _end_error(p, tip, far, interfaces, rhos, r_src)
            if error <= 0.0:
                continue
            reach = [max(p.radius, q.radius) * (1.0 + 1e-9) for q in model.pieces]
            met = (axis_distances(model, tip) <= np.array(reach)) & ~own
            if np.any(met):
                side = math.copysign(1.0, tip[2] - h)
                labels = systems_beyond(model, h, side, ~own)
                met = np.isin(labels, labels[met]) & ~own
                further = _length_beyond(model, met, h, side)
                if further >= CONTINUED_FACTOR * _length_beyond(model, own, h, side):
                    continue
            distance = abs(float(tip[2]) - h)
            vertical = abs(float(axis[2])) > 1.0 - 1e-9
            if vertical and distance <= p.radius * (1.0 + 1e-9):
                continue
            fitted = bool(
                vertical
                and tip[2] > far[2]
                and len(interfaces) == 1
                and SHORT_END_RADII[0] <= p.radius <= SHORT_END_RADII[1]
            )
            name = model.names[p.port]
            out.append(ShortEnd(name, h, distance, error, straddling, fitted))
    return out


def short_ends(
    model: WireModel, interfaces: list[float], rhos: np.ndarray, r_src: float
) -> list[ShortEnd]:
    """Free ends of bare wires a short way inside a more conductive layer.

    Pieces on one axis line that touch end to end are one wire here, whatever
    electrode they belong to: a rod cut at the interface has the same end as
    the rod in one piece.

    Parameters
    ----------
    model
        The wires.
    interfaces, rhos
        Interface depths in m and layer resistivities in Ω·m, top down.
    r_src
        Source radius in m.

    Returns
    -------
    list of ShortEnd
        The ends with an estimated error of :data:`SHORT_END_LIMIT` or more.
        Left out are ends where the current goes on into wires that they meet,
        directly or through others (:data:`CONTINUED_FACTOR`), ends of vertical
        wires within one wire radius of the interface, which have an
        :class:`~groundfield.solver.InterfaceContactWarning` of their own, and
        encased wires, whose shell evens out the current: their error does not
        follow the estimate.
    """
    return [
        end
        for end in _wire_ends(model, interfaces, rhos, r_src)
        if end.error >= SHORT_END_LIMIT
    ]


def _round_up(x: float, digits: int = 3) -> float:
    """``x`` rounded up to ``digits`` significant digits (for advised values)."""
    step = 10.0 ** (math.floor(math.log10(x)) - digits + 1)
    return float(f"{math.ceil(x / step * (1.0 - 1e-12)) * step:.{digits}g}")


def _warn_short_ends(
    hits: list[ShortEnd],
    r_src: float,
    advised: float | None,
    finer: bool,
    two_layers: bool,
) -> None:
    """Emit :class:`InterfaceContactWarning` for :func:`short_ends`.

    Parameters
    ----------
    hits, r_src
        The ends and the source radius in m of the solve.
    advised
        A source radius in m that brings every error below
        :data:`SHORT_END_LIMIT`, ``None`` where none is named.
    finer
        Whether this world solves with half the source radius.
    two_layers
        Whether the soil has two layers, which ``image_2layer`` solves.
    """
    from groundfield.solver._guards import InterfaceContactWarning
    from groundfield.solver.registry import warn_external

    worst = max(hits, key=lambda hit: hit.error)
    n = len(hits)
    if worst.fitted:
        size = f"comes out about {100.0 * worst.error:.2g} %"
    elif worst.error < SHORT_END_LARGE:
        size = "can come out some per cent"
    else:
        size = "can come out 10 % or more"
    way_out = "Use the axisymmetric model where it applies (rods and rings on one axis)"
    if two_layers and worst.straddling > 0.0:
        way_out = (
            "Use backend='mom' or 'image_2layer' with pieces of at most 0.5 m "
            "(Conductor.discretize_segment_length)"
        )
    if advised is not None:
        way_out += (
            f", or FemOptions.source_radius = {advised:.3g}, which refines the mesh "
            f"and brings the error to about {100.0 * SHORT_END_LIMIT:g} % or less"
        )
    elif finer:
        way_out += (
            ", or a smaller FemOptions.source_radius, which refines the mesh and "
            "reduces the error"
        )
    warn_external(
        f"Backend 'fem': {n} wire end{'s' if n != 1 else ''} of the "
        f"three-dimensional model reach{'' if n != 1 else 'es'} only a short way "
        f"into a more conductive layer (e.g. {_owner(worst.port)}: "
        f"{worst.distance:.3g} m beyond the interface at {worst.interface:.6g} m). "
        "The model spreads the current over a disc of the source radius "
        f"({r_src:.3g} m) and does not resolve its crowding at the end: the "
        "resistance of the whole straight wire, taken alone, "
        f"{size} too high, which fem_error_estimate does not cover. {way_out}.",
        InterfaceContactWarning,
    )


class _Room(NamedTuple):
    """The disc of a wire that leaves the least room for the source radius."""

    #: Largest source radius in m that fits.
    limit: float
    #: Where the wire lies, for the messages.
    where: str


def _disc_room(
    model: WireModel,
    interfaces: list[float],
    rhos: np.ndarray,
    r_src: float,
    prisms_side: float | None = None,
    finest: float = 0.0,
) -> _Room:
    """Largest source radius whose discs stay in the soil and in one layer.

    0.8 times the depth of every straight wire that is not vertical and its
    gap to every interface it does not cross, over the vertical reach
    $\\sqrt{1 - d_z^2}$ of a disc perpendicular to it. Where a wire crosses an
    interface its disc lies in both layers: a sloping end in a more conductive
    layer limits the radius to the one that keeps the error below
    :data:`STRADDLE_LIMIT`, estimated for the source radius ``r_src``. Where that
    is smaller than the bare wires or ``finest`` in m (the node limit and the
    encased wires) allow, the smallest radius they allow does up to
    :data:`STRADDLE_REFUSED` (:func:`short_ends` warns). Pieces on
    one axis line that touch end to end are one straight wire: a bare conductor
    is cut at the interface, and the cut is no wire end. A vertical wire (a
    rod) has a horizontal disc, which reaches no interface: its ends near one
    are the dispatch's ``InterfaceContactWarning`` (audit W4R2A-03). Within
    concrete prisms of side ``prisms_side`` in m at most 0.45 sides.
    """
    room = _Room(math.inf, "")
    if prisms_side is not None:
        room = _Room(
            0.45 * prisms_side,
            f"the thinnest concrete prism is {prisms_side:.3g} m wide",
        )
    z = np.array([(p.start[2], p.end[2]) for p in model.pieces], dtype=float)
    runs = straight_runs(model) if interfaces else np.arange(len(z))
    for k, p in enumerate(model.pieces):
        f = math.sqrt(max(0.0, 1.0 - float(p.direction[2]) ** 2))
        if f < 1e-12:
            continue
        run = z[runs == runs[k]]
        z_lo, z_hi = float(run.min()), float(run.max())
        near = [(z_lo, "the soil surface")]
        near += [
            (min(abs(h - z_lo), abs(h - z_hi)), f"the layer interface at {h:.6g} m")
            for h in interfaces
            if not z_lo < h < z_hi
        ]
        gap, what = min(near)
        if 0.8 * gap / f < room.limit:
            where = f"{_owner(model.names[p.port])} lies too close to {what}"
            room = _Room(0.8 * gap / f, f"{where} ({gap:.3g} m)")
    smallest = _smallest_radius(model)
    for end in _wire_ends(model, interfaces, rhos, r_src):
        if end.straddling <= 0.0:
            continue
        limit = r_src * STRADDLE_LIMIT / end.straddling
        coarsest = limit * STRADDLE_REFUSED / STRADDLE_LIMIT
        for possible in (max(smallest, finest), smallest):
            if limit < possible <= coarsest:
                limit = possible
        if limit < room.limit:
            room = _Room(
                limit,
                f"{_owner(end.port)} ends only {end.distance:.3g} m beyond the layer "
                f"interface at {end.interface:.6g} m",
            )
    return room


def radial_resistance(
    model: WireModel,
    r_src: float,
    spacing: float,
    interfaces: list[float],
    rhos: np.ndarray,
    rho_c: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Radial resistance per length $C_\\mathrm{w}$ at every axial point.

    Lays the axial quadrature of ``model`` and adds the shell coefficients to
    the radius correction
    (:func:`~groundfield.solver.fem._wires3d.radius_correction`).

    Parameters
    ----------
    model
        The wires; receives its axial quadrature.
    r_src, spacing
        Source radius and longest axial cell in m.
    interfaces, rhos
        Interface depths in m and layer resistivities in Ω·m, top down.
    rho_c
        Concrete resistivity in Ω·m where the concrete is resolved as a
        volume: the correction then runs from the metal radius, in concrete.

    Returns
    -------
    coefficient, relative
        $C_\\mathrm{w}$ in Ω·m, and in units of $\\rho/(2\\pi)$ of the medium
        around the point (:data:`MIN_RADIAL`).
    """
    axial_quadrature(model, spacing, interfaces)
    depths = np.asarray(interfaces, dtype=float)
    rho_q = rhos[np.searchsorted(depths, model.points[:, 2], side="right")]
    shell = np.array([p.shell for p in model.pieces])
    r_eta = BUMP_ENERGY_RADIUS * r_src
    near = NEAR_FACTOR * r_src
    if rho_c is None:
        out = shell[model.piece] + radius_correction(model, r_eta, rho_q, near)
        return out, 2.0 * math.pi * out / rho_q
    ra = np.array([p.radius for p in model.pieces]) * np.exp(
        -2.0 * math.pi * shell / rho_c
    )
    metal = [
        p if p.shell == 0.0 else replace(p, radius=float(ra[i]), shell=0.0)
        for i, p in enumerate(model.pieces)
    ]
    resolved = WireModel(model.names, metal, model.points, model.weights, model.piece)
    rho_q = np.where(shell[model.piece] > 0.0, rho_c, rho_q)
    out = radius_correction(resolved, r_eta, rho_q, near)
    return out, 2.0 * math.pi * out / rho_q


def _refuse_inside_shell(
    world: "World",
    engine: "Engine",
    name: str,
    p: WirePiece,
    r_src: float,
    requested: float | None,
    needed: float,
    limited: str | None,
) -> None:
    """Refuse an encased wire that the source radius couples too weakly.

    Parameters
    ----------
    name, p
        Port name and piece of the encased wire.
    r_src, requested
        Source radius in m of the solve, and the one asked for, if any.
    needed
        A source radius in m at which every encased wire couples.
    limited
        What keeps the source radius below ``needed``, ``None`` where nothing
        does and the default solves the world.
    """
    what = (
        f"the smoothed source of {_owner(name)} (source radius {r_src:.3g} m) "
        f"lies inside its concrete shell of {p.radius:.3g} m radius, and in this "
        "resistive soil the correction for it uses up the shell coefficient "
        f"of {p.shell:.3g} Ohm m"
    )
    if limited is None:
        # The default radius solves the world: the refused one was asked for.
        assert requested is not None
        raise ValueError(
            f"FemOptions.source_radius = {float(requested):.4g} m is too small: "
            f"{what}. Use source_radius >= {_round_up(needed):.3g} m or leave it "
            "at None."
        )
    _refuse(
        world,
        engine,
        f"in its three-dimensional model {what}. A source radius of "
        f"{_round_up(needed):.3g} m would do, but {limited}.",
    )


def source_radius(
    world: "World",
    engine: "Engine",
    model: WireModel,
    interfaces: list[float],
    requested: float | None,
    prisms_side: float | None,
    notes: list[str] | None = None,
    finest: float = 0.0,
    shells: float = 0.0,
) -> float:
    """Radius $R$ of the smoothed line sources, or a refusal.

    The default is :data:`DEFAULT_SOURCE_RADIUS`, at least
    :data:`SMALLEST_RADIUS` (2.205) bare wire radii (the energy radius
    $0.544\\,R$ must exceed the wire radius) and at least ``shells``, the
    radius in m that the encased wires need (:func:`encased_source_radius`). The
    disc of a wire must stay in the soil and in its layer, and a sloping wire that
    ends a little beyond an interface takes a smaller one, where possible not
    below ``shells`` and ``finest``, the radius in m of the node limit
    (:func:`_disc_room`). Wires that run beside each other
    (:func:`~groundfield.solver.fem._wires3d.beside_wires`: side by side
    within 30° of parallel, an arm of the same polyline folded back, a wire
    within the reach of another over its whole length) stay at least
    :data:`~groundfield.solver.fem._wires3d.NEAR_FACTOR` $= 1.5$ source radii
    apart, two wires end to end in line with a gap at least
    :data:`~groundfield.solver.fem._wires3d.IN_LINE_FACTOR` $= 5$: $R$ is at
    most their axis distance over 1.5, or their gap over 5 (audits W4R2B-03,
    W4R2A-01, W4R3B-01). Wires that meet at 10° or more — junctions,
    corners, a V or a branch, a rod on a ring, a rod cut into touching
    pieces — and crossings at more than 30° are left alone (audit W4R3B-02);
    wires that meet at less than 10° run beside each other. One $R$
    serves the whole world: the disc quadrature, the energy radius of the
    radius correction and the mesh size around the wires all use it, so the
    tightest limit refines the mesh everywhere (``notes`` receives the
    reason). The smallest $R$ is 2.205 radii of the thickest bare wire of the
    world, wherever that wire lies: wires that run beside each other closer
    than 3.3 such radii, axis to axis, or lie end to end closer than 11, are
    refused before meshing (audit W4R3B-05).
    """
    # (its value to round-off: a radius exactly at the limit is taken)
    a_bare = _smallest_radius(model) / SMALLEST_RADIUS
    smallest = SMALLEST_RADIUS * a_bare * (1.0 - 1e-9)
    if requested is not None and float(requested) < smallest:
        works = _round_up(max(smallest, shells), 4)
        raise ValueError(
            f"FemOptions.source_radius = {float(requested):.4g} m is too small for "
            f"the bare wires of radius {a_bare:.4g} m: the smoothed source must "
            f"reach beyond the wire, source_radius >= {works:.4g} m."
        )
    r = (
        float(requested)
        if requested is not None
        else max(DEFAULT_SOURCE_RADIUS, _smallest_radius(model), shells)
    )
    rhos = np.asarray(as_layer_stack(world.soil).rhos, dtype=float)
    room = _disc_room(model, interfaces, rhos, r, prisms_side, max(finest, shells))
    if room.limit < r:
        r = room.limit
        if notes is not None:
            notes.append(
                f"the source radius was limited to {r:.3g} m because {room.where}"
            )
    # (the cost grows with 1/reach; a longer reach finds the same closest wires)
    close = beside_wires(model, NEAR_FACTOR * max(r, 1e-3))
    # (a configuration exactly at its distance, to round-off, keeps R)
    if close is not None and close.limit < r * (1.0 - 1e-9):
        r = close.limit
        where = _beside_text(model, close)
        if close.kind == "in line":
            rule = (
                f"wires that lie end to end stay {IN_LINE_FACTOR:g} source radii apart"
            )
            why = (
                "closer, the smoothed sources at their facing ends do not resolve "
                "the transfer resistance between them: up to 1.18 times its "
                "estimate at 3 radii, twice at 1.5"
            )
        else:
            rule = f"wires that run beside each other stay {NEAR_FACTOR:g} source radii apart"
            why = (
                "closer, the disc of each wire's smoothed source reaches the other "
                "wire, and the radius correction has no term for it"
            )
        if notes is not None:
            notes[:] = [
                f"the source radius was limited to {r:.3g} m because {where}, "
                f"and {rule}"
            ]
        if r < smallest:
            _refuse(
                world,
                engine,
                f"its three-dimensional model keeps {rule.replace(' stay ', ' at least ')} "
                f"({why}), and {where}: the source radius would be {r:.3g} m, below "
                f"the {smallest:.3g} m that its bare wires of radius {a_bare:.3g} m "
                "need. Space the wires farther apart, or solve the world with an "
                "integral backend.",
            )
    if r < smallest or r <= 0.0:
        need = (
            f", below the {smallest:.3g} m that the bare wires of radius "
            f"{a_bare:.3g} m need"
        )
        _refuse(
            world,
            engine,
            "its three-dimensional model spreads each wire over a disc that must "
            f"lie in the soil and in one layer, and {room.where}: the source "
            f"radius would be {r:.3g} m{need if smallest else ''}. Move the wire, or "
            "use an axisymmetric world (rods on one axis, rings around it).",
        )
    return r


#: Gigabytes that a solve adds per node of the finer mesh.
GB_PER_NODE = 2.9e-6
#: Node limit under which a refusal looks for its reason besides the node limit
#: (3 TB).
_ANY_NODES = 10**9


@dataclass(frozen=True)
class _RadiusChoice:
    """Source radius of a world, with every check that needs no mesh.

    One object per set of options: a refusal tries others and names only the
    ones that solve the world. ``rho_c`` in Ω·m where the concrete is resolved as
    a volume, ``prisms_side`` in m the side of its thinnest prism, ``requested``
    in m the source radius asked for, ``shells`` in m the one that the encased
    wires need if it is known; the others as in :func:`solid_earth`.
    """

    world: "World"
    engine: "Engine"
    model: WireModel
    interfaces: list[float]
    rhos: np.ndarray
    rho_c: float | None
    prisms_side: float | None
    requested: float | None
    growth: float
    refinement: int
    extrapolate: bool
    max_nodes: float
    shells: float | None = None

    @property
    def halvings(self) -> int:
        """Cells of the finer mesh along an edge of the background mesh."""
        return 2 ** (self.refinement + int(self.extrapolate))

    def radial(self, r: float) -> tuple[np.ndarray, np.ndarray]:
        """:func:`radial_resistance` for the source radius ``r`` in m."""
        spacing = 0.5 * r / self.halvings
        return radial_resistance(
            self.model, r, spacing, self.interfaces, self.rhos, self.rho_c
        )

    def nodes(self, r: float) -> int:
        """Predicted nodes of the finer mesh for the source radius ``r`` in m.

        A built mesh has up to 1.13 times as many, a coarse one (``source_radius``
        0.5, ``growth`` 1.0, 120 and 200 m of wire in layered soil) up to 1.5 times.
        """
        from groundfield.solver.fem._mesh3d import predicted_nodes

        length = self.model.total_length
        return predicted_nodes(length, 0.5 * r, self.growth, r) * self.halvings**3

    def by_geometry(self) -> float:
        """Source radius in m of the geometry alone, whatever nodes it takes."""
        return source_radius(
            self.world,
            self.engine,
            self.model,
            self.interfaces,
            self.requested,
            self.prisms_side,
        )

    def _finest(self) -> float:
        """Source radius in m that is predicted to take 0.8 of the node limit."""
        low, high = 1e-4, DEFAULT_SOURCE_RADIUS
        if self.nodes(high) > 0.8 * self.max_nodes:
            return high
        while high > 1.01 * low:
            r = math.sqrt(low * high)
            if self.nodes(r) > 0.8 * self.max_nodes:
                low = r
            else:
                high = r
        return high

    def _checked(self) -> tuple[float, list[str], float]:
        """Source radius in m, what limits it, and the one the encased wires need.

        The coupling of the encased wires counts within the node limit only: a
        mesh above it is refused before every axial point is looked at.
        """
        finest = self._finest()
        shells = 0.0
        if self.shells is not None:
            shells = max(finest, self.shells) if self.shells else 0.0
        elif self.rho_c is None:
            shells = encased_source_radius(
                self.model,
                self.interfaces,
                self.rhos,
                lambda r: self.radial(r)[1],
                lambda r: self.nodes(r) > self.max_nodes,
                finest,
            )

        def radius(requested: float | None) -> tuple[float, list[str]]:
            notes: list[str] = []
            r = source_radius(
                self.world,
                self.engine,
                self.model,
                self.interfaces,
                requested,
                self.prisms_side,
                notes=notes,
                finest=finest,
                shells=shells,
            )
            return r, notes

        r, notes = radius(self.requested)
        if self.rho_c is not None:
            _check_resolved_metal(self.world, self.engine, self.model, self.rho_c, r)
        if self.nodes(r) > self.max_nodes:
            return r, notes, shells
        relative = self.radial(r)[1]
        if not _couples(relative):
            worst = self.model.pieces[self.model.piece[int(np.argmin(relative))]]
            default, limited = radius(None)
            works = _couples(self.radial(default)[1])
            _refuse_inside_shell(
                self.world,
                self.engine,
                self.model.names[worst.port],
                worst,
                r,
                self.requested,
                default if works else shells,
                None if works else limited[0],
            )
        return r, notes, shells

    def solves(self) -> bool:
        """Whether the world passes every check with these options."""
        from groundfield.solver.registry import BackendCapabilityError

        try:
            r = self._checked()[0]
        except (BackendCapabilityError, ValueError):
            return False
        return self.nodes(r) <= self.max_nodes

    def choose(self) -> float:
        """Source radius in m of the solve, or a refusal with its reason."""
        from groundfield.solver.registry import BackendCapabilityError

        coarser = replace(self, extrapolate=False, max_nodes=0.8 * self.max_nodes)
        try:
            r, notes, _ = self._checked()
        except BackendCapabilityError:
            pass
        else:
            nodes = self.nodes(r)
            if nodes <= self.max_nodes:
                return r
            if not notes:
                fits = self.extrapolate and coarser.nodes(r) <= coarser.max_nodes
                raise self._too_large(nodes, notes, nodes / 0.8, fits)
        # A smaller source needs more nodes. What refuses the world at any number
        # of them is the reason ...
        trial = replace(self, max_nodes=_ANY_NODES)
        r, notes, shells = trial._checked()
        # ... and else the node limit. The smallest one that solves the world:
        limit = max(self.max_nodes, trial.nodes(r) / 64)
        while limit < trial.nodes(r) / 0.8:
            limit *= 2
            other = replace(self, max_nodes=0.8 * limit, shells=shells)
            if other.solves():
                trial = other
                r, notes, _ = trial._checked()
                break
        fits = self.extrapolate and replace(coarser, shells=shells).solves()
        raise self._too_large(trial.nodes(r), notes, limit, fits)

    def _too_large(
        self, nodes: int, notes: list[str], limit: float, coarser: bool
    ) -> "ResourceLimitError":
        """Refusal of a mesh of ``nodes`` nodes that ``limit`` allows.

        ``coarser``: ``extrapolate=False`` solves the world within the limit.
        """
        from groundfield.diagnostics import ResourceLimitError

        return ResourceLimitError(
            f"Backend 'fem': the three-dimensional mesh would have about {nodes} "
            f"nodes at its finer level, above the limit max_nodes_3d = "
            f"{self.max_nodes} (FemOptions). "
            + (f"Here {notes[0]}. " if notes else "")
            + "To solve it on purpose raise max_nodes_3d to "
            f"{_round_up(limit, 2):.0f} (about {_round_up(GB_PER_NODE * nodes, 2):g} GB)"
            + (
                " or set extrapolate=False, which fits the present limit"
                if coarser
                else ""
            )
            + (
                "; or move the wires, or use an integral backend."
                if notes
                else "; or coarsen it (FemOptions.source_radius, growth)."
            )
        )


def _owner(name: str) -> str:
    """User-facing name of a port: an electrode, or the conductor of a piece."""
    import re

    piece = re.fullmatch(r"__cond_(?P<name>.+)__seg_(?P<k>\d+)", name, re.DOTALL)
    if piece is None:
        return f"electrode '{name}'"
    return f"conductor '{piece.group('name')}' (its piece {piece.group('k')})"


def _beside_text(model: WireModel, close) -> str:
    """Where the wires of :func:`beside_wires` run beside each other."""
    a = _owner(model.names[close.port])
    b = _owner(model.names[close.other])
    d = f"{1000.0 * close.distance:.3g} mm"
    if close.kind == "around":
        return f"the whole wire of {a} lies within {d} of {b}, axis to axis"
    if close.kind == "in line":
        return f"{a} and {b} lie end to end, {d} apart without touching"
    if close.kind == "folded":
        text = f"an arm of {a} runs back beside itself {d} apart, axis to axis"
    else:
        text = f"{a} runs beside {b} {d} apart, axis to axis"
    if close.angle is not None:
        text += (
            f" (they touch at an angle of {close.angle:.3g}°, and wires that touch "
            "are left alone only where they meet at 10° or more)"
        )
    return text


def _prisms(world, engine, model: WireModel, rho_c: float):
    """Concrete prisms of the encased pieces (Q40), or a refusal."""
    from groundfield.solver.fem._mesh3d import Prism

    prisms = []
    side = None
    for p in model.pieces:
        if p.shell <= 0.0:
            continue
        d = np.abs(p.direction)
        if not np.isclose(d.max(), 1.0, rtol=0.0, atol=1e-9):
            _refuse(
                world,
                engine,
                "resolving the concrete as a volume (FemOptions.concrete_resistivity) "
                "needs straight encased wires along x, y or z; electrode "
                f"'{model.names[p.port]}' has an encased wire along "
                f"({p.direction[0]:.3g}, {p.direction[1]:.3g}, {p.direction[2]:.3g}). "
                "Leave concrete_resistivity at None (each wire its own shell).",
            )
        s = p.radius / SQUARE_CONFORMAL_RADIUS
        side = s if side is None else min(side, s)
        lo = np.minimum(p.start, p.end) - 0.5 * s
        hi = np.maximum(p.start, p.end) + 0.5 * s
        if lo[2] <= 0.0:
            _refuse(
                world,
                engine,
                f"the concrete around electrode '{model.names[p.port]}' would reach "
                "the soil surface; bury it deeper.",
            )
        prisms.append(Prism(lower=lo, upper=hi))
    del rho_c
    return tuple(prisms), side


def _display_shares(model: WireModel, segs, owner: np.ndarray):
    """Share of every axial point's current per display segment.

    Every axial point stands for its stretch of the wire axis (half an axial
    cell, ``model.intervals``). The stretch is split among the display
    segments of its port in proportion to its overlap with each, measured
    along the segment, so a display segment carries the integral of the
    leakage over its own length. (The nearest segment per point would alias
    the axial cells against the display segments: ±4 % per segment on a 1 m
    ring at 0.1 m segments.) Only the segments nearest to the stretch's
    midpoint take part (a ring's chords, the pieces of a polyline at a
    corner); a stretch that overlaps none of them goes to the nearest one.

    Returns
    -------
    point, segment, share
        Triplets: the current of axial point ``point`` times ``share`` goes
        to display segment ``segment``; the shares of a point add up to 1.
    """
    port = model.port
    mids = np.array([s.midpoint for s in segs], dtype=float)
    dirs = np.array([s.direction for s in segs], dtype=float)
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    half = 0.5 * np.array([s.length for s in segs], dtype=float)
    start = np.array([p.start for p in model.pieces])[model.piece]
    tangent = np.array([p.direction for p in model.pieces])[model.piece]
    xa = start + model.intervals[:, :1] * tangent
    xb = start + model.intervals[:, 1:] * tangent
    xm = 0.5 * (xa + xb)
    out_p, out_s, out_w = [], [], []
    for k in np.unique(port):
        rows = np.nonzero(owner == k)[0]
        pts = np.nonzero(port == k)[0]
        n_chunks = max(1, (pts.size * rows.size) // 1_000_000 + 1)
        for chunk in np.array_split(pts, n_chunks):
            rel = xm[chunk][:, None, :] - mids[rows][None, :, :]
            t = np.clip(
                np.einsum("ijk,jk->ij", rel, dirs[rows]), -half[rows], half[rows]
            )
            dist = np.linalg.norm(rel - t[:, :, None] * dirs[rows][None, :, :], axis=2)
            nearest = np.argmin(dist, axis=1)
            dmin = dist[np.arange(chunk.size), nearest]
            ta = np.einsum(
                "ijk,jk->ij", xa[chunk][:, None, :] - mids[rows][None], dirs[rows]
            )
            tb = np.einsum(
                "ijk,jk->ij", xb[chunk][:, None, :] - mids[rows][None], dirs[rows]
            )
            lo = np.maximum(np.minimum(ta, tb), -half[rows])
            hi = np.minimum(np.maximum(ta, tb), half[rows])
            overlap = np.maximum(hi - lo, 0.0)
            close = dist <= np.minimum(
                0.5 * half[rows][None, :], dmin[:, None] + 0.1 * half[rows][None, :]
            )
            overlap = np.where(close, overlap, 0.0)
            total = overlap.sum(axis=1)
            lone = total <= 0.0
            overlap[lone, nearest[lone]] = 1.0
            total[lone] = 1.0
            i, j = np.nonzero(overlap)
            out_p.append(chunk[i])
            out_s.append(rows[j])
            out_w.append(overlap[i, j] / total[i])
    return np.concatenate(out_p), np.concatenate(out_s), np.concatenate(out_w)


def transfer_estimate(r_ext: np.ndarray, r_fine: np.ndarray) -> float:
    """Error estimate of the transfer resistances (audit W4R2B-05).

    The largest relative difference of an off-diagonal entry of the port
    resistance matrix between the extrapolated and the finer level,
    $\\max_{i \\ne j} |R^\\mathrm{ext}_{ij} - R^{(1)}_{ij}| / |R^\\mathrm{ext}_{ij}|$,
    as ``fem_error_estimate`` is for the diagonal; ``NaN`` for one port (no
    transfer entry). An entry that is exactly zero is left out.
    """
    n = r_ext.shape[0]
    if n < 2:
        return math.nan
    off = ~np.eye(n, dtype=bool)
    ref = np.abs(r_ext[off])
    keep = ref > 0.0
    if not np.any(keep):
        return math.nan
    return float(np.max(np.abs(r_ext[off] - r_fine[off])[keep] / ref[keep]))


def _check_resolved_metal(
    world: "World", engine: "Engine", model: WireModel, rho_c: float, r_src: float
) -> None:
    """Refuse resolved concrete whose metal the smoothed source does not reach beyond.

    With ``concrete_resistivity`` the radius correction runs from the metal
    radius $r_a = r_b\\,e^{-2\\pi C/\\rho_c}$, and the prism caps $R$ at
    $0.45\\,s = 0.762\\,r_b$, so $r_\\eta = 0.544\\,R \\le 0.415\\,r_b$: a
    metal radius above about $0.35\\,r_b$ (a thin cover) turned the radial
    resistance non-positive and ended in a bare ``ValueError`` after meshing
    (audit W4R2B-04: a 5 mm bar with 5 mm cover). The bare-wire rule
    $r_\\eta > 1.2\\,a$ now applies to the metal radius before meshing.
    """
    worst = None
    for p in model.pieces:
        if p.shell <= 0.0:
            continue
        ra = p.radius * math.exp(-2.0 * math.pi * p.shell / rho_c)
        if not BUMP_ENERGY_RADIUS * r_src > 1.2 * ra and (
            worst is None or ra > worst[1]
        ):
            worst = (p, ra)
    if worst is None:
        return
    p, ra = worst
    _refuse(
        world,
        engine,
        "resolving the concrete as a volume (FemOptions.concrete_resistivity) "
        f"leaves electrode '{model.names[p.port]}' a metal radius of {ra:.3g} m "
        f"inside its shell of radius {p.radius:.3g} m (cover {p.radius - ra:.3g} m), "
        f"and the smoothed source of radius {r_src:.3g} m that the concrete "
        "prism allows does not reach beyond it (its energy radius must exceed "
        "1.2 metal radii). Leave concrete_resistivity at None (each wire its "
        "own shell).",
    )


def _convergence_cause(
    world: "World", contrast: float, prisms, rho_c, rhos: np.ndarray, extra_segments
) -> str:
    """The circumstances of a conjugate-gradient solve that did not converge.

    Names the layer contrast where there is one (the iterations grow with it;
    tested up to about 300), resolved concrete otherwise (it converged in 105
    iterations at a concrete-to-soil contrast of 1000, audit W4R2B-06); and
    the axisymmetric model as a remedy only for a world it accepts.
    """
    from groundfield.solver.fem._axisymmetric import NotAxisymmetric, classify

    if contrast > 1.0:
        text = (
            f"at a layer contrast of {contrast:.4g} (max rho / min rho; the model "
            "is tested up to a contrast of about 300)."
        )
    elif prisms:
        text = (
            "in homogeneous soil with resolved concrete of "
            f"{float(rho_c):g} Ohm m (a concrete-to-soil contrast of "
            f"{float(rho_c) / float(rhos[0]):.4g}; 1000 converged in 105 "
            "iterations)."
        )
    else:
        text = (
            "in homogeneous soil, where 19 … 27 iterations are the rule (they "
            "grow with a layer contrast); the mesh may be degenerate."
        )
    axisymmetric = not extra_segments
    if axisymmetric:
        try:
            classify(world)
        except NotAxisymmetric:
            axisymmetric = False
    if axisymmetric:
        text += (
            " Its axisymmetric model solves this world (rods on one vertical "
            "axis and rings around it) at any contrast "
            "(FemOptions.model='auto' or model='axisymmetric')."
        )
    return text


def solid_earth(
    world: "World",
    engine: "Engine",
    *,
    refinement: int = 0,
    extrapolate: bool = True,
    r_far_factor: float = 1000.0,
    far_field: str = "robin",
    max_nodes: int = MAX_NODES_3D,
    source_radius_m: float | None = None,
    growth: float = DEFAULT_GROWTH,
    concrete_resistivity: float | None = None,
    extra_segments=(),
    concrete_mesh: float | None = None,
    max_ports: int = MAX_PORTS_3D,
) -> EarthPorts:
    """Port model of any world in three dimensions (see the module docstring).

    Parameters
    ----------
    world, engine
        World in its local frame and the engine (``segment_length`` sets
        the display segments of the result).
    refinement
        Uniform refinements of the coarser mesh (each one halves every
        element, about eight times the nodes).
    extrapolate
        Also solve the uniform refinement of the coarser mesh and
        extrapolate the port conductance matrix (second order).
    r_far_factor
        Half-width of the truncation box in characteristic lengths, as in
        the axisymmetric model.
    far_field
        ``"robin"`` (monopole Dirichlet-to-Neumann map) or ``"dirichlet"``.
    max_nodes
        Resource limit: the node count of the finer mesh (default
        :data:`MAX_NODES_3D`, the default of ``FemOptions.max_nodes_3d``).
    source_radius_m
        Radius $R$ in m of the smoothed line sources; ``None`` takes the
        default (:func:`source_radius`).
    growth
        Growth of the mesh size per metre away from the wires.
    concrete_resistivity
        ``None``: every encased wire carries its shell coefficient $C$
        (ADR-0012, each wire its own shell). A value in Ω·m resolves the
        concrete as square prisms of that resistivity around the encased
        wires, the metal radius following from
        $C = \\frac{\\rho_c}{2\\pi}\\ln(r_b/r_a)$ (user decision Q40).
    extra_segments
        Leaking pieces of galvanic distributed conductors (one port each).
    concrete_mesh
        Private, for the overlap study of user decision Q40: build the mesh
        (prism refinement, source radius) as for resolved concrete of this
        resistivity in Ω·m but keep every wire's own shell coefficient, so
        both concrete models are compared on the same mesh.
    max_ports
        Resource limit: the number of ports (electrodes and leaking
        conductor pieces), checked before meshing (``FemOptions.max_ports_3d``,
        default :data:`MAX_PORTS_3D`).

    Raises
    ------
    ImportError
        Without the ``fem3d`` extra.
    BackendCapabilityError
        Before meshing: for a wire too close to the surface or an interface,
        for a sloping one that ends too short a way beyond an interface, for
        wires that run beside each other closer than 1.5 times the smallest
        source radius (2.205 radii of the thickest bare wire of the world;
        :func:`source_radius`) or lie end to end closer than 5 times it, for
        resolved concrete around wires that are not axis-aligned or whose metal
        radius the smoothed source would not reach beyond (a thin cover), for an
        encased wire in resistive soil that needs a larger source radius than
        the wires of the world leave room for. After meshing: when the conjugate
        gradients do not converge (high layer contrast; tested up to about 300).
    ValueError
        For a ``source_radius_m`` too small for the bare or the encased wires;
        the message names one that works.
    groundfield.diagnostics.ResourceLimitError
        Before meshing: if the display segments exceed
        ``Engine.max_segments``, the ports ``max_ports`` or the predicted
        finer mesh ``max_nodes`` nodes; after the coarser mesh is built: if
        its refinement would exceed ``max_nodes``.
    """
    require_extra()
    from groundfield.diagnostics import ResourceLimitError
    from groundfield.solver.fem import _assembly3d as asm3
    from groundfield.solver.fem import _mesh3d as mesh3
    from groundfield.solver.fem._axisymmetric import _display_segments

    t_start = time.perf_counter()
    peak_before = _peak_memory_gb()
    stack = as_layer_stack(world.soil)
    rhos = np.asarray(stack.rhos, dtype=float)
    depths = [float(d) for d in np.cumsum(stack.h)]
    # Display segments (electrodes as the integral backends cut them, a
    # conductor piece as itself): their count is checked against
    # Engine.max_segments before anything is meshed (audit W4B-08).
    segs, owner = _display_segments(world, engine, depths)
    model = world_pieces(world, extra_segments)
    n_ports = len(model.names)

    prisms: tuple = ()
    side: float | None = None
    if concrete_resistivity is not None or concrete_mesh is not None:
        prisms, side = _prisms(world, engine, model, 0.0)
    mesh_prisms = prisms
    if concrete_resistivity is None:
        prisms = ()  # concrete_mesh: refine at the prism faces only
    n_levels = 2 if extrapolate else 1
    rho_c = (
        float(concrete_resistivity)
        if prisms and concrete_resistivity is not None
        else None
    )
    choice = _RadiusChoice(
        world=world,
        engine=engine,
        model=model,
        interfaces=depths,
        rhos=rhos,
        rho_c=rho_c,
        prisms_side=side,
        requested=source_radius_m,
        growth=growth,
        refinement=refinement,
        extrapolate=extrapolate,
        max_nodes=max_nodes,
    )
    if n_ports > max_ports:
        predicted_fine = choice.nodes(choice.by_geometry())
        minutes = n_ports * PORT_SECONDS_PER_NODE * predicted_fine / 60.0
        raise ResourceLimitError(
            f"Backend 'fem': the three-dimensional model would solve {n_ports} "
            f"ports, above its limit of {max_ports} ports "
            "(FemOptions.max_ports_3d; every electrode and every leaking piece "
            "of a galvanic distributed conductor is a port, and every port one "
            "conjugate-gradient solve per mesh level: about "
            f"{minutes:.0f} minutes at the predicted {predicted_fine} nodes of the "
            "finer mesh). Coarsen the galvanic conductors "
            "(discretize_segment_length), use an integral backend "
            "(image, image_2layer, mom), or raise FemOptions.max_ports_3d to "
            "solve it on purpose."
        )
    r_src = choice.choose()
    hits = short_ends(model, depths, rhos, r_src)
    if hits:
        worst_error = max(hit.error for hit in hits)
        advised = _round_up(
            max(0.95 * r_src * SHORT_END_LIMIT / worst_error, _smallest_radius(model))
        )
        advise = (
            all(hit.fitted for hit in hits)
            and not prisms
            and advised < 0.95 * r_src
            and replace(choice, requested=advised).solves()
            and not short_ends(model, depths, rhos, advised)
        )
        finer = not prisms and replace(choice, requested=0.5 * r_src).solves()
        _warn_short_ends(
            hits, r_src, advised if advise else None, finer, len(depths) == 1
        )
    h_w = 0.5 * r_src
    h_fine = h_w / choice.halvings

    all_pts = np.concatenate([np.stack([p.start, p.end]) for p in model.pieces])
    lower, upper = all_pts.min(axis=0), all_pts.max(axis=0)
    extent = max(1.0, float(np.max(upper - lower)), float(upper[2]))
    contrast = float(rhos.max() / rhos.min())
    length = max(extent, (depths[-1] if depths else 0.0) * contrast)
    r_far = float(r_far_factor) * length
    center = np.array([0.5 * (lower[0] + upper[0]), 0.5 * (lower[1] + upper[1]), 0.0])
    inside = [d for d in depths if d < r_far]

    coefficient, relative = choice.radial(r_src)

    # Coarse mesh: isotropic background refined towards the wire axes (and
    # the interfaces and concrete prism faces near them).
    t0 = time.perf_counter()
    samples = np.concatenate(
        [
            np.linspace(p.start, p.end, max(2, math.ceil(p.length / (0.5 * h_w)) + 1))
            for p in model.pieces
        ]
    )
    bis = mesh3.background(center, r_far)
    prism_size = None if side is None else side / PRISM_DIVISIONS
    mesh3.refine_towards(
        bis,
        samples,
        h_w,
        growth,
        r_src,
        interfaces=inside,
        interface_ratio=INTERFACE_RATIO,
        prisms=mesh_prisms,
        prism_size=prism_size,
    )
    from skfem import MeshTet

    mesh = MeshTet(bis.p, bis.t.astype(np.int32))
    for _ in range(refinement):
        mesh = mesh.refined()
    n_coarse = mesh.p.shape[1]
    if extrapolate:
        n_fine = n_coarse + mesh3.edge_count(mesh.t, n_coarse)
    else:
        n_fine = n_coarse
    if n_fine > max_nodes:
        raise ResourceLimitError(
            f"Backend 'fem': the three-dimensional mesh has {n_fine} nodes at its "
            f"finer level, above the limit max_nodes_3d = {max_nodes} (FemOptions): "
            "raise max_nodes_3d above that number to solve it on purpose"
            + (" or set extrapolate=False." if extrapolate else ".")
        )
    t_mesh = time.perf_counter() - t0

    tangent = np.array([p.direction for p in model.pieces])[model.piece]
    e1, e2 = frames(tangent)
    disc, disc_w = asm3.bump_disc(r_src, 0.5 * h_fine)

    planes = [
        (0, center[0] - r_far),
        (0, center[0] + r_far),
        (1, center[1] - r_far),
        (1, center[1] + r_far),
        (2, r_far),
    ]
    sigma_layers = 1.0 / rhos
    bounds = np.concatenate([[0.0], inside, [np.inf]])
    thickness = np.diff(bounds)
    material_planes = [
        (2, float(h), 0.25 * float(min(thickness[k], thickness[k + 1])))
        for k, h in enumerate(inside)
    ]
    for q in mesh_prisms:
        assert side is not None  # the side of the thinnest of these prisms
        for axis in range(3):
            material_planes += [
                (axis, float(q.lower[axis]), 0.25 * side),
                (axis, float(q.upper[axis]), 0.25 * side),
            ]

    def box_fixed(nodes: np.ndarray) -> list[np.ndarray]:
        return [
            (nodes[0] == center[0] - r_far) | (nodes[0] == center[0] + r_far),
            (nodes[1] == center[1] - r_far) | (nodes[1] == center[1] + r_far),
            (nodes[2] == 0.0) | (nodes[2] == r_far),
        ]

    solutions, info = [], []
    for level in range(n_levels):
        t1 = time.perf_counter()
        if level:
            mesh = mesh.refined()
        t = mesh.t
        p = mesh3.snap_to_planes(mesh.p, t, material_planes, box_fixed(mesh.p))
        # The finer mesh refines the snapped coarser one (nested spaces).
        mesh = MeshTet(p, t)
        stiff = asm3.stiffness_matrix(
            p,
            t,
            np.asarray(inside, dtype=float),
            sigma_layers,
            prisms,
            None if rho_c is None else 1.0 / rho_c,
        )
        faces = mesh3.box_faces(p, t, planes)
        if far_field == "robin":
            zf = p[2, faces].mean(axis=0)
            sig_f = sigma_layers[np.searchsorted(np.asarray(inside), zf, side="right")]
            stiff = stiff + asm3.robin(p, faces, sig_f, center)
        else:
            stiff = _ground(stiff, np.unique(faces))
        candidates = mesh3.near_elements(p, t, samples, r_src + h_w)
        average = asm3.disc_average_matrix(
            p, t, model.points, e1, e2, disc, disc_w, candidates
        )
        t2 = time.perf_counter()
        try:
            sol = asm3.solve_ports_3d(
                stiff, average, model.weights, coefficient, model.port, n_ports
            )
        except asm3.ConvergenceError as exc:
            _refuse(
                world,
                engine,
                "the conjugate gradients of its three-dimensional model did not "
                f"converge for port '{model.names[exc.port]}' in "
                f"{asm3.CG_MAX_ITERATIONS} iterations "
                + _convergence_cause(
                    world, contrast, prisms, concrete_resistivity, rhos, extra_segments
                ),
            )
        solutions.append(sol)
        info.append(
            {
                "nodes": int(p.shape[1]),
                "tetrahedra": int(t.shape[1]),
                "assembly_time_s": t2 - t1,
                "solve_time_s": time.perf_counter() - t2,
                "cg_iterations": sol.iterations,
            }
        )
    g_levels = [s.conductance for s in solutions]
    g_fine = g_levels[-1]
    conductance = g_fine + (g_fine - g_levels[0]) / 3.0 if extrapolate else g_fine
    conductance = 0.5 * (conductance + conductance.T)

    # Leakage of the display segments per port volt.
    segs = list(segs) + list(extra_segments)
    owner = np.concatenate(
        [owner, np.arange(len(world.electrodes), n_ports, dtype=int)]
    )
    point, segment, share = _display_shares(model, segs, owner)
    leakage = np.zeros((len(segs), n_ports))
    np.add.at(leakage, segment, share[:, None] * solutions[-1].current[point])

    r_levels = [np.linalg.inv(g) for g in g_levels]
    r_ext = np.linalg.inv(conductance)
    diag = np.abs(np.diag(r_ext))
    estimate = float(np.max(np.abs(np.diag(r_ext) - np.diag(r_levels[-1])) / diag))
    estimate_transfer = (
        transfer_estimate(r_ext, r_levels[-1]) if extrapolate else math.nan
    )
    # Memory (audit W4B-09): what the solve added to the peak resident memory
    # of the process, and that peak itself.
    peak_after = _peak_memory_gb()
    metadata = {
        "fem_model": "3d",
        "fem_ports": list(model.names),
        "fem_port_resistance": r_ext.tolist(),
        "fem_port_resistance_levels": [r.tolist() for r in r_levels],
        "fem_refinement": int(refinement),
        "fem_extrapolated": bool(extrapolate),
        "fem_error_estimate": estimate,
        "fem_error_estimate_transfer": estimate_transfer,
        "fem_mesh": info,
        "fem_mesh_time_s": t_mesh,
        "fem_r_far": r_far,
        "fem_source_radius": r_src,
        "fem_growth": float(growth),
        "fem_concrete": "shell coefficient per wire"
        if rho_c is None
        else f"resolved, {rho_c:g} Ohm m",
        "fem_peak_memory_gb": max(0.0, peak_after - peak_before),
        "fem_process_peak_memory_gb": peak_after,
        "fem_time_s": time.perf_counter() - t_start,
        "far_field": far_field,
    }
    return EarthPorts(
        names=tuple(model.names),
        conductance=conductance,
        segment_points=np.array([s.midpoint for s in segs], dtype=float),
        segment_lengths=np.array([s.length for s in segs], dtype=float),
        segment_directions=np.array([s.direction for s in segs], dtype=float),
        segment_owner=owner,
        segment_leakage=leakage,
        metadata=metadata,
    )


def _ground(stiff, nodes: np.ndarray):
    """Dirichlet $\\varphi = 0$ on ``nodes`` (rows and columns to the identity)."""
    from scipy.sparse import diags

    keep = np.ones(stiff.shape[0])
    keep[nodes] = 0.0
    d = diags(keep)
    return (d @ stiff @ d + diags(1.0 - keep)).tocsr()
