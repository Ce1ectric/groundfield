"""Voltage error of uniform currents along rings and closed polylines.

The ``image`` family solves one uniform current per straight wire, per ring and
per piece of a conductor (user decision Q30 of 2026.11). The metal has one
potential, which such a current holds on average only: beside other wires, and
towards the corners of a long foundation, the true current per length differs
along the wire. The safety helpers estimate what that does to the voltages they
return.

Mathematical content
--------------------
The loops nearest to the feet and the wires around them are cut into pieces
:math:`i`, short where they come close to each other and at corners. With the
solved currents :math:`I_i^0`, the potential :math:`\\varphi_i` that they and all
other wires give a piece, the mean :math:`\\overline{\\varphi}_i` of it along the
solved wire and the resistance matrix :math:`G_{ij}` of the pieces (Galerkin
integrals of the line kernel, plus :math:`C / l_i` on the diagonal for a concrete
shell), the missing currents :math:`\\Delta I_i` solve

.. math::

    \\sum_j G_{ij} \\Delta I_j - \\Delta U_n
    = \\overline{\\varphi}_i - \\varphi_i , \\qquad
    \\sum_{j \\in n} \\Delta I_j = 0

for every metal net :math:`n`: the potential becomes even along each wire, the
voltages between the wires of a net stay as solved. The estimate for a touch
voltage counts the field of :math:`\\Delta I_i` at the feet and the change
:math:`\\Delta U_n` of the touched net.
"""

from __future__ import annotations

import re
from dataclasses import replace
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from groundfield.postprocess._footprint import footprint
from groundfield.solver._line_kernel import LineSegments

if TYPE_CHECKING:  # pragma: no cover
    from groundfield.soil.models import SoilModel
    from groundfield.solver.result import FieldResult
    from groundfield.world import World

__all__: list[str] = []

#: A loop counts for points up to this many of its widths away.
_REACH = 1.5
#: The wires within this many widths of a loop count with it.
_ROOM = 3.0
#: Pieces are not cut below this length in m: the feet stand on the surface,
#: about 1 m from the wire or more.
_SHORTEST = 1.0
#: No more wires than this count, the nearest ones, and more pieces than this are
#: avoided by a longer shortest piece.
_MOST_PIECES = 400
#: Image series of the estimate, which has to be cheap in a large network.
_SERIES_TOL = 1e-3

#: Names of conductors and of their pieces among the sources of a result, see
#: :func:`groundfield.solver._discretize._conductor_node_name`.
_PREFIX = "__cond_"
_PIECE = re.compile(rf"(?P<name>{_PREFIX}.*)__seg_\d+")


def is_loop(electrode) -> bool:
    """Whether the electrode is a ring or a closed polyline."""
    kind = getattr(electrode, "kind", None)
    closed = kind == "polyline" and electrode.closed and len(electrode.vertices) > 2
    return kind == "ring" or closed


class _Wires(NamedTuple):
    """Wires with one uniform current each: straight ones and rings."""

    name: np.ndarray  # electrode, or conductor with _PREFIX
    start: np.ndarray  # (W, 3) in m; the centre of a ring
    step: np.ndarray  # (W, 3) in m, start to end; 0 for a ring
    ring: np.ndarray  # radius of a ring in m, 0 for a straight wire
    length: np.ndarray  # in m
    radius: np.ndarray  # of the wire in m
    shell: np.ndarray  # concrete-shell coefficient in Ω·m
    current: np.ndarray  # complex, in A


class _Change(NamedTuple):
    """What the solved uniform currents lack."""

    pieces: LineSegments
    current: np.ndarray  # of every piece in A
    potential: dict[str, complex]  # of every electrode and junction in V


def uneven_current_change(
    result: "FieldResult",
    world: "World",
    points: np.ndarray,
    frequency_index: int,
    near: float,
    touched: str | None = None,
) -> np.ndarray:
    """Change in V of the potential at ``points`` with uneven currents.

    Against the electrode or junction ``touched``, whose potential changes too,
    or against the remote earth. Counts the loop nearest to each of the points,
    shape ``(M, 3)``, if it lies within ``near`` metres or :data:`_REACH` of its
    widths, with the wires around it. The current that the true one is compared
    with is the mean of the solved one per straight wire: a per-segment result
    (``mom``) gives the error that the ``image`` family makes in the same world.
    """
    owners = {s.electrode_name for s in result.point_sources}
    loops = [e for e in world.electrodes if is_loop(e) and e.name in owners]
    distance = np.full((1 + len(loops), len(points)), np.inf)
    for d, loop in zip(distance[1:], loops, strict=True):
        d[:] = footprint(loop).distance(points[:, :2])
        d[d > max(near, _REACH * _width(loop))] = np.inf
    nearest = [loops[k] for k in np.unique(distance.argmin(axis=0)) - 1 if k >= 0]
    # Results written before 2026.11 record no directions of the wires.
    if not nearest or any(s.direction is None for s in result.point_sources):
        return np.zeros(len(points), dtype=complex)
    change = _cached_change(nearest, result, world, frequency_index, near)
    field = _field(result, points, change.pieces, change.current)
    return field - change.potential.get(touched or "", 0.0)


def _width(electrode) -> float:
    """Longer side in m of the bounding box."""
    return float(np.ptp(electrode.bounds(), axis=0).max())


def _field(
    result: "FieldResult", points: np.ndarray, lines: LineSegments, currents
) -> np.ndarray:
    """Potential in V of line currents in the soil of the solve."""
    from groundfield.solver._series import series_controls

    series = {
        "max_terms": series_controls(result.metadata)[0],
        "tol": _SERIES_TOL,
        "far_field": "point",
    }
    soil = result.model_copy(
        update={"metadata": {**result.metadata, "series": series}, "point_sources": []}
    )
    return soil._field(points, lines.mid, currents, line=lines)


def _cached_change(
    loops, result: "FieldResult", world: "World", frequency_index: int, near: float
) -> _Change:
    """:func:`_change`, kept with the result for the next call."""
    solved = result.point_sources, result.soil, world
    cache = result._loop_cache
    if cache is None or any(a is not b for a, b in zip(cache[0], solved, strict=True)):
        cache = result._loop_cache = (solved, {})
    key = (tuple(e.name for e in loops), frequency_index)
    if key not in cache[1]:
        cache[1][key] = _change(loops, result, world, frequency_index, near)
    return cache[1][key]


def _change(
    loops, result: "FieldResult", world: "World", frequency_index: int, near: float
) -> _Change:
    """Currents that ``loops`` and the wires around them lack."""
    from groundfield.solver._frame import points_origin

    position, currents = result._point_source_arrays()
    origin = points_origin(position)
    origin = np.zeros(3) if origin is None else origin
    lines = LineSegments(
        position - origin,
        np.array([s.length for s in result.point_sources]),
        np.array([s.direction for s in result.point_sources]),
        np.zeros(len(position)),
    )
    wires, wire = _solved_wires(result, world, lines, currents[:, frequency_index])
    names = [e.name for e in loops]
    room = max([near, *(_ROOM * _width(e) for e in loops)])
    close = _around(wires, np.isin(wires.name, names), lines, wire, room)
    others = _Wires(*(values[~close] for values in wires))
    wires = _Wires(*(values[close] for values in wires))
    pieces, of = _pieces(wires, np.isin(wires.name, names))
    solved = wires.current[of] * pieces.length / wires.length[of]

    matrix = _resistances(result, pieces)
    n = len(pieces.length)
    matrix[range(n), range(n)] += wires.shell[of] / pieces.length
    # The uniform current of a ring holds it at one potential.
    even = (wires.ring[of] > 0.0) & (of[:, None] == of)
    potential = np.where(even, 0.0, matrix) @ solved
    if len(others.name):
        far, k = _pieces(others, np.zeros(len(others.name), dtype=bool))
        density = others.current[k] / others.length[k]
        potential += _field(result, pieces.mid, far, density * far.length)
    share = np.zeros((len(wires.name), n))
    share[of, range(n)] = pieces.length / wires.length[of]
    uneven = potential - (share @ potential)[of]

    net_of = _nets(world)
    nets, net = np.unique([net_of[name] for name in wires.name], return_inverse=True)
    member = np.eye(len(nets))[net[of]]
    system = np.block([[matrix, -member], [member.T, np.zeros((len(nets),) * 2)]])
    solution = np.linalg.solve(system, np.append(-uneven, np.zeros(len(nets))))
    shift = dict(zip(nets, solution[n:], strict=True))
    return _Change(
        replace(pieces, mid=pieces.mid + origin),
        solution[:n],
        {name: shift[root] for name, root in net_of.items() if root in shift},
    )


def _solved_wires(
    result: "FieldResult", world: "World", lines: LineSegments, current: np.ndarray
) -> tuple[_Wires, np.ndarray]:
    """The wires of the solve, and the wire that each source belongs to.

    Sources of one electrode or conductor piece in a straight row and in one
    soil layer form a wire, all sources of a ring another one. A source without
    an owner in ``world`` gets the wire radius 0.
    """
    owner = np.array([s.electrode_name for s in result.point_sources])
    rings = {e.name: e for e in world.electrodes if e.kind == "ring"}
    in_ring = np.isin(owner, list(rings))
    low = lines.start
    high = low + lines.length[:, None] * lines.tangent
    straight = np.linalg.norm(low[1:] - high[:-1], axis=1) < 1e-6
    straight &= np.einsum("ij,ij->i", lines.tangent[1:], lines.tangent[:-1]) > 1 - 1e-9
    depth = getattr(result.soil, "h_1", np.inf)
    straight &= (lines.mid[1:, 2] < depth) == (lines.mid[:-1, 2] < depth)
    first = np.append(True, (owner[1:] != owner[:-1]) | ~(straight | in_ring[1:]))
    wire = np.cumsum(first) - 1
    first = np.flatnonzero(first)
    last = np.append(first[1:], len(owner)) - 1

    name = np.array([m["name"] if (m := _PIECE.fullmatch(o)) else o for o in owner])
    by_name: dict[str, object] = {e.name: e for e in world.electrodes}
    by_name |= {_PREFIX + c.name: c for c in world.conductors}
    metal = [by_name.get(n) for n in name[first]]
    start, step = low[first], high[last] - low[first]
    ring = np.zeros(len(first))
    for k in np.flatnonzero(in_ring[first]):
        # The centre in the frame of the sources, which are evenly spaced.
        start[k], step[k] = lines.mid[wire == k].mean(axis=0), 0.0
        ring[k] = rings[owner[first[k]]].radius
    total = np.zeros(len(first), dtype=complex)
    np.add.at(total, wire, current)
    wires = _Wires(
        name[first],
        start,
        step,
        ring,
        np.where(ring > 0.0, 2.0 * np.pi * ring, np.linalg.norm(step, axis=1)),
        np.array([getattr(m, "wire_radius", 0.0) for m in metal]),
        np.array([getattr(m, "concrete_shell_coefficient_ohm_m", 0.0) for m in metal]),
        total,
    )
    return wires, wire


def _around(
    wires: _Wires, loop: np.ndarray, lines: LineSegments, wire: np.ndarray, room: float
) -> np.ndarray:
    """The wires within ``room`` metres of a ``loop``, the nearest ones of many."""
    half = 0.5 * lines.length[:, None]
    low = np.min((lines.mid - half)[loop[wire]], axis=0) - room
    high = np.max((lines.mid + half)[loop[wire]], axis=0) + room
    box = np.all((lines.mid + half >= low) & (lines.mid - half <= high), axis=1)
    loops = _Wires(*(values[loop] for values in wires))
    gap = np.full(len(loop), np.inf)
    segment = _distances(lines.mid[box], loops).min(axis=1) - half[box, 0]
    np.minimum.at(gap, wire[box], segment)
    gap[wires.radius == 0.0] = np.inf  # not in the world any more
    gap[loop] = -np.inf
    if len(gap) > _MOST_PIECES:
        room = min(room, np.partition(gap, _MOST_PIECES)[_MOST_PIECES])
    return loop | (gap < room)


def _pieces(wires: _Wires, loop: np.ndarray) -> tuple[LineSegments, np.ndarray]:
    """The wires in pieces, and the wire that each piece belongs to.

    A piece of a ``loop`` is no longer than its distance to the next other wire
    (the next side of the loop included), a piece of the others no longer than
    that to the next loop. Without a loop nothing but the rings is cut.
    """
    # The ends of a straight piece lie at most 0.1 m outside the circle.
    parts = np.maximum(8, np.ceil(np.pi * np.sqrt(5.0 * wires.ring))).astype(int)
    parts = np.where(wires.ring > 0.0, parts, 1)
    tangent = wires.step / wires.length[:, None]

    def place(of: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Positions and unit tangents at the fractions ``t`` of the wires."""
        cos, sin, zero = np.cos(2 * np.pi * t), np.sin(2 * np.pi * t), 0.0 * t
        ring = wires.ring[of, None]
        position = wires.start[of] + t[:, None] * wires.step[of]
        position += ring * np.column_stack([cos, sin, zero])
        around = np.column_stack([-sin, cos, zero])
        return position, np.where(ring > 0.0, around, tangent[of])

    shortest = _SHORTEST
    while True:
        of = np.repeat(np.arange(len(parts)), parts)
        low = np.concatenate([np.arange(k) / k for k in parts])
        high = low + 1.0 / parts[of]
        fewest, done = len(of), []
        while len(of):
            size = (high - low) * wires.length[of]
            cut = np.zeros(len(of), dtype=bool)
            if loop.any():
                gap = _distances(place(of, 0.5 * (low + high))[0], wires)
                other = of[:, None] != np.arange(len(loop))
                gap[~(other & (loop[of, None] | loop))] = np.inf
                cut = (size > shortest) & (size > gap.min(axis=1) - 0.5 * size)
            done.append(np.array([of[~cut], low[~cut], high[~cut]]))
            middle = 0.5 * (low[cut] + high[cut])
            of = np.tile(of[cut], 2)
            low, high = np.append(low[cut], middle), np.append(middle, high[cut])
        of, low, high = np.concatenate(done, axis=1)
        if len(of) <= max(_MOST_PIECES, fewest):
            break
        shortest *= 2.0
    of = of.astype(int)
    position, direction = place(of, 0.5 * (low + high))
    size = (high - low) * wires.length[of]
    return LineSegments(position, size, direction, wires.radius[of]), of


def _resistances(result: "FieldResult", pieces: LineSegments) -> np.ndarray:
    """Resistance matrix in Ω of the pieces, as the ``image`` family has it."""
    from groundfield.soil.models import HomogeneousSoil, TwoLayerSoil
    from groundfield.solver._layered import canonical_soil
    from groundfield.solver._pipeline import SegmentArrays
    from groundfield.solver._series import series_controls
    from groundfield.solver.image import _HalfSpaceGreen
    from groundfield.solver.image_2layer import _TwoLayerGreen

    if result.soil is None:
        # Homogeneous, as :meth:`FieldResult.potential` takes such a result; the
        # callers have evaluated it, so the resistivity is there.
        assert result.soil_resistivity is not None
        soil: SoilModel = HomogeneousSoil(rho=result.soil_resistivity)
    else:
        soil = canonical_soil(result.soil)
    green: _TwoLayerGreen | _HalfSpaceGreen
    if isinstance(soil, TwoLayerSoil):
        terms = series_controls(result.metadata)[0]
        green = _TwoLayerGreen(soil, terms, _SERIES_TOL, 1.0, "line", "point")
    else:
        # ``result.potential`` of the callers rejects three and more layers.
        assert isinstance(soil, HomogeneousSoil)
        green = _HalfSpaceGreen(soil.rho, "line")
    geometry = pieces.mid, pieces.length, pieces.radius
    arrays = SegmentArrays(*geometry, 0.0 * pieces.length, pieces.tangent)
    return green.prepare([], arrays, stacklevel=2).matrix(*geometry)


def _nets(world: "World") -> dict[str, str]:
    """Metal net of every electrode, junction and conductor of ``world``.

    Joined by a conductor of any impedance; named after one of its nodes.
    """
    parent = {node.name: node.name for node in (*world.electrodes, *world.junctions)}

    def root(name: str) -> str:
        while parent[name] != name:
            parent[name] = name = parent[parent[name]]
        return name

    for c in world.conductors:
        ends = [n for n in (c.start_electrode, c.end_electrode) if n in parent]
        parent[_PREFIX + c.name] = root(ends[0]) if ends else _PREFIX + c.name
        if len(ends) == 2:
            parent[root(ends[0])] = root(ends[1])
    return {name: root(name) for name in parent}


def _distances(points: np.ndarray, wires: _Wires) -> np.ndarray:
    """Distance in m from every point to every wire, shape ``(M, W)``."""
    delta = points[:, None, :] - wires.start
    square = np.maximum(np.einsum("wk,wk->w", wires.step, wires.step), 1e-300)
    along = np.clip(np.einsum("mwk,wk->mw", delta, wires.step) / square, 0.0, 1.0)
    straight = np.linalg.norm(delta - along[..., None] * wires.step, axis=2)
    across = np.hypot(delta[..., 0], delta[..., 1]) - wires.ring
    return np.where(wires.ring > 0.0, np.hypot(across, delta[..., 2]), straight)
