"""Field error of one uniform current along a ring or closed polyline.

The ``image`` family solves one uniform current per straight wire, and one per
ring (user decision Q30 of 2026.11). The metal has one potential, which such a
current holds on average only: beside other wires, and towards the corners of a
long foundation, the true current per length differs along the wire. The safety
helpers estimate what that does to the voltages they return.

Mathematical content
--------------------
The loop is cut into pieces :math:`i`, short near other wires and corners. With
the solved current :math:`I_i^0` of each piece, the potential
:math:`\\varphi_i` of all other wires and the resistance matrix
:math:`G_{ij}` of the pieces at the surface of the wire (plus :math:`C / l_i`
on the diagonal for a concrete shell), the current that the metal allows solves

.. math::

    \\sum_j G_{ij} I_j + \\varphi_i = U , \\qquad
    \\sum_j I_j = \\sum_j I_j^0 .

The field of :math:`I_i - I_i^0` is the estimate. The currents of all other
wires stay as solved, so it is a first step: exact for one loop beside given
wires, too large between loops that disturb each other.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from groundfield.postprocess._footprint import footprint
from groundfield.solver._line_kernel import LineSegments

if TYPE_CHECKING:  # pragma: no cover
    from groundfield.solver.result import FieldResult
    from groundfield.world import World

__all__: list[str] = []

#: A loop counts for points up to this many of its widths away.
_REACH = 1.5
#: Pieces of a loop are not cut below this length in m: the feet stand on the
#: surface, about 1 m from the wire or more.
_SHORTEST = 1.0
#: Image series of the estimate, which has to be cheap in a large network.
_SERIES = {"tol": 1e-3, "far_field": "point"}


def is_loop(electrode) -> bool:
    """Whether the electrode is a ring or a closed polyline."""
    kind = getattr(electrode, "kind", None)
    closed = kind == "polyline" and electrode.closed and len(electrode.vertices) > 2
    return kind == "ring" or closed


def uneven_current_field(
    result: "FieldResult",
    world: "World",
    points: np.ndarray,
    frequency_index: int,
    near: float,
) -> np.ndarray:
    """Change in V of the potential at ``points`` with uneven loop currents.

    Counts the loops within ``near`` metres or :data:`_REACH` widths of one of
    the points, shape ``(M, 3)``. The current that the solved one is compared
    with is averaged per straight wire first: a per-segment result (``mom``)
    gives the error that the ``image`` family makes in the same world.
    """
    change = np.zeros(len(points), dtype=complex)
    for loop in world.electrodes:
        if not is_loop(loop) or loop.name not in result.electrode_potentials:
            continue
        width = float(np.ptp(loop.bounds(), axis=0).max())
        distance = float(footprint(loop).distance(points[:, :2]).min())
        if distance <= max(near, _REACH * width):
            pieces, current = _uneven_current(loop, result, frequency_index)
            change += _field(result, points, pieces, current)
    return change


def _field(
    result: "FieldResult", points: np.ndarray, pieces: LineSegments, currents
) -> np.ndarray:
    """Potential in V of line currents, one column per current column."""
    series = {**result.metadata.get("series", {}), **_SERIES}
    soil = result.model_copy(
        update={"metadata": {**result.metadata, "series": series}, "point_sources": []}
    )
    # Results written before 2026.11 record no directions: points then.
    line = pieces if pieces.tangent.any() else None
    return soil._field(points, pieces.mid, currents, line=line)


def _uneven_current(
    loop, result: "FieldResult", frequency_index: int
) -> tuple[LineSegments, np.ndarray]:
    """Pieces of the loop and the current in A that each one lacks."""
    sources = result.point_sources
    cache = result._loop_cache
    if cache is None or cache[0] is not sources:
        cache = result._loop_cache = (sources, {})
    key = (loop.name, frequency_index)
    if key not in cache[1]:
        cache[1][key] = _redistribute(loop, result, frequency_index)
    return cache[1][key]


def _redistribute(
    loop, result: "FieldResult", frequency_index: int
) -> tuple[LineSegments, np.ndarray]:
    """Value of :func:`_uneven_current`, which keeps it for the next call."""
    position, currents = result._point_source_arrays()
    current = currents[:, frequency_index]
    lines = LineSegments(
        position,
        np.array([s.length for s in result.point_sources]),
        np.array([s.direction or (0.0, 0.0, 0.0) for s in result.point_sources]),
        np.zeros(len(position)),
    )
    own = np.array([s.electrode_name == loop.name for s in result.point_sources])
    others = lines.subset(~own)
    pieces, side = _pieces(loop, others)
    solved = _mean_density(loop, lines.subset(own), current[own])[side] * pieces.length

    n = len(pieces.length)
    surface = pieces.mid + np.array([0.0, 0.0, loop.wire_radius])
    matrix = np.zeros((n + 1, n + 1))
    matrix[:n, :n] = _field(result, surface, pieces, np.eye(n)).real
    matrix[range(n), range(n)] += loop.concrete_shell_coefficient_ohm_m / pieces.length
    potential = np.zeros(n, dtype=complex)
    if loop.kind != "ring":  # the uniform current of a ring holds it even
        potential += matrix[:n, :n] @ solved
    if len(others.length):
        potential += _field(result, surface, others, current[~own])
    matrix[:n, n] = -1.0
    matrix[n, :n] = 1.0
    return pieces, np.linalg.solve(matrix, np.append(-potential, 0.0))[:n]


def _pieces(loop, others: LineSegments) -> tuple[LineSegments, np.ndarray]:
    """The loop in pieces no longer than their distance to the next wire.

    Counts the segments of ``others`` and the corners of the loop. Returns the
    pieces and the straight wire that each one belongs to.
    """
    ring = loop.kind == "ring"
    if ring:
        start, step = np.zeros((1, 3)), np.zeros((1, 3))
        length = np.array([2.0 * np.pi * loop.radius])
        # The ends of a straight piece lie at most 0.1 m outside the circle.
        cuts = np.linspace(
            0.0, 1.0, 1 + max(8, int(np.ceil(np.pi * np.sqrt(5.0 * loop.radius))))
        )
    else:
        start, end = np.array(loop.edges, dtype=float).swapaxes(0, 1)
        step = end - start
        length = np.linalg.norm(step, axis=1)
        cuts = np.linspace(0.0, 1.0, 3)

    def place(side: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Positions and unit tangents at the fractions ``t`` of the wires."""
        if not ring:
            unit = step / length[:, None]
            return start[side] + t[:, None] * step[side], unit[side]
        cos, sin, zero = np.cos(2 * np.pi * t), np.sin(2 * np.pi * t), 0.0 * t
        radial = np.column_stack([cos, sin, zero])
        tangent = np.column_stack([-sin, cos, zero])
        return np.array(loop.center) + loop.radius * radial, tangent

    side = np.repeat(np.arange(len(length)), len(cuts) - 1)
    low, high = np.tile(cuts[:-1], len(length)), np.tile(cuts[1:], len(length))
    done: list[np.ndarray] = []
    while len(side):
        size = (high - low) * length[side]
        position, _ = place(side, 0.5 * (low + high))
        room = np.full(len(side), np.inf)
        if len(others.length):
            room = _distances(position, others).min(axis=1) - 0.5 * size
        if not ring:
            room = np.minimum(room, np.minimum(low, 1.0 - high) * length[side])
        cut = (size > _SHORTEST) & (size > room)
        done.append(np.array([side[~cut], low[~cut], high[~cut]]))
        middle = 0.5 * (low[cut] + high[cut])
        side = np.tile(side[cut], 2)
        low, high = np.append(low[cut], middle), np.append(middle, high[cut])
    side, low, high = np.concatenate(done, axis=1)
    side = side.astype(int)
    position, tangent = place(side, 0.5 * (low + high))
    size = (high - low) * length[side]
    return LineSegments(position, size, tangent, np.zeros(len(size))), side


def _mean_density(loop, own: LineSegments, current: np.ndarray) -> np.ndarray:
    """Mean current per length in A/m of every straight wire of the loop."""
    if loop.kind == "ring":
        return np.array([current.sum() / own.length.sum()])
    start, end = np.array(loop.edges, dtype=float).swapaxes(0, 1)
    length = np.linalg.norm(end - start, axis=1)
    wires = LineSegments(
        0.5 * (start + end), length, (end - start) / length[:, None], 0.0 * length
    )
    side = _distances(own.mid, wires).argmin(axis=1)
    total = np.zeros(len(length), dtype=complex)
    covered = np.zeros(len(length))
    np.add.at(total, side, current)
    np.add.at(covered, side, own.length)
    return total / covered


def _distances(points: np.ndarray, lines: LineSegments) -> np.ndarray:
    """Distance in m from every point to every segment, shape ``(M, N)``."""
    delta = points[:, None, :] - lines.mid
    half = 0.5 * lines.length
    along = np.clip(np.einsum("mnk,nk->mn", delta, lines.tangent), -half, half)
    return np.linalg.norm(delta - along[..., None] * lines.tangent, axis=2)
