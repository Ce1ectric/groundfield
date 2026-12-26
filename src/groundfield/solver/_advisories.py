"""Advisories on a finished solve: known model limits with their size (private).

:meth:`Engine.solve <groundfield.solver.engine.Engine.solve>` calls
:func:`advise` once per solve. Each check compares the solved world with a
limit of the model that the solve itself cannot see, estimates the size of
the error and warns with that number and the way out:

* :func:`_warn_close_segments` — :class:`PointKernelDistanceWarning`: the
  point kernel takes a segment as one point, which is wrong for a wire close
  to it (:func:`point_kernel_change` is the size with the solved currents);
* :func:`_warn_galvanic_frequency` — :class:`GalvanicFrequencyWarning`: the
  galvanic kernel of a layered soil is the direct-current one at every
  frequency (:func:`frequency_term` is the missing part);
* :func:`_warn_long_electrodes` — :class:`LongElectrodeWarning`: a strip, an
  open polyline or a star is one equipotential electrode, without the voltage
  drop along it.

The checks read the :class:`~groundfield.solver.result.FieldResult` only and
change no number.
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

if TYPE_CHECKING:  # pragma: no cover
    from collections.abc import Callable

    from groundfield.solver._layered import LayerStack
    from groundfield.solver.result import FieldResult
    from groundfield.world import World

__all__ = [
    "GalvanicFrequencyWarning",
    "LongElectrodeWarning",
    "PointKernelDistanceWarning",
]

_MU_0 = 4.0e-7 * math.pi

#: Parallel segments beside each other at less than this many segment lengths
#: are reported by :func:`close_segments`; the safety functions check a field
#: point this close to a segment.
POINT_KERNEL_REACH = 0.5

#: Change of the largest touch or step voltage of a call, points against lines
#: with the same currents, from which the safety functions raise
#: :class:`PointKernelDistanceWarning`.
POINT_FIELD_TOLERANCE = 0.05

#: Segments count as parallel within about 18 degrees, and as beside each
#: other when their projections on the axis overlap by this share of the
#: shorter one (the next segment of the same wire does not overlap).
_PARALLEL_COSINE = 0.95
_MIN_OVERLAP = 0.1

#: Two crossing segments whose midpoints are closer than this many lengths of
#: the longer one are reported by :func:`close_segments`.
CROSSING_REACH = 0.2

#: :func:`point_kernel_change` integrates the pairs whose midpoints are closer
#: than this many lengths of the longer segment. The next segment of the same
#: wire, or of a ring of eight or more segments, is farther away.
_PAIR_REACH = 0.9

#: Estimated change of a potential, points against lines with the solved
#: currents, from which the solve raises :class:`PointKernelDistanceWarning`.
POINT_KERNEL_TOLERANCE = 0.03

#: Estimated change of the impedance from which
#: :class:`GalvanicFrequencyWarning` is raised.
GALVANIC_FREQUENCY_TOLERANCE = 0.05

#: Estimated error of the impedance from which :class:`LongElectrodeWarning`
#: is raised.
LONG_ELECTRODE_TOLERANCE = 0.10

#: Resistivity in Ω·m of the steel strip that
#: :func:`longitudinal_impedance` assumes (galvanised steel; the electrode
#: itself has no material).
_STEEL_RESISTIVITY = 0.15e-6


class PointKernelDistanceWarning(UserWarning):
    """The point kernel is used too close to a wire for its segment length.

    The point kernel (``mom``, ``mom_sommerfeld``, ``kernel="point"`` of the
    image family) replaces every segment by one point source at its midpoint.
    That is accurate from about one segment length on. Closer, it is not
    (all numbers: 10 m strips of 5 mm radius, 0.8 m deep in 100 Ω·m, against
    an independent thin-wire solver):

    * **parallel wires**: two bonded strips with 0.5 m segments read an
      impedance 16.8 % / 5.0 % / 0.7 % too high at 5 / 10 / 20 cm distance,
      and the touch voltage 1 m beside them 33 % / 9.8 % / 1.0 % too high; a
      passive strip beside a live one reads 40 % / 14 % / 3 % too much
      potential. With 5 m segments the impedance is 301 % / 150 % / 74 % too
      high;
    * **crossing wires** whose segment midpoints nearly meet: a live and a
      passive strip that cross at 90 degrees 5 cm apart read -2.4 Ω and, at
      1 A, 20.9 V with 0.476 m segments instead of 13.8 Ω and 4.7 V; 10 cm
      apart with 2 m segments 20.0 Ω and -0.7 V;
    * **surface potentials** (the helpers of :mod:`groundfield.safety`): above
      a bare 60 m conductor at a 2 m rod with pieces of 10 / 5 / 2 / 1 m the
      touch voltage is up to 141 % (its sign changes) / 50 % / 8 % / 3 % off.
      The helpers warn when line sources with the same currents change the
      largest voltage of the call by 5 % or more, and give both values.

    :meth:`Engine.solve <groundfield.solver.engine.Engine.solve>` replaces the
    points of close segments by lines with the solved currents and warns when
    the mean potential along an electrode or a conductor changes by 3 % or
    more of the largest potential. That is a first-order estimate: with
    5 cm between parallel strips it gives 17.5 % for the 16.8 % above, 274 %
    for the 301 %; for the crossing strips it gives 14.1 V instead of 20.9 V,
    far enough to warn, but not yet the 4.7 V. Wires that leave a common point
    (the arms of a star, two strips from one corner) are close only next to
    it and stay below the limit unless the segments are coarse.

    Remedy: a segment length (for a conductor
    ``Conductor.discretize_segment_length``) of at most twice the distance,
    better the distance itself. Without star electrodes and passive wires,
    ``backend="image"``, whose line kernel integrates close wires exactly,
    does as well.
    """


class GalvanicFrequencyWarning(UserWarning):
    r"""The direct-current galvanic kernel is too coarse at this frequency.

    The impedance between two earthed points of a line has a part per length
    (Carson, Pollaczek, Sommerfeld), which the solve evaluates at every
    frequency, and a part of the line ends, $K(r; \omega)$. The solve takes the
    ends at direct current, $K(r; 0)$. Over a more resistive lower layer that
    is too much from some 100 Hz on: the current keeps to the top layer
    instead of spreading below it, and the more so the thicker the top layer.
    A station with four lines of five houses, 30 m apart, reads a magnitude
    too high by (full solve with the term, 50 Hz / 250 Hz / 1 kHz)

    * 30/1000 Ω·m: 0.21 / 1.1 / 5.0 % with $h_1$ = 2 m, 0.75 / 3.9 / 16 % with
      5 m and 3.5 / 16 / 54 % with 15 m;
    * 100/1000 Ω·m, same $h_1$: 0.04 / 0.21 / 0.94 %, 0.12 / 0.65 / 2.9 % and
      0.50 / 2.6 / 11 %;
    * 30/200 Ω·m, same $h_1$: 0.12 / 0.67 / 2.9 %, 0.35 / 1.9 / 7.7 % and
      1.3 / 6.9 / 22 %.

    Over a more conductive lower layer it reads too low by less than 1 % at
    1 kHz (0.04 / 0.11 / 0.28 % in 1000/30 Ω·m with $h_1$ = 2 / 5 / 15 m, 0.8 %
    in 100/10 Ω·m with 5 m), in homogeneous soil too high by less than 0.5 %
    (0.2 % in 100 Ω·m, 0.4 % in 30 Ω·m).

    The warning gives the size for the solved world, a perturbation estimate
    of first order with the solved leakage currents; in the networks above it
    is within 0.2 percentage points of the full solve. With several sources it
    is the change of voltage over current at the source where that is largest.
    It is raised where the highest solved frequency reaches 5 % (the change
    grows with the frequency) and only with an ``inductance_model``.

    The message also names the frequency where the change reaches 5 %, with
    currents interpolated between the solved frequencies. With solved
    frequencies on both sides of it that is within 13 % of a dense sweep (six
    networks); from a single higher frequency it can be twice too high.

    Remedy: restrict ``Engine.frequencies`` to values below that frequency, or
    read the values above it with the stated error.
    """


class LongElectrodeWarning(UserWarning):
    r"""A long strip or star is solved without the voltage drop along it.

    Every electrode is one equipotential body. A strip or an open polyline of
    some 100 m is not: its own impedance per length raises the impedance at
    the feeding point. The size is that of a uniform line fed at one end,
    $|\gamma L \coth \gamma L| - 1$ with $\gamma^2 L^2 = z' L / R_E$, the
    solved earthing resistance $R_E$ of the electrode and the impedance per
    length $z'$ of a steel wire of its radius with earth return. A star of $n$
    arms of length $L$ is $n$ such lines fed at the centre, each with the
    earthing resistance $n R_E$. Measured against the same wires as galvanic
    conductors of steel (5 mm radius) in 100 Ω·m, 50 Hz / 1 kHz: a 300 m strip
    reads 18 % / 50 % too low, a 100 m strip 2 % / 5 %, a star with four arms
    of 300 m 15 % / 44 %; the estimates are 19 % / 52 %, 3 % / 7 % and
    15 % / 45 %. The warning is raised from 10 % on.

    Grids, closed loops, rings and strips bonded into a grid are not checked
    as a whole, although the same limit holds for them: a grid of
    100 m x 100 m with 4 x 4 meshes, steel, fed at a corner in 50 Ω·m, reads
    13 % / 40 % too low, in 100 Ω·m 7 % / 20 %.

    Remedy: model the wires as conductors with
    ``coupling_to_soil="galvanic"``, ``inductance_model="neumann"`` and
    ``discretize_segment_length``.
    """


# ---------------------------------------------------------------------
# Point kernel: wires close to each other
# ---------------------------------------------------------------------


def _near_pairs(points: np.ndarray, reach: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pairs of points closer than the larger of their two ``reach`` in m.

    Every pair is listed once, ``(i, j)`` with ``reach[i] >= reach[j]``.
    """
    from scipy.spatial import cKDTree

    tree = cKDTree(points)
    near = tree.query_ball_point(points, reach)
    i = np.repeat(np.arange(len(points)), [len(k) for k in near])
    j = np.concatenate([np.asarray(k, dtype=int) for k in near])
    once = (reach[j] < reach[i]) | ((reach[j] == reach[i]) & (j > i))
    return i[once], j[once]


class ClosePair(NamedTuple):
    """Two segments that are close for the point kernel."""

    first: int
    """Index of the longer segment."""
    second: int
    """Index of the shorter segment."""
    distance: float
    """Smallest distance of the two axes in m."""
    length: float
    """Length of the longer segment in m."""
    crossing: bool
    """The wires cross (parallel wires: ``False``)."""


def close_segments(
    points: np.ndarray, directions: np.ndarray, lengths: np.ndarray
) -> list[ClosePair]:
    """Segments too close to each other for the point kernel, by geometry.

    Parallel segments beside each other at less than
    :data:`POINT_KERNEL_REACH` lengths and crossing ones whose midpoints are
    closer than :data:`CROSSING_REACH` lengths of the longer segment. This is
    the rule without currents; :func:`point_kernel_change` gives the size.

    Parameters
    ----------
    points
        Midpoints in m, shape ``(n, 3)``.
    directions
        Unit tangents, shape ``(n, 3)``.
    lengths
        Segment lengths in m, shape ``(n,)``.

    Returns
    -------
    list of ClosePair
        Closest relative to the length first. Not listed are segments that
        follow each other on one axis and segments of wires that leave a
        common point (the arms of a star, two strips from one corner): their
        distance shrinks with the segments, and only the few next to that
        point are close.
    """
    from groundfield.conductors.proximity import segment_distance

    if len(points) < 2:
        return []
    # Midpoints of segments beside each other lie within
    # hypot(POINT_KERNEL_REACH, 1) lengths of the longer one.
    i, j = _near_pairs(points, math.hypot(POINT_KERNEL_REACH, 1.0) * lengths)
    cosine = np.abs(np.einsum("ij,ij->i", directions[i], directions[j]))
    delta = points[j] - points[i]
    along = np.einsum("ij,ij->i", delta, directions[i])
    across = np.linalg.norm(delta - along[:, None] * directions[i], axis=1)
    overlap = 0.5 * (lengths[i] + cosine * lengths[j]) - np.abs(along)
    parallel = cosine > _PARALLEL_COSINE
    spacing = np.where(parallel, across, np.linalg.norm(delta, axis=1)) / lengths[i]
    limit = np.where(parallel, POINT_KERNEL_REACH, CROSSING_REACH) * (1.0 - 1e-9)
    hit = (spacing < limit) & (~parallel | (overlap > _MIN_OVERLAP * lengths[j]))
    i, j, spacing, parallel = i[hit], j[hit], spacing[hit], parallel[hit]
    apart = ~_leave_a_common_point(points, directions, lengths, i, j)
    i, j, spacing, parallel = i[apart], j[apart], spacing[apart], parallel[apart]
    if not i.size:
        return []
    half = 0.5 * lengths[:, None] * directions
    distance, _, _ = segment_distance(
        points[i] - half[i],
        points[i] + half[i],
        points[j] - half[j],
        points[j] + half[j],
    )
    return [
        ClosePair(
            int(i[k]),
            int(j[k]),
            float(distance[k]),
            float(lengths[i[k]]),
            not parallel[k],
        )
        for k in np.argsort(spacing, kind="stable")
    ]


def _leave_a_common_point(
    points: np.ndarray,
    directions: np.ndarray,
    lengths: np.ndarray,
    i: np.ndarray,
    j: np.ndarray,
) -> np.ndarray:
    """Whether the wires of the segments ``i`` and ``j`` meet in a segment end.

    The axes of the two segments, prolonged, intersect in one point, and a
    segment of either direction ends there.
    """
    from scipy.spatial import cKDTree

    out = np.zeros(i.size, dtype=bool)
    cosine = np.einsum("ij,ij->i", directions[i], directions[j])
    sine2 = 1.0 - cosine**2
    angled = np.nonzero(sine2 > 1e-8)[0]
    if not angled.size:
        return out
    a, b = i[angled], j[angled]
    delta = points[b] - points[a]
    s = np.einsum("ij,ij->i", delta, directions[a])
    t = np.einsum("ij,ij->i", delta, directions[b])
    s, t = (
        (s - cosine[angled] * t) / sine2[angled],
        (cosine[angled] * s - t) / sine2[angled],
    )
    on_a = points[a] + s[:, None] * directions[a]
    on_b = points[b] + t[:, None] * directions[b]
    tolerance = 1e-4 * lengths[a]
    half = 0.5 * lengths[:, None] * directions
    tree = cKDTree(np.concatenate([points - half, points + half]))
    meeting = np.linalg.norm(on_a - on_b, axis=1) < tolerance
    for k in np.nonzero(meeting)[0]:
        ends = np.array(tree.query_ball_point(on_a[k], tolerance[k]), dtype=int)
        tangents = directions[ends % len(points)]
        out[angled[k]] = all(
            np.any(np.abs(tangents @ directions[n]) > 1.0 - 1e-9) for n in (a[k], b[k])
        )
    return out


def _source_arrays(
    result: "FieldResult",
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Midpoints, tangents and lengths of the solved segments, if recorded."""
    sources = result.point_sources
    if not sources or any(s.direction is None for s in sources):
        return None
    return (
        np.array([s.position for s in sources], dtype=float),
        np.array([s.direction for s in sources], dtype=float),
        np.array([s.length for s in sources], dtype=float),
    )


def _owner(name: str) -> str:
    """User-facing name of a segment owner: a conductor for its pieces."""
    import re

    piece = re.fullmatch(r"__cond_(?P<name>.+)__seg_\d+", name, re.DOTALL)
    return name if piece is None else piece.group("name")


class PointKernelChange(NamedTuple):
    """Largest change of a potential when lines replace the point sources."""

    share: float
    """The change relative to the largest potential with line sources."""
    name: str
    """Electrode or conductor whose potential changes."""
    points: float
    """Magnitude of its potential in V as solved."""
    lines: float
    """The same with line sources that carry the solved currents."""
    frequency: float
    """Frequency in Hz."""
    pair: tuple[str, str]
    """The two wires that contribute most (one name twice for one electrode)."""
    distance: float
    """Smallest distance of their axes in m."""
    length: float
    """Length of the longer segment there in m."""


def point_kernel_change(result: "FieldResult") -> PointKernelChange | None:
    r"""First-order size of the point-kernel error of a solved world.

    For every pair of segments whose midpoints are closer than the longer
    segment, the potential of one at the midpoint of the other is taken from a
    line instead of a point,

    .. math::
        \Delta U_i = \frac{\rho}{4\pi} \sum_j \Bigl[\frac{1}{L_j}
            \ln\frac{R_1 + R_2 + L_j}{R_1 + R_2 - L_j}
            - \frac{1}{d_{ij}}\Bigr] I_j ,

    with the solved currents :math:`I_j`, and averaged over the length of
    every electrode and conductor. Of two bonded wires a short one can change
    although the impedance does not: the field beside it is wrong then.
    Segments of wires that leave a common point count as well; they are few
    and change little (24 arms of 10 m at 2 m segments, 100 Ω·m: 0.5 %).

    Returns
    -------
    PointKernelChange or None
        The worst electrode or conductor and frequency; ``None`` for results
        of another kernel, without segments or without close pairs.
    """
    from scipy.sparse import csr_matrix

    from groundfield.conductors.proximity import segment_distance
    from groundfield.solver._guards import _MIN_DISTANCE
    from groundfield.solver._layered import as_layer_stack
    from groundfield.solver._line_kernel import line_potential_pairs

    if result.metadata.get("kernel") != "point" or result.soil is None:
        return None
    arrays = _source_arrays(result)
    if arrays is None or len(arrays[0]) < 2:
        return None
    points, directions, lengths = arrays
    i, j = _near_pairs(points, _PAIR_REACH * lengths)
    if not i.size:
        return None
    i, j = np.concatenate([i, j]), np.concatenate([j, i])
    start = points - 0.5 * lengths[:, None] * directions
    line = line_potential_pairs(
        points[i], start[j], directions[j], lengths[j], np.array(_MIN_DISTANCE**2)
    )
    distance = np.linalg.norm(points[i] - points[j], axis=1)
    stack = as_layer_stack(result.soil)
    rho = np.asarray(stack.rhos)[np.searchsorted(np.cumsum(stack.h), points[:, 2])]
    # Across an interface the source term is 2 rho_1 rho_2 / (rho_1 + rho_2).
    between = 2.0 * rho[i] * rho[j] / (rho[i] + rho[j])
    delta = (
        between / (4.0 * math.pi) * (line - 1.0 / np.maximum(distance, _MIN_DISTANCE))
    )

    owners = [s.electrode_name for s in result.point_sources]
    # The pieces "__cond_<name>__seg_<k>" of a conductor are one wire.
    wire = [n.partition("__seg_")[0] if n.startswith("__cond_") else n for n in owners]
    _, first, group = np.unique(wire, return_index=True, return_inverse=True)
    names = [_owner(owners[k]) for k in first]
    n = len(points)
    weight = lengths / np.bincount(group, weights=lengths)[group]
    mean = csr_matrix((weight, (group, np.arange(n))), shape=(len(names), n))
    currents = np.array([s.current for s in result.point_sources], dtype=complex)
    change = mean @ (csr_matrix((delta, (i, j)), shape=(n, n)) @ currents)
    known = {
        **(result.metadata.get("conductor_node_potentials") or {}),
        **result.electrode_potentials,
    }
    potentials = np.array([known[name] for name in owners], dtype=complex)
    solved = mean @ np.nan_to_num(potentials)
    share = np.abs(change)
    share /= np.maximum(np.max(np.abs(solved + change), axis=0), 1e-300)
    if not np.any(share > 0.0):
        return None
    g, k = np.unravel_index(int(np.argmax(share)), share.shape)

    # The two wires that contribute most to it, and their closest segments.
    part = np.where(group[i] == g, np.abs(delta * currents[j, k]) * lengths[i], 0.0)
    code = np.minimum(group[i], group[j]) * len(names) + np.maximum(group[i], group[j])
    codes, member = np.unique(code, return_inverse=True)
    pair = int(np.argmax(np.bincount(member, weights=part)))
    worst = int(np.argmax(np.where(member == pair, part, 0.0)))
    end = start + lengths[:, None] * directions
    a, b = i[worst], j[worst]
    gap, _, _ = segment_distance(start[a], end[a], start[b], end[b])
    low, high = divmod(int(codes[pair]), len(names))
    return PointKernelChange(
        share=float(share[g, k]),
        name=names[g],
        points=float(abs(solved[g, k])),
        lines=float(abs(solved[g, k] + change[g, k])),
        frequency=float(result.frequencies[k]),
        pair=(names[low], names[high]),
        distance=float(gap[0]),
        length=float(max(lengths[a], lengths[b])),
    )


def _warn_close_segments(world: "World", result: "FieldResult") -> None:
    """Emit :class:`PointKernelDistanceWarning`."""
    from groundfield.solver.registry import warn_external

    change = point_kernel_change(result)
    if change is None or change.share < POINT_KERNEL_TOLERANCE:
        return
    first, second = change.pair
    wires = (
        f"two wires of '{first}'" if first == second else f"'{first}' and '{second}'"
    )
    at = f" at {change.frequency:g} Hz" if len(result.frequencies) > 1 else ""
    # Wires that meet or cross at one depth have no sensible segment length.
    apart = (
        f"{change.distance:.3g} m apart"
        if change.distance >= 1e-3
        else "which meet or cross"
    )
    remedy = (
        f"segments of at most {2.0 * change.distance:.2g} m"
        if change.distance >= 0.01
        else "shorter segments"
    )
    image = (
        " or backend='image', whose line kernel integrates close wires exactly"
        if _suits_image(world, result, change.pair)
        else ""
    )
    warn_external(
        f"Backend '{result.backend}': the point kernel takes segments of "
        f"{change.length:.3g} m as single points, too coarse for {wires}, "
        f"{apart}. With line sources and the same currents "
        f"the mean potential along '{change.name}' is {change.lines:.4g} V instead of "
        f"{change.points:.4g} V{at}, a change by {100.0 * change.share:.0f} % of "
        "the largest potential (first-order estimate). Use "
        f"{remedy} (Engine.segment_length, Conductor.discretize_segment_length)"
        f"{image}.",
        PointKernelDistanceWarning,
    )


def _suits_image(world: "World", result: "FieldResult", names: tuple[str, ...]) -> bool:
    """Whether one uniform current per wire describes these wires.

    Not for the arms of a star, whose current crowds to the tips, nor for a
    passive wire, which then carries none.
    """
    total = max(
        (abs(i) for v in result.electrode_currents.values() for i in v), default=0.0
    )
    stars = {e.name for e in world.electrodes if e.kind == "star"}
    return not any(
        name in stars
        or max((abs(i) for i in result.electrode_currents.get(name, [total])))
        <= 1e-9 * total
        for name in names
    )


# ---------------------------------------------------------------------
# Galvanic kernel of a layered soil at frequency
# ---------------------------------------------------------------------


def _layer_voltage(
    lam: np.ndarray,
    omega: float,
    stack: "LayerStack",
    z: float,
    *,
    magnetic: bool,
) -> np.ndarray:
    r"""Voltage of the transmission line in depth for a unit shunt current.

    Source and observer lie at depth ``z`` in the first layer. The line has
    the propagation constant $u_k = \sqrt{\lambda^2 + j\omega\mu_0/\rho_k}$
    and, for the TM part (``magnetic=False``), the impedance $\rho_k u_k$ with
    an open end at the surface; for the TE part (``magnetic=True``)
    $j\omega\mu_0/u_k$ with the air, $j\omega\mu_0/\lambda$, at the surface.
    """
    gamma2 = 1j * omega * _MU_0 / np.asarray(stack.rhos, dtype=float)
    u = np.sqrt(lam[None, :] ** 2 + gamma2[:, None])
    if magnetic:
        line = 1j * omega * _MU_0 / u
        air = 1j * omega * _MU_0 / lam
        top = (air - line[0]) / (air + line[0])
    else:
        line = u * np.asarray(stack.rhos, dtype=float)[:, None]
        top = np.ones_like(lam)
    below = line[-1]
    for k in range(stack.n_layers - 2, 0, -1):
        t = np.tanh(u[k] * stack.h[k])
        below = line[k] * (below + line[k] * t) / (line[k] + below * t)
    bottom = (below - line[0]) / (below + line[0])
    h = float(stack.h[0])
    down = bottom * np.exp(-2.0 * u[0] * (h - z))
    up = top * np.exp(-2.0 * u[0] * z)
    return 0.5 * line[0] * (1.0 + down) * (1.0 + up) / (1.0 - down * up)


@lru_cache(maxsize=1)
def _hankel_rule() -> tuple[np.ndarray, np.ndarray]:
    r"""Nodes and weights of $\int_0^\infty g(x)\,J_0(x)\,\mathrm dx$.

    For functions $g$ that vary slowly on a logarithmic scale: Gauss panels,
    two per decade, up to the first zero of $J_0$ and one between consecutive
    zeros after it. The tail alternates, so the last partial sums are averaged
    with binomial weights (Euler transformation).
    """
    from scipy.special import j0, jn_zeros

    n_periods, n_averaged = 20, 12
    zeros = jn_zeros(0, n_periods + 1)
    edges = np.concatenate([[0.0], np.geomspace(1e-9, zeros[0], 19), zeros[1:]])
    node, weight = np.polynomial.legendre.leggauss(8)
    half = 0.5 * np.diff(edges)[:, None]
    x = 0.5 * (edges[:-1] + edges[1:])[:, None] + half * node
    share = np.ones(half.size)
    binomial = [math.comb(n_averaged, k) / 2.0**n_averaged for k in range(n_averaged)]
    share[-n_averaged:] = 1.0 - np.cumsum(binomial)
    return x.ravel(), (share[:, None] * half * weight * j0(x)).ravel()


def frequency_term(
    r: np.ndarray, frequency: float, stack: "LayerStack", z: float
) -> np.ndarray:
    r"""$K(r; \omega) - K(r; 0)$ of a point in the first layer in Ω.

    The galvanic kernel in the gauge of the per-length impedance of the
    Pollaczek and Sommerfeld models: with the transmission-line voltages
    $V^{TM}$, $V^{TE}$ of :func:`_layer_voltage`

    .. math::
        K(r; \omega) = \frac{1}{2\pi} \int_0^\infty
            \frac{V^{TM}(\lambda, \omega) - V^{TE}(\lambda, \omega)}{\lambda}
            \,J_0(\lambda r)\,\mathrm d\lambda .

    The integral is taken over $x = \lambda r$ (:func:`_hankel_rule`): the
    integrand without $J_0$ is smooth on a logarithmic scale, so that 312
    nodes per distance do for every extent and layer thickness.

    Parameters
    ----------
    r
        Horizontal distances in m, shape ``(n,)``; below 1 cm taken as 1 cm.
    frequency
        Frequency in Hz.
    stack
        Layers of the soil, two or more.
    z
        Depth of source and observer in m, inside the first layer.

    Returns
    -------
    numpy.ndarray
        Complex kernel difference in Ω, shape ``(n,)``. For a line between
        earthed points $a$, $b$ and one between $c$, $d$ the impedance changes
        by $\Delta K_{ac} - \Delta K_{ad} - \Delta K_{bc} + \Delta K_{bd}$.
    """
    r = np.maximum(np.atleast_1d(np.asarray(r, dtype=float)), 0.01)
    omega = 2.0 * math.pi * float(frequency)
    x, weight = _hankel_rule()
    lam = (x / r[:, None]).ravel()
    integrand = (
        _layer_voltage(lam, omega, stack, z, magnetic=False)
        - _layer_voltage(lam, 0.0, stack, z, magnetic=False)
        - _layer_voltage(lam, omega, stack, z, magnetic=True)
    ) / lam
    return integrand.reshape(r.size, x.size) @ weight / (2.0 * math.pi * r)


def _cells(points: np.ndarray, n_cells: int = 16) -> tuple[np.ndarray, np.ndarray]:
    """Square cells of the footprint for points ``(n, 2)``.

    Returns the mean position ``(m, 2)`` of the points in every occupied cell
    and the index of the cell of every point.
    """
    low = points.min(axis=0)
    cell = max(float((points.max(axis=0) - low).max()) / n_cells, 1e-9)
    key = np.floor((points - low) / cell * (1.0 - 1e-12)).astype(int)
    _, index = np.unique(key, axis=0, return_inverse=True)
    index = index.ravel()
    count = np.bincount(index).astype(float)
    centre = np.stack(
        [np.bincount(index, weights=points[:, k]) / count for k in range(2)], axis=1
    )
    return centre, index


def _node_potentials(result: "FieldResult", name: str) -> np.ndarray | None:
    """Potentials of an electrode or a junction in V, one per frequency."""
    values = result.electrode_potentials.get(name)
    if values is None:
        values = (result.metadata.get("junction_potentials") or {}).get(name)
    return None if values is None else np.asarray(values, dtype=complex)


class _FrequencyChange:
    r"""Relative change of the impedances of a solved world by the frequency term.

    First order. With one source the change is the power that the term adds
    with the solved leakage currents, over the power of the source,
    $\Delta Z/Z = \sum_{ij} I_i I_j \Delta K(r_{ij}) / (I U)$. With several
    sources these powers cancel or average, so every source gets the change of
    its own voltage, $\sum_j \Delta K(r_{sj}) I_j / U_s$ (without the
    redistribution of the currents), and the largest one counts. A source at a
    junction without leakage has no place of its own in the sum: then the mean
    over the power of all sources remains.

    Between solved frequencies the currents and voltages are interpolated.
    """

    def __init__(
        self,
        frequencies: np.ndarray,
        stack: "LayerStack",
        points: np.ndarray,
        currents: np.ndarray,
        feeds: list[tuple[str, np.ndarray, np.ndarray, np.ndarray | None]],
    ) -> None:
        strength = np.abs(currents).sum(axis=1)
        depth = float(np.average(points[:, 2], weights=strength))
        h_1 = float(stack.h[0])
        self.stack = stack
        self.depth = min(max(depth, 0.02 * h_1), 0.98 * h_1)
        self.log_f = np.log(frequencies)
        centre, index = _cells(points[:, :2])
        self.currents = np.zeros((len(centre), currents.shape[1]), dtype=complex)
        np.add.at(self.currents, index, currents)
        self.distance = np.linalg.norm(centre[:, None, :] - centre[None, :, :], axis=2)
        extent = max(float(self.distance.max()), 1.0)
        self.grid = np.concatenate([[0.0], np.geomspace(1e-3 * extent, extent, 40)])
        self.feeds = []
        for name, current, voltage, share in feeds:
            cells = None
            if share is not None:
                cells = np.bincount(index, weights=share, minlength=len(centre))
            self.feeds.append((name, current, voltage, cells))

    def _at(self, values: np.ndarray, frequency: float) -> np.ndarray:
        """``values`` (last axis: solved frequencies) at one frequency.

        Linear in the logarithm of the frequency, constant beyond both ends.
        """
        if self.log_f.size == 1:
            return values[..., 0]
        k = int(np.searchsorted(self.log_f, math.log(frequency)))
        k = min(max(k, 1), self.log_f.size - 1)
        low, high = self.log_f[k - 1], self.log_f[k]
        t = min(max((math.log(frequency) - low) / (high - low), 0.0), 1.0)
        return (1.0 - t) * values[..., k - 1] + t * values[..., k]

    def __call__(self, frequency: float) -> tuple[complex, str]:
        """Complex relative change and the electrode of the source it is for."""
        term = frequency_term(self.grid, frequency, self.stack, self.depth)
        matrix = np.interp(self.distance, self.grid, term.real) + 1j * np.interp(
            self.distance, self.grid, term.imag
        )
        shift = matrix @ self._at(self.currents, frequency)
        if len(self.feeds) > 1 and all(cells is not None for *_, cells in self.feeds):
            changes = [
                (complex(cells @ shift / self._at(voltage, frequency)), name)
                for name, _, voltage, cells in self.feeds
            ]
            return max(changes, key=lambda item: abs(item[0]))
        power = sum(
            self._at(current * voltage, frequency)
            for _, current, voltage, _ in self.feeds
        )
        added = self._at(self.currents, frequency) @ shift
        return complex(added / power), self.feeds[0][0]


def galvanic_frequency_change(result: "FieldResult") -> _FrequencyChange | None:
    """Estimate of the change of the impedances by the frequency term.

    Returns
    -------
    _FrequencyChange or None
        Callable with the frequency in Hz; ``None`` for a homogeneous soil,
        without a frequency above 0 Hz and for results without a source that
        feeds current or without segments.
    """
    from groundfield.solver._layered import as_layer_stack

    if result.soil is None or not result.point_sources:
        return None
    stack = as_layer_stack(result.soil)
    frequencies = np.asarray(result.frequencies, dtype=float)
    ascending, solved = np.unique(frequencies, return_index=True)
    ascending, solved = ascending[ascending > 0.0], solved[ascending > 0.0]
    if stack.n_layers < 2 or not solved.size:
        return None
    points = np.array([s.position for s in result.point_sources], dtype=float)
    lengths = np.array([s.length for s in result.point_sources], dtype=float)
    owners = np.array([s.electrode_name for s in result.point_sources])
    currents = np.array([s.current for s in result.point_sources], dtype=complex)
    if not np.all(np.isfinite(currents)) or not np.any(currents[:, solved]):
        return None
    feeds = []
    for source in result.sources:
        current = np.asarray(source.current, dtype=complex)
        if current.size != frequencies.size:
            return None
        voltage = np.zeros(frequencies.size, dtype=complex)
        share: np.ndarray | None = np.zeros(len(points))
        for name, sign in ((source.attached_to, 1.0), (source.return_to, -1.0)):
            if name is None:
                continue
            potential = _node_potentials(result, name)
            if potential is None:
                return None
            voltage += sign * potential
            own = np.where(owners == name, lengths, 0.0)
            if share is not None and own.any():
                share = share + sign * own / own.sum()
            else:
                share = None
        if np.all(current[solved] * voltage[solved] != 0.0):
            feeds.append((source.attached_to, current[solved], voltage[solved], share))
    if not feeds:
        return None
    return _FrequencyChange(ascending, stack, points, currents[:, solved], feeds)


def _limit_frequency(
    change: "Callable[[float], float]", frequencies: np.ndarray, value: float
) -> float:
    """Frequency in Hz where ``change`` reaches the tolerance.

    ``change`` grows with the frequency and is ``value`` above the tolerance
    at the largest of the solved ``frequencies``. A bisection of these gives a
    bracket, at most four secant steps in double logarithmic scale refine it.
    """
    tolerance = GALVANIC_FREQUENCY_TOLERANCE
    solved = np.unique(frequencies[frequencies > 0.0])
    high, high_value = float(solved[-1]), value
    below, above = -1, solved.size - 1
    low, low_value = 0.0, 0.0
    while above - below > 1:
        middle = (above + below) // 2
        value = change(float(solved[middle]))
        if value >= tolerance:
            above, high, high_value = middle, float(solved[middle]), value
        else:
            below, low, low_value = middle, float(solved[middle]), value
    while low_value <= 0.0 and high > 1e-3:
        value = change(0.1 * high)
        if value >= tolerance:
            high, high_value = 0.1 * high, value
        else:
            low, low_value = 0.1 * high, max(value, 1e-300)
    for _ in range(4):
        if low_value <= 0.0:
            break
        t = math.log(tolerance / low_value) / math.log(high_value / low_value)
        guess = low * (high / low) ** t
        value = change(guess)
        if abs(value / tolerance - 1.0) < 0.01:
            return guess
        if value >= tolerance:
            high, high_value = guess, value
        else:
            low, low_value = guess, value
    return high


def _warn_galvanic_frequency(result: "FieldResult") -> None:
    """Emit :class:`GalvanicFrequencyWarning`.

    The change grows with the frequency, so the highest one decides; the
    others are only looked at when it is above the tolerance.
    """
    from groundfield.solver.registry import warn_external

    if "penetration_depth" not in result.metadata:  # no inductive conductor
        return
    estimate = galvanic_frequency_change(result)
    if estimate is None:
        return
    frequencies = np.asarray(result.frequencies, dtype=float)
    highest = float(np.max(frequencies))
    change, name = estimate(highest)
    if not abs(change) >= GALVANIC_FREQUENCY_TOLERANCE:
        return
    limit = _limit_frequency(lambda f: abs(estimate(f)[0]), frequencies, abs(change))
    magnitude = 100.0 * (1.0 / abs(1.0 + change) - 1.0)
    angle = -math.degrees(np.angle(1.0 + change))
    warn_external(
        f"Backend '{result.backend}': the galvanic kernel of a layered soil is "
        "taken at direct current. In this world that changes the impedance at "
        f"'{name}' by about {100.0 * abs(change):.2g} % at {highest:g} Hz "
        f"(magnitude {magnitude:+.2g} %, angle {angle:+.2g} degrees; first-order "
        "estimate), because at higher frequencies the current keeps to the more "
        "conductive layers instead of spreading into the resistive ones. The "
        f"change reaches {100.0 * GALVANIC_FREQUENCY_TOLERANCE:g} % at about "
        f"{float(f'{limit:.2g}'):g} Hz: restrict Engine.frequencies to lower "
        "values, or read the values above it with this error.",
        GalvanicFrequencyWarning,
    )


# ---------------------------------------------------------------------
# Long strips as equipotential electrodes
# ---------------------------------------------------------------------


def longitudinal_impedance(
    frequency: float, radius: float, resistivity: float
) -> complex:
    r"""Impedance per length in Ω/m of a steel wire with earth return.

    Direct-current resistance of a round steel wire of ``radius`` m plus the
    low-frequency (Carson) earth-return impedance $\omega\mu_0/8 +
    j\omega\frac{\mu_0}{2\pi}\ln(D_e/a)$ with $D_e = 658.9\sqrt{\rho/f}$ m for
    the soil ``resistivity`` in Ω·m.
    """
    z = complex(_STEEL_RESISTIVITY / (math.pi * radius**2))
    if frequency > 0.0:
        omega = 2.0 * math.pi * frequency
        depth = 658.9 * math.sqrt(resistivity / frequency)
        z += omega * _MU_0 / 8.0
        z += (
            1j * omega * _MU_0 / (2.0 * math.pi) * math.log(max(depth / radius, math.e))
        )
    return z


def _long_wire(electrode) -> tuple[float, int] | None:
    """Length in m and number of the wires that lead away from the feed.

    One for a strip or an open polyline, taken as fed at one end, the arms of
    a star, fed at its centre; ``None`` for the other electrodes.
    """
    if electrode.kind == "star":
        return float(electrode.arm_length), int(electrode.n_arms)
    is_open = electrode.kind == "polyline" and not getattr(electrode, "closed", False)
    if electrode.kind != "strip" and not is_open:
        return None
    length = sum(
        float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())
        for p in electrode.wire_polylines()
    )
    return length, 1


def long_electrode_errors(
    world: "World", result: "FieldResult"
) -> list[tuple[str, float, float, float]]:
    """Strips, open polylines and stars whose own impedance matters.

    Returns
    -------
    list of tuple
        ``(electrode, length in m, frequency in Hz, error)`` with the relative
        amount by which the impedance is too low (fed at one end, a star at its
        centre; its length is that of an arm), one entry per electrode at its
        worst frequency, worst first; only errors of at least
        :data:`LONG_ELECTRODE_TOLERANCE`.
    """
    from groundfield.solver._layered import as_layer_stack

    if world.soil is None:
        return []
    rho = float(as_layer_stack(world.soil).rhos[-1])
    out = []
    for e in world.electrodes:
        wire = _long_wire(e)
        potentials = result.electrode_potentials.get(e.name)
        currents = result.electrode_currents.get(e.name)
        if wire is None or potentials is None or currents is None:
            continue
        length, n_wires = wire
        worst = (0.0, 0.0)
        for f, u, i in zip(result.frequencies, potentials, currents, strict=True):
            if i == 0.0:
                continue
            earth = (u / i).real
            if not math.isfinite(earth) or earth <= 0.0:
                continue
            z = longitudinal_impedance(float(f), float(e.wire_radius), rho)
            # Every wire of the star takes its share of the current.
            x = np.sqrt(z * length / (n_wires * earth))
            true = abs(x / np.tanh(x))
            worst = max(worst, (1.0 - 1.0 / true, float(f)))
        if worst[0] >= LONG_ELECTRODE_TOLERANCE:
            out.append((e.name, length, worst[1], worst[0]))
    return sorted(out, key=lambda item: -item[3])


def _warn_long_electrodes(world: "World", result: "FieldResult") -> None:
    """Emit :class:`LongElectrodeWarning`."""
    from groundfield.solver.registry import warn_external

    hits = long_electrode_errors(world, result)
    if not hits:
        return
    name, length, f, error = hits[0]
    n = len(hits)
    is_star = world.get_electrode(name).kind == "star"
    warn_external(
        f"{n} long electrode{'s are' if n != 1 else ' is'} solved without the "
        f"voltage drop along {'them' if n != 1 else 'it'} (e.g. '{name}', "
        f"{'arms of ' if is_star else ''}{length:.4g} m): an electrode is one "
        f"equipotential body. Fed at {'its centre' if is_star else 'one end'}, "
        f"steel wires of this radius read about {100.0 * error:.2g} % too low an "
        f"impedance at {f:g} Hz (copper less at 50 Hz). Model them as conductors "
        "with coupling_to_soil='galvanic', inductance_model='neumann' and "
        "discretize_segment_length.",
        LongElectrodeWarning,
    )


def advise(world: "World", result: "FieldResult") -> None:
    """Run the checks of this module on a finished solve.

    Warns
    -----
    PointKernelDistanceWarning, GalvanicFrequencyWarning, LongElectrodeWarning
        See the classes.
    """
    _warn_close_segments(world, result)
    _warn_galvanic_frequency(result)
    _warn_long_electrodes(world, result)
