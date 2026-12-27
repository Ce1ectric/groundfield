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
  frequency (:func:`galvanic_frequency_changes` is the size,
  :func:`frequency_term` the missing part);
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
#: are reported by :func:`close_segments`.
POINT_KERNEL_REACH = 0.5

#: The safety functions compare points with lines where a foot is closer to a
#: segment than this many of its lengths. Farther away the difference is below
#: 2 % of the potential of the segment, beyond its end too.
POINT_FIELD_REACH = 1.25

#: Change of the largest touch or step voltage of a call, points against lines
#: with the same currents, from which the safety functions raise
#: :class:`PointKernelDistanceWarning`.
POINT_FIELD_TOLERANCE = 0.05

#: Segments count as parallel within about 10 degrees, and as beside each
#: other when their projections on the axis overlap by this share of the
#: shorter one (the next segment of the same wire does not overlap).
_PARALLEL_COSINE = 0.985
_MIN_OVERLAP = 0.1

#: Two crossing segments whose midpoints are closer than this many lengths of
#: the longer one are reported by :func:`close_segments`.
CROSSING_REACH = 0.2

#: :func:`point_kernel_change` integrates the pairs whose midpoints are closer
#: than this many lengths of the longer segment. The next segment of the same
#: wire, or of a ring of eight or more segments, is farther away.
_PAIR_REACH = 0.9

#: Mean absolute change of the potential along a wire, points against lines
#: with the solved currents, over the largest potential, from which the solve
#: raises :class:`PointKernelDistanceWarning`.
POINT_KERNEL_TOLERANCE = 0.03

#: Estimated change of the impedance from which
#: :class:`GalvanicFrequencyWarning` is raised.
GALVANIC_FREQUENCY_TOLERANCE = 0.05

#: Most frequencies at which :func:`galvanic_frequency_changes` evaluates it.
_CHECKED_FREQUENCIES = 6

#: Estimated error of the impedance from which :class:`LongElectrodeWarning`
#: is raised.
LONG_ELECTRODE_TOLERANCE = 0.10

#: Resistivity in Ω·m of the steel strip that
#: :func:`longitudinal_impedance` assumes (galvanised steel; the electrode
#: itself has no material).
_STEEL_RESISTIVITY = 0.15e-6

#: Voltages below this share of the largest potential are round-off: those of a
#: source of 0 V, an ideal short.
_ZERO_VOLTAGE = 1e-9


class PointKernelDistanceWarning(UserWarning):
    """The point kernel is used too close to a wire for its segment length.

    The point kernel (``kernel="point"``) replaces every segment by one point
    source at its midpoint. That is accurate from about one segment length on.
    Closer, it is not (wires of 5 mm radius, 0.8 m deep in 100 Ω·m, against an
    independent thin-wire solver):

    * **parallel wires**: two bonded 10 m strips with 0.5 m segments read an
      impedance 17 % / 5 % / 1 % too high at 5 / 10 / 20 cm distance, a passive
      strip beside a live one 40 % / 14 % / 3 % too much potential. A 30 m
      strip with 0.5 m segments and a bonded bare conductor in 5 m pieces 10 cm
      beside it reads 8 % too low, and 23 % when the conductor goes 2 m beyond
      both ends of the strip;
    * **crossing wires** whose segment midpoints nearly meet: a live and a
      passive 10 m strip that cross at 90 degrees 5 cm apart read -2.4 Ω with
      0.476 m segments instead of 13.8 Ω;
    * **surface potentials** (the helpers of :mod:`groundfield.safety`): above
      a bare 60 m conductor at a 2 m rod with pieces of 10 / 5 / 2 / 1 m the
      touch voltage is up to 141 % (its sign changes) / 50 % / 8 % / 3 % off.
      The helpers warn when a foot lies within 1.25 segment lengths of a
      segment and line sources with the same currents change the largest
      voltage of the call by 5 % or more, and give both values.

    :meth:`Engine.solve <groundfield.solver.engine.Engine.solve>` replaces the
    points of close segments by lines with the solved currents and warns when
    that changes the potential along an electrode or a conductor by 3 % or
    more of the largest potential (mean of the absolute change over the
    length). This is a first-order estimate, 17.5 % for the 17 % above. For
    separate wires it stands for the error of their potentials, for bonded
    ones for that of the current split and of the potential next to them; the
    impedance of bonded wires is often less wrong and can be right.

    Remedy: the line kernel (``Engine.kernel="line"``, the default), which
    integrates close wires exactly. With the point kernel a segment length (for
    a conductor ``Conductor.discretize_segment_length``) of at most twice the
    distance between wires, better the distance itself, and of at most the
    distance of a foot, a quarter of it above the end of a wire (a rod head).
    Where a star or a wire without a source is close, the image family needs
    ``backend="mom"``: its uniform current per wire is the larger error there.
    """


class GalvanicFrequencyWarning(UserWarning):
    r"""The direct-current galvanic kernel is too coarse at this frequency.

    The impedance between two earthed points of a line has a part per length
    (Carson, Pollaczek, Sommerfeld), which the solve evaluates at every
    frequency, and a part of the line ends, $K(r; \omega)$. The solve takes the
    ends at direct current, $K(r; 0)$. Over a more resistive lower layer that
    is too much at frequency: the current keeps to the top layer instead of
    spreading below it, and the more so the thicker the top layer. A station
    with four lines of five houses, 30 m apart, reads a magnitude too high by
    (full solve with the term, 50 Hz / 250 Hz / 1 kHz) 0.21 / 1.1 / 5.0 % in
    30/1000 Ω·m with $h_1$ = 2 m, 0.75 / 3.9 / 16 % with 5 m and
    3.5 / 16 / 54 % with 15 m. The change does not always grow with the
    frequency: five 3 m rods 400 m apart in 10/1000 Ω·m with $h_1$ = 40 m read
    7.2 % too much at 50 Hz and 4.9 % at 1 kHz.

    Over a more conductive lower layer it reads too low by less than 1 % at
    1 kHz (0.28 % in 1000/30 Ω·m with $h_1$ = 15 m, 0.8 % in 100/10 Ω·m with
    5 m), in homogeneous soil too high by less than 0.5 % (0.2 % in 100 Ω·m,
    0.4 % in 30 Ω·m).

    The warning is raised from a change of the complex impedance by 5 % on
    (magnitude and angle), only with an ``inductance_model``. It gives the
    largest change at the solved frequencies, of more than six at six of them
    spread over the range (always the lowest above zero and the highest), and
    the highest of these up to which the change stays below 5 %.
    The size is a perturbation estimate of first order with the solved leakage
    currents, in the networks above within 0.2 percentage points of the full
    solve. With several sources it is the change of voltage over current at
    the source where that is largest.

    Remedy: restrict ``Engine.frequencies`` to the frequencies with a small
    change, or read the others with the stated error.
    """


class LongElectrodeWarning(UserWarning):
    r"""A long strip or star is solved without the voltage drop along it.

    Every electrode is one equipotential body. A strip or an open polyline of
    some 100 m is not: its own impedance per length raises the impedance at
    the feeding point. The size is that of a uniform line fed at one end,
    $|\gamma L \coth \gamma L| - 1$ with $\gamma^2 L^2 = z' L / R_E$, the
    solved earthing resistance $R_E$ of the electrode and the impedance per
    length $z'$ of a wire of its radius with earth return. The wire has the
    resistivity of steel and is taken as non-magnetic, like every conductor of
    the package; real steel drops more (300 m in 100 Ω·m at 50 Hz: 19 %, with a
    relative permeability of 100 23 %). A star of $n$ arms of length $L$ is $n$
    such lines fed at the centre, each with the earthing resistance $n R_E$.
    Measured against the same wires as galvanic conductors with the
    resistivity of steel (5 mm radius) in 100 Ω·m, 50 Hz / 1 kHz: a 300 m strip
    reads 18 % / 50 % too low, a 100 m strip 2 % / 5 %, a star with four arms
    of 300 m 15 % / 44 %; the estimates are 19 % / 52 %, 3 % / 7 % and
    15 % / 45 %. The warning is raised from 10 % on.

    Grids, closed loops, rings and strips bonded into a grid are not checked
    as a whole, although the same limit holds for them: a grid of
    100 m x 100 m with 4 x 4 meshes, steel, fed at a corner in 50 Ω·m, reads
    13 % / 40 % too low, in 100 Ω·m 7 % / 20 %.

    Remedy: model the wires as conductors with
    ``coupling_to_soil="galvanic"``, ``inductance_model="neumann"``,
    ``discretize_segment_length``, ``cross_section="from_radius"`` and the
    ``resistivity`` of the metal, starting at an electrode (a rod or a short
    piece of the strip) that holds the source.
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
        follow each other on one axis and crossing ones that share an end (the
        arms of a star, a corner): these are close at any segment length.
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
    if not i.size:
        return []
    half = 0.5 * lengths[:, None] * directions
    distance, s, t = segment_distance(
        points[i] - half[i],
        points[i] + half[i],
        points[j] - half[j],
        points[j] + half[j],
    )
    tolerance = 1e-4
    share_an_end = (
        (distance < tolerance * lengths[i])
        & (np.minimum(s, 1.0 - s) < tolerance)
        & (np.minimum(t, 1.0 - t) < tolerance)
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
        if parallel[k] or not share_an_end[k]
    ]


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
    """Mean absolute change along the wire over the largest potential."""
    name: str
    """Electrode or conductor whose potential changes."""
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

    with the solved currents :math:`I_j`. The size is the mean of
    :math:`|\Delta U_i|` over the length of an electrode or a conductor. The
    mean with the sign would not do: beside a wire with long segments the
    currents of one with short segments already follow the points, so that
    the changes cancel although the solution is wrong.

    Returns
    -------
    PointKernelChange or None
        The worst electrode or conductor and frequency; ``None`` for results
        of another kernel, without segments, without close pairs or without
        the potential of a wire (a custom backend).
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
    change = csr_matrix((delta, (i, j)), shape=(n, n)) @ currents
    known = {
        **(result.metadata.get("conductor_node_potentials") or {}),
        **result.electrode_potentials,
    }
    if any(name not in known for name in owners):
        return None
    potentials = np.array([known[name] for name in owners], dtype=complex)
    lines = np.abs(mean @ (np.nan_to_num(potentials) + change))
    share = mean @ np.abs(change) / np.maximum(np.max(lines, axis=0), 1e-300)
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
        frequency=float(result.frequencies[k]),
        pair=(names[low], names[high]),
        distance=float(gap[0]),
        length=float(max(lengths[a], lengths[b])),
    )


def line_kernel_of(backend: str) -> str:
    """How a user of ``backend`` gets the line kernel, for a message.

    A registered backend may implement the point kernel only.
    """
    from groundfield.solver import registry

    try:
        spec = registry._implementation(registry.get_backend(backend))
    except ValueError:  # a result of another program
        return "the line kernel"
    if registry.effective_kernel(spec, "line") == "line":
        return "the line kernel (Engine.kernel='line', the default)"
    return "a backend with the line kernel (backend='mom' or 'image')"


def _current_varies(
    world: "World", result: "FieldResult", names: tuple[str, ...]
) -> bool:
    """Whether one uniform current per wire misdescribes one of these wires.

    So it does for the arms of a star, whose current crowds to the tips, and for a
    wire bonded to no source, alone or with others: its current enters at one end
    and leaves at the other.
    """
    currents = result.electrode_currents
    total = max((abs(i) for v in currents.values() for i in v), default=0.0)
    stars = {e.name for e in world.electrodes if e.kind == "star"}

    def passive(name: str) -> bool:
        bonded = [currents[n] for n in result.clusters.get(name, []) if n in currents]
        sums = [abs(sum(at)) for at in zip(*bonded, strict=True)]
        return bool(sums) and max(sums) <= 1e-9 * total

    return any(name in stars or passive(name) for name in names)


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
    meet = change.distance < 1e-3
    apart = "which meet or cross" if meet else f"{change.distance:.3g} m apart"
    remedy = (
        f"segments of at most {2.0 * change.distance:.2g} m"
        if change.distance >= 0.01
        else "shorter segments"
    )
    remedy += " (Engine.segment_length, Conductor.discretize_segment_length)"
    # At the point where wires meet no kernel replaces short segments: the
    # current crowds away from it along each of them.
    if result.backend.startswith("image") and (
        meet or _current_varies(world, result, change.pair)
    ):
        way_out = (
            "backend='mom' with the line kernel (Engine.kernel='line', the default), "
            "which integrates close wires exactly and lets the current vary along "
            "them"
        )
        way_out += f", and {remedy}" if meet else ""
    else:
        way_out = (
            f"{line_kernel_of(result.backend)}, which integrates close wires "
            f"exactly, {'and' if meet else 'or'} {remedy}"
        )
    warn_external(
        f"Backend '{result.backend}': the point kernel takes segments of "
        f"{change.length:.3g} m as single points, too coarse for {wires}, "
        f"{apart}. With line sources and the same currents the potential along "
        f"'{change.name}' changes by {100.0 * change.share:.0f} % of the largest "
        f"potential{at} (mean of the absolute change, first-order estimate). The "
        "potentials of separate wires, the current split between bonded ones and "
        "the potential next to them can be off by that order, the impedance of "
        f"bonded wires often by less. Use {way_out}.",
        PointKernelDistanceWarning,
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


def _largest_potentials(result: "FieldResult") -> np.ndarray:
    """Largest magnitude of the electrode potentials in V per frequency."""
    values = np.array(list(result.electrode_potentials.values()), dtype=complex)
    return np.max(np.abs(values), axis=0, initial=0.0)


def _checked_frequencies(frequencies: np.ndarray) -> np.ndarray:
    """Indices of the solved frequencies above 0 Hz to look at, ascending.

    All of them up to :data:`_CHECKED_FREQUENCIES`; of more the lowest, the
    highest and others spread over the range in logarithmic scale.
    """
    values, index = np.unique(frequencies, return_index=True)
    index, scale = index[values > 0.0], np.log(values[values > 0.0])
    if index.size <= _CHECKED_FREQUENCIES:
        return index
    wanted = np.linspace(scale[0], scale[-1], _CHECKED_FREQUENCIES)
    return index[np.unique(np.abs(scale[:, None] - wanted).argmin(axis=0))]


def _place_of_node(
    world: "World",
    name: str,
    owners: list[str],
    points: np.ndarray,
    lengths: np.ndarray,
) -> np.ndarray | None:
    """Share of every segment in the place of an electrode or a junction.

    The segments of the electrode by their length, for a junction the nearest.
    """
    own = np.where([owner == name for owner in owners], lengths, 0.0)
    if not own.any():
        position = next((j.position for j in world.junctions if j.name == name), None)
        if position is None:
            return None
        own[np.argmin(np.linalg.norm(points - np.array(position), axis=1))] = 1.0
    return own / own.sum()


def galvanic_frequency_changes(
    world: "World", result: "FieldResult"
) -> list[tuple[float, complex, str]]:
    r"""Relative change of the impedances of a solved world by the frequency term.

    First order. With one source the change is the power that the term adds
    with the solved leakage currents, over the power of the source,
    $\Delta Z/Z = \sum_{ij} I_i I_j \Delta K(r_{ij}) / (I U)$. With several
    sources these powers cancel or average, so every source gets the change of
    its own voltage, $\sum_j \Delta K(r_{sj}) I_j / U_s$ (without the
    redistribution of the currents), and the largest one counts.

    Returns
    -------
    list of tuple
        ``(frequency in Hz, relative change, name of the fed node)`` for at
        most :data:`_CHECKED_FREQUENCIES` solved frequencies, ascending. Empty
        for a homogeneous soil, without a frequency above 0 Hz and for results
        without a source that feeds current or without segments.
    """
    from groundfield.solver._layered import as_layer_stack

    if result.soil is None or not result.point_sources:
        return []
    stack = as_layer_stack(result.soil)
    frequencies = np.asarray(result.frequencies, dtype=float)
    checked = _checked_frequencies(frequencies)
    if stack.n_layers < 2 or not checked.size:
        return []
    points = np.array([s.position for s in result.point_sources], dtype=float)
    lengths = np.array([s.length for s in result.point_sources], dtype=float)
    owners = [s.electrode_name for s in result.point_sources]
    currents = np.array([s.current for s in result.point_sources], dtype=complex)
    if not np.all(np.isfinite(currents)) or not np.any(currents[:, checked]):
        return []

    centre, index = _cells(points[:, :2])
    leaked = np.zeros((len(centre), frequencies.size), dtype=complex)
    np.add.at(leaked, index, currents)
    feeds = []
    for source in result.sources:
        current = np.asarray(source.current, dtype=complex)
        if current.size != frequencies.size:
            return []
        voltage = np.zeros(frequencies.size, dtype=complex)
        cells = np.zeros(len(centre))
        for name, sign in ((source.attached_to, 1.0), (source.return_to, -1.0)):
            if name is None:
                continue
            potential = _node_potentials(result, name)
            place = _place_of_node(world, name, owners, points, lengths)
            if potential is None or place is None:
                return []
            voltage += sign * potential
            cells += sign * np.bincount(index, weights=place, minlength=len(centre))
        feeds.append((source.attached_to, current, voltage, cells))

    depth = float(np.average(points[:, 2], weights=np.abs(currents).sum(axis=1)))
    h_1 = float(stack.h[0])
    depth = min(max(depth, 0.02 * h_1), 0.98 * h_1)
    distance = np.linalg.norm(centre[:, None, :] - centre[None, :, :], axis=2)
    extent = max(float(distance.max()), 1.0)
    grid = np.concatenate([[0.0], np.geomspace(1e-3 * extent, extent, 40)])
    out = []
    zero = _ZERO_VOLTAGE * _largest_potentials(result)
    for k in checked:
        fed = [f for f in feeds if f[1][k] != 0.0 and zero[k] < abs(f[2][k]) < np.inf]
        if not fed:
            continue
        term = frequency_term(grid, frequencies[k], stack, depth)
        matrix = np.interp(distance, grid, term.real) + 1j * np.interp(
            distance, grid, term.imag
        )
        shift = matrix @ leaked[:, k]
        if len(fed) == 1:
            name, current, voltage, _ = fed[0]
            change = leaked[:, k] @ shift / (current[k] * voltage[k])
        else:
            change, name = max(
                ((cells @ shift / voltage[k], name) for name, _, voltage, cells in fed),
                key=lambda item: abs(item[0]),
            )
        out.append((float(frequencies[k]), complex(change), name))
    return out


def _warn_galvanic_frequency(world: "World", result: "FieldResult") -> None:
    """Emit :class:`GalvanicFrequencyWarning`."""
    from groundfield.solver.registry import warn_external

    if "penetration_depth" not in result.metadata:  # no inductive conductor
        return
    changes = galvanic_frequency_changes(world, result)
    if not changes:
        return
    f, change, name = max(changes, key=lambda item: abs(item[1]))
    if not abs(change) >= GALVANIC_FREQUENCY_TOLERANCE:
        return
    magnitude = 100.0 * (1.0 / abs(1.0 + change) - 1.0)
    angle = -math.degrees(np.angle(1.0 + change))
    above = [abs(c) >= GALVANIC_FREQUENCY_TOLERANCE for _, c, _ in changes].index(True)
    tolerance = f"{100.0 * GALVANIC_FREQUENCY_TOLERANCE:g} %"
    advice = (
        f"it stays below {tolerance} up to {changes[above - 1][0]:g} Hz: restrict "
        "Engine.frequencies to that, or read the values above it with this error."
        if above
        else f"it reaches {tolerance} already at the lowest one: read the values "
        "with this error."
    )
    warn_external(
        f"Backend '{result.backend}': the galvanic kernel of a layered soil is "
        "taken at direct current. In this world that changes the impedance at "
        f"'{name}' by about {100.0 * abs(change):.2g} % at {f:g} Hz "
        f"(magnitude {magnitude:+.2g} %, angle {angle:+.2g} degrees; first-order "
        "estimate), because at higher frequencies the current keeps to the more "
        "conductive layers instead of spreading into the resistive ones. Of the "
        f"frequencies checked ({', '.join(f'{c[0]:g}' for c in changes)} Hz) this is "
        f"the largest change; {advice}",
        GalvanicFrequencyWarning,
    )


# ---------------------------------------------------------------------
# Long strips as equipotential electrodes
# ---------------------------------------------------------------------


def longitudinal_impedance(
    frequency: float, radius: float, resistivity: float
) -> complex:
    r"""Impedance per length in Ω/m of a non-magnetic steel wire with earth return.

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
    largest = _largest_potentials(result)
    out = []
    for e in world.electrodes:
        wire = _long_wire(e)
        potentials = result.electrode_potentials.get(e.name)
        currents = result.electrode_currents.get(e.name)
        if wire is None or potentials is None or currents is None:
            continue
        length, n_wires = wire
        worst = (0.0, 0.0)
        for f, u, i, zero in zip(
            result.frequencies, potentials, currents, largest, strict=True
        ):
            if i == 0.0 or abs(u) <= _ZERO_VOLTAGE * zero:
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
        f"wires of this radius with the resistivity of steel read about "
        f"{100.0 * error:.2g} % too low an impedance at {f:g} Hz (taken as "
        "non-magnetic: real steel more; copper less at 50 Hz). Model them as "
        "conductors with coupling_to_soil='galvanic', inductance_model='neumann', "
        "discretize_segment_length, cross_section='from_radius' and their "
        "resistivity, from an electrode at the feed (a rod, or a first short "
        "piece of the strip) on.",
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
    _warn_galvanic_frequency(world, result)
    _warn_long_electrodes(world, result)
