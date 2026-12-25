"""Advisories on a finished solve: known model limits with their size (private).

:meth:`Engine.solve <groundfield.solver.engine.Engine.solve>` calls
:func:`advise` once per solve. Each check compares the solved world with a
limit of the model that the solve itself cannot see, estimates the size of
the error and warns with that number and the way out:

* :func:`_warn_close_segments` — :class:`PointKernelDistanceWarning`: the
  point kernel takes a segment as one point, which is wrong for a wire beside
  it at less than half a segment length;
* :func:`_warn_galvanic_frequency` — :class:`GalvanicFrequencyWarning`: the
  galvanic kernel of a layered soil is the direct-current one at every
  frequency (:func:`frequency_term` is the missing part);
* :func:`_warn_long_electrodes` — :class:`LongElectrodeWarning`: a strip or
  an open polyline is one equipotential electrode, without the voltage drop
  along it.

The checks read the :class:`~groundfield.solver.result.FieldResult` only and
change no number.
"""

from __future__ import annotations

import math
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

#: Two parallel segments beside each other at less than this many segment
#: lengths draw :class:`PointKernelDistanceWarning`, and so does a field point
#: this close to a segment.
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
    """The point kernel is used closer to a wire than half a segment length.

    The point kernel (``mom``, ``mom_sommerfeld``, ``kernel="point"`` of the
    image family) replaces every segment by one point source at its midpoint.
    That is accurate from about one segment length on. Closer, it is not:

    * **parallel wires** (:meth:`Engine.solve
      <groundfield.solver.engine.Engine.solve>`): two 10 m strips in
      100 Ω·m with 0.5 m segments, bonded, read an impedance 16.8 % / 5.0 % /
      0.7 % too high at 5 / 10 / 20 cm distance, and the touch voltage 1 m
      beside them 33 % / 9.8 % / 1.0 % too high; a passive strip beside a
      live one reads 40 % / 14 % / 3 % too much potential;
    * **surface potentials** (the helpers of :mod:`groundfield.safety`): 0.8 m
      above a bare conductor with pieces of 10 / 5 / 2 / 1 m the touch voltage
      is off by up to 50 % / 50 % / 12 % / 3 %. The helpers warn when line
      sources with the same currents change the largest voltage of the call by
      5 % or more, and give both values.

    Remedy: a segment length (for a conductor
    ``Conductor.discretize_segment_length``) of at most twice the distance,
    better the distance itself, or ``backend="image"``, whose line kernel
    integrates close wires exactly.
    """


class GalvanicFrequencyWarning(UserWarning):
    r"""The direct-current galvanic kernel is too coarse at this frequency.

    The impedance between two earthed points of a line has a part per length
    (Carson, Pollaczek, Sommerfeld), which the solve evaluates at every
    frequency, and a part of the line ends, $K(r; \omega)$. The solve takes the
    ends at direct current, $K(r; 0)$. In homogeneous soil the difference is
    small (0.2 % of the impedance at 1 kHz). In a layered soil with a more
    conductive top layer it is not: above some 100 Hz the current keeps to the
    top layer instead of spreading in the resistive layer below. Networks of
    ten and twenty earth electrodes read an impedance 5 % … 16 % too high at
    1 kHz (30/200, 100/1000 and 30/1000 Ω·m) and 0.2 % … 0.8 % at 50 Hz. Over
    a more conductive lower layer the difference stays below 0.3 %.

    The warning gives the size for the solved world: a perturbation estimate
    of first order, $\Delta Z = \sum_{ij} I_i I_j [K(r_{ij}; \omega) -
    K(r_{ij}; 0)] / I^2$, with the solved leakage currents. It is raised from
    5 % on and only where conductors have an ``inductance_model``.

    Remedy: restrict ``Engine.frequencies`` to the range below the frequency
    the message names, or read the values above it with the stated error.
    """


class LongElectrodeWarning(UserWarning):
    r"""A long strip is solved without the voltage drop along it.

    Every electrode is one equipotential body. A strip or an open polyline of
    some 100 m is not: its own impedance per length raises the impedance at
    the feeding point. The size is that of a uniform line fed at one end,
    $|\gamma L \coth \gamma L| - 1$ with $\gamma^2 L^2 = z' L / R_E$, the
    solved earthing resistance $R_E$ of the electrode and the impedance per
    length $z'$ of a steel wire of its radius with earth return. Measured
    against the same wire as a galvanic conductor in 100 Ω·m: a 300 m steel
    strip reads 19 % too low at 50 Hz and 49 % at 1 kHz, a 100 m strip 3 % and
    5 %. The warning is raised from 10 % on.

    Remedy: model the strip as a conductor with
    ``coupling_to_soil="galvanic"``, ``inductance_model="neumann"`` and
    ``discretize_segment_length``.
    """


# ---------------------------------------------------------------------
# Point kernel: parallel wires at less than half a segment length
# ---------------------------------------------------------------------


class ClosePair(NamedTuple):
    """Two parallel segments that the point kernel takes too coarsely."""

    first: int
    """Index of the longer segment."""
    second: int
    """Index of the shorter segment."""
    distance: float
    """Distance of the axes in m."""
    length: float
    """Length of the longer segment in m."""


def close_parallel_segments(
    points: np.ndarray, directions: np.ndarray, lengths: np.ndarray
) -> list[ClosePair]:
    """Parallel segments beside each other at less than half their length.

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
        Sorted by distance relative to the length, worst first. Segments that
        follow each other on one axis are not beside each other and not
        listed.
    """
    from scipy.spatial import cKDTree

    n = len(points)
    if n < 2:
        return []
    # Midpoints of segments beside each other lie within
    # hypot(POINT_KERNEL_REACH, 1) lengths of the longer one.
    reach = math.hypot(POINT_KERNEL_REACH, 1.0) * lengths
    tree = cKDTree(points)
    found: list[ClosePair] = []
    chunk = 512
    for start in range(0, n, chunk):
        rows = np.arange(start, min(start + chunk, n))
        near = tree.query_ball_point(points[rows], reach[rows])
        i = np.repeat(rows, [len(k) for k in near])
        j = np.concatenate([np.asarray(k, dtype=int) for k in near])
        longer = (lengths[j] < lengths[i]) | ((lengths[j] == lengths[i]) & (j > i))
        i, j = i[longer], j[longer]
        cosine = np.abs(np.einsum("ij,ij->i", directions[i], directions[j]))
        delta = points[j] - points[i]
        along = np.einsum("ij,ij->i", delta, directions[i])
        across = np.linalg.norm(delta - along[:, None] * directions[i], axis=1)
        overlap = 0.5 * (lengths[i] + cosine * lengths[j]) - np.abs(along)
        hit = (
            (cosine > _PARALLEL_COSINE)
            & (across < POINT_KERNEL_REACH * lengths[i] * (1.0 - 1e-9))
            & (overlap > _MIN_OVERLAP * lengths[j])
        )
        found += [
            ClosePair(int(a), int(b), float(d), float(lengths[a]))
            for a, b, d in zip(i[hit], j[hit], across[hit], strict=True)
        ]
    return sorted(found, key=lambda pair: pair.distance / pair.length)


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


def _warn_close_segments(result: "FieldResult") -> None:
    """Emit :class:`PointKernelDistanceWarning` for parallel wires."""
    from groundfield.solver.registry import warn_external

    if result.metadata.get("kernel") != "point":
        return
    arrays = _source_arrays(result)
    if arrays is None:
        return
    pairs = close_parallel_segments(*arrays)
    if not pairs:
        return
    worst = pairs[0]
    names = [_owner(result.point_sources[k].electrode_name) for k in worst[:2]]
    warn_external(
        f"Backend '{result.backend}': {len(pairs)} pair"
        f"{'s' if len(pairs) != 1 else ''} of parallel segments lie"
        f"{'' if len(pairs) != 1 else 's'} closer than half a segment length "
        f"(e.g. '{names[0]}' and '{names[1]}': {worst.distance:.3g} m at "
        f"{worst.length:.3g} m segments). The point kernel takes them as single "
        "points: two bonded strips at 0.1 / 0.2 / 0.4 segment lengths read "
        "+16.8 / +5.0 / +0.7 % impedance and +33 / +9.8 / +1 % touch voltage. "
        "Use a segment length of at most twice the distance "
        "(Engine.segment_length, Conductor.discretize_segment_length) or "
        "backend='image', whose line kernel integrates close wires exactly.",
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

    Parameters
    ----------
    r
        Horizontal distances in m, shape ``(n,)``.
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
    from scipy.special import j0

    r = np.atleast_1d(np.asarray(r, dtype=float))
    omega = 2.0 * math.pi * float(frequency)
    # The difference decays beyond the inverse skin depth of the most
    # conductive layer and the inverse thickness of the first one.
    skin = math.sqrt(omega * _MU_0 / float(np.min(stack.rhos)))
    top = 12.0 / min(float(stack.h[0]), z + 1.0) + 30.0 * skin
    step = min(2.0 / max(float(r.max()), 1e-6), 0.05 * top)
    edges = np.concatenate(
        [[0.0], np.geomspace(1e-6 * step, step, 40), np.arange(2.0 * step, top, step)]
    )
    node, weight = np.polynomial.legendre.leggauss(6)
    half = 0.5 * np.diff(edges)
    lam = (0.5 * (edges[:-1] + edges[1:])[:, None] + half[:, None] * node).ravel()
    integrand = (
        _layer_voltage(lam, omega, stack, z, magnetic=False)
        - _layer_voltage(lam, 0.0, stack, z, magnetic=False)
        - _layer_voltage(lam, omega, stack, z, magnetic=True)
    ) / lam
    weighted = (half[:, None] * weight).ravel() * integrand
    out = np.empty(r.size, dtype=complex)
    for k, distance in enumerate(r):
        out[k] = np.dot(j0(lam * distance), weighted)
    return out / (2.0 * math.pi)


def _binned_currents(
    points: np.ndarray, currents: np.ndarray, n_cells: int = 16
) -> tuple[np.ndarray, np.ndarray]:
    """Currents summed over square cells of the footprint.

    Returns the mean position ``(m, 2)`` of the sources of every occupied cell
    and the summed currents ``(m, n_frequencies)``.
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
    summed = np.zeros((count.size, currents.shape[1]), dtype=complex)
    np.add.at(summed, index, currents)
    return centre, summed


def _node_potentials(result: "FieldResult", name: str) -> np.ndarray | None:
    """Potentials of an electrode or a junction in V, one per frequency."""
    values = result.electrode_potentials.get(name)
    if values is None:
        values = (result.metadata.get("junction_potentials") or {}).get(name)
    return None if values is None else np.asarray(values, dtype=complex)


def galvanic_frequency_change(result: "FieldResult") -> np.ndarray | None:
    r"""Estimated relative change of the impedance by the frequency term.

    First order: the power the frequency term adds with the solved leakage
    currents, $\sum_{ij} I_i I_j \Delta K(r_{ij})$, over the power
    $\sum_s I_s U_s$ of the sources (for one current source $\Delta Z/Z$).

    Returns
    -------
    numpy.ndarray or None
        Complex relative change per frequency; ``None`` for a homogeneous soil
        and for results without sources or segments.
    """
    from groundfield.solver._layered import as_layer_stack

    if result.soil is None or not result.point_sources or not result.sources:
        return None
    stack = as_layer_stack(result.soil)
    if stack.n_layers < 2:
        return None
    n_freq = len(result.frequencies)
    power = np.zeros(n_freq, dtype=complex)
    for source in result.sources:
        current = np.asarray(source.current, dtype=complex)
        if current.size != n_freq:
            return None
        for name, sign in ((source.attached_to, 1.0), (source.return_to, -1.0)):
            if name is None:
                continue
            potential = _node_potentials(result, name)
            if potential is None:
                return None
            power += sign * current * potential
    points = np.array([s.position for s in result.point_sources], dtype=float)
    currents = np.array([s.current for s in result.point_sources], dtype=complex)
    strength = np.abs(currents).sum(axis=1)
    if not np.all(np.isfinite(currents)) or strength.sum() <= 0.0:
        return None
    depth = float(np.average(points[:, 2], weights=strength))
    h_1 = float(stack.h[0])
    depth = min(max(depth, 0.02 * h_1), 0.98 * h_1)
    centre, summed = _binned_currents(points[:, :2], currents)
    distance = np.linalg.norm(centre[:, None, :] - centre[None, :, :], axis=2)
    extent = max(float(distance.max()), 1.0)
    grid = np.concatenate([[0.0], np.geomspace(1e-3 * extent, extent, 40)])
    change = np.zeros(n_freq, dtype=complex)
    for k, f in enumerate(result.frequencies):
        if f <= 0.0 or power[k] == 0.0:
            continue
        term = frequency_term(grid, f, stack, depth)
        matrix = np.interp(distance, grid, term.real) + 1j * np.interp(
            distance, grid, term.imag
        )
        change[k] = summed[:, k] @ matrix @ summed[:, k] / power[k]
    return change


def _warn_galvanic_frequency(result: "FieldResult") -> None:
    """Emit :class:`GalvanicFrequencyWarning`."""
    from groundfield.solver.registry import warn_external

    if "penetration_depth" not in result.metadata:  # no inductive conductor
        return
    change = galvanic_frequency_change(result)
    if change is None or np.max(np.abs(change)) < GALVANIC_FREQUENCY_TOLERANCE:
        return
    frequencies = np.asarray(result.frequencies, dtype=float)
    worst = int(np.argmax(np.abs(change)))
    first = float(np.min(frequencies[np.abs(change) >= GALVANIC_FREQUENCY_TOLERANCE]))
    magnitude = 100.0 * (1.0 / abs(1.0 + change[worst]) - 1.0)
    angle = -math.degrees(np.angle(1.0 + change[worst]))
    warn_external(
        f"Backend '{result.backend}': the galvanic kernel of a layered soil is "
        "taken at direct current. In this world that changes the impedance by "
        f"about {100.0 * abs(change[worst]):.2g} % at {frequencies[worst]:g} Hz "
        f"(magnitude {magnitude:+.2g} %, angle {angle:+.2g} degrees; first-order "
        "estimate), because the current keeps to the more conductive top layer "
        "at higher frequencies. Restrict Engine.frequencies to values below "
        f"{first:g} Hz, or read the values from there on with this error.",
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


def long_electrode_errors(
    world: "World", result: "FieldResult"
) -> list[tuple[str, float, float, float]]:
    """Strips and open polylines whose own impedance matters.

    Returns
    -------
    list of tuple
        ``(electrode, length in m, frequency in Hz, error)`` with the relative
        amount by which the impedance fed at one end is too low, one entry per
        electrode at its worst frequency, worst first; only errors of at least
        :data:`LONG_ELECTRODE_TOLERANCE`.
    """
    from groundfield.solver._layered import as_layer_stack

    if world.soil is None:
        return []
    rho = float(as_layer_stack(world.soil).rhos[-1])
    out = []
    for e in world.electrodes:
        is_open = e.kind == "polyline" and not getattr(e, "closed", False)
        if e.kind != "strip" and not is_open:
            continue
        potentials = result.electrode_potentials.get(e.name)
        currents = result.electrode_currents.get(e.name)
        if potentials is None or currents is None:
            continue
        length = sum(
            float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())
            for p in e.wire_polylines()
        )
        worst = (0.0, 0.0)
        for f, u, i in zip(result.frequencies, potentials, currents, strict=True):
            if i == 0.0:
                continue
            earth = (u / i).real
            if not math.isfinite(earth) or earth <= 0.0:
                continue
            z = longitudinal_impedance(float(f), float(e.wire_radius), rho)
            x = np.sqrt(z * length / earth)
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
    warn_external(
        f"{n} long electrode{'s are' if n != 1 else ' is'} solved without the "
        f"voltage drop along {'them' if n != 1 else 'it'} (e.g. '{name}', "
        f"{length:.4g} m): an electrode is one equipotential body. Fed at one "
        f"end, a steel wire of this radius reads about {100.0 * error:.2g} % too "
        f"low an impedance at {f:g} Hz (copper less at 50 Hz). Model it as a "
        "conductor with coupling_to_soil='galvanic', inductance_model='neumann' "
        "and discretize_segment_length.",
        LongElectrodeWarning,
    )


def advise(world: "World", result: "FieldResult") -> None:
    """Run the checks of this module on a finished solve.

    Warns
    -----
    PointKernelDistanceWarning, GalvanicFrequencyWarning, LongElectrodeWarning
        See the classes.
    """
    _warn_close_segments(result)
    _warn_galvanic_frequency(result)
    _warn_long_electrodes(world, result)
