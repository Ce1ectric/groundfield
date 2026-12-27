"""The leakage part of the soil kernel at frequency (ADR-0017).

Finding 1 of the solver comparison of 2026-12: up to 2026.11.0 every backend
kept ``K(r; 0)`` at every frequency. Reference values come from ``empymod`` 2.7
(``bipole`` with ``ht="dlf"``, ``key_201_2009``, ``epermH = epermV = 0`` in every
layer, air of 1e16 Ω·m, difference to a run at 1e-7 Hz; two filaments of 100 m at
0.8 m depth unless stated) and from a network solver
written for the comparison that shares no code with groundfield.
"""

from __future__ import annotations

import json
import math
import pickle
import re
import warnings
from dataclasses import replace
from functools import partial

import numpy as np
import pytest

import groundfield as gf
from groundfield.coupling.inductance import build_inductance_matrix
from groundfield.coupling.sommerfeld_inductance import (
    LayeredEarth,
    build_sommerfeld_correction_matrices,
)
from groundfield.solver import _frequency_term
from groundfield.solver._frequency_term import FrequencyTerm, _between, _kernel_table

OMEGA = 2.0e3 * math.pi  # 1 kHz

A = ((30.0, 1000.0), (5.0,))
B = ((100.0, 1000.0), (10.0,))
C = ((1000.0, 30.0), (5.0,))
D = ((30.0, 200.0), (10.0,))
E = ((30.0, 1000.0, 100.0), (5.0, 20.0))
H = ((100.0,), ())


def _delta(r, rhos, h, z: float = 0.8, omega: float = OMEGA) -> np.ndarray:
    """``K(r; omega) - K(r; 0)`` in Ω at one depth."""
    points = np.c_[np.atleast_1d(r), np.zeros(np.size(r))]
    return _between(points, np.zeros((1, 2)), _kernel_table(rhos, h, z, omega))[:, 0]


# ---------------------------------------------------------------------
# Kernel
# ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("soil", "expected"),
    [
        (A, [-0.151336231 - 0.260400294j, -0.151288877 - 0.256293941j]),
        (C, [3.75146756e-3 + 1.44069743e-2j, 3.73530621e-3 + 1.40353158e-2j]),
        (
            ((10.0, 1000.0), (40.0,)),
            [-0.150030307 - 3.42177909e-2j, -0.149872518 - 3.22599766e-2j],
        ),
        (E, [-5.70146136e-3 - 5.61182413e-2j, -5.66809060e-3 - 5.21662376e-2j]),
        (H, [-7.91101584e-4 - 5.39607680e-3j, -7.89101361e-4 - 3.62811530e-3j]),
    ],
)
def test_kernel_against_a_second_implementation(soil, expected) -> None:
    """0 and 10 m, 1 kHz: interface conditions solved per wavenumber (mpmath)."""
    assert _delta([0.0, 10.0], *soil) == pytest.approx(np.array(expected), rel=1e-6)


@pytest.mark.parametrize("z", [0.0, 0.8, 7.0])
def test_kernel_of_homogeneous_soil_in_closed_form(z) -> None:
    r"""$K = \rho/4\pi\,[e^{-\gamma R}/R - e^{-\gamma R'}/R' + 2F]$.

    At the surface that is $\rho / (2 \pi r)$ at every frequency.
    """
    from scipy.special import iv, kv

    rho, s = 100.0, 2.0 * z
    gamma = np.sqrt(1j * OMEGA * 4e-7 * math.pi / rho)
    r = np.array([1.0, 30.0, 400.0])
    image = np.hypot(r, s)
    p, q = 0.5 * gamma * (image - s), 0.5 * gamma * (image + s)
    f = (1.0 - s / image) * iv(1, p) * kv(0, q)
    f = 0.5 * gamma * (f + (1.0 + s / image) * iv(0, p) * kv(1, q))
    at_frequency = np.exp(-gamma * r) / r - np.exp(-gamma * image) / image + 2.0 * f
    change = rho / (4.0 * math.pi) * (at_frequency - 1.0 / r - 1.0 / image)
    assert np.abs(_delta(r, (rho,), (), z) - change).max() < 1e-7
    if z == 0.0:
        assert np.abs(change).max() < 1e-12


@pytest.mark.parametrize("r", [1.0e5, 9.7e5, 1.0e6, 1.0e7])
def test_kernel_far_away_follows_the_apparent_resistivity(r) -> None:
    r"""$K \to \rho_c / (2 \pi r)$ with $\rho_c = Z_s^2 / (j\omega\mu_0)$.

    ``rho_c`` = 483.78 - 243.76j Ω·m from the surface impedance ``Z_s`` of a
    plane wave, at direct current it is ``rho_2`` = 1000 Ω·m. The table ends at
    1000 km: 972 km and more raised an ``IndexError`` in the first draft.
    """
    expected = (483.78 - 243.76j - 1000.0) / (2.0 * math.pi * r)
    assert _delta(r, *A, z=0.0)[0] == pytest.approx(expected, rel=1e-3)


@pytest.mark.parametrize("soil", [A, C, E])
def test_kernel_is_continuous_across_an_interface(soil) -> None:
    """The estimate of the first draft gave up to 1e97 Ω below the first layer."""
    r = [0.0, 1.0, 10.0, 100.0]
    above, below = (_delta(r, *soil, z=5.0 + dz) for dz in (-1e-6, 1e-6))
    assert above == pytest.approx(below, rel=1e-4)
    assert np.abs(_delta(r, *soil, z=12.0)).max() < 1.0


# ---------------------------------------------------------------------
# Together with the branch impedance
# ---------------------------------------------------------------------

#: second wire (the first runs from (0, 0) to (100, 0)), depth, Z(1 kHz) - Z(0)
#: in Ω by empymod.
WIRES = [
    (A, (100, 5), (100, 105), 0.8, 7.24719800e-4 + 2.96967442e-2j),
    (A, (100, 5), (100, 105), 7.0, 6.64195432e-4 + 2.56561756e-2j),
    (A, (0, 50), (100, 50), 0.8, 1.00396317e-2 + 3.40550148e-2j),
    (A, (150, 0), (250, 0), 0.8, 9.27897772e-3 + 4.40099039e-2j),
    (A, (0, 50), (100, 50), 7.0, 9.99471161e-3 + 3.49790776e-2j),
    (B, (100, 5), (100, 105), 0.8, 3.73979808e-4 + 2.29376542e-2j),
    (C, (100, 5), (100, 105), 0.8, -4.02237326e-4 - 8.91672380e-3j),
    (C, (100, 5), (100, 105), 7.0, 2.74450018e-4 + 5.65267250e-3j),
    (C, (0, 50), (100, 50), 0.8, 2.62222683e-2 + 6.82560034e-2j),
    (D, (100, 5), (100, 105), 0.8, 1.17416922e-3 + 2.06533210e-2j),
    (E, (100, 5), (100, 105), 0.8, 7.40304824e-4 + 2.65773666e-2j),
    (E, (0, 50), (100, 50), 7.0, 1.69611840e-2 + 4.44867939e-2j),
    (H, (100, 5), (100, 105), 0.8, 3.41161846e-5 + 2.46205480e-3j),
    (H, (0, 50), (100, 50), 0.8, 1.94482992e-2 + 7.64896546e-2j),
]


@pytest.mark.parametrize("case", WIRES)
def test_line_impedance_against_empymod(case) -> None:
    r"""Branch impedance plus $K_{ac} - K_{ad} - K_{bc} + K_{bd}$.

    Perpendicular wires have no branch impedance: they test the term alone.
    Without it the parallel wires in the first soil are 163 % off.
    """
    (rhos, h), c, d, z, expected = case
    wires = np.array([[(0, 0, z), (100, 0, z)], [(*c, z), (*d, z)]], dtype=float)
    radii = np.full(2, 0.005)
    branch = 1j * OMEGA * build_inductance_matrix(wires, radii, image="none")
    branch = (
        branch
        + np.asarray(
            build_sommerfeld_correction_matrices(
                wires,
                radii,
                omegas=[OMEGA],
                earth=LayeredEarth(rhos, h),
                image="none",
                method="exact",
            )
        )[0]
    )
    ends = np.linalg.norm(wires[0][:, None] - wires[1][None], axis=2)
    term = _delta(ends.ravel(), rhos, h, z).reshape(2, 2)
    total = branch[0, 1] + term[0, 0] - term[0, 1] - term[1, 0] + term[1, 1]
    assert abs(total - expected) < 3e-4 * abs(expected)


# ---------------------------------------------------------------------
# Between the segments of a solve
# ---------------------------------------------------------------------


def test_term_is_reciprocal_and_the_same_in_every_form() -> None:
    """Matrix, reduced matrix, segment and field potentials of one term."""
    rng = np.random.default_rng(1)
    points = np.c_[rng.uniform(0.0, 200.0, (40, 2)), np.full(40, 0.8)]
    points[7, :2] = points[3, :2]  # two segments of one rod
    term = FrequencyTerm.of(points, gf.TwoLayerSoil(rho_1=30, rho_2=1e3, h_1=5), 0.8)
    assert len(term.nodes) == 39
    matrix = np.zeros((40, 40), dtype=complex)
    term.add_to(OMEGA, matrix, np.arange(40))
    r = np.linalg.norm(points[:, None] - points[None], axis=2)
    assert matrix == pytest.approx(_delta(r.ravel(), *A).reshape(r.shape), rel=1e-9)
    assert np.array_equal(matrix, matrix.T)
    currents = rng.normal(size=(40, 3)) + 1j * rng.normal(size=(40, 3))
    expected = matrix @ currents
    assert term.potentials(OMEGA, currents) == pytest.approx(expected)
    assert term.potentials_at(OMEGA, currents, points) == pytest.approx(expected)
    share = rng.uniform(size=(40, 5))
    assert term.reduced(OMEGA, share) == pytest.approx(share.T @ matrix @ share)


def _town(houses: int, extent: float) -> tuple[np.ndarray, int]:
    """A station grid of 100 x 100 m and scattered rings of 12 segments."""
    rng = np.random.default_rng(2)
    x, y = np.meshgrid(np.arange(0.0, 101.0, 2.5), np.arange(0.0, 101.0, 2.5))
    angle = np.arange(12) * math.pi / 6.0
    ring = 5.0 * np.c_[np.cos(angle), np.sin(angle)]
    rings = rng.uniform(-extent, extent, (houses, 1, 2)) + ring
    return np.r_[np.c_[x.ravel(), y.ravel()], rings.reshape(-1, 2)], x.size


@pytest.mark.parametrize(
    ("houses", "far", "cell"), [(150, 0.0, 1.5), (600, 0.0, 6.0), (150, 1.0e6, 1.5)]
)
def test_many_segments_share_nodes(houses, far, cell) -> None:
    """The current in one place of a world with thousands of segments.

    The first draft took a grid between which it interpolated: with 380 houses
    in 10 x 10 km its cells grew to 156 m, and the station's own term was 36 of
    285 mΩ off, one segment's 38 of 301 mΩ. The second one made its cells too
    large around one electrode ``far`` away: 17 nodes instead of 3000.
    """
    points, n_station = _town(houses, 5.0e3)
    points = np.r_[points, [[far, 0.0]]]
    n = len(points)
    term = FrequencyTerm.of(np.c_[points, np.full(n, 0.8)], STATION_SOIL, 0.8)
    assert 2900 < len(term.nodes) <= 3000 < n
    apart = np.abs(points - term.weights @ term.nodes)
    assert apart.max() < cell
    from_mean = term.weights.T @ (points - term.weights @ term.nodes)
    assert np.abs(from_mean).max() < 1e-6
    excitation = np.zeros((n, 3))
    excitation[:n_station, 0] = 1.0 / n_station
    excitation[0, 1] = 1.0
    excitation[n_station : n_station + 12, 2] = 1.0 / 12.0
    table = _kernel_table(*A, 0.8, OMEGA)
    exact = np.zeros((n, 3), dtype=complex)
    for k in range(3):
        fed = np.flatnonzero(excitation[:, k])
        exact[:, k] = _between(points, points[fed], table) @ excitation[fed, k]
    own = np.abs(excitation.T @ (term.potentials(OMEGA, excitation) - exact))
    assert np.diag(own).max() < 1e-3  # Ω, of 0.28 ... 0.30
    assert np.abs(term.potentials(OMEGA, excitation) - exact).max() < 4e-3


def test_every_layer_of_the_soil_counts() -> None:
    """The hand-over of a soil of three layers, and a solve in it.

    The impedance changes by the sum of the term over both electrodes, weighted
    with their share of the current. Without the third layer it would change by
    five times as much.
    """
    layers = [
        gf.SoilLayer(rho=r, h=h) for r, h in zip(E[0], (*E[1], None), strict=True)
    ]
    soil = gf.MultiLayerSoil(layers=layers)
    points = np.array([[0.0, 0.0, 0.8], [10.0, 0.0, 0.8]])
    potential = FrequencyTerm.of(points, soil, 0.8).potentials(OMEGA, np.eye(2)[0])
    assert potential == pytest.approx(_delta([0.0, 10.0], *E), rel=1e-12)

    world = _station(soil, lines=1, houses=1)
    options = {"backend": "mom_sommerfeld", "segment_length": 4.0}
    new = _solve(world, [1000.0], **options)
    old = _solve(world, [1000.0], earth_galvanic_model="dc", **options)
    share = np.array([old.electrode_currents[name][0] for name in ("S", "H0_0")])
    near, far = _delta([3.0, 30.0], *E)
    expected = share @ np.array([[near, far], [far, near]]) @ share
    change = new.input_impedance()[0] - old.input_impedance()[0]
    assert change == pytest.approx(expected, rel=0.05)


def test_field_points_are_taken_in_blocks(monkeypatch) -> None:
    """Every field point, whatever the size of the blocks."""
    rng = np.random.default_rng(3)
    points = np.c_[rng.uniform(0.0, 200.0, (40, 2)), np.full(40, 0.8)]
    term = FrequencyTerm.of(points, STATION_SOIL, 0.8)
    feet = np.c_[rng.uniform(0.0, 300.0, (101, 2)), np.zeros(101)]
    whole = term.potentials_at(OMEGA, np.ones(40), feet)
    matrix = term._between_nodes(OMEGA).copy()
    for pairs in (30, 280):  # less than one row, 7 rows
        monkeypatch.setattr(_frequency_term, "_PAIR_BLOCK", pairs)
        assert term.potentials_at(OMEGA, np.ones(40), feet) == pytest.approx(whole)
        term._last.clear()
        assert term._between_nodes(OMEGA) == pytest.approx(matrix)


# ---------------------------------------------------------------------
# Solves
# ---------------------------------------------------------------------

STATION_SOIL = gf.TwoLayerSoil(rho_1=30.0, rho_2=1000.0, h_1=5.0)


def _station(soil=STATION_SOIL, *, lines: int = 4, houses: int = 5, **wire) -> gf.World:
    """A station and lines of earthed houses, 30 m apart, 1 A at the station."""
    w = gf.create_world(soil=soil)
    gf.create_electrode(
        w, "ring", name="S", center=(0, 0, 0.8), radius=3.0, wire_radius=0.005
    )
    wire = {"inductance_model": "neumann", **wire}
    for k in range(lines):
        before = "S"
        for i in range(houses):
            r, t = 30.0 * (i + 1), 0.5 * math.pi * k
            name = f"H{k}_{i}"
            gf.create_electrode(
                w,
                "ring",
                name=name,
                center=(r * math.cos(t), r * math.sin(t), 0.8),
                radius=4.0,
                wire_radius=0.005,
            )
            gf.create_conductor(
                w,
                start=before,
                end=name,
                cross_section=95e-6,
                wire_radius=0.0055,
                **wire,
            )
            before = name
    gf.create_source(w, attached_to="S", magnitude=1.0)
    return w


def _solve(world: gf.World, frequencies=(0.0, 50.0, 1000.0), **options):
    options = {"segment_length": 2.0, **options}
    return world.solve(gf.create_engine(frequencies=list(frequencies), **options))


@pytest.mark.parametrize("backend", ["image", "mom"])
@pytest.mark.parametrize(
    ("soil", "expected", "at_direct_current"),
    [
        (STATION_SOIL, [1.1111 - 0.0138j, 1.0095 + 0.0378j], 0.1616),
        (gf.HomogeneousSoil(rho=100.0), None, 0.0019),
    ],
)
def test_network_against_an_independent_solver(
    backend, soil, expected, at_direct_current
) -> None:
    """Input impedance at 50 Hz and 1 kHz, and what ``"dc"`` adds to it at 1 kHz.

    Up to 2026.11.0 the network over a resistive lower layer read 1.148+0.236j
    instead of 1.010+0.038j Ω at 1 kHz, 16 % too high.
    """
    world = _station(soil)
    z = np.array(_solve(world, backend=backend).input_impedance())
    old = _solve(world, backend=backend, earth_galvanic_model="dc").input_impedance()
    if expected is not None:
        assert z[1:] == pytest.approx(np.array(expected), rel=4e-3)
    assert z[0] == old[0]
    assert abs(old[2]) / abs(z[2]) - 1.0 == pytest.approx(at_direct_current, rel=0.03)


def test_potential_follows_the_solve() -> None:
    """Touch voltage at 1 kHz, 1 m beside station and first house, in V per A.

    The independent solver integrates the electric field along the lead and the
    bonding conductor. A term in the solve alone makes these values 3.6 and 5.3
    times as large.
    """
    world = _station()
    result = _solve(world, [1000.0], backend="mom", segment_length=1.0)
    angle = np.linspace(0.0, 2.0 * math.pi, 72, endpoint=False)
    around = np.c_[np.cos(angle), np.sin(angle), np.zeros(72)]
    for name, x, radius, touch in (("S", 0, 3, 0.05644), ("H0_0", 30, 4, 0.04367)):
        potential = result.electrode_potentials[name][0]
        feet = result.potential((x, 0, 0) + (radius + 1.0) * around)
        assert np.abs(potential - feet).max() == pytest.approx(touch, rel=0.02)
        wire = result.potential((x, 0, 0.795) + radius * around)
        assert wire.mean() == pytest.approx(potential, rel=0.01)


def test_source_between_two_electrodes_has_no_lead() -> None:
    """Station and an electrode 500 m away, without and with the lead between them.

    The source takes its voltage over leads at right angles to all conductors, so
    its reactance can be negative. The loop needs the lead as a conductor; its
    reactance is that of an earthed line, about 2 mH/km at 50 Hz.
    """
    reactances = []
    for lead in (False, True):
        world = _station(lines=4, houses=2)
        world.sources.clear()
        gf.create_electrode(
            world,
            "ring",
            name="F",
            center=(300, 400, 0.8),
            radius=3.0,
            wire_radius=5e-3,
        )
        back = "F"
        if lead:
            back = "J"
            gf.create_junction(world, name=back, position=(4, 5, 0.8))
            gf.create_conductor(
                world,
                start="F",
                end=back,
                cross_section=95e-6,
                wire_radius=0.0055,
                inductance_model="neumann",
            )
        gf.create_source(world, attached_to="S", return_to=back, magnitude=1.0)
        reactances.append(_solve(world, [50.0]).input_impedance()[0].imag)
    assert reactances[0] == pytest.approx(-0.0117, rel=0.05)
    assert reactances[1] / (100.0 * math.pi * 0.5) == pytest.approx(2.1e-3, rel=0.05)


def test_potential_takes_the_frequency_of_its_index() -> None:
    """In a sweep as in a solve at that frequency alone."""
    world = _station(lines=1, houses=1)
    points = np.array([[6.0, 1.0, 0.0], [45.0, 5.0, 0.0]])
    frequencies = [0.0, 50.0, 1000.0]
    sweep = _solve(world, frequencies)
    for k, frequency in enumerate(frequencies):
        alone = _solve(world, [frequency]).potential(points)
        assert sweep.potential(points, k) == pytest.approx(alone, rel=1e-12)


@pytest.mark.parametrize(
    ("sources", "changes"),
    [
        ([("S", None, 1.0), ("H0_2", None, -0.9)], [0.0879, None]),
        ([("S", "H0_4", 1.0), ("H1_0", None, 0.3)], [0.0148, 0.1186]),
    ],
)
def test_several_sources(sources, changes) -> None:
    """Change of voltage over current against direct current at 1 kHz.

    Opposite currents and a return electrode cancel part of the term. The numbers
    are those of the first implementation: they hold the superposition in place,
    not the kernel.
    """
    world = _station()
    world.sources.clear()
    for start, end, current in sources:
        gf.create_source(world, attached_to=start, return_to=end, magnitude=current)
    new, old = (_solve(world, [1000.0], earth_galvanic_model=m) for m in (None, "dc"))
    for (start, end, _), change in zip(sources, changes, strict=True):
        if change is None:
            continue
        u, v = (
            r.electrode_potentials[start][0]
            - (r.electrode_potentials[end][0] if end else 0.0)
            for r in (new, old)
        )
        assert abs(u / v - 1.0) == pytest.approx(change, abs=1e-3)


def test_reactive_source_without_inductive_conductors() -> None:
    """``mom`` solves this world once per frequency as well, not once for all."""
    w = gf.create_world(soil=gf.TwoLayerSoil(rho_1=30.0, rho_2=1000.0, h_1=10.0))
    for name, x, radius in (("A", 0.0, 10.0), ("B", 60.0, 5.0)):
        gf.create_electrode(w, "ring", name=name, center=(x, 0.0, 0.8), radius=radius)
    gf.create_source(
        w,
        attached_to="A",
        kind="voltage",
        magnitude=230.0,
        internal_resistance_ohm=1.0,
        internal_inductance_h=1e-3,
    )
    image, mom = (
        _solve(
            w, [0.0, 1000.0], backend=b, earth_galvanic_model="frequency"
        ).electrode_potentials["B"]
        for b in ("image", "mom")
    )
    assert np.array(mom) == pytest.approx(np.array(image), rel=2e-3)
    assert image[1].imag < -20.0  # -27.27j V with the soil at direct current


def test_term_applies_with_inductive_conductors() -> None:
    """The default, both named models and what the result records."""
    bare = {"inductance_model": None}
    small = {"lines": 1, "houses": 1}
    cases = [
        ({}, {}, "frequency"),
        ({}, {"earth_inductive_model": "carson_series"}, "frequency"),
        ({}, {"earth_inductive_model": "perfect_mirror"}, "dc"),
        (bare, {}, "dc"),
        (bare, {"earth_galvanic_model": "frequency"}, "frequency"),
        ({}, {"earth_galvanic_model": "dc"}, "dc"),
    ]
    for wire, options, applied in cases:
        world = _station(gf.HomogeneousSoil(rho=100.0), **small, **wire)
        for backend in ("image", "mom"):
            metadata = _solve(world, backend=backend, **options).metadata
            assert metadata["earth_galvanic_model"] == applied
            assert metadata.get("earth_galvanic_depth") == (
                pytest.approx(0.8) if applied == "frequency" else None
            )
    with pytest.raises(ValueError, match="earth_galvanic_model"):
        gf.create_engine(earth_galvanic_model="exact")


@pytest.mark.parametrize("backend", ["image", "mom"])
@pytest.mark.parametrize(
    ("radius", "h_1", "too_high"), [(4.0, 5.0, 0.0308), (10.0, 10.0, 0.103)]
)
def test_single_ring_at_frequency(backend, radius, h_1, too_high) -> None:
    """``"frequency"`` in a world without conductors, 30/1000 Ω·m at 1 kHz.

    Direct current reads 3 and 10 % too high (independent solver); so does the
    default, which has no other part of the impedance to complete.
    """
    w = gf.create_world(soil=gf.TwoLayerSoil(rho_1=30.0, rho_2=1000.0, h_1=h_1))
    gf.create_electrode(
        w, "ring", name="R", center=(0, 0, 0.8), radius=radius, wire_radius=0.005
    )
    gf.create_source(w, attached_to="R", magnitude=1.0)
    old = _solve(w, backend=backend).input_impedance()
    assert old[2] == old[0]
    options = {"backend": backend, "earth_galvanic_model": "frequency"}
    z = _solve(w, **options).input_impedance()
    assert z[0] == old[0]
    assert abs(old[2]) / abs(z[2]) - 1.0 == pytest.approx(too_high, abs=0.002)


@pytest.mark.parametrize(
    ("length", "soil", "expected", "tolerance"),
    [
        (9.0, (30.0, 1000.0, 15.0), 4.3957 - 0.2080j, 0.0005),  # "dc" +5.8 %
        (20.0, (100.0, 10.0, 5.0), 0.7748 + 0.0941j, 0.01),  # "dc" -1.3 %
    ],
)
def test_single_rod_at_frequency(length, soil, expected, tolerance) -> None:
    """1 kHz, with the term at the top of the rod, where the current enters.

    ``expected`` holds the voltage induced by the current down the rod, which
    the solve leaves out. With the term at the mean depth of the leakage the
    second rod read 2.0 % too low, further off than at direct current.
    """
    w = gf.create_world(soil=gf.TwoLayerSoil(rho_1=soil[0], rho_2=soil[1], h_1=soil[2]))
    gf.create_electrode(
        w, "rod", name="R", position=(0, 0, 0.5), length=length, wire_radius=0.01
    )
    gf.create_source(w, attached_to="R", magnitude=1.0)
    options = {"backend": "mom", "segment_length": 0.5}
    result = _solve(w, [1000.0], earth_galvanic_model="frequency", **options)
    z = result.input_impedance()[0]
    assert result.metadata["earth_galvanic_depth"] == 0.5
    assert abs(z) == pytest.approx(abs(expected), rel=tolerance)


@pytest.mark.parametrize("backend", ["image", "fem"])
def test_depth_without_inductive_wires_is_that_of_the_electrodes(backend) -> None:
    """Whatever the length of the segments; it was that of a midpoint, 5.5 m."""
    w = gf.create_world(soil=gf.HomogeneousSoil(rho=10.0))
    gf.create_electrode(
        w, "rod", name="R", position=(0, 0, 0.5), length=30.0, wire_radius=0.01
    )
    gf.create_source(w, attached_to="R", magnitude=1.0)
    options = {"backend": backend, "earth_galvanic_model": "frequency"}
    result = _solve(w, [1000.0], segment_length=10.0, **options)
    assert result.metadata["earth_galvanic_depth"] == 0.5


@pytest.mark.parametrize(
    ("leads", "depth"),
    [
        ([(-6.0, 100.0)], 0.0),
        ([(-6.0, 100.0), (0.8, 300.0)], 0.8),
        ([(1.0, 100.0), (0.6, 100.0 - 1e-12)], 0.6),
        ([(0.8, 300.0), (30.0, 400.0)], 30.0),
        ([(0.8, 300.0), (30.0, 200.0)], 0.8),
    ],
)
def test_depth_is_that_of_the_inductive_wires(leads, depth) -> None:
    """Median by horizontal length; a wire in the air counts as one at the surface.

    With the mean of the first draft the deep cable of the last case shifted the
    depth to 12.5 m. The longer half decides.
    """
    w = gf.create_world(soil=STATION_SOIL)
    for k, (z, length) in enumerate(leads):
        ends = [("a", (0.0, 5.0 * k)), ("b", (length, 5.0 * k))]
        for end, xy in ends:
            gf.create_electrode(
                w, "rod", name=f"{end}{k}", position=(*xy, max(z, 0.0)), length=1.5
            )
            gf.create_junction(w, name=f"J{end}{k}", position=(*xy, z))
            gf.create_conductor(w, start=f"{end}{k}", end=f"J{end}{k}")
        gf.create_conductor(
            w,
            start=f"Ja{k}",
            end=f"Jb{k}",
            cross_section=95e-6,
            inductance_model="neumann",
        )
    gf.create_source(w, attached_to="a0", magnitude=1.0)
    metadata = _solve(w).metadata
    assert metadata["earth_galvanic_depth"] == pytest.approx(depth, abs=1e-9)


def test_depth_does_not_count_resistive_wires() -> None:
    """A long deep wire without inductance takes no part in the induction."""
    w = _station(lines=1, houses=1)
    for name, x in (("a", 0.0), ("b", 200.0)):
        gf.create_electrode(w, "rod", name=name, position=(x, 60.0, 20.0), length=1.5)
    gf.create_conductor(w, start="a", end="b", cross_section=95e-6)
    assert _solve(w).metadata["earth_galvanic_depth"] == pytest.approx(0.8)


def test_depth_counts_horizontal_lengths() -> None:
    """A slope of 7 m in depth over 8 m counts 8 m, less than the 9 m at its end."""
    w = gf.create_world(soil=STATION_SOIL)
    for name, x, z in (("a", 0.0, 0.8), ("b", 17.0, 7.8)):
        gf.create_electrode(w, "rod", name=name, position=(x, 0, z), length=1.5)
    gf.create_junction(w, name="J", position=(8.0, 0, 7.8))
    wire = {"cross_section": 95e-6, "inductance_model": "neumann"}
    gf.create_conductor(w, start="a", end="J", **wire)
    gf.create_conductor(w, start="J", end="b", **wire)
    gf.create_source(w, attached_to="a", magnitude=1.0)
    metadata = _solve(w, [1000.0], segment_length=20.0).metadata
    assert metadata["earth_galvanic_depth"] == pytest.approx(7.8)


@pytest.mark.parametrize("wire", [{}, {"inductance_model": None}])
def test_mutual_impedance_is_that_of_the_solve(wire) -> None:
    """``solve_mutual_matrix`` and ``solve_mutual_field`` hold the term too."""
    world = _station(lines=1, houses=2, **wire)
    gf.create_electrode(world, "ring", name="X", center=(20, 40, 0.8), radius=4.0)
    options = {"segment_length": 2.0, "earth_galvanic_model": "frequency"}
    engine = gf.create_engine(frequencies=[0.0, 1000.0], **options)
    anchors, points = ["S", "X"], np.array([[5.0, 0.0, 0.0], [30.0, 30.0, 0.0]])
    matrix = gf.solve_mutual_matrix(world, engine, anchors, frequency_index=1)
    field = gf.solve_mutual_field(world, engine, anchors, points, frequency_index=1)
    assert matrix[0, 1] == pytest.approx(matrix[1, 0], rel=1e-12)
    assert matrix[0, 1].imag < -0.2  # 0 with the soil at direct current
    world.sources.clear()
    for k, name in enumerate(anchors):
        gf.create_source(world, attached_to=name, magnitude=1.0)
        result = world.solve(engine)
        assert matrix[k, k] == pytest.approx(result.cluster_impedance(name)[1])
        assert field[:, k] == pytest.approx(result.potential(points, 1), rel=1e-9)
        world.sources.clear()


def _soil_warnings(call) -> list[str]:
    """Messages of the :class:`GalvanicFrequencyWarning` that ``call`` emits."""
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        call()
    wanted = gf.solver.GalvanicFrequencyWarning
    return [str(r.message) for r in record if issubclass(r.category, wanted)]


def _reported(message: str) -> tuple[str, float]:
    """Electrode and change in % that a message names, at 1 kHz."""
    pattern = r"At 1000 Hz that changes the potential of '(\w+)' .* about (\S+) %"
    name, change = re.search(pattern, message).groups()
    return name, float(change)


@pytest.mark.parametrize(
    ("soil", "frequencies", "options", "named"),
    [
        (STATION_SOIL, [50.0, 1000.0], {}, 23.0),
        (STATION_SOIL, [1000.0, 0.0, 50.0], {}, 23.0),
        (STATION_SOIL, [0.0, 50.0], {}, None),
        (gf.HomogeneousSoil(rho=10.0), [1000.0], {}, None),
        (STATION_SOIL, [1000.0], {"earth_galvanic_model": "frequency"}, None),
        (STATION_SOIL, [1000.0], {"earth_galvanic_model": "dc"}, None),
    ],
)
def test_soil_at_direct_current_is_reported(soil, frequencies, options, named) -> None:
    """The network with resistive conductors stays at direct current by default.

    At 1 kHz that reads its impedance 12.6 % too high; the message gives the
    change with its angle. With inductive conductors there is none.
    """
    world = _station(soil, inductance_model=None)
    hits = _soil_warnings(partial(_solve, world, frequencies, **options))
    assert len(hits) == (named is not None)
    if named:
        name, change = _reported(hits[0])
        assert name == "S" and change == pytest.approx(named, abs=1.0)
    assert not _soil_warnings(partial(_solve, _station(soil), frequencies, **options))


@pytest.mark.parametrize(("radius", "count"), [(1.5, 0), (4.0, 1)])
def test_soil_at_direct_current_is_reported_from_5_percent_on(radius, count) -> None:
    """A single ring in 30/1000 Ω·m at 1 kHz: 3.9 and 6.2 %."""
    w = gf.create_world(soil=STATION_SOIL)
    gf.create_electrode(w, "ring", name="R", center=(0, 0, 0.8), radius=radius)
    gf.create_source(w, attached_to="R", magnitude=1.0)
    assert len(_soil_warnings(partial(_solve, w, [1000.0]))) == count


def test_soil_at_direct_current_is_reported_at_the_lowest_frequency_too() -> None:
    """With ``"perfect_mirror"`` the induction hides the change at 1 kHz."""
    soil = gf.TwoLayerSoil(rho_1=10.0, rho_2=1000.0, h_1=40.0)
    w = gf.create_world(soil=soil)
    for k in range(5):
        place = (400.0 * k, 0.0, 0.5)
        gf.create_electrode(w, "rod", name=f"r{k}", position=place, length=3.0)
    for k in range(4):
        gf.create_conductor(
            w,
            start=f"r{k}",
            end=f"r{k + 1}",
            cross_section=50e-6,
            inductance_model="neumann",
        )
    gf.create_source(w, attached_to="r0", magnitude=1.0)
    solve = partial(_solve, w, earth_inductive_model="perfect_mirror")
    assert not _soil_warnings(partial(solve, [1000.0]))
    for frequencies in ([50.0], [0.0, 250.0, 1000.0, 50.0]):
        (message,) = _soil_warnings(partial(solve, frequencies))
        assert "At 50 Hz that changes" in message


def test_soil_at_direct_current_is_reported_at_the_highest_frequency() -> None:
    """With the return in the same inductive network the leakage grows as well.

    At 50 Hz, where the term is larger against the potentials, below 1 %.
    """
    w = gf.create_world(soil=gf.TwoLayerSoil(rho_1=10.0, rho_2=1000.0, h_1=15.0))
    for k, radius in enumerate((15.0, 4.0, 4.0, 4.0)):
        center = (150.0 * k, 0.0, 0.8)
        gf.create_electrode(w, "ring", name=f"R{k}", center=center, radius=radius)
    for k in range(3):
        gf.create_conductor(
            w,
            start=f"R{k}",
            end=f"R{k + 1}",
            cross_section=95e-6,
            inductance_model="neumann",
        )
    gf.create_source(w, attached_to="R0", magnitude=1.0, return_to="R3")
    solve = partial(_solve, w, [50.0, 1000.0], earth_inductive_model="perfect_mirror")
    (message,) = _soil_warnings(solve)
    old, new = (
        solve(earth_galvanic_model=model).electrode_potentials["R0"][1]
        for model in ("dc", "frequency")
    )
    name, change = _reported(message)
    assert name == "R0"
    assert change == pytest.approx(100.0 * abs(new / old - 1.0), rel=0.06)
    assert change > 20.0


def _grid_and_rod(rho_1: float, return_to: str | None = None) -> gf.World:
    """A station grid with 1 A, and a rod 600 m away with a hundred times its Z."""
    w = gf.create_world(soil=gf.TwoLayerSoil(rho_1=rho_1, rho_2=1000.0, h_1=10.0))
    grid = {"corner": (0.0, 0.0, 0.8), "size": (100.0, 100.0), "n_x": 6, "n_y": 6}
    gf.create_electrode(w, "grid_mesh", name="S", **grid)
    gf.create_electrode(w, "rod", name="C", position=(-600.0, 0.0, 0.05), length=1.0)
    gf.create_source(w, attached_to="S", magnitude=1.0, return_to=return_to)
    return w


@pytest.mark.parametrize("rho_1", [30.0, 100.0])
@pytest.mark.parametrize("return_to", [None, "C"])
def test_a_small_return_electrode_does_not_hide_the_change(rho_1, return_to) -> None:
    """The potential of a small rod is the largest one, 0.8 V against hundreds.

    Compared with that the change of the station, 7 … 32 %, was not reported.
    """
    world = _grid_and_rod(rho_1, return_to)
    options = {"segment_length": 5.0}
    (message,) = _soil_warnings(partial(_solve, world, [50.0, 1000.0], **options))
    old, new = (
        _solve(
            world, [1000.0], earth_galvanic_model=model, **options
        ).electrode_potentials["S"][0]
        for model in ("dc", "frequency")
    )
    name, change = _reported(message)
    assert name == "S"
    assert change == pytest.approx(100.0 * abs(new / old - 1.0), rel=0.06)
    assert change > 6.0


def test_a_junction_between_does_not_hide_the_change_either() -> None:
    """The source feeds the station over two junctions, which have no potential."""
    w = _grid_and_rod(30.0)
    wires = {"cross_section": 95e-6, "inductance_model": None}
    for k in range(2):
        gf.create_junction(w, name=f"J{k}", position=(-5.0 * (k + 1), 0.0, 0.8))
    gf.create_conductor(w, start="J1", end="J0", **wires)
    gf.create_conductor(w, start="J0", end="S", **wires)
    w = w.model_copy(update={"sources": []})
    gf.create_source(w, attached_to="J1", magnitude=1.0, return_to="C")
    (message,) = _soil_warnings(partial(_solve, w, [1000.0], segment_length=5.0))
    name, change = _reported(message)
    assert name == "S" and change == pytest.approx(23.0, abs=1.0)


@pytest.mark.parametrize("rho_1", [30.0, 100.0])
def test_a_small_anchor_does_not_hide_the_change(rho_1) -> None:
    """``solve_mutual_*`` took one mean of the unit currents: nothing reported."""
    world, anchors = _grid_and_rod(rho_1), ["C", "S"]
    engines = [
        gf.create_engine(
            frequencies=[1000.0], segment_length=5.0, earth_galvanic_model=model
        )
        for model in (None, "frequency")
    ]
    old, new = (gf.solve_mutual_matrix(world, e, anchors)[1, 1] for e in engines)
    feet = np.zeros((1, 3))
    for call in (
        partial(gf.solve_mutual_matrix, world, engines[0], anchors),
        partial(gf.solve_mutual_field, world, engines[0], anchors, feet),
    ):
        (message,) = _soil_warnings(call)
        name, change = _reported(message)
        assert name == "S"
        assert change == pytest.approx(100.0 * abs(new / old - 1.0), rel=0.06)


@pytest.mark.parametrize("with_rod", [False, True])
def test_many_small_anchors_change_together(with_rod) -> None:
    """21 rings, each by itself below 5 %; the network that they form reads 22 % off.

    One short rod among them, which had the largest potential for equal currents in
    all of them, does not hide that.
    """
    soil = gf.TwoLayerSoil(rho_1=30.0, rho_2=200.0, h_1=15.0)
    world = _station(soil).model_copy(update={"conductors": [], "sources": []})
    if with_rod:
        place = (0.0, 40.0, 0.5)
        gf.create_electrode(world, "rod", name="rod", position=place, length=1.0)
    engine = gf.create_engine(frequencies=[1000.0], segment_length=2.0)
    anchors = [e.name for e in world.electrodes]
    one = partial(gf.solve_mutual_matrix, world, engine, anchors[:1])
    assert not _soil_warnings(one)
    (message,) = _soil_warnings(partial(gf.solve_mutual_matrix, world, engine, anchors))
    found = re.search(r"the potentials .* about (\S+) % of the largest one", message)
    assert float(found[1]) == pytest.approx(22.0, abs=2.5)


def test_solve_mutual_reports_the_change_of_an_electrode_like_solve() -> None:
    """A star: its largest segment potential is 1.5 times that of the electrode."""
    w = gf.create_world(soil=gf.TwoLayerSoil(rho_1=30.0, rho_2=200.0, h_1=9.0))
    center = (0.0, 0.0, 0.8)
    gf.create_electrode(w, "star", name="S", center=center, n_arms=12, arm_length=15.0)
    gf.create_source(w, attached_to="S", magnitude=1.0)
    engine = gf.create_engine(frequencies=[1000.0], segment_length=0.5)
    for call in (
        partial(w.solve, engine),
        partial(gf.solve_mutual_matrix, w, engine, ["S"]),
    ):
        (message,) = _soil_warnings(call)
        assert _reported(message) == ("S", 7.1)


def test_the_shell_counts_in_the_size_of_the_change() -> None:
    """A ring in concrete: its potential holds the drop across the shell."""
    w = gf.create_world(soil=gf.TwoLayerSoil(rho_1=30.0, rho_2=1000.0, h_1=10.0))
    gf.create_electrode(
        w,
        "ring",
        name="R",
        center=(0.0, 0.0, 0.8),
        radius=8.0,
        concrete_shell_coefficient_ohm_m=38.0,
    )
    gf.create_source(w, attached_to="R", magnitude=1.0)
    engine = gf.create_engine(frequencies=[1000.0], segment_length=2.0)
    calls = [
        partial(w.solve, engine),
        partial(gf.solve_mutual_matrix, w, engine, ["R"]),
        partial(gf.solve_mutual_field, w, engine, ["R"], np.zeros((1, 3))),
    ]
    messages = [_soil_warnings(call) for call in calls]
    assert [_reported(message) for (message,) in messages] == [("R", 11.0)] * 3


def test_the_change_can_be_largest_between_the_frequencies() -> None:
    """In three layers: 2.7 / 5.4 / 2.6 % at 50 Hz, 1 kHz and 10 kHz."""
    layers = [gf.SoilLayer(rho=28.0, h=17.0), gf.SoilLayer(rho=11.0, h=48.0)]
    soil = gf.MultiLayerSoil(layers=[*layers, gf.SoilLayer(rho=300.0)])
    w = gf.create_world(soil=soil)
    gf.create_electrode(w, "ring", name="R", center=(0, 0, 0.8), radius=6.0)
    gf.create_source(w, attached_to="R", magnitude=1.0)
    solve = partial(_solve, w, backend="mom_sommerfeld", segment_length=3.0)
    assert not _soil_warnings(partial(solve, [50.0, 10000.0]))
    (message,) = _soil_warnings(partial(solve, [50.0, 1000.0, 10000.0]))
    assert _reported(message) == ("R", 5.4)


@pytest.mark.filterwarnings("error")
def test_sources_that_cancel_change_nothing() -> None:
    """All potentials are zero: no share of the largest one, and no warning."""
    w = gf.create_world(soil=STATION_SOIL)
    gf.create_electrode(w, "ring", name="R", center=(0, 0, 0.8), radius=4.0)
    for magnitude in (1.0, -1.0):
        gf.create_source(w, attached_to="R", magnitude=magnitude)
    assert _solve(w, [0.0, 1000.0]).electrode_potentials["R"] == [0.0, 0.0]


def test_an_incomplete_result_is_returned_unchecked() -> None:
    """A registered backend may leave out potentials or frequencies, or have NaN."""
    from groundfield.solver.image_2layer import solve_image_2layer
    from groundfield.solver.registry import (
        get_backend,
        register_backend,
        unregister_backend,
    )

    world = _station(inductance_model=None)

    def without_potentials(world, engine, **options):
        result = solve_image_2layer(world, engine, **options)
        return result.model_copy(update={"electrode_potentials": {}, "clusters": {}})

    def first_frequency_only(world, engine, **options):
        result = solve_image_2layer(world, engine, **options)
        sources = [
            s.model_copy(update={"current": s.current[:1]})
            for s in result.point_sources
        ]
        return result.model_copy(update={"point_sources": sources})

    def not_a_number(world, engine, **options):
        result = solve_image_2layer(world, engine, **options)
        potentials = {
            name: [values[0], float("nan")]
            for name, values in result.electrode_potentials.items()
        }
        return result.model_copy(update={"electrode_potentials": potentials})

    capabilities = get_backend("image_2layer").capabilities
    for solve in (without_potentials, first_frequency_only, not_a_number):
        register_backend("part", solve, capabilities=capabilities)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", gf.solver.GalvanicFrequencyWarning)
                result = _solve(world, [50.0, 1000.0], backend="part")
        finally:
            unregister_backend("part")
        assert result.point_sources


def test_every_built_in_backend_adds_the_term() -> None:
    """Each declares the capability that ``"frequency"`` asks for."""
    from groundfield.solver import available_backends, get_backend

    for name in available_backends():
        assert get_backend(name).capabilities.galvanic_frequency, name


def test_a_backend_without_the_term_is_not_told_to_add_it() -> None:
    """The advice needs the capability ``galvanic_frequency``.

    Without it ``"frequency"`` is refused, naming the backends that have it.
    """
    from groundfield.solver.image_2layer import solve_image_2layer
    from groundfield.solver.registry import (
        BackendCapabilityError,
        get_backend,
        register_backend,
        unregister_backend,
    )

    world = _station(inductance_model=None)
    built_in = get_backend("image_2layer").capabilities
    for capable in (True, False):
        capabilities = replace(built_in, galvanic_frequency=capable)
        register_backend("plain", solve_image_2layer, capabilities=capabilities)
        try:
            hits = _soil_warnings(partial(_solve, world, [1000.0], backend="plain"))
            if not capable:
                with pytest.raises(BackendCapabilityError) as refusal:
                    _solve(world, backend="plain", earth_galvanic_model="frequency")
                able = str(refusal.value).split("earth_galvanic_model='frequency'")[1]
                assert "'mom'" in able and "plain" not in able
        finally:
            unregister_backend("plain")
        assert len(hits) == capable


def test_engines_agree_where_the_reactance_is_zero() -> None:
    """Near 660 Hz the input reactance of the network changes its sign."""
    world = _station()
    engines = {
        name: gf.create_engine(backend=name, frequencies=[650.0], segment_length=2.0)
        for name in ("image", "mom")
    }
    comparison = gf.compare_engines(world, engines)
    z = [r.input_impedance()[0] for r in comparison.results.values()]
    assert all(abs(value.imag) < 0.01 * abs(value) for value in z)
    assert comparison.is_consistent, str(comparison)


def test_mutual_impedance_at_direct_current_is_reported() -> None:
    """The electrodes of a network alone, whose branches the caller adds."""
    world = _station(lines=2, houses=3, inductance_model=None)
    world = world.model_copy(update={"conductors": [], "sources": []})
    anchors = [e.name for e in world.electrodes]
    matrix = partial(gf.solve_mutual_matrix, world, anchors=anchors)
    feet = np.zeros((1, 3))
    field = partial(gf.solve_mutual_field, world, anchors=anchors, field_points=feet)
    for index, model, count in (
        (1, None, 1),
        (-1, None, 1),
        (0, None, 0),
        (1, "dc", 0),
    ):
        engine = gf.create_engine(
            frequencies=[50.0, 1e3], segment_length=2.0, earth_galvanic_model=model
        )
        for call in (matrix, field):
            solve = partial(call, engine=engine, frequency_index=index)
            assert len(_soil_warnings(solve)) == count


@pytest.mark.parametrize(
    ("model", "deviation"), [("frequency", 0.0), (None, 0.1618), ("dc", 0.1618)]
)
def test_reduced_network_needs_the_same_soil(model, deviation) -> None:
    """``Z_G`` of the electrodes alone, joined by inductive branches, at 1 kHz.

    That world has no inductive conductor, so by default its ``Z_G`` stays at
    direct current and the reduced network at the values before the change.
    """
    from groundfield.solver import _pipeline

    world = _station()
    full = _solve(world, [1000.0]).input_impedance()[0]
    options = {"frequencies": [1000.0], "segment_length": 2.0}
    engine = gf.create_engine(earth_galvanic_model=model, **options)
    names = [e.name for e in world.electrodes]
    alone = world.model_copy(update={"conductors": [], "sources": []})
    z_g = gf.solve_mutual_matrix(alone, engine, names)

    topo = _pipeline.build_topology(world, _pipeline.discretise(world, engine, (5.0,)))
    branches = _pipeline.assemble_branches(world, engine, topo)
    impedance = 1j * OMEGA * branches.inductance_matrix
    impedance = impedance + branches.earth_correction(OMEGA)
    impedance = impedance + np.diag([r for _, _, r in topo.finite_branches])
    nodes = [topo.cluster_id[n] for n in names]
    joins = np.zeros((len(topo.finite_branches), len(names)))
    for k, (a, b, _) in enumerate(topo.finite_branches):
        joins[k, [nodes.index(a), nodes.index(b)]] = 1.0, -1.0
    y = joins.T @ np.linalg.solve(impedance, joins) + np.linalg.inv(z_g)
    reduced = np.linalg.solve(y, np.eye(len(names))[names.index("S")])
    assert abs(reduced[names.index("S")]) / abs(full) - 1.0 == pytest.approx(
        deviation, abs=2e-4
    )


def test_fem_ports_take_the_term_of_their_segments() -> None:
    """The network solve of ``fem`` on ports that `image` has measured.

    Two rings of one uniform current each are the same problem for both, so
    potentials at 1 kHz agree to round-off, whichever way the soil was solved.
    """
    from groundfield.solver.fem._network import solve_network
    from groundfield.solver.fem._ports import EarthPorts

    w = gf.create_world(soil=STATION_SOIL)
    for name, x, radius in (("A", 0.0, 3.0), ("B", 40.0, 5.0)):
        gf.create_electrode(w, "ring", name=name, center=(x, 0.0, 0.8), radius=radius)
    ports = w.model_copy(deep=True)
    gf.create_conductor(
        w, start="A", end="B", cross_section=95e-6, inductance_model="neumann"
    )
    gf.create_source(w, attached_to="A", magnitude=1.0)
    image = _solve(w)
    engine = gf.create_engine(frequencies=[0.0], segment_length=2.0)
    resistance = gf.solve_mutual_matrix(ports, engine, ["A", "B"]).real
    conductance = np.linalg.inv(resistance)
    segments = [*image.point_sources, image.point_sources[0]]
    owner = np.array(["AB".index(s.electrode_name) for s in segments])
    lengths = np.array([s.length for s in segments])
    lengths[[0, -1]] *= 0.2, 0.8  # one segment in two parts of unequal length
    share = lengths / np.bincount(owner, weights=lengths)[owner]
    earth = EarthPorts(
        names=("A", "B"),
        conductance=conductance,
        segment_points=np.array([s.position for s in segments]),
        segment_lengths=lengths,
        segment_directions=np.array([s.direction for s in segments]),
        segment_owner=owner,
        segment_leakage=share[:, None] * conductance[owner],
        metadata={"rhos": (30.0, 1000.0)},
    )
    engine = gf.create_engine(frequencies=[0.0, 50.0, 1000.0], segment_length=2.0)
    fem = solve_network(w, engine, earth, metadata={}, kernel="line")
    assert fem.metadata["earth_galvanic_model"] == "frequency"
    foot = np.array([[4.0, 0.0, 0.0], [20.0, 0.0, 0.0]])
    for name in "AB":
        assert fem.electrode_potentials[name] == pytest.approx(
            image.electrode_potentials[name], rel=1e-9
        )
    assert fem.potential(foot, 2) == pytest.approx(image.potential(foot, 2), rel=1e-3)

    # Leakage that is uneven along A: its profile follows from the potentials in
    # the soil at direct current, also at 1 kHz.
    tilt = np.where(owner == 0, np.sin(np.arange(owner.size)), 0.0)
    tilt[owner == 0] -= tilt[owner == 0].mean()
    uneven = earth.segment_leakage + np.outer(tilt, [0.01, -0.02])
    earth = replace(earth, segment_leakage=uneven)
    fem = solve_network(w, engine, earth, metadata={}, kernel="line")
    for k in range(3):
        ports = np.array([fem.electrode_currents[name][k] for name in "AB"])
        leakage = [s.current[k] for s in fem.point_sources]
        assert leakage == pytest.approx(uneven @ (resistance @ ports), rel=1e-9)


def test_stored_result_keeps_its_potential() -> None:
    """The term follows from the stored result; one without the entry has none."""
    result = _solve(_station(lines=1, houses=1))
    points = np.array([[6.0, 1.0, 0.0], [500.0, 0.0, 0.0]])
    loaded = gf.FieldResult.model_validate_json(result.model_dump_json())
    expected = result.potential(points, 2)
    assert loaded.potential(points, 2) == pytest.approx(expected, rel=1e-12)
    del loaded.metadata["earth_galvanic_model"]  # a result of 2026.11.0
    change = loaded.potential(points, 2) - expected
    assert np.abs(change).min() > 0.05


def test_result_file_names_the_version_that_can_read_it(tmp_path) -> None:
    """2026.11.0 reads version 1 and would evaluate the potential without the term.

    Touch voltages at 1 kHz would be 16 % too low in this world, and up to five
    times the right ones with four lines of five houses.
    """
    world = _station(lines=1, houses=1)
    cases = [("frequency", [0.0, 50.0], 2), ("frequency", [0.0], 1), ("dc", [50.0], 1)]
    for k, (model, frequencies, version) in enumerate(cases):
        result = _solve(world, frequencies, earth_galvanic_model=model)
        path = gf.save_result(result, tmp_path / f"{k}.json")
        assert json.loads(path.read_text(encoding="utf-8"))["schema_version"] == version
        assert gf.load_result(path) == result


def test_term_of_a_result_follows_its_soil_and_depth() -> None:
    """A copy with another soil does not keep the term of the first."""
    result = _solve(_station(lines=1, houses=1))
    point = np.array([[6.0, 1.0, 0.0]])
    result.potential(point, 2)
    soil = gf.TwoLayerSoil(rho_1=30.0, rho_2=200.0, h_1=5.0)
    deeper = {**result.metadata, "earth_galvanic_depth": 4.0}
    for change in ({"soil": soil}, {"metadata": deeper}):
        copy = result.model_copy(update=change)
        fresh = gf.FieldResult.model_validate_json(copy.model_dump_json())
        assert copy.potential(point, 2) == pytest.approx(fresh.potential(point, 2))
        assert abs(copy.potential(point, 2) - result.potential(point, 2))[0] > 1e-3
        assert copy != result
    before = result.potential(point, 2)
    result.soil.rho_2 = 200.0  # in place
    assert result.potential(point, 2) == pytest.approx(
        result.model_copy(update={"soil": soil}).potential(point, 2)
    )
    assert abs(result.potential(point, 2) - before)[0] > 1e-3


def test_engine_pickled_before_the_setting_solves() -> None:
    """A pickle of 2026.11.0 has no ``earth_galvanic_model``."""
    engine = gf.create_engine(frequencies=[1000.0], segment_length=2.0)
    state = engine.__getstate__()
    old = {**state, "__dict__": dict(state["__dict__"])}
    del old["__dict__"]["earth_galvanic_model"]
    restored = gf.Engine.__new__(gf.Engine)
    restored.__setstate__(old)
    assert restored == engine
    assert pickle.loads(pickle.dumps(engine)) == engine
    world = _station(lines=1, houses=1)
    assert world.solve(restored).input_impedance() == (
        world.solve(engine).input_impedance()
    )


def test_backend_without_the_term_refuses_the_request() -> None:
    """``"frequency"`` is not ignored in silence; the default solves as before."""
    from groundfield.solver.image import solve_image
    from groundfield.solver.registry import (
        BackendCapabilities,
        register_backend,
        unregister_backend,
    )

    capabilities = BackendCapabilities(soils={"homogeneous"})
    register_backend("plain", solve_image, capabilities=capabilities)
    try:
        world = _station(gf.HomogeneousSoil(rho=100.0), lines=1, houses=1)
        with pytest.raises(gf.BackendCapabilityError, match="earth_galvanic_model"):
            _solve(world, backend="plain", earth_galvanic_model="frequency")
        for model in (None, "dc"):
            _solve(world, backend="plain", earth_galvanic_model=model)
    finally:
        unregister_backend("plain")
