"""Findings of the solver comparison of 2026-12: one test per finding.

The comparison set groundfield 2026.11.0 against independent calculations and
against other open-source engines. For every finding at least one test here
fails on 2026.11.0 (commit ``1ef00e8``); the cases that expect no warning, and
the ones that say so, pass there as well. Reference values come
from :mod:`tests.benchmarks.thin_wire`, a Galerkin solver that shares no code
with groundfield, from closed forms or from ``empymod``
(:mod:`tests.benchmarks.test_published_networks`).

Numbers of the findings: 1 galvanic kernel at frequency, 2 bare conductors
without a piece length, 3 close parallel wires with the point kernel,
4 potential of sources in the lower layer, 5 bare conductors through a layer
interface, 6 passive wires, 7 touch voltage at a bare PEN, 9 run time of a
conductor at the interface, 10 three-dimensional ``fem``, 11 the Pollaczek
reference, 12 long strips.
"""

from __future__ import annotations

import math
import re
import warnings

import numpy as np
import pytest

import groundfield as gf
from groundfield import safety
from groundfield.diagnostics import diagnose
from groundfield.references.pollaczek import pollaczek_mutual_impedance
from tests.benchmarks.thin_wire import ThinWire, segment_potential


def _recorded(call):
    """``(value, warnings)`` of ``call()``."""
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        value = call()
    return value, record


def _of(record, name: str) -> list[str]:
    """Messages of the warnings of one category, by class name."""
    return [str(r.message) for r in record if r.category.__name__ == name]


def _categories(world, engine) -> dict[str, list]:
    """Findings of :func:`diagnose` by category."""
    out: dict[str, list] = {}
    for finding in diagnose(world, engine).findings:
        out.setdefault(finding.category, []).append(finding)
    return out


# ---------------------------------------------------------------------
# Finding 2: bare conductors without a piece length
# ---------------------------------------------------------------------


def _bare_pen_world(piece: float | None) -> gf.World:
    w = gf.create_world(soil=gf.HomogeneousSoil(rho=100.0))
    gf.create_electrode(
        w, "rod", name="A", position=(0, 0, 0.8), length=2.0, wire_radius=0.008
    )
    gf.create_electrode(
        w, "rod", name="B", position=(50, 0, 0.8), length=2.0, wire_radius=0.008
    )
    gf.create_conductor(
        w,
        name="PEN",
        start="A",
        end="B",
        wire_radius=0.005,
        cross_section=50e-6,
        coupling_to_soil="galvanic",
        discretize_segment_length=piece,
    )
    gf.create_source(w, attached_to="A", magnitude=1.0)
    return w


@pytest.mark.parametrize("backend", ["image", "mom"])
def test_finding_2_bare_conductor_without_pieces_is_refused(backend) -> None:
    """The conductor leaked nothing without a word: 22.1 Ω instead of 3.6 Ω."""
    engine = gf.create_engine(backend=backend)
    with pytest.raises(ValueError, match="discretize_segment_length") as info:
        _bare_pen_world(None).solve(engine)
    assert "'PEN'" in str(info.value)
    leaking = _bare_pen_world(1.0).solve(engine).input_impedance()[0].real
    assert leaking < 4.0


def test_finding_2_diagnose_names_the_conductor() -> None:
    """:func:`diagnose` reports it before the solve."""
    found = _categories(_bare_pen_world(None), gf.create_engine())
    assert any("PEN" in f.subjects for f in found.get("inert", []))
    assert "inert" not in _categories(_bare_pen_world(1.0), gf.create_engine())


# ---------------------------------------------------------------------
# Finding 4: potential of sources in the lower layer
# ---------------------------------------------------------------------


def _lower_layer_world(rho_1: float, rho_2: float, h_1: float) -> gf.World:
    """A station in the upper layer and a bare 60 m PEN in the lower one."""
    w = gf.create_world(soil=gf.TwoLayerSoil(rho_1=rho_1, rho_2=rho_2, h_1=h_1))
    gf.create_electrode(
        w, "ring", name="S", center=(0, 0, 0.6 * h_1), radius=2.0, wire_radius=0.005
    )
    gf.create_electrode(
        w, "rod", name="R", position=(0, 5, 0.1), length=6.0, wire_radius=0.008
    )
    gf.create_electrode(
        w,
        "ring",
        name="H",
        center=(62, 0, h_1 + 0.3),
        radius=2.0,
        wire_radius=0.005,
    )
    gf.create_junction(w, name="J", position=(0, 0, h_1 + 0.3))
    gf.create_conductor(w, start="S", end="J")
    gf.create_conductor(w, start="S", end="R")
    gf.create_conductor(
        w,
        name="PEN",
        start="J",
        end="H",
        wire_radius=0.005,
        cross_section=150e-6,
        coupling_to_soil="galvanic",
        discretize_segment_length=10.0,
    )
    gf.create_source(w, attached_to="S", magnitude=1.0)
    return w


_FIELD_POINTS = np.array(
    [
        [5.0, 0.0, 0.0],  # above the middle of a piece
        [10.0, 0.0, 0.0],  # above the joint of two pieces
        [25.0, 1.0, 0.0],
        [40.0, 3.0, 0.2],
        [1.0, 5.0, 0.0],
        [30.0, 0.5, 2.5],  # in the lower layer
        [0.5, 5.0, 4.0],
        [70.0, -4.0, 0.0],
    ]
)


def _exact_potential(result, soil: tuple[float, float, float], points) -> np.ndarray:
    """Potential of the solved segment currents as exact line sources."""
    middle = np.array([s.position for s in result.point_sources])
    half = np.array(
        [0.5 * s.length * np.array(s.direction) for s in result.point_sources]
    )
    current = np.array([s.current[0].real for s in result.point_sources])
    unit = segment_potential(
        soil, points, middle - half, middle + half, 1e-9, tol=1e-12
    )
    return unit @ current


@pytest.mark.parametrize(
    "soil", [(500.0, 100.0, 0.5), (1000.0, 30.0, 1.2), (30.0, 1000.0, 2.0)]
)
def test_finding_4_potential_of_sources_in_the_lower_layer(soil) -> None:
    """Exact line sources for every pair of layers.

    The reflected and transmitted parts of sources in the lower layer came
    from points at the segment midpoints: up to 68 % off with 10 m pieces.
    """
    result = _lower_layer_world(*soil).solve(gf.create_engine(segment_length=2.0))
    exact = _exact_potential(result, soil, _FIELD_POINTS)
    computed = result.potential(_FIELD_POINTS).real
    assert np.max(np.abs(computed / exact - 1.0)) < 1e-4


def test_finding_4_touch_voltage_above_a_pen_in_the_lower_layer() -> None:
    """Touch voltage above a bare conductor below ``h_1`` with 2 m pieces.

    Against the independent solver (0.25 m segments with their own currents);
    11 % off before.
    """
    soil = (500.0, 100.0, 0.5)
    reference = ThinWire(soil)
    reference.wire((0, 0, 0.8), (40, 0, 0.8), 160, 0.005)
    reference.wire((0, 0, 0.8), (0, 0, 1.8), 8, 0.008)
    epr = reference.solve({0: 1.0})[0]
    feet = np.array([[19.0, 0.0, 0.0], [20.0, 0.0, 0.0], [21.3, 0.0, 0.0]])
    expected = epr - reference.potential(feet)

    w = gf.create_world(soil=gf.TwoLayerSoil(rho_1=500.0, rho_2=100.0, h_1=0.5))
    gf.create_electrode(
        w, "rod", name="a", position=(0, 0, 0.8), length=1.0, wire_radius=0.008
    )
    gf.create_junction(w, name="b", position=(40, 0, 0.8))
    gf.create_conductor(
        w,
        start="a",
        end="b",
        wire_radius=0.005,
        cross_section=0.009,
        coupling_to_soil="galvanic",
        discretize_segment_length=2.0,
    )
    gf.create_source(w, attached_to="a", magnitude=1.0)
    result = w.solve(gf.create_engine())
    epr = result.electrode_potentials["a"][0].real
    touch = epr - result.potential(feet).real
    assert touch == pytest.approx(expected, rel=0.01)


def test_finding_4_mutual_field_agrees_with_the_solve() -> None:
    """:func:`solve_mutual_field` evaluates the same exact field."""
    soil = (500.0, 100.0, 0.5)
    w = gf.create_world(soil=gf.TwoLayerSoil(rho_1=500.0, rho_2=100.0, h_1=0.5))
    gf.create_electrode(
        w, "strip", name="A", start=(0, 0, 0.8), end=(20, 0, 0.8), wire_radius=0.005
    )
    gf.create_source(w, attached_to="A", magnitude=1.0)
    points = np.array([[10.0, 0.0, 0.0], [5.0, 0.5, 0.0], [10.0, 1.0, 1.5]])
    engine = gf.create_engine(segment_length=20.0)
    unit = np.asarray(gf.solve_mutual_field(w, engine, ["A"], points)).real[:, 0]
    exact = segment_potential(
        soil, points, np.array([[0.0, 0, 0.8]]), np.array([[20.0, 0, 0.8]]), 1e-9
    )[:, 0]
    assert unit == pytest.approx(exact, rel=1e-4)


# ---------------------------------------------------------------------
# Finding 5: bare conductors through a layer interface
# ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("soil", "start", "end"),
    [
        ((300.0, 50.0, 1.5), (2.0, 0.0, 0.8), (2.0, 0.0, 4.0)),
        ((300.0, 50.0, 1.5), (2.0, 0.0, 0.8), (32.0, 0.0, 2.0)),
        ((30.0, 300.0, 1.5), (2.0, 0.0, 0.8), (2.0, 0.0, 4.0)),
    ],
    ids=["down-lead 300/50", "sloping PEN 300/50", "down-lead 30/300"],
)
@pytest.mark.parametrize("pieces", [1, 2, 3])
def test_finding_5_bare_conductor_through_the_interface(
    soil, start, end, pieces
) -> None:
    """The impedance is right for every piece length.

    A piece through ``h_1`` carried one current density in both layers and
    sat in the layer of its midpoint: -4 % … +68 % here in 2026.11.0.
    """
    reference = ThinWire(soil)
    reference.ring((0, 0, start[2]), 2.0, 32, 0.005)
    reference.wire(start, end, 48, 0.005)
    expected = reference.solve({0: 1.0})[0]

    w = gf.create_world(soil=gf.TwoLayerSoil(rho_1=soil[0], rho_2=soil[1], h_1=soil[2]))
    gf.create_electrode(
        w, "ring", name="S", center=(0, 0, start[2]), radius=2.0, wire_radius=0.005
    )
    gf.create_junction(w, name="a", position=start)
    gf.create_junction(w, name="b", position=end)
    gf.create_conductor(w, start="S", end="a")
    length = math.dist(start, end)
    gf.create_conductor(
        w,
        name="lead",
        start="a",
        end="b",
        wire_radius=0.005,
        cross_section="from_radius",
        coupling_to_soil="galvanic",
        discretize_segment_length=length / pieces * 1.0001,
    )
    gf.create_source(w, attached_to="S", magnitude=1.0)
    solved = w.solve(gf.create_engine()).input_impedance()[0].real
    assert solved == pytest.approx(expected, rel=0.012)


# ---------------------------------------------------------------------
# Finding 9: run time of a conductor at the interface
# ---------------------------------------------------------------------

#: Impedance in Ω of the world below from groundfield 2026.11.0, 50 Hz, 1 kHz.
Z_AT_INTERFACE = [
    0.006732922772347034 + 0.010336665143631485j,
    0.008577999995286346 + 0.20590343594590896j,
]


def test_finding_9_conductor_at_the_interface_needs_no_fine_spectrum(
    monkeypatch,
) -> None:
    """A conductor exactly at ``h_1`` solves on a coarse spectral grid.

    The spectral grid ran up to 3e4 1/m, 17 s for one 20 m conductor; now to
    600 1/m. The impedance is that of 2026.11.0 to 1e-9.
    """
    from groundfield.coupling import sommerfeld_inductance as si

    limits = []
    original = si._grid_params

    def recording(**kwargs):
        out = original(**kwargs)
        limits.append(out[1])
        return out

    monkeypatch.setattr(si, "_grid_params", recording)
    w = gf.create_world(soil=gf.TwoLayerSoil(rho_1=300.0, rho_2=100.0, h_1=0.7))
    for name, x in (("A", 0.0), ("B", 24.0)):
        gf.create_electrode(
            w, "ring", name=name, center=(x, 0, 0.5), radius=2.0, wire_radius=0.005
        )
    gf.create_junction(w, name="a", position=(2, 0, 0.7))
    gf.create_junction(w, name="b", position=(22, 0, 0.7))
    gf.create_conductor(w, start="A", end="a")
    gf.create_conductor(w, start="b", end="B")
    gf.create_conductor(
        w,
        start="a",
        end="b",
        cross_section=50e-6,
        wire_radius=0.005,
        inductance_model="neumann",
    )
    gf.create_source(w, attached_to="A", magnitude=1.0, return_to="B")
    z = w.solve(gf.create_engine(frequencies=[50.0, 1000.0])).input_impedance()
    assert max(limits) <= 1000.0
    assert np.asarray(z) == pytest.approx(np.array(Z_AT_INTERFACE), rel=1e-9)


# ---------------------------------------------------------------------
# Finding 11: the Pollaczek reference for close wires
# ---------------------------------------------------------------------


def _homogeneous_pollaczek(rho: float, f: float, z: float, x: float) -> complex:
    r"""$\frac{j\omega\mu_0}{2\pi}[K_0(\gamma d) - K_0(\gamma D) + 2J]$ on Gauss panels.

    $J = \int_0^\infty e^{-2zu}\cos(\lambda x)/(\lambda + u)\,\mathrm d\lambda$,
    the textbook split of Pollaczek's integral for equal depths.
    """
    from scipy.special import kv

    omega_mu = 2.0 * math.pi * f * 4e-7 * math.pi
    gamma = np.sqrt(1j * omega_mu / rho)
    top = 60.0 / (2.0 * z)
    edges = np.unique(
        np.concatenate(
            [[0.0], np.geomspace(1e-9, top, 400), np.arange(0.0, top, 1.0 / x)]
        )
    )
    node, weight = np.polynomial.legendre.leggauss(12)
    half = 0.5 * np.diff(edges)[:, None]
    lam = 0.5 * (edges[:-1] + edges[1:])[:, None] + half * node
    u = np.sqrt(lam**2 + gamma**2)
    j = np.sum(half * weight * np.exp(-2.0 * z * u) * np.cos(lam * x) / (lam + u))
    head = kv(0, gamma * x) - kv(0, gamma * math.hypot(x, 2.0 * z))
    return 1j * omega_mu / (2.0 * math.pi) * (head + 2.0 * j)


@pytest.mark.parametrize("f", [1.0, 16.7, 50.0, 1000.0])
def test_finding_11_pollaczek_reference_for_close_wires(f) -> None:
    """28 geometries per frequency from 2 cm to 30 m distance.

    Of these 112 cases 14 were wrong (50 Hz and below, up to 1 m apart): nine
    by 4 % … 5 %, five by 300 orders of magnitude, because the adaptive
    quadrature missed the slowly decaying tail.
    """
    for z in (0.05, 0.3, 0.7, 1.2):
        for x in (0.02, 0.05, 0.1, 0.3, 1.0, 5.0, 30.0):
            value = pollaczek_mutual_impedance(
                100.0, 100.0, 10.0, f, depth_i=z, depth_j=z, separation=x
            )
            assert abs(value / _homogeneous_pollaczek(100.0, f, z, x) - 1.0) < 1e-9


# ---------------------------------------------------------------------
# Finding 10: three-dimensional fem
# ---------------------------------------------------------------------


def _encased_strip(rho: float) -> gf.World:
    """3 m strip of 10 mm diameter in 5 cm of concrete of 100 Ω·m."""
    w = gf.create_world(soil=gf.HomogeneousSoil(rho=rho))
    gf.create_electrode(
        w,
        "strip",
        name="F",
        start=(0, 0, 0.8),
        end=(3, 0, 0.8),
        wire_radius=0.055,
        concrete_shell_coefficient_ohm_m=gf.concrete_shell_coefficient(
            100.0, 0.005, 0.055
        ),
    )
    gf.create_source(w, attached_to="F", magnitude=1.0)
    return w


@pytest.mark.parametrize("rho", [1000.0, 3000.0])
def test_finding_10_encased_wire_in_resistive_soil(rho) -> None:
    """The 3-D model solves an encased electrode in 1000 Ω·m and more.

    It raised a bare ``ValueError`` after meshing: the source lay inside the
    shell. Between ``mom`` and ``image`` (one uniform current).
    """
    pytest.importorskip("skfem")
    pytest.importorskip("pyamg")
    w = _encased_strip(rho)
    result = w.solve(gf.create_engine(backend="fem"))
    fem = result.input_impedance()[0].real
    assert result.metadata["fem_source_radius"] == pytest.approx(0.101, abs=1e-3)
    low, high = (
        w.solve(gf.create_engine(backend=b, segment_length=0.2))
        .input_impedance()[0]
        .real
        for b in ("mom", "image")
    )
    assert low < fem < high
    assert high / low < 1.05


def test_finding_10_too_small_a_source_radius_is_explained() -> None:
    """A requested radius inside the shell names the smallest one that works."""
    pytest.importorskip("skfem")
    pytest.importorskip("pyamg")
    from groundfield.solver import FemOptions

    engine = gf.create_engine(
        backend="fem", options={"fem": FemOptions(source_radius=0.06)}
    )
    with pytest.raises(ValueError, match="source_radius >= 0.101") as info:
        _encased_strip(1000.0).solve(engine)
    assert "concrete shell" in str(info.value)


def _rod_model(tip: float, name: str = "A"):
    from groundfield.solver.fem._wires3d import world_pieces

    w = gf.create_world(soil=gf.TwoLayerSoil(rho_1=1000.0, rho_2=30.0, h_1=1.45))
    gf.create_electrode(
        w, "rod", name=name, position=(0, 0, 0), length=tip, wire_radius=0.008
    )
    gf.create_source(w, attached_to=name, magnitude=1.0)
    return w, world_pieces(w)


def test_finding_10_short_rod_end_in_a_conductive_layer_warns() -> None:
    """5 cm of a rod in the lower layer of 1000/30 Ω·m: +3.1 %, and a warning.

    The axisymmetric model has the solid rod and is the reference.
    """
    pytest.importorskip("skfem")
    pytest.importorskip("pyamg")
    from groundfield.solver import FemOptions

    w, _ = _rod_model(1.50)
    solved = {}
    for model in ("axisymmetric", "3d"):
        engine = gf.create_engine(
            backend="fem", options={"fem": FemOptions(model=model)}
        )
        solved[model], record = _recorded(lambda e=engine: w.solve(e))
        hits = _of(record, "InterfaceContactWarning")
        assert len(hits) == (model == "3d")
    assert "0.05 m beyond the interface" in hits[0]
    assert "FemOptions.source_radius" in hits[0]
    error = (
        solved["3d"].input_impedance()[0].real
        / solved["axisymmetric"].input_impedance()[0].real
        - 1.0
    )
    assert 0.02 < error < 0.04


@pytest.mark.parametrize(
    ("tip", "rhos", "expected"),
    [
        (1.50, (1000.0, 30.0), 1),
        (1.62, (1000.0, 30.0), 1),
        (1.64, (1000.0, 30.0), 0),  # beyond three source radii
        (1.455, (1000.0, 30.0), 0),  # within a wire radius: the thin-wire check
        (1.40, (1000.0, 30.0), 0),
        (1.50, (30.0, 1000.0), 0),  # into the more resistive layer
        (1.50, (100.0, 30.0), 0),  # contrast below 5: 0.6 %
    ],
)
def test_finding_10_which_rod_ends_are_short(tip, rhos, expected) -> None:
    """The rule of the warning without a solve."""
    pytest.importorskip("skfem")
    from groundfield.solver.fem._solid import short_ends

    _, model = _rod_model(tip)
    assert len(short_ends(model, [1.45], np.array(rhos), 0.06)) == expected


# ---------------------------------------------------------------------
# Finding 3: close parallel wires with the point kernel
# ---------------------------------------------------------------------


def _two_strips(distance: float) -> gf.World:
    w = gf.create_world(soil=gf.HomogeneousSoil(rho=100.0))
    for name, y in (("A", 0.0), ("B", distance)):
        gf.create_electrode(
            w,
            "strip",
            name=name,
            start=(0, y, 0.8),
            end=(10, y, 0.8),
            wire_radius=0.005,
        )
    gf.create_conductor(w, start="A", end="B")
    gf.create_source(w, attached_to="A", magnitude=1.0)
    return w


@pytest.mark.parametrize(
    ("backend", "kernel", "distance", "expected"),
    [
        ("mom", None, 0.05, True),
        ("mom", None, 0.2, True),
        ("mom", None, 0.25, False),
        ("image", None, 0.05, False),
        ("image", "point", 0.05, True),
    ],
)
def test_finding_3_close_parallel_wires_warn(
    backend, kernel, distance, expected
) -> None:
    """Parallel wires closer than half a segment length, solve and diagnose."""
    w = _two_strips(distance)
    engine = gf.create_engine(backend=backend, kernel=kernel, segment_length=0.5)
    _, record = _recorded(lambda: w.solve(engine))
    hits = _of(record, "PointKernelDistanceWarning")
    assert len(hits) == expected
    if expected:
        assert "'A' and 'B'" in hits[0] and f"{distance:g} m" in hits[0]
        assert "backend='image'" in hits[0]
    found = _categories(w, engine).get("segment_spacing", [])
    assert [f.severity for f in found] == ["warning"] * expected
    if expected:
        assert found[0].data["distance_m"] == pytest.approx(distance)


def test_finding_3_size_of_the_error_in_the_message() -> None:
    """The message quotes +16.8 % for 5 cm at 0.5 m segments (holds on 2026.11.0)."""
    reference = ThinWire((100.0,))
    reference.wire((0, 0, 0.8), (10, 0, 0.8), 80, 0.005)
    reference.wire((0, 0.05, 0.8), (10, 0.05, 0.8), 80, 0.005)
    expected = reference.solve({0: 1.0})[0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        solved = _two_strips(0.05).solve(
            gf.create_engine(backend="mom", segment_length=0.5)
        )
    error = solved.input_impedance()[0].real / expected - 1.0
    assert error == pytest.approx(0.168, abs=0.005)


def test_finding_3_segments_that_follow_each_other_are_not_beside_each_other() -> None:
    """Straight runs, rings, crossings and T-joints do not warn."""
    w = gf.create_world(soil=gf.HomogeneousSoil(rho=100.0))
    gf.create_electrode(
        w, "grid_mesh", name="G", corner=(0, 0, 0.5), size=(20, 20), n_x=2, n_y=2
    )
    gf.create_electrode(w, "ring", name="R", center=(40, 0, 0.8), radius=1.0)
    gf.create_electrode(w, "rod", name="V", position=(41, 0, 0.8), length=3.0)
    gf.create_source(w, attached_to="G", magnitude=1.0)
    engine = gf.create_engine(backend="mom", segment_length=0.5)
    _, record = _recorded(lambda: w.solve(engine))
    assert not _of(record, "PointKernelDistanceWarning")


# ---------------------------------------------------------------------
# Findings 6 and 7: fields near passive wires and bare conductors
# ---------------------------------------------------------------------


def _station_and_neighbour(kind: str) -> gf.World:
    w = gf.create_world(soil=gf.HomogeneousSoil(rho=100.0))
    gf.create_electrode(
        w, "ring", name="A", center=(0, 0, 0.8), radius=3.0, wire_radius=0.005
    )
    if kind == "ring":
        gf.create_electrode(
            w, "ring", name="B", center=(13, 0, 0.8), radius=5.0, wire_radius=0.005
        )
    elif kind == "strip":
        gf.create_electrode(
            w, "strip", name="B", start=(8, 0, 0.8), end=(58, 0, 0.8), wire_radius=0.005
        )
    else:
        gf.create_electrode(
            w, "rod", name="B", position=(13, 0, 0.8), length=3.0, wire_radius=0.005
        )
    gf.create_source(w, attached_to="A", magnitude=1.0)
    return w


@pytest.mark.parametrize(
    ("kind", "expected"), [("ring", True), ("strip", True), ("rod", False)]
)
def test_finding_6_passive_wire_in_diagnose(kind, expected) -> None:
    """A passive ring or strip carries no current in the image family."""
    w = _station_and_neighbour(kind)
    found = _categories(w, gf.create_engine()).get("passive", [])
    assert [f.subjects for f in found] == [("B",)] * expected
    assert "passive" not in _categories(w, gf.create_engine(backend="mom"))


def test_finding_6_touch_voltage_near_a_passive_ring_warns() -> None:
    """The field beyond the ring is 14.7 % too low with ``image``; it warns now.

    ``mom`` is within 1 % of the independent solver and does not warn.
    """
    w = _station_and_neighbour("ring")
    reference = ThinWire((100.0,))
    reference.ring((0, 0, 0.8), 3.0, 48, 0.005)
    reference.ring((13, 0, 0.8), 5.0, 48, 0.005, net=1)
    reference.solve({0: 1.0})
    point = np.array([[19.0, 0.0, 0.0]])
    expected = reference.potential(point)[0]
    for backend, low, high in (("image", -0.17, -0.12), ("mom", -0.01, 0.01)):
        result = w.solve(gf.create_engine(backend=backend, segment_length=0.5))
        error = result.potential(point)[0].real / expected - 1.0
        assert low < error < high
        _, record = _recorded(
            lambda r=result: safety.touch_voltage(r, w, electrode="B")
        )
        hits = _of(record, "UniformCurrentFieldWarning")
        assert len(hits) == (backend == "image")
    _, record = _recorded(lambda: safety.touch_voltage(result, w, electrode="A"))
    assert not record


def _station_with_bare_pen(piece: float) -> gf.World:
    w = gf.create_world(soil=gf.HomogeneousSoil(rho=100.0))
    gf.create_electrode(
        w, "ring", name="A", center=(0, 0, 0.8), radius=3.0, wire_radius=0.005
    )
    gf.create_electrode(
        w, "rod", name="R", position=(63, 0, 0.8), length=2.5, wire_radius=0.01
    )
    gf.create_junction(w, name="j", position=(3, 0, 0.8))
    gf.create_conductor(w, start="A", end="j")
    gf.create_conductor(
        w,
        name="PEN",
        start="j",
        end="R",
        wire_radius=0.005,
        cross_section=0.009,
        coupling_to_soil="galvanic",
        discretize_segment_length=piece,
    )
    gf.create_source(w, attached_to="A", magnitude=1.0)
    return w


def test_finding_7_touch_voltage_at_a_bare_pen_warns() -> None:
    """``image``: the ring at the PEN; ``mom``: pieces longer than twice the depth."""
    cases = [
        ("image", 5.0, "UniformCurrentFieldWarning"),
        ("image", 0.5, "UniformCurrentFieldWarning"),
        ("mom", 2.0, "PointKernelDistanceWarning"),
        ("mom", 1.0, None),
    ]
    for backend, piece, category in cases:
        w = _station_with_bare_pen(piece)
        result = w.solve(gf.create_engine(backend=backend, segment_length=0.5))
        _, record = _recorded(
            lambda r=result, world=w: safety.touch_voltage(r, world, electrode="A")
        )
        assert [r.category.__name__ for r in record] == [category] * bool(category)
        if category == "PointKernelDistanceWarning":
            assert "'PEN'" in str(record[0].message)


def test_finding_7_the_message_gives_the_voltage_of_line_sources() -> None:
    """The value named in the message agrees with a solve with 0.25 m pieces."""
    engine = gf.create_engine(backend="mom", segment_length=0.5)
    coarse, fine = _station_with_bare_pen(2.0), _station_with_bare_pen(0.25)
    result = coarse.solve(engine)
    touched, record = _recorded(
        lambda: safety.touch_voltage(result, coarse, electrode="A")
    )
    named = re.search(r"call is (\S+) V instead of (\S+) V", str(record[0].message))
    expected = abs(safety.touch_voltage(fine.solve(engine), fine, electrode="A"))
    assert float(named[2]) == pytest.approx(abs(touched), rel=1e-3)
    assert abs(touched) < 0.93 * expected
    assert float(named[1]) == pytest.approx(expected, rel=0.015)


def test_finding_7_a_close_foot_that_does_not_govern_does_not_warn() -> None:
    """A foot on the head of a coarse rod: the largest touch voltage is elsewhere."""
    w = gf.create_world(soil=gf.HomogeneousSoil(rho=100.0))
    gf.create_electrode(
        w, "ring", name="A", center=(0, 0, 0.8), radius=3.0, wire_radius=0.005
    )
    gf.create_electrode(
        w, "rod", name="C", position=(4, 0, 0), length=1.5, wire_radius=0.01
    )
    gf.create_conductor(w, start="A", end="C")
    gf.create_source(w, attached_to="A", magnitude=1.0)
    result = w.solve(gf.create_engine(backend="mom", segment_length=1.0))
    _, record = _recorded(
        lambda: safety.touch_voltage_envelope(result, w, electrode="A", distance=1.0)
    )
    assert not _of(record, "PointKernelDistanceWarning")
    _, record = _recorded(
        lambda: safety.touch_voltage(result, w, electrode="A", distance=1.0)
    )
    assert len(_of(record, "PointKernelDistanceWarning")) == 1


# ---------------------------------------------------------------------
# Finding 1: the galvanic kernel at frequency
# ---------------------------------------------------------------------


def _network(soil) -> gf.World:
    """A station and four lines of five earthed houses, 30 m apart."""
    w = gf.create_world(soil=soil)
    gf.create_electrode(
        w, "ring", name="S", center=(0, 0, 0.8), radius=3.0, wire_radius=0.005
    )
    for k in range(4):
        before = "S"
        for i in range(5):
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
                inductance_model="neumann",
            )
            before = name
    gf.create_source(w, attached_to="S", magnitude=1.0)
    return w


@pytest.mark.parametrize(
    ("soil", "frequencies", "expected"),
    [
        (gf.TwoLayerSoil(rho_1=30.0, rho_2=1000.0, h_1=5.0), [50.0, 250.0, 1e3], True),
        (gf.TwoLayerSoil(rho_1=30.0, rho_2=1000.0, h_1=5.0), [50.0], False),
        (gf.TwoLayerSoil(rho_1=1000.0, rho_2=30.0, h_1=10.0), [1e3], False),
        (gf.HomogeneousSoil(rho=100.0), [1e3], False),
    ],
)
def test_finding_1_galvanic_kernel_at_frequency_warns(
    soil, frequencies, expected
) -> None:
    """Over a conductive top layer the message gives the size of the error.

    30/1000 Ω·m at 1 kHz: the impedance is 16 % too high (first order, with the
    kernel that agrees with ``empymod``).
    """
    _, record = _recorded(
        lambda: _network(soil).solve(gf.create_engine(frequencies=frequencies))
    )
    hits = _of(record, "GalvanicFrequencyWarning")
    assert len(hits) == expected
    if expected:
        assert "at 1000 Hz (magnitude +16 %" in hits[0]
        assert "below 250 Hz" in hits[0]


# ---------------------------------------------------------------------
# Finding 12: long strips as one equipotential electrode
# ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("length", "rho", "expected"),
    [(300.0, 100.0, True), (100.0, 100.0, False), (300.0, 1000.0, False)],
)
def test_finding_12_long_strip_warns(length, rho, expected) -> None:
    """300 m in 100 Ω·m: about 19 % too low at 50 Hz, named with the way out."""
    w = gf.create_world(soil=gf.HomogeneousSoil(rho=rho))
    gf.create_electrode(
        w,
        "strip",
        name="S",
        start=(0, 0, 0.8),
        end=(length, 0, 0.8),
        wire_radius=0.005,
    )
    gf.create_source(w, attached_to="S", magnitude=1.0)
    _, record = _recorded(lambda: w.solve(gf.create_engine(frequencies=[50.0])))
    hits = _of(record, "LongElectrodeWarning")
    assert len(hits) == expected
    if expected:
        assert "about 19 % too low" in hits[0]
        assert "coupling_to_soil='galvanic'" in hits[0]


def test_finding_12_estimate_against_a_galvanic_conductor() -> None:
    """The estimate of the warning against the strip as a steel conductor."""
    from groundfield.solver._advisories import long_electrode_errors

    strip = gf.create_world(soil=gf.HomogeneousSoil(rho=100.0))
    gf.create_electrode(
        strip,
        "strip",
        name="S",
        start=(0, 0, 0.8),
        end=(300, 0, 0.8),
        wire_radius=0.005,
    )
    gf.create_source(strip, attached_to="S", magnitude=1.0)
    line = gf.create_world(soil=gf.HomogeneousSoil(rho=100.0))
    gf.create_electrode(
        line, "rod", name="a", position=(0, 0, 0.8), length=0.5, wire_radius=0.005
    )
    gf.create_junction(line, name="b", position=(300, 0, 0.8))
    gf.create_conductor(
        line,
        start="a",
        end="b",
        wire_radius=0.005,
        cross_section="from_radius",
        resistivity=0.15e-6,
        coupling_to_soil="galvanic",
        inductance_model="neumann",
        discretize_segment_length=10.0,
    )
    gf.create_source(line, attached_to="a", magnitude=1.0)
    for f in (50.0, 1000.0):
        engine = gf.create_engine(frequencies=[f])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            equipotential, true = strip.solve(engine), line.solve(engine)
        error = 1.0 - abs(equipotential.input_impedance()[0]) / abs(
            true.input_impedance()[0]
        )
        ((_, _, _, estimate),) = long_electrode_errors(strip, equipotential)
        assert estimate == pytest.approx(error, abs=0.05)
