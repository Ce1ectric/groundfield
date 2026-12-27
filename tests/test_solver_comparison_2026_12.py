"""Findings of the solver comparison of 2026-12: one test per finding.

The comparison set groundfield 2026.11.0 against independent calculations and
against other open-source engines. For every finding at least one test here
fails on 2026.11.0 (commit ``1ef00e8``). Reference values come
from :mod:`tests.benchmarks.thin_wire`, a Galerkin solver that shares no code
with groundfield, from closed forms or from ``empymod``
(:mod:`tests.benchmarks.test_published_networks`).

Some cases pass on 2026.11.0 as well, on purpose: those that
expect no warning and no entry of ``diagnose`` (findings 1, 3, 6, 7, 12), the
measured sizes and the result without node potentials (3), the conductors with a
free end (2), four down-leads that ``image`` had right within the tolerance, the
two leads that dip below the interface, three flat wires at it and the sloping
leads that keep the source radius of 6 cm (5), the conductor in pieces in
300 / 100 Ω·m (9), the 1000 Ω·m case of close wires (11), and an encased ring
and the 27 mm wire that keep that radius too (10).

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
import time
import warnings
from functools import partial

import numpy as np
import pytest

import groundfield as gf
from groundfield import safety
from groundfield.diagnostics import ResourceLimitError, diagnose
from groundfield.references.pollaczek import pollaczek_mutual_impedance
from groundfield.solver import FemOptions, _kernels
from groundfield.solver._line_kernel import LineSegments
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


def _point_mom(segment_length: float) -> gf.Engine:
    """``mom`` with the point kernel, its only kernel up to 2026.11.0."""
    return gf.create_engine(
        backend="mom", kernel="point", segment_length=segment_length
    )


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


def test_finding_2_mutual_matrix_refuses_it_too() -> None:
    """:func:`solve_mutual_matrix` runs without ``World.check``.

    The transfer entry was 22.1 Ω without a word instead of 3.6 Ω.
    """
    engine = gf.create_engine()
    with pytest.raises(ValueError, match="discretize_segment_length"):
        gf.solve_mutual_matrix(_bare_pen_world(None), engine, ["A", "B"])
    leaking = gf.solve_mutual_matrix(_bare_pen_world(1.0), engine, ["A", "B"])
    assert leaking[0, 1].real < 4.0


@pytest.mark.parametrize("start", [(20.0, 0.0, 0.8), "A"], ids=["free", "one end"])
def test_finding_2_conductor_with_a_free_end_is_not_refused(start) -> None:
    """Such a conductor carries no current: 32.3177 Ω with it and without it.

    2026.11.0 solves it as well; only a conductor between two nodes is refused.
    """

    def world(extra: bool) -> gf.World:
        w = gf.create_world(soil=gf.HomogeneousSoil(rho=100.0))
        for name, x in (("A", 0.0), ("B", 5.0)):
            gf.create_electrode(
                w, "rod", name=name, position=(x, 0, 0), length=3.0, wire_radius=0.01
            )
        if extra:
            gf.create_conductor(
                w,
                name="X",
                start=start,
                end=(40.0, 0.0, 0.8),
                cross_section=50e-6,
                coupling_to_soil="galvanic",
            )
        gf.create_source(w, attached_to="A", magnitude=1.0)
        return w

    engine = gf.create_engine()
    solved = [world(e).solve(engine).input_impedance()[0] for e in (True, False)]
    assert solved[0] == solved[1]
    assert solved[0].real == pytest.approx(32.3177, abs=1e-4)
    found = _categories(world(True), engine)["inert"]
    assert [f.subjects for f in found] == [("X",)]
    assert "not part of the network" in found[0].message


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


def test_finding_4_complex_currents_at_1_khz() -> None:
    """Potential of complex currents above an inductive PEN below ``h_1``.

    Without the imaginary part of the line correction 0.109 V instead of
    0.065 V in quadrature above a piece; 2026.11.0 is up to 48 % off.
    """
    soil = (500.0, 100.0, 0.5)
    w = gf.create_world(soil=gf.TwoLayerSoil(rho_1=500.0, rho_2=100.0, h_1=0.5))
    for name, x in (("a", 0.0), ("b", 40.0)):
        gf.create_electrode(
            w, "rod", name=name, position=(x, 0, 0.8), length=1.0, wire_radius=0.008
        )
    gf.create_conductor(
        w,
        start="a",
        end="b",
        wire_radius=0.005,
        cross_section=50e-6,
        coupling_to_soil="galvanic",
        discretize_segment_length=5.0,
        inductance_model="neumann",
    )
    gf.create_source(w, attached_to="a", magnitude=1.0)
    result = w.solve(gf.create_engine(frequencies=[1000.0]))
    middle = np.array([s.position for s in result.point_sources])
    half = np.array(
        [0.5 * s.length * np.array(s.direction) for s in result.point_sources]
    )
    current = np.array([s.current[0] for s in result.point_sources])
    points = np.array([[2.5, 0.0, 0.0], [7.0, 0.0, 0.0], [37.0, 0.5, 1.2]])
    unit = segment_potential(soil, points, middle - half, middle + half, 1e-9)
    exact = unit @ current
    assert np.max(np.abs(exact.imag / exact)) > 0.01
    computed = result.potential(points)
    assert computed.real == pytest.approx(exact.real, rel=1e-4)
    assert computed.imag == pytest.approx(exact.imag, rel=1e-4)


def _peak_memory(call) -> tuple[object, int]:
    """Value of ``call()`` and the peak of the memory it takes, in bytes."""
    import tracemalloc

    tracemalloc.start()
    try:
        value = call()
        return value, tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def test_finding_4_map_below_a_thin_top_layer_needs_little_memory() -> None:
    """Surface map of a grid of 10 m pieces, 3000 / 50 Ω·m, 0.1 m top layer.

    Seven hundred near images per pair, kept as sparse entries, took 3.7 GB
    and 30 s for these 1600 points in the first form of the correction.
    """
    soil = (3000.0, 50.0, 0.1)
    across = np.linspace(0.0, 40.0, 5)
    along = np.arange(5.0, 40.0, 10.0)
    x, y = (g.ravel() for g in np.meshgrid(across, along))
    depth = np.full(x.size, 0.6)
    middle = np.concatenate(
        [np.column_stack([x, y, depth]), np.column_stack([y, x, depth])]
    )
    tangent = np.repeat([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]], x.size, axis=0)
    line = LineSegments(middle, np.full(40, 10.0), tangent, np.zeros(40))
    ticks = np.linspace(-3.0, 43.0, 40)
    points = np.column_stack(
        [*(g.ravel() for g in np.meshgrid(ticks, ticks)), np.zeros(1600)]
    )
    potential, peak = _peak_memory(
        lambda: _kernels._lower_layer_field(
            points,
            middle,
            np.ones(40, dtype=complex),
            gf.TwoLayerSoil(rho_1=3000.0, rho_2=50.0, h_1=0.1),
            1e-3,
            line=line,
        )
    )
    assert peak < 100e6
    some = np.arange(0, 1600, 133)
    exact = segment_potential(
        soil, points[some], middle - 5.0 * tangent, middle + 5.0 * tangent, 1e-9
    ).sum(axis=1)
    assert potential[some].real == pytest.approx(exact, rel=3e-6)


def test_finding_4_blocks_of_a_map_give_the_map(monkeypatch) -> None:
    """Many small blocks against one piece, for points and lines at five depths.

    The limits of the blocks are far above the size of the other tests: of the
    spectral kernel (two layers) and of the near pairs (homogeneous soil).
    """
    from groundfield.coupling import layered_green

    rng = np.random.default_rng(3)
    angle = rng.uniform(0.0, 6.0, 40)
    line = LineSegments(
        np.column_stack([rng.uniform(0, 30, (40, 2)), rng.choice([0.2, 0.8, 1.4], 40)]),
        rng.uniform(0.2, 6.0, 40),
        np.column_stack([np.cos(angle), np.sin(angle), np.zeros(40)]),
        np.zeros(40),
    )
    points = np.column_stack(
        [rng.uniform(-5, 35, (300, 2)), rng.choice([0.0, 0.3, 0.5, 0.9, 2.0], 300)]
    )
    current = rng.uniform(0.5, 1.0, (40, 2)) + 1j * rng.uniform(0.5, 1.0, (40, 2))
    soil = gf.TwoLayerSoil(rho_1=500.0, rho_2=60.0, h_1=0.5)

    def fields():
        lower = (points, line.mid, current, soil, 1e-3)
        return [
            _kernels._lower_layer_field(*lower),
            _kernels._lower_layer_field(*lower, line=line),
            _kernels._point_field(
                points, line.mid, current[:, 0], 100.0, 1e-3, line=line
            ),
        ]

    whole = fields()
    monkeypatch.setattr(layered_green, "_PROBE_BLOCK_PAIRS", 50)
    monkeypatch.setattr(_kernels, "_NEAR_BLOCK_PAIRS", 50)
    for blocks, expected in zip(fields(), whole, strict=True):
        assert np.all(expected != 0.0)
        np.testing.assert_allclose(blocks, expected, rtol=1e-12)


def test_finding_4_wire_and_mirror_image_are_equal_on_the_surface() -> None:
    """Points on the surface take one evaluation for both, bit for bit.

    A buried point beside them switches to an evaluation of each.
    """
    from groundfield.solver._line_kernel import field_corrections, field_quadrupole_rows

    rng = np.random.default_rng(6)
    slope = rng.uniform(-0.5, 0.5, 20)
    line = LineSegments(
        np.column_stack([rng.uniform(0, 30, (20, 2)), rng.uniform(1.0, 2.0, 20)]),
        rng.uniform(0.2, 3.0, 20),
        np.column_stack([np.cos(slope), np.zeros(20), np.sin(slope)]),
        np.zeros(20),
    )
    points = np.column_stack([rng.uniform(0, 30, (50, 2)), np.zeros(50)])

    def correction(pts):
        rows = field_quadrupole_rows(pts, line)
        for part in field_corrections(pts, line, 1e-3):
            np.add.at(rows, (part.rows, part.cols), part.values)
        return rows[:50]

    both = correction(np.vstack([points, [0.0, 0.0, 1.0]]))
    assert np.array_equal(correction(points), both)


def test_finding_4_memory_does_not_grow_with_the_map() -> None:
    """10 000 points over 1000 point sources at two depths take below 50 MB.

    2026.11.0 kept the matrix and the distances of all pairs, 320 MB.
    """
    x, y = (g.ravel() for g in np.meshgrid(np.linspace(0, 60, 100), range(100)))
    points = np.column_stack([x, y, np.zeros(x.size)])
    source = np.linspace(0.0, 60.0, 1000)
    sources = np.column_stack([source, source, np.where(source < 30.0, 0.8, 1.2)])
    soil = gf.TwoLayerSoil(rho_1=500.0, rho_2=100.0, h_1=0.5)
    _, peak = _peak_memory(
        lambda: _kernels._lower_layer_field(points, sources, np.ones(1000), soil, 1e-3)
    )
    assert peak < 50e6


def test_finding_4_remote_point_needs_no_gigabytes() -> None:
    """A point 100 km away beside one above the source, 0.05 m top layer.

    2026.11.0 took 1.1 GB for it, and 8 GiB at 6000 km. The remote point has a
    spectrum of its own, so the other one keeps its value bit for bit.
    """
    from groundfield.coupling.layered_green import SommerfeldTailTruncationWarning

    points = np.array([[1.0, 1.0, 0.0], [1e5, 0.0, 0.0]])
    source = np.array([[0.0, 0.0, 0.8]])
    soil = gf.TwoLayerSoil(rho_1=1000.0, rho_2=10.0, h_1=0.05)

    def field(pts):
        return _kernels._lower_layer_field(pts, source, np.ones(1), soil, 1e-3).real

    with warnings.catch_warnings():  # 1024 of the images are in closed form
        warnings.simplefilter("ignore", SommerfeldTailTruncationWarning)
        potential, peak = _peak_memory(lambda: field(points))
    assert peak < 200e6
    assert potential[0] == field(points[:1])[0]
    assert potential[1] == pytest.approx(10.0 / (2.0 * math.pi * 1e5), rel=1e-6)


def test_finding_4_potential_on_the_axis_of_a_wire_at_the_interface() -> None:
    """Middle of a 2 m wire at the interface below a top layer of 2 mm.

    Against the images, all of them with the 1 mm of the regularisation: the
    wire and its image in ``h_1`` on the axis, the others 4 mm and more away.
    2026.11.0 is a factor 61 too high.
    """
    line = LineSegments(
        np.array([[0.0, 0.0, 0.002]]),
        np.array([2.0]),
        np.array([[1.0, 0.0, 0.0]]),
        np.zeros(1),
    )
    computed = _kernels._lower_layer_field(
        line.mid,
        line.mid,
        np.ones(1),
        gf.TwoLayerSoil(rho_1=100.0, rho_2=300.0, h_1=0.002),
        1e-3,
        line=line,
    )
    m = np.arange(60)
    exact = 0.5 * np.arcsinh(1000.0) + 0.75 * np.sum(
        0.5**m * np.arcsinh(1.0 / np.hypot(0.004 * (m + 1.0), 0.001))
    )
    assert computed[0].real == pytest.approx(300.0 / (4.0 * math.pi) * exact, rel=1e-5)


@pytest.mark.parametrize("bad", [(math.nan, 0, 0), (0, math.inf, 0), (0, 0, math.nan)])
@pytest.mark.parametrize("depth", [0.4, 0.8])
def test_finding_4_field_points_must_be_finite(depth, bad) -> None:
    """A nan or inf coordinate is named, with metal in either layer.

    2026.11.0 passed on the messages of the libraries it calls.
    """
    w = gf.create_world(soil=gf.TwoLayerSoil(rho_1=500.0, rho_2=100.0, h_1=0.5))
    gf.create_electrode(
        w, "strip", name="A", start=(0, 0, depth), end=(5, 0, depth), wire_radius=0.005
    )
    gf.create_source(w, attached_to="A", magnitude=1.0)
    engine = gf.create_engine()
    points = np.array([(1.0, 1.0, 0.0), bad])
    with pytest.raises(ValueError, match="must be finite: point 1"):
        w.solve(engine).potential(points)
    with pytest.raises(ValueError, match="must be finite: point 1"):
        gf.solve_mutual_field(w, engine, ["A"], points)


def _line_minus_point(depth: np.ndarray, x: float, length: float) -> np.ndarray:
    """Mean of ``1/R`` over a horizontal wire minus ``1/R`` of its middle."""
    ends = (
        np.arcsinh((x + 0.5 * length) / depth),
        np.arcsinh((x - 0.5 * length) / depth),
    )
    return (ends[0] - ends[1]) / length - 1.0 / np.hypot(depth, x)


@pytest.mark.parametrize("ratio", [-0.998, -0.6, 0.05, 0.6, 0.967, 0.998])
@pytest.mark.parametrize("length", [0.5, 10.0, 60.0])
def test_finding_4_few_images_stand_for_the_series(ratio, length) -> None:
    """Line minus point potential of the images of a 0.1 m top layer.

    Against the sum of all images, relative to the potential of the points.
    """
    from groundfield.solver._line_kernel import geometric_images

    generation, weight = geometric_images(ratio, 0.2, length)
    assert generation.size <= 60
    m = np.arange(1.0, 20.0 + math.log(1e-16) / math.log(abs(ratio)))[::-1]
    for x in (0.0, 0.4 * length, 3.0 * length):
        few = weight @ _line_minus_point(0.2 * generation, x, length)
        series = np.sum(ratio**m * _line_minus_point(0.2 * m, x, length))
        points = 1.0 / math.hypot(0.2, x) + abs(np.sum(ratio**m / np.hypot(0.2 * m, x)))
        assert abs(few - series) < 1e-6 * points


def test_finding_4_far_images_as_points() -> None:
    """``image_far_field="point"``: the images of 2026.11 blended pair by pair.

    The images of the lower layer against the sparse form of the upper one; the
    wire and its mirror image are exact at every distance.
    """
    from groundfield.solver._line_kernel import image_line_rows

    rng = np.random.default_rng(4)
    soil = gf.TwoLayerSoil(rho_1=500.0, rho_2=100.0, h_1=0.5)
    length = rng.uniform(0.3, 4.0, 12)
    angle = rng.uniform(0.0, math.pi, 12)
    line = LineSegments(
        np.column_stack([rng.uniform(0, 20, (12, 2)), rng.uniform(0.6, 2.0, 12)]),
        length,
        np.column_stack([np.cos(angle), np.sin(angle), np.zeros(12)]),
        np.zeros(12),
    )
    points = np.column_stack([rng.uniform(0, 20, (50, 2)), rng.uniform(0, 0.4, 50)])
    current = [rng.uniform(0.5, 1.0, 12)]
    computed = _kernels._lower_layer_line_correction(
        points, line, current, soil, 1e-7, "point", obs_lower=False, src_lower=True
    )[0]
    rho, _, series = _kernels._lower_layer_images(soil, False, True)
    images = [
        (factor * (-2.0 / 3.0) ** m, m * step, sign)
        for factor, step, sign in series
        for m in range(1, 97)
    ]
    sparse, pair = (
        _kernels._line_field_correction(points, line, current, 1e-7, im, "point")[0]
        for im in (images, None)
    )
    wires = image_line_rows(points, line, [(1.0, 0.0, 1.0), (1.0, 0.0, -1.0)], 1e-7)
    expected = rho / (4.0 * math.pi) * (sparse - pair + wires @ current[0])
    assert computed == pytest.approx(expected, rel=1e-9)


def test_finding_4_equal_layers_at_the_interface() -> None:
    """Two equal layers, wire and field point at one depth, are one soil.

    The images of weight 0 raised ``ZeroDivisionError`` in the first form of
    the correction.
    """
    line = LineSegments(
        np.array([[0.0, 0.0, 1.0]]),
        np.array([4.0]),
        np.array([[1.0, 0.0, 0.0]]),
        np.zeros(1),
    )
    points = np.array([[0.5, 0.3, 1.0], [1.0, 2.0, 0.0]])
    potential = _kernels._lower_layer_field(
        points,
        line.mid,
        np.ones(1, dtype=complex),
        gf.TwoLayerSoil(rho_1=100.0, rho_2=100.0, h_1=1.0),
        1e-3,
        line=line,
    )
    ends = np.array([[-2.0, 0.0, 1.0]]), np.array([[2.0, 0.0, 1.0]])
    exact = segment_potential((100.0, 100.0, 1.0), points, *ends, 1e-9)[:, 0]
    assert potential.real == pytest.approx(exact, rel=1e-5)


# ---------------------------------------------------------------------
# Finding 5: bare conductors through a layer interface
# ---------------------------------------------------------------------


def _lead_world(soil, start, end, pieces) -> gf.World:
    """A bare conductor in ``pieces`` pieces at a ring of 2 m radius."""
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
    return w


def _lead_reference(soil, start, end, n: int = 48) -> float:
    """Impedance in Ω of :func:`_lead_world` from the independent solver."""
    reference = ThinWire(soil)
    reference.ring((0, 0, start[2]), 2.0, 32, 0.005)
    reference.wire(start, end, n, 0.005)
    return reference.solve({0: 1.0})[0]


_DOWN_LEAD = ((2.0, 0.0, 0.8), (2.0, 0.0, 4.0))


@pytest.mark.parametrize(
    ("backend", "soil", "start", "end"),
    [
        ("image", (300.0, 50.0, 1.5), *_DOWN_LEAD),
        ("image", (300.0, 50.0, 1.5), (2.0, 0.0, 0.8), (32.0, 0.0, 2.0)),
        ("image", (30.0, 300.0, 1.5), *_DOWN_LEAD),
        ("mom", (300.0, 50.0, 1.5), *_DOWN_LEAD),
        ("mom", (30.0, 300.0, 1.5), *_DOWN_LEAD),
    ],
    ids=[
        "down-lead 300/50",
        "sloping PEN 300/50",
        "down-lead 30/300",
        "mom down-lead 300/50",
        "mom down-lead 30/300",
    ],
)
@pytest.mark.parametrize("pieces", [1, 2, 3])
def test_finding_5_bare_conductor_through_the_interface(
    backend, soil, start, end, pieces
) -> None:
    """The impedance is right for every piece length.

    A piece through ``h_1`` carried one current density in both layers and
    sat in the layer of its midpoint: -4 % … +68 % here in 2026.11.0, and
    ``mom`` refused it.
    """
    w = _lead_world(soil, start, end, pieces)
    solved = w.solve(gf.create_engine(backend=backend)).input_impedance()[0].real
    assert solved == pytest.approx(_lead_reference(soil, start, end), rel=0.012)


_POINT_FORMS = [
    {"backend": "mom", "kernel": "point"},
    {"backend": "mom_sommerfeld", "kernel": "point"},
    {"kernel": "point"},
]


@pytest.mark.parametrize(
    ("engine_kw", "angle", "pieces", "largest"),
    [
        (_POINT_FORMS[0], 15.0, 1, 0.055),
        (_POINT_FORMS[0], 30.0, 1, 0.045),
        (_POINT_FORMS[0], 90.0, 1, 0.045),
        (_POINT_FORMS[0], 30.0, 6, 0.02),
        (_POINT_FORMS[1], 30.0, 1, 0.045),
        (_POINT_FORMS[2], 30.0, 1, 0.045),
    ],
)
def test_finding_5_point_form_solves_a_sloping_lead(
    engine_kw, angle, pieces, largest
) -> None:
    """A lead from 0.8 m to 4 m is as good at every angle as the vertical one.

    2026.11.0 refused it. With the nodes of the diagonal on a vertical line a
    lead at 30° reads +627 %.
    """
    soil = (1000.0, 30.0, 3.0)
    end = (2.0 + 3.2 / math.tan(math.radians(angle)), 0.0, 4.0)
    w = _lead_world(soil, (2.0, 0.0, 0.8), end, pieces)
    result, record = _recorded(lambda: w.solve(gf.create_engine(**engine_kw)))
    expected = _lead_reference(soil, (2.0, 0.0, 0.8), end, n=16)
    assert abs(result.input_impedance()[0].real / expected - 1.0) < largest
    assert not _of(record, "PointKernelInterfaceWarning")


def _rod_and_pen(soil, z_pen: float, dip: float = 0.0, piece: float = 1.0) -> gf.World:
    """A rod through ``h_1`` (or a rod of 0.5 m and a lead that dips below it).

    Bonded to it: a bare PEN, 20 m, at ``z_pen``.
    """
    h_1 = soil[2]
    w = gf.create_world(soil=gf.TwoLayerSoil(rho_1=soil[0], rho_2=soil[1], h_1=h_1))
    bare = dict(
        wire_radius=0.005, cross_section="from_radius", coupling_to_soil="galvanic"
    )
    length = 0.5 if dip else h_1 - z_pen + 1.5
    gf.create_electrode(
        w, "rod", name="R", position=(0, 0, z_pen), length=length, wire_radius=0.01
    )
    gf.create_junction(w, name="far", position=(20.0, 0.0, z_pen))
    gf.create_conductor(
        w, name="pen", start="R", end="far", discretize_segment_length=piece, **bare
    )
    if dip:
        gf.create_junction(w, name="tip", position=(20.0, 0.0, h_1 + dip))
        gf.create_conductor(
            w, name="c", start="far", end="tip", discretize_segment_length=5.0, **bare
        )
    gf.create_source(w, attached_to="R", magnitude=1.0)
    return w


@pytest.mark.parametrize(("kernel", "largest"), [("line", 0.005), ("point", 0.015)])
@pytest.mark.parametrize(
    ("soil", "z_pen", "dip", "piece"),
    [
        ((300.0, 50.0, 1.2), 0.8, 0.0, 1.0),
        ((30.0, 1000.0, 1.2), 0.8, 0.0, 1.0),
        ((100.0, 50.0, 2.0), 0.7, 0.1, 2.0),
        ((100.0, 300.0, 4.0), 0.7, 0.2, 2.0),
    ],
    ids=["rod 300/50", "rod 30/1000", "dip 100/50", "dip 100/300"],
)
def test_finding_5_horizontal_wire_beside_a_wire_through_the_interface(
    soil, z_pen, dip, piece, kernel, largest
) -> None:
    """A PEN 0.4 m above ``h_1``, and one with a lead that dips below ``h_1``.

    The first two read -12.9 % and +3.1 % with ``mom`` of 2026.11.0. It solved
    the other two, because it did not cut the lead. The cut moves them to the
    cross-layer path, whose vertical line of nodes left the soil at 2 m pieces.
    """
    reference = ThinWire(soil)
    z_rod = z_pen + 0.5 if dip else soil[2] + 1.5
    reference.wire((0, 0, z_pen), (0, 0, z_rod), 10, 0.01)
    reference.wire((0, 0, z_pen), (20, 0, z_pen), 30, 0.005)
    if dip:
        reference.wire((20, 0, z_pen), (20, 0, soil[2] + dip), 7, 0.005)
    w = _rod_and_pen(soil, z_pen, dip, piece)
    engine = gf.create_engine(backend="mom", kernel=kernel)
    solved = w.solve(engine).input_impedance()[0].real
    assert solved == pytest.approx(reference.solve({0: 1.0})[0], rel=largest)


def _strip_near(distance: float, segment_length: float, slope: float = 0.0):
    """``mom`` with points: five segments, the end ``distance`` below ``h_1`` = 5 m."""
    w = gf.create_world(soil=gf.TwoLayerSoil(rho_1=30.0, rho_2=1000.0, h_1=5.0))
    length = 5.0 * segment_length
    near = (0.0, 0.0, 5.0 + distance)
    far = (length * math.sqrt(1.0 - slope**2), 0.0, near[2] + length * slope)
    gf.create_junction(w, name="far", position=far)
    gf.create_electrode(
        w, "ring", name="S", center=(far[0] + 0.5, 0, far[2]), radius=0.5
    )
    gf.create_conductor(w, start="S", end="far")
    gf.create_junction(w, name="near", position=near)
    gf.create_conductor(
        w,
        name="wire",
        start="far",
        end="near",
        wire_radius=0.005,
        cross_section="from_radius",
        coupling_to_soil="galvanic",
        discretize_segment_length=segment_length * 1.0001,
    )
    gf.create_source(w, attached_to="S", magnitude=1.0)
    return w.solve(_point_mom(segment_length))


def test_finding_5_point_form_refuses_a_wire_along_the_interface() -> None:
    """Closer than 0.1 segment lengths, with a length that solves the wire.

    None is named where it would be shorter than five wire radii: the advice of
    2026.11.0 for a wire 1 mm from the interface was 1.67 mm.
    """
    from groundfield.solver.registry import BackendCapabilityError

    with pytest.raises(BackendCapabilityError, match="0.1 segment lengths") as info:
        _strip_near(0.02, 0.5)
    assert "conductor 'wire', segment at z = 5.02 m" in str(info.value)
    finer = float(re.search(r"or segments below ([0-9.]+) m", str(info.value))[1])
    assert 0.19 < finer < 0.02 / 0.1
    assert _strip_near(0.02, finer).input_impedance()[0].real > 0.0
    with pytest.raises(BackendCapabilityError) as info:
        _strip_near(0.001, 0.5)
    assert "segments below" not in str(info.value)
    assert "Use the default kernel (kernel=None or 'line')" in str(info.value)


def test_finding_5_the_advised_length_covers_the_refused_wire_only() -> None:
    """A strip 5 cm above ``h_1`` beside a lead whose pieces end at ``h_1``.

    No length helps a wire that ends at ``h_1``, and none is needed for a steep
    one: the message names the length that solves the strip. 2026.11.0 refused
    the world at that length as well.
    """
    from groundfield.solver.registry import BackendCapabilityError

    w = _lead_world((300.0, 50.0, 1.5), (2.0, 0.0, 0.8), (2.6, 0.0, 2.5), 1)
    gf.create_electrode(
        w, "strip", name="B", start=(0, 5, 1.45), end=(10, 5, 1.45), wire_radius=0.005
    )
    gf.create_conductor(w, start="S", end="B")
    with pytest.raises(BackendCapabilityError, match="electrode 'B'") as info:
        w.solve(_point_mom(1.0))
    finer = float(re.search(r"or segments below ([0-9.]+) m", str(info.value))[1])
    engine = _point_mom(finer)
    expected = w.solve(gf.create_engine()).input_impedance()[0].real
    solved = w.solve(engine).input_impedance()[0].real
    assert solved == pytest.approx(expected, rel=0.02)


@pytest.mark.parametrize("slope", [0.0, 0.1, 0.19, 0.21, 0.5])
def test_finding_5_the_limit_is_continuous_at_the_interface(slope) -> None:
    """A wire that ends at ``h_1``, 1 µm or 1 mm below it gets the same answer."""
    from groundfield.solver.registry import BackendCapabilityError

    solved = []
    for distance in (0.0, 1e-6, 1e-3):
        try:
            solved.append(_strip_near(distance, 1.0, slope).input_impedance()[0].real)
        except BackendCapabilityError:
            solved.append(None)
    assert (None in solved) is (slope < 0.2)
    if slope < 0.2:
        assert solved == [None] * 3
    else:
        assert solved == pytest.approx([solved[0]] * 3, rel=0.005)


def test_finding_5_resistance_is_shared_by_length() -> None:
    """The cut keeps the series resistance and shares it by length.

    A steel wire (50 mΩ/m) in three pieces, the second cut at 1.5 m.
    """
    from groundfield.solver._discretize import _discretize_conductor

    w = _lead_world((300.0, 50.0, 1.5), (2.0, 0.0, 0.8), (6.0, 0.0, 3.8), 3)
    lead = w.conductors[-1].model_copy(
        update={"cross_section": 4e-6, "resistivity": 2e-7}
    )
    whole = _discretize_conductor(lead)[1]
    segments, branches = _discretize_conductor(lead, (1.5, 2.7))
    lengths = np.array([s.length for s in segments])
    cut = 5.0 * np.array([0.7 / 3.0, 1.9 / 3.0])
    ends = np.sort([0.0, 5.0 / 3.0, 10.0 / 3.0, 5.0, *cut])
    assert lengths == pytest.approx(np.diff(ends))
    total = lead.series_resistance
    assert total == pytest.approx(0.25)
    assert sum(b.R for b in branches) == pytest.approx(total)
    assert sum(b.R for b in whole) == pytest.approx(total)
    # half a piece to either side of every midpoint node
    half = 0.5 * total * lengths / 5.0
    expected = np.append(half, 0.0) + np.append(0.0, half)
    assert [b.R for b in branches] == pytest.approx(expected)


def test_finding_5_segment_budget_counts_the_cut() -> None:
    """The prediction and the resource limit follow the solve through the cut."""
    from groundfield.diagnostics import (
        ResourceLimitError,
        check_segment_budget,
        expected_segments,
    )

    w = _lead_world((300.0, 50.0, 1.5), *_DOWN_LEAD, 3)
    engine = gf.create_engine()
    predicted = expected_segments(w, engine)
    assert predicted["per_conductor"] == {"lead": 4}
    solved = w.solve(engine).metadata["n_segments"]
    assert predicted["total"] == solved == check_segment_budget(w, engine, (1.5,))
    limit = max(predicted["total"], predicted["nodal_unknowns"])
    w.solve(gf.create_engine(max_segments=limit))
    with pytest.raises(ResourceLimitError):
        w.solve(gf.create_engine(max_segments=limit - 1))


def test_finding_5_three_layers_fem_names_no_engine_that_refuses() -> None:
    """A lead 5 cm into the second of three layers: ``mom_sommerfeld`` refuses it.

    2026.11.0 solved it with the whole lead in the top layer; the refusal of
    the axisymmetric ``fem`` still named ``mom_sommerfeld`` as the way out. The
    3-D ``fem`` solves it, and the message says so.
    """
    pytest.importorskip("skfem")
    from groundfield.solver import FemOptions

    w = _lead_world((300.0, 50.0, 1.5), (2.0, 0.0, 0.8), (2.0, 0.0, 1.55), 1)
    layers = [(300.0, 1.5), (50.0, 2.0), (100.0, None)]
    w.soil = gf.MultiLayerSoil(layers=[gf.SoilLayer(rho=r, h=h) for r, h in layers])
    with pytest.raises(ValueError, match="n_layers=3 distinct layers") as info:
        w.solve(gf.create_engine(backend="mom_sommerfeld"))
    assert "conductor 'lead'" in str(info.value)
    assert "backend='fem' (3-D model" in str(info.value)
    assert "image_2layer" not in str(info.value)
    engine = gf.create_engine(
        backend="fem", options={"fem": FemOptions(model="axisymmetric")}
    )
    with pytest.raises(ValueError, match="'mom_sommerfeld' refuses this") as info:
        w.solve(engine)
    assert "Use backend=" not in str(info.value)
    assert "conductor 'lead' reaches z = 1.55 m" in str(info.value)


def _rod_and_lead(soil, pieces: int) -> gf.World:
    """A short rod and a bare down-lead beside it, in ``pieces`` pieces."""
    w = gf.create_world(soil=gf.TwoLayerSoil(rho_1=soil[0], rho_2=soil[1], h_1=soil[2]))
    gf.create_electrode(
        w, "rod", name="S", position=(0, 0, 0.1), length=1.0, wire_radius=0.01
    )
    for name, point in zip("ab", _DOWN_LEAD, strict=True):
        gf.create_junction(w, name=name, position=point)
    gf.create_conductor(w, start="S", end="a")
    gf.create_conductor(
        w,
        name="lead",
        start="a",
        end="b",
        wire_radius=0.005,
        cross_section="from_radius",
        coupling_to_soil="galvanic",
        discretize_segment_length=3.2 / pieces * 1.0001,
    )
    gf.create_source(w, attached_to="S", magnitude=1.0)
    return w


def test_finding_5_fem_cuts_the_conductor_at_the_interface() -> None:
    """Every part of a bare conductor is a port of its own in the 3-D ``fem``.

    One port per piece before, with one uniform current for both layers. The
    parts and their series resistances are those of the integral engines.
    """
    from groundfield.solver._pipeline import build_topology, discretise
    from groundfield.solver.fem._network import port_topology

    w = _rod_and_lead((300.0, 50.0, 1.5), 1)
    disc, topo = port_topology(w)
    parts = [s for s in disc.segments if s.conductor_name == "lead"]
    assert [s.length for s in parts] == pytest.approx([0.7, 2.5])
    assert [s.midpoint[2] for s in parts] == pytest.approx([1.15, 2.75])
    integral = build_topology(w, discretise(w, gf.create_engine(), (1.5,)))
    chains = [
        [(b.node_a, b.node_b, b.R) for b in t.distributed_branches]
        for t in (topo, integral)
    ]
    assert chains[0] == chains[1] and len(chains[0]) == 3


@pytest.mark.slow
def test_finding_5_fem_potential_beside_the_conductor() -> None:
    """Surface potential 3 m, 0.7 m and 0.3 m from the lead with one piece.

    The current of the display segment was uniform over both layers: +5.1 /
    -3.4 / -6.7 % in 2026.11.0.
    """
    pytest.importorskip("skfem")
    pytest.importorskip("pyamg")
    from groundfield.diagnostics import expected_segments
    from groundfield.solver import FemOptions

    soil = (1000.0, 30.0, 1.5)
    points = np.array([[5.0, 0.5, 0.0], [2.5, 0.5, 0.0], [2.0, 0.3, 0.0]])
    reference = ThinWire(soil)
    reference.wire((0, 0, 0.1), (0, 0, 1.1), 20, 0.01)
    reference.wire(*_DOWN_LEAD, 48, 0.005)
    impedance = reference.solve({0: 1.0})[0]
    w = _rod_and_lead(soil, 1)
    engine = gf.create_engine(
        backend="fem",
        options={"fem": FemOptions(model="3d", source_radius=0.1, growth=0.7)},
    )
    result = w.solve(engine)
    assert result.input_impedance()[0].real == pytest.approx(impedance, rel=0.005)
    expected = reference.potential(points)
    assert result.potential(points).real == pytest.approx(expected, rel=0.015)
    assert result.metadata["n_segments"] == expected_segments(w, engine)["total"]


@pytest.mark.parametrize(
    ("end", "short"),
    [((2.0, 0.0, 1.55), 1), ((2.0, 0.0, 4.0), 0), ((7.0, 0.0, 2.0), 0)],
)
def test_finding_5_fem_wire_checks_see_the_whole_conductor(end, short) -> None:
    """The cut at the interface is no wire end for the checks of the 3-D model.

    With the parts looked at one by one, the sloping lead is refused (it ends
    in the interface) and the lead that reaches 5 cm into the lower layer
    loses its warning.
    """
    pytest.importorskip("skfem")
    from groundfield.solver.fem._network import port_topology
    from groundfield.solver.fem._solid import short_ends, source_radius
    from groundfield.solver.fem._wires3d import world_pieces

    w = _lead_world((1000.0, 30.0, 1.5), (2.0, 0.0, 0.8), end, 1)
    parts = [s for s in port_topology(w)[0].segments if s.conductor_name]
    assert len(parts) == 2
    model = world_pieces(w, parts)
    hits = short_ends(model, [1.5], np.array([1000.0, 30.0]), 0.06)
    assert len(hits) == short
    engine = gf.create_engine(backend="fem")
    assert source_radius(w, engine, model, [1.5], None, None) == pytest.approx(0.06)


def _lead_model(w: gf.World):
    """The wires of the bare conductor of a world for the 3-D model."""
    from groundfield.solver.fem._network import port_topology
    from groundfield.solver.fem._wires3d import world_pieces

    parts = [s for s in port_topology(w)[0].segments if s.conductor_name]
    model = world_pieces(w, parts)
    model.pieces = [p for p in model.pieces if model.names[p.port] != "S"]
    return model


@pytest.mark.parametrize("pieces", [1, 3])
@pytest.mark.parametrize(
    ("soil", "z", "length", "radius"),
    [
        # 1000/30 Ω·m: from +3 % on at 6 cm a smaller source, at least 1.1 cm,
        # and none where that one still reads 7 % too high
        ((1000.0, 30.0, 1.5), (1.34, 1.66), 3.0, 0.06),  # +1.2 %
        ((1000.0, 30.0, 1.5), (1.46, 1.54), 3.0, 0.020),  # +6.4 %
        ((1000.0, 30.0, 1.5), (1.43, 1.505), 3.0, None),  # +23 %
        ((1000.0, 30.0, 1.5), (1.4999, 1.5001), 3.0, None),
        ((1000.0, 30.0, 1.5), (0.8, 1.55), 2.5, 0.033),  # +3.6 %
        ((1000.0, 30.0, 1.5), (1.30, 1.51), 2.0, 0.011),  # +15 %
        ((1000.0, 30.0, 1.5), (1.30, 1.51), 2.2, 0.011),
        # small contrast, or a short end in the resistive layer: +0.7 % at most
        ((110.0, 100.0, 0.8), (0.75, 0.85), 4.0, 0.06),
        ((200.0, 100.0, 0.8), (0.75, 0.85), 4.0, 0.06),
        ((100.0, 1000.0, 0.8), (0.75, 0.85), 4.0, 0.06),
        ((100.0, 1000.0, 1.5), (0.8, 1.51), 8.0, 0.06),
        ((110.0, 100.0, 1.5), (0.8, 1.51), 8.0, 0.06),
    ],
)
def test_finding_5_fem_sloping_end_gets_a_small_source_or_none(
    soil, z, length, radius, pieces
) -> None:
    """A bare conductor of 5 mm radius that ends a little beyond the interface.

    Its disc feeds a part of the current into the resistive layer. 2026.11.0
    solved each of these in one piece with 6 cm: the errors, against the thin
    wire.
    """
    pytest.importorskip("skfem")
    from groundfield.solver.fem._solid import source_radius

    w = _lead_world(soil, (2.0, 0.0, z[0]), (2.0 + length, 0.0, z[1]), pieces)
    model = _lead_model(w)
    engine = gf.create_engine(backend="fem")

    def taken():
        return source_radius(w, engine, model, [soil[2]], None, None)

    if radius is None:
        with pytest.raises(gf.BackendCapabilityError, match="conductor 'lead'"):
            taken()
    else:
        assert taken() == pytest.approx(radius, rel=0.02)


def test_finding_5_fem_sloping_end_within_the_node_limit() -> None:
    """The smaller source does not cost a world that 2026.11.0 solved.

    A ring of 3 m radius with a lead from 0.8 m to 1.55 m in 1000/30 Ω·m: 3.3 cm
    would need more than 2 million nodes. 2026.11.0 solved it at 6 cm, +0.9 %.
    """
    pytest.importorskip("skfem")
    from groundfield.solver.fem import _solid

    limit = {"finest": 0.036}
    lead = _lead_world((1000.0, 30.0, 1.5), (2.0, 0.0, 0.8), (4.5, 0.0, 1.55), 1)
    model = _lead_model(lead)
    engine = gf.create_engine(backend="fem")
    taken = _solid.source_radius(lead, engine, model, [1.5], None, None, **limit)
    assert taken == 0.036
    (hit,) = _solid.short_ends(model, [1.5], np.array([1000.0, 30.0]), taken)
    assert _solid.STRADDLE_LIMIT < hit.straddling < _solid.STRADDLE_REFUSED
    # no mesh at all: the message names the end
    limit = {"finest": 0.2}
    notes = []
    taken = _solid.source_radius(
        lead, engine, model, [1.5], None, None, notes=notes, **limit
    )
    assert taken == pytest.approx(0.033, rel=0.02)
    assert "ends only 0.05 m beyond" in notes[0]


def test_finding_5_fem_names_the_node_limit_where_it_is_the_cause(monkeypatch) -> None:
    """A lead that ends 5 mm below the interface needs a source of 1.1 … 2 cm.

    That is more than 2 million nodes with two meshes. The refusal named the end
    of the lead only and advised to move it; every option it names now solves.
    Beside a strip in 100 Ω·m concrete, which needs 8 cm, or a wire 1 cm above
    the interface no option does: the message names that reason.
    """
    pytest.importorskip("skfem")
    pytest.importorskip("pyamg")

    def refusal(world, **options) -> str:
        fem = FemOptions(**options)
        with (
            pytest.raises((gf.BackendCapabilityError, ResourceLimitError)) as info,
            warnings.catch_warnings(),
        ):
            warnings.simplefilter("ignore")
            world.solve(gf.create_engine(backend="fem", options={"fem": fem}))
        return str(info.value)

    lead = ((1000.0, 30.0, 1.5), (2.0, 0.0, 0.8), (4.5, 0.0, 1.505), 1)
    encased = _encased_strip_and_lead((1000.0, 30.0), 1.505, concrete=1000.0)
    gf.create_electrode(encased, "strip", name="G", start=(0, 0, 0.8), end=(0, 10, 0.8))
    for w in (_lead_world(*lead), encased):
        text = refusal(w)
        assert "ends only 0.005 m beyond" in text
        limit = int(re.search(r"raise max_nodes_3d to (\d+)", text)[1])
        assert limit < 20_000_000 and "or set extrapolate=False" in text
        for options in ({"max_nodes_3d": limit}, {"extrapolate": False}):
            assert 0.0109 < _radius_taken(monkeypatch, w, **options) < 0.021
    assert "or set extrapolate" not in refusal(w, extrapolate=False, max_nodes_3d=1000)

    text = refusal(_encased_strip_and_lead((1000.0, 30.0), 1.51))
    assert re.search(r"A source radius of 0\.08\d* m would do, but", text)
    w = _lead_world(*lead)
    gf.create_electrode(w, "strip", name="H", start=(-3, 0, 1.49), end=(-6, 0, 1.49))
    other = refusal(w)
    assert "electrode 'H' lies too close to the layer interface" in other
    assert "max_nodes_3d" not in text + other


@pytest.mark.parametrize(
    ("depths", "expected"),
    [
        ((0.8, 1.42, 1.54, 1.60), 0),  # +0.4 % at 3.2 cm, was refused
        ((0.8, 1.42, 1.54, 1.54, 1.54), 0),
        ((0.8, 1.2, 1.51, 1.55, 1.60, 1.65), 0),
        ((0.8, 1.42, 1.54, 1.42, 1.42, 1.42), 1),  # back up into 1000 Ω·m
        ((0.8, 1.2, 1.51), 1),
    ],
)
def test_finding_5_fem_a_cable_by_route_points_has_no_short_end(
    depths, expected
) -> None:
    """One conductor per span of 2 m, h_1 = 1.5 m, 1000/30 Ω·m.

    Only the next span counted as what the current goes on into, so the first
    bend below the interface was the short end of a long cable.
    """
    pytest.importorskip("skfem")
    from groundfield.solver.fem._solid import short_ends
    from groundfield.solver.fem._wires3d import WireModel, WirePiece

    points = [np.array([2.0 * k, 0.0, z]) for k, z in enumerate(depths)]
    pieces = [
        WirePiece(k, a, b, 0.005, 0.0)
        for k, (a, b) in enumerate(zip(points[:-1], points[1:], strict=True))
    ]
    model = WireModel(tuple(f"K{k}" for k in range(len(pieces))), pieces)
    hits = short_ends(model, [1.5], np.array([1000.0, 30.0]), 0.06)
    assert (len(hits) > 0) == bool(expected)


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
    600 1/m. The impedance of this conductor in one piece is that of 2026.11.0
    to 1e-9.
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


def _wire_at_interface(
    rho_1: float, rho_2: float, h_1: float, length: float, f: float
) -> complex:
    r"""Earth return of a straight wire at ``h_1`` less that of free space, in Ω.

    $\frac{j\omega\mu_0}{4\pi}\int_0^\infty \bigl[\frac{2\lambda}{Y_1 + u_2}
    - 1\bigr] \iint J_0(\lambda|s - s'|)\,\mathrm ds\,\mathrm ds'\,
    \mathrm d\lambda$ with the admittance $Y_1$ of the upper layer and the air
    above it, seen from the interface.
    """
    from scipy.special import itj0y0, j0, j1, struve

    omega_mu = 2.0 * math.pi * f * 4e-7 * math.pi
    p = math.sqrt(omega_mu / min(rho_1, rho_2))
    edges = np.geomspace(1e-8 / length, 2e4 * p, 200)
    edges = np.unique(
        np.concatenate([edges, np.arange(0.0, edges[-1], 2.0 * math.pi / length)])
    )
    node, weight = np.polynomial.legendre.leggauss(16)
    half = 0.5 * np.diff(edges)[:, None]
    lam = (0.5 * (edges[:-1] + edges[1:])[:, None] + half * node).ravel()
    u_1, u_2 = (np.sqrt(lam**2 + 1j * omega_mu / rho) for rho in (rho_1, rho_2))
    tanh = np.tanh(u_1 * h_1)
    y_1 = u_1 * (lam + u_1 * tanh) / (u_1 + lam * tanh)
    x = lam * length
    inner = x * j0(x) + 0.5 * math.pi * x * (
        j1(x) * struve(0, x) - j0(x) * struve(1, x)
    )
    small = x < 50.0
    inner[small] = itj0y0(x[small])[0]
    double = 2.0 * (inner - j1(x)) * length / lam
    flat = x < 1e-4
    double[flat] = length**2
    total = (half * weight).ravel() @ ((2.0 * lam / (y_1 + u_2) - 1.0) * double)
    return 1j * omega_mu / (4.0 * math.pi) * total


@pytest.mark.parametrize("rho", [(1000.0, 1.0), (300.0, 100.0)])
def test_finding_9_conductor_in_pieces_at_the_interface(rho) -> None:
    """30 m in 12 pieces at ``h_1``, 1 kHz, against an independent integral.

    2026.11.0 is 5.3e-7 of the impedance off in 1000 / 1 Ω·m (the per-pair
    rule: the fine grid of a block longer than 27 m exceeds the node budget).
    """
    from groundfield.coupling import sommerfeld_inductance as si
    from groundfield.coupling.inductance import build_inductance_matrix

    x = np.linspace(0.0, 30.0, 13)
    ends = np.array(
        [[[a, 0, 0.7], [b, 0, 0.7]] for a, b in zip(x, x[1:], strict=False)]
    )
    omega = 2000.0 * math.pi
    correction = si.build_sommerfeld_correction_matrices(
        ends,
        omegas=[omega],
        earth=si.LayeredEarth(rho, (0.7,)),
        image="none",
        method="tabulated",
    )[0].sum()
    free = 1j * omega * build_inductance_matrix(ends, np.full(12, 0.005), image="none")
    exact = _wire_at_interface(*rho, 0.7, 30.0, 1000.0)
    assert abs(correction - exact) < 5e-8 * abs(free.sum() + exact)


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

    Of these 112 cases 14 were wrong (50 Hz and below, up to 1 m apart), by
    4 % … 5.5 % or by 300 orders of magnitude, because the adaptive quadrature
    missed the slowly decaying tail.
    """
    for z in (0.05, 0.3, 0.7, 1.2):
        for x in (0.02, 0.05, 0.1, 0.3, 1.0, 5.0, 30.0):
            value = pollaczek_mutual_impedance(
                100.0, 100.0, 10.0, f, depth_i=z, depth_j=z, separation=x
            )
            assert abs(value / _homogeneous_pollaczek(100.0, f, z, x) - 1.0) < 1e-9


def _upper_layer_pollaczek(
    rho_1: float, rho_2: float, h_1: float, f: float, z: float, x: float
) -> complex:
    r"""Mutual impedance per metre of two wires at depth ``z < h_1``.

    $\frac{j\omega\mu_0}{2\pi}[K_0(\gamma_1 x) + \int_0^\infty
    (\frac{2}{Y_a + Y_b} - \frac{1}{u_1}) \cos(\lambda x)\,\mathrm d\lambda]$ with
    the admittances $Y$ seen from the wires, up to the air and down to layer 2.
    """
    from scipy.special import kv

    omega_mu = 2.0 * math.pi * f * 4e-7 * math.pi
    top = 45.0 / (2.0 * min(z, h_1 - z))
    edges = np.concatenate(
        [[0.0], np.geomspace(1e-9, top, 400), np.arange(1.0, top * x) / x]
    )
    edges = np.unique(edges)
    node, weight = np.polynomial.legendre.leggauss(12)
    half = 0.5 * np.diff(edges)[:, None]
    lam = 0.5 * (edges[:-1] + edges[1:])[:, None] + half * node
    u_1, u_2 = (np.sqrt(lam**2 + 1j * omega_mu / rho) for rho in (rho_1, rho_2))
    up, down = np.tanh(u_1 * z), np.tanh(u_1 * (h_1 - z))
    total = u_1 * (lam + u_1 * up) / (u_1 + lam * up)
    total += u_1 * (u_2 + u_1 * down) / (u_1 + u_2 * down)
    rest = (2.0 / total - 1.0 / u_1) * np.cos(lam * x)
    head = kv(0, np.sqrt(1j * omega_mu / rho_1) * x)
    return 1j * omega_mu / (2.0 * math.pi) * (head + np.sum(half * weight * rest))


@pytest.mark.parametrize(
    ("rho", "f", "z", "x"),
    [
        ((1000.0, 1000.0), 150.0, 0.05, 0.1),
        ((1000.0, 1000.0), 1.0, 0.7, 3.0),
        ((1000.0, 10.0), 50.0, 0.05, 0.1),
        ((10.0, 1000.0), 1.0, 0.7, 0.3),
    ],
)
def test_finding_11_other_soils(rho, f, z, x) -> None:
    """Resistive and two-layer soil: also wrong at 150 Hz and 3 m apart.

    The first case was 5 % off in 2026.11.0, the others 300 orders of
    magnitude (upper layer of 1 m).
    """
    value = pollaczek_mutual_impedance(*rho, 1.0, f, depth_i=z, depth_j=z, separation=x)
    assert abs(value / _upper_layer_pollaczek(*rho, 1.0, f, z, x) - 1.0) < 1e-9


@pytest.mark.parametrize("rho", [(100.0, 100.0), (300.0, 50.0)])
def test_finding_11_far_wires_need_few_nodes(rho, monkeypatch) -> None:
    """10 kHz, 5 km apart: 120 values of the spectrum instead of millions."""
    from groundfield.references import pollaczek

    sizes = []
    original = pollaczek._two_layer_amplitude

    def counting(lam, *args):
        sizes.append(np.size(lam))
        return original(lam, *args)

    monkeypatch.setattr(pollaczek, "_two_layer_amplitude", counting)
    value = pollaczek_mutual_impedance(
        *rho, 1.5, 1e4, depth_i=0.7, depth_j=0.7, separation=5e3
    )
    assert sum(sizes) <= 200
    assert abs(value / _upper_layer_pollaczek(*rho, 1.5, 1e4, 0.7, 5e3) - 1.0) < 1e-8


# ---------------------------------------------------------------------
# Finding 10: three-dimensional fem
# ---------------------------------------------------------------------


def _encased_strip(rho: float, concrete: float = 100.0) -> gf.World:
    """3 m strip of 10 mm diameter in 5 cm of ``concrete`` in Ω·m."""
    w = gf.create_world(soil=gf.HomogeneousSoil(rho=rho))
    gf.create_electrode(
        w,
        "strip",
        name="F",
        start=(0, 0, 0.8),
        end=(3, 0, 0.8),
        wire_radius=0.055,
        concrete_shell_coefficient_ohm_m=gf.concrete_shell_coefficient(
            concrete, 0.005, 0.05
        ),
    )
    gf.create_source(w, attached_to="F", magnitude=1.0)
    return w


def _encased_strip_and_lead(rhos, depth: float, concrete: float = 100.0) -> gf.World:
    """The strip in the upper of two layers, a bare lead ends in the lower one."""
    w = _encased_strip(rhos[0], concrete)
    w.soil = gf.TwoLayerSoil(rho_1=rhos[0], rho_2=rhos[1], h_1=1.5)
    gf.create_junction(w, name="a", position=(3, 0, 0.8))
    gf.create_junction(w, name="b", position=(5.5, 0, depth))
    gf.create_conductor(w, start="F", end="a")
    gf.create_conductor(
        w,
        start="a",
        end="b",
        wire_radius=0.005,
        cross_section="from_radius",
        coupling_to_soil="galvanic",
        discretize_segment_length=2.7,
    )
    return w


class _Meshing(Exception):
    """Raised instead of refining the mesh: every check before it has passed."""


def _radius_taken(monkeypatch, world, **options) -> float:
    """Source radius in m that the 3-D model takes for ``world``, without a solve."""
    from groundfield.solver import FemOptions
    from groundfield.solver.fem import _mesh3d

    def stop(mesh, samples, h_w, growth, r_core, **kwargs):
        raise _Meshing(r_core)

    monkeypatch.setattr(_mesh3d, "refine_towards", stop)
    engine = gf.create_engine(
        backend="fem", options={"fem": FemOptions(model="3d", **options)}
    )
    with pytest.raises(_Meshing) as info, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        world.solve(engine)
    return float(info.value.args[0])


@pytest.mark.parametrize(
    ("rho", "shell", "radius"),
    [
        (500.0, None, 0.064),
        (1000.0, None, 0.081),
        (3000.0, None, 0.095),
        (1000.0, 3e-7, 0.105),
        (1000.0, 1e-6, 0.105),
    ],
)
def test_finding_10_encased_wire_in_resistive_soil(rho, shell, radius) -> None:
    """The 3-D model solves an encased strip of 3 m like the thin wire.

    From 460 Ω·m on, and for a shell of next to no resistance (in Ω·m), it
    raised a bare ``ValueError`` after meshing: the source lay inside the shell.
    """
    pytest.importorskip("skfem")
    pytest.importorskip("pyamg")
    from groundfield.solver import FemOptions

    w = _encased_strip(rho)
    strip = w.electrodes[0]
    if shell is not None:
        strip.concrete_shell_coefficient_ohm_m = shell
    shell = strip.concrete_shell_coefficient_ohm_m
    result = w.solve(
        gf.create_engine(backend="fem", options={"fem": FemOptions(growth=1.0)})
    )
    reference = ThinWire((rho,))
    reference.wire(strip.start, strip.end, 60, strip.wire_radius, shell=shell)
    impedance = reference.solve({0: 1.0})[0]
    assert result.metadata["fem_source_radius"] == pytest.approx(radius, abs=1e-3)
    assert result.input_impedance()[0].real == pytest.approx(impedance, rel=0.006)


def test_finding_10_too_small_a_source_radius_is_explained(monkeypatch) -> None:
    """A requested radius inside the shell names a larger one, and that works."""
    pytest.importorskip("skfem")
    pytest.importorskip("pyamg")
    from groundfield.solver import FemOptions

    engine = gf.create_engine(
        backend="fem", options={"fem": FemOptions(source_radius=0.06)}
    )
    with pytest.raises(ValueError, match="concrete shell") as info:
        _encased_strip(1000.0).solve(engine)
    advised = float(re.search(r"source_radius >= ([\d.]+) m", str(info.value))[1])
    assert advised == pytest.approx(0.0812, abs=2e-4)
    taken = _radius_taken(monkeypatch, _encased_strip(1000.0), source_radius=advised)
    assert taken == advised


def test_finding_10_source_radius_for_an_encased_wire_and_a_sloping_end(
    monkeypatch,
) -> None:
    """The shell needs 8.1 cm, a bare lead that ends 5 cm deep in 30 Ω·m less.

    The default took 8.1 cm; the same radius on request was refused, although a
    smaller one is refused with the advice to use it. In 300 Ω·m a shell of
    1000 Ω·m concrete couples from 1.1 cm on: the radius is that of the lead.
    """
    pytest.importorskip("skfem")
    pytest.importorskip("pyamg")
    from groundfield.solver import FemOptions

    w = _encased_strip_and_lead((300.0, 10.0), 1.55, concrete=1000.0)
    for requested, expected in ((None, 0.0378), (0.05, 0.0378), (0.02, 0.02)):
        taken = _radius_taken(monkeypatch, w, source_radius=requested)
        assert taken == pytest.approx(expected, rel=5e-3)

    w = _encased_strip_and_lead((1000.0, 30.0), 1.55)
    default = _radius_taken(monkeypatch, w)
    engine = gf.create_engine(
        backend="fem", options={"fem": FemOptions(source_radius=0.06)}
    )
    with pytest.raises(ValueError, match="concrete shell") as info:
        w.solve(engine)
    advised = float(re.search(r"source_radius >= ([\d.]+) m", str(info.value))[1])
    for requested in (advised, 0.09):
        taken = _radius_taken(monkeypatch, w, source_radius=requested)
        assert taken == pytest.approx(default, rel=2e-3)


@pytest.mark.parametrize(
    ("rhos", "shell_radius", "radius"),
    [
        ((200.0, 20.0), 0.15, 0.060),
        ((1000.0, 100.0), 0.15, 0.202),
        ((1000.0, 100.0), 0.055, 0.081),
    ],
)
def test_finding_10_encased_wire_enlarges_the_source_no_more_than_needed(
    monkeypatch, rhos, shell_radius, radius
) -> None:
    """The source radius that an encased ring of 0.6 m radius needs.

    One radius serves the whole world, and bare rods near an interface err the
    more the larger it is. As wide as the shell it is 27.6 and 10.1 cm. In
    1000 Ω·m 2026.11.0 raised a bare ``ValueError`` after meshing.
    """
    pytest.importorskip("skfem")
    pytest.importorskip("pyamg")
    w = gf.create_world(soil=gf.TwoLayerSoil(rho_1=rhos[0], rho_2=rhos[1], h_1=1.0))
    gf.create_electrode(
        w,
        "ring",
        name="F",
        center=(0, 0, 0.5),
        radius=0.6,
        wire_radius=shell_radius,
        concrete_shell_coefficient_ohm_m=gf.concrete_shell_coefficient(
            100.0, 0.005, shell_radius - 0.005
        ),
    )
    gf.create_source(w, attached_to="F", magnitude=1.0)
    assert _radius_taken(monkeypatch, w) == pytest.approx(radius, abs=1e-3)


def test_finding_10_large_encased_world_is_refused_at_once(monkeypatch) -> None:
    """The node limit comes before the search for the source radius.

    The search looked at every axial point up to eight times first and took
    seven times as long as 2026.11.0 to refuse a mesh of 30 m x 30 m.
    """
    pytest.importorskip("skfem")
    pytest.importorskip("pyamg")
    from groundfield.diagnostics import ResourceLimitError
    from groundfield.solver.fem import _solid

    def searched(*args):
        raise AssertionError("evaluated the axial points of a refused world")

    monkeypatch.setattr(_solid, "radial_resistance", searched)
    w = _encased_strip(1000.0)
    w.electrodes[0].end = (100.0, 0.0, 0.8)
    with pytest.raises(ResourceLimitError, match="max_nodes_3d"):
        w.solve(gf.create_engine(backend="fem"))


def test_finding_10_star_of_encased_arms_takes_a_radius_that_fits(monkeypatch) -> None:
    """Twelve arms of 1 m in 100 Ω·m need more than the 6 cm of a straight wire.

    The corrections of the arms add up at the centre: 2026.11.0 raised a bare
    ``ValueError`` after meshing.
    """
    pytest.importorskip("skfem")
    pytest.importorskip("pyamg")
    w = gf.create_world(soil=gf.HomogeneousSoil(rho=100.0))
    gf.create_electrode(
        w,
        "star",
        name="F",
        center=(0, 0, 0.8),
        n_arms=12,
        arm_length=1.0,
        wire_radius=0.055,
        concrete_shell_coefficient_ohm_m=gf.concrete_shell_coefficient(
            100.0, 0.005, 0.05
        ),
    )
    gf.create_source(w, attached_to="F", magnitude=1.0)
    assert 0.06 < _radius_taken(monkeypatch, w) < 0.101


@pytest.mark.parametrize("requested", [0.06, 0.101, None])
def test_finding_10_no_source_radius_is_advised_where_none_fits(requested) -> None:
    """Encased strip in 3000 Ω·m with a wire close below the surface.

    The refusal names the wire that limits the radius, not a radius that is
    refused as well. (2026.11.0: a bare ``ValueError`` after meshing.)
    """
    pytest.importorskip("skfem")
    pytest.importorskip("pyamg")
    from groundfield.solver import FemOptions

    w = _encased_strip(3000.0)
    gf.create_electrode(w, "ring", name="G", center=(8, 0, 0.08), radius=0.5)
    engine = gf.create_engine(
        backend="fem", options={"fem": FemOptions(source_radius=requested)}
    )
    with pytest.raises(gf.BackendCapabilityError) as info:
        w.solve(engine)
    text = str(info.value)
    assert "electrode 'G' lies too close to the soil surface (0.08 m)" in text
    assert "limited to 0.064 m" in text and "Use source_radius" not in text


@pytest.mark.parametrize(
    ("wire_radius", "expected"), [(0.027, 0.06), (0.030, 0.0662), (0.050, 0.1103)]
)
def test_finding_10_thick_bare_wires_solve_by_default(
    monkeypatch, wire_radius, expected
) -> None:
    """A bare rod thicker than 27.2 mm radius takes 2.205 wire radii.

    2026.11.0 took 2.2 and refused it, "too close to the soil surface".
    """
    pytest.importorskip("skfem")
    pytest.importorskip("pyamg")
    w = gf.create_world(soil=gf.HomogeneousSoil(rho=100.0))
    gf.create_electrode(
        w, "rod", name="A", position=(0, 0, 0), length=1.5, wire_radius=wire_radius
    )
    gf.create_source(w, attached_to="A", magnitude=1.0)
    assert _radius_taken(monkeypatch, w) == pytest.approx(expected, abs=1e-4)
    if wire_radius > 0.027:
        given = 2.205 * wire_radius
        assert _radius_taken(monkeypatch, w, source_radius=given) == given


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
    assert "resistance of the whole straight wire" in hits[0]
    assert "wrong layer" not in hits[0]  # the disc of a vertical rod is horizontal
    error = (
        solved["3d"].input_impedance()[0].real
        / solved["axisymmetric"].input_impedance()[0].real
        - 1.0
    )
    assert 0.02 < error < 0.04
    quoted = float(re.search(r"about ([\d.]+) % too high", hits[0])[1])
    assert quoted == pytest.approx(100.0 * error, abs=0.4)


def test_finding_10_advised_source_radius_silences_the_warning(monkeypatch) -> None:
    """The radius the warning names is accepted, and the end no longer warns.

    2 cm of an 8 mm rod in 1000/30 Ω·m: +6.7 % at 6 cm, +0.5 % at the advised
    1.77 cm. No radius is named where a thicker rod of the world keeps the
    error above 1 %, or where the mesh would have more than 2 million nodes,
    and no smaller one is suggested where half the radius is not possible.
    """
    pytest.importorskip("skfem")
    pytest.importorskip("pyamg")
    from groundfield.solver.fem import _solid

    seen = []
    monkeypatch.setattr(
        _solid, "_warn_short_ends", lambda *args: seen.append(args[2:4])
    )
    for tip in (1.47, 1.50, 1.55):
        w, _ = _rod_model(tip)
        seen.clear()
        assert _radius_taken(monkeypatch, w) == 0.06
        ((advised, _),) = seen
        assert 0.0176 < advised < 0.06
        seen.clear()
        assert _radius_taken(monkeypatch, w, source_radius=advised) == advised
        assert not seen
    for kind, geometry, finer in (
        ("rod", {"position": (3, 0, 0), "length": 1.0, "wire_radius": 0.02}, False),
        ("ring", {"center": (0, 0, 0.8), "radius": 2.0, "wire_radius": 0.005}, True),
        ("ring", {"center": (0, 0, 0.8), "radius": 5.0, "wire_radius": 0.005}, False),
    ):
        w, _ = _rod_model(1.47)
        gf.create_electrode(w, kind, name="B", **geometry)
        seen.clear()
        assert _radius_taken(monkeypatch, w) == 0.06
        assert seen == [(None, finer)]


@pytest.mark.parametrize(
    ("tip", "rhos", "expected"),
    [
        (1.50, (1000.0, 30.0), 1),
        (1.60, (1000.0, 30.0), 1),  # +1.2 %
        (1.65, (1000.0, 30.0), 0),  # +0.96 %
        (1.455, (1000.0, 30.0), 0),  # within a wire radius: the thin-wire check
        (1.40, (1000.0, 30.0), 0),
        (1.50, (30.0, 1000.0), 0),  # into the more resistive layer
        (1.50, (100.0, 30.0), 0),  # contrast of 3.3: 0.6 %
        (1.47, (145.0, 30.0), 1),  # contrast of 4.8: +1.5 % for 2 cm
    ],
)
def test_finding_10_which_rod_ends_are_short(tip, rhos, expected) -> None:
    """The rule of the warning without a solve: an estimated error of 1 %."""
    pytest.importorskip("skfem")
    from groundfield.solver.fem._solid import short_ends

    _, model = _rod_model(tip)
    assert len(short_ends(model, [1.45], np.array(rhos), 0.06)) == expected


@pytest.mark.parametrize(
    ("contrast", "above", "length", "source", "measured"),
    [
        (3.0, 0.5, 0.02, 0.06, 1.93),
        (5.0, 1.45, 0.02, 0.06, 1.50),
        (10.0, 0.5, 0.05, 0.06, 2.63),
        (10.0, 1.45, 0.10, 0.06, 1.15),
        (30.0, 1.45, 0.02, 0.06, 6.16),
        (30.0, 1.45, 0.15, 0.06, 1.13),
        (33.333, 1.45, 0.05, 0.033, 1.68),
        (33.333, 1.45, 0.30, 0.12, 1.06),
        (33.333, 0.5, 0.15, 0.20, 3.51),
    ],
)
def test_finding_10_size_of_the_short_end_error(
    contrast, above, length, source, measured
) -> None:
    """Estimated against measured error in % of rods with a short end.

    ``measured``: the 3-D against the axisymmetric model, 8 mm rod from the
    surface through ``above`` m of the upper layer, 30 Ω·m below.
    """
    pytest.importorskip("skfem")
    from groundfield.solver.fem._solid import short_ends
    from groundfield.solver.fem._wires3d import WireModel, WirePiece

    piece = WirePiece(0, np.zeros(3), np.array([0, 0, above + length]), 0.008, 0.0)
    model = WireModel(("A",), [piece])
    (hit,) = short_ends(model, [above], np.array([30.0 * contrast, 30.0]), source)
    assert hit.distance == pytest.approx(length)
    assert hit.fitted
    assert 100.0 * hit.error == pytest.approx(measured, rel=0.25)


@pytest.mark.parametrize(
    ("rhos", "depths", "start", "end", "radius", "measured"),
    [
        # rods from the surface through thin conductive topsoil
        ((30.0, 1000.0), (0.05,), (0, 0, 0), (0, 0, 2.0), 0.008, 0.02),
        ((100.0, 1000.0), (0.05,), (0, 0, 0), (0, 0, 2.0), 0.008, 0.02),
        # through a thin middle layer into a conductive layer
        ((1000.0, 100.0, 30.0), (1.40, 1.45), (0, 0, 0), (0, 0, 1.50), 0.008, 2.55),
        ((1000.0, 60.0, 30.0), (1.40, 1.43), (0, 0, 0), (0, 0, 1.46), 0.008, 3.45),
        ((1000.0, 30.0, 29.0), (1.45, 1.47), (0, 0, 0), (0, 0, 1.49), 0.008, 3.66),
        # most of the current leaves in the conductive top layer
        ((50.0, 1000.0, 30.0), (2.0, 2.3), (0, 0, 0), (0, 0, 2.35), 0.008, 0.17),
        # a head in topsoil, in the reach of the surface and deeper
        ((30.0, 1000.0), (0.1,), (0, 0, 0.02), (0, 0, 2.0), 0.008, 0.37),
        ((30.0, 1000.0), (0.1,), (0, 0, 0.05), (0, 0, 2.0), 0.008, 1.14),
        # the current leaves in a thin conductive layer, not at the end
        ((1000.0, 20.0, 100.0), (1.0, 1.04), (0, 0, 0), (0, 0, 1.10), 0.008, 0.26),
        ((1000.0, 20.0, 1000.0), (1.0, 1.05), (0, 0, 0), (0, 0, 1.04), 0.008, -0.59),
        # a thin wire
        ((1000.0, 30.0), (1.45,), (0, 0, 0), (0, 0, 1.50), 0.002, 2.05),
        # sloping leads, against the thin wire
        ((1000.0, 30.0), (1.45,), (0, 0, 0.8), (2.5, 0, 1.47), 0.005, 9.5),
        ((1000.0, 30.0), (1.45,), (0, 0, 0.8), (2.5, 0, 1.50), 0.005, 4.0),
        ((1000.0, 30.0), (1.45,), (0, 0, 0.8), (2.5, 0, 1.70), 0.005, 0.8),
        ((1000.0, 30.0), (1.45,), (0, 0, 0.8), (0.7, 0, 1.50), 0.005, 4.5),
    ],
)
def test_finding_10_short_ends_outside_the_fit_warn_without_a_size(
    rhos, depths, start, end, radius, measured
) -> None:
    """Every end with a measured error of 1 % or more warns, no other one does.

    ``measured`` in %: the 3-D model with a source radius of 6 cm against the
    axisymmetric model or, for the sloping leads, the thin wire. The message
    names no size and no radius, which it does for vertical rods in two layers.
    """
    pytest.importorskip("skfem")
    from groundfield.solver.fem._solid import _warn_short_ends, short_ends
    from groundfield.solver.fem._wires3d import WireModel, WirePiece

    piece = WirePiece(0, np.array(start, float), np.array(end, float), radius, 0.0)
    hits = short_ends(WireModel(("A",), [piece]), list(depths), np.array(rhos), 0.06)
    assert len(hits) == (measured >= 1.0)
    if hits:
        two_layers = len(depths) == 1
        _, record = _recorded(
            lambda: _warn_short_ends(hits, 0.06, None, True, two_layers)
        )
        (text,) = _of(record, "InterfaceContactWarning")
        assert ("backend='mom' or 'image_2layer'" in text) == (
            two_layers and end[0] > 0
        )
        size = "10 % or more" if measured > 8.0 else "some per cent"
        assert f"can come out {size} too high" in text
        assert "source_radius =" not in text
        assert "a smaller FemOptions.source_radius" in text


def test_finding_10_encased_strip_in_the_interface_is_refused() -> None:
    """A strip exactly at ``h_1`` leaves no room for the smoothed source.

    It ended in a ``ZeroDivisionError``; 2026.11.0 refused it as well.
    """
    pytest.importorskip("skfem")
    pytest.importorskip("pyamg")
    w = _encased_strip(300.0)
    w.soil = gf.TwoLayerSoil(rho_1=300.0, rho_2=100.0, h_1=0.8)
    with pytest.raises(gf.BackendCapabilityError, match="too close to the layer"):
        w.solve(gf.create_engine(backend="fem"))


@pytest.mark.parametrize(
    ("rho_1", "h_1", "tip", "shell_radius", "source"),
    [
        (1000.0, 1.0, 1.1, 0.055, 0.081),  # +0.2 %
        (1000.0, 3.0, 4.0, 0.15, 0.200),  # -0.2 %
    ],
)
def test_finding_10_encased_ends_do_not_warn(
    rho_1, h_1, tip, shell_radius, source
) -> None:
    """Rod with a bar of 5 mm in 100 Ω·m concrete, 100 Ω·m below ``h_1``.

    The errors are those of the 3-D against the axisymmetric model. The estimate
    for bare wires, 1.9 % for the first rod, does not hold for them.
    """
    pytest.importorskip("skfem")
    from groundfield.solver.fem._solid import short_ends
    from groundfield.solver.fem._wires3d import WireModel, WirePiece

    shell = gf.concrete_shell_coefficient(100.0, 0.005, shell_radius - 0.005)
    piece = WirePiece(0, np.zeros(3), np.array([0, 0, tip]), shell_radius, shell)
    model = WireModel(("A",), [piece])
    assert not short_ends(model, [h_1], np.array([rho_1, 100.0]), source)


_BAR = {"wire_radius": 0.008}


@pytest.mark.parametrize(
    ("soil", "wires", "expected"),
    [
        # a rod cut at the interface, or above it, has the same short end
        (
            (1000.0, 30.0, 1.45),
            [
                ("rod", {"position": (0, 0, 0), "length": 1.45}),
                ("rod", {"position": (0, 0, 1.45), "length": 0.05}),
            ],
            [("W1", 0.05)],
        ),
        (
            (1000.0, 30.0, 1.45),
            [
                ("rod", {"position": (0, 0, 0), "length": 1.47}),
                ("rod", {"position": (0, 0, 1.47), "length": 0.03}),
            ],
            [("W1", 0.05)],
        ),
        # the rod goes on below: no end
        (
            (1000.0, 30.0, 1.45),
            [
                ("rod", {"position": (0, 0, 0), "length": 1.47}),
                ("rod", {"position": (0, 0, 1.47), "length": 1.0}),
            ],
            [],
        ),
        # lands on the middle of a strip, and on a ring between its vertices
        (
            (1000.0, 30.0, 1.45),
            [
                ("rod", {"position": (0, 0, 0), "length": 1.55}),
                ("strip", {"start": (-1.5, 0, 1.55), "end": (1.5, 0, 1.55)}),
            ],
            [],
        ),
        (
            (1000.0, 30.0, 1.45),
            [
                (
                    "rod",
                    {
                        "position": (
                            5.0 * math.cos(math.radians(0.5)),
                            5.0 * math.sin(math.radians(0.5)),
                            0,
                        ),
                        "length": 1.55,
                    },
                ),
                ("ring", {"center": (0, 0, 1.55), "radius": 5.0}),
            ],
            [],
        ),
        # rod heads at an inner crossing and at a corner of a mesh
        (
            (30.0, 1000.0, 0.9),
            [
                ("mesh", {"corner": (0, 0, 0.8), "size": (2.0, 2.0), "spacing": 1.0}),
                ("rod", {"position": (1, 1, 0.8), "length": 1.5}),
                ("rod", {"position": (0, 0, 0.8), "length": 1.5}),
            ],
            [],
        ),
        # a rod head 5 cm above the interface, in the conductive upper layer
        (
            (30.0, 1000.0, 1.0),
            [("rod", {"position": (0, 0, 0.95), "length": 2.05})],
            [("W0", 0.05)],
        ),
        # through a thin conductive layer into the resistive one below, and
        # an end within a conductive middle layer
        (
            (1000.0, 30.0, 1000.0, 1.40, 0.05),
            [("rod", {"position": (0, 0, 0), "length": 1.50})],
            [],
        ),
        (
            (1000.0, 30.0, 1000.0, 1.40, 0.15),
            [("rod", {"position": (0, 0, 0), "length": 1.50})],
            [("W0", 0.10)],
        ),
    ],
)
def test_finding_10_where_a_wire_ends(soil, wires, expected) -> None:
    """Which wires end a short way beyond an interface, without a solve.

    A rod cut at the interface has the short end of the whole rod (+3.1 % for
    5 cm in 1000/30 Ω·m); a rod that ends on another wire has none, nor has
    one through a thin conductive layer (-0.3 % for 5 cm of 30 Ω·m).
    """
    pytest.importorskip("skfem")
    from groundfield.solver.fem._solid import short_ends
    from groundfield.solver.fem._wires3d import world_pieces

    n = (len(soil) + 1) // 2
    w = gf.create_world(soil=gf.HomogeneousSoil(rho=100.0))
    for k, (kind, geometry) in enumerate(wires):
        gf.create_electrode(w, kind, name=f"W{k}", **geometry, **_BAR)
    depths = [float(d) for d in np.cumsum(soil[n:])]
    hits = short_ends(world_pieces(w), depths, np.array(soil[:n]), 0.06)
    assert [hit.port for hit in hits] == [name for name, _ in expected]
    assert [hit.distance for hit in hits] == pytest.approx([x for _, x in expected])


@pytest.mark.parametrize(
    ("further", "expected"), [((3.0, 0.0, 0.8), 2), ((1.5, 0.0, 2.53), 0)]
)
def test_finding_10_leads_that_meet_below_the_interface(further, expected) -> None:
    """A lead that ends on another one 3 cm below the interface, 1000/30 Ω·m.

    Two leads that come down to one point have the short end of a single one:
    +6.2 % at 6 cm against the thin wire, without a warning on 2026.11.0. A rod
    that goes on 1 m deeper takes the current: +0.3 %.
    """
    pytest.importorskip("skfem")
    from groundfield.solver.fem._solid import short_ends
    from groundfield.solver.fem._wires3d import WireModel, WirePiece

    low = np.array([1.5, 0.0, 1.53])
    pieces = [
        WirePiece(0, np.array([0.0, 0.0, 0.8]), low, 0.005, 0.0),
        WirePiece(1, low, np.array(further), 0.005, 0.0),
    ]
    model = WireModel(("A", "B"), pieces)
    assert len(short_ends(model, [1.5], np.array([1000.0, 30.0]), 0.06)) == expected


@pytest.mark.parametrize("tip", [1.47, 1.50, 1.55, 1.60])
def test_finding_10_every_stretch_counts_in_its_own_layer(tip) -> None:
    """The axial cells end at the interface: the end has its own length.

    On 2026.11.0 a cell across the interface went to the layer of its points,
    and the error of a rod end jumped between +0.7 and +4.9 % with its length.
    """
    pytest.importorskip("skfem")
    from groundfield.solver.fem._wires3d import axial_quadrature

    _, model = _rod_model(tip)
    axial_quadrature(model, 0.015, [1.45])
    beyond = model.points[:, 2] > 1.45
    assert model.weights[beyond].sum() == pytest.approx(tip - 1.45, rel=1e-12)
    assert not np.any(np.prod(model.intervals - 1.45, axis=1) < -1e-15)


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
    ("backend", "kernel", "distance", "expected", "reported"),
    [
        ("mom", "point", 0.05, True, True),
        ("mom", "point", 0.1, True, True),
        ("mom", "point", 0.2, False, True),  # +0.7 %: below the 3 % of the solve
        ("mom", "point", 0.25, False, False),
        ("mom", None, 0.05, False, False),
        ("mom_sommerfeld", "point", 0.05, True, True),
        ("mom_sommerfeld", None, 0.05, False, False),
        ("image", None, 0.05, False, False),
        ("image", "point", 0.05, True, True),
    ],
)
def test_finding_3_close_parallel_wires_warn(
    backend, kernel, distance, expected, reported
) -> None:
    """Parallel wires with 0.5 m segments: the solve warns from 3 % change on.

    :func:`diagnose` reports the geometry below half a segment length.
    """
    w = _two_strips(distance)
    engine = gf.create_engine(backend=backend, kernel=kernel, segment_length=0.5)
    _, record = _recorded(lambda: w.solve(engine))
    hits = _of(record, "PointKernelDistanceWarning")
    assert len(hits) == expected
    if expected:
        assert "'A' and 'B'" in hits[0] and f"{distance:g} m" in hits[0]
        assert "Use the line kernel (Engine.kernel='line', the default)" in hits[0]
    found = _categories(w, engine).get("segment_spacing", [])
    assert [f.severity for f in found] == ["warning"] * reported
    if reported:
        assert found[0].data["distance_m"] == pytest.approx(distance)


def test_finding_3_size_of_the_error_in_the_docstring() -> None:
    """+16.8 % for 5 cm at 0.5 m segments (holds on 2026.11.0)."""
    reference = ThinWire((100.0,))
    reference.wire((0, 0, 0.8), (10, 0, 0.8), 80, 0.005)
    reference.wire((0, 0.05, 0.8), (10, 0.05, 0.8), 80, 0.005)
    expected = reference.solve({0: 1.0})[0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        solved = _two_strips(0.05).solve(_point_mom(0.5))
    error = solved.input_impedance()[0].real / expected - 1.0
    assert error == pytest.approx(0.168, abs=0.005)


def _reference_of_strips(world: gf.World) -> dict[str, float]:
    """Potentials of the strips at 1 A into the first one, independent solver.

    100 Ω·m; 80 segments per strip, graded towards the middle of it.
    """
    reference = ThinWire((100.0,))
    half = np.geomspace(0.002, 1.0, 40)
    t = 0.5 + 0.5 * np.concatenate([-half[::-1], [0.0], half])
    bonded = bool(world.conductors)
    for net, e in enumerate(world.electrodes):
        p, q = np.array(e.start), np.array(e.end)
        for a, b in zip(t[:-1], t[1:], strict=True):
            reference.wire(
                p + (q - p) * a, p + (q - p) * b, 1, 0.005, 0 if bonded else net
            )
    nets = np.broadcast_to(reference.solve({0: 1.0}), (len(world.electrodes),))
    return {e.name: float(u) for e, u in zip(world.electrodes, nets, strict=True)}


def _two_crossing_strips(
    angle: float, gap: float, shift: tuple[float, float] = (0.0, 0.0)
) -> gf.World:
    """Two 10 m strips that cross, ``B`` passive and ``gap`` below ``A``.

    In the middle of both, unless ``shift`` moves ``B``.
    """
    w = gf.create_world(soil=gf.HomogeneousSoil(rho=100.0))
    x, y = 5.0 * math.cos(math.radians(angle)), 5.0 * math.sin(math.radians(angle))
    dx, dy = shift
    ends = {
        "A": ((-5.0, 0.0, 0.8), (5.0, 0.0, 0.8)),
        "B": ((dx - x, dy - y, 0.8 + gap), (dx + x, dy + y, 0.8 + gap)),
    }
    for name, (start, end) in ends.items():
        gf.create_electrode(
            w, "strip", name=name, start=start, end=end, wire_radius=0.005
        )
    gf.create_source(w, attached_to="A", magnitude=1.0)
    return w


def _solved_strips(world: gf.World, segment_length: float):
    """``mom`` with points: largest error over the largest potential, warnings."""
    engine = _point_mom(segment_length)
    result, record = _recorded(lambda: world.solve(engine))
    expected = _reference_of_strips(world)
    error = max(
        abs(result.electrode_potentials[name][0].real - u)
        for name, u in expected.items()
    )
    hits = _of(record, "PointKernelDistanceWarning")
    return result, error / max(expected.values()), hits


@pytest.mark.parametrize(
    ("distance", "segment_length", "bonded"),
    [(0.05, 0.5, True), (0.05, 5.0, True), (0.1, 1.0, False), (0.2, 5.0, False)],
)
def test_finding_3_the_message_gives_the_size_for_this_world(
    distance, segment_length, bonded
) -> None:
    """The change named in the message against the error of the potentials.

    The points read 17 % … 301 % too much here; the message named three fixed
    examples of at most 16.8 % for every distance.
    """
    w = _two_strips(distance)
    if not bonded:
        w.conductors.clear()
    _, error, (hit,) = _solved_strips(w, segment_length)
    assert error > 0.12
    named = float(re.search(r"changes by (\S+) % of the largest", hit)[1])
    assert named == pytest.approx(100.0 * error, rel=0.15)


def _strip_and_bare_pen(piece: float, bonded: bool) -> gf.World:
    """A strip and 10 cm beside it a longer bare conductor in pieces, 100 Ω·m."""
    length, end = (30.0, 32.0) if bonded else (20.0, 26.0)
    w = gf.create_world(soil=gf.HomogeneousSoil(rho=100.0))
    gf.create_electrode(
        w, "strip", name="S", start=(0, 0, 0.8), end=(length, 0, 0.8), wire_radius=0.005
    )
    gf.create_junction(w, name="j", position=(-2, 0.1, 0.8))
    gf.create_junction(w, name="k", position=(end, 0.1, 0.8))
    gf.create_conductor(
        w,
        name="PEN",
        start="j",
        end="k",
        wire_radius=0.005,
        cross_section=0.01,
        coupling_to_soil="galvanic",
        discretize_segment_length=piece,
    )
    if bonded:
        gf.create_conductor(w, start="S", end="j")
    gf.create_source(w, attached_to="S", magnitude=1.0)
    return w


@pytest.mark.parametrize(
    ("bonded", "piece", "error"),
    [(True, 5.0, -0.230), (True, 1.0, -0.026), (False, 5.0, 0.150)],
)
def test_finding_3_wires_with_different_segments_warn(bonded, piece, error) -> None:
    """Pieces of 5 m beside segments of 0.5 m, error over the largest potential.

    The impedance is 23 % too low, the potential of a passive conductor 24 %
    too high. The currents of the short segments follow the points of the long
    ones, so that the changes cancel in the mean: 1.7 % and 2.8 %, no warning.
    """
    w = _strip_and_bare_pen(piece, bonded)
    pen = [j.position for j in w.junctions]
    reference = ThinWire((100.0,))
    reference.wire(w.electrodes[0].start, w.electrodes[0].end, 150, 0.005)
    reference.wire(*pen, 150, 0.005, net=int(not bonded))
    expected = reference.solve({0: 1.0})
    engine = _point_mom(0.5)
    result, record = _recorded(lambda: w.solve(engine))
    solved = result.metadata["junction_potentials"]["j"][0].real
    assert (solved - expected[-1]) / max(expected) == pytest.approx(error, abs=0.01)
    hits = _of(record, "PointKernelDistanceWarning")
    assert len(hits) == (abs(error) > 0.05)
    assert all("'S' and 'PEN', 0.1 m apart" in hit for hit in hits)
    assert "segment_spacing" in _categories(w, engine)


@pytest.mark.parametrize("bonded", [True, False])
def test_finding_3_size_in_the_lower_layer(bonded) -> None:
    """Strips 5 cm apart in the lower layer of 100/400 Ω·m, ``h_1`` = 1 m.

    The change named in the message against the error of the potentials.
    """
    w = gf.create_world(soil=gf.TwoLayerSoil(rho_1=100.0, rho_2=400.0, h_1=1.0))
    reference = ThinWire((100.0, 400.0, 1.0))
    for net, (name, y) in enumerate((("A", 0.0), ("B", 0.05))):
        p, q = (0, y, 1.5), (10, y, 1.5)
        gf.create_electrode(w, "strip", name=name, start=p, end=q, wire_radius=0.005)
        reference.wire(p, q, 80, 0.005, net=0 if bonded else net)
    if bonded:
        gf.create_conductor(w, start="A", end="B")
    gf.create_source(w, attached_to="A", magnitude=1.0)
    expected = reference.solve({0: 1.0})
    engine = _point_mom(0.5)
    result, record = _recorded(lambda: w.solve(engine))
    solved = result.electrode_potentials["B"][0].real
    (hit,) = _of(record, "PointKernelDistanceWarning")
    named = float(re.search(r"changes by (\S+) % of the largest", hit)[1])
    error = 100.0 * (solved - expected[-1]) / max(expected)
    assert named == pytest.approx(error, rel=0.15)


def test_finding_3_wires_on_both_sides_of_the_interface() -> None:
    """A rod that ends at the interface above a short strip, 1000/30 Ω·m.

    The change of the strip, points against lines, from the full series of the
    two layers; with one resistivity it would be half or 17 times as much.
    """
    from groundfield.solver._advisories import point_kernel_change

    soil = (1000.0, 30.0, 2.0)
    w = gf.create_world(soil=gf.TwoLayerSoil(rho_1=1000.0, rho_2=30.0, h_1=2.0))
    gf.create_electrode(w, "rod", name="R", position=(0, 0, 0.5), length=1.5)
    for name, x in (("j", -0.3), ("k", 0.3)):
        gf.create_junction(w, name=name, position=(x, 0, 2.1))
    gf.create_conductor(
        w,
        name="S",
        start="j",
        end="k",
        cross_section=1e-4,
        coupling_to_soil="galvanic",
        discretize_segment_length=0.2,
    )
    gf.create_source(w, attached_to="R", magnitude=1.0)
    engine = _point_mom(1.5)
    result, _ = _recorded(lambda: w.solve(engine))
    change = point_kernel_change(result)
    points = np.array([[x, 0.0, 2.1] for x in (-0.2, 0.0, 0.2)])
    line, point = (
        segment_potential(
            soil, points, np.array([[0, 0, a]]), np.array([[0, 0, b]]), 1e-6
        ).mean()
        for a, b in ((0.5, 2.0), (1.2499, 1.2501))
    )
    top = result.electrode_potentials["R"][0].real
    assert change.name == "S"
    assert change.share == pytest.approx(abs(line - point) / top, rel=0.1)


@pytest.mark.parametrize("angle", [20.0, 45.0, 90.0])
def test_finding_3_crossing_wires_warn(angle) -> None:
    """Strips that cross 5 cm apart with segment midpoints on top of each other.

    Points return -18 Ω … -2 Ω for a strip of 13.8 Ω, without a word before.
    With 20 instead of 21 segments the crossing lies between the midpoints and
    the error is 2 % at most.
    """
    w = _two_crossing_strips(angle, 0.05)
    engine = _point_mom(10.0 / 21.0)
    result, error, hits = _solved_strips(w, 10.0 / 21.0)
    assert result.electrode_potentials["A"][0].real < 0.0 and error > 1.0
    assert len(hits) == 1 and "'A' and 'B', 0.05 m apart" in hits[0]
    (found,) = _categories(w, engine)["segment_spacing"]
    assert "crossing wires" in found.message
    assert found.data["distance_m"] == pytest.approx(0.05)
    _, error, hits = _solved_strips(w, 0.5)
    assert error < 0.03 and not hits
    engine = _point_mom(0.5)
    assert "segment_spacing" not in _categories(w, engine)


def test_finding_3_crossing_wires_warn_where_the_error_is_large() -> None:
    """60 crossings at arbitrary places, 2 m segments, 10 cm apart.

    Every one of the 5 with more than 5 % error (up to 53 %) is reported, and
    13 in all: the estimate is above 3 % for some with 1 % … 3 % error.
    """
    rng = np.random.default_rng(1)
    large = warned = 0
    for _ in range(60):
        w = _two_crossing_strips(rng.uniform(5.0, 90.0), 0.1, rng.uniform(-1, 1, 2))
        _, error, hits = _solved_strips(w, 2.0)
        warned += len(hits)
        if error > 0.05:
            large += 1
            assert hits
    assert large == 5
    assert warned < 20


@pytest.mark.parametrize("segment_length", [0.5, 2.0])
@pytest.mark.parametrize("arms", ["star", 10.0, 15.0])
def test_finding_3_wires_from_one_point_do_not_warn(arms, segment_length) -> None:
    """A star of 24 arms and strips that leave one point at 10 and 15 degrees.

    ``mom`` is within 2 % there; it warned at every segment length.
    """
    w = gf.create_world(soil=gf.HomogeneousSoil(rho=100.0))
    if arms == "star":
        angles, length = np.arange(24) * math.pi / 12.0, 10.0
        gf.create_electrode(
            w, "star", name="A", center=(0, 0, 0.8), n_arms=24, arm_length=length
        )
    else:
        angles, length = np.array([0.0, math.radians(arms)]), 20.0
        for name, a in zip("AB", angles, strict=True):
            end = (length * math.cos(a), length * math.sin(a), 0.8)
            gf.create_electrode(w, "strip", name=name, start=(0, 0, 0.8), end=end)
        gf.create_conductor(w, start="A", end="B")
    gf.create_source(w, attached_to="A", magnitude=1.0)
    reference = ThinWire((100.0,))
    r = length * np.concatenate([[0.0], np.geomspace(0.003, 1.0, 20)])
    for a in angles:
        for p, q in zip(r[:-1], r[1:], strict=True):
            unit = np.array([math.cos(a), math.sin(a), 0.0])
            z = np.array([0.0, 0.0, 0.8])
            reference.wire(p * unit + z, q * unit + z, 1, w.electrodes[0].wire_radius)
    engine = _point_mom(segment_length)
    result, record = _recorded(lambda: w.solve(engine))
    error = result.input_impedance()[0].real / reference.solve({0: 1.0})[0] - 1.0
    assert abs(error) < 0.02
    assert not _of(record, "PointKernelDistanceWarning")
    assert "segment_spacing" not in _categories(w, engine)


@pytest.mark.parametrize(
    ("angle", "segment_length"), [(1.5, 2.0), (1.5, 20.0), (9.0, 5.0)]
)
def test_finding_3_wires_at_a_small_angle_warn(angle, segment_length) -> None:
    """Two 20 m strips from one corner, close along their whole length.

    Points read 19 %, 252 % and 9 % too high; the solve warned,
    :func:`diagnose` left out all wires from a common point, or all segments
    within three lengths of it.
    """
    w = gf.create_world(soil=gf.HomogeneousSoil(rho=100.0))
    for name, a in (("A", 0.0), ("B", math.radians(angle))):
        end = (20.0 * math.cos(a), 20.0 * math.sin(a), 0.8)
        gf.create_electrode(w, "strip", name=name, start=(0, 0, 0.8), end=end)
    gf.create_conductor(w, start="A", end="B")
    gf.create_source(w, attached_to="A", magnitude=1.0)
    engine = _point_mom(segment_length)
    _, record = _recorded(lambda: w.solve(engine))
    assert len(_of(record, "PointKernelDistanceWarning")) == 1
    (found,) = _categories(w, engine)["segment_spacing"]
    assert found.subjects == ("A", "B")


def test_finding_3_result_without_node_potentials_is_kept(monkeypatch) -> None:
    """A custom backend that leaves out a private key of the metadata.

    The check of the finished result raised ``KeyError: '__cond_PEN__seg_0'``.
    """
    from groundfield.solver import registry

    w = _strip_and_bare_pen(5.0, True)
    engine = _point_mom(1.0)
    solved, _ = _recorded(lambda: w.solve(engine))
    monkeypatch.setattr(registry, "_REGISTRY", dict(registry._REGISTRY))
    registry.register_backend(
        "toy",
        lambda world, engine: solved.model_copy(
            update={"metadata": {"kernel": "point"}}
        ),
        capabilities=registry.BackendCapabilities(
            soils={"homogeneous"}, junctions=True
        ),
    )
    kept, _ = _recorded(lambda: w.solve(gf.create_engine(backend="toy")))
    assert kept.electrode_potentials == solved.electrode_potentials


def test_finding_3_a_star_of_one_segment_per_arm_warns() -> None:
    """24 arms of 3 m as one segment each: 28 % too high with points.

    Lines alone read 22 % too high there. The advice names both.
    """
    w = gf.create_world(soil=gf.HomogeneousSoil(rho=100.0))
    gf.create_electrode(
        w, "star", name="G", center=(0, 0, 0.8), n_arms=24, arm_length=3.0
    )
    gf.create_source(w, attached_to="G", magnitude=1.0)
    engine = _point_mom(3.0)
    (hit,) = _of(_recorded(lambda: w.solve(engine))[1], "PointKernelDistanceWarning")
    assert "two wires of 'G'" in hit and "Engine.kernel='line'" in hit
    assert "exactly, and shorter segments" in hit
    reference = ThinWire((100.0,))
    nodes = 3.0 * np.concatenate([[0.0], np.geomspace(0.003, 1.0, 20)])
    for a in np.arange(24) * math.pi / 12.0:
        unit = np.array([math.cos(a), math.sin(a), 0.0])
        for p, q in zip(nodes[:-1], nodes[1:], strict=True):
            centre = np.array([0.0, 0.0, 0.8])
            wire_radius = w.electrodes[0].wire_radius
            reference.wire(p * unit + centre, q * unit + centre, 1, wire_radius)
    advised = w.solve(gf.create_engine(backend="mom", segment_length=1.0))
    expected = reference.solve({0: 1.0})[0]
    assert advised.input_impedance()[0].real == pytest.approx(expected, rel=0.015)


@pytest.mark.parametrize("image", ["image", "image_2layer"])
@pytest.mark.parametrize("wire", ["star", "passive", "passive pair", "crossing"])
def test_finding_3_image_names_mom_where_the_current_varies(wire, image) -> None:
    """One current per wire is the larger error there, with either kernel.

    A strip of 3 m, 5 cm beside a strip of 20 m without a source: +48 % with
    points and with lines in ``image``, +0.3 % in ``mom``. ``mom`` with points
    reads a negative resistance, so the advice names the line kernel as well.
    """
    w = gf.create_world(
        soil=gf.HomogeneousSoil(rho=100.0)
        if image == "image"
        else gf.TwoLayerSoil(rho_1=100.0, rho_2=300.0, h_1=5.0)
    )
    if wire == "star":
        gf.create_electrode(
            w, "star", name="A", center=(0, 0, 0.8), n_arms=24, arm_length=3.0
        )
    elif wire == "crossing":
        for name, dx, dy in (("A", 5, 0), ("B", 0, 5)):
            gf.create_electrode(
                w, "strip", name=name, start=(-dx, -dy, 0.8), end=(dx, dy, 0.8)
            )
    else:
        for name, y, length in (("A", 0.0, 3.0), ("B", 0.05, 20.0)):
            gf.create_electrode(
                w, "strip", name=name, start=(0, y, 0.8), end=(length, y, 0.8)
            )
        if wire == "passive pair":
            gf.create_electrode(w, "rod", name="C", position=(20, 0.05, 0.8), length=3)
            gf.create_conductor(w, start="B", end="C")
    gf.create_source(w, attached_to="A", magnitude=1.0)
    if wire == "passive":
        fine = w.solve(gf.create_engine(backend="mom", segment_length=0.1))
        advised = w.solve(gf.create_engine(backend="mom", segment_length=1.0))
        expected = fine.input_impedance()[0].real
        assert advised.input_impedance()[0].real == pytest.approx(expected, rel=0.01)
    length = {"star": 3.0, "crossing": 2.0}.get(wire, 1.0)
    for backend, advice in (
        (image, "backend='mom' with the line kernel (Engine.kernel='line'"),
        ("mom", "Use the line kernel (Engine.kernel='line'"),
    ):
        engine = gf.create_engine(
            backend=backend, kernel="point", segment_length=length
        )
        record = _recorded(lambda engine=engine: w.solve(engine))[1]
        (hit,) = _of(record, "PointKernelDistanceWarning")
        assert advice in hit
        assert ("and shorter segments" in hit) == (wire in ("star", "crossing"))


def test_finding_3_a_backend_without_the_line_kernel_is_told_another_one() -> None:
    """A registered backend that has points only cannot take ``kernel="line"``."""
    from groundfield.solver.mom import solve_mom
    from groundfield.solver.registry import (
        BackendCapabilities,
        register_backend,
        unregister_backend,
    )

    def solve(world, engine):
        point = engine.model_copy(update={"backend": "mom", "kernel": "point"})
        return solve_mom(world, point).model_copy(update={"backend": "toy_points"})

    register_backend(
        "toy_points",
        solve,
        capabilities=BackendCapabilities(soils={"homogeneous"}, kernels={"point"}),
    )
    try:
        engine = gf.Engine(backend="toy_points", segment_length=0.5)
        record = _recorded(lambda: _two_strips(0.05).solve(engine))[1]
    finally:
        unregister_backend("toy_points")
    (hit,) = _of(record, "PointKernelDistanceWarning")
    assert "Use a backend with the line kernel (backend='mom' or 'image')" in hit


@pytest.mark.parametrize("backend", ["mom", "image"])
@pytest.mark.parametrize(("kernel", "severity"), [("point", "warning"), (None, "info")])
def test_finding_3_severity_of_proximity_follows_the_kernel(
    backend, kernel, severity
) -> None:
    """``proximity`` is a warning with the point kernel, information without it.

    Without an engine the default kernel counts.
    """
    engine = gf.create_engine(backend=backend, kernel=kernel, segment_length=0.5)
    (found,) = _categories(_two_strips(0.02), engine)["proximity"]
    assert found.severity == severity
    (found,) = _categories(_two_strips(0.02), None)["proximity"]
    assert found.severity == "info"


def test_finding_3_segments_that_follow_each_other_are_not_beside_each_other() -> None:
    """Straight runs, rings, joined crossings and T-joints do not warn."""
    w = gf.create_world(soil=gf.HomogeneousSoil(rho=100.0))
    gf.create_electrode(
        w, "grid_mesh", name="G", corner=(0, 0, 0.5), size=(20, 20), n_x=2, n_y=2
    )
    gf.create_electrode(w, "ring", name="R", center=(40, 0, 0.8), radius=1.0)
    gf.create_electrode(w, "rod", name="V", position=(41, 0, 0.8), length=3.0)
    gf.create_source(w, attached_to="G", magnitude=1.0)
    engine = _point_mom(0.5)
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


def test_finding_6_result_without_a_soil_model() -> None:
    """``FieldResult.soil`` is optional: homogeneous soil of ``soil_resistivity``.

    The estimate for loops needs a soil; the helpers raised a TypeError there.
    """
    w = _station_and_neighbour("ring")
    result = w.solve(gf.create_engine(backend="image", segment_length=0.5))
    bare = result.model_copy(update={"soil": None})
    values, messages = [], []
    for r in (bare, result):
        value, record = _recorded(lambda r=r: safety.touch_voltage(r, w, electrode="B"))
        values.append(value)
        messages.append([str(m.message) for m in record])
    assert values[0] == values[1]
    assert messages[0] == messages[1]
    assert len(messages[0]) == 1


@pytest.mark.parametrize(
    ("soil", "surface", "touch"),
    [((1000.0, 30.0, 5.0), -73.4, 44.6), ((30.0, 1000.0, 2.0), -12.4, 98.0)],
)
def test_finding_6_the_message_gives_the_error_beside_a_passive_ring(
    soil, surface, touch
) -> None:
    """1 m beyond a passive ring 0.5 m beside the station, ``image`` in %.

    The message named 35 % for the surface potential in any world.
    """
    rho_1, rho_2, h_1 = soil
    w = gf.create_world(soil=gf.TwoLayerSoil(rho_1=rho_1, rho_2=rho_2, h_1=h_1))
    reference = ThinWire(soil)
    for net, (name, x, radius) in enumerate((("A", 0.0, 3.0), ("B", 8.5, 5.0))):
        gf.create_electrode(
            w, "ring", name=name, center=(x, 0, 0.8), radius=radius, wire_radius=0.005
        )
        reference.ring((x, 0, 0.8), radius, 24, 0.005, net=net)
    gf.create_source(w, attached_to="A", magnitude=1.0)
    own = reference.solve({0: 1.0})[1]
    point = np.array([[14.5, 0.0, 0.0]])
    beyond = reference.potential(point)[0]
    result = w.solve(gf.create_engine(segment_length=0.5))
    solved = result.potential(point)[0].real
    touched, record = _recorded(lambda: safety.touch_voltage(result, w, electrode="B"))
    assert 100.0 * (solved / beyond - 1.0) == pytest.approx(surface, abs=2.0)
    assert 100.0 * (touched.real / (own - beyond) - 1.0) == pytest.approx(
        touch, abs=2.0
    )
    text = _of(record, "UniformCurrentFieldWarning")[0]
    named = float(re.search(r"off by about ([\d.e+-]+) V", text)[1])
    assert named == pytest.approx(abs(touched.real - (own - beyond)), rel=0.3)


@pytest.mark.parametrize(
    ("soil", "low"), [((100.0,), (-4.9, -23.1)), ((30.0, 1000.0, 2.0), (-16.9, -62.2))]
)
def test_finding_6_the_message_for_a_grid_names_the_unsafe_side(soil, low) -> None:
    """Above a bare PEN that leaves a grid ``image`` reads too low a touch voltage.

    The message gave the grid corner only, where it is 5 % too high.
    """
    for piece, expected in zip((1.0, 10.0), low, strict=True):
        w = gf.create_world(
            soil=gf.HomogeneousSoil(rho=soil[0])
            if len(soil) == 1
            else gf.TwoLayerSoil(rho_1=soil[0], rho_2=soil[1], h_1=soil[2])
        )
        gf.create_electrode(
            w,
            "grid_mesh",
            name="S",
            corner=(-5, -5, 0.8),
            size=(10, 10),
            n_x=2,
            n_y=2,
            wire_radius=0.005,
        )
        gf.create_electrode(
            w, "rod", name="E", position=(65, 0, 0.8), length=2.5, wire_radius=0.01
        )
        gf.create_junction(w, name="a", position=(5, 0, 0.8))
        gf.create_conductor(w, start="S", end="a")
        gf.create_conductor(
            w,
            start="a",
            end="E",
            wire_radius=0.005,
            cross_section="from_radius",
            coupling_to_soil="galvanic",
            discretize_segment_length=piece,
        )
        gf.create_source(w, attached_to="S", magnitude=1.0)
        touch, record = {}, {}
        for backend in ("image", "mom"):
            result = w.solve(gf.create_engine(backend=backend))
            touch[backend], record[backend] = _recorded(
                lambda r=result, w=w: safety.touch_voltage(
                    r, w, electrode="S", distance=1.0, direction=(1, 0, 0)
                )
            )
        error = 100.0 * (touch["image"].real / touch["mom"].real - 1.0)
        assert error == pytest.approx(expected, abs=1.0)
        (text,) = _of(record["image"], "UniformCurrentFieldWarning")
        assert "above a bare conductor that leaves a 10 m grid" in text
        assert not record["mom"]


@pytest.mark.parametrize("start", [(0.0, 0.3), (3.0, 0.0)])
def test_finding_6_bare_conductor_across_a_ring_warns(start) -> None:
    """A bare PEN from inside a ring across its wire: nothing was said before.

    ``image`` reads the touch voltage above the ring 16 % lower than ``mom``,
    with the PEN at the ring 12 %.
    """
    w = gf.create_world(soil=gf.HomogeneousSoil(rho=100.0))
    gf.create_electrode(
        w, "ring", name="A", center=(0, 0, 0.8), radius=3.0, wire_radius=0.005
    )
    gf.create_electrode(
        w, "rod", name="R", position=(43, 0, 0.8), length=2.5, wire_radius=0.01
    )
    gf.create_junction(w, name="j", position=(*start, 0.75))
    gf.create_conductor(w, start="A", end="j")
    gf.create_conductor(
        w,
        name="PEN",
        start="j",
        end="R",
        wire_radius=0.005,
        cross_section=0.009,
        coupling_to_soil="galvanic",
        discretize_segment_length=0.5,
    )
    gf.create_source(w, attached_to="A", magnitude=1.0)
    touch = {}
    for backend in ("image", "mom"):
        result = w.solve(gf.create_engine(backend=backend, segment_length=0.5))
        touch[backend], record = _recorded(
            lambda r=result: safety.touch_voltage(r, w, electrode="A", distance=1e-3)
        )
        if backend == "image":
            assert len(_of(record, "UniformCurrentFieldWarning")) == 1
    if start[0] < 3.0:
        assert -0.17 < abs(touch["image"] / touch["mom"]) - 1.0 < -0.13


@pytest.mark.parametrize(
    ("kind", "gap", "expected"),
    [("ring", 0.0, -48.0), ("ring", 10.0, -20.2), ("square", 0.0, -26.6)],
)
def test_finding_6_touch_voltage_at_a_loop_near_a_bare_pen(kind, gap, expected) -> None:
    """A station ring or a closed square and a 60 m PEN in 30/1000 Ω·m.

    ``image`` reads the touch voltage above the wire next to the PEN too low,
    in % of the independent solver (coarse here, within 2 %). Only a PEN within
    1 m of a ring was reported.
    """
    soil = (30.0, 1000.0, 2.0)
    w = gf.create_world(soil=gf.TwoLayerSoil(rho_1=30.0, rho_2=1000.0, h_1=2.0))
    reference = ThinWire(soil)
    if kind == "ring":
        x, y = 3.0, 0.0
        gf.create_electrode(
            w, "ring", name="A", center=(0, 0, 0.8), radius=x, wire_radius=0.005
        )
        reference.ring((0, 0, 0.8), x, 24, 0.005)
    else:
        x, y = 5.0, -5.0
        corners = [(x, y, 0.8), (5, 5, 0.8), (-5, 5, 0.8), (-5, -5, 0.8)]
        gf.create_electrode(
            w, "polyline", name="A", vertices=corners, closed=True, wire_radius=0.005
        )
        half = np.geomspace(0.1, 5.0, 6)
        t = np.concatenate([[0.0], half, 10.0 - half[-2::-1], [10.0]]) / 10.0
        for p, q in zip(corners, corners[1:] + corners[:1], strict=True):
            p, q = np.array(p), np.array(q)
            for a, b in zip(t[:-1], t[1:], strict=True):
                reference.wire(p + (q - p) * a, p + (q - p) * b, 1, 0.005)
    for name, at in (("j", x + gap), ("k", x + gap + 60.0)):
        gf.create_junction(w, name=name, position=(at, y, 0.8))
    r = x + gap + np.concatenate([[0.0], np.geomspace(0.3, 60.0, 14)])
    for a, b in zip(r[:-1], r[1:], strict=True):
        reference.wire((a, y, 0.8), (b, y, 0.8), 1, 0.005)
    gf.create_conductor(w, start="A", end="j")
    gf.create_conductor(
        w,
        start="j",
        end="k",
        wire_radius=0.005,
        cross_section=0.009,
        coupling_to_soil="galvanic",
        discretize_segment_length=1.0,
    )
    gf.create_source(w, attached_to="A", magnitude=1.0)
    above = np.array([[x, y, 0.0]])
    touch = reference.solve({0: 1.0})[0] - reference.potential(above)[0]
    result = w.solve(gf.create_engine(segment_length=0.5))
    solved = result.electrode_potentials["A"][0] - result.potential(above)[0]
    assert 100.0 * (solved.real / touch - 1.0) == pytest.approx(expected, abs=2.0)
    _, record = _recorded(
        lambda: safety.touch_voltage_envelope(result, w, electrode="A")
    )
    assert len(_of(record, "UniformCurrentFieldWarning")) == 1


def _loop_beside(
    soil, sides, other: str | None, gap: float, piece: float = 2.0, depth: float = 9.0
):
    """A loop ``A``, other wires ``gap`` beside it and the independent solver.

    ``sides`` is the diameter of a ring or the sides of a rectangle, ``other``
    ``"loop"``, a second one of the same size, ``"grid"``, eight of them around
    ``A``, ``"pen"``, 60 m of bare conductor in pieces of ``piece`` metres, or
    ``"rod"``, ``depth`` metres long.
    """
    width = sides if np.isscalar(sides) else sides[0]
    w = gf.create_world(
        soil=gf.HomogeneousSoil(rho=soil[0])
        if len(soil) == 1
        else gf.TwoLayerSoil(rho_1=soil[0], rho_2=soil[1], h_1=soil[2])
    )
    reference = ThinWire(soil)

    def loop(name: str, x: float, y: float) -> None:
        if np.isscalar(sides):
            gf.create_electrode(
                w, "ring", name=name, center=(x, y, 0.8), radius=0.5 * width
            )
            reference.ring((x, y, 0.8), 0.5 * width, 24, 0.005)
        else:
            half = 0.5 * np.array([(-1, -1), (1, -1), (1, 1), (-1, 1)]) * sides
            corners = [(x + a, y + b, 0.8) for a, b in half]
            gf.create_electrode(w, "polyline", name=name, vertices=corners, closed=True)
            for p, q in zip(corners, corners[1:] + corners[:1], strict=True):
                reference.wire(p, q, max(12, round(max(sides))), 0.005)
        if name != "A":
            gf.create_conductor(w, start="A", end=name, cross_section=0.009)

    loop("A", 0.0, 0.0)
    pitch, start = width + gap, 0.5 * width + gap
    if other == "loop":
        loop("B", pitch, 0.0)
    elif other == "grid":
        for k in (0, 1, 2, 3, 5, 6, 7, 8):
            loop(f"B{k}", (k % 3 - 1) * pitch, (k // 3 - 1) * pitch)
    elif other == "rod":
        gf.create_electrode(
            w, "rod", name="B", position=(start, 0, 0.8), length=depth, wire_radius=0.01
        )
        gf.create_conductor(w, start="A", end="B", cross_section=0.009)
        end = (start, 0, 0.8 + depth)
        reference.wire((start, 0, 0.8), end, round(2 * depth), 0.01)
    elif other == "pen":
        for name, x in (("j", start), ("k", start + 60.0)):
            gf.create_junction(w, name=name, position=(x, 0, 0.8))
        gf.create_conductor(w, start="A", end="j", cross_section=0.009)
        gf.create_conductor(
            w,
            start="j",
            end="k",
            cross_section=0.009,
            coupling_to_soil="galvanic",
            discretize_segment_length=piece,
        )
        x = start + np.concatenate([[0.0], np.geomspace(0.5, 60.0, 14)])
        for a, b in zip(x[:-1], x[1:], strict=True):
            reference.wire((a, 0, 0.8), (b, 0, 0.8), 1, 0.005)
    gf.create_source(w, attached_to="A", magnitude=1.0)
    return w, reference


@pytest.mark.parametrize(
    ("soil", "sides", "other", "gap", "lowest", "warned"),
    [
        ((100.0,), 6.0, "loop", 1.0, -14.4, True),
        ((100.0,), 6.0, "loop", 12.0, -1.5, False),
        ((50.0, 500.0, 2.0), 6.0, "loop", 1.0, -26.1, True),
        ((50.0, 500.0, 2.0), 6.0, "loop", 30.0, -2.4, False),
        ((30.0, 1000.0, 2.0), 6.0, "pen", 12.0, -7.3, True),
        ((30.0, 1000.0, 2.0), 6.0, "pen", 60.0, -2.8, False),
        # the potential along the loop in the middle is even, that along the loops
        # around it is not
        ((50.0, 500.0, 2.0), 6.0, "grid", 9.0, -9.3, True),
        ((50.0, 500.0, 2.0), 6.0, "grid", 30.0, -1.1, False),
        # foundations; along a long one the current of a side is not uniform
        ((50.0, 500.0, 2.0), (10.0, 10.0), "loop", 1.0, -4.8, True),
        ((100.0,), (10.0, 10.0), "loop", 12.0, -0.6, False),
        ((50.0, 500.0, 2.0), (40.0, 6.0), None, 0.0, -12.0, True),
        ((50.0, 500.0, 2.0), (10.0, 10.0), None, 0.0, -1.5, False),
        ((100.0,), (20.0, 6.0), None, 0.0, -1.1, False),
        # a rod beside the middle of a long side
        ((100.0,), (60.0, 60.0), "rod", 0.7, -12.2, True),
        ((100.0,), (40.0, 40.0), "pen", 0.0, -4.5, False),
    ],
)
def test_finding_6_uneven_potential_along_a_loop(
    soil, sides, other, gap, lowest, warned
) -> None:
    """Touch voltages 1 m beside a loop, in % of the largest one there.

    ``image`` reads them too low where other wires, or the corners of a long
    foundation, draw the current to one place. Only a bare conductor within 1 m
    of a ring was reported.
    """
    w, reference = _loop_beside(soil, sides, other, gap)
    result = w.solve(gf.create_engine())
    if np.isscalar(sides):
        r, angle = 0.5 * sides + 1.0, 2.0 * math.pi * np.arange(16) / 16
        xy = [(r * math.cos(a), r * math.sin(a)) for a in angle]
    else:
        (a, b), along = 0.5 * np.array(sides), np.linspace(-1.0, 1.0, 9)
        xy = [(x, b * s) for x in (a + 1.0, -a - 1.0) for s in along]
        xy += [(a * s, y) for y in (b + 1.0, -b - 1.0) for s in along]
    points = np.array([(x, y, 0.0) for x, y in xy])
    expected = np.abs(reference.solve({0: 1.0})[0] - reference.potential(points))
    solved = np.abs(result.electrode_potentials["A"][0] - result.potential(points))
    error = 100.0 * np.min(solved - expected) / np.max(expected)
    assert error == pytest.approx(lowest, abs=0.3)
    _, record = _recorded(
        lambda: safety.touch_voltage_envelope(result, w, electrode="A")
    )
    assert len(_of(record, "UniformCurrentFieldWarning")) == warned


def test_finding_6_a_probe_beside_a_ring_does_not_warn() -> None:
    """A rod of 0.3 m without current 0.4 m from the ring changes nothing.

    The first version of the check looked at distances and warned.
    """
    w = gf.create_world(soil=gf.HomogeneousSoil(rho=100.0))
    gf.create_electrode(w, "ring", name="A", center=(0, 0, 0.8), radius=3.0)
    alone = w.model_copy(deep=True)
    gf.create_electrode(w, "rod", name="P", position=(3.4, 0, 0), length=0.3)
    touch = []
    for world in (w, alone):
        gf.create_source(world, attached_to="A", magnitude=1.0)
        result = world.solve(gf.create_engine())
        voltage, record = _recorded(
            lambda r=result, w=world: safety.touch_voltage(r, w, electrode="A")
        )
        assert not record
        touch.append(abs(voltage))
    assert touch[0] == pytest.approx(touch[1], rel=1e-9)


def test_finding_6_a_separate_neighbour_does_not_warn() -> None:
    """A hall of 40 m x 20 m, 10 m beside a station ring and not connected.

    The current along it is uneven, its own voltage tiny: the touch voltage at
    the ring is right to 1 %.
    """
    w = gf.create_world(soil=gf.HomogeneousSoil(rho=100.0))
    gf.create_electrode(w, "ring", name="A", center=(0, 0, 0.8), radius=3.0)
    corners = [(13, -10, 0.8), (53, -10, 0.8), (53, 10, 0.8), (13, 10, 0.8)]
    gf.create_electrode(w, "polyline", name="B", vertices=corners, closed=True)
    gf.create_source(w, attached_to="A", magnitude=1.0)
    reference = ThinWire((100.0,))
    reference.ring((0, 0, 0.8), 3.0, 48, 0.005)
    for p, q in zip(corners, corners[1:] + corners[:1], strict=True):
        reference.wire(p, q, 24, 0.005, net=1)
    result = w.solve(gf.create_engine())
    touched, record = _recorded(
        lambda: safety.touch_voltage_envelope(
            result, w, electrode="A", return_points=True
        )
    )
    expected = reference.solve({0: 1.0})[0] - reference.potential(touched[2])
    assert np.abs(touched[1]) == pytest.approx(np.abs(expected), rel=0.01)
    assert not record


@pytest.mark.parametrize(
    ("concrete", "lowest", "highest", "warned"),
    [(0.0, -3.8, 6.9, True), (150.0, -1.7, 2.5, False)],
)
def test_finding_6_concrete_evens_the_current_of_a_foundation(
    concrete, lowest, highest, warned
) -> None:
    """A foundation of 12 m x 10 m with a bare PEN in 50/300 Ω·m.

    Errors of the touch voltages 1 m beside it in % of the largest one; 5 cm of
    concrete of 150 Ω·m around the wire even its current.
    """
    shell = gf.concrete_shell_coefficient(concrete, 0.005, 0.05) if concrete else 0.0
    w = gf.create_world(soil=gf.TwoLayerSoil(rho_1=50.0, rho_2=300.0, h_1=2.0))
    corners = [(-6, -5, 0.8), (6, -5, 0.8), (6, 5, 0.8), (-6, 5, 0.8)]
    gf.create_electrode(
        w,
        "polyline",
        name="A",
        vertices=corners,
        closed=True,
        wire_radius=0.055,
        concrete_shell_coefficient_ohm_m=shell,
    )
    reference = ThinWire((50.0, 300.0, 2.0))
    t = 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, 31))
    for p, q in zip(corners, corners[1:] + corners[:1], strict=True):
        p, step = np.array(p), np.subtract(q, p)
        for a, b in zip(t[:-1], t[1:], strict=True):
            reference.wire(p + a * step, p + b * step, 1, 0.055, shell=shell)
    for name, x in (("j", 6.0), ("k", 66.0)):
        gf.create_junction(w, name=name, position=(x, 0, 0.8))
    gf.create_conductor(w, start="A", end="j", cross_section=0.009)
    gf.create_conductor(
        w,
        start="j",
        end="k",
        cross_section=0.009,
        coupling_to_soil="galvanic",
        discretize_segment_length=1.0,
    )
    x = 6.0 + np.concatenate([[0.0], np.geomspace(0.1, 60.0, 30)])
    for a, b in zip(x[:-1], x[1:], strict=True):
        reference.wire((a, 0, 0.8), (b, 0, 0.8), 1, 0.005)
    gf.create_source(w, attached_to="A", magnitude=1.0)
    result = w.solve(gf.create_engine())
    touched, record = _recorded(
        lambda: safety.touch_voltage_envelope(
            result, w, electrode="A", n_angles=96, return_points=True
        )
    )
    expected = np.abs(reference.solve({0: 1.0})[0] - reference.potential(touched[2]))
    error = 100.0 * (np.abs(touched[1]) - expected) / np.max(expected)
    assert np.min(error) == pytest.approx(lowest, abs=0.3)
    assert np.max(error) == pytest.approx(highest, abs=0.3)
    assert len(_of(record, "UniformCurrentFieldWarning")) == warned


def test_finding_6_two_foundations_joined_by_a_cable_warn() -> None:
    """Two closed loops 1 m apart in 50/500 Ω·m, joined by 50 mm² of copper.

    ``image`` reads the touch voltage 1 m outside the inner loop 20 % too low;
    the helpers warned for an ideal bond only, whose field is the same.
    """
    soil = gf.TwoLayerSoil(rho_1=50.0, rho_2=500.0, h_1=2.0)
    inner = [(0, 0, 0.8), (10, 0, 0.8), (10, 10, 0.8), (0, 10, 0.8)]
    outer = [(-1, -1, 0.5), (11, -1, 0.5), (11, 11, 0.5), (-1, 11, 0.5)]
    reference = ThinWire((50.0, 500.0, 2.0))
    for corners in (inner, outer):
        for p, q in zip(corners, corners[1:] + corners[:1], strict=True):
            reference.wire(p, q, 24, 0.005)
    potential = reference.solve({0: 1.0})[0]
    expected = potential - reference.potential(np.array([[11.0, 5.0, 0.0]]))[0]
    for section in (None, 50e-6):
        w = gf.create_world(soil=soil)
        for name, corners in (("F", inner), ("G", outer)):
            gf.create_electrode(w, "polyline", name=name, vertices=corners, closed=True)
        gf.create_conductor(w, start="F", end="G", cross_section=section)
        gf.create_source(w, attached_to="F", magnitude=1.0)
        result = w.solve(gf.create_engine())
        touched, record = _recorded(
            lambda r=result, w=w: safety.touch_voltage(r, w, electrode="F")
        )
        assert -0.22 < abs(touched) / expected - 1.0 < -0.17
        assert len(_of(record, "UniformCurrentFieldWarning")) == 1


def test_finding_6_only_loops_near_the_foot_are_checked(monkeypatch) -> None:
    """One of 20 houses along a bare main is checked, and only once.

    All 20 were: the touch voltages of 100 houses took about ten times as long.
    """
    from groundfield.postprocess import _loops

    w = gf.create_world(soil=gf.HomogeneousSoil(rho=100.0))
    for k in range(20):
        gf.create_electrode(
            w, "ring", name=f"H{k}", center=(20.0 * k, 0, 0.8), radius=3.0
        )
        gf.create_junction(w, name=f"j{k}", position=(20.0 * k, 9, 0.8))
        gf.create_conductor(w, start=f"H{k}", end=f"j{k}")
        if k:
            gf.create_conductor(
                w,
                start=f"j{k - 1}",
                end=f"j{k}",
                cross_section=1e-4,
                coupling_to_soil="galvanic",
                discretize_segment_length=5.0,
            )
    gf.create_source(w, attached_to="H0", magnitude=1.0)
    result = w.solve(gf.create_engine(segment_length=5.0))
    asked = []
    original = _loops._change
    monkeypatch.setattr(
        _loops,
        "_change",
        lambda loops, *args: (
            asked.extend(e.name for e in loops) or original(loops, *args)
        ),
    )
    for _ in range(2):
        _, record = _recorded(lambda: safety.touch_voltage(result, w, electrode="H19"))
        assert not _of(record, "UniformCurrentFieldWarning")
    assert asked == ["H19"]
    # Other sources or another world, other values.
    changed = result.model_copy(update={"point_sources": result.point_sources[:]})
    safety.touch_voltage(changed, w, electrode="H19")
    safety.touch_voltage(changed, w.model_copy(), electrode="H19")
    assert asked == ["H19"] * 3


@pytest.mark.parametrize(
    ("soil", "sides", "other", "gap", "extra", "part", "expected"),
    [
        # a PEN at a foundation: each piece carries one uniform current
        ((100.0,), (12.0, 10.0), "pen", 0.0, {"piece": 30.0}, None, -10.8),
        ((50.0, 500.0, 2.0), (12.0, 10.0), "pen", 0.0, {"piece": 10.0}, None, -7.6),
        # a rod takes over the more, the closer to the loop
        ((100.0,), (10.0, 8.0), "rod", 0.7, {"depth": 20.0}, None, -8.1),
        # a hall alone: its own potential is 0.3 % too high, too
        ((30.0, 1000.0, 2.0), (60.0, 30.0), None, 0.0, {}, (20.0, 15.0), 11.7),
        ((50.0, 500.0, 2.0), 6.0, "grid", 9.0, {}, None, -9.3),
    ],
)
def test_finding_6_the_message_gives_the_error_beside_a_loop(
    soil, sides, other, gap, extra, part, expected
) -> None:
    """The largest error of a call, in % of its largest touch voltage.

    The first estimate kept the currents of all other wires and the potential of
    the loop as solved: these calls were silent, or the message was several times
    off.
    """
    w, reference = _loop_beside(soil, sides, other, gap, **extra)
    result = w.solve(gf.create_engine())
    options = {"return_points": True}
    if part is None:
        call = partial(safety.touch_voltage_envelope, electrode="A", **options)
    else:
        call = partial(
            safety.touch_voltage_at_part, position=part, bonded_to="A", **options
        )
    (_, touched, points), record = _recorded(lambda: call(result, w))
    true = reference.solve({0: 1.0})[0] - reference.potential(points)
    error = touched.real - true
    worst = error[np.argmax(np.abs(error))]
    assert 100.0 * worst / np.max(true) == pytest.approx(expected, abs=0.3)
    text = _of(record, "UniformCurrentFieldWarning")[0]
    named = float(re.search(r"off by about ([\d.e+-]+) V", text)[1])
    assert named == pytest.approx(abs(worst), rel=0.12)


def test_finding_6_the_check_of_a_loop_with_many_corners_is_cheap() -> None:
    """One piece per side of 0.9 m; two of them took 75 s for 720 sides."""
    from groundfield.postprocess import _loops

    w = gf.create_world(soil=gf.TwoLayerSoil(rho_1=30.0, rho_2=1000.0, h_1=2.0))
    angle = 2.0 * np.pi * np.arange(120) / 120
    corners = [(18.0 * math.cos(a), 14.0 * math.sin(a), 0.8) for a in angle]
    gf.create_electrode(w, "polyline", name="A", vertices=corners, closed=True)
    gf.create_source(w, attached_to="A", magnitude=1.0)
    result = w.solve(gf.create_engine())
    change = _loops._change([w.electrodes[0]], result, w, 0, 5.0)
    assert len(change.current) == 120


@pytest.mark.parametrize("edit", ["series", "sources", "directions", "side", "world"])
def test_finding_6_an_edited_result_keeps_its_voltages(edit) -> None:
    """The check of the loops neither raises nor changes a voltage."""
    w, _ = _loop_beside((100.0,), (6.0, 6.0), "pen", 0.0)
    result = w.solve(gf.create_engine())
    sources, metadata, world = result.point_sources, result.metadata, w
    if edit == "series":  # no record of the image series: the defaults
        metadata = {**metadata, "series": None}
    elif edit == "sources":
        sources = [s for s in sources if s.electrode_name != "A"]
    elif edit == "directions":  # results written before 2026.11
        sources = [s.model_copy(update={"direction": None}) for s in sources]
    elif edit == "side":
        sources = [s for s in sources if s.position[0] < 2.9]
    else:
        world = gf.create_world(soil=w.soil)
        gf.create_electrode(world, "ring", name="A", center=(0, 0, 0.8), radius=3.0)
    edited = result.model_copy(update={"point_sources": sources, "metadata": metadata})
    touched, record = _recorded(
        lambda: safety.touch_voltage(edited, world, electrode="A")
    )
    foot = edited.potential(np.array([[4.0, 0.0, 0.0]]))[0]
    expected = result.electrode_potentials["A"][0] - foot
    assert touched == pytest.approx(expected, rel=1e-12)
    assert not _of(record, "RuntimeWarning")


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
    """``image``: the ring at the PEN; points: pieces longer than twice the depth."""
    cases = [
        ("image", None, 5.0, "UniformCurrentFieldWarning"),
        ("image", None, 0.5, "UniformCurrentFieldWarning"),
        ("mom", "point", 2.0, "PointKernelDistanceWarning"),
        ("mom", "point", 1.0, None),
        ("mom", None, 5.0, None),
    ]
    for backend, kernel, piece, category in cases:
        w = _station_with_bare_pen(piece)
        engine = gf.create_engine(backend=backend, kernel=kernel, segment_length=0.5)
        result = w.solve(engine)
        _, record = _recorded(
            lambda r=result, world=w: safety.touch_voltage(r, world, electrode="A")
        )
        assert [r.category.__name__ for r in record] == [category] * bool(category)
        if category == "PointKernelDistanceWarning":
            assert "'PEN'" in str(record[0].message)


def test_finding_7_the_message_gives_the_voltage_of_line_sources() -> None:
    """The value named in the message agrees with a solve with 0.25 m pieces."""
    engine = _point_mom(0.5)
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


def test_finding_7_a_result_of_another_program_gets_the_advice_as_well() -> None:
    """Its backend is not in the registry."""
    world = _station_with_bare_pen(2.0)
    result = world.solve(_point_mom(0.5)).model_copy(update={"backend": "elsewhere"})
    _, record = _recorded(lambda: safety.touch_voltage(result, world, electrode="A"))
    assert "Use the line kernel" in str(record[0].message)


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
    result = w.solve(_point_mom(1.0))
    _, record = _recorded(
        lambda: safety.touch_voltage_envelope(result, w, electrode="A", distance=1.0)
    )
    assert not _of(record, "PointKernelDistanceWarning")
    _, record = _recorded(
        lambda: safety.touch_voltage(result, w, electrode="A", distance=1.0)
    )
    assert len(_of(record, "PointKernelDistanceWarning")) == 1


@pytest.mark.parametrize(
    ("world", "engine", "position"),
    [
        # 13 % too low above the head of a rod at 0.5 m, default segments
        ("rod", {}, (0.0, 0.0, 0.0)),
        # +11 % above a piece and -10 % between two pieces of a bare conductor
        ("pen", {}, (32.21, 0.0, 0.0)),
        ("pen", {}, (33.0, 0.0, 0.0)),
    ],
)
def test_finding_7_step_voltage_above_a_wire(world, engine, position) -> None:
    """A step from above a wire outwards, with a segment one distance long.

    Checked up to half a segment length before, and the advised length kept an
    error of 10 %. Now the advised one leaves less than 4 % and is silent. Above
    a rod head it is a quarter of the distance: half of it leaves 7 %.
    """

    def solve(length: float):
        if world == "pen":
            w = _station_with_bare_pen(length)
            return w, w.solve(_point_mom(0.5))
        w = gf.create_world(soil=gf.HomogeneousSoil(rho=100.0))
        gf.create_electrode(w, "rod", name="A", position=(0, 0, 0.5), length=2.0)
        gf.create_source(w, attached_to="A", magnitude=1.0)
        return w, w.solve(_point_mom(length))

    def step(length: float):
        w, result = solve(length)
        return _recorded(
            lambda: abs(
                safety.step_voltage(
                    result, position=position, direction=(0, 1, 0), world=w
                )
            )
        )

    _, record = step(1.6 if world == "pen" else 0.5)
    (text,) = _of(record, "PointKernelDistanceWarning")
    advised = float(re.search(r"segments of at most ([\d.]+) m", text)[1])
    assert advised == pytest.approx(0.8 if world == "pen" else 0.125, rel=0.05)
    voltage, record = step(advised)
    assert not _of(record, "PointKernelDistanceWarning")
    assert voltage == pytest.approx(step(0.25 * advised)[0], rel=0.04)
    if world == "rod":
        reference = ThinWire((100.0,))
        radius = solve(advised)[0].electrodes[0].wire_radius
        reference.wire((0, 0, 0.5), (0, 0, 2.5), 120, radius)
        reference.solve({0: 1.0})
        near, far = reference.potential(np.array([[0.0, 0, 0], [0.0, 1, 0]]))
        assert voltage == pytest.approx(near - far, rel=0.04)


@pytest.mark.parametrize(
    ("soil", "sides", "distance", "length", "corner"),
    [
        # above a corner no wire ends: the distance is short enough
        ((100.0,), (10.0, 10.0), 0.3, 4.0, True),
        ((30.0, 1000.0, 4.0), (40.0, 6.0), 0.3, 4.0, False),
    ],
)
def test_finding_7_advice_beside_a_closed_polyline(
    soil, sides, distance, length, corner
) -> None:
    """Points of long segments: the advised length leaves less than 3 %.

    The advice at a corner was a quarter of the distance, as above a rod head.
    The line kernel is within 1 % with the long segments already.
    """
    w, reference = _loop_beside(soil, sides, None, 0.0)

    def touch(engine):
        result = w.solve(engine)
        direction = (1.0, 1.0, 0.0) if corner else (0.0, 1.0, 0.0)
        return _recorded(
            lambda: abs(
                safety.touch_voltage(
                    result, w, electrode="A", distance=distance, direction=direction
                )
            )
        )

    _, record = touch(_point_mom(length))
    (text,) = _of(record, "PointKernelDistanceWarning")
    advised = float(re.search(r"segments of at most ([\d.]+) m", text)[1])
    assert advised == pytest.approx(math.hypot(0.8, distance), rel=0.05)
    offset = distance * math.sqrt(0.5) if corner else distance
    foot = [[0.5 * sides[0] + offset if corner else 0.0, 0.5 * sides[1] + offset, 0.0]]
    expected = reference.solve({0: 1.0})[0] - reference.potential(np.array(foot))[0]
    voltage, record = touch(_point_mom(advised))
    assert voltage == pytest.approx(expected, rel=0.03)
    assert not record
    voltage, record = touch(gf.create_engine(backend="mom", segment_length=length))
    assert voltage == pytest.approx(expected, rel=0.01)
    assert not record


def test_finding_7_a_step_across_a_wire_has_no_voltage() -> None:
    """0 V with points and with lines: the test compared 0 with 5 % of 0."""
    w = _station_with_bare_pen(2.0)
    result = w.solve(_point_mom(0.5))
    voltage, record = _recorded(
        lambda: safety.step_voltage(
            result, position=(30, -0.5, 0), direction=(0, 1, 0), world=w
        )
    )
    assert abs(voltage) < 1e-9
    assert not record


@pytest.mark.parametrize(
    ("backend", "layers"), [("mom", 2), ("image", 2), ("mom_sommerfeld", 3)]
)
def test_finding_3_the_line_kernel_solves_where_it_is_named(backend, layers) -> None:
    """The advice of the message works with the same engine, for any soil."""
    rhos = [100.0, 300.0, 30.0][:layers]
    soil = gf.MultiLayerSoil(
        layers=[
            gf.SoilLayer(rho=r, h=3.0 if k < layers - 1 else None)
            for k, r in enumerate(rhos)
        ]
    )
    w = gf.create_world(soil=soil)
    for name, y in (("A", 0.0), ("B", 0.05)):
        gf.create_electrode(w, "strip", name=name, start=(0, y, 0.8), end=(10, y, 0.8))
    gf.create_conductor(w, start="A", end="B")
    gf.create_source(w, attached_to="A", magnitude=1.0)
    engine = gf.create_engine(backend=backend, kernel="point")
    (text,) = _of(_recorded(lambda: w.solve(engine))[1], "PointKernelDistanceWarning")
    assert "the line kernel (Engine.kernel='line', the default), which" in text
    solved = [
        w.solve(gf.create_engine(backend=backend, kernel="line", segment_length=s))
        for s in (0.5, 0.125)
    ]
    coarse, fine = (result.input_impedance()[0].real for result in solved)
    assert coarse == pytest.approx(fine, rel=0.005)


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


@pytest.mark.parametrize(
    ("frequencies", "named"),
    [
        ([50.0, 1000.0], "stays below 5 % up to 50 Hz"),
        ([50.0, 100.0, 250.0, 1000.0], "stays below 5 % up to 100 Hz"),
        ([500.0, 1000.0], "at the lowest one: read the values with this error."),
    ],
)
def test_finding_1_the_message_names_what_was_solved(frequencies, named) -> None:
    """The change is 5 % at 124 Hz (solve with 32 frequencies, 5 Hz … 2 kHz).

    2026.11.0 said nothing; an interpolated limit was up to 7 times too high in
    other networks.
    """
    world = _network(gf.TwoLayerSoil(rho_1=30.0, rho_2=1000.0, h_1=5.0))
    engine = gf.create_engine(frequencies=frequencies, segment_length=2.0)
    (hit,) = _of(_recorded(lambda: world.solve(engine))[1], "GalvanicFrequencyWarning")
    assert named in hit


def _five_rods() -> gf.World:
    """1 A into the first of five rods 400 m apart, 10/1000 Ω·m, ``h_1`` = 40 m."""
    w = gf.create_world(soil=gf.TwoLayerSoil(rho_1=10.0, rho_2=1000.0, h_1=40.0))
    for k in range(5):
        gf.create_electrode(
            w,
            "rod",
            name=f"E{k}",
            position=(400.0 * k, 0, 0.8),
            length=3.0,
            wire_radius=0.01,
        )
        if k:
            gf.create_conductor(
                w,
                start=f"E{k - 1}",
                end=f"E{k}",
                cross_section=95e-6,
                wire_radius=0.0055,
                inductance_model="neumann",
            )
    gf.create_source(w, attached_to="E0", magnitude=1.0)
    return w


def _frequency_warnings(w: gf.World, frequencies: list[float]) -> list[str]:
    """Messages of a solve; Carson's series saves 15 s here."""
    engine = gf.create_engine(
        frequencies=frequencies,
        segment_length=4.0,
        earth_inductive_model="carson_series",
    )
    return _of(_recorded(lambda: w.solve(engine))[1], "GalvanicFrequencyWarning")


def test_finding_1_largest_change_below_the_highest_frequency() -> None:
    """Five rods 400 m apart: 7.2 % at 50 Hz, 4.9 % at 1 kHz.

    By a full solve with the frequency term: a check of the highest frequency
    alone says nothing.
    """
    (hit,) = _frequency_warnings(_five_rods(), [50.0, 250.0, 1000.0])
    named = re.search(r"at (\S+) Hz \(magnitude \+(\S+) %", hit)
    assert named[1] == "50"
    assert float(named[2]) == pytest.approx(7.2, abs=0.4)


@pytest.mark.parametrize("at", ["electrode", "junction"])
def test_finding_1_sources_of_opposite_sign_warn(at) -> None:
    """+1 A at the station, -0.9 A at a house: voltage over current changes by 8.8 %.

    At the station and 1 kHz, by a solve with the frequency term. The estimate
    was 1.1 %, of the powers of both sources, which nearly cancel; with the
    second source at a junction bonded to the house it stayed so.
    """
    world = _network(gf.TwoLayerSoil(rho_1=30.0, rho_2=1000.0, h_1=5.0))
    if at == "junction":
        gf.create_junction(world, name="J", position=(90.0, 4.0, 0.8))
        gf.create_conductor(world, start="J", end="H0_2")
    gf.create_source(
        world, attached_to="J" if at == "junction" else "H0_2", magnitude=-0.9
    )
    engine = gf.create_engine(frequencies=[1000.0], segment_length=2.0)
    (hit,) = _of(_recorded(lambda: world.solve(engine))[1], "GalvanicFrequencyWarning")
    named = re.search(r"at '(\w+)' by about (\S+) %", hit)
    assert named[1] == "S"
    assert float(named[2]) == pytest.approx(8.8, abs=0.5)


def test_finding_1_source_on_a_junction_counts_where_it_lies() -> None:
    """+1 A at the first, -0.5 A at a junction at the last of five rods, 1 kHz.

    A solve with the frequency term changes voltage over current by 3.8 % and
    2.9 %: no warning. At the place of the first rod the estimate is 8.9 %.
    """
    w = _five_rods()
    gf.create_junction(w, name="J", position=(1600.0, 1.0, 0.8))
    gf.create_conductor(w, start="J", end="E4")
    gf.create_source(w, attached_to="J", magnitude=-0.5)
    assert not _frequency_warnings(w, [1000.0])


def test_finding_1_source_with_a_return_electrode_beside_another() -> None:
    """1 A from the station to a house, 0.3 A into another one, at 1 kHz.

    A solve with the frequency term changes voltage over current by 1.5 % and
    11.9 %.
    """
    world = _network(gf.TwoLayerSoil(rho_1=30.0, rho_2=1000.0, h_1=5.0))
    world.sources.clear()
    gf.create_source(world, attached_to="S", return_to="H0_4", magnitude=1.0)
    gf.create_source(world, attached_to="H1_0", magnitude=0.3)
    engine = gf.create_engine(frequencies=[1000.0], segment_length=2.0)
    (hit,) = _of(_recorded(lambda: world.solve(engine))[1], "GalvanicFrequencyWarning")
    named = re.search(r"at '(\w+)' by about (\S+) %", hit)
    assert named[1] == "H1_0"
    assert float(named[2]) == pytest.approx(11.9, abs=1.2)


def test_finding_1_a_source_of_0_volt_is_a_short() -> None:
    """An ammeter (0 V source) between station and PEN changes no estimate.

    Its voltage is round-off, 4e-16 V: the estimate over it was random, 27 %
    with the wrong sign here, and a strip read 1e+02 % too low.
    """
    from groundfield.solver._advisories import (
        galvanic_frequency_changes,
        long_electrode_errors,
    )

    found = []
    for ammeter in (False, True):
        w = gf.create_world(soil=gf.TwoLayerSoil(rho_1=30.0, rho_2=1000.0, h_1=5.0))
        gf.create_electrode(w, "ring", name="A", center=(0, 0, 0.8), radius=2.0)
        gf.create_electrode(w, "strip", name="S", start=(3, 0, 0.8), end=(13, 0, 0.8))
        previous = "S"
        for k in range(4):
            name = f"H{k}"
            center = (40.0 + 30.0 * k, 4.0, 0.8)
            gf.create_electrode(w, "ring", name=name, center=center, radius=4.0)
            gf.create_conductor(w, start=previous, end=name, cross_section=50e-6)
            previous = name
        if ammeter:
            gf.create_source(
                w, attached_to="A", return_to="S", kind="voltage", magnitude=0.0
            )
        else:
            gf.create_conductor(w, start="A", end="S")
        gf.create_source(w, attached_to="A", magnitude=1.0)
        result = w.solve(gf.create_engine(frequencies=[50.0, 1000.0]))
        changes = galvanic_frequency_changes(w, result)
        found.append([change for _, change, _ in changes])
        assert not long_electrode_errors(w, result)
    assert np.abs(found[1]) == pytest.approx(np.abs(found[0]), rel=1e-6)
    assert abs(found[0][1]) > 0.05


def test_finding_1_the_check_costs_a_few_evaluations(monkeypatch) -> None:
    """Six evaluations for 16 frequencies, the lowest and the highest among them.

    It was one per frequency.
    """
    from groundfield.solver import _advisories

    calls = []
    original = _advisories.frequency_term
    monkeypatch.setattr(
        _advisories,
        "frequency_term",
        lambda *args: calls.append(args[1]) or original(*args),
    )
    world = _network(gf.TwoLayerSoil(rho_1=30.0, rho_2=1000.0, h_1=5.0))
    frequencies = [0.0, *np.geomspace(50.0, 1000.0, 16)]
    engine = gf.create_engine(frequencies=frequencies, segment_length=2.0)
    _, record = _recorded(lambda: world.solve(engine))
    assert len(_of(record, "GalvanicFrequencyWarning")) == 1
    assert len(calls) == 6 and set(calls) <= set(frequencies)
    assert (calls[0], calls[-1]) == pytest.approx((50.0, 1000.0))


@pytest.mark.parametrize(
    "soil", [(30.0, 1000.0, 5.0), (100.0, 10.0, 5.0), (30.0, 1000.0, 0.1)]
)
def test_finding_1_quadrature_of_the_frequency_term(soil) -> None:
    """1 m … 5 km in one call against fine panels, at most 1e-4 apart.

    The number of nodes grew with extent over ``h_1``: 5.9 s for the last soil.
    """
    from scipy.special import j0

    from groundfield.solver._advisories import _layer_voltage, frequency_term
    from groundfield.solver._layered import as_layer_stack

    rho_1, rho_2, h_1 = soil
    stack = as_layer_stack(gf.TwoLayerSoil(rho_1=rho_1, rho_2=rho_2, h_1=h_1))
    z = 0.5 * h_1
    start = time.perf_counter()
    values = frequency_term(np.geomspace(1.0, 5000.0, 41), 1000.0, stack, z)
    assert time.perf_counter() - start < 1.0
    omega = 2000.0 * math.pi
    node, weight = np.polynomial.legendre.leggauss(8)
    for r, value in ((1.0, values[0]), (5000.0**0.5, values[20])):
        top = 400.0 / r + 20.0 / h_1
        edges = np.concatenate(
            [[0.0], np.geomspace(1e-8, 1.0 / r, 60), np.arange(2.0 / r, top, 1.0 / r)]
        )
        half = 0.5 * np.diff(edges)[:, None]
        lam = (0.5 * (edges[:-1] + edges[1:])[:, None] + half * node).ravel()
        voltage = (
            _layer_voltage(lam, omega, stack, z, magnetic=False)
            - _layer_voltage(lam, 0.0, stack, z, magnetic=False)
            - _layer_voltage(lam, omega, stack, z, magnetic=True)
        )
        integral = np.dot((half * weight).ravel() * j0(lam * r), voltage / lam)
        assert abs(value / (integral / (2.0 * math.pi)) - 1.0) < 1e-4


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


def test_finding_12_the_advice_builds_a_world() -> None:
    """A conductor with the options of the message, from an electrode on.

    The message named three options; without a cross section the conductor is
    refused, and without an electrode the world.
    """
    w = gf.create_world(soil=gf.HomogeneousSoil(rho=100.0))
    gf.create_electrode(w, "strip", name="S", start=(0, 0, 0.8), end=(300, 0, 0.8))
    gf.create_source(w, attached_to="S", magnitude=1.0)
    engine = gf.create_engine(frequencies=[50.0])
    _, record = _recorded(lambda: w.solve(engine))
    (text,) = _of(record, "LongElectrodeWarning")
    options = dict(re.findall(r"(\w+)='(\w+)'", text[text.index("Model them") :]))
    assert "discretize_segment_length" in text and "resistivity" in text
    assert "from an electrode at the feed" in text
    w = gf.create_world(soil=gf.HomogeneousSoil(rho=100.0))
    gf.create_electrode(w, "strip", name="S", start=(0, 0, 0.8), end=(2, 0, 0.8))
    gf.create_junction(w, name="end", position=(300, 0, 0.8))
    gf.create_junction(w, name="start", position=(2, 0, 0.8))
    gf.create_conductor(w, start="S", end="start")
    gf.create_conductor(
        w,
        start="start",
        end="end",
        discretize_segment_length=5.0,
        resistivity=0.15e-6,
        **options,
    )
    gf.create_source(w, attached_to="S", magnitude=1.0)
    result, record = _recorded(lambda: w.solve(engine))
    assert not _of(record, "LongElectrodeWarning")
    assert result.input_impedance()[0].real > 0.5


@pytest.mark.parametrize(("length", "expected"), [(190.0, 0), (215.0, 1)])
def test_finding_12_the_limit_is_10_percent(length, expected) -> None:
    """9.1 % and 11.1 % at 50 Hz in 100 Ω·m."""
    w = gf.create_world(soil=gf.HomogeneousSoil(rho=100.0))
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
    assert len(_of(record, "LongElectrodeWarning")) == expected


def test_finding_12_closed_polyline_is_not_checked() -> None:
    """A closed loop of 4 x 75 m is fed from two sides: no estimate for a strip."""
    corners = [(0, 0, 0.8), (75, 0, 0.8), (75, 75, 0.8), (0, 75, 0.8)]
    engine = gf.create_engine(frequencies=[50.0])
    for closed in (False, True):
        w = gf.create_world(soil=gf.HomogeneousSoil(rho=100.0))
        gf.create_electrode(
            w, "polyline", name="P", vertices=corners, closed=closed, wire_radius=0.005
        )
        gf.create_source(w, attached_to="P", magnitude=1.0)
        _, record = _recorded(lambda w=w: w.solve(engine))
        assert len(_of(record, "LongElectrodeWarning")) == (not closed)


def test_finding_12_long_star_warns() -> None:
    """Four arms of 300 m in 100 Ω·m, fed at the centre; nothing was said before.

    Against steel conductors with a leaking piece every 10 m: 14.8 % too low.
    """
    w = gf.create_world(soil=gf.HomogeneousSoil(rho=100.0))
    gf.create_electrode(
        w,
        "star",
        name="G",
        center=(0, 0, 0.8),
        n_arms=4,
        arm_length=300.0,
        wire_radius=0.005,
    )
    gf.create_source(w, attached_to="G", magnitude=1.0)
    line = gf.create_world(soil=gf.HomogeneousSoil(rho=100.0))
    gf.create_electrode(
        line, "rod", name="a", position=(0, 0, 0.8), length=0.1, wire_radius=0.005
    )
    for k, (x, y) in enumerate([(300, 0), (0, 300), (-300, 0), (0, -300)]):
        gf.create_junction(line, name=f"j{k}", position=(x, y, 0.8))
        gf.create_conductor(
            line,
            start="a",
            end=f"j{k}",
            wire_radius=0.005,
            cross_section="from_radius",
            resistivity=0.15e-6,
            coupling_to_soil="galvanic",
            inductance_model="neumann",
            discretize_segment_length=10.0,
        )
    gf.create_source(line, attached_to="a", magnitude=1.0)
    engine = gf.create_engine(frequencies=[50.0])
    star, record = _recorded(lambda: w.solve(engine))
    true, _ = _recorded(lambda: line.solve(engine))
    error = 1.0 - abs(star.input_impedance()[0] / true.input_impedance()[0])
    (hit,) = _of(record, "LongElectrodeWarning")
    named = re.search(r"Fed at its centre, .* read about (\S+) % too low", hit)
    assert float(named[1]) == pytest.approx(100.0 * error, abs=1.5)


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
