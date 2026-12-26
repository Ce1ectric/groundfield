"""Findings of the solver comparison of 2026-12: one test per finding.

The comparison set groundfield 2026.11.0 against independent calculations and
against other open-source engines. For every finding at least one test here
fails on 2026.11.0 (commit ``1ef00e8``). Reference values come
from :mod:`tests.benchmarks.thin_wire`, a Galerkin solver that shares no code
with groundfield, from closed forms or from ``empymod``
(:mod:`tests.benchmarks.test_published_networks`).

Thirty cases pass on 2026.11.0 as well, on purpose: those that expect no
warning (findings 1, 3, 6, 12), the conductors with a free end (2), four
down-leads that ``image`` had right within the tolerance (5), the conductor in
pieces in 300 / 100 Ω·m (9), the 1000 Ω·m case of close wires (11), and two
mixed worlds and the 27 mm wire that keep the source radius of 6 cm (10).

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

import numpy as np
import pytest

import groundfield as gf
from groundfield import safety
from groundfield.diagnostics import diagnose
from groundfield.references.pollaczek import pollaczek_mutual_impedance
from groundfield.solver import _kernels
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


def test_finding_4_map_below_a_thin_top_layer_needs_little_memory() -> None:
    """Surface map of a grid of 10 m pieces, 3000 / 50 Ω·m, 0.1 m top layer.

    Seven hundred near images per pair, kept as sparse entries, took 3.7 GB
    and 30 s for these 1600 points in the first form of the correction.
    """
    import tracemalloc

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
    tracemalloc.start()
    try:
        potential = _kernels._lower_layer_field(
            points,
            middle,
            np.ones(40, dtype=complex),
            gf.TwoLayerSoil(rho_1=3000.0, rho_2=50.0, h_1=0.1),
            1e-3,
            line=line,
        )
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 100e6
    some = np.arange(0, 1600, 133)
    exact = segment_potential(
        soil, points[some], middle - 5.0 * tangent, middle + 5.0 * tangent, 1e-9
    ).sum(axis=1)
    assert potential[some].real == pytest.approx(exact, rel=3e-6)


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
    assert generation.size <= 80
    m = np.arange(1.0, 20.0 + math.log(1e-16) / math.log(abs(ratio)))[::-1]
    for x in (0.0, 0.4 * length, 3.0 * length):
        few = weight @ _line_minus_point(0.2 * generation, x, length)
        series = np.sum(ratio**m * _line_minus_point(0.2 * m, x, length))
        points = 1.0 / math.hypot(0.2, x) + abs(np.sum(ratio**m / np.hypot(0.2 * m, x)))
        assert abs(few - series) < 2e-8 * points


def test_finding_4_far_images_as_points() -> None:
    """``image_far_field="point"``: the images of 2026.11 blended pair by pair.

    The dense form of the lower layer against the sparse one of the upper.
    """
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
    _, _, series = _kernels._lower_layer_images(soil, False, True)
    dense = _kernels._lower_layer_series(points, line, current, soil, series, False)[0]
    images = [
        (factor * (-2.0 / 3.0) ** m, m * step, sign)
        for factor, step, sign in series
        for m in range(1, 97)
    ]
    sparse, pair = (
        _kernels._line_field_correction(points, line, current, 1e-7, im, "point")[0]
        for im in (images, None)
    )
    assert dense == pytest.approx(sparse - pair, rel=1e-9)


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


def _slanted_lead(angle: float) -> tuple[tuple, tuple]:
    """Ends of a lead from 0.8 m to 4 m at ``angle`` degrees to the horizontal."""
    return (2.0, 0.0, 0.8), (2.0 + 3.2 / math.tan(math.radians(angle)), 0.0, 4.0)


@pytest.mark.parametrize(
    ("engine_kw", "pieces", "angle"),
    [
        ({"backend": "mom"}, 1, 52.0),
        ({"backend": "mom"}, 3, 64.0),
        ({"backend": "mom_sommerfeld"}, 1, 64.0),
        ({"kernel": "point"}, 1, 64.0),
    ],
    ids=["mom, 1 piece", "mom, 3 pieces", "mom_sommerfeld", "point"],
)
def test_finding_5_point_form_refuses_a_flat_lead(engine_kw, pieces, angle) -> None:
    """The point form is off by +27 % at 52° here, at every piece length.

    2026.11.0 refused the lead as well. Way out: the line kernel or 65°.
    """
    from groundfield.solver.registry import BackendCapabilityError

    w = _lead_world((1000.0, 30.0, 3.0), *_slanted_lead(angle), pieces)
    with pytest.raises(BackendCapabilityError, match="65 degrees") as info:
        w.solve(gf.create_engine(**engine_kw))
    text = str(info.value)
    assert "conductor 'lead'" in text and f"{angle:g} degrees" in text
    assert "line" in text
    assert "here below" not in text and "finer" not in text


def test_finding_5_point_form_solves_a_steep_lead() -> None:
    """At 66° ``mom`` is 5 % high and says so; a piece length does not help."""
    soil = (1000.0, 30.0, 3.0)
    expected = _lead_reference(soil, *_slanted_lead(66.0), n=16)
    for pieces in (1, 3):
        w = _lead_world(soil, *_slanted_lead(66.0), pieces)
        result, record = _recorded(lambda w=w: w.solve(gf.create_engine(backend="mom")))
        error = result.input_impedance()[0].real / expected - 1.0
        assert 0.03 < error < 0.055
        (text,) = _of(record, "PointKernelInterfaceWarning")
        assert "+5.1 % at 65" in text
        assert "here below" not in text and "finer" not in text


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
    the axisymmetric ``fem`` still named ``mom_sommerfeld`` as the way out.
    """
    pytest.importorskip("skfem")
    from groundfield.solver import FemOptions

    w = _lead_world((300.0, 50.0, 1.5), (2.0, 0.0, 0.8), (2.0, 0.0, 1.55), 1)
    layers = [(300.0, 1.5), (50.0, 2.0), (100.0, None)]
    w.soil = gf.MultiLayerSoil(layers=[gf.SoilLayer(rho=r, h=h) for r, h in layers])
    with pytest.raises(ValueError, match="n_layers=3 is not supported"):
        w.solve(gf.create_engine(backend="mom_sommerfeld"))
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
            100.0, 0.005, 0.05
        ),
    )
    gf.create_source(w, attached_to="F", magnitude=1.0)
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
    ("rho", "radius"), [(500.0, 0.072), (1000.0, 0.085), (3000.0, 0.096)]
)
def test_finding_10_encased_wire_in_resistive_soil(rho, radius) -> None:
    """The 3-D model solves an encased electrode in 500 Ω·m and more.

    It raised a bare ``ValueError`` after meshing from 460 Ω·m on: the source
    lay inside the shell. Between ``mom`` and ``image`` (one uniform current).
    """
    pytest.importorskip("skfem")
    pytest.importorskip("pyamg")
    from groundfield.solver import FemOptions

    w = _encased_strip(rho)
    result = w.solve(
        gf.create_engine(backend="fem", options={"fem": FemOptions(growth=1.0)})
    )
    fem = result.input_impedance()[0].real
    assert result.metadata["fem_source_radius"] == pytest.approx(radius, abs=1e-3)
    low, high = (
        w.solve(gf.create_engine(backend=b, segment_length=0.2))
        .input_impedance()[0]
        .real
        for b in ("mom", "image")
    )
    assert low < fem < high
    assert high / low < 1.05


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
    assert advised == pytest.approx(0.0855, abs=2e-4)
    taken = _radius_taken(monkeypatch, _encased_strip(1000.0), source_radius=advised)
    assert taken == advised


@pytest.mark.parametrize(
    ("rhos", "shell_radius", "tip", "radius"),
    [
        ((200.0, 20.0), 0.15, 1.15, 0.083),
        ((150.0, 15.0), 0.15, 1.30, 0.060),
        ((200.0, 20.0), 0.055, 1.20, 0.060),
    ],
)
def test_finding_10_encased_wire_enlarges_the_source_no_more_than_needed(
    monkeypatch, rhos, shell_radius, tip, radius
) -> None:
    """An encased ring around a bare rod with a short end in the lower layer.

    One radius serves the whole world. As wide as the shell (27.6 and 10.1 cm)
    it makes the rod read +2.90 / +1.49 / +1.15 % against the axisymmetric
    model, with these radii +0.99 / +0.23 / +0.71 % (2026.11.0, 6 cm: +0.72 /
    +0.31 / +0.49 %).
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
            100.0, 0.005, shell_radius
        ),
    )
    gf.create_electrode(
        w, "rod", name="A", position=(0, 0, 0), length=tip, wire_radius=0.008
    )
    gf.create_source(w, attached_to="F", magnitude=1.0)
    assert _radius_taken(monkeypatch, w) == pytest.approx(radius, abs=1e-3)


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
    assert "at most 0.064 m" in text and "Use source_radius" not in text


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
    1.77 cm.
    """
    pytest.importorskip("skfem")
    pytest.importorskip("pyamg")
    from groundfield.solver.fem import _solid

    seen = []
    monkeypatch.setattr(
        _solid, "_warn_short_ends", lambda hits, r_src, smaller: seen.append(smaller)
    )
    for tip in (1.47, 1.50, 1.55):
        w, _ = _rod_model(tip)
        seen.clear()
        assert _radius_taken(monkeypatch, w) == 0.06
        advised = seen[0]
        assert 0.0176 < advised < 0.06
        seen.clear()
        assert _radius_taken(monkeypatch, w, source_radius=advised) == advised
        assert not seen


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
    assert hit.length == pytest.approx(length)
    assert 100.0 * hit.error == pytest.approx(measured, rel=0.25)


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
    assert [hit.length for hit in hits] == pytest.approx([x for _, x in expected])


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
        ("mom", None, 0.05, True, True),
        ("mom", None, 0.1, True, True),
        ("mom", None, 0.2, False, True),  # +0.7 %: below the 3 % of the solve
        ("mom", None, 0.25, False, False),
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
        assert "backend='image'" in hits[0]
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
        solved = _two_strips(0.05).solve(
            gf.create_engine(backend="mom", segment_length=0.5)
        )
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
    """Largest error of ``mom`` over the largest potential, and the warnings."""
    engine = gf.create_engine(backend="mom", segment_length=segment_length)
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
    """The potential named in the message against the independent solver.

    ``mom`` reads 17 % … 301 % too much here; the message named three fixed
    examples of at most 16.8 % for every distance.
    """
    w = _two_strips(distance)
    if not bonded:
        w.conductors.clear()
    result, error, (hit,) = _solved_strips(w, segment_length)
    assert error > 0.15
    named = re.search(r"along '(\w)' is (\S+) V instead of (\S+) V", hit)
    name, estimate, solved = named[1], float(named[2]), float(named[3])
    assert solved == pytest.approx(result.electrode_potentials[name][0].real, rel=1e-3)
    assert estimate == pytest.approx(_reference_of_strips(w)[name], rel=0.12)
    assert ("backend='image'" in hit) == bonded  # not for the passive strip


@pytest.mark.parametrize("angle", [20.0, 45.0, 90.0])
def test_finding_3_crossing_wires_warn(angle) -> None:
    """Strips that cross 5 cm apart with segment midpoints on top of each other.

    ``mom`` returns -18 Ω … -2 Ω for a strip of 13.8 Ω, without a word before.
    With 20 instead of 21 segments the crossing lies between the midpoints and
    the error is 2 % at most.
    """
    w = _two_crossing_strips(angle, 0.05)
    engine = gf.create_engine(backend="mom", segment_length=10.0 / 21.0)
    result, error, hits = _solved_strips(w, 10.0 / 21.0)
    assert result.electrode_potentials["A"][0].real < 0.0 and error > 1.0
    assert len(hits) == 1 and "'A' and 'B', 0.05 m apart" in hits[0]
    (found,) = _categories(w, engine)["segment_spacing"]
    assert "crossing wires" in found.message
    assert found.data["distance_m"] == pytest.approx(0.05)
    _, error, hits = _solved_strips(w, 0.5)
    assert error < 0.03 and not hits
    engine = gf.create_engine(backend="mom", segment_length=0.5)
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
    engine = gf.create_engine(backend="mom", segment_length=segment_length)
    result, record = _recorded(lambda: w.solve(engine))
    error = result.input_impedance()[0].real / reference.solve({0: 1.0})[0] - 1.0
    assert abs(error) < 0.02
    assert not _of(record, "PointKernelDistanceWarning")
    assert "segment_spacing" not in _categories(w, engine)


def test_finding_3_image_is_not_recommended_for_a_star() -> None:
    """24 arms of 3 m as one segment each: 28 % too high with ``mom``."""
    w = gf.create_world(soil=gf.HomogeneousSoil(rho=100.0))
    gf.create_electrode(
        w, "star", name="G", center=(0, 0, 0.8), n_arms=24, arm_length=3.0
    )
    gf.create_source(w, attached_to="G", magnitude=1.0)
    engine = gf.create_engine(backend="mom", segment_length=3.0)
    (hit,) = _of(_recorded(lambda: w.solve(engine))[1], "PointKernelDistanceWarning")
    assert "two wires of 'G'" in hit and "shorter segments" in hit
    assert "backend='image'" not in hit


@pytest.mark.parametrize(
    ("backend", "severity"), [("mom", "warning"), ("image", "info")]
)
def test_finding_3_severity_of_proximity_follows_the_kernel(backend, severity) -> None:
    """``proximity`` is a warning with ``mom``, which has the point kernel only.

    2026.11.0 looked at ``Engine.kernel`` alone and called it information.
    """
    engine = gf.create_engine(backend=backend, segment_length=0.5)
    (found,) = _categories(_two_strips(0.02), engine)["proximity"]
    assert found.severity == severity


def test_finding_3_segments_that_follow_each_other_are_not_beside_each_other() -> None:
    """Straight runs, rings, joined crossings and T-joints do not warn."""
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


@pytest.mark.parametrize(
    ("soil", "surface", "touch"),
    [((1000.0, 30.0, 5.0), -73.4, 44.6), ((30.0, 1000.0, 2.0), -12.4, 98.0)],
)
def test_finding_6_the_message_gives_the_worst_of_the_soils(
    soil, surface, touch
) -> None:
    """1 m beyond a passive ring 0.5 m beside the station, ``image`` in %.

    The message named 35 % for the surface potential and no touch voltage.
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
    assert "down to -73 %, touch up to +98 %" in text


@pytest.mark.parametrize(
    ("start", "expected"), [((0.0, 0.3), 1), ((3.0, 0.0), 1), ((4.2, 0.0), 0)]
)
def test_finding_6_bare_conductor_across_a_ring_warns(start, expected) -> None:
    """A bare PEN from inside a ring across its wire: nothing was said before.

    ``image`` reads the touch voltage above the ring 13 % lower than ``mom``;
    with the PEN at the ring 9 % (that warned), 1.2 m outside it 6 %.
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
            assert len(_of(record, "UniformCurrentFieldWarning")) == expected
    if start[0] < 3.0:
        assert -0.15 < abs(touch["image"] / touch["mom"]) - 1.0 < -0.11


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
            # The uniform currents of ``image`` are wrong here, see the first case.
            assert "backend='image'" not in str(record[0].message)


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
    hits = _of(record, "PointKernelDistanceWarning")
    assert len(hits) == 1
    assert "backend='image'" in hits[0]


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


@pytest.mark.parametrize("frequencies", [[50.0, 1000.0], [1000.0], [50.0, 250.0, 1e3]])
def test_finding_1_the_message_names_where_the_error_reaches_5_percent(
    frequencies,
) -> None:
    """The change is 5 % at 124 Hz (solve with 32 frequencies, 5 Hz … 2 kHz).

    The message named the first requested frequency above it: 1000 Hz or 250 Hz.
    """
    world = _network(gf.TwoLayerSoil(rho_1=30.0, rho_2=1000.0, h_1=5.0))
    engine = gf.create_engine(frequencies=frequencies, segment_length=2.0)
    (hit,) = _of(_recorded(lambda: world.solve(engine))[1], "GalvanicFrequencyWarning")
    named = float(re.search(r"reaches 5 % at about (\S+) Hz", hit)[1])
    assert named == pytest.approx(124.0, rel=0.1)


def test_finding_1_sources_of_opposite_sign_warn() -> None:
    """+1 A at the station, -0.9 A at a house: voltage over current changes by 8.8 %.

    At the station and 1 kHz, by a solve with the frequency term. The estimate
    was 1.1 %, of the powers of both sources, which nearly cancel.
    """
    world = _network(gf.TwoLayerSoil(rho_1=30.0, rho_2=1000.0, h_1=5.0))
    gf.create_source(world, attached_to="H0_2", magnitude=-0.9)
    engine = gf.create_engine(frequencies=[1000.0], segment_length=2.0)
    (hit,) = _of(_recorded(lambda: world.solve(engine))[1], "GalvanicFrequencyWarning")
    named = re.search(r"at '(\w+)' by about (\S+) %", hit)
    assert named[1] == "S"
    assert float(named[2]) == pytest.approx(8.8, abs=0.5)


@pytest.mark.parametrize(
    ("soil", "limit"), [((30.0, 1000.0, 5.0), 10), ((100.0, 200.0, 2.0), 1)]
)
def test_finding_1_the_check_costs_a_few_evaluations(soil, limit, monkeypatch) -> None:
    """One evaluation below the limit, a handful above it, for 16 frequencies.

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
    rho_1, rho_2, h_1 = soil
    world = _network(gf.TwoLayerSoil(rho_1=rho_1, rho_2=rho_2, h_1=h_1))
    frequencies = list(np.geomspace(50.0, 1000.0, 16))
    _, record = _recorded(
        lambda: world.solve(
            gf.create_engine(frequencies=frequencies, segment_length=2.0)
        )
    )
    assert len(_of(record, "GalvanicFrequencyWarning")) == (limit > 1)
    assert calls[0] == pytest.approx(1000.0)
    assert len(calls) <= limit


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
