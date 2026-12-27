"""The line kernel of ``mom`` and ``mom_sommerfeld`` (solver comparison 2026-12).

Up to 2026.11.0 both engines had the point kernel only: every segment a point
source at its midpoint, the potential matched at the midpoints. Impedances did
not converge with the segment length (finding 8), wires closer than about half
a segment length gave wrong results (finding 3), and so did the touch voltage
above a bare conductor in long pieces (finding 7). With the line kernel, their
default since, source and potential are integrated along the segments.

The reference is the independent thin-wire solver of
``tests/benchmarks/thin_wire.py``. The golden cases, which pin
``kernel="point"``, show that the point kernel did not change.
"""

from __future__ import annotations

import itertools
import math
import warnings

import numpy as np
import pytest

import groundfield as gf
from groundfield.solver._guards import PointKernelInterfaceWarning
from groundfield.solver.registry import BackendCapabilityError
from tests.benchmarks.thin_wire import ThinWire

_SOILS = {
    "homogeneous": (100.0,),
    "1000/30": (1000.0, 30.0, 2.0),
    "30/1000": (30.0, 1000.0, 2.0),
}


def _soil(values: tuple[float, ...]):
    if len(values) == 1:
        return gf.HomogeneousSoil(rho=values[0])
    return gf.TwoLayerSoil(rho_1=values[0], rho_2=values[1], h_1=values[2])


def _mom(segment_length: float, **options) -> gf.Engine:
    return gf.create_engine(
        **{"backend": "mom", "segment_length": segment_length, **options}
    )


def _solve(world: gf.World, engine: gf.Engine) -> gf.FieldResult:
    """Solve; any warning of groundfield fails the test."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return world.solve(engine)


# ---------------------------------------------------------------------
# Finding 8: convergence with the segment length
# ---------------------------------------------------------------------


@pytest.mark.parametrize("soil", list(_SOILS))
def test_impedance_and_touch_voltage_of_a_rod_converge(soil) -> None:
    """Rod 3 m, also through ``h_1`` = 2 m.

    Homogeneous, against this reference (96 pieces, itself 0.07 % high): +0.32,
    +0.21 and +0.12 % at 0.5, 0.25 and 0.125 m; the points read -0.69, -1.16 and
    -1.46 %, their touch voltage -1.2 … -2.1 %.
    """
    values = _SOILS[soil]
    reference = ThinWire(values)
    reference.wire((0, 0, 0), (0, 0, 3), 96, 0.008)
    u = reference.solve({0: 1.0})[0]
    foot = np.array([[1.0, 0.0, 0.0]])
    expected = np.array([u, u - reference.potential(foot)[0]])
    w = gf.create_world(soil=_soil(values))
    gf.create_electrode(
        w, "rod", name="R", position=(0, 0, 0), length=3.0, wire_radius=0.008
    )
    gf.create_source(w, attached_to="R", magnitude=1.0)
    errors = []
    for segment_length in (0.5, 0.25, 0.125):
        result = _solve(w, _mom(segment_length))
        potential = result.electrode_potentials["R"][0].real
        solved = np.array([potential, potential - result.potential(foot)[0].real])
        errors.append(np.abs(solved / expected - 1.0))
    assert np.all(errors[0] < 1e-2) and np.all(errors[2] < 4e-3)
    if soil != "30/1000":  # within 0.02 % at every length there
        assert np.all(errors[0] > errors[1]) and np.all(errors[1] > errors[2])


def test_mom_sommerfeld_keeps_the_lines_below_the_interface() -> None:
    """A rod through ``h_1`` in 1 m segments: points read 4 % less."""
    w = gf.create_world(soil=_soil((1000.0, 30.0, 2.0)))
    gf.create_electrode(w, "rod", name="R", position=(0, 0, 0), length=3.0)
    gf.create_source(w, attached_to="R", magnitude=1.0)
    solved, expected = (
        _solve(w, _mom(1.0, backend=backend)).input_impedance()[0].real
        for backend in ("mom_sommerfeld", "mom")
    )
    assert solved == pytest.approx(expected, rel=1e-7)


# ---------------------------------------------------------------------
# Finding 3: wires close to each other
# ---------------------------------------------------------------------


def _strips(soil: tuple[float, ...], ends, bonded: bool = False):
    """Strips ``A`` (1 A), ``B``, …: the world and the potentials of the reference."""
    w = gf.create_world(soil=_soil(soil))
    reference = ThinWire(soil)
    for k, (start, end) in enumerate(ends):
        name = "AB"[k]
        gf.create_electrode(
            w, "strip", name=name, start=start, end=end, wire_radius=0.005
        )
        reference.wire(start, end, 100, 0.005, net=0 if bonded else k)
    if bonded:
        gf.create_conductor(w, start="A", end="B")
    gf.create_source(w, attached_to="A", magnitude=1.0)
    return w, np.broadcast_to(reference.solve({0: 1.0}), (len(ends),))


@pytest.mark.parametrize("backend", ["mom", "mom_sommerfeld"])
@pytest.mark.parametrize("bonded", [True, False], ids=["bonded", "passive"])
@pytest.mark.parametrize("soil", [(100.0,), (100.0, 400.0, 1.0)], ids=["1L", "2L"])
def test_strips_5_cm_apart(soil, bonded, backend) -> None:
    """0.5 m segments: +16.8 % bonded, +40 % for the passive strip with points."""
    ends = [((0, y, 0.8), (10, y, 0.8)) for y in (0.0, 0.05)]
    w, expected = _strips(soil, ends, bonded)
    solved = _solve(w, _mom(0.5, backend=backend)).electrode_potentials
    assert [solved[n][0].real for n in "AB"] == pytest.approx(expected, rel=5e-3)


@pytest.mark.parametrize("segment_length", [10.0 / 21.0, 0.5])
def test_strips_that_cross_5_cm_apart(segment_length) -> None:
    """Points on top of each other gave a negative resistance for 10 / 21 m."""
    ends = [((-5, 0, 0.8), (5, 0, 0.8)), ((0, -5, 0.85), (0, 5, 0.85))]
    w, expected = _strips((100.0,), ends)
    solved = _solve(w, _mom(segment_length)).electrode_potentials
    assert [solved[n][0].real for n in "AB"] == pytest.approx(expected, rel=1e-2)


# ---------------------------------------------------------------------
# Finding 5: bare conductors through the interface at any inclination
# ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "soil", [(1000.0, 30.0, 3.0), (30.0, 1000.0, 3.0)], ids=["1000/30", "30/1000"]
)
def test_flat_conductor_through_the_interface(soil) -> None:
    """One piece from 0.8 m to 4 m depth at a ring, 8 degrees to the horizontal.

    Points refuse it. The lines are within 1.3 % from 4 to 90 degrees.
    """
    slope = np.radians(8.0)
    length = 3.2 / np.sin(slope)
    end = (2.0 + 3.2 / np.tan(slope), 0.0, 4.0)
    reference = ThinWire(soil)
    reference.ring((0, 0, 0.8), 2.0, 32, 0.005)
    reference.wire((2.0, 0, 0.8), end, 48, 0.005)
    w = gf.create_world(soil=_soil(soil))
    gf.create_electrode(w, "ring", name="S", center=(0, 0, 0.8), radius=2.0)
    gf.create_junction(w, name="a", position=(2.0, 0, 0.8))
    gf.create_junction(w, name="b", position=end)
    gf.create_conductor(w, start="S", end="a")
    gf.create_conductor(
        w,
        start="a",
        end="b",
        wire_radius=0.005,
        cross_section="from_radius",
        coupling_to_soil="galvanic",
        discretize_segment_length=1.01 * length,
    )
    gf.create_source(w, attached_to="S", magnitude=1.0)
    solved = _solve(w, _mom(0.5)).input_impedance()[0].real
    assert solved == pytest.approx(reference.solve({0: 1.0})[0], rel=1.5e-2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(BackendCapabilityError, match="'line'"):
            w.solve(_mom(0.5, kernel="point"))


# ---------------------------------------------------------------------
# Finding 7: touch voltage above a bare conductor
# ---------------------------------------------------------------------


@pytest.mark.parametrize("soil", [(100.0,), (300.0, 50.0, 3.0)], ids=["1L", "2L"])
def test_touch_voltage_above_a_bare_pen_in_5_m_pieces(soil) -> None:
    """Between -50 and +34 % with points. Feet above the middle of the PEN."""
    reference = ThinWire(soil)
    reference.wire((0, 0, 0.8), (0, 0, 2.8), 32, 0.008)
    reference.wire((0, 0, 0.8), (60, 0, 0.8), 240, 0.005)
    feet = np.array([[x, 0.0, 0.0] for x in (5.0, 17.5, 30.0, 45.0)])
    u = reference.solve({0: 1.0})[0]
    expected = u - reference.potential(feet)
    w = gf.create_world(soil=_soil(soil))
    gf.create_electrode(
        w, "rod", name="R", position=(0, 0, 0.8), length=2.0, wire_radius=0.008
    )
    gf.create_junction(w, name="end", position=(60.0, 0.0, 0.8))
    gf.create_conductor(
        w,
        name="pen",
        start="R",
        end="end",
        coupling_to_soil="galvanic",
        wire_radius=0.005,
        cross_section=1.0,  # m², no voltage along the conductor
        discretize_segment_length=5.0,
    )
    gf.create_source(w, attached_to="R", magnitude=1.0)
    result = _solve(w, _mom(0.25))
    touch = result.electrode_potentials["R"][0].real - result.potential(feet).real
    assert touch == pytest.approx(expected, rel=3e-3)


def _ring_with_pen(soil: tuple[float, ...], piece: float) -> gf.World:
    """Ring of 3 m radius (1 A) with a bare PEN of 30 m to one side."""
    w = gf.create_world(soil=_soil(soil))
    gf.create_electrode(
        w, "ring", name="S", center=(0, 0, 0.8), radius=3.0, wire_radius=0.005
    )
    gf.create_junction(w, name="near", position=(3.0, 0, 0.8))
    gf.create_junction(w, name="far", position=(33.0, 0, 0.8))
    gf.create_conductor(w, start="S", end="near")
    gf.create_conductor(
        w,
        name="pen",
        start="near",
        end="far",
        coupling_to_soil="galvanic",
        wire_radius=0.005,
        cross_section=50e-6,
        discretize_segment_length=piece,
    )
    gf.create_source(w, attached_to="S", magnitude=1.0)
    return w


@pytest.mark.parametrize("soil", [(100.0,), (30.0, 1000.0, 2.0)], ids=["1L", "2L"])
def test_bare_pen_at_a_ring_does_not_depend_on_its_pieces(soil) -> None:
    """Feet 1 and 2 m outside the ring, above the PEN.

    With one uniform current per piece the touch voltage read up to 65 % too low
    for a PEN in one piece. The leaking pieces are cut at the segment length.
    """
    reference = ThinWire(soil)
    reference.ring((0, 0, 0.8), 3.0, 40, 0.005)
    # From 5 cm at the ring to about 2 m, where the current is even.
    marks = 3.0 + 30.0 * np.linspace(0.0, 1.0, 33) ** 2
    for start, end in zip(marks[:-1], marks[1:], strict=True):
        reference.wire((start, 0, 0.8), (end, 0, 0.8), 2, 0.005)
    feet = np.array([[4.0, 0.0, 0.0], [5.0, 0.0, 0.0]])
    u = reference.solve({0: 1.0})[0]
    expected = u - reference.potential(feet)
    for piece in (30.0, 5.0):
        result = _solve(_ring_with_pen(soil, piece), _mom(0.5))
        ring = result.electrode_potentials["S"][0].real
        assert ring == pytest.approx(u, rel=3e-3)
        assert ring - result.potential(feet).real == pytest.approx(expected, rel=1e-2)


def test_a_thick_bare_conductor_is_cut_into_parts_longer_than_its_radius() -> None:
    """A pipe of 0.11 m radius: parts of 0.1 m had currents of both signs."""
    w = _ring_with_pen((100.0,), 5.0)
    w.conductors[-1].wire_radius = 0.11
    fine, coarse = (_solve(w, _mom(ds)) for ds in (0.1, 1.0))
    current, length = np.array(
        [
            (s.current[0].real, s.length)
            for s in fine.point_sources
            if "pen" in s.electrode_name
        ]
    ).T
    assert length.min() >= 5 * 0.11 and current.min() > 0.0
    ring = [r.electrode_potentials["S"][0].real for r in (fine, coarse)]
    assert ring[0] == pytest.approx(ring[1], rel=5e-3)


def test_point_kernel_keeps_one_segment_per_piece() -> None:
    """It exists to repeat old numbers."""
    w = _ring_with_pen((100.0,), 5.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        point = w.solve(_mom(0.5, kernel="point"))
    line = _solve(w, _mom(0.5))
    pieces = [
        sum("pen" in s.electrode_name for s in r.point_sources) for r in (point, line)
    ]
    assert pieces == [6, 60]


# ---------------------------------------------------------------------
# Wires that almost touch
# ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("lengths", "angle"),
    [*itertools.product([(0.5, 50.0), (5.0, 50.0)], [1e-4, 1e-3, 1e-2])]
    + [((0.5, 200.0), 1.3e-5)],
)
@pytest.mark.parametrize("way", [1.0, -1.0], ids=["along", "against"])
@pytest.mark.parametrize("end", [1.0, -1.0], ids=["over the end", "over the start"])
def test_almost_parallel_pairs(lengths, angle, end, way) -> None:
    """Two wires 2 mm apart, the middle of one over the end of the other.

    The quadrature missed the ends of the other wire: up to 2.7 % off. The closed
    form for angles below 1.4e-5 took the distance at the far end: up to 3 %.
    """
    from scipy.integrate import quad

    from groundfield.solver._line_kernel import LineSegments, galerkin_pairs

    a, gap = 0.002, 0.002
    half = 0.5 * np.array(lengths)
    along = np.array([way * np.cos(angle), 0.0, np.sin(angle)])
    middle = np.array([end * half[0], gap, 0.0])

    def segment(mid, length, tangent):
        return LineSegments(
            np.asarray(mid)[None], np.array([length]), tangent[None], np.array([a])
        )

    first = segment((0.0, 0.0, 0.0), lengths[0], np.array([1.0, 0.0, 0.0]))
    second = segment(middle, lengths[1], along)

    def potential(s: float) -> float:
        """Of the first wire along the second one, 1 A per m."""
        x, y, z = middle + s * along
        d = np.sqrt(y * y + z * z + a * a)
        return np.arcsinh((x + half[0]) / d) - np.arcsinh((x - half[0]) / d)

    ends = (0.0, -end * way * lengths[0])
    expected = quad(
        potential, -half[1], half[1], points=ends, epsabs=0, epsrel=1e-9, limit=400
    )[0] / (lengths[0] * lengths[1])
    index = np.array([0])
    solved = [
        float(galerkin_pairs(p, index, q, index)[0])
        for p, q in ((first, second), (second, first))
    ]
    assert solved == pytest.approx([expected] * 2, rel=1e-5)


def _nested_warnings(world: gf.World, engine: gf.Engine) -> list[str]:
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        world.solve(engine)
    return [str(r.message) for r in record if "inside one another" in str(r.message)]


def _nested_findings(world: gf.World, engine: gf.Engine | None = None) -> list:
    return [f for f in gf.diagnose(world, engine).findings if f.category == "nested"]


def _bonded_strips(
    *strips: tuple[tuple[float, ...], tuple[float, ...], float], h_1: float = 2.0
) -> gf.World:
    """Strips A, B, … ``(start, end, radius)``, all bonded, 1 A into A."""
    w = gf.create_world(soil=_soil((1000.0, 30.0, h_1)))
    for name, (start, end, a) in zip("ABC", strips, strict=False):
        gf.create_electrode(w, "strip", name=name, start=start, end=end, wire_radius=a)
        if name != "A":
            gf.create_conductor(w, start="A", end=name)
    gf.create_source(w, attached_to="A", magnitude=1.0)
    return w


@pytest.mark.parametrize("backend", ["mom", "mom_sommerfeld", "image"])
@pytest.mark.parametrize("h_1", [2.0, 0.5], ids=["above h_1", "below h_1"])
def test_wires_inside_one_another_warn_once(h_1, backend) -> None:
    """Strips of 5 and 8 mm radius on one axis, in the solve and in diagnose()."""
    start, end = (0.0, 0.0, 0.8), (10.0, 0.0, 0.8)
    w = _bonded_strips((start, end, 0.005), (start, end, 0.008), h_1=h_1)
    engine = _mom(0.5, backend=backend)
    (text,) = _nested_warnings(w, engine)
    assert "'A'" in text and "'B'" in text and "8 mm" in text
    for finding in (*_nested_findings(w), *_nested_findings(w, engine)):
        assert finding.severity == "warning" and finding.subjects == ("A", "B")
        assert finding.data["nested_m"] == pytest.approx(10.0)
    assert len(_nested_findings(w)) == len(_nested_findings(w, engine)) == 1
    points = _mom(0.5, backend=backend, kernel="point")
    assert not _nested_warnings(w, points) and not _nested_findings(w, points)


def test_nested_wires_of_different_length_and_in_the_multiport_solve() -> None:
    """A short thick wire around a long thin one, in either order."""
    long = ((0.0, 0.0, 0.8), (10.0, 0.0, 0.8), 0.005)
    short = ((7.0, 0.0, 0.8), (9.0, 0.0, 0.8), 0.02)
    for strips in ((long, short), (short, long)):
        w = _bonded_strips(*strips)
        assert len(_nested_warnings(w, _mom(1.0))) == 1
        (found,) = _nested_findings(w)
        assert found.data["nested_m"] == pytest.approx(2.0)
    with pytest.warns(UserWarning, match="inside one another"):
        gf.solve_mutual_matrix(w, _mom(1.0, backend="image"), anchors=["A"])


def test_wires_inside_one_another_read_too_little() -> None:
    """The size the texts give: up to about 10 %, most for almost equal radii."""
    w = gf.create_world(soil=gf.HomogeneousSoil(rho=100.0))
    gf.create_electrode(
        w, "rod", name="A", position=(0, 0, 0.5), length=3.0, wire_radius=0.010
    )
    gf.create_source(w, attached_to="A", magnitude=1.0)
    alone = _solve(w, _mom(0.25)).input_impedance()[0].real
    gf.create_electrode(
        w, "rod", name="B", position=(0, 0, 0.5), length=3.0, wire_radius=0.008
    )
    gf.create_conductor(w, start="A", end="B")
    with pytest.warns(UserWarning, match="too low, by 4 … 10 % for wires"):
        both = w.solve(_mom(0.25)).input_impedance()[0].real
    assert both / alone == pytest.approx(0.931, abs=0.005)


@pytest.mark.parametrize("ds", [1.0, 0.0625])
def test_wires_not_inside_one_another(ds) -> None:
    """Side by side, crossing, one after the other, at a small angle.

    The rule counts metres, not segments: short ones near the common node of two
    wires at 1° lie inside one another.
    """
    start, end = (0.0, 0.0, 0.8), (10.0, 0.0, 0.8)
    slant = (10.0 * math.cos(math.radians(1.0)), 10.0 * math.sin(math.radians(1.0)))
    for other in (
        ((5.0, -5.0, 0.8), (5.0, 5.0, 0.8), 0.008),
        (end, (20.0, 0.0, 0.8), 0.008),
        (start, (*slant, 0.8), 0.008),
        ((0.0, 0.013, 0.8), (10.0, 0.013, 0.8), 0.008),
    ):
        w = _bonded_strips((start, end, 0.005), other)
        assert not _nested_warnings(w, _mom(ds)) and not _nested_findings(w, _mom(ds))


def test_wires_of_one_radius_on_one_axis_are_right_together() -> None:
    """No warning, for information in diagnose(): a wire drawn twice."""
    start, end = (0.0, 0.0, 0.8), (10.0, 0.0, 0.8)
    alone = _bonded_strips((start, end, 0.005))
    twice = _bonded_strips(
        (start, end, 0.005), ((2.0, 0.0, 0.8), (6.0, 0.0, 0.8), 0.005)
    )
    assert not _nested_warnings(twice, _mom(0.5))
    (found,) = _nested_findings(twice)
    assert found.severity == "info"
    solved = [_solve(w, _mom(0.5)).input_impedance()[0].real for w in (alone, twice)]
    assert solved[1] == pytest.approx(solved[0], rel=2e-3)


# ---------------------------------------------------------------------
# Three layers
# ---------------------------------------------------------------------


def _three_layers(rhos, h_2: float, depth: float) -> gf.World:
    """Two bonded strips 10 cm apart, first layer 1 m."""
    soil = gf.MultiLayerSoil(
        layers=[
            gf.SoilLayer(rho=rhos[0], h=1.0),
            gf.SoilLayer(rho=rhos[1], h=h_2),
            gf.SoilLayer(rho=rhos[2]),
        ]
    )
    w = gf.create_world(soil=soil)
    for name, y in (("A", 0.0), ("B", 0.1)):
        gf.create_electrode(
            w, "strip", name=name, start=(0, y, depth), end=(6, y, depth)
        )
    gf.create_conductor(w, start="A", end="B")
    gf.create_source(w, attached_to="A", magnitude=1.0)
    return w


@pytest.mark.parametrize(
    ("rhos", "h_2"),
    [((100.0, 1000.0, 50.0), 1.0), ((100.0, 5.0, 100.0), 0.1)],
    ids=["resistive", "thin conductive"],
)
def test_three_layers_do_not_depend_on_the_segment_length(rhos, h_2) -> None:
    """0.5 m against 0.1 m segments; the points differ by 5 % or more."""
    w = _three_layers(rhos, h_2, 0.8)
    coarse, fine = (
        _solve(w, _mom(ds, backend="mom_sommerfeld")).input_impedance()[0].real
        for ds in (0.5, 0.1)
    )
    assert coarse == pytest.approx(fine, rel=5e-3)


def test_three_layers_near_the_second_interface() -> None:
    """The images in the second interface stay points: warned, then refused.

    The strip lies 0.1 m above the first and 0.2 m above the second interface.
    """
    w = _three_layers((100.0, 1000.0, 50.0), 0.1, 0.9)
    with pytest.warns(PointKernelInterfaceWarning, match=r"interface at z = 1\.1 m"):
        w.solve(_mom(0.4, backend="mom_sommerfeld"))
    with pytest.raises(BackendCapabilityError, match="0.387 segment lengths"):
        w.solve(_mom(0.6, backend="mom_sommerfeld"))
    _solve(w, _mom(0.25, backend="mom_sommerfeld"))


def test_three_layers_name_the_kernel_that_solves() -> None:
    """The line kernel integrates the images in the first interface only."""
    points = {"backend": "mom_sommerfeld", "kernel": "point"}
    with pytest.raises(BackendCapabilityError, match=r"'line'\), which integrates the"):
        _three_layers((100.0, 1000.0, 50.0), 1.0, 0.9).solve(_mom(0.4, **points))
    w = _three_layers((100.0, 1000.0, 50.0), 0.1, 0.9)
    with pytest.raises(BackendCapabilityError, match="the next interface") as refusal:
        w.solve(_mom(0.6, **points))
    advised = float(str(refusal.value).split("segments below ")[1].split()[0])
    _solve(w, _mom(0.99 * advised, backend="mom_sommerfeld"))


# ---------------------------------------------------------------------
# Options and metadata
# ---------------------------------------------------------------------


def test_metadata_names_kernel_and_scheme() -> None:
    w, _ = _strips((100.0, 400.0, 1.0), [((0, 0, 0.4), (4, 0, 0.4))])
    for backend in ("mom", "mom_sommerfeld"):
        for kernel, expected in (
            (None, ("line", "galerkin")),
            ("line", ("line", "galerkin")),
            ("point", ("point", "point_matching")),
        ):
            metadata = _solve(w, _mom(0.5, backend=backend, kernel=kernel)).metadata
            assert (metadata["kernel"], metadata["solver"]) == expected


@pytest.mark.parametrize("backend", ["mom", "mom_sommerfeld"])
def test_direct_call_solves_like_the_engine(backend) -> None:
    """The solve functions take the line kernel too when none is asked for."""
    from groundfield.solver.mom import solve_mom
    from groundfield.solver.mom_sommerfeld import solve_mom_sommerfeld

    w, _ = _strips((100.0, 400.0, 1.0), [((0, 0, 0.8), (4, 0, 0.8))])
    engine = _mom(0.5, backend=backend)
    solve = {"mom": solve_mom, "mom_sommerfeld": solve_mom_sommerfeld}[backend]
    direct = solve(w, engine)
    assert direct.metadata["kernel"] == "line"
    assert direct.electrode_potentials == _solve(w, engine).electrode_potentials


def test_far_images_as_points_reach_mom() -> None:
    """``Engine.image_far_field`` acts on the family as on ``image_2layer``."""
    w, _ = _strips((1000.0, 30.0, 1.0), [((0, 0, 0.8), (20, 0, 0.8))])
    change = []
    for backend in ("mom", "mom_sommerfeld", "image_2layer"):
        quadrupole, point = (
            _solve(w, _mom(2.0, backend=backend, image_far_field=far))
            .input_impedance()[0]
            .real
            for far in ("quadrupole", "point")
        )
        change.append(point / quadrupole - 1.0)
    assert abs(change[2]) > 1e-7
    assert change[:2] == pytest.approx([change[2]] * 2, rel=0.3)
