"""IEEE Std 80-2013: the resistance formula and the published benchmarks.

The numbers as printed in the standard are in :mod:`tests.benchmarks.ieee80`.
Four parts:

1. Sverak's formula for the resistance of a grid, Eq. (57), against the hand
   calculations of Annex B, and the rod in concrete of Eq. (63);
2. the grids of Annex B against the computer program of EPRI TR-100622;
3. the potentials over model grids that Koch measured in an electrolytic tank
   (Annex G);
4. the soil measurements and the six grids of Annex H against CDEGS and WinIGS.

``mom`` solves the current of every segment, as the reference programs do. The
default of uniform soil, ``image``, spreads the current of a wire evenly over it.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

import groundfield as gf
from groundfield.geometry.electrodes import concrete_shell_coefficient
from groundfield.references import ieee80
from tests.benchmarks import ieee80 as printed
from tests.benchmarks.thin_wire import ThinWire


def _solve(world: gf.World, backend: str, segment_length: float) -> gf.FieldResult:
    """Direct-current solution; the uniform-current notice of ``image`` is expected."""
    engine = gf.create_engine(
        backend=backend, segment_length=segment_length, frequencies=[0.0]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", gf.UniformCurrentFieldWarning)
        return world.solve(engine)


# ---------------------------------------------------------------------
# 0. The geometry
# ---------------------------------------------------------------------


def _total_length(world: gf.World) -> float:
    """Length in m of all wires and rods."""
    return sum(electrode.total_length() for electrode in world.electrodes)


@pytest.mark.parametrize("example", ["B-1", "B-2", "B-3", "B-4", "B-6"])
def test_annex_b_worlds_have_the_printed_length(example) -> None:
    """Wires and rods add up to the total length ``L_T`` of the standard."""
    length = _total_length(printed.annex_b_world(example))
    assert length == pytest.approx(printed.ANNEX_B[example]["L_T"], abs=0.5)


@pytest.mark.parametrize(
    ("grid", "length"),
    [
        (1, 12 * 70.0),
        (2, 12 * 70.0 + 20 * 7.5),
        (3, 12 * 70.0 + 20 * 7.5),
        (4, 12 * 70.0 + 20 * 7.5 + 4 * 78.0 + 100 * 0.762),
        (5, 1575.0 + 24 * 7.5 + 112 * 0.762),
        (6, 8 * 70.0 + 2 * 70.0 * math.sqrt(2.0) + 4 * 7.5 + 5 * 2.5),
    ],
)
def test_annex_h_worlds_have_all_wires_and_rods(grid, length) -> None:
    """Grid, rods, fence conductor and fence posts, counted by hand.

    The resistance alone does not show a missing rod: without its five inner rods
    grid 6 stays within the range of the programs.
    """
    assert _total_length(printed.annex_h_world(grid)) == pytest.approx(length)


# ---------------------------------------------------------------------
# 1. The resistance formulas, Eqs. (57) and (63)
# ---------------------------------------------------------------------


@pytest.mark.parametrize("example", ["B-1", "B-2", "B-3", "B-4", "B-6"])
def test_sverak_reproduces_the_hand_calculations_of_annex_b(example) -> None:
    """All printed digits of the five hand calculations in uniform soil."""
    case = printed.ANNEX_B[example]
    value = ieee80.grid_resistance_sverak(
        rho=300.0 if example == "B-6" else 400.0,
        total_conductor_length=case["L_T"],
        area=case["A"],
        depth=printed.DEPTH,
    )
    assert round(value, 2) == case["hand"]


def test_sverak_scales_linearly_with_rho() -> None:
    kw = dict(total_conductor_length=1540.0, area=4900.0, depth=0.5)
    assert ieee80.grid_resistance_sverak(rho=200.0, **kw) == pytest.approx(
        2.0 * ieee80.grid_resistance_sverak(rho=100.0, **kw)
    )


def test_sverak_decreases_with_area() -> None:
    small = ieee80.grid_resistance_sverak(100.0, 1540.0, 2500.0, 0.5)
    large = ieee80.grid_resistance_sverak(100.0, 1540.0, 4900.0, 0.5)
    assert large < small


def test_sverak_deeper_grid_has_lower_resistance() -> None:
    shallow = ieee80.grid_resistance_sverak(100.0, 1540.0, 4900.0, 0.5)
    deep = ieee80.grid_resistance_sverak(100.0, 1540.0, 4900.0, 2.5)
    assert deep < shallow


def test_sverak_rejects_nonpositive_input() -> None:
    with pytest.raises(ValueError):
        ieee80.grid_resistance_sverak(100.0, -1.0, 4900.0, 0.5)


@pytest.mark.parametrize(("backend", "excess"), [("image", 0.041), ("mom", 0.048)])
def test_sverak_reads_four_to_five_percent_high(backend, excess) -> None:
    """Grid B-1: formula 2.776 Ω, ``image`` 2.666 Ω, ``mom`` 2.648 Ω."""
    case = printed.ANNEX_B["B-1"]
    solved = _solve(printed.annex_b_world("B-1"), backend, 1.75).input_impedance()[0]
    formula = ieee80.grid_resistance_sverak(400.0, case["L_T"], case["A"], 0.5)
    assert formula / solved.real - 1.0 == pytest.approx(excess, abs=0.003)


@pytest.mark.parametrize(("backend", "bound"), [("image", 0.004), ("mom", 0.010)])
@pytest.mark.parametrize("rho_c", [30.0, 60.0, 200.0])
def test_rod_in_concrete(rho_c, backend, bound) -> None:
    """Eq. (63) after Fagan and Lee: a rod of 3 m and 16 mm in 200 mm of concrete.

    The formula adds the resistance of the concrete to that of a bare rod with the
    diameter of the concrete, as ``concrete_shell_coefficient`` does. It takes the
    current as even along the rod, which ``image`` does too; ``mom`` solves it and lies
    lower. The standard gives 30 to 200 Ω·m for concrete in soil.
    """
    rho, length, rod, concrete = 100.0, 3.0, 0.016, 0.2
    formula = (
        rho_c * math.log(concrete / rod)
        + rho * (math.log(8.0 * length / concrete) - 1.0)
    ) / (2.0 * math.pi * length)
    world = gf.create_world(soil=gf.HomogeneousSoil(rho=rho))
    gf.create_electrode(
        world,
        "rod",
        name="R",
        position=(0.0, 0.0, 0.0),
        length=length,
        wire_radius=0.5 * concrete,
        concrete_shell_coefficient_ohm_m=concrete_shell_coefficient(
            rho_c, 0.5 * rod, 0.5 * (concrete - rod)
        ),
    )
    gf.create_source(world, attached_to="R", magnitude=1.0)
    solved = _solve(world, backend, 0.5).input_impedance()[0].real
    assert solved == pytest.approx(formula, rel=bound)


# ---------------------------------------------------------------------
# 2. Annex B
# ---------------------------------------------------------------------


@pytest.mark.parametrize(("backend", "bound"), [("image", 0.01), ("mom", 0.015)])
@pytest.mark.parametrize("example", ["B-1", "B-2", "B-3", "B-4"])
def test_annex_b_grid_resistance(example, backend, bound) -> None:
    """Resistance of the four grids in 400 Ω·m against the EPRI program.

    Measured: ``image`` -0.13 / -0.51 / -0.06 / -0.10 %, ``mom`` -0.84 / -1.16
    / -0.93 / -0.94 % for examples 1 to 4 (the reference has two decimals, 0.2 %).
    """
    result = _solve(printed.annex_b_world(example), backend, 1.75)
    assert result.input_impedance()[0].real == pytest.approx(
        printed.ANNEX_B[example]["R_g"], rel=bound
    )


@pytest.mark.parametrize("example", ["B-1", "B-2", "B-3", "B-4"])
def test_annex_b_voltages(example) -> None:
    """The printed voltages of B-1 to B-4 fit thinner wires.

    With the printed conductor radius of 5 mm (rods 8 mm, not printed) ``mom`` finds
    6 to 10 % less than the EPRI program at the centre of the corner mesh. With 3 mm
    and rods of 4 mm, both fitted, it meets the four resistances and touch voltages
    within 0.5 % and the step voltages within 1 %, except that of B-3 (+6.4 %). B-5
    fits the printed diameters instead (next test).
    """
    case = printed.ANNEX_B[example]
    as_printed = printed.annex_b_results(
        example, _solve(printed.annex_b_world(example), "mom", 1.75)
    )
    assert 0.89 < as_printed["touch"] / case["touch"] < 0.95

    world = printed.annex_b_world(example, wire_radius=0.003, rod_radius=0.004)
    thinner = printed.annex_b_results(example, _solve(world, "mom", 1.0))
    assert thinner["R_g"] == pytest.approx(case["R_g"], rel=0.005)
    assert thinner["touch"] == pytest.approx(case["touch"], rel=0.008)
    if "step" in case:
        bound = 0.07 if example == "B-3" else 0.015
        assert thinner["step"] == pytest.approx(case["step"], rel=bound)


@pytest.mark.parametrize(
    ("example", "corner", "outwards", "touch", "step"),
    [
        ("B-1", (0, 0), (-1, -1), 0.325, -0.194),
        ("B-4", (35, 105), (1, 1), 0.480, -0.291),
    ],
)
def test_image_above_a_corner_without_a_rod(
    example, corner, outwards, touch, step
) -> None:
    """``image`` against ``mom``: touch voltage too high, step voltage too low.

    One current per wire leaves out that the current crowds at the corner. The step
    voltage errs to the unsafe side. No other corner of the twelve grids is as far off
    as that of B-4.
    """
    world = printed.annex_b_world(example)
    image, mom = (_solve(world, backend, 1.75) for backend in ("image", "mom"))
    ratio = printed.touch_voltage(image, [corner]) / printed.touch_voltage(
        mom, [corner]
    )
    assert ratio[0] - 1.0 == pytest.approx(touch, abs=0.005)
    ratio = printed.step_voltage(image, corner, outwards) / printed.step_voltage(
        mom, corner, outwards
    )
    assert ratio - 1.0 == pytest.approx(step, abs=0.005)


@pytest.mark.parametrize("rods_to_interface", [False, True])
def test_annex_b5_grid_in_two_layers(rods_to_interface) -> None:
    """Example B-5: the printed values belong to rods that end at the interface.

    With the printed data (rods of 9.144 m through an interface at 4.572 m) ``mom``
    gives 1.139 Ω and the independent :class:`ThinWire` 1.140 Ω, 16 % below the
    printed 1.353 Ω. With rods that end 2 cm above the interface they give 1.358 and
    1.359 Ω, and the printed voltages follow too. The figure of the standard for the
    voltages does not agree with its text: 53 % instead of 49.66 % in the corner mesh.
    """
    world = printed.annex_b_world("B-5", rods_to_interface=rods_to_interface)
    result = _solve(world, "mom", 2.54)
    resistance = result.input_impedance()[0].real

    reference = ThinWire((300.0, 100.0, 4.572))
    line = np.linspace(0.0, 60.96, 5)
    for x in line:
        for a, b in zip(line, line[1:], strict=False):
            reference.wire((x, a, 0.5), (x, b, 0.5), 4, printed.WIRE_B)
            reference.wire((a, x, 0.5), (b, x, 0.5), 4, printed.WIRE_B)
    tip = 4.552 if rods_to_interface else 9.644
    for x in line[::2]:
        for y in line[::2]:
            reference.wire((x, y, 0.5), (x, y, tip), 4, printed.ROD_B5)
    assert resistance == pytest.approx(reference.solve({0: 1.0})[0], rel=2e-3)

    case = printed.ANNEX_B["B-5"]
    if rods_to_interface:
        solved = printed.annex_b_results("B-5", result)
        assert resistance == pytest.approx(case["R_g"], rel=0.005)
        assert solved["touch"] == pytest.approx(case["touch"], rel=0.01)
        assert solved["step"] == pytest.approx(case["step"], rel=0.03)
    else:
        assert resistance / case["R_g"] - 1.0 == pytest.approx(-0.158, abs=0.005)
        image = _solve(world, "image_2layer", 2.54).input_impedance()[0].real
        assert image / case["R_g"] - 1.0 == pytest.approx(-0.154, abs=0.005)


@pytest.mark.parametrize(("backend", "excess"), [("image", 0.039), ("mom", 0.033)])
def test_annex_b6_grid_with_unequal_meshes(backend, excess) -> None:
    """Example B-6: resistance 3 to 4 % above, touch voltages 6 to 10 % below.

    A coarse reference: the figure of the standard for this example shows surface
    potentials up to 0.8 % above the potential of the grid, which no soil has.
    """
    result = _solve(printed.annex_b_world("B-6"), backend, 1.524)
    solved = printed.annex_b_results("B-6", result)
    case = printed.ANNEX_B["B-6"]
    assert solved["R_g"] / case["R_g"] - 1.0 == pytest.approx(excess, abs=0.003)
    assert solved["touch"] == pytest.approx(case["touch"], rel=0.08)
    assert solved["inner"] == pytest.approx(case["inner"], rel=0.11)


# ---------------------------------------------------------------------
# 3. Annex G
# ---------------------------------------------------------------------


#: largest difference to the measurement in percentage points; key: meshes per side
_TANK = {
    "mom": {1: 3.3, 2: 1.9, 4: 3.6, 8: 1.8},
    "image": {1: 3.3, 2: 1.7, 4: 3.8, 8: 4.2},
}


@pytest.mark.parametrize("backend", list(_TANK))
@pytest.mark.parametrize("n", list(printed.KOCH))
def test_annex_g_tank_measurement(n, backend) -> None:
    """Potential over the centres of the meshes, in percent of the grid potential.

    Differences to the 22 measured values: ``mom`` -3.4 to +3.2 percentage points
    (64 meshes: -1.7 to +1.1), ``image`` -4.1 to +3.2.
    """
    result = _solve(printed.annex_g_world(n), backend, printed.SIDE_G / n / 8)
    difference = printed.annex_g_results(n, result) - np.array(printed.KOCH[n])
    assert np.abs(difference).max() < _TANK[backend][n]


# ---------------------------------------------------------------------
# 4. Annex H
# ---------------------------------------------------------------------


@pytest.mark.parametrize("row", printed.FOUR_PROBE, ids=lambda row: f"{row[0]} m")
def test_annex_h_four_probe_measurement(row) -> None:
    """Table H.1: 24 of 26 readings of four probes in line within 0.2 % or half a digit.

    The two readings at 0.3048 m, where the probes are as long as their distance,
    depend on the segments: -0.2 % with 5 cm, -0.8 % with 1.3 cm. The probes are
    0.3048 m long here. The 0.15 m of the text miss these two readings by a quarter;
    from 6 m on the length does not matter.
    """
    spacing, *readings = row
    bound = 2e-3 if spacing > 0.5 else 8e-3
    for (rho_1, rho_2), reading in zip([(300, 100), (100, 300)], readings, strict=True):
        soil = gf.TwoLayerSoil(rho_1=rho_1, rho_2=rho_2, h_1=printed.H_1)
        world = gf.create_world(soil=soil)
        for k, name in enumerate(("C1", "P1", "P2", "C2")):
            gf.create_electrode(
                world,
                "rod",
                name=name,
                position=(k * spacing, 0.0, 0.0),
                length=0.3048,
                wire_radius=printed.ROD_H,
            )
        gf.create_source(world, attached_to="C1", return_to="C2", magnitude=1.0)
        potentials = _solve(world, "mom", 0.0508).electrode_potentials
        solved = (potentials["P1"][0] - potentials["P2"][0]).real
        assert solved == pytest.approx(reading, rel=bound, abs=0.0051)


# The rod of 6.096 m ends at the interface.
@pytest.mark.filterwarnings("ignore::groundfield.solver.InterfaceContactWarning")
@pytest.mark.parametrize("row", printed.DRIVEN_ROD, ids=lambda row: f"{row[0]} m")
def test_annex_h_driven_rod_measurement(row) -> None:
    """Table H.3: 26 readings on a rod of growing length, within 0.7 %.

    The readings lie below the resistance of the rod by ``rho_2 / (2 pi d)`` with
    ``d`` = 115 m in both soils, 5.7 % of the reading for the longest rod. That is the
    effect of auxiliary electrodes at a finite distance. The standard does not state
    their distance; ``d`` is fitted, and 100 to 127 m keep all readings within 0.7 %.

    The readings are calculated. For rods in the top layer they are those of a current
    that is even along the rod, ``rho_1 / (2 pi L) (ln(4 L / a) - 1)`` plus the images
    of the layer, within 0.4 %. ``image_2layer`` has the same current; ``mom`` solves
    it and lies up to 2.2 % below the readings.
    """
    length, *readings = row
    for (rho_1, rho_2), reading in zip([(300, 100), (100, 300)], readings, strict=True):
        soil = gf.TwoLayerSoil(rho_1=rho_1, rho_2=rho_2, h_1=printed.H_1)
        world = gf.create_world(soil=soil)
        gf.create_electrode(
            world,
            "rod",
            name="R",
            position=(0.0, 0.0, 0.0),
            length=length,
            wire_radius=printed.ROD_H,
        )
        gf.create_source(world, attached_to="R", magnitude=1.0)
        result = _solve(world, "image_2layer", length / 6)
        solved = result.input_impedance()[0].real - rho_2 / (2.0 * np.pi * 115.0)
        assert solved == pytest.approx(reading, rel=7e-3)


#: how far a voltage at a corner may lie outside the range of the reference programs,
#: with segments of 1 m as well as of 0.5 m
_MARGIN = {"T2": 0.02, "T4": 0.02, "S1": 0.025, "S2": 0.06}


# The fence posts of grids 4 and 5 (0.762 m) are shorter than a segment.
@pytest.mark.filterwarnings("ignore:resolution")
@pytest.mark.parametrize("grid", list(printed.ANNEX_H))
def test_annex_h_grid(grid) -> None:
    """Tables H.5 to H.10: ``mom`` lies between CDEGS and WinIGS.

    29 of the 34 values lie within their range or at most 0.2 % outside it, among them
    all resistances, potential rises and touch voltages inside the grids; with segments
    of 0.5 m it is 25. The voltages at the corners, where the current per metre rises
    steeply, have more room (``_MARGIN``). Grid 5, for which the standard prints the
    values of ETAP under WinIGS, is held against CDEGS and ETAP.
    """
    solved = printed.annex_h_results(
        grid, _solve(printed.annex_h_world(grid), "mom", 1.0)
    )
    programs = printed.ANNEX_H[grid]
    pair = [programs["CDEGS"], programs.get("WinIGS", programs.get("ETAP"))]
    for key in pair[0]:
        low, high = sorted(program[key] for program in pair)
        margin = _MARGIN.get(key, 0.005)
        assert low * (1 - margin) <= solved[key] <= high * (1 + margin), key


#: image family over CDEGS, less one; T1 of grid 5 lies over the corner without a rod
_UNIFORM_CURRENT = {
    1: {"T1": 0.072, "T2": 0.286, "S1": -0.139},
    2: {"T1": 0.077, "T2": 0.071, "S1": 0.037},
    3: {"T1": 0.048, "T2": 0.012, "S1": 0.076},
    4: {"T1": 0.049, "T4": 0.623, "S2": -0.360},
    5: {"T1": 0.270, "S1": 0.039},
    6: {"T1": 0.062},
}


# The length of the segments does not matter here: a wire carries one current.
@pytest.mark.filterwarnings("ignore:resolution")
@pytest.mark.parametrize("grid", list(_UNIFORM_CURRENT))
def test_annex_h_grid_with_uniform_wire_currents(grid) -> None:
    """One current per wire: potential rise within 1.3 %, voltages far off at corners.

    The touch voltage over the centre of a mesh is 5 to 8 % too high. Over a corner
    without a rod the touch voltage is up to 29 % too high and the step voltage 14 %
    too low, over the corner of the fence conductor of grid 4 62 % and 36 %. These two
    step voltages err to the unsafe side; those of grids 2, 3 and 5 are 4 to 8 % high.
    """
    backend = "image" if grid in (1, 2) else "image_2layer"
    solved = printed.annex_h_results(
        grid, _solve(printed.annex_h_world(grid), backend, 7.0)
    )
    cdegs = printed.ANNEX_H[grid]["CDEGS"]
    assert solved["GPR"] == pytest.approx(cdegs["GPR"], rel=0.0135)
    for key, excess in _UNIFORM_CURRENT[grid].items():
        assert solved[key] / cdegs[key] - 1.0 == pytest.approx(excess, abs=0.005), key
