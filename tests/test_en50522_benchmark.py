"""EN 50522:2022, Figures J.4 and J.5: impedance of a long horizontal conductor.

The figures show the impedance of a copper conductor of 95 mm², 0.6 m deep, over its
length, for soils of 50 to 10 000 Ω·m. A curve ends at the length beyond which a
longer conductor no longer helps. The values below were read from the printed curves,
to about 1 % if they are large and to 0.03 to 0.05 Ω if they are small.

The standard does not state the diameter and the resistance of the conductor, whether
it is bare, the frequency and the point at which the current enters. Taken here: a bare
stranded conductor of 12.5 mm with 0.193 Ω/km (IEC 60228, class 2), 50 Hz, a current
fed in at one end.
"""

from __future__ import annotations

import cmath
import math

import pytest

import groundfield as gf
from groundfield.solver import LongElectrodeWarning

# The rod of 0.1 m at the feed is shorter than a segment.
pytestmark = pytest.mark.filterwarnings("ignore:resolution")

RADIUS = 0.5 * 12.5e-3

#: soil resistivity in Ω·m: length in m: impedance in Ω read from the curve
CURVES = {
    100.0: {100.0: 2.06, 500.0: 0.51, 1000.0: 0.41},
    1000.0: {200.0: 11.4, 1000.0: 2.75, 3200.0: 1.43},
    10000.0: {2000.0: 15.2, 10000.0: 5.03},
}


def _impedance(rho: float, length: float, *, ends: tuple[float, ...] = (1.0,)) -> float:
    """Magnitude in Ω seen from a rod of 0.1 m, from which the conductor leads away.

    ``ends`` are the ends of the conductor in units of ``length``.
    """
    world = gf.create_world(soil=gf.HomogeneousSoil(rho=rho))
    gf.create_electrode(
        world,
        "rod",
        name="feed",
        position=(0.0, 0.0, 0.6),
        length=0.1,
        wire_radius=RADIUS,
    )
    for k, end in enumerate(ends):
        gf.create_junction(world, name=f"end{k}", position=(end * length, 0.0, 0.6))
        gf.create_conductor(
            world,
            start="feed",
            end=f"end{k}",
            wire_radius=RADIUS,
            cross_section=95e-6,
            resistivity=0.193e-3 * 95e-6,
            coupling_to_soil="galvanic",
            inductance_model="neumann",
            discretize_segment_length=length / 20,
        )
    gf.create_source(world, attached_to="feed", magnitude=1.0)
    engine = gf.create_engine(
        backend="mom", segment_length=length / 20, frequencies=[50.0]
    )
    return abs(world.solve(engine).input_impedance()[0])


@pytest.mark.parametrize("rho", list(CURVES))
def test_impedance_over_the_length(rho) -> None:
    """``mom`` lies 2.7 to 13.5 % above the curves.

    The same holds for all 59 points read from the ten curves. The excess is 3 to 5 %
    for short conductors, largest where the curve bends, and 5 to 9 % at its end.
    """
    for length, reading in CURVES[rho].items():
        assert 1.02 < _impedance(rho, length) / reading < 1.14


@pytest.mark.parametrize(("rho", "length"), [(100.0, 1000.0), (1000.0, 3200.0)])
def test_the_curves_end_where_the_impedance_stops_falling(rho, length) -> None:
    """The largest effective length of the standard lies just before the minimum.

    From 0.8 times to the printed length ``|Z|`` falls by 4 %. The flat minimum lies
    about 10 % further on and is 0.35 % lower. Twice the length has 5 % more again.
    """
    at_end = _impedance(rho, length)
    assert _impedance(rho, 0.8 * length) / at_end == pytest.approx(1.045, abs=0.005)
    assert _impedance(rho, 1.1 * length) / at_end == pytest.approx(0.9965, abs=0.001)
    assert _impedance(rho, 1.2 * length) / at_end == pytest.approx(1.0, abs=0.002)
    assert _impedance(rho, 2.0 * length) / at_end == pytest.approx(1.053, abs=0.005)


def _long_wire_after_sunde(rho: float, length: float) -> float:
    """``|K coth(Gamma s)|`` in Ω: Sunde, Eqs. (5.39), (5.47) and (6.11).

    Propagation constant ``Gamma`` and characteristic impedance ``K`` of a long bare
    wire (*Earth Conduction Effects in Transmission Systems*, pp. 148 and 149). The
    book prints ``K coth(Gamma s)`` for direct current (p. 187). For the leakage of a
    wire at the depth ``d`` it takes the radius ``sqrt(2 a d)`` (p. 257), for the
    impedance along the wire its own.
    """
    omega, mu_0 = 100.0 * math.pi, 4.0e-7 * math.pi
    soil = 1j * omega * mu_0 / rho
    internal = 0.193e-3 + 1j * omega * mu_0 / (8.0 * math.pi)
    gamma = cmath.sqrt(soil)
    for _ in range(60):
        along = cmath.log(1.85 / (RADIUS * cmath.sqrt(soil + gamma**2)))
        along = internal + 1j * omega * mu_0 / (2.0 * math.pi) * along
        leakage = cmath.log(1.12 / (gamma * math.sqrt(2.0 * RADIUS * 0.6)))
        leakage = math.pi / (rho * leakage)
        gamma = 0.5 * (gamma + cmath.sqrt(along * leakage))
    return abs(cmath.sqrt(along / leakage) / cmath.tanh(gamma * length))


@pytest.mark.parametrize("rho", list(CURVES))
def test_the_longest_conductors_after_sunde(rho) -> None:
    """The formula for a long wire lies close above ``mom``, further from the curve.

    1.2 to 1.5 % and 7 to 8 % at the ends of the curves, where ``|Gamma| s`` is about
    1.6. For the shorter conductors of the table it lies 7 to 37 % above ``mom``.
    """
    *shorter, longest = CURVES[rho]
    formula = _long_wire_after_sunde(rho, longest)
    assert 1.01 < formula / _impedance(rho, longest) < 1.02
    assert 1.06 < formula / CURVES[rho][longest] < 1.09
    for length in shorter:
        formula = _long_wire_after_sunde(rho, length)
        assert 1.06 < formula / _impedance(rho, length) < 1.38


def test_the_curves_hold_the_voltage_drop_along_the_conductor() -> None:
    """1 km in 100 Ω·m, printed 0.41 Ω; ``mom`` 0.436 Ω for a feed at one end.

    A wire at one potential would have 0.287 Ω, the same conductor fed in its middle
    0.311 Ω.
    """
    world = gf.create_world(soil=gf.HomogeneousSoil(rho=100.0))
    line = {"start": (0.0, 0.0, 0.6), "end": (1000.0, 0.0, 0.6)}
    gf.create_electrode(world, "strip", name="G", wire_radius=RADIUS, **line)
    gf.create_source(world, attached_to="G", magnitude=1.0)
    engine = gf.create_engine(backend="mom", segment_length=10.0, frequencies=[50.0])
    with pytest.warns(LongElectrodeWarning, match="too low"):
        one_potential = abs(world.solve(engine).input_impedance()[0])
    assert one_potential == pytest.approx(0.287, abs=0.002)
    middle = _impedance(100.0, 1000.0, ends=(-0.5, 0.5))
    assert middle == pytest.approx(0.311, abs=0.002)
    assert _impedance(100.0, 1000.0) == pytest.approx(0.436, abs=0.002)
