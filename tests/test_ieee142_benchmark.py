"""IEEE Std 142-2007, Table 4-6: several rods in parallel.

``n`` equal rods have the resistance ``F R / n`` with the resistance ``R`` of one rod.
The table (p. 168) gives one factor ``F`` for each ``n``, for rods that stand one rod
length apart in a line, a hollow triangle, a circle or a square (p. 165). The hollow
square fits it best and is solved here for four and more rods.
"""

from __future__ import annotations

import math

import pytest

import groundfield as gf

#: number of rods: printed factor F, largest difference of the solution
TABLE_4_6 = {
    2: (1.16, 0.03),
    3: (1.29, 0.03),
    4: (1.36, 0.005),
    8: (1.68, 0.035),
    12: (1.80, 0.02),
    16: (1.92, 0.02),
    20: (2.00, 0.02),
    24: (2.16, 0.065),
}

LENGTH = 3.0


def _resistance(places: list[tuple[float, float]]) -> float:
    """Resistance in Ω of bonded rods of 3 m and 16 mm in 100 Ω·m."""
    world = gf.create_world(soil=gf.HomogeneousSoil(rho=100.0))
    for k, (x, y) in enumerate(places):
        gf.create_electrode(
            world,
            "rod",
            name=f"R{k}",
            position=(x, y, 0.0),
            length=LENGTH,
            wire_radius=0.008,
        )
        if k:
            gf.create_conductor(world, start="R0", end=f"R{k}")
    gf.create_source(world, attached_to="R0", magnitude=1.0)
    engine = gf.create_engine(backend="mom", segment_length=0.25, frequencies=[0.0])
    return world.solve(engine).input_impedance()[0].real


def _places(n: int) -> list[tuple[float, float]]:
    """``n`` places one rod length apart: a pair, a triangle, the sides of a square."""
    if n < 4:
        top = (0.5 * LENGTH, math.sqrt(0.75) * LENGTH)
        return [(0.0, 0.0), (LENGTH, 0.0), top][:n]
    m = n // 4
    side, s = m * LENGTH, [k * LENGTH for k in range(m)]
    return (
        [(x, 0.0) for x in s]
        + [(side, y) for y in s]
        + [(side - x, side) for x in s]
        + [(0.0, side - y) for y in s]
    )


@pytest.mark.parametrize("n", list(TABLE_4_6))
def test_multiple_rods_of_table_4_6(n) -> None:
    """``mom``: F = 1.13, 1.26, 1.36, 1.63, 1.78, 1.89, 1.97, 2.03 for 2 to 24 rods."""
    printed, bound = TABLE_4_6[n]
    factor = n * _resistance(_places(n)) / _resistance([(0.0, 0.0)])
    assert factor == pytest.approx(printed, rel=bound)
    assert factor <= printed * 1.005, "the table never reads low"
