"""Fagan and Lee (1970): a ground rod in a cylinder of concrete.

E. J. Fagan and R. H. Lee, "The use of concrete-enclosed reinforcing rods as grounding
electrodes", *IEEE Transactions on Industry and General Applications* IGA-6(4), 337-348.
Table VII, p. 344: resistance of a rod of 10 ft and 3/4 in, bare and in concrete of
16 in diameter. The values are computed with the formula on p. 345, in which the
shell of concrete and the soil outside are in series; it takes an even current along the
rod. The article is the source of Eq. (63) of IEEE Std 80-2013 and of the shell
coefficient of groundfield (ADR-0012).
"""

from __future__ import annotations

import math

import pytest

import groundfield as gf

# The segments are 1.2 to 7.4 radii of the concrete long; the warning asks for 5.
pytestmark = pytest.mark.filterwarnings("ignore:thin-wire")

INCH = 0.0254
LENGTH = 120.0 * INCH
ROD, CONCRETE = 0.375 * INCH, 8.0 * INCH  # radii

#: resistivity of the concrete in Ω·m (None: bare rod): resistance in Ω in soils of
#: 5, 20, 50, 100 and 500 Ω·m
TABLE_VII = {
    30.0: (5.46, 7.89, 12.75, 20.85, 85.7),
    50.0: (8.56, 11.0, 15.85, 23.95, 88.75),
    80.0: (13.21, 15.64, 20.50, 28.6, 93.4),
    None: (1.60, 6.42, 16.0, 32.1, 160.0),
}
SOILS = (5.0, 20.0, 50.0, 100.0, 500.0)


def _resistance(rho: float, concrete: float | None, **options) -> float:
    """Resistance in Ω of the rod from the surface down."""
    world = gf.create_world(soil=gf.HomogeneousSoil(rho=rho))
    wire = {"wire_radius": ROD}
    if concrete is not None:
        shell = concrete / (2.0 * math.pi) * math.log(CONCRETE / ROD)
        wire = {
            "wire_radius": CONCRETE,
            "concrete_shell_coefficient_ohm_m": shell,
        }
    gf.create_electrode(
        world, "rod", name="E", position=(0.0, 0.0, 0.0), length=LENGTH, **wire
    )
    gf.create_source(world, attached_to="E", magnitude=1.0)
    engine = gf.create_engine(frequencies=[0.0], **options)
    return world.solve(engine).input_impedance()[0].real


@pytest.mark.parametrize("concrete", list(TABLE_VII))
def test_rods_of_table_vii(concrete) -> None:
    """``image`` 0.1 to 3 % above the table, ``mom`` between -2 and +3 %.

    The most in conductive soil, where the concrete makes up nearly all of the
    resistance: there the table lies 3 % below its own formula. The lowest value of
    ``mom`` depends on the segments: -1.9 % with 0.25 m, -0.7 % with 1.5 m.
    """
    for rho, printed in zip(SOILS, TABLE_VII[concrete], strict=True):
        image = _resistance(rho, concrete, backend="image")
        assert 0.0 < image / printed - 1.0 < 0.031
        if concrete is not None:
            shell = concrete * math.log(CONCRETE / ROD)
            soil = rho * (math.log(4.0 * LENGTH / CONCRETE) - 1.0)
            formula = (shell + soil) / (2.0 * math.pi * LENGTH)
            assert 0.0 < image / formula - 1.0 < 0.011
        for segment, lowest in ((0.25, -0.02), (1.5, -0.008)):
            mom = _resistance(rho, concrete, backend="mom", segment_length=segment)
            assert lowest < mom / printed - 1.0 < 0.031
