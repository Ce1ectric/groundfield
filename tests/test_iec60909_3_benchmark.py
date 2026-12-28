"""IEC 60909-3: earth-return impedances and reduction factors of its examples.

The printed values are those of DIN EN 60909-3 (VDE 0102-3):2010-08, which is
IEC 60909-3:2009:

* Table 2: equivalent earth-return depth;
* Annex A: a 66-kV overhead line with one earth wire of steel;
* Annex C: a 10-kV cable with three cores in one screen;
* Annex D: three single-core 110-kV cables with lead sheaths in trefoil.

The reduction factor ``r`` is the part of the earth-fault current that returns
through the earth. The rest returns through the earth wire or the cable sheaths.
The lines and cables are solved at 50 Hz.
"""

from __future__ import annotations

import math

import pytest

import groundfield as gf
from groundfield.references import earth_return
from tests.benchmarks.earth_wire import earth_share

#: resistivity in Ω·m: equivalent depth in m at 50 Hz and 60 Hz. The row for marshland
#: gives limits only (below 20 Ω·m less than 420 m and 380 m) and is left out.
TABLE_2 = {
    10.0: (295.0, 270.0),
    50.0: (660.0, 600.0),
    70.0: (780.0, 710.0),
    100.0: (931.0, 850.0),
    200.0: (1320.0, 1200.0),
    1000.0: (2950.0, 2690.0),
    1200.0: (3230.0, 2950.0),
    3000.0: (5110.0, 4670.0),
    10000.0: (9330.0, 8520.0),
}

_S = 90.1e-3  # distance of the axes of the three single-core cables in m
#: Annexes C and D, in 100 Ω·m: axes (y, z) of the sheaths, radius of the core, mean
#: radius of the sheath in m, resistance of a sheath in Ω/m, printed reduction factor
CABLES = {
    "C": {
        "axes": [(0.0, 1.0)],
        "core": 6.91e-3,
        "sheath": 23.6e-3,
        "R_S": 0.714e-3,
        "r": 0.5318 - 0.4633j,
    },
    "D": {
        "axes": [
            (0.0, 1.0),
            (-_S / 2, 1.0 + _S * math.sqrt(0.75)),
            (_S / 2, 1.0 + _S * math.sqrt(0.75)),
        ],
        "core": 15.6e-3,
        "sheath": 39.8e-3,
        "R_S": 0.379e-3,
        "r": 0.0572 - 0.1945j,
    },
}


# ---------------------------------------------------------------------
# 1. Formulas of the standard and groundfield.references.earth_return
# ---------------------------------------------------------------------


def test_equivalent_depth_of_table_2() -> None:
    """The 658.87 of the module gives the printed depths within 0.4 %."""
    for rho, (at_50, at_60) in TABLE_2.items():
        solved = earth_return.carson_equivalent_depth(rho, 50.0)
        assert solved == pytest.approx(at_50, rel=0.002)
        solved = earth_return.carson_equivalent_depth(rho, 60.0)
        assert solved == pytest.approx(at_60, rel=0.004)


def test_earth_wire_of_annex_a() -> None:
    """Steel wire of 4.5 mm radius, 2.92 Ω/km, relative permeability 75, 1000 Ω·m.

    The permeability enters as a smaller geometric mean radius, ``a exp(-mu_r / 4)``.
    """
    gmr = 4.5e-3 * math.exp(-75.0 / 4.0)
    own = 2.92e-3 + earth_return.carson_self_impedance(1000.0, 50.0, gmr=gmr)
    to_line = earth_return.carson_mutual_impedance(1000.0, 50.0, separation=6.0)
    assert 1e3 * own == pytest.approx(2.969 + 2.020j, abs=1e-3)
    assert 1e3 * to_line == pytest.approx(0.049 + 0.389j, abs=1e-3)
    assert 1.0 - to_line / own == pytest.approx(0.928 - 0.082j, abs=1e-3)


@pytest.mark.parametrize("annex", ["C", "D"])
def test_reduction_factor_formula_of_the_sheaths(annex) -> None:
    """Eqs. (37) and (48): ``R_S / (R_S + n z)`` with the earth return ``z``.

    ``n`` parallel sheaths act like one of the geometric mean radius of the bundle.
    """
    cable = CABLES[annex]
    n = len(cable["axes"])
    radius = (cable["sheath"] * _S ** (n - 1)) ** (1.0 / n)
    z = n * earth_return.carson_self_impedance(100.0, 50.0, gmr=radius)
    assert cable["R_S"] / (cable["R_S"] + z) == pytest.approx(cable["r"], abs=1e-4)


# ---------------------------------------------------------------------
# 2. The same earth wire and cables in the solver
# ---------------------------------------------------------------------


def test_earth_wire_of_annex_a_in_the_solver() -> None:
    """The solver has no permeability; a smaller radius stands for it.

    The wire is insulated from the soil, so its radius sets only its inductance. With
    ``a exp(-(mu_r - 1) / 4)`` in place of the radius ``a`` a wire without permeability
    has the inductance of the steel wire. The height above the soil, not stated, has no
    effect on the printed digits.
    """
    solved = earth_share(
        rho=1000.0,
        radius=4.5e-3 * math.exp(-(75.0 - 1.0) / 4.0),
        resistance=2.92e-3,
        height=20.0,
        distance=6.0,
    )
    assert solved == pytest.approx(0.928 - 0.082j, abs=5e-4)


def _cable_line(annex: str, spans: int, span: float) -> gf.World:
    """Cables earthed at the nodes ``S0 … Sn``; the core of the first one is faulty.

    1 A enters the core at ``S0``, passes to its sheath and the earth electrode at the
    far end and returns to ``S0``. The electrodes are rings of 20 m radius, 60 m beside
    the cables.
    """
    cable = CABLES[annex]
    world = gf.create_world(soil=gf.HomogeneousSoil(rho=100.0))
    for k in range(spans + 1):
        x = k * span
        gf.create_electrode(
            world, "ring", name=f"S{k}", center=(x, 60.0, 0.8), radius=20.0
        )
        for m, (y, z) in enumerate(cable["axes"]):
            gf.create_junction(world, name=f"J{m}-{k}", position=(x, y, z))
            gf.create_conductor(world, start=f"J{m}-{k}", end=f"S{k}")
    y, z = cable["axes"][0]
    for name, x in (("near", 0.0), ("far", spans * span)):
        gf.create_junction(world, name=name, position=(x, y, z))
    gf.create_conductor(world, start="far", end=f"S{spans}")
    gf.create_conductor(
        world,
        start="near",
        end="far",
        wire_radius=cable["core"],
        cross_section="from_radius",
        inductance_model="neumann",
        discretize_segment_length=span,
    )
    for m in range(len(cable["axes"])):
        for k in range(spans):
            gf.create_conductor(
                world,
                start=f"J{m}-{k}",
                end=f"J{m}-{k + 1}",
                conductor_type="cable_shield",
                wire_radius=cable["sheath"],
                cross_section=1e-4,
                resistivity=cable["R_S"] * 1e-4,
                inductance_model="neumann",
            )
    gf.create_source(world, attached_to="near", return_to="S0", magnitude=1.0)
    return world


def _solve(world: gf.World, model: str) -> gf.FieldResult:
    engine = gf.create_engine(
        backend="mom",
        segment_length=5.0,
        frequencies=[50.0],
        earth_inductive_model=model,
    )
    return world.solve(engine)


@pytest.mark.parametrize(
    ("annex", "model", "bound"),
    [("C", "carson_series", 5e-4), ("D", "carson_series", 5e-4)]
    + [("C", "sommerfeld", 0.013)],
)
def test_reduction_factor_of_one_section(annex, model, bound) -> None:
    """5 km of cable, sheaths earthed at both ends.

    The voltage ``U`` of the far electrode against the near one drives a current back
    through the sheaths, so that ``I_E = r (I - U / (R_S l / n))`` for ``n`` sheaths of
    the length ``l``. ``carson_series`` counts per metre, like the standard, and gives
    its ``r``. ``sommerfeld`` holds the ends of the line; its difference falls with
    the length: 1.2 % for 5 km, 0.6 % for 10 km, 0.3 % for 20 km.
    """
    cable, length = CABLES[annex], 5000.0
    result = _solve(_cable_line(annex, 1, length), model)
    earth = result.electrode_currents["S1"][0]
    volt = result.electrode_potentials
    sheaths = cable["R_S"] * length / len(cable["axes"])
    drive = 1.0 - (volt["S1"][0] - volt["S0"][0]) / sheaths
    assert earth / drive == pytest.approx(cable["r"], rel=bound)


@pytest.mark.parametrize("annex", ["C", "D"])
def test_reduction_factor_far_from_the_ends(annex) -> None:
    """41 km of cable, earthed every kilometre: ``r`` is what the solve shows.

    In the middle of the line no current leaves the sheaths any more, and the part of
    the fault current that flows in the earth is ``r`` itself. Measured: 0.01 % off
    for Annex C, 0.04 % for Annex D.
    """
    spans = 41
    result = _solve(_cable_line(annex, spans, 1000.0), "carson_series")
    far_half = range((spans + 1) // 2, spans + 1)
    earth = sum(result.electrode_currents[f"S{k}"][0] for k in far_half)
    assert earth == pytest.approx(CABLES[annex]["r"], rel=1e-3)
