"""Published earthing benchmarks: rods in three layers and earthed lines.

Two sets of values that groundfield did not help to compute (the examples of IEEE
Std 80 are in ``tests/test_ieee80_benchmark.py``):

* **Four rods through three layers** — finite-volume values tabulated in the
  tests of the open-source program ``Earthing_System`` (second-hand). In soil
  of three layers the integral backends take wires in the top layer only, so
  the axisymmetric ``fem`` model answers here; the cases stand ready for a
  many-layer thin-wire kernel.
* **Two earthed lines over layered soil** — ``empymod`` 2.7.0 (Werthmüller
  2017, exact kernels of the layered half-space, 31 x 31 point bipoles,
  digital-filter transform of its default settings). The values are fixed
  here, so the test needs no ``empymod``.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import pytest

import groundfield as gf

# ---------------------------------------------------------------------
# Rods through three layers
# ---------------------------------------------------------------------

#: resistivities in Ω·m, thicknesses, top depth, length, radius in m, value in Ω
ROD_IN_THREE_LAYERS = [
    ((300.0, 30.0, 3000.0), (1.0, 1.5), 0.3, 4.0, 0.008, 29.88514),
    ((50.0, 800.0, 20.0), (1.0, 2.0), 0.5, 6.0, 0.008, 5.419591),
    ((164.5, 71.6, 203.7), (1.2, 10.6), 0.0, 15.0, 0.008, 8.038),
    ((1000.0, 100.0, 10.0), (0.5, 2.0), 0.2, 5.0, 0.010, 3.285367),
]


@pytest.mark.parametrize("case", ROD_IN_THREE_LAYERS)
def test_rod_through_three_layers(case) -> None:
    """Axisymmetric ``fem`` against finite volumes (measured +0.03 … +0.07 %)."""
    rhos, thicknesses, top, length, radius, reference = case
    layers = [
        gf.SoilLayer(rho=rho, h=h)
        for rho, h in zip(rhos, (*thicknesses, None), strict=True)
    ]
    w = gf.create_world(soil=gf.MultiLayerSoil(layers=layers))
    gf.create_electrode(
        w,
        "rod",
        name="R",
        position=(0.0, 0.0, top),
        length=length,
        wire_radius=radius,
    )
    gf.create_source(w, attached_to="R", magnitude=1.0)
    result = w.solve(gf.create_engine(backend="fem"))
    assert result.input_impedance()[0].real == pytest.approx(reference, rel=2e-3)


# ---------------------------------------------------------------------
# Two earthed lines over layered soil: empymod
# ---------------------------------------------------------------------

#: (rho_1, rho_2) in Ω·m, h_1 in m, mutual impedance in Ω at 0.1 mHz, 50 Hz and
#: 1 kHz of two parallel earthed lines of 100 m, 50 m apart, 0.7 m deep.
EMPYMOD_LINES = [
    (
        (100.0, 1000.0),
        10.0,
        1.56472091,
        1.564819824 + 0.002730207j,
        1.573738553 + 0.047366315j,
    ),
    (
        (30.0, 1000.0),
        5.0,
        1.10135956,
        1.101464388 + 0.00210603j,
        1.111395245 + 0.034215268j,
    ),
    (
        (30.0, 200.0),
        10.0,
        0.39591991,
        0.396136717 + 0.002996984j,
        0.413075874 + 0.043501037j,
    ),
    (
        (1000.0, 30.0),
        10.0,
        0.12570957,
        0.126166961 + 0.005491714j,
        0.150820656 + 0.078209123j,
    ),
]


def _line_impedance_change(
    soil: gf.TwoLayerSoil, model: Literal["frequency", "dc"]
) -> np.ndarray:
    """``Z(f) - Z(0)`` in Ω of the two lines from the public API, 50 Hz and 1 kHz."""
    w = gf.create_world(soil=soil)
    corners = {"A": (0, 0), "B": (100, 0), "C": (0, 50), "D": (100, 50)}
    for name, (x, y) in corners.items():
        gf.create_electrode(
            w, "ring", name=name, center=(x, y, 0.7), radius=0.6, wire_radius=0.005
        )
    gf.create_junction(w, name="J", position=(0, 0, 0.7))
    line = {"cross_section": 50e-6, "inductance_model": "neumann"}
    gf.create_conductor(w, name="l1", start="J", end="B", **line)
    # An open second line: 10 MΩ in series, its voltage read off its current.
    ohm = 1e7
    gf.create_conductor(
        w, name="l2", start="C", end="D", lumped_series_resistance_ohm=ohm, **line
    )
    gf.create_source(w, attached_to="J", return_to="A", magnitude=1.0)
    r = w.solve(
        gf.create_engine(frequencies=[1e-3, 50.0, 1000.0], earth_galvanic_model=model)
    )
    z = -np.asarray(r.electrode_currents["D"]) / np.asarray(r.electrode_currents["B"])
    return ohm * (z[1:] - z[0].real)


@pytest.mark.parametrize("case", EMPYMOD_LINES, ids=lambda c: f"{c[0]}")
def test_lines_over_layered_soil_against_empymod(case) -> None:
    """The change of the mutual impedance with frequency is that of empymod.

    Within 2 %; rings of 0.6 m radius stand for the point ends. With the line
    ends at direct current, the only form up to 2026.11.0, the 1 kHz reactance
    over a conductive top layer is 1.8 to 2.7 times the true one.
    """
    rhos, h_1, direct, *at_frequency = case
    soil = gf.TwoLayerSoil(rho_1=rhos[0], rho_2=rhos[1], h_1=h_1)
    change = np.array(at_frequency) - direct
    solved = _line_impedance_change(soil, "frequency")
    assert np.all(np.abs(solved - change) <= 0.02 * np.abs(change))
    if rhos[0] < rhos[1]:
        assert _line_impedance_change(soil, "dc")[1].imag > 1.7 * change[1].imag
