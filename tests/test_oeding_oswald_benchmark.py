"""Oeding and Oswald (2016): short lines and the reduction factor of an earth wire.

*Elektrische Kraftwerke und Netze*, 8th ed., Springer. The loop inductances of the
same book are tested in ``test_oeding_inductance.py``. All lines are solved at 50 Hz.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from groundfield.coupling.inductance import build_inductance_matrix
from groundfield.coupling.sommerfeld_inductance import (
    LayeredEarth,
    build_sommerfeld_correction_matrix,
)
from groundfield.references import earth_return
from tests.benchmarks.earth_wire import earth_share

OMEGA = 100.0 * math.pi
MU_0 = 4e-7 * math.pi


# ---------------------------------------------------------------------
# 1. Lines shorter than the depth of the earth return
# ---------------------------------------------------------------------


def _depth_and_resistance(length: float, delta: float) -> tuple[float, float]:
    """Eqs. (10.61) and (10.62): depth of the return in m, its resistance in Ω/m.

    The book takes both from Meyer (1984). ``delta`` is the equivalent depth of a long
    line; the equations hold up to a length of ``1.36 delta``.
    """
    depth = 2.0 / math.e * length * math.exp(-length / (math.e * delta))
    return depth, 0.75 * OMEGA * MU_0 / 8.0 * depth / delta


def test_example_of_a_line_of_100_m() -> None:
    """Page 1015, 100 Ω·m: depth 70.7 m, resistance 0.0028 Ω/km."""
    delta = earth_return.carson_equivalent_depth(100.0, 50.0)
    depth, resistance = _depth_and_resistance(100.0, delta)
    assert depth == pytest.approx(70.7, abs=0.05)
    assert 1e3 * resistance == pytest.approx(0.0028, abs=5e-5)


@pytest.mark.parametrize("rho", [100.0, 1000.0])
def test_earth_return_of_a_short_line(rho) -> None:
    """``sommerfeld`` against the approximation for lines of 30 m to 1.36 delta.

    The current of a short line does not reach the depth ``delta`` of a long one. The
    solved reactance lies 0 to 0.5 % below the formula, the resistance 1 to 9 % above.
    """
    radius, depth_of_wire = 0.005, 0.6
    delta = earth_return.carson_equivalent_depth(rho, 50.0)
    for length in (30.0, 100.0, 300.0, 1000.0, 1.36 * delta):
        wire = np.array([[[0.0, 0.0, depth_of_wire], [length, 0.0, depth_of_wire]]])
        inductance = build_inductance_matrix(wire, np.array([radius]), use_image=False)
        earth = build_sommerfeld_correction_matrix(
            wire,
            np.array([radius]),
            omega=OMEGA,
            earth=LayeredEarth(rhos=(rho,), thicknesses=()),
            image="none",
        )
        solved = (1j * OMEGA * inductance.sum() + earth.sum()) / length
        depth, resistance = _depth_and_resistance(length, delta)
        reactance = OMEGA * MU_0 / (2 * math.pi) * (math.log(depth / radius) + 0.25)
        assert 0.995 < solved.imag / reactance < 1.0005
        assert 1.0 < solved.real / resistance < 1.1


# ---------------------------------------------------------------------
# 2. Reduction factor of an earth wire
# ---------------------------------------------------------------------

#: Figure 16.13 (p. 795), aluminium-steel 240/40, 100 Ω·m: distance between earth wire
#: and phase conductor in m, magnitude of the reduction factor read to about 0.01. The
#: radius of the wire is that of Table 9.1 (p. 264), its resistance that of Table 9.2
#: (p. 283). The height, not stated, is taken as 40 m.
FIGURE_16_13 = {5.0: 0.56, 10.0: 0.61, 15.0: 0.645, 20.0: 0.67, 30.0: 0.70}


@pytest.mark.parametrize("distance", list(FIGURE_16_13))
def test_reduction_factor_of_an_earth_wire(distance) -> None:
    """The figure within the accuracy to which it can be read."""
    solved = earth_share(
        rho=100.0,
        radius=10.95e-3,
        resistance=0.1188e-3,
        height=40.0,
        distance=distance,
    )
    assert abs(solved) == pytest.approx(FIGURE_16_13[distance], abs=0.006)
