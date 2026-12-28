"""Comparison with Tsiamitros et al. (2005): cables in two-layer soil.

D. A. Tsiamitros, G. K. Papagiannis, D. P. Labridis and P. S. Dokopoulos,
"Earth return path impedances of underground cables for the two-layer earth
case", *IEEE Trans. Power Delivery* 20(3), 2005, 2174-2181. Table I (p. 2177)
lists six soils. Figures 7 and 8 (p. 2178) show how far the magnitude
of an impedance per metre moves when the lower layer takes its own resistivity
instead of that of the upper layer; the values below were read from the curves
to about half a percentage point.

The article does not say which impedance each figure shows. The mutual impedance
of the two outer cables, 0.5 m apart, meets every point of figure 7 within 0.4
percentage points; for neighbouring cables, 0.25 m apart, the changes would be
up to 1.7 points smaller. Figure 8 fits the self impedance of one cable with the
radius of its conductor; with the outer radius, 48.4 mm, the changes would be up
to 1 point larger. The depth of the cable and the internal impedance of the
conductor move the values by 0.2 points at most, so the figure does not tell
them. Taken here: the top cable, with the internal impedance.
"""

from __future__ import annotations

import cmath
import math
from itertools import pairwise

import pytest
from scipy.integrate import quad
from scipy.special import ive

from groundfield.coupling.sommerfeld_inductance import (
    LayeredEarth,
    per_metre_mutual_impedance,
)
from groundfield.references.pollaczek import (
    pollaczek_mutual_impedance,
    pollaczek_self_impedance,
)

MU_0 = 4.0e-7 * math.pi

#: Three single-core cables side by side (p. 2177): depth and distance of the
#: neighbours in m. Upright arrangement: depth of the top cable (p. 2178).
DEPTH, SPACING = 1.2, 0.25
TOP_DEPTH = 0.75
#: Radius of the conductor in m and its conductivity in S/m (p. 2177).
CONDUCTOR_RADIUS, CONDUCTIVITY = 0.0234, 5.88235e7

#: Table I: resistivity of the upper and the lower layer in ohm-metres and
#: thickness of the upper layer in m; change of the magnitude in percent read
#: from figure 7 at 50 Hz and 1 kHz, then from figure 8.
SOILS = {
    "I": (372.729, 145.259, 2.690, (-5.8, -7.0), (-4.2, -4.7)),
    "II": (246.841, 1058.79, 2.139, (9.0, 10.7), (6.4, 7.4)),
    "III": (57.344, 96.714, 1.651, (3.5, 4.1), (2.4, 2.7)),
    "IV": (494.883, 93.663, 4.370, (-10.0, -11.9), (-7.1, -8.1)),
    "V": (160.776, 34.074, 1.848, (-10.0, -12.4), (-7.1, -8.1)),
    "VI": (125.526, 1093.08, 2.713, (14.0, 16.5), (9.8, 11.0)),
}
FREQUENCIES = (50.0, 1000.0)
POINTS = [
    pytest.param(name, k, id=f"{name}-{frequency:.0f}Hz")
    for name in SOILS
    for k, frequency in enumerate(FREQUENCIES)
]


def _change(layered: complex, uniform: complex) -> float:
    """Change of the magnitude in percent."""
    return 100.0 * (abs(layered) / abs(uniform) - 1.0)


def _internal_impedance(frequency: float) -> complex:
    """Internal impedance per metre of the solid conductor (Bessel functions)."""
    m = cmath.sqrt(2.0j * math.pi * frequency * MU_0 * CONDUCTIVITY)
    x = m * CONDUCTOR_RADIUS
    return m / (2.0 * math.pi * CONDUCTOR_RADIUS * CONDUCTIVITY) * ive(0, x) / ive(1, x)


@pytest.mark.parametrize("name, k", POINTS)
def test_mutual_impedance_against_figure_7(name: str, k: int) -> None:
    rho_1, rho_2, thickness, figure, _ = SOILS[name]

    def reference(lower: float) -> complex:
        return pollaczek_mutual_impedance(
            rho_1,
            lower,
            thickness,
            FREQUENCIES[k],
            depth_i=DEPTH,
            depth_j=DEPTH,
            separation=2 * SPACING,
        )

    def engine(lower: float) -> complex:
        return per_metre_mutual_impedance(
            DEPTH,
            DEPTH,
            2 * SPACING,
            omega=2.0 * math.pi * FREQUENCIES[k],
            earth=LayeredEarth(rhos=(rho_1, lower), thicknesses=(thickness,)),
        )

    for impedance in (reference, engine):
        change = _change(impedance(rho_2), impedance(rho_1))
        assert change == pytest.approx(figure[k], abs=0.5)


@pytest.mark.parametrize("name, k", POINTS)
def test_self_impedance_against_figure_8(name: str, k: int) -> None:
    rho_1, rho_2, thickness, _, figure = SOILS[name]

    def impedance(lower: float) -> complex:
        earth_return = pollaczek_self_impedance(
            rho_1,
            lower,
            thickness,
            FREQUENCIES[k],
            depth=TOP_DEPTH,
            gmr=CONDUCTOR_RADIUS,
        )
        return earth_return + _internal_impedance(FREQUENCIES[k])

    change = _change(impedance(rho_2), impedance(rho_1))
    assert change == pytest.approx(figure[k], abs=0.4)


def _printed_integral(
    frequency: float,
    soil: tuple[float, float, float],
    depths: tuple[float, float],
    distance: float,
) -> complex:
    """Eqs. (8) and (A.16) without their displacement currents, in ohm/m.

    Eq. (8), p. 2176, holds for two cables in the upper layer, Eq. (A.16),
    p. 2180, for one cable in each layer. The article has no equation for two
    cables in the lower layer.
    """
    rho_1, rho_2, d = soil
    omega = 2.0 * math.pi * frequency
    h_1, h_2 = min(depths), max(depths)

    def integrand(u: float) -> complex:
        a_0 = u
        a_1 = cmath.sqrt(u * u + 1j * omega * MU_0 / rho_1)
        a_2 = cmath.sqrt(u * u + 1j * omega * MU_0 / rho_2)
        s_10, d_10 = a_1 + a_0, a_1 - a_0
        s_21, d_21 = a_1 + a_2, a_1 - a_2
        # both sides of the fraction carry the factor exp(-a_1 d)
        below = s_10 * s_21 - d_10 * d_21 * cmath.exp(-2.0 * a_1 * d)
        if h_2 < d:
            near, total = h_2 - h_1, h_1 + h_2
            above = (
                s_10 * s_21 * cmath.exp(-a_1 * near)
                + s_10 * d_21 * cmath.exp(-a_1 * (2.0 * d - total))
                + d_10 * s_21 * cmath.exp(-a_1 * total)
                + d_10 * d_21 * cmath.exp(-a_1 * (2.0 * d - near))
            ) / (2.0 * a_1)
        else:
            above = cmath.exp(-a_2 * (h_2 - d)) * (
                s_10 * cmath.exp(-a_1 * (d - h_1)) + d_10 * cmath.exp(-a_1 * (d + h_1))
            )
        return above / below * math.cos(u * distance)

    edges = (0.0, 0.01, 0.1, 1.0, 10.0, 60.0 / (h_2 - h_1))
    total = sum(
        quad(integrand, low, high, limit=400, epsabs=1e-13, complex_func=True)[0]
        for low, high in pairwise(edges)
    )
    return 1j * omega * MU_0 / math.pi * total


@pytest.mark.parametrize("name", SOILS)
def test_printed_equations(name: str) -> None:
    rho_1, rho_2, thickness = SOILS[name][:3]
    for depths in ((0.6, DEPTH), (DEPTH, thickness + 0.8)):
        z = pollaczek_mutual_impedance(
            rho_1,
            rho_2,
            thickness,
            1000.0,
            depth_i=depths[0],
            depth_j=depths[1],
            separation=0.5,
        )
        printed = _printed_integral(1000.0, (rho_1, rho_2, thickness), depths, 0.5)
        assert abs(z / printed - 1.0) < 1e-8
