"""Carson 1926 reference values for the test suite.

This module holds the five worked examples printed in Carson's paper
(Bell Syst. Tech. J. 5(4), 1926, pp. 552–554) and four values of his
integral from an own numerical quadrature. The implementation in
:mod:`groundfield.coupling.carson` must reproduce them.

All values are given in the **dimensionless** form
$J(p, q) = P(a, \\theta) + j Q(a, \\theta)$, Carson's Eq. (29), without
the $(\\omega \\mu_0 / \\pi)$ pre-factor. The production code applies
that pre-factor in
:func:`~groundfield.coupling.carson.carson_self_correction` and
:func:`~groundfield.coupling.carson.carson_mutual_correction`.

References
----------
- Carson, J. R. (1926). Wave propagation in overhead wires with
  ground return. *Bell Syst. Tech. J.* **5**(4), 539–554. The values
  of the examples are those printed on pp. 552–554.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

__all__ = [
    "CarsonExample",
    "WAVE_ANTENNA_10_OHM_M",
    "WAVE_ANTENNA_1000_OHM_M",
    "RAILWAY_25HZ",
    "RAILWAY_25HZ_RAIL",
    "RAILWAY_25HZ_1000_OHM_M",
    "REGRESSION_ANCHORS",
    "TLEIS_TAB_3_2",
    "all_examples",
]


@dataclass(frozen=True)
class CarsonExample:
    """One worked example for the Carson series test suite.

    Attributes
    ----------
    name
        Human-readable label.
    a
        Carson parameter $a = D \\sqrt{\\omega\\mu_0\\sigma}$ with the
        distance $D$ to the image (Carson writes $r$).
    theta
        Carson angle $\\theta$ in radians ($\\theta = 0$ for the
        self-impedance case, $\\arctan(d/(h_i+h_j))$ for mutual).
    P_expected
        Reference value for the real part $P$ of the Carson integral
        $J = P + jQ$.
    Q_expected
        Reference value for the imaginary part $Q$ of $J$.
    abs_tolerance
        Absolute tolerance on $P$ and $Q$ against which the
        implementation is compared (default 0.0).
    rel_tolerance
        Relative tolerance on $P$ and $Q$ (default 0.05). The test
        passes if either bound is met.
    source
        Bibliographic source.
    """

    name: str
    a: float
    theta: float
    P_expected: float
    Q_expected: float
    abs_tolerance: float = 0.0
    rel_tolerance: float = 0.05
    source: str = ""


# ---------------------------------------------------------------------
# Carson 1926, p. 552 — wave antenna
# ---------------------------------------------------------------------
#
# One wire at h = 1000 cm = 10 m, f = 50 kHz. Carson gives the ground
# conductivity lambda in electromagnetic cgs units (1 emu = 1e11 S/m)
# and reports r = 2 h sqrt(alpha) with alpha = 4 pi lambda omega; in SI
# units this is a = 2 h sqrt(omega mu_0 sigma).
#
#   lambda = 1e-12 emu = 0.1 S/m,   10 ohm-m:   r = 4.0
#   lambda = 1e-14 emu = 0.001 S/m, 1000 ohm-m: r = 0.4
#
# The tolerances of the printed examples follow from the number of
# printed digits; each docstring names the exact value.


WAVE_ANTENNA_10_OHM_M = CarsonExample(
    name="Wave antenna, 10 ohm-m (Carson 1926 p. 552)",
    a=4.0,
    theta=0.0,
    P_expected=0.126,
    Q_expected=0.168,
    abs_tolerance=0.0005,
    rel_tolerance=0.0,
    source="Carson 1926, Bell Syst. Tech. J. 5(4), p. 552",
)
"""Carson's wave antenna over 10 Ω·m (1926, p. 552): ``a = 4.0``, ``theta = 0``.

Printed: J = 0.126 + j 0.168; exact: 0.1260 + j 0.1678. The point lies
between Carson's two approximations: his short form (Eqs. 34, 35) ends at
1/4, his asymptotic form (Eqs. 36, 37) starts at 5. Named
``WAVE_ANTENNA_HIGH_RHO`` up to 2026.12.0, although 10 Ω·m is the lower
of the two resistivities.
"""


WAVE_ANTENNA_1000_OHM_M = CarsonExample(
    name="Wave antenna, 1000 ohm-m (Carson 1926 p. 552)",
    a=0.4,
    theta=0.0,
    P_expected=0.323,
    Q_expected=0.871,
    abs_tolerance=0.001,
    # The printed Q is 2.1 % above the exact value (see below).
    rel_tolerance=0.021,
    source="Carson 1926, Bell Syst. Tech. J. 5(4), p. 552",
)
"""Carson's wave antenna over 1000 Ω·m (1926, p. 552): ``a = 0.4``, ``theta = 0``.

Printed, twice: J = 0.323 + j 0.871; exact: 0.3222 + j 0.8534. The
printed Q is 2 % too high. Neither the short form of Eq. (35), which
gives 0.860, nor the unrounded argument ``a = 0.397``, which gives 0.856,
explains it. Named ``WAVE_ANTENNA_LOW_RHO`` up to 2026.12.0, although
1000 Ω·m is the higher of the two resistivities.
"""


# ---------------------------------------------------------------------
# Carson 1926, pp. 553–554 — induction from electric railway systems
# ---------------------------------------------------------------------
#
# f = 25 Hz; trolley wire and parallel telephone line both at
# h = 1000 cm = 10 m, 40 m apart; the rail lies at the surface below the
# trolley wire. Carson works with rounded arguments:
#
#   wire to line, 10 ohm-m:   r = 0.2,   theta = 63 deg 30 min
#                             (unrounded 0.1987, 63.43 deg)
#   rail to line, 10 ohm-m:   r = 0.184, theta = 76 deg
#                             (unrounded 0.1832, 75.96 deg)
#   wire to line, 1000 ohm-m: r = 0.02,  theta = 63 deg 30 min


RAILWAY_25HZ = CarsonExample(
    name="Railway induction, 10 ohm-m (Carson 1926 p. 553)",
    a=0.2,
    theta=math.radians(63.5),
    P_expected=0.369,
    Q_expected=1.135,
    abs_tolerance=0.0005,
    rel_tolerance=0.0,
    source="Carson 1926, Bell Syst. Tech. J. 5(4), p. 553",
)
"""Carson's railway induction at 25 Hz over 10 Ω·m (1926, p. 553).

Trolley wire and telephone line at 10 m height, 40 m apart:
``a = 0.2``, ``theta = 63.5°``. Printed: J = 0.369 + j 1.135; exact:
0.3693 + j 1.1348.
"""


RAILWAY_25HZ_RAIL = CarsonExample(
    name="Railway induction from the rail, 10 ohm-m (Carson 1926 p. 553)",
    a=0.184,
    theta=math.radians(76.0),
    P_expected=0.378,
    Q_expected=1.165,
    abs_tolerance=0.0015,
    rel_tolerance=0.0,
    source="Carson 1926, Bell Syst. Tech. J. 5(4), p. 553",
)
"""Railway induction from the rail to the telephone line (Carson 1926, p. 553).

Rail at the surface, line at 10 m height, 40 m apart, 25 Hz, 10 Ω·m:
``a = 0.184``, ``theta = 76°``. Printed: J = 0.378 + j 1.165; exact:
0.3777 + j 1.1663. The printed Q is 0.0013 too low; the short form of
Eq. (35) gives 1.1649.
"""


RAILWAY_25HZ_1000_OHM_M = CarsonExample(
    name="Railway induction, 1000 ohm-m (Carson 1926 p. 554)",
    a=0.02,
    theta=math.radians(63.5),
    P_expected=0.391,
    Q_expected=2.27,
    abs_tolerance=0.005,
    rel_tolerance=0.0,
    source="Carson 1926, Bell Syst. Tech. J. 5(4), p. 554",
)
"""Carson's railway induction at 25 Hz over 1000 Ω·m (1926, p. 554).

Geometry of :data:`RAILWAY_25HZ`: ``a = 0.02``, ``theta = 63.5°``.
Printed: J = 0.391 + j 2.27; exact: 0.3905 + j 2.2661.
"""


# ---------------------------------------------------------------------
# Own quadrature of Carson's integral
# ---------------------------------------------------------------------
#
# Carson's Eq. (29) evaluated with an adaptive quadrature at 30 digits
# and rounded to six decimals; the closed form of the integral in Struve
# and Neumann functions gives the same digits. The quadrature is repeated
# in tests/test_carson_coupling.py. All four points lie in the range
# 0.25 < a <= 15 where the implementation integrates numerically.


REGRESSION_ANCHORS = (
    CarsonExample(
        name="Anchor a=0.5, theta=0",
        a=0.5,
        theta=0.0,
        P_expected=0.308869,
        Q_expected=0.761666,
        abs_tolerance=1e-6,
        rel_tolerance=0.0,
        source="Own quadrature of Carson's Eq. (29)",
    ),
    CarsonExample(
        name="Anchor a=1.0, theta=0",
        a=1.0,
        theta=0.0,
        P_expected=0.256365,
        Q_expected=0.505240,
        abs_tolerance=1e-6,
        rel_tolerance=0.0,
        source="Own quadrature of Carson's Eq. (29)",
    ),
    CarsonExample(
        name="Anchor a=2.0, theta=pi/4",
        a=2.0,
        theta=math.pi / 4.0,
        P_expected=0.191589,
        Q_expected=0.261049,
        abs_tolerance=1e-6,
        rel_tolerance=0.0,
        source="Own quadrature of Carson's Eq. (29)",
    ),
    CarsonExample(
        name="Anchor a=6.0, theta=pi/4",
        a=6.0,
        theta=math.pi / 4.0,
        P_expected=0.080755,
        Q_expected=0.085390,
        abs_tolerance=1e-6,
        rel_tolerance=0.0,
        source="Own quadrature of Carson's Eq. (29)",
    ),
)
"""Four values of Carson's integral from an own quadrature of Eq. (29).

``(a, theta)`` = (0.5, 0), (1, 0), (2, 45°) and (6, 45°), rounded to six
decimals. They are not printed in the paper; they check the
implementation between its short and its asymptotic form.
"""


TLEIS_TAB_3_2 = REGRESSION_ANCHORS
"""Old name of :data:`REGRESSION_ANCHORS`; use that name instead.

The four values come from an own quadrature. None of them is printed by
Tleis (2008); the name dates from an early draft and is kept for
compatibility.
"""


def all_examples() -> tuple[CarsonExample, ...]:
    """Return all Carson reference examples used by the test suite.

    Returns
    -------
    tuple of CarsonExample
        The five examples printed by Carson (1926) followed by the four
        values of :data:`REGRESSION_ANCHORS`.
    """
    return (
        WAVE_ANTENNA_10_OHM_M,
        WAVE_ANTENNA_1000_OHM_M,
        RAILWAY_25HZ,
        RAILWAY_25HZ_RAIL,
        RAILWAY_25HZ_1000_OHM_M,
        *REGRESSION_ANCHORS,
    )


# Up to 2026.12.0 the labels of the two wave-antenna cases were swapped:
# HIGH_RHO held the 10 ohm-m case and LOW_RHO the 1000 ohm-m case. The old
# names still return the case they always held: a, theta, P and Q are the
# same, the tolerances are narrower.
_RENAMED = {
    "WAVE_ANTENNA_HIGH_RHO": "WAVE_ANTENNA_10_OHM_M",
    "WAVE_ANTENNA_LOW_RHO": "WAVE_ANTENNA_1000_OHM_M",
}


def __getattr__(name: str) -> CarsonExample:
    """Return a renamed example under its old name, with a warning (PEP 562)."""
    new = _RENAMED.get(name)
    if new is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    warnings.warn(
        f"{name} is deprecated; use {new} instead (the same case, the old label "
        "had the resistivity the wrong way round). The old name keeps working "
        "until groundfield 2027.7 at the earliest.",
        DeprecationWarning,
        stacklevel=2,
    )
    example: CarsonExample = globals()[new]
    return example
