"""Carson's P, Q: the curves of the paper, regime boundaries and memoisation.

The first test compares with Carson's own Figures 2 and 3. The others belong
to the findings 10.46 (asymptote, series, quadrature) and 10.63 (memoisation).
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from groundfield.coupling.carson import (
    _p_q_large,
    _p_q_quadrature,
    carson_mixed_mutual_correction,
    carson_mutual_correction,
    carson_p_q,
)

# Read from the curves of Carson's Figures 2 and 3 (Bell Syst. Tech. J. 5(4),
# 1926): r, theta in degrees, P, Q.
_CURVES = [
    (1.0, 0.0, 0.258, 0.512),
    (1.0, 45.0, 0.267, 0.475),
    (1.0, 90.0, 0.308, 0.360),
    (2.0, 0.0, 0.192, 0.308),
    (2.0, 45.0, 0.192, 0.263),
    (2.0, 90.0, 0.195, 0.112),
    (3.0, 0.0, 0.153, 0.217),
    (3.0, 45.0, 0.144, 0.173),
    (3.0, 90.0, 0.117, 0.032),
    (4.0, 0.0, 0.127, 0.167),
    (4.0, 45.0, 0.116, 0.124),
    (4.0, 90.0, 0.071, 0.001),
    (5.0, 0.0, 0.108, 0.138),
    (5.0, 45.0, 0.096, 0.100),
    (5.0, 90.0, 0.041, 0.000),
]


@pytest.mark.parametrize("r, theta_deg, p_curve, q_curve", _CURVES)
def test_p_and_q_lie_on_the_curves_of_the_paper(
    r: float, theta_deg: float, p_curve: float, q_curve: float
) -> None:
    """P and Q against values read from Carson's Figures 2 and 3.

    The curves can be read to about 0.002 in P, and in Q to about 0.01 up to
    r = 1 and 0.004 above. 26 of the 30 readings agree within that. The
    largest differences are 0.0026 in P (r = 1, 90 degrees), 0.0076 in Q at
    r = 1 and 0.0063 in Q above (r = 4, 45 degrees); the tolerances are the
    next round values.
    """
    P, Q = carson_p_q(r, math.radians(theta_deg))
    assert P == pytest.approx(p_curve, abs=0.003)
    assert Q == pytest.approx(q_curve, abs=0.008 if r <= 1.0 else 0.007)


@pytest.mark.finding("10.46")
@pytest.mark.parametrize("theta", [0.0, 0.5])
def test_q_asymptote_a7_term_has_positive_sign(theta: float) -> None:
    """Residual of the a^-7 asymptote scaled by a^7 is small (correct sign).

    With the historic -45 the scaled residual tends to
    -90 cos(7 theta)/sqrt(2) = -63.6 cos(7 theta) (measured -60.5 at
    a = 20, theta = 0); the quadrature path is machine-accurate there.
    """
    a = 20.0
    _, q_asym = _p_q_large(a, theta)
    _, q_quad = _p_q_quadrature(a, theta)
    assert abs((q_asym - q_quad) * a**7) < 5.0


@pytest.mark.finding("10.46")
@pytest.mark.parametrize("a_boundary", [5.0, 15.0])
@pytest.mark.parametrize("theta", [0.0, 0.7, 1.2, 1.39])
def test_large_a_regime_is_continuous(a_boundary: float, theta: float) -> None:
    """No jump at the old (a = 5) or new (a = 15) asymptote boundary.

    v0.15.0 jumped by 4.5e-4 (theta = 0) to 8.2e-4 (theta = 1.39) at a = 5.
    """
    p_lo, q_lo = carson_p_q(a_boundary * (1.0 - 1e-9), theta)
    p_hi, q_hi = carson_p_q(a_boundary * (1.0 + 1e-9), theta)
    assert abs(p_hi - p_lo) < 1e-6
    assert abs(q_hi - q_lo) < 1e-6


@pytest.mark.finding("10.46")
def test_small_a_regime_is_continuous() -> None:
    """No jump between Carson's series and the quadrature at a = 0.25.

    v0.15.0 omitted the a^2 term -(pi/64) a^2 cos(2 theta) of Q (2.9e-3
    jump), and its theta = 0 quadrature was 6.4e-6 off at a = 0.25.
    """
    for theta in (0.0, 0.7, 1.39):
        p_lo, q_lo = carson_p_q(0.25 * (1.0 - 1e-9), theta)
        p_hi, q_hi = carson_p_q(0.25 * (1.0 + 1e-9), theta)
        # dQ/da = -1/(2a): the 5e-10 step in a alone moves Q by 1e-9.
        assert abs(p_hi - p_lo) < 1e-8
        assert abs(q_hi - q_lo) < 1e-8


@pytest.mark.finding("10.46")
@pytest.mark.parametrize("a", [0.01, 0.1, 0.2, 0.25])
@pytest.mark.parametrize("theta", [0.0, 0.6, 1.2])
def test_small_a_series_matches_an_independent_quadrature(a, theta) -> None:
    """Carson's series to a^12 against mpmath (v0.15.0: up to 3.0e-3 in Q)."""
    mp = pytest.importorskip("mpmath")
    mp.mp.dps = 25
    p = mp.mpf(a) * mp.cos(theta)
    q = mp.mpf(a) * mp.sin(theta)

    def f(mu):
        return (mp.sqrt(mu * mu + 1j) - mu) * mp.exp(-p * mu) * mp.cos(q * mu)

    # Doubling panels until e^{-p mu} < e^{-60}; p >= 0.0036 here, so the
    # (slow) oscillation cos(q mu) is resolved panel by panel.
    edges = [0.0, 0.5]
    while p * edges[-1] < 60.0:
        edges.append(2.0 * edges[-1])
    ref = mp.quad(f, edges + [mp.inf])
    P, Q = carson_p_q(a, theta)
    assert P == pytest.approx(float(mp.re(ref)), abs=1e-12)
    assert Q == pytest.approx(float(mp.im(ref)), abs=1e-12)


@pytest.mark.finding("10.46")
@pytest.mark.parametrize("a", [0.26, 0.3, 0.5, 1.0])
def test_theta_zero_quadrature_is_at_round_off(a) -> None:
    """The theta = 0 quadrature (self terms) against mpmath.

    v0.15.0's single 64-point rule on [0, 30/p] was 6.4e-6 (a = 0.25)
    and 2.2e-6 (a = 0.3) off.
    """
    mp = pytest.importorskip("mpmath")
    mp.mp.dps = 25
    edges = [0.0, 0.5]
    while a * edges[-1] < 60.0:
        edges.append(2.0 * edges[-1])
    ref = mp.quad(
        lambda mu: (mp.sqrt(mu * mu + 1j) - mu) * mp.exp(-a * mu), edges + [mp.inf]
    )
    p_quad, q_quad = _p_q_quadrature(a, 0.0)
    assert p_quad == pytest.approx(float(mp.re(ref)), abs=1e-13)
    assert q_quad == pytest.approx(float(mp.im(ref)), abs=1e-13)


def _closed_form(a: float, theta: float) -> complex:
    """Carson's J from the closed form in Struve and Neumann functions."""
    mp = pytest.importorskip("mpmath")
    # Both functions grow like exp(a) at steep angles and cancel.
    with mp.workdps(30 + int(a)):
        root = mp.sqrt(mp.mpc(0, 1))

        def part(z):
            w = root * z
            struve = mp.struveh(1, w) - mp.bessely(1, w)
            return mp.pi * root / (2 * z) * struve - 1 / z**2

        z = mp.mpf(a) * mp.expj(mp.mpf(theta))
        return complex((part(z) + part(mp.conj(z))) / 2)


@pytest.mark.parametrize("a", [0.26, 1.0, 4.0, 14.9])
@pytest.mark.parametrize(
    "theta", [1e-9, 1e-6, 1e-4, 6e-4, 1e-3, 2e-3, 0.03, 0.5236, 0.8, 1.4, 1.5707]
)
def test_quadrature_matches_the_closed_form_at_every_angle(a, theta) -> None:
    """Up to 2026.12.0 P was 0 from 1e-9 to about 1e-3 rad, Q mostly as well."""
    exact = _closed_form(a, theta)
    P, Q = carson_p_q(a, theta)
    assert P == pytest.approx(exact.real, abs=1e-13)
    assert Q == pytest.approx(exact.imag, abs=1e-13)


@pytest.mark.parametrize(
    "a, theta",
    [
        (0.8970101852786552, 0.32709734724736195),
        (15.64700690602126, 1.5533219415310813),
        (28.0, math.radians(89.9)),
        (90.0, math.radians(85.0)),
    ],
)
def test_quadrature_at_single_points(a, theta) -> None:
    """One ordinary angle and three steep ones beyond a = 15.

    2026.12.0 was 2.6e-5 off (Q) at the first point, 1.7e-6 (P) at the second
    and 2e-10 at the third; its integrator failed at rare points without a sign.
    """
    exact = _closed_form(a, theta)
    P, Q = carson_p_q(a, theta)
    assert P == pytest.approx(exact.real, abs=1e-13)
    assert Q == pytest.approx(exact.imag, abs=1e-13)


@pytest.mark.parametrize("a", [0.2, 1.0, 20.0])
@pytest.mark.parametrize("theta", [0.7, 1.3, 1.5])
def test_p_and_q_are_even_in_the_angle(a, theta) -> None:
    """2026.12.0 read Q = 1.03 instead of 0.40 at a = 1 and -1.3 rad."""
    assert carson_p_q(a, -theta) == carson_p_q(a, theta)


def test_an_angle_beyond_90_degrees_is_refused() -> None:
    """The integral does not exist there; 2026.12.0 returned a number."""
    right_angle = math.pi / 2.0
    exact = _closed_form(1.0, right_angle)
    assert complex(*carson_p_q(1.0, right_angle)) == pytest.approx(exact, abs=1e-13)
    with pytest.raises(ValueError, match="up to 90°"):
        carson_p_q(1.0, right_angle + 1e-6)


@pytest.mark.parametrize(
    "h, other, distance",
    [(20.0, 15.0, 1e-3), (10.0, 10.0, 1e-2), (10.0, -1.0, 1e-3)],
    ids=["above each other", "side by side", "overhead and buried"],
)
def test_two_wires_with_a_very_small_horizontal_distance(h, other, distance) -> None:
    """1 mm or 1 cm must not change the earth return of two wires.

    1 kHz in 10 Ω·m. In 2026.12.0 the resistance of the first two pairs was 0.
    """
    omega, sigma = 2.0 * math.pi * 1000.0, 0.1
    if other > 0.0:
        without, near = (
            carson_mutual_correction(omega, h, other, x, sigma) for x in (0.0, distance)
        )
    else:
        without, near = (
            carson_mixed_mutual_correction(omega, h, -other, x, sigma)
            for x in (0.0, distance)
        )
    assert near == pytest.approx(without, rel=1e-6)


@pytest.mark.finding("10.63")
def test_multifrequency_carson_matrices_are_bit_identical_and_cached() -> None:
    from groundfield.coupling import carson as gc
    from groundfield.coupling.inductance import (
        build_carson_correction_matrices,
        build_carson_correction_matrix,
    )

    # two parallel streets of 10 m segments plus a service drop
    eps = [[[10.0 * k, 0.0, 0.7], [10.0 * (k + 1), 0.0, 0.7]] for k in range(6)]
    eps += [[[10.0 * k, 8.0, 0.7], [10.0 * (k + 1), 8.0, 0.7]] for k in range(6)]
    eps += [[[25.0, 0.0, 0.7], [31.0, 5.0, 0.7]]]
    eps = np.array(eps)
    radii = np.full(len(eps), 0.005)
    omegas = [2.0 * math.pi * f for f in (50.0, 250.0, 1000.0)]
    gc._carson_p_q_cached.cache_clear()
    multi = build_carson_correction_matrices(
        eps, radii, omegas=omegas, sigma_earth=0.02
    )
    info = gc._carson_p_q_cached.cache_info()
    # identical (a, theta) are evaluated once: repeated street spacings
    assert info.hits > info.misses
    for k, om in enumerate(omegas):
        single = build_carson_correction_matrix(eps, radii, omega=om, sigma_earth=0.02)
        assert np.array_equal(multi[k], single)


@pytest.mark.finding("10.63")
def test_cached_values_equal_uncached_values() -> None:
    from groundfield.coupling import carson as gc

    uncached = gc._carson_p_q_cached.__wrapped__
    for a in (0.1, 0.8, 3.0, 9.0, 40.0):
        for theta in (0.0, 0.6, 1.45):
            assert carson_p_q(a, theta) == uncached(a, theta)
