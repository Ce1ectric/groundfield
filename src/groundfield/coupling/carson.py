"""Carson 1926 correction for the earth-return path.

This module implements the earth-return correction described in
ADR-0005: the finite-conductivity contribution that Carson 1926
derived for a homogeneous, semi-infinite, conductive half-space. It is
defined against the **anti-parallel** (perfect-electric-conductor)
image of the Neumann inductance matrix
(``build_inductance_matrix(image="antiparallel")`` in
:mod:`groundfield.coupling.inductance`): the complete per-metre series
impedance of a wire at height $h$ is
$j\\omega(\\mu_0/2\\pi)\\ln(2h/\\mathrm{GMR}) + \\Delta Z_\\text{Carson}$.
Up to 0.15.0 the solver added it on top of the additive
("perfect-mirror") image instead, which double-counts the image
(review pass 10, finding 10.20 / F32).

Mathematical background
-----------------------
Carson 1926 (Bell Syst. Tech. J. 5(4)) writes the earth-return
correction to the per-unit-length series impedance of a long
straight wire above a homogeneous earth as

$$
\\Delta Z_\\text{Carson}(\\omega) \\;=\\; \\frac{\\omega\\,\\mu_0}{\\pi}\\,
\\bigl[P(a, \\theta) \\,+\\, j\\,Q(a, \\theta)\\bigr],
$$

with the dimensionless Carson parameter

$$
a \\;=\\; D\\,\\sqrt{\\omega\\,\\mu_0\\,\\sigma_\\text{earth}}
\\;=\\; \\frac{D\\sqrt{2}}{\\delta(\\omega)},
\\qquad
\\delta(\\omega) \\;=\\; \\sqrt{2 \\,/\\, (\\omega\\mu_0\\sigma_\\text{earth})}
\\;[\\text{skin depth in soil}],
$$

where $D = 2h_i$ for the self-impedance correction
($\\theta = 0$) and
$D = \\sqrt{(h_i + h_j)^2 + d_{ij}^2}$,
$\\theta = \\arctan(d_{ij} / (h_i + h_j))$ for the mutual-impedance
correction between two parallel wires at heights $h_i, h_j$ with
horizontal separation $d_{ij}$.

The functions $P, Q$ are the real and imaginary parts of Carson's
infinite integral $J(p, q)$ (Carson eq. 29, with $p = a\\cos\\theta$,
$q = a\\sin\\theta$):

$$
J(p, q) \\;=\\; \\int_0^{\\infty}\\!\\bigl(\\sqrt{\\mu^2 + j}-\\mu\\bigr)\\,
e^{-p\\mu}\\cos(q\\mu)\\,d\\mu
\\;=\\; P(a,\\theta) + j\\,Q(a,\\theta).
$$

Three evaluation regimes
------------------------
For $J(p, q)$ Carson (1926, pp. 546–548) gives a convergent series
(eqs. 32/33), a short form of it for $a \\le 1/4$ (eqs. 34/35) and an
asymptotic form for $a > 5$ (eqs. 36/37). This module uses the full
series, the asymptotic form and a quadrature in between:

1. **Small $a$** ($a \\le 0.25$) — Carson's convergent series
   (eqs. 32/33), summed to order $a^{12}$ with the exact constants
   $c_2 = 5/4 + \\ln 2 - \\gamma_E$ and
   $Q_0 = \\tfrac12(\\tfrac12 - \\gamma_E)$. Closed form, only
   $\\sin / \\cos / \\ln$.
2. **Intermediate $a$** ($0.25 < a \\le 15$) — direct
   **numerical quadrature** of Carson's $J(p, q)$: a composite,
   geometrically graded Gauss–Legendre rule along two rays in the
   complex plane, on which the integrand falls quickly
   (:func:`_p_q_quadrature`). The series converges
   there as well, but the order it needs grows with $a$ (at $a = 5$
   order 12 is $3\\cdot 10^{-3}$ off, order 40 at round-off).
3. **Large $a$** ($a > 15$) — the asymptotic expansion in inverse
   powers of $a$ (Carson eqs. 36/37), for $\\theta \\le 1.4$ rad; steeper
   angles stay on the quadrature. Carson prints the terms up to
   $a^{-5}$. The $a^{-7}$ term and the switch at $a = 15$ instead of 5
   are choices of this module.

Accuracy against mpmath (absolute): the series is accurate to round-off
for $a \\le 0.25$, the asymptote to $10^{-7}$ for $a > 15$, the quadrature
to $10^{-14}$ at every angle. Both regime boundaries are continuous to
$10^{-7}$ or better.

Up to 2026.12.0 QUADPACK's Fourier integrator evaluated the integral at
every angle but 0. It gave $P = 0$, and mostly $Q = 0$ as well, for two
wires whose horizontal distance is not zero but below about $10^{-3}$ of
the sum of their heights: almost above each other, or side by side a few
centimetres apart (:func:`_p_q_quadrature`).

Until the calendar release 2026.11 the small-$a$ regime used Carson's
short form (eqs. 34/35: no $a^2$ term
$-(\\pi/64)\\,a^2\\cos 2\\theta$ of $Q$, constant rounded to
$-0.0386$, $P$ and $Q$ off by up to
$2.4\\cdot 10^{-4}$ and $3.0\\cdot 10^{-3}$ at $a = 0.25$) and the
$\\theta = 0$ quadrature used 64 nodes on $[0, 30/p]$ ($6\\cdot 10^{-6}$
off at $a = 0.25$): the boundary at $a = 0.25$ jumped by up to
$2.9\\cdot 10^{-3}$ in $Q$ (findings 10.46, 10.20).

Implementation notes
--------------------
- All formulas use **SI units throughout**. Carson's CGS
  pre-factor $4\\omega$ becomes $\\omega\\mu_0 / \\pi$ in SI.
- $\\sigma_\\text{earth}$ is an explicit argument; the caller is
  responsible for selecting the right resistivity (homogeneous
  $1/\\rho$, or upper-layer $1/\\rho_1$ with a warning).
- $\\omega = 0$ or $\\sigma = 0$ short-circuit to ``0+0j``: the
  prefactor $\\omega\\mu_0/\\pi$ vanishes, so the (logarithmically
  diverging) $Q$-asymptote is harmless.
- The complex-depth Deri/Semlyen approximation is provided as an
  internal sanity check (:func:`deri_semlyen_correction`); it returns
  the whole external impedance (image term plus correction) and is not
  the production code path.
- A wire above the surface parallel to a wire below it is not a Carson
  pair (both wires overhead) nor a buried pair: its mutual impedance is
  the field transmitted into the soil,
  :func:`carson_mixed_mutual_correction` (Carson's $J$ plus a bounded
  remainder for the buried wire's attenuation; audit round 2 of the
  calendar release, A2C-1).

References
----------
- Carson, J. R. (1926). Wave propagation in overhead wires with
  ground return. *Bell Syst. Tech. J.* **5**(4), 539–554.
- Deri, A.; Tevan, G.; Semlyen, A.; Castanheira, A. (1981). The
  complex ground return plane: a simplified model for homogeneous and
  multi-layer earth return. *IEEE Trans. PAS* **100**(8), 3686–3693.
- Dommel, H. W. (1986). *EMTP Theory Book*. Bonneville Power
  Administration, Portland (coefficients of the series).
- Watson, N., & Arrillaga, J. (2018). *Power Systems Electromagnetic
  Transients Simulation*, 2nd ed., IET, sec. 6.4 (complex depth).
"""

from __future__ import annotations

import cmath
import math
from functools import lru_cache

import numpy as np

__all__ = [
    "MU_0",
    "carson_p_q",
    "carson_self_correction",
    "carson_mutual_correction",
    "carson_mixed_mutual_correction",
    "deri_semlyen_correction",
    "skin_depth",
    "carson_parameter",
]

MU_0 = 4.0e-7 * math.pi
"""Vacuum permeability μ0 = 4π · 10⁻⁷ H/m (the conventional value).

The CODATA 2018 value differs by 5.5 · 10⁻¹⁰ relative.
"""

# Euler's constant γ_E.
_EULER_GAMMA = 0.5772156649015329
# Carson eq. 35 constant of Q. Carson 1926 prints it as "-0.0386"; the
# exact closed form is (1/2)·(1/2 − γ_E) = −0.0386078... (review pass
# 10, finding 10.46).
_Q_OFFSET_SMALL_A = 0.5 * (0.5 - _EULER_GAMMA)
# c_2 = 5/4 + ln 2 − γ_E = 1.3659315...: c_2 − ln a is the bracket
# 0.6728 + ln(2/a) of Carson's eq. 34 with the exact 5/4 − γ_E = 0.672784...
# (earlier releases used the rounded 0.6728).
_C2_SMALL_A = 1.25 + math.log(2.0) - _EULER_GAMMA
# Highest power of a summed in the small-a series: order 12 is at
# round-off for every a <= 0.25 and theta (order 8 leaves 3e-13, order
# 10 2e-16 at a = 0.25; measured against a composite Gauss–Legendre
# rule and mpmath).
_SMALL_A_ORDER = 12


def _small_a_coefficients(order: int) -> tuple[dict, dict, dict]:
    """Series coefficients $b_i$, $c_i$, $d_i$ up to ``order``.

    The coefficients of Carson's eqs. 32/33 in the notation of the EMTP
    Theory Book: $b_1 = \\sqrt2/6$, $b_2 = 1/16$,
    $|b_i| = |b_{i-2}|/(i(i+2))$ with the sign of $b_i$ equal to
    $+1$ for $i = 1..4$, $-1$ for $i = 5..8$, $+1$ for $i = 9..12$,
    and so on; $c_2$ as above, $c_i = c_{i-2} + 1/i + 1/(i+2)$;
    $d_i = (\\pi/4)\\,b_i$.
    Reading the sign as a factor of the recursion instead
    ($b_i = b_{i-2}\\,s_i/(i(i+2))$) flips $b_7$, $b_8$, ... and is
    $10^{-9}$ off at $a = 0.25$ (review pass 10, evidence e03).
    """
    b = {1: math.sqrt(2.0) / 6.0, 2: 1.0 / 16.0}
    for i in range(3, order + 1):
        sign = 1.0 if ((i - 1) // 4) % 2 == 0 else -1.0
        b[i] = sign * abs(b[i - 2]) / (i * (i + 2))
    c = {2: _C2_SMALL_A}
    for i in range(4, order + 1, 2):
        c[i] = c[i - 2] + 1.0 / i + 1.0 / (i + 2)
    d = {i: 0.25 * math.pi * bi for i, bi in b.items()}
    return b, c, d


_B_SMALL_A, _C_SMALL_A, _D_SMALL_A = _small_a_coefficients(_SMALL_A_ORDER)

# Regime boundaries. Carson (1926, p. 547) gives the asymptote for
# a > 5; with the asymptote truncated after a^-7 that leaves jumps of up
# to 1.6e-3 at a = 5 (review pass 10, finding 10.46). The quadrature is
# at round-off there, so the asymptote is only used where its truncation
# error is below 1e-7 over theta <= _ASYMPTOTE_THETA_MAX (measured against
# mpmath: 8.4e-8 at a = 15, 1.1e-5 at a = 10). The limit 15 is stricter
# than Carson's.
_REGIME_SMALL_MAX = 0.25
_REGIME_LARGE_MIN = 15.0
# Above this angle the asymptotic expansion is less accurate (at 90° up to
# 4e-7 off at a = 15 and 3.4e-3 at Carson's a = 5); the quadrature takes
# over there (audit 2026-07-08, WP-B2).
_ASYMPTOTE_THETA_MAX = 1.4  # rad, ~80.2°

# Gauss–Legendre nodes of the composite rule of the intermediate regime:
# 32 nodes per panel (_graded_rule).
_GL_NODES_32, _GL_WEIGHTS_32 = np.polynomial.legendre.leggauss(32)


def _graded_rule(mu_max: float, first: float) -> tuple[np.ndarray, np.ndarray]:
    """Composite Gauss–Legendre nodes and weights on $[0, \\mu_\\max]$.

    The first panel ends at ``first``; every further one doubles the length
    covered, until ``mu_max`` is reached. 32 nodes each.
    """
    edges = [0.0, first]
    while edges[-1] < mu_max:
        edges.append(2.0 * edges[-1])
    lo = np.asarray(edges[:-1])[:, None]
    half = 0.5 * (np.asarray(edges[1:])[:, None] - lo)
    mu = (lo + half * (_GL_NODES_32[None, :] + 1.0)).ravel()
    w = (half * _GL_WEIGHTS_32[None, :]).ravel()
    return mu, w


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------


def skin_depth(omega: float, sigma_earth: float) -> float:
    """Electromagnetic skin depth in soil.

    Returns $\\delta = \\sqrt{2 / (\\omega \\mu_0 \\sigma)}$ in
    metres. Diverges at $\\omega = 0$ (purely conductive earth-
    return path); the caller must handle that case by skipping the
    Carson correction altogether.

    Parameters
    ----------
    omega
        Angular frequency $\\omega = 2\\pi f$ in rad/s.
    sigma_earth
        Earth conductivity $\\sigma$ in S/m.

    Returns
    -------
    delta : float
        Skin depth in metres. ``+inf`` when ``omega`` or
        ``sigma_earth`` is zero.
    """
    if omega <= 0.0 or sigma_earth <= 0.0:
        return math.inf
    return math.sqrt(2.0 / (omega * MU_0 * sigma_earth))


def carson_parameter(distance: float, omega: float, sigma_earth: float) -> float:
    """Dimensionless Carson parameter $a = D \\sqrt{\\omega\\mu_0\\sigma}$.

    Parameters
    ----------
    distance
        Geometric distance $D$ in metres
        ($2h$ for self-impedance, $\\sqrt{(h_i+h_j)^2 + d^2}$
        for mutual).
    omega
        Angular frequency in rad/s.
    sigma_earth
        Earth conductivity in S/m.

    Returns
    -------
    a : float
        Dimensionless Carson parameter $a$ (0 for a non-positive
        ``omega`` or ``sigma_earth``).

    Raises
    ------
    ValueError
        If ``distance`` is negative.
    """
    if distance < 0.0:
        raise ValueError("distance must be non-negative")
    if omega <= 0.0 or sigma_earth <= 0.0:
        return 0.0
    return distance * math.sqrt(omega * MU_0 * sigma_earth)


# ---------------------------------------------------------------------
# Three-regime evaluation of P(a, theta), Q(a, theta)
# ---------------------------------------------------------------------


def _p_q_small(a: float, theta: float) -> tuple[float, float]:
    """Carson eqs. 32/33, the convergent series, used for small $a$.

    $$
    P = \\frac{\\pi}{8} - b_1 a\\cos\\theta
        + b_2\\bigl[(c_2 - \\ln a)\\,a^2\\cos 2\\theta
        + \\theta\\,a^2\\sin 2\\theta\\bigr] + b_3 a^3\\cos 3\\theta
        - d_4 a^4\\cos 4\\theta - \\dots,
    $$
    $$
    Q = Q_0 + \\tfrac12\\ln\\frac{2}{a} + b_1 a\\cos\\theta
        - d_2 a^2\\cos 2\\theta + b_3 a^3\\cos 3\\theta
        - b_4\\bigl[(c_4 - \\ln a)\\,a^4\\cos 4\\theta
        + \\theta\\,a^4\\sin 4\\theta\\bigr] + \\dots,
    $$

    the pattern repeating with period four in the power $i$ of $a$
    (coefficients: :func:`_small_a_coefficients`), summed to
    $a^{12}$. Accurate to round-off for $a \\le 0.25$ (review pass 10,
    finding 10.46). Carson's short form for $a \\le 1/4$, eqs. 34/35 (no
    $a^2$ term of $Q$, constants rounded), which earlier releases used,
    is off by up to $2.4\\cdot 10^{-4}$ in $P$ and $3.0\\cdot 10^{-3}$ in
    $Q$ at $a = 0.25$.
    """
    if a == 0.0:
        return math.pi / 8.0, math.inf
    b, c, d = _B_SMALL_A, _C_SMALL_A, _D_SMALL_A
    log_a = math.log(a)
    P = math.pi / 8.0
    Q = _Q_OFFSET_SMALL_A + 0.5 * math.log(2.0 / a)
    a_i = 1.0
    for i in range(1, _SMALL_A_ORDER + 1):
        a_i *= a
        cos_i = math.cos(i * theta)
        kind = i % 4
        if kind == 1:
            P -= b[i] * a_i * cos_i
            Q += b[i] * a_i * cos_i
        elif kind == 3:
            P += b[i] * a_i * cos_i
            Q += b[i] * a_i * cos_i
        elif kind == 2:
            P += b[i] * (
                (c[i] - log_a) * a_i * cos_i + theta * a_i * math.sin(i * theta)
            )
            Q -= d[i] * a_i * cos_i
        else:
            P -= d[i] * a_i * cos_i
            Q -= b[i] * (
                (c[i] - log_a) * a_i * cos_i + theta * a_i * math.sin(i * theta)
            )
    return P, Q


def _ray_integral(z: complex, turn: float) -> complex:
    """$F(z) = \\int_0^\\infty (\\sqrt{\\mu^2 + j} - \\mu)\\,e^{-z\\mu}\\,d\\mu$.

    The integral runs along the ray $\\mu = t\\,e^{-j\\varphi}$ with
    $\\varphi$ = ``turn`` instead of the real axis. That changes nothing as
    long as the integrand is analytic between the two, i.e. as long as the
    ray does not reach the branch point $e^{-j\\pi/4}$ of the root. Composite
    32-point Gauss–Legendre on panels that double in width, up to
    $|e^{-z\\mu}| = e^{-40}$.
    """
    ray = cmath.exp(-1j * turn)
    rate = z * ray
    t, w = _graded_rule(40.0 / rate.real, min(0.5, 2.0 / abs(z)))
    mu = t * ray
    # sqrt(mu^2 + j) - mu without cancellation; numpy gives the principal
    # branch, which is the right one on both rays of _p_q_quadrature.
    f = 1j / (np.sqrt(mu * mu + 1j) + mu) * np.exp(-rate * t)
    return complex(np.sum(w * f)) * ray


def _p_q_quadrature(a: float, theta: float) -> tuple[float, float]:
    """Direct numerical evaluation of Carson's $J(p, q)$.

    Computes $P + jQ = J(p, q) = \\int_0^\\infty (\\sqrt{\\mu^2 + j}
    - \\mu)\\, e^{-p\\mu}\\, \\cos(q\\mu)\\, d\\mu$ with
    $p = a\\cos\\theta$, $q = a\\sin\\theta$.

    Used for the intermediate regime $0.25 < a \\le 15$ and, at angles
    $\\theta > 1.4$ rad, for every larger $a$ (see :func:`carson_p_q`).

    With $z = p + jq = a\\,e^{j\\theta}$ the cosine splits the integral
    into two without one,

    $$
    J \\;=\\; \\tfrac12\\,\\bigl[F(z) + F(\\bar z)\\bigr],
    \\qquad
    F(z) = \\int_0^\\infty (\\sqrt{\\mu^2 + j} - \\mu)\\,
    e^{-z\\mu}\\, d\\mu ,
    $$

    and each is taken along a ray in the complex plane
    (:func:`_ray_integral`):

    - $F(\\bar z)$ along $\\mu = t\\,e^{j\\theta}$, where
      $e^{-\\bar z\\mu} = e^{-at}$ does not oscillate at all;
    - $F(z)$ along $\\mu = t\\,e^{-j\\min(\\theta, 30°)}$. Turning
      further would come close to the branch point of the root at
      $-45°$. The exponential still decays with at least $e^{-at/2}$.

    About ten panels of 32 nodes then give both parts within
    $10^{-14}$ of the closed form of the integral in Struve and Neumann
    functions, for every angle from 0 to 90° and every $a > 0.25$.

    Up to 2026.12.0 QUADPACK's Fourier integrator evaluated the integral
    for $q > 0$. Its nodes missed the integrand for $a \\le 15$ and angles
    from about $10^{-9}$ rad to $1.1\\cdot 10^{-3}$ rad (smallest $a$) or
    $0.7\\cdot 10^{-3}$ rad (largest $a$): it returned $P = 0$ there, and
    below $6.3\\cdot 10^{-4}$ rad $Q = 0$ as well. At rare single points it
    was up to $3\\cdot 10^{-5}$ off.

    Parameters
    ----------
    a : float
        Carson parameter, $a > 0$.
    theta : float
        Angle $\\theta \\in [0, \\pi/2]$ in radians.

    Returns
    -------
    P, Q : tuple[float, float]
        Real and imaginary parts of $J(p, q)$.
    """
    z = complex(a * math.cos(theta), a * math.sin(theta))
    total = 0.5 * (
        _ray_integral(z, min(theta, math.pi / 6.0))
        + _ray_integral(z.conjugate(), -theta)
    )
    return total.real, total.imag


def _p_q_large(a: float, theta: float) -> tuple[float, float]:
    """Carson eqs. 36/37, asymptotic expansion (used for $a > 15$).

    Carson gives the expansion for $a > 5$ and prints the terms up to
    $1/a^5$; the last term here, $1/a^7$, is an extension of this
    module. Measured against mpmath for $\\theta \\le 1.4$ rad (review
    pass 10): worst absolute error $1.6\\cdot 10^{-3}$ at $a = 5$,
    $1.1\\cdot 10^{-5}$ at $a = 10$, $8.4\\cdot 10^{-8}$ at $a = 15$
    (without the $1/a^7$ term $1.3\\cdot 10^{-3}$, $1.4\\cdot 10^{-5}$
    and $2.1\\cdot 10^{-7}$).
    """
    inv_a = 1.0 / a
    inv_a2 = inv_a * inv_a
    inv_a3 = inv_a * inv_a2
    inv_a5 = inv_a3 * inv_a2
    inv_a7 = inv_a5 * inv_a2
    sqrt2_inv = 1.0 / math.sqrt(2.0)
    cos_t = math.cos(theta)
    cos_2t = math.cos(2.0 * theta)
    cos_3t = math.cos(3.0 * theta)
    cos_5t = math.cos(5.0 * theta)
    cos_7t = math.cos(7.0 * theta)
    P = (
        sqrt2_inv * cos_t * inv_a
        - cos_2t * inv_a2
        + sqrt2_inv * cos_3t * inv_a3
        + 3.0 * sqrt2_inv * cos_5t * inv_a5
        - 45.0 * sqrt2_inv * cos_7t * inv_a7
    )
    # The a^-7 term of Q, which Carson does not print, is +45 (review pass
    # 10, finding 10.46; it was -45, which made the regime boundary jump
    # by 4.5e-4 at a = 5): the Laplace-transform expansion of
    # sqrt(mu^2 + j) - mu gives
    # Q ~ (cos t)/(sqrt2 a) - (cos 3t)/(sqrt2 a^3)
    #     + 3 (cos 5t)/(sqrt2 a^5) + 45 (cos 7t)/(sqrt2 a^7).
    Q = (
        sqrt2_inv * cos_t * inv_a
        - sqrt2_inv * cos_3t * inv_a3
        + 3.0 * sqrt2_inv * cos_5t * inv_a5
        + 45.0 * sqrt2_inv * cos_7t * inv_a7
    )
    return P, Q


def carson_p_q(a: float, theta: float) -> tuple[float, float]:
    """Evaluate Carson's $P(a, \\theta)$, $Q(a, \\theta)$.

    Dispatches to the appropriate regime based on the magnitude of
    $a$:

    - $a \\le 0.25$: Carson's convergent series (eqs. 32/33) to
      order $a^{12}$.
    - $0.25 < a \\le 15$: direct numerical quadrature of Carson's
      $J(p, q)$ along two rays in the complex plane.
    - $a > 15$: asymptotic expansion (Carson eqs. 36/37 up to
      $a^{-5}$ plus an own $a^{-7}$ term), except for
      $\\theta > 1.4$ rad where the expansion degrades and the
      quadrature path is used instead.

    The small-$a$ boundary is continuous to round-off and the large-$a$
    boundary to $10^{-7}$. Results are memoised on ``(a, theta)``.

    Parameters
    ----------
    a : float
        Dimensionless Carson parameter $a = D \\sqrt{\\omega
        \\mu_0 \\sigma_\\text{earth}}$. Must be $\\ge 0$.
    theta : float
        Angle of the image-distance vector to the vertical, in
        radians. $\\theta = 0$ for the self-impedance correction,
        $\\theta = \\arctan(d/(h_i+h_j))$ for the mutual. $P$ and $Q$ are
        even in $\\theta$, so the sign does not matter.

    Returns
    -------
    P, Q : tuple[float, float]
        Real and imaginary parts of Carson's integral $J$.

    Raises
    ------
    ValueError
        If ``a`` is negative, or ``theta`` beyond 90°, where the integral
        does not exist.
    """
    if a < 0.0:
        raise ValueError(f"Carson parameter a must be non-negative, got {a}")
    theta = abs(float(theta))
    if theta > 0.5 * math.pi:
        raise ValueError(
            f"Carson's integral exists for angles up to 90° only, got {theta} rad"
        )
    return _carson_p_q_cached(float(a), theta)


@lru_cache(maxsize=1 << 16)
def _carson_p_q_cached(a: float, theta: float) -> tuple[float, float]:
    """Regime dispatch of :func:`carson_p_q`, memoised on ``(a, theta)``.

    The assembled correction matrices evaluate the same ``(a, theta)``
    many times (equal heights and repeated axis separations in
    street-routed networks, and the self term of every segment; review
    pass 10, finding 10.63). The cache returns the
    identical floats, so results are bit-for-bit unchanged.
    """
    if a == 0.0:
        return math.pi / 8.0, math.inf
    if a <= _REGIME_SMALL_MAX:
        return _p_q_small(a, theta)
    if a <= _REGIME_LARGE_MIN or theta > _ASYMPTOTE_THETA_MAX:
        return _p_q_quadrature(a, theta)
    return _p_q_large(a, theta)


# ---------------------------------------------------------------------
# Self- and mutual-impedance corrections (per unit length)
# ---------------------------------------------------------------------


def carson_self_correction(
    omega: float,
    height: float,
    sigma_earth: float,
) -> complex:
    """Carson earth-return correction for a single horizontal wire.

    Evaluates the per-unit-length impedance correction

    $$
    \\Delta Z_\\text{self}(\\omega) \\;=\\; \\frac{\\omega \\mu_0}{\\pi}
    \\bigl[P(a_s, 0) + j Q(a_s, 0)\\bigr],
    $$

    with $a_s = 2h\\sqrt{\\omega\\mu_0\\sigma_\\text{earth}}$ and
    $\\theta = 0$ (Carson eq. 30, ADR-0005).

    Parameters
    ----------
    omega
        Angular frequency $\\omega = 2\\pi f$ in rad/s.
    height
        Height of the wire above the earth surface in metres
        (positive; for a buried wire pass its depth $|z|$).
    sigma_earth
        Earth conductivity in S/m
        ($\\sigma = 1/\\rho$ for a homogeneous earth).

    Returns
    -------
    Z : complex
        Per-unit-length earth-return correction in $\\Omega/\\text{m}$.

    Raises
    ------
    ValueError
        If ``height`` is non-positive.
    """
    if height <= 0.0:
        raise ValueError("height must be positive (use |z| of the wire)")
    if omega <= 0.0 or sigma_earth <= 0.0:
        return 0.0 + 0.0j
    a = carson_parameter(2.0 * height, omega, sigma_earth)
    P, Q = carson_p_q(a, 0.0)
    pref = omega * MU_0 / math.pi
    return complex(pref * P, pref * Q)


def carson_mutual_correction(
    omega: float,
    height_i: float,
    height_j: float,
    horizontal_distance: float,
    sigma_earth: float,
) -> complex:
    """Carson earth-return correction between two parallel horizontal wires.

    Evaluates the per-unit-length mutual-impedance correction

    $$
    \\Delta Z_\\text{mutual}(\\omega) \\;=\\; \\frac{\\omega\\mu_0}{\\pi}
    \\bigl[P(a_m, \\theta_m) \\,+\\, j Q(a_m, \\theta_m)\\bigr],
    $$

    with

    $$
    a_m \\;=\\; D_m \\sqrt{\\omega\\mu_0\\sigma_\\text{earth}}, \\quad
    D_m \\;=\\; \\sqrt{(h_i + h_j)^2 + d^2}, \\quad
    \\theta_m \\;=\\; \\arctan(d / (h_i + h_j)),
    $$

    after Carson eq. 31. The parallel-wire assumption is the same
    as for ADR-0004's Neumann fast path; for non-parallel segments
    the caller must split into projection components.

    Parameters
    ----------
    omega
        Angular frequency in rad/s.
    height_i, height_j
        Heights above earth surface in metres (both positive).
    horizontal_distance
        Horizontal separation $d$ between the two wires in metres.
    sigma_earth
        Earth conductivity in S/m.

    Returns
    -------
    Z : complex
        Per-unit-length mutual correction in $\\Omega/\\text{m}$.

    Raises
    ------
    ValueError
        If ``height_i`` or ``height_j`` is not positive, or if
        ``horizontal_distance`` is negative.
    """
    if height_i <= 0.0 or height_j <= 0.0:
        raise ValueError("heights must be positive")
    if horizontal_distance < 0.0:
        raise ValueError("horizontal_distance must be non-negative")
    if omega <= 0.0 or sigma_earth <= 0.0:
        return 0.0 + 0.0j
    h_sum = height_i + height_j
    D = math.hypot(h_sum, horizontal_distance)
    theta = math.atan2(horizontal_distance, h_sum)
    a = carson_parameter(D, omega, sigma_earth)
    P, Q = carson_p_q(a, theta)
    pref = omega * MU_0 / math.pi
    return complex(pref * P, pref * Q)


# ---------------------------------------------------------------------
# Overhead wire parallel to a buried wire (audit round 2, A2C-1)
# ---------------------------------------------------------------------

# Composite Gauss–Legendre rule of the overhead–buried remainder: 32
# nodes per panel, panels doubling from min(1/2, 2/p) and at most
# _MIXED_PANEL_PERIODS periods of cos(q mu) wide, up to mu = 40/p
# (e^{-40} ~ 4e-18), at most _MIXED_MAX_PANELS panels. Against mpmath
# (interval-wise summation), f = 50 Hz ... 5 kHz, rho = 10 ... 3000 Ohm m,
# h = 0.01 ... 10 m, d = 0.05 ... 10 m, x = 0 ... 1 km: <= 4e-15 of |J_m|
# up to 1 kHz, 1e-13 where J_m is small (x = 1 km at 5 kHz in 10 Ohm m:
# round-off of the oscillating sum); QUADPACK's Fourier integrator agrees
# likewise up to x = 3 km (where mpmath's quadosc is unreliable). With h + d
# of a few cm and less the rule stops at _MIXED_MAX_PANELS before mu = 40/p:
# up to 5e-11 of |J_m| at x = 1 km and 1 kHz in 10 Ohm m, 1e-12 up to 300 m.
_MIXED_PANEL_PERIODS = 4.0
_MIXED_MAX_PANELS = 4096


@lru_cache(maxsize=1 << 14)
def _mixed_remainder(p_h: float, p_d: float, q: float) -> tuple[float, float]:
    """$\\Delta J = J_m(p_h, p_d, q) - J(p_h + p_d, q)$ as ``(real, imag)``.

    With $s = \\sqrt{\\mu^2 + j}$ and $t = s - \\mu = j/(s + \\mu)$,

    $$
    \\Delta J \\;=\\; \\int_0^\\infty t\\,e^{-(p_h + p_d)\\mu}\\,
    \\bigl(e^{-p_d t} - 1\\bigr)\\cos(q\\mu)\\,d\\mu ,
    $$

    the difference between the buried wire's attenuation
    $e^{-p_d s}$ and the overhead form $e^{-p_d\\mu}$ that Carson's
    $J$ would use for it. The integrand is bounded and decays like
    $p_d e^{-(p_h + p_d)\\mu}/(4\\mu^2)$, so a fixed composite
    Gauss–Legendre rule converges for every $q$.
    $e^{-p_d t} - 1$ is evaluated with ``expm1`` (no cancellation).
    """
    if p_d <= 0.0:
        return 0.0, 0.0
    p = p_h + p_d
    mu_max = 40.0 / p
    cap = 2.0 * math.pi * _MIXED_PANEL_PERIODS / q if q > 0.0 else math.inf
    edges = [0.0]
    width = min(0.5, 2.0 / p)
    while edges[-1] < mu_max and len(edges) <= _MIXED_MAX_PANELS:
        edges.append(min(edges[-1] + min(width, cap), mu_max))
        width *= 2.0
    e = np.asarray(edges)
    lo = e[:-1, None]
    half = 0.5 * (e[1:, None] - lo)
    mu = (lo + half * (_GL_NODES_32[None, :] + 1.0)).ravel()
    w = (half * _GL_WEIGHTS_32[None, :]).ravel()
    s = np.sqrt(mu * mu + 1j)
    t = 1j / (s + mu)
    f = t * np.exp(-p * mu) * np.expm1(-p_d * t)
    if q > 0.0:
        f = f * np.cos(q * mu)
    total = complex(np.sum(w * f))
    return total.real, total.imag


def carson_mixed_mutual_correction(
    omega: float,
    height: float,
    depth: float,
    horizontal_distance: float,
    sigma_earth: float,
) -> complex:
    """Mutual impedance of an overhead wire parallel to a buried wire.

    Per-unit-length mutual impedance of two long parallel horizontal
    wires on **opposite sides** of the soil surface — one at height
    $h$ above it, one at depth $d$ below it, horizontal separation
    $x$ — over a homogeneous earth (quasi-static, the regime of
    Carson's theory):

    $$
    Z_m(\\omega) \\;=\\; \\frac{j\\omega\\mu_0}{\\pi}\\int_0^\\infty
    \\frac{e^{-\\lambda h - u d}}{\\lambda + u}\\,\\cos(\\lambda x)\\,
    d\\lambda
    \\;=\\; \\frac{\\omega\\mu_0}{\\pi}\\,J_m(p_h, p_d, q),
    \\qquad u = \\sqrt{\\lambda^2 + j\\omega\\mu_0\\sigma},
    $$

    the field of the overhead wire transmitted into the soil, with
    Carson's variables $\\lambda = \\mu\\sqrt{\\omega\\mu_0\\sigma}$,
    $p_h = h\\sqrt{\\omega\\mu_0\\sigma}$,
    $p_d = d\\sqrt{\\omega\\mu_0\\sigma}$,
    $q = x\\sqrt{\\omega\\mu_0\\sigma}$ and

    $$
    J_m \\;=\\; \\int_0^\\infty \\bigl(\\sqrt{\\mu^2 + j} - \\mu\\bigr)\\,
    e^{-p_h\\mu - p_d\\sqrt{\\mu^2 + j}}\\cos(q\\mu)\\,d\\mu .
    $$

    For $d \\to 0$ this is Carson's $J$ of two overhead wires at
    heights $h$ and $0$; it is evaluated as Carson's
    $J(p_h + p_d, q)$ (:func:`carson_p_q`, every regime) plus the
    bounded remainder of the buried wire's attenuation
    (:func:`_mixed_remainder`). Measured remainder: $10^{-5}$ to
    $4\\cdot 10^{-1}$ of $J$ (shallow conductors at 50 Hz in resistive
    soil to deep ones at 5 kHz in 10 $\\Omega$m). The whole agrees with
    $J_m$ on two rays in the complex plane (see :func:`_p_q_quadrature`)
    within a relative $10^{-12}$ for x ≤ 300 m and $10^{-10}$ at 1 km
    (f ≤ 1 kHz, $\\rho \\ge 10\\,\\Omega$m, h and d from 1 mm to 10 m).

    **Image baseline.** Relative to the anti-parallel
    (perfect-electric-conductor) image of
    ``build_inductance_matrix(image="antiparallel")`` this is the
    whole coupling: a perfect conductor screens the soil, so the
    baseline of a pair on opposite sides of the surface is zero.
    Treating the buried wire as an overhead wire at height $d$
    (Carson's correction on the mirrored-endpoint image, as the solver
    did up to audit round 2 of the calendar release) gives 36 % too
    little mutual reactance for a lead 1 m above a PEN at 0.7 m depth
    at 1 kHz, 14 % at 1 m offset, 3 % for a lead 0.1 m above it.

    Parameters
    ----------
    omega
        Angular frequency in rad/s.
    height
        Height $h$ of the overhead wire above the surface in m
        (positive).
    depth
        Depth $d$ of the buried wire below the surface in m
        (positive).
    horizontal_distance
        Horizontal separation $x$ of the two wires in m.
    sigma_earth
        Earth conductivity in S/m.

    Returns
    -------
    Z : complex
        Per-unit-length mutual impedance in $\\Omega/\\text{m}$.

    Raises
    ------
    ValueError
        For a non-positive height or depth, or a negative distance.

    References
    ----------
    - Ametani, A.; Yoneda, T.; Baba, Y.; Nagaoka, N. (2009). An
      investigation of earth-return impedance between overhead and
      underground conductors and its approximation. *IEEE Trans.
      Electromagn. Compat.* **51**(3), 860–867,
      doi:10.1109/TEMC.2009.2019953.
    """
    if height <= 0.0 or depth <= 0.0:
        raise ValueError("height and depth must be positive")
    if horizontal_distance < 0.0:
        raise ValueError("horizontal_distance must be non-negative")
    if omega <= 0.0 or sigma_earth <= 0.0:
        return 0.0 + 0.0j
    base = carson_mutual_correction(
        omega, height, depth, horizontal_distance, sigma_earth
    )
    k = math.sqrt(omega * MU_0 * sigma_earth)
    re, im = _mixed_remainder(k * height, k * depth, k * horizontal_distance)
    pref = omega * MU_0 / math.pi
    return base + complex(pref * re, pref * im)


# ---------------------------------------------------------------------
# Deri/Semlyen complex-depth approximation (sanity check only)
# ---------------------------------------------------------------------


def deri_semlyen_correction(
    omega: float,
    height_i: float,
    height_j: float,
    horizontal_distance: float,
    sigma_earth: float,
) -> complex:
    """External impedance with earth return, complex-depth approximation.

    Closed-form expression of Deri, Tevan, Semlyen and Castanheira (1981)
    for the **whole** external impedance per unit length,

    $$
    Z'_\\text{Deri} \\;=\\; \\frac{j\\omega\\mu_0}{2\\pi}
    \\ln\\!\\Bigl(\\frac{D'}{D}\\Bigr),
    $$

    with $D = \\sqrt{(h_i - h_j)^2 + d^2}$ the direct distance,
    $D' = \\sqrt{(h_i + h_j + 2p)^2 + d^2}$ the distance to a
    complex-depth image, and the complex penetration depth

    $$
    p \\;=\\; 1 \\big/ \\sqrt{j\\omega\\mu_0\\sigma_\\text{earth}}.
    $$

    Watson and Arrillaga (2018), Eq. (6.67), print the same formula as the
    sum of image term and earth term.

    Despite the name of the function this is not a correction to be added
    to the image term. It contains that term and stands for the sum

    $$
    \\frac{j\\omega\\mu_0}{2\\pi}
    \\ln\\frac{D_\\text{image}}{D} + \\Delta Z_\\text{mutual},
    \\qquad D_\\text{image} = \\sqrt{(h_i + h_j)^2 + d^2},
    $$

    with $\\Delta Z_\\text{mutual}$ from :func:`carson_mutual_correction`.

    It is **not** the production code path. The test suite compares it
    with Carson's integral as an independent estimate. Without the image
    term its largest deviation from Carson's correction over all $a$ is
    2.5 % for $\\theta = 0$, 3.1 % for $\\theta = 60°$ and 13.3 % for two
    wires at the surface ($\\theta = 90°$, at $a = 3.5$). For small $a$ the
    difference is Carson's constant $-0.0386$ of $Q$, which the formula
    does not contain.

    Parameters
    ----------
    omega, height_i, height_j, horizontal_distance, sigma_earth
        Same meaning as in :func:`carson_mutual_correction`.

    Returns
    -------
    Z : complex
        External impedance per unit length in $\\Omega/\\text{m}$ (image
        term and earth-return correction together); 0 for a non-positive
        ``omega`` or ``sigma_earth``.

    Notes
    -----
    For the self impedance of one wire set ``height_i = height_j`` and
    pass the wire radius as ``horizontal_distance`` (with the geometric
    mean radius the result includes the internal inductance). A direct
    distance of zero is replaced by $10^{-9}$ m, so
    ``horizontal_distance = 0`` gives no usable self impedance.
    """
    if omega <= 0.0 or sigma_earth <= 0.0:
        return 0.0 + 0.0j
    p = 1.0 / np.sqrt(1j * omega * MU_0 * sigma_earth)
    D = math.hypot(height_i - height_j, horizontal_distance)
    if D == 0.0:
        D = 1e-9
    D_prime = np.sqrt((height_i + height_j + 2.0 * p) ** 2 + horizontal_distance**2)
    return complex(1j * omega * MU_0 / (2.0 * math.pi) * np.log(D_prime / D))
