r"""Earth-return line impedance of conductors buried in two-layer soil.

The per-unit-length **self** and **mutual** impedances of conductors
buried in a two-layer earth, as exact quasi-static spectral integrals.
Pollaczek (1926) treats the homogeneous earth. Tsiamitros et al. (2005)
give the two-layer integral for two conductors in the upper layer (Eq. 8)
and for one conductor in each layer (Eq. A.16). For two conductors in the
lower layer, which their article leaves out, the module solves the same
continuity conditions. It is the layered, buried-conductor companion to
:func:`groundfield.references.earth_return.carson_self_impedance`: that
function is the closed form with an equivalent depth in a homogeneous
earth, this module evaluates the spectral integral of a stratified earth
and reduces to Pollaczek's homogeneous form for ``rho_1 == rho_2``.

It is the analytic per-unit-length quantity that the assembled
Sommerfeld/Pollaczek stack (``earth_inductive_model="sommerfeld"``) does
**not** expose directly — the assembled stack builds a PEEC segment
inductance matrix, from which a single per-unit-length line impedance
cannot be read back without an ill-defined return-path assumption. This
integral form therefore both (a) serves callers that need a frequency-
and layer-dependent series impedance per unit length ``z'(f)`` (e.g. a
reduced nodal network of a distribution earthing system) and (b) gives
groundfield an independent per-unit-length reference against which the
assembled stack's earth-return reactance can be benchmarked.

Mathematical background
-----------------------
A line current at depth :math:`h` in a two-layer earth (layer 1 of
thickness :math:`h_1` and resistivity :math:`\rho_1` over a half-space
:math:`\rho_2`, air above) has the quasi-static vector potential

.. math::

    A(y, z) \propto K_0(\gamma_k R)
        + \int_0^\infty F(\lambda; z, h)\,\cos(\lambda y)\,d\lambda ,

with :math:`\gamma_k^2 = j\omega\mu_0/\rho_k` of the conductor's layer and
:math:`u_k = \sqrt{\lambda^2 + \gamma_k^2}`. The spectral amplitude
:math:`F` follows exactly from the continuity of :math:`A` and
:math:`\partial A/\partial z` at the soil surface and at the layer
interface. For conductors in layer 1 (Tsiamitros et al. 2005, Eq. 8),
with :math:`r_0 = (u_1-\lambda)/(u_1+\lambda)` and
:math:`K = (u_1-u_2)/(u_1+u_2)`,

.. math::

    F = \frac{r_0 e^{-u_1(h+h')} + K e^{-u_1(2h_1-h-h')}
              + r_0 K\bigl[e^{-u_1(2h_1-h+h')} + e^{-u_1(2h_1+h-h')}\bigr]}
             {u_1\,\bigl(1 - r_0 K e^{-2u_1 h_1}\bigr)} ,

and the per-unit-length self impedance is

.. math::

    Z'_\text{self} = j\,\frac{\omega\mu_0}{2\pi}\left[
        K_0(\gamma_1\,\mathrm{GMR}) + \int_0^\infty F(\lambda; h, h)\,d\lambda
    \right].

Conductors in layer 2 and pairs in different layers use the
corresponding generalised-reflection and transmission amplitudes (see
:func:`_two_layer_amplitude`). For :math:`\rho_1 = \rho_2` the form
reduces to the homogeneous Pollaczek integral
:math:`K_0(\gamma\,\mathrm{GMR}) - K_0(2\gamma h)
+ 2\int_0^\infty e^{-2hu}/(\lambda+u)\,d\lambda`.

Review pass 10 (finding 10.45) replaced two approximations of earlier
releases:

* the two-layer kernel used the *surface* wavenumber
  :math:`u_\text{eff}` of the layered earth (recursion of Sunde and Wait,
  :func:`layered_effective_wavenumber`) in the buried exponent,
  :math:`e^{-2h u_\text{eff}}/(\lambda + u_\text{eff})` — exact only for
  :math:`h \to 0` or :math:`\rho_1 = \rho_2`; it missed the lower-interface
  term :math:`K e^{-2u_1(h_1-h)}`: :math:`R'` −0.13…−0.5 % in band near
  an interface, −28.5 % at 1 MHz;
* the head term was the small-argument form :math:`\ln(2h/\mathrm{GMR})`
  of :math:`K_0(\gamma\,\mathrm{GMR}) - K_0(2\gamma h)`: :math:`R'`
  −0.15 % (1 m) and −0.99 % (3 m) at 30 Ω·m, 1 kHz — more than the
  documented "< 0.05 %".

Both are now exact at every frequency (quasi-static); the quadrature adds
an error of about 1e-13 of the bracket :math:`[\,\cdot\,]` in absolute terms
(see the Notes of :func:`pollaczek_mutual_impedance` for wires far apart).

Note the exponent: for a conductor **buried in the earth** the vertical
decay of the reflected field is governed by :math:`u_1`, not by
:math:`\lambda`. The Laplace kernel :math:`e^{-2h\lambda}` is Carson's
*air* kernel, valid only for a conductor above the interface; using it
below the interface under-counts :math:`R'` and inverts the sign of its
depth dependence (fixed in 0.15.0, pass-9 F09).

Internal-inductance convention. Like
:mod:`groundfield.references.earth_return`, this returns the
**earth-return** series impedance, external to the conductor, for the
geometric mean radius ``gmr``: pass ``gmr`` equal to the physical wire
radius :math:`a` for a pure external model, or
:math:`a\,e^{-1/4} = 0.7788\,a` to include the DC internal inductance
:math:`\mu_0/(8\pi)` of a solid round conductor — the convention of the
assembled inductive stack (``include_internal=True``, the default of
:func:`groundfield.coupling.inductance.thin_wire_self_inductance`).

Limiting cases (all covered by the regression tests):

* ``rho_1 == rho_2`` — homogeneous Pollaczek, which matches the closed
  form :func:`carson_self_impedance` to well under 1 % in the reactance
  across 50 Hz – 1 kHz; the earth-return resistance sits slightly
  **above** :math:`\omega\mu_0/8` (its limit at low frequency) and
  **rises** with burial depth and with frequency.
* ``h_1 → ∞`` — upper layer only; ``h_1 → 0`` (conductor in layer 2) —
  lower layer only.
* two-layer — the reactance lies between the values of the two
  homogeneous soils while the upper layer is thinner than about 0.65 of
  its skin depth, near the value of the lower layer when it is much
  thinner. With a thicker upper layer it overshoots the value of the
  upper soil by at most 6 % of the difference between the two values and
  then settles on it.

References
----------
- Pollaczek, F. (1926). Über das Feld einer unendlich langen
  wechselstromdurchflossenen Einfachleitung. *Elektr. Nachr.-Techn.*
  **3**, 339–359 (homogeneous earth). Not read in the original; the
  homogeneous form is compared with the two following works.
- Sunde, E. D. (1968). *Earth Conduction Effects in Transmission
  Systems*, Dover, Eq. (4.44), p. 113 (two wires at one depth in
  homogeneous earth). The remark below the equation that its last integral
  is Carson's holds only for wires shallow against the skin depth.
- De Conti, A., & de Lima, A. C. S. (2024). A closed-form approximation
  for Sunde's ground-return expression based on a Padé approximant.
  *IEEE Trans. Electromagn. Compat.* **66**(3), 993–1000 (Eqs. 1 and 2,
  the same for two depths).
- Wait, J. R. (1970). *Electromagnetic Waves in Stratified Media*,
  2nd ed., Pergamon, ch. II (reflection from horizontally stratified
  media).
- Tsiamitros, D. A. et al. (2005). Earth return path impedances of
  underground cables for the two-layer earth case.
  *IEEE Trans. Power Delivery* **20**(3), 2174–2181 (Eqs. 8 and A.16,
  with displacement currents, which this module leaves out).
"""

from __future__ import annotations

import cmath
import math

import numpy as np
from scipy.special import kv

from .earth_return import MU_0, _check_positive

__all__ = [
    "layered_effective_wavenumber",
    "pollaczek_self_impedance",
    "pollaczek_mutual_impedance",
    "loop_impedance_conductor_earth",
]


#: Quadrature of :func:`_spectral_integral`: Gauss nodes per panel, growth of
#: the panels, cosine periods per panel (16 nodes integrate two periods to
#: round-off), panels evaluated at once, and the size of the neglected tail.
#: The tail is absolute: the bracket of the impedance is of order 1 to 10 for a
#: self impedance and for close wires, and small for wires far apart.
_PANEL_NODES = 16
_PANEL_GROWTH = 1.5
_PANEL_PERIODS = 2.0
_PANEL_CHUNK = 1 << 14
_TAIL_TOL = 1e-13

#: Distance times the skin wavenumber of the more resistive layer from which
#: :func:`_end_point_integral` replaces the panels, and its Gauss nodes.
_END_POINT_DISTANCE = 64.0
_END_POINT_NODES = 60


def layered_effective_wavenumber(
    lam: float, rho_1: float, rho_2: float, h_1: float, omega: float
) -> complex:
    r"""Effective vertical wavenumber :math:`u_\text{eff}(\lambda)` of a two-layer earth.

    The surface term of the recursion of Sunde and Wait: the input
    wavenumber of the layered earth seen from the **surface** (it sets the
    surface reflection coefficient :math:`(u_\text{eff}-\lambda)/
    (u_\text{eff}+\lambda)` of an overhead conductor). It is not the
    exponent of a buried conductor's kernel — the self and mutual
    impedances of this module use the exact buried amplitude since review
    pass 10 (finding 10.45). Reduces to the homogeneous half-space value :math:`u_1` when
    ``rho_1 == rho_2``, to :math:`u_1` as ``h_1 → ∞`` and to :math:`u_2`
    as ``h_1 → 0``. Units: 1/m.

    Parameters
    ----------
    lam
        Spectral (Hankel) variable, 1/m.
    rho_1, rho_2
        Upper / lower layer resistivity in Ω·m.
    h_1
        Upper-layer thickness in m.
    omega
        Angular frequency in rad/s.

    Returns
    -------
    complex
        Effective wavenumber :math:`u_\text{eff}` in 1/m.
    """
    u1 = cmath.sqrt(lam * lam + 1j * omega * MU_0 / rho_1)
    if rho_1 == rho_2:
        return u1
    u2 = cmath.sqrt(lam * lam + 1j * omega * MU_0 / rho_2)
    t = cmath.tanh(u1 * h_1)
    return u1 * (u2 + u1 * t) / (u1 + u2 * t)


def _wavenumbers(
    lam: np.ndarray, rho_1: float, rho_2: float, omega: float
) -> tuple[np.ndarray, np.ndarray]:
    """``(u_1, u_2)`` at the spectral variable ``lam`` (1/m)."""
    u1 = np.sqrt(lam * lam + 1j * omega * MU_0 / rho_1)
    u2 = np.sqrt(lam * lam + 1j * omega * MU_0 / rho_2)
    return u1, u2


def _two_layer_amplitude(
    lam: np.ndarray,
    rho_1: float,
    rho_2: float,
    h_1: float,
    omega: float,
    depth_obs: float,
    depth_src: float,
) -> np.ndarray:
    r"""Exact spectral amplitude $F(\lambda)$ of a buried line current.

    Two-layer earth (layer 1 of thickness ``h_1`` over a half-space),
    air above, quasi-static ($e^{+j\omega t}$). A line current at depth
    $h'$ produces the primary field
    $K_0(\gamma R) = \int_0^\infty \cos(\lambda y)\,e^{-u|z-h'|}/u\,d\lambda$
    in its own layer; $F$ is the rest of the field at the observer depth
    $h$, from the continuity of $A$ and $\partial A/\partial z$ at both
    interfaces. With
    $r_0 = (u_1-\lambda)/(u_1+\lambda)$ (air) and
    $K = (u_1-u_2)/(u_1+u_2)$ (layer interface):

    * both in layer 1 (Tsiamitros et al. 2005, Eq. 8),
      $F = [r_0 e^{-u_1(h+h')} + K e^{-u_1(2d-h-h')}
      + r_0 K(e^{-u_1(2d-h+h')} + e^{-u_1(2d+h-h')})]
      / [u_1(1 - r_0 K e^{-2u_1 d})]$;
    * both in layer 2 (not in that article),
      $F = R_\uparrow e^{-u_2(h+h'-2d)}/u_2$ with the generalised upward
      reflection
      $R_\uparrow = (-K + r_0 e^{-2u_1 d})/(1 - K r_0 e^{-2u_1 d})$;
    * source in layer 1, observer in layer 2 (Eq. A.16; and, by
      reciprocity, the reverse),
      $F = 2[e^{-u_1(d-h')} + r_0 e^{-u_1(d+h')}]
      e^{-u_2(h-d)} / [(u_1+u_2)(1 - r_0 K e^{-2u_1 d})]
      - e^{-u_1|h-h'|}/u_1$ — the transmitted field less the direct term
      $K_0(\gamma_1 R)$ of the upper layer, which the callers add as for
      two conductors in one layer.

    For $\rho_1 = \rho_2$ every case collapses to the homogeneous
    $r_0 e^{-u(h+h')}/u$. For large $\lambda$ every case falls at least like
    $p^2/(2\lambda^3)$ with the larger skin wavenumber
    $p = \sqrt{\omega\mu_0/\rho}$, also without any exponential decay
    (conductors at the surface or at the layer interface).
    """
    u1, u2 = _wavenumbers(lam, rho_1, rho_2, omega)
    d = h_1
    r0 = (u1 - lam) / (u1 + lam)
    K = (u1 - u2) / (u1 + u2)
    E2 = np.exp(-2.0 * u1 * d)
    in1_obs = depth_obs < d
    in1_src = depth_src < d
    if in1_obs and in1_src:
        h, hp = depth_obs, depth_src
        num = (
            r0 * np.exp(-u1 * (h + hp))
            + K * np.exp(-u1 * (2.0 * d - h - hp))
            + r0
            * K
            * (np.exp(-u1 * (2.0 * d - h + hp)) + np.exp(-u1 * (2.0 * d + h - hp)))
        )
        return num / (u1 * (1.0 - r0 * K * E2))
    if not in1_obs and not in1_src:
        R_up = (-K + r0 * E2) / (1.0 - K * r0 * E2)
        return R_up * np.exp(-u2 * (depth_obs + depth_src - 2.0 * d)) / u2
    h1_pt, h2_pt = (depth_src, depth_obs) if in1_src else (depth_obs, depth_src)
    num = np.exp(-u1 * (d - h1_pt)) + r0 * np.exp(-u1 * (d + h1_pt))
    full = 2.0 * num * np.exp(-u2 * (h2_pt - d)) / ((u1 + u2) * (1.0 - r0 * K * E2))
    return full - np.exp(-u1 * (h2_pt - h1_pt)) / u1


def _end_point_integral(
    rho_1: float,
    rho_2: float,
    h_1: float,
    omega: float,
    depth_obs: float,
    depth_src: float,
    x: float,
) -> complex:
    r"""$\int_0^\infty F(\lambda)\cos(\lambda x)\,d\lambda$ for large ``x``.

    The two halves $e^{\pm j\lambda x}/2$ of the cosine are taken along
    $\lambda = \pm js$, where they decay:
    $\frac j2 \int_0^\infty [F(js) - F(-js)]\,e^{-sx}\,ds$. The branch points
    of $F$ in the right half-plane, $e^{-j\pi/4}\sqrt{\omega\mu_0/\rho_k}$, add
    terms of $e^{-px/\sqrt 2}$, below 3e-20 for
    $p_\text{min} x \ge$ :data:`_END_POINT_DISTANCE`.
    """
    reach = _END_POINT_DISTANCE / math.sqrt(2.0)
    nodes, weights = np.polynomial.legendre.leggauss(_END_POINT_NODES)
    t = 0.5 * reach * (nodes + 1.0)
    above, below = (
        _two_layer_amplitude(lam, rho_1, rho_2, h_1, omega, depth_obs, depth_src)
        for lam in (1j * t / x, -1j * t / x)
    )
    return complex(0.25j * reach / x * np.sum(weights * np.exp(-t) * (above - below)))


def _spectral_integral(
    rho_1: float,
    rho_2: float,
    h_1: float,
    omega: float,
    depth_obs: float,
    depth_src: float,
    x: float,
) -> complex:
    r"""$\int_0^\infty F(\lambda)\cos(\lambda x)\,d\lambda$ (composite Gauss rule).

    Panels grow geometrically by :data:`_PANEL_GROWTH` from a thousandth of
    the smallest physical wavenumber (skin, layer, depth), so that they
    resolve every transition of $F$, and are no wider than
    :data:`_PANEL_PERIODS` periods $2\pi/x$ of the cosine. The rule ends at
    the wavenumber $\Lambda$ beyond which the rest is below
    :data:`_TAIL_TOL`: from the exponential decay of $F$, or from
    $|F| \le p^2/(2\lambda^3)$, i.e. $p^2/(4\Lambda^2)$ and, with the
    oscillation, $p^2/(\Lambda^3 x)$. Far apart, :func:`_end_point_integral`
    takes over.

    Up to 2026.11.0 the integral was left to QUADPACK, whose Fourier rule on
    $[0, \infty)$ starts with panels of one period: at horizontal distances
    of 2 to 30 cm that is 20 to 300 1/m, and the skin range below 0.01 1/m
    was missed (14 of 112 cases off by 4 to 5.5 % or by 300 orders of
    magnitude, some without a warning).
    """
    p_max = math.sqrt(omega * MU_0 / min(rho_1, rho_2))
    p_min = math.sqrt(omega * MU_0 / max(rho_1, rho_2))
    if p_min * x >= _END_POINT_DISTANCE:
        return _end_point_integral(rho_1, rho_2, h_1, omega, depth_obs, depth_src, x)
    in1_obs, in1_src = depth_obs < h_1, depth_src < h_1
    if in1_obs and in1_src:
        decay = min(depth_obs + depth_src, 2.0 * h_1 - depth_obs - depth_src)
    elif not in1_obs and not in1_src:
        decay = depth_obs + depth_src - 2.0 * h_1
    else:
        decay = abs(depth_obs - depth_src)
    depth = max(depth_obs, depth_src, h_1)
    end = 0.5 * p_max / math.sqrt(_TAIL_TOL)
    if x > 0.0:
        end = min(end, (p_max * p_max / (_TAIL_TOL * x)) ** (1.0 / 3.0))
    end = max(end, 50.0 * p_max)
    if decay > 0.0:
        end = min(end, -math.log(1e-3 * _TAIL_TOL) / decay)
    start = 1e-3 * min(p_min, 1.0 / depth, end)
    n_geo = math.ceil(math.log(end / start) / math.log(_PANEL_GROWTH))
    edges = np.concatenate([[0.0], np.geomspace(start, end, n_geo + 1)])
    nodes, weights = np.polynomial.legendre.leggauss(_PANEL_NODES)
    total = 0.0j
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        n = max(1, math.ceil((hi - lo) * x / (_PANEL_PERIODS * 2.0 * math.pi)))
        half = 0.5 * (hi - lo) / n
        for k0 in range(0, n, _PANEL_CHUNK):
            centres = lo + (2.0 * np.arange(k0, min(k0 + _PANEL_CHUNK, n)) + 1.0) * half
            lam = centres[:, None] + half * nodes
            values = _two_layer_amplitude(
                lam, rho_1, rho_2, h_1, omega, depth_obs, depth_src
            )
            total += half * complex(np.sum((values * np.cos(lam * x)) @ weights))
    return complex(total)


def pollaczek_self_impedance(
    rho_1: float,
    rho_2: float,
    h_1: float,
    frequency: float,
    *,
    depth: float,
    gmr: float,
) -> complex:
    r"""Earth-return **self** impedance of a conductor in two-layer soil (Ω/m).

    Exact two-layer, buried-conductor series impedance
    :math:`Z' = R' + jX'` (quasi-static), earth-return only — no internal
    conductor resistance; the internal inductance is included only through
    ``gmr`` (see the module docstring). Reduces to Pollaczek's homogeneous
    form for ``rho_1 == rho_2``, whose reactance agrees with the closed
    form :func:`carson_self_impedance` within 0.2 % down to a depth of 1 m
    and within 0.6 % down to 3 m (30 to 3000 Ω·m, 50 Hz to 1 kHz).

    Parameters
    ----------
    rho_1, rho_2
        Upper / lower layer resistivity in Ω·m. Must be positive. Set
        equal for a homogeneous earth.
    h_1
        Upper-layer thickness in m. Must be positive (ignored when
        ``rho_1 == rho_2``).
    frequency
        Frequency in Hz. Must be positive.
    depth
        Burial depth of the conductor in m. Must be positive; a depth
        ``>= h_1`` places the conductor in the lower layer.
    gmr
        Geometric mean radius of the conductor in m: the physical wire
        radius for an external-inductance model, ``0.7788·a`` to include
        the internal inductance of a solid round conductor. Must be
        positive.

    Returns
    -------
    complex
        Earth-return series impedance :math:`R' + jX'` in Ω/m.
    """
    _check_positive(
        rho_1=rho_1,
        rho_2=rho_2,
        h_1=h_1,
        frequency=frequency,
        depth=depth,
        gmr=gmr,
    )
    omega = 2.0 * math.pi * frequency
    if rho_1 == rho_2:
        rho_2, h_1 = rho_1, max(h_1, 1e3 * depth)  # one layer: no interface term
    rho_k = rho_1 if depth < h_1 else rho_2
    gamma = cmath.sqrt(1j * omega * MU_0 / rho_k)
    head = complex(kv(0, gamma * gmr))
    integral = _spectral_integral(rho_1, rho_2, h_1, omega, depth, depth, 0.0)
    return 1j * omega * MU_0 / (2.0 * math.pi) * (head + integral)


def pollaczek_mutual_impedance(
    rho_1: float,
    rho_2: float,
    h_1: float,
    frequency: float,
    *,
    depth_i: float,
    depth_j: float,
    separation: float,
) -> complex:
    r"""Earth-return **mutual** impedance of two conductors in two-layer soil (Ω/m).

    The per-unit-length coupling impedance between two parallel buried
    conductors — each closing its current through the earth — over a
    two-layer earth, in the same exact spectral form as
    :func:`pollaczek_self_impedance`:

    .. math::

        Z'_\text{M} = j\,\frac{\omega\mu_0}{2\pi}\left[
            K_0(\gamma_k d)
            + \int_0^\infty F(\lambda; h_i, h_j)\cos(\lambda x)\,d\lambda
        \right],

    with the horizontal separation :math:`x`, the direct distance
    :math:`d = \sqrt{x^2 + (h_i - h_j)^2}`, :math:`\gamma_k` of the common
    layer and the exact two-layer amplitude :math:`F` (module docstring).
    For two conductors in different layers :math:`\gamma_k` is the one of the
    upper layer and :math:`F` the transmitted amplitude less that direct
    term. In the
    homogeneous case the bracket is
    :math:`K_0(\gamma d) - K_0(\gamma D) + 2\int_0^\infty
    e^{-(h_i+h_j)u}/(\lambda + u)\cos(\lambda x)\,d\lambda` with
    :math:`D = \sqrt{x^2 + (h_i + h_j)^2}`.

    This is the mutual (off-diagonal) counterpart of
    :func:`pollaczek_self_impedance`: the coupling that induces a voltage on
    a parallel earthing conductor / cable through the shared earth-return
    path — the term a self impedance alone omits. It carries **no
    internal-conductor term** (the two conductors are galvanically separate;
    the coupling is purely inductive through the soil), so with ideal
    (:math:`\approx 0\,\Omega`) earthing at both ends the coupling impedance
    of a parallel run of length :math:`\ell` is :math:`Z'_\text{M}\,\ell`.
    Together with two self impedances it forms the :math:`2\times2` loop
    impedance matrix of the coupled pair.

    Limiting behaviour (covered by the tests): for :math:`\rho_1 = \rho_2`
    it agrees with the closed form
    :func:`~groundfield.references.earth_return.carson_mutual_impedance`
    (reactance to well under 1 % at low frequency), its magnitude is below
    the self impedance and decays monotonically with the separation
    :math:`x`, and its two-layer reactance lies between the values of the
    two homogeneous soils while the upper layer is thin against its skin
    depth, near the value of the lower layer at low frequency.

    Parameters
    ----------
    rho_1, rho_2, h_1, frequency
        Two-layer earth resistivities (Ω·m), upper-layer thickness (m) and
        frequency (Hz), as in :func:`pollaczek_self_impedance`. Set
        ``rho_1 == rho_2`` for a homogeneous earth.
    depth_i, depth_j
        Burial depths of the two conductors in m. Must be positive.
    separation
        Horizontal centre-to-centre distance :math:`x` between the
        conductors in m. Must be non-negative; ``separation == 0`` is
        allowed only when ``depth_i != depth_j`` (one conductor directly
        above the other). Coincident conductors (``separation == 0`` and
        ``depth_i == depth_j``) are the self case — use
        :func:`pollaczek_self_impedance`.

    Returns
    -------
    complex
        Mutual series impedance :math:`R'_\text{M} + jX'_\text{M}` in Ω/m.

    Notes
    -----
    Earth-return coupling only: quasi-static, no displacement current. The
    vertical decay in the soil is governed by :math:`u_1`, not by Carson's
    air kernel :math:`e^{-(h_i+h_j)\lambda}`. As :math:`x \to \mathrm{GMR}`
    with :math:`depth_i = depth_j` it recovers
    :func:`pollaczek_self_impedance`.

    The accuracy is absolute, about 1e-13 in the bracket, while the bracket
    itself falls with the distance: 1000 over 1 Ω·m with :math:`h_1` = 1 m,
    both wires 1 m deep and 2.2 km apart, 100 kHz, has a bracket of 5e-7 and a
    relative error of 4e-8. The run time grows with the distance as well (0.7 s
    in this case), because the rule follows every period of the cosine. From
    :math:`x = 64 / \sqrt{\omega\mu_0/\rho}` on, with the more resistive
    layer, an integral of 60 nodes replaces it (1 ms).

    Raises
    ------
    ValueError
        If ``rho_1``, ``rho_2``, ``h_1``, ``frequency``, ``depth_i`` or
        ``depth_j`` is not positive and finite, if ``separation`` is
        negative, or if the two conductors coincide (``separation == 0``
        and ``depth_i == depth_j``).
    """
    _check_positive(
        rho_1=rho_1,
        rho_2=rho_2,
        h_1=h_1,
        frequency=frequency,
        depth_i=depth_i,
        depth_j=depth_j,
    )
    if separation < 0.0:
        raise ValueError(f"separation must be non-negative, got {separation}")
    omega = 2.0 * math.pi * frequency
    x = separation
    d = math.hypot(x, depth_i - depth_j)
    if d <= 0.0:
        raise ValueError(
            "coincident conductors (separation == 0 and depth_i == depth_j); "
            "use pollaczek_self_impedance for the self case"
        )
    if rho_1 == rho_2:
        rho_2, h_1 = rho_1, max(h_1, 1e3 * max(depth_i, depth_j))
    rho_k = rho_1 if min(depth_i, depth_j) < h_1 else rho_2
    head = complex(kv(0, cmath.sqrt(1j * omega * MU_0 / rho_k) * d))
    integral = _spectral_integral(rho_1, rho_2, h_1, omega, depth_i, depth_j, x)
    return 1j * omega * MU_0 / (2.0 * math.pi) * (head + integral)


def loop_impedance_conductor_earth(
    rho_1: float,
    rho_2: float,
    h_1: float,
    frequency: float,
    *,
    depth: float,
    gmr: float,
    r_internal: float,
) -> complex:
    r"""Conductor–earth loop impedance per unit length (Ω/m), ideal termination.

    The series impedance seen by a current that flows out along a buried
    earthing conductor — a cable PEN, a cable screen — and returns through
    the earth, with the earthing electrodes at both ends idealised as
    :math:`\approx 0\,\Omega`:

    .. math::

        z'_\text{loop}
        = \underbrace{R'_\text{internal}}_{\text{conductor}}
          + \underbrace{Z'_\text{earth-return}}_{\text{Pollaczek self}}
        = R'_\text{internal}
          + Z'_\text{self}(\rho_1, \rho_2, h_1, f;\, \text{depth}, \text{gmr}).

    This is the "go along the conductor, return through the soil" loop that
    governs earth-fault current sharing and the reach of an earthing system
    connected through cable PENs / screens — the quantity a bare
    earth-return impedance (:func:`pollaczek_self_impedance`) does not give
    on its own, because it omits the conductor's own series resistance.

    Convention. The earth-return term carries the external inductance and,
    **through** ``gmr``, the conductor's internal inductance: for a solid
    round conductor pass ``gmr = 0.7788·a = a·e^{-1/4}`` (``a`` the physical
    radius), which already includes the internal inductance
    :math:`\mu_0/(8\pi)`; for a thin tubular / wire screen pass ``gmr`` equal
    to the screen radius (negligible internal inductance). ``r_internal`` is
    the conductor's series resistance per unit length — its DC / IEC 60228
    value, or a skin-corrected AC value near the top of the band. With the
    ideal (:math:`\approx 0\,\Omega`) earthing at both ends the loop
    impedance of a line of length :math:`\ell` is simply
    :math:`z'_\text{loop}\,\ell`; a real earthing resistance :math:`R_E` at
    the terminations adds in series on top of that.

    Parameters
    ----------
    rho_1, rho_2, h_1, frequency
        Two-layer earth resistivities (Ω·m), upper-layer thickness (m) and
        frequency (Hz), exactly as in :func:`pollaczek_self_impedance`.
        Set ``rho_1 == rho_2`` for a homogeneous earth.
    depth
        Burial depth of the conductor in m. Must be positive.
    gmr
        Geometric mean radius in m — ``0.7788·a`` for a solid round
        conductor, the screen radius for a tubular / wire screen. Must be
        positive.
    r_internal
        Conductor series resistance per unit length in Ω/m. Must be
        non-negative.

    Returns
    -------
    complex
        Loop series impedance :math:`R'_\text{loop} + jX'_\text{loop}` in
        Ω/m. Multiply by the line length for the terminated loop impedance.

    Raises
    ------
    ValueError
        If ``rho_1``, ``rho_2``, ``h_1``, ``frequency``, ``depth`` or
        ``gmr`` is not positive and finite, or if ``r_internal`` is
        negative.

    Notes
    -----
    Earth-return path only: no mutual coupling to a parallel conductor, and
    no internal skin-effect model (pass a skin-corrected ``r_internal`` if
    that matters at the top of the band). A conductor–conductor loop (e.g.
    line–PEN at a fixed spacing) has its return-path reactance set by that
    spacing, not by the earth-return depth, and is much smaller — this
    function is specifically the conductor–*earth* loop.

    Examples
    --------
    >>> import math
    >>> a = math.sqrt(150e-6 / math.pi)          # 150 mm^2 solid-round radius
    >>> z = loop_impedance_conductor_earth(       # NAYY PEN, 100 Ohm.m, 50 Hz
    ...     100.0, 100.0, 10.0, 50.0,
    ...     depth=0.7, gmr=0.7788 * a, r_internal=0.206e-3)
    >>> round(z.real * 1e3, 3), round(z.imag * 1e3, 3)  # mOhm/m -> Ohm/km
    (0.255, 0.758)
    """
    _check_positive(
        rho_1=rho_1,
        rho_2=rho_2,
        h_1=h_1,
        frequency=frequency,
        depth=depth,
        gmr=gmr,
    )
    if r_internal < 0.0:
        raise ValueError(f"r_internal must be non-negative, got {r_internal}")
    z_earth = pollaczek_self_impedance(
        rho_1,
        rho_2,
        h_1,
        frequency,
        depth=depth,
        gmr=gmr,
    )
    return complex(r_internal, 0.0) + z_earth
