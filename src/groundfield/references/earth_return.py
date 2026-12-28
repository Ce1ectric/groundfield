r"""Earth-return line impedance in closed form (per unit length).

Closed-form series impedance of a conductor with **earth return**: the
first terms of Carson's series (Carson 1926, Eqs. 34 and 35), written
with an equivalent earth-return depth as in IEC 60909-3:2009, Equations
(34) to (36). It is the engineering-level (Ω/km) companion to the
dimensionless Carson integral tabulated in
:mod:`groundfield.references.carson`, and the reference against which the
assembled Sommerfeld/Pollaczek earth-return stack
(``earth_inductive_model="sommerfeld"``) is benchmarked in
``tests/test_earth_return_benchmark.py``.

Mathematical background
-----------------------
For a thin conductor of geometric mean radius :math:`\mathrm{GMR}` above
or below a homogeneous earth of resistivity :math:`\rho`, carrying a
current that returns through the earth, the series impedance per
unit length at angular frequency :math:`\omega = 2\pi f` is

.. math::

    Z'_\text{self} = \underbrace{\frac{\omega\mu_0}{8}}_{R'_\text{earth}}
        + j\,\frac{\omega\mu_0}{2\pi}\,\ln\!\frac{D_e}{\mathrm{GMR}},
    \qquad
    Z'_\text{mutual} = \frac{\omega\mu_0}{8}
        + j\,\frac{\omega\mu_0}{2\pi}\,\ln\!\frac{D_e}{d_{ij}},

where :math:`d_{ij}` is the conductor–conductor separation and

.. math::

    D_e = \frac{2\,e^{1/2 - \gamma}}{\sqrt{\omega\mu_0/\rho}}
        = 658.87\,\sqrt{\rho / f}\ \text{[m]}
        \qquad (\gamma = 0.5772\ldots)

is the **equivalent earth-return depth** — the depth of the
fictitious return conductor that reproduces the earth's inductive
effect.

Carson's paper contains neither :math:`D_e` nor :math:`\omega\mu_0/8`.
Both follow from the first terms of his Eqs. (34) and (35),
:math:`P = \pi/8` and
:math:`Q = \tfrac12\ln(2/r) + \tfrac12(\tfrac12 - \gamma)` with
:math:`r = D_\text{image}\sqrt{\omega\mu_0/\rho}` and the distance
:math:`D_\text{image}` to the image of the conductor. Added to the
reactance over a perfectly conducting earth they give the equations
above; the heights of the conductors cancel. IEC 60909-3:2009 has the
self impedance in Equation (34), which also contains the resistance and
the internal inductance of the conductor, the mutual impedance in
Equation (35) and the depth in Equation (36), with the constant 1.851
instead of :math:`2\,e^{1/2-\gamma} = 1.85138` (658.74 instead of
658.87). The omitted terms grow with :math:`r`: for the self impedance
:math:`R'` is 0.6 % too high at :math:`r = 0.01` and 6 % at
:math:`r = 0.1`.

Two features carry the physics:

* the earth-return **resistance** :math:`R'_\text{earth} = \omega\mu_0/8`
  (:math:`\approx 0.0493` Ω/km at 50 Hz) is **independent of the soil
  resistivity** — it is the loss of the return current spreading through
  the earth;
* the equivalent depth :math:`D_e \propto \sqrt{\rho/f}` *shrinks* with
  frequency and *grows* with soil resistivity — a more resistive or
  lower-frequency earth lets the return current spread deeper and wider.
  The earth-return **reactance**
  :math:`X' = (\omega\mu_0/2\pi)\ln(D_e/\mathrm{GMR})` therefore
  *increases* with soil resistivity and also *increases* with frequency:
  the :math:`\omega` prefactor dominates the shrinking logarithm, so
  :math:`X'` rises almost linearly with :math:`f` (1000 Ω·m,
  GMR = 7 mm: 0.814 mΩ/m at 50 Hz → 14.39 mΩ/m at 1 kHz, a 17.7×
  rise over a 20× frequency step).

Internal-inductance convention (review pass 10, finding 10.46). The
formulas here are **external** to the conductor for a given
:math:`\mathrm{GMR}`. The assembled inductive stack of groundfield adds
the DC internal inductance :math:`\mu_0/(8\pi)` per metre of a solid round
conductor to every self term by default
(:func:`groundfield.coupling.inductance.thin_wire_self_inductance`,
``include_internal=True``), so a like-for-like comparison uses
:math:`\mathrm{GMR} = a\,e^{-1/4} = 0.7788\,a`; with ``GMR = a`` the
stack sits 2.0–2.5 % above this reactance (100 Ω·m at 50 Hz to
30 Ω·m at 1 kHz, 4 mm wire) for that reason alone. Use ``GMR = a``
together with ``include_internal=False``. The frequency dependence of the
internal impedance (skin effect) is
:meth:`groundfield.conductors.Conductor.internal_impedance_per_length`.

References
----------
- Carson, J. R. (1926). Wave propagation in overhead wires with ground
  return. *Bell Syst. Tech. J.* **5**(4), 539–554, Eqs. (34) and (35).
- IEC 60909-3:2009. *Short-circuit currents in three-phase AC systems —
  Part 3: Currents during two separate simultaneous line-to-earth short
  circuits and partial short-circuit currents flowing through earth*,
  Equations (34) to (36).
- Tleis, N. D. (2008). *Power Systems Modelling and Fault Analysis:
  Theory and Practice*, Newnes, chapter 3 (modelling of overhead lines and
  cables).
- Oeding, D. & Oswald, B. R. (2016). *Elektrische Kraftwerke und Netze*,
  8. Aufl., Springer, §9.4.
"""

from __future__ import annotations

import math

__all__ = [
    "MU_0",
    "carson_earth_return_resistance",
    "carson_equivalent_depth",
    "carson_self_impedance",
    "carson_mutual_impedance",
]

MU_0 = 4.0e-7 * math.pi
"""Vacuum permeability μ0 = 4π · 10⁻⁷ H/m (the conventional value)."""


def _check_positive(**values: float) -> None:
    for name, value in values.items():
        if not (value > 0.0) or not math.isfinite(value):
            raise ValueError(f"{name} must be positive and finite, got {value}")


def carson_earth_return_resistance(frequency: float) -> float:
    r"""Earth-return resistance per unit length :math:`\omega\mu_0/8`.

    First term :math:`P = \pi/8` of Carson's Eq. (34) times
    :math:`\omega\mu_0/\pi`; real part of Equations (34) and (35) of
    IEC 60909-3:2009. Independent of the soil resistivity. Returns Ω/m.

    Parameters
    ----------
    frequency
        Frequency in Hz. Must be positive.

    Returns
    -------
    float
        Earth-return resistance in Ω/m (:math:`\approx 4.93\times10^{-5}`
        at 50 Hz, i.e. 0.0493 Ω/km).
    """
    _check_positive(frequency=frequency)
    return 2.0 * math.pi * frequency * MU_0 / 8.0


def carson_equivalent_depth(rho: float, frequency: float) -> float:
    r"""Equivalent earth-return depth :math:`D_e = 658.87\sqrt{\rho/f}`.

    :math:`D_e = 2\,e^{1/2-\gamma}\sqrt{\rho/(\omega\mu_0)}` follows from
    the first terms of Carson's Eqs. (34) and (35); his paper does not
    contain it. Equation (36) of IEC 60909-3:2009 has the rounded
    constant 1.851, which corresponds to 658.74.

    Parameters
    ----------
    rho
        Soil resistivity in Ω·m. Must be positive.
    frequency
        Frequency in Hz. Must be positive.

    Returns
    -------
    float
        Equivalent depth in metres.
    """
    _check_positive(rho=rho, frequency=frequency)
    return 658.87 * math.sqrt(rho / frequency)


def carson_self_impedance(rho: float, frequency: float, *, gmr: float) -> complex:
    r"""Closed-form earth-return **self** impedance per unit length (Ω/m).

    :math:`Z' = \omega\mu_0/8 + j\,(\omega\mu_0/2\pi)\ln(D_e/\mathrm{GMR})`,
    the external earth-return series impedance of a single conductor (no
    internal-conductor resistance or inductance): the first terms of
    Carson's series. Equation (34) of IEC 60909-3:2009 adds the
    resistance and the internal inductance of the conductor.

    Parameters
    ----------
    rho
        Soil resistivity in Ω·m. Must be positive.
    frequency
        Frequency in Hz. Must be positive.
    gmr
        Geometric mean radius of the conductor in m: the physical wire
        radius :math:`a` for an external-inductance model, ``0.7788·a``
        to include the internal inductance of a solid round conductor
        (the convention of the assembled stack, see the module
        docstring). Must be positive.

    Returns
    -------
    complex
        Series impedance :math:`R' + jX'` in Ω/m.
    """
    _check_positive(rho=rho, frequency=frequency, gmr=gmr)
    omega = 2.0 * math.pi * frequency
    r_earth = omega * MU_0 / 8.0
    d_e = carson_equivalent_depth(rho, frequency)
    x = omega * MU_0 / (2.0 * math.pi) * math.log(d_e / gmr)
    return complex(r_earth, x)


def carson_mutual_impedance(
    rho: float, frequency: float, *, separation: float
) -> complex:
    r"""Closed-form earth-return **mutual** impedance per unit length (Ω/m).

    :math:`Z' = \omega\mu_0/8 + j\,(\omega\mu_0/2\pi)\ln(D_e/d)`, the
    per-unit-length coupling between two parallel conductors a
    distance ``separation`` apart, both closing through the earth
    (Equation (35) of IEC 60909-3:2009; the first terms of Carson's
    series). This is the impedance behind an induced voltage on a parallel
    measurement or pilot line.

    Parameters
    ----------
    rho
        Soil resistivity in Ω·m. Must be positive.
    frequency
        Frequency in Hz. Must be positive.
    separation
        Conductor–conductor distance in m. Must be positive.

    Returns
    -------
    complex
        Mutual impedance :math:`R' + jX'` in Ω/m.
    """
    _check_positive(rho=rho, frequency=frequency, separation=separation)
    omega = 2.0 * math.pi * frequency
    r_earth = omega * MU_0 / 8.0
    d_e = carson_equivalent_depth(rho, frequency)
    x = omega * MU_0 / (2.0 * math.pi) * math.log(d_e / separation)
    return complex(r_earth, x)
