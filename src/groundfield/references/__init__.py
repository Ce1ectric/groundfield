"""Analytical reference formulas for solver validation.

This subpackage collects closed-form expressions from the classical
literature on grounding-resistance computation in **homogeneous** soil.
They serve two purposes:

1. **Plausibility checks for the numerical backends** — a new
   electrode geometry with a closed-form formula should ship with a
   comparison test against it.
2. **Sanity checks on 2-layer models that are nearly homogeneous**
   ($\\rho_1 \\approx \\rho_2$): the numerical result must converge to
   the homogeneous limit of the corresponding reference formula.

Modules
-------
dwight1936
    Formulas from Dwight, H. B.: *Calculation of Resistances to
    Ground*, Electrical Engineering / AIEE Transactions,
    December 1936, pp. 1319-1328. Table I covers driven rod, rod
    pair (close / far), buried horizontal wire, right-angle, 3/4/6/8
    point stars, ring, strip, round and vertical plate.
oeding
    Per-unit-length loop self- and mutual-inductance formulas from
    Oeding & Oswald (2016) *Elektrische Kraftwerke und Netze*
    (Springer), chapter 9 — used as an analytical reference for
    the segment-based Neumann implementation in
    :mod:`groundfield.coupling.inductance`.
carson
    The five worked examples printed in Carson 1926 (Bell Syst. Tech.
    J. 5(4), pp. 552–554) and four values of his integral from an own
    quadrature. Used to validate the Carson earth-return
    correction in :mod:`groundfield.coupling.carson` (ADR-0005).
earth_return
    Engineering-level (Ω/km) earth-return **line impedance** in closed
    form — self and mutual series impedance with the equivalent-depth
    :math:`D_e` reactance and the soil-independent
    :math:`\\omega\\mu_0/8` resistance: the first terms of Carson's
    series, written as in IEC 60909-3:2009, Equations (34) to (36).
    Benchmarks the assembled Sommerfeld/Pollaczek inductive stack
    (``earth_inductive_model="sommerfeld"``).
pollaczek
    Earth-return line impedance of conductors **buried in two-layer
    soil** — the **self** impedance per unit length :math:`z'(f)` as an
    exact quasi-static spectral integral. Pollaczek (1926) treats the
    homogeneous earth, Tsiamitros et al. (2005) two layers (Eq. 8 for
    two conductors in the upper layer, Eq. A.16 for one in each); the
    direct field enters as a :math:`K_0` term. The layered, buried
    companion to ``earth_return``:
    for :math:`\\rho_1 = \\rho_2` its reactance agrees with the closed form
    :func:`~groundfield.references.earth_return.carson_self_impedance`
    to better than 1 %, and it supplies the scalar per-unit-length
    series impedance that the assembled Sommerfeld/Pollaczek PEEC stack
    (a segment inductance matrix) does not expose directly.
    ``loop_impedance_conductor_earth`` adds the earthing conductor's own
    series resistance on top, giving the full **conductor–earth loop**
    impedance (cable PEN, cable screen) with ideal
    (:math:`\\approx 0\\,\\Omega`) far-end earthing.
    ``pollaczek_mutual_impedance`` is the off-diagonal counterpart — the
    earth-return **coupling** between two parallel buried conductors — which
    together with two self impedances forms the :math:`2\\times2` loop
    impedance matrix of the coupled pair.
ieee80
    Sverak's grid grounding-resistance formula, IEEE Std 80-2013
    (*IEEE Guide for Safety in AC Substation Grounding*), Eq. 57.
    Benchmarks the image backend's grid resistance against the
    industry-standard engineering estimate.
"""

from __future__ import annotations

from groundfield.references import (
    carson,
    dwight1936,
    earth_return,
    ieee80,
    oeding,
    pollaczek,
)
from groundfield.references.pollaczek import (
    layered_effective_wavenumber,
    loop_impedance_conductor_earth,
    pollaczek_mutual_impedance,
    pollaczek_self_impedance,
)

__all__ = [
    "carson",
    "dwight1936",
    "earth_return",
    "ieee80",
    "oeding",
    "pollaczek",
    "layered_effective_wavenumber",
    "pollaczek_self_impedance",
    "pollaczek_mutual_impedance",
    "loop_impedance_conductor_earth",
]
