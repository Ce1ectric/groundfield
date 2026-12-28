"""Grounding resistances of simple geometries after Dwight (1936).

Source
------
Dwight, H. B.: *Calculation of Resistances to Ground*. Electrical
Engineering (AIEE Transactions, Vol. 55), December 1936, pp. 1319-1328.
In particular the summary Table I on p. 1325. Every coefficient below was
compared with the paper. Table I and the text differ in one place: in the
eight-point star the table prints $3.26\\,s^2/L^3$, the text (p. 1324)
$3.26\\,s^2/L^2$, which is used here. IEEE Std 142-2007 prints the same
formulas and coefficients as Table 4-5 (p. 167).

Conventions
-----------
- All lengths are given in **metres** (Dwight uses cm; the SI
  conversion is lossless because only dimensionless ratios and the
  prefactor $\\rho/(\\dots\\pi L)$ appear).
- $\\rho$ is the resistivity of the homogeneous soil in
  $\\Omega\\,\\mathrm{m}$.
- For buried electrodes Dwight's Table I uses $s$ for the *image
  distance*, i.e. **twice the burial depth**: $s = 2\\,t$, where
  $t$ is the depth of the centre of the electrode below the
  surface. The functions defined here take ``depth`` (= $t$) and
  convert internally to $s = 2\\,t$.
- Wire parameters: ``a`` is the **wire radius** (not the diameter);
  for geometries that use the wire diameter $d$ in Table I (the
  ring), the conversion ``d = 2*a`` applies.

Range of validity
-----------------
All formulas assume **homogeneous soil** in the low-frequency
(quasi-static) regime. They follow Howe's average-potential method: the
current leaves the wire evenly along its length. Dwight states the error
of the method: 2 to 3 per mille for a long wire (p. 1319), less than 1 %
for a rod (p. 1320), a few per cent for the stars (p. 1325) and 8 % for a
round plate (p. 1326), whose own part is therefore the exact
$\\rho/(8a)$. The formulas read too high. Against a solution with one
current per segment the ``rod`` formula reads about 1 % high, the star
formulas (Eqs. 23 to 26) 2, 4, 7 and 11 % for 3, 4, 6 and 8 arms of 5 m
and 1.5, 2.8, 5.7 and 8.5 % in Dwight's own example with arms of 100 ft.

Notes
-----
The functions are pure Python scalars (NumPy scalars also work). They
are intentionally not vectorised — comparison tests need clarity, not
performance.
"""

from __future__ import annotations

import math

__all__ = [
    "rod",
    "two_rods_far",
    "two_rods_close",
    "horizontal_wire",
    "right_angle_wire",
    "n_point_star",
    "buried_ring",
    "horizontal_strip",
    "horizontal_round_plate",
    "vertical_round_plate",
    "hemisphere",
]


# ---------------------------------------------------------------------
# Rod and rod pairs
# ---------------------------------------------------------------------


def rod(rho: float, length: float, radius: float) -> float:
    """Vertical driven rod (single ground rod), Eq. (13) / Table I.
    $$
    R = \\frac{\\rho}{2\\pi L}\\,\\bigl(\\ln\\tfrac{4L}{a} - 1\\bigr)
    $$
    Assumptions: rod starts at the soil surface and extends $L$
    downwards; the rod is treated together with its image in the
    half-space. Wire radius $a \\ll L$.

    Parameters
    ----------
    rho : float
        Resistivity of the homogeneous soil in Ω·m.
    length : float
        Rod length $L$ in m.
    radius : float
        Rod radius $a$ in m.

    Returns
    -------
    float
        Grounding resistance in Ω.

    Raises
    ------
    ValueError
        If ``length`` or ``radius`` is not positive.
    """
    if length <= 0.0 or radius <= 0.0:
        raise ValueError("length and radius must be positive.")
    return rho / (2.0 * math.pi * length) * (math.log(4.0 * length / radius) - 1.0)


def two_rods_far(rho: float, length: float, radius: float, spacing: float) -> float:
    """Two parallel rods, axis spacing $s > L$. Table I, Eq. (20).
    $$
    R = \\frac{\\rho}{4\\pi L}\\bigl(\\ln\\tfrac{4L}{a} - 1\\bigr)
        + \\frac{\\rho}{4\\pi s}\\,
          \\Bigl(1 - \\tfrac{L^2}{3 s^2}
                    + \\tfrac{2 L^4}{5 s^4}\\Bigr)
    $$
    Assumption: ``spacing`` is the horizontal axis-to-axis distance.
    The series is an expansion for large $s/L$. With the current spread
    evenly along the rods it is 0.3 % high at $s = 1.5\\,L$ and 3.4 % at
    $s = L$; closer rods need :func:`two_rods_close`.

    Parameters
    ----------
    rho : float
        Resistivity of the homogeneous soil in Ω·m.
    length : float
        Length $L$ of each rod in m.
    radius : float
        Rod radius $a$ in m.
    spacing : float
        Horizontal axis-to-axis distance $s$ in m.

    Returns
    -------
    float
        Grounding resistance of the two rods in parallel, in Ω.

    Raises
    ------
    ValueError
        If ``spacing`` is not positive.
    """
    if spacing <= 0.0:
        raise ValueError("spacing must be positive.")
    s = spacing
    R_self = rho / (4.0 * math.pi * length) * (math.log(4.0 * length / radius) - 1.0)
    series = 1.0 - (length**2) / (3.0 * s**2) + 2.0 * (length**4) / (5.0 * s**4)
    R_mutual = rho / (4.0 * math.pi * s) * series
    return R_self + R_mutual


def two_rods_close(rho: float, length: float, radius: float, spacing: float) -> float:
    """Two parallel rods, axis spacing $s < L$. Table I, Eq. (21).
    $$
    R = \\frac{\\rho}{4\\pi L}\\Bigl(\\ln\\tfrac{4L}{a}
        + \\ln\\tfrac{4L}{s} - 2 + \\tfrac{s}{2L}
        - \\tfrac{s^2}{16 L^2} + \\tfrac{s^4}{512 L^4}\\Bigr)
    $$
    An expansion for small $s/L$. With the current spread evenly along the
    rods it holds within 0.02 % up to $s = 1.5\\,L$ and 0.1 % at $2\\,L$.

    Parameters
    ----------
    rho : float
        Resistivity of the homogeneous soil in Ω·m.
    length : float
        Length $L$ of each rod in m.
    radius : float
        Rod radius $a$ in m.
    spacing : float
        Horizontal axis-to-axis distance $s$ in m.

    Returns
    -------
    float
        Grounding resistance of the two rods in parallel, in Ω.

    Raises
    ------
    ValueError
        If ``spacing`` is not positive.
    """
    s = spacing
    if s <= 0.0:
        raise ValueError("spacing must be positive.")
    inner = (
        math.log(4.0 * length / radius)
        + math.log(4.0 * length / s)
        - 2.0
        + s / (2.0 * length)
        - s**2 / (16.0 * length**2)
        + s**4 / (512.0 * length**4)
    )
    return rho / (4.0 * math.pi * length) * inner


# ---------------------------------------------------------------------
# Horizontal wires and right-angle bend
# ---------------------------------------------------------------------


def horizontal_wire(rho: float, length: float, radius: float, depth: float) -> float:
    """Buried horizontal wire of total length $2L$, Table I.
    $$
    R = \\frac{\\rho}{4\\pi L}
        \\Bigl(\\ln\\tfrac{4L}{a} + \\ln\\tfrac{4L}{s}
               - 2 + \\tfrac{s}{2L}
               - \\tfrac{s^2}{16 L^2}
               + \\tfrac{s^4}{512 L^4}\\Bigr)
    $$
    Parameters
    ----------
    rho : float
        Resistivity of the homogeneous soil in Ω·m.
    length : float
        ``L`` = half the wire length in m (total length is ``2*L``).
    radius : float
        Wire radius $a$ in m.
    depth : float
        Burial depth $t$ in m. The image distance is
        $s = 2\\,t$.

    Returns
    -------
    float
        Grounding resistance in Ω.
    """
    s = 2.0 * depth
    inner = (
        math.log(4.0 * length / radius)
        + math.log(4.0 * length / s)
        - 2.0
        + s / (2.0 * length)
        - s**2 / (16.0 * length**2)
        + s**4 / (512.0 * length**4)
    )
    return rho / (4.0 * math.pi * length) * inner


def right_angle_wire(
    rho: float, arm_length: float, radius: float, depth: float
) -> float:
    """Right-angle wire: two arms of length $L$, Table I, Eq. (22).

    Parameters
    ----------
    rho : float
        Resistivity of the homogeneous soil in Ω·m.
    arm_length : float
        Length $L$ of each arm in m.
    radius : float
        Wire radius $a$ in m.
    depth : float
        Burial depth $t$ in m; internally $s = 2t$.

    Returns
    -------
    float
        Grounding resistance in Ω.
    """
    L = arm_length
    s = 2.0 * depth
    inner = (
        math.log(2.0 * L / radius)
        + math.log(2.0 * L / s)
        - 0.2373
        + 0.2146 * (s / L)
        + 0.1035 * (s / L) ** 2
        - 0.0424 * (s / L) ** 4
    )
    return rho / (4.0 * math.pi * L) * inner


# ---------------------------------------------------------------------
# n-point stars
# ---------------------------------------------------------------------

# Coefficients of the series in Table I, Eqs. (23) to (26).
# Entry: (constant, c1·s/L, c2·(s/L)^2, c3·(s/L)^4)
# Prefactor: rho / (2 n pi L), where n is the number of arms.
_STAR_COEFFS: dict[int, tuple[float, float, float, float]] = {
    3: (1.071, -0.209, 0.238, -0.054),
    4: (2.912, -1.071, 0.645, -0.145),
    6: (6.851, -3.128, 1.758, -0.490),
    8: (10.98, -5.51, 3.26, -1.17),
}


def n_point_star(
    rho: float,
    arm_length: float,
    radius: float,
    depth: float,
    n_arms: int,
) -> float:
    """n-point star (star of $n$ equal-length arms). Table I.
    $$
    R = \\frac{\\rho}{2 n \\pi L}\\,
        \\Bigl(\\ln\\tfrac{2L}{a} + \\ln\\tfrac{2L}{s}
               + c_0 + c_1\\tfrac{s}{L}
               + c_2\\tfrac{s^2}{L^2}
               + c_3\\tfrac{s^4}{L^4}\\Bigr)
    $$
    Parameters
    ----------
    rho : float
        Resistivity of the homogeneous soil in Ω·m.
    arm_length : float
        Length of a single arm $L$ in m.
    radius : float
        Wire radius $a$ in m.
    depth : float
        Burial depth $t$ in m; internally $s = 2\\,t$.
    n_arms : int
        Number of arms. Supported values: 3, 4, 6, 8 (Dwight,
        Eqs. 23-26).

    Returns
    -------
    float
        Grounding resistance in Ω.

    Raises
    ------
    ValueError
        If ``n_arms`` is not one of 3, 4, 6, 8.
    """
    if n_arms not in _STAR_COEFFS:
        raise ValueError(
            f"Dwight 1936 only covers n_arms in {{3, 4, 6, 8}}, got {n_arms}."
        )
    L = arm_length
    s = 2.0 * depth
    c0, c1, c2, c3 = _STAR_COEFFS[n_arms]
    inner = (
        math.log(2.0 * L / radius)
        + math.log(2.0 * L / s)
        + c0
        + c1 * (s / L)
        + c2 * (s / L) ** 2
        + c3 * (s / L) ** 4
    )
    return rho / (2.0 * n_arms * math.pi * L) * inner


# ---------------------------------------------------------------------
# Ring
# ---------------------------------------------------------------------


def buried_ring(
    rho: float, ring_diameter: float, wire_diameter: float, depth: float
) -> float:
    """Buried wire ring, Table I, Eq. (29).
    $$
    R = \\frac{\\rho}{2\\pi^2\\,D}\\,
        \\Bigl(\\ln\\tfrac{8D}{d} + \\ln\\tfrac{4D}{s}\\Bigr)
    $$
    Parameters
    ----------
    rho : float
        Resistivity of the homogeneous soil in Ω·m.
    ring_diameter : float
        Ring diameter $D$ in m.
    wire_diameter : float
        Wire diameter $d$ in m (i.e. ``2*radius``).
    depth : float
        Burial depth $t$ in m; $s = 2\\,t$.

    Returns
    -------
    float
        Grounding resistance in Ω.

    Notes
    -----
    Validity: $d \\ll s \\ll D$. Outside this regime the error
    grows quickly.
    """
    D = ring_diameter
    d = wire_diameter
    s = 2.0 * depth
    return (
        rho / (2.0 * math.pi**2 * D) * (math.log(8.0 * D / d) + math.log(4.0 * D / s))
    )


# ---------------------------------------------------------------------
# Strip
# ---------------------------------------------------------------------


def horizontal_strip(
    rho: float,
    length: float,
    width: float,
    thickness: float,
    depth: float,
) -> float:
    """Buried strip electrode (rectangular cross-section), Table I, Eq. (31).
    $$
    R = \\frac{\\rho}{4\\pi L}\\,
        \\Bigl(\\ln\\tfrac{4L}{a} + \\tfrac{a^2 - \\pi a b}{2(a+b)^2}
               + \\ln\\tfrac{4L}{s} - 1 + \\tfrac{s}{2L}
               - \\tfrac{s^2}{16 L^2}
               + \\tfrac{s^4}{512 L^4}\\Bigr)
    $$
    Parameters
    ----------
    rho : float
        Resistivity of the homogeneous soil in Ω·m.
    length : float
        Half the strip length $L$ in m (total length ``2*L``).
    width : float
        Strip width $a$ in m.
    thickness : float
        Strip thickness $b$ in m. Validity: $b < a/8$.
    depth : float
        Burial depth $t$ in m; $s = 2\\,t$.

    Returns
    -------
    float
        Grounding resistance in Ω.

    Raises
    ------
    ValueError
        If ``thickness`` is not smaller than ``width / 8`` (the
        precondition of Dwight's Eq. 30).

    Notes
    -----
    The constant is $-1$, **not** the $-2$ of the round-wire form
    :func:`horizontal_wire`, because the strip bracket already carries
    the cross-section term $(a^2 - \\pi a b)/(2(a+b)^2) \\to 1/2$ as
    $b \\to 0$:

    $$
    \\underbrace{\\ln\\tfrac{4L}{a} + \\tfrac12
                 + \\ln\\tfrac{4L}{s} - 1}_{\\text{strip of width } a}
    \\;=\\;
    \\underbrace{\\ln\\tfrac{4L}{a} + \\tfrac32
                 + \\ln\\tfrac{4L}{s} - 2}_{\\text{round wire of radius }
                                            a\\,e^{-3/2}},
    $$

    i.e. a vanishingly thin strip of width $a$ *is* the round wire of
    radius equal to the strip's self-GMD $a\\,e^{-3/2}$. That is the
    consistency check: for $b \\to 0$ this function equals
    ``horizontal_wire(rho, L, a*exp(-1.5), depth)`` up to the $O(b/a)$
    residual of the cross-section term (8.6e-6 relative at
    $a = 30$ mm, $b = 1$ µm; 8.6e-9 at $b = 1$ nm). Corrected in
    0.15.0 (finding F37): the $-2$ used up to 0.14.1 made the bracket
    one full unit too small, i.e. $R$ low by $\\rho/(4\\pi L)$ —
    10 % at $a = 30$ mm, 13 % at $a = 300$ mm for $L = 10$ m,
    $t = 0.8$ m.
    """
    L, a, b = length, width, thickness
    if b >= a / 8.0:
        raise ValueError(
            "horizontal_strip: precondition b < a/8 violated "
            f"(a={a}, b={b}). See Dwight 1936, Eq. 30."
        )
    s = 2.0 * depth
    inner = (
        math.log(4.0 * L / a)
        + (a**2 - math.pi * a * b) / (2.0 * (a + b) ** 2)
        + math.log(4.0 * L / s)
        - 1.0
        + s / (2.0 * L)
        - s**2 / (16.0 * L**2)
        + s**4 / (512.0 * L**4)
    )
    return rho / (4.0 * math.pi * L) * inner


# ---------------------------------------------------------------------
# Plate electrodes
# ---------------------------------------------------------------------


def horizontal_round_plate(rho: float, radius: float, depth: float) -> float:
    """Horizontal round plate, Table I (Eqs. 32 + 36).
    $$
    R = \\frac{\\rho}{8 a} +
        \\frac{\\rho}{4\\pi s}\\,
          \\Bigl(1 - \\tfrac{7 a^2}{12 s^2}
                    + \\tfrac{33 a^4}{40 s^4}\\Bigr)
    $$
    Assumption: plate plane parallel to the soil surface; image
    distance $s = 2\\,t$ ≫ plate radius $a$. Dwight calls the
    series usable up to about $a/s = 1/2$ (p. 1327).

    Parameters
    ----------
    rho : float
        Resistivity of the homogeneous soil in Ω·m.
    radius : float
        Plate radius $a$ in m.
    depth : float
        Burial depth $t$ of the plate in m; internally $s = 2t$.

    Returns
    -------
    float
        Grounding resistance in Ω.
    """
    s = 2.0 * depth
    a = radius
    R_self = rho / (8.0 * a)
    R_image = (
        rho
        / (4.0 * math.pi * s)
        * (1.0 - 7.0 * a**2 / (12.0 * s**2) + 33.0 * a**4 / (40.0 * s**4))
    )
    return R_self + R_image


def vertical_round_plate(rho: float, radius: float, depth: float) -> float:
    """Vertical round plate, Table I (Eqs. 32 + 38).
    $$
    R = \\frac{\\rho}{8 a} +
        \\frac{\\rho}{4\\pi s}\\,
          \\Bigl(1 + \\tfrac{7 a^2}{24 s^2}
                    + \\tfrac{99 a^4}{320 s^4}\\Bigr)
    $$
    Assumption: plate plane perpendicular to the soil surface; image
    distance $s = 2\\,t$ ≫ plate radius $a$ for the series to
    converge.

    Parameters
    ----------
    rho : float
        Resistivity of the homogeneous soil in Ω·m.
    radius : float
        Plate radius $a$ in m.
    depth : float
        Burial depth $t$ of the plate centre in m; internally $s = 2t$.

    Returns
    -------
    float
        Grounding resistance in Ω.

    Notes
    -----
    Same leading image term $\\rho/(4\\pi s)$ as
    :func:`horizontal_round_plate` — the orientation of the plate is
    invisible in the far field, so the two must agree to
    $O(a^2/s^2)$; only the sign and size of the $a^2$ correction
    differ (Eq. 38 vs Eq. 36), because the vertical plate presents its
    edge, not its face, to the image. (Corrected in 0.15.0 — finding
    F38; up to 0.14.1 the divisor carried an extra factor 2, halving
    the image term, because ``s`` had been read as the burial depth
    rather than as the plate-to-image distance it already is.)
    """
    s = 2.0 * depth
    a = radius
    R_self = rho / (8.0 * a)
    # Series Eq. (38): (1 + 7 a^2 / (24 s^2) + 99 a^4 / (320 s^4))
    R_image = (
        rho
        / (4.0 * math.pi * s)
        * (1.0 + 7.0 * a**2 / (24.0 * s**2) + 99.0 * a**4 / (320.0 * s**4))
    )
    return R_self + R_image


# ---------------------------------------------------------------------
# Hemisphere
# ---------------------------------------------------------------------


def hemisphere(rho: float, radius: float) -> float:
    """Hemispherical electrode of radius $A$ at the soil surface.
    $$
    R = \\frac{\\rho}{2\\pi A}
    $$
    (Dwight, p. 1321: hemisphere + image = full sphere,
    $C_{\\text{full sphere}} = A$, hence
    $R = \\rho/(2\\pi C) = \\rho/(2\\pi A)$.)

    Parameters
    ----------
    rho : float
        Resistivity of the homogeneous soil in Ω·m.
    radius : float
        Hemisphere radius $A$ in m.

    Returns
    -------
    float
        Grounding resistance in Ω.

    Raises
    ------
    ValueError
        If ``radius`` is not positive.
    """
    if radius <= 0.0:
        raise ValueError("radius must be positive.")
    return rho / (2.0 * math.pi * radius)
