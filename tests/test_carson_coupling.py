"""Tests for the Carson 1926 earth-return correction (ADR-0005).

1. **Reference values** — the five examples printed by Carson (1926,
   pp. 552–554) and four values of his integral from an own quadrature,
   which is repeated here with mpmath.
2. **Regime boundaries** — series and quadrature at $a = 0.25$,
   quadrature and asymptotic form at $a = 5$ (Carson's limit) and at
   $a = 15$ (the switch of the module).
3. **Limit checks** — for $\\sigma_\\text{earth} \\to \\infty$ the correction
   vanishes against the image term; for $\\omega \\to 0$ it is zero.
4. **Skin depth and Carson parameter.**
5. **Complex-depth formula** of Deri et al. against the image term plus
   Carson's correction, and its largest error.
6. **Solver-level tests** — default model, DC limit, penetration depth.
7. **Layered earth** — TwoLayerSoil emits the documented warning.
8. **Engineering benchmark** — a PEN conductor at 50 Hz against Carson's
   exact integral and the closed form with an equivalent depth.
9. **Cross-engine consistency** at 50 Hz.
"""

from __future__ import annotations

import math

import mpmath as mp
import numpy as np
import pytest

import groundfield as gf
from groundfield.coupling.carson import (
    MU_0,
    _p_q_large,
    _p_q_quadrature,
    _p_q_small,
    carson_mutual_correction,
    carson_p_q,
    carson_parameter,
    carson_self_correction,
    deri_semlyen_correction,
    skin_depth,
)
from groundfield.references import carson as reference
from groundfield.references.carson import (
    RAILWAY_25HZ,
    RAILWAY_25HZ_1000_OHM_M,
    RAILWAY_25HZ_RAIL,
    REGRESSION_ANCHORS,
    WAVE_ANTENNA_10_OHM_M,
    WAVE_ANTENNA_1000_OHM_M,
    all_examples,
)
from groundfield.references.earth_return import carson_self_impedance


def _carson_integral(a: float, theta: float) -> complex:
    """Carson's integral, Eq. (29), by adaptive quadrature at 25 digits.

    Independent of the package: panels that double up to
    ``exp(-p mu) = exp(-60)``, integrated with mpmath.
    """
    with mp.workdps(25):
        p = mp.mpf(a) * mp.cos(theta)
        q = mp.mpf(a) * mp.sin(theta)

        def integrand(mu):
            root = mp.sqrt(mu * mu + 1j)
            return (root - mu) * mp.exp(-p * mu) * mp.cos(q * mu)

        edges = [0.0, 0.5]
        while p * edges[-1] < 60.0:
            edges.append(2.0 * edges[-1])
        return complex(mp.quad(integrand, [*edges, mp.inf]))


# ---------------------------------------------------------------------
# 1. Printed examples of Carson 1926 and own reference values
# ---------------------------------------------------------------------


@pytest.mark.parametrize("ex", all_examples(), ids=lambda ex: ex.name)
def test_carson_p_q_matches_published_values(ex) -> None:
    """``carson_p_q`` reproduces the examples printed in Carson 1926 and
    the four values of the own quadrature within the tolerance of each.
    """
    P, Q = carson_p_q(ex.a, ex.theta)
    err_P = abs(P - ex.P_expected)
    err_Q = abs(Q - ex.Q_expected)
    rel_P = err_P / max(abs(ex.P_expected), 1e-12)
    rel_Q = err_Q / max(abs(ex.Q_expected), 1e-12)
    assert err_P <= ex.abs_tolerance or rel_P <= ex.rel_tolerance, (
        f"{ex.name}: P expected {ex.P_expected}, got {P} "
        f"(abs={err_P:.3e}, rel={rel_P:.3e})"
    )
    assert err_Q <= ex.abs_tolerance or rel_Q <= ex.rel_tolerance, (
        f"{ex.name}: Q expected {ex.Q_expected}, got {Q} "
        f"(abs={err_Q:.3e}, rel={rel_Q:.3e})"
    )


@pytest.mark.parametrize("ex", all_examples(), ids=lambda ex: ex.name)
def test_carson_p_q_is_the_integral_at_the_reference_points(ex) -> None:
    """At every reference point the package agrees with the quadrature."""
    exact = _carson_integral(ex.a, ex.theta)
    P, Q = carson_p_q(ex.a, ex.theta)
    assert P == pytest.approx(exact.real, abs=1e-12)
    assert Q == pytest.approx(exact.imag, abs=1e-12)


@pytest.mark.parametrize("ex", REGRESSION_ANCHORS, ids=lambda ex: ex.name)
def test_regression_anchors_are_the_rounded_integral(ex) -> None:
    """The stored values are the integral rounded to six decimals.

    Up to 2026.12.0 the entry at a = 6, 45 degrees had Q = 0.0863 instead of
    0.08539 and the tolerance of 0.005 hid it.
    """
    exact = _carson_integral(ex.a, ex.theta)
    assert ex.P_expected == round(exact.real, 6)
    assert ex.Q_expected == round(exact.imag, 6)


def test_all_examples_holds_the_printed_ones_and_the_own_values() -> None:
    """Five printed examples first, then the values of the own quadrature."""
    examples = all_examples()
    assert len(examples) == 9
    assert all(ex.source.startswith("Carson 1926") for ex in examples[:5])
    assert examples[5:] == REGRESSION_ANCHORS
    # The old name of the own values; Tleis prints none of them.
    assert reference.TLEIS_TAB_3_2 is REGRESSION_ANCHORS


@pytest.mark.parametrize(
    "ex, rho, frequency, height_sum, distance",
    [
        (WAVE_ANTENNA_10_OHM_M, 10.0, 50e3, 20.0, 0.0),
        (WAVE_ANTENNA_1000_OHM_M, 1000.0, 50e3, 20.0, 0.0),
        (RAILWAY_25HZ, 10.0, 25.0, 20.0, 40.0),
        (RAILWAY_25HZ_RAIL, 10.0, 25.0, 10.0, 40.0),
        (RAILWAY_25HZ_1000_OHM_M, 1000.0, 25.0, 20.0, 40.0),
    ],
    ids=lambda value: getattr(value, "name", None),
)
def test_examples_belong_to_the_resistivity_in_their_name(
    ex, rho, frequency, height_sum, distance
) -> None:
    """``a`` and ``theta`` follow from the geometry and the soil.

    Up to 2026.12.0 the two wave-antenna cases carried the label of the other
    soil. Carson rounds the arguments (3.974 to 4.0, 63.43 to 63.5 degrees).
    """
    a = carson_parameter(
        math.hypot(height_sum, distance), 2.0 * math.pi * frequency, 1.0 / rho
    )
    theta = math.degrees(math.atan2(distance, height_sum))
    assert a == pytest.approx(ex.a, rel=0.007)
    assert theta == pytest.approx(math.degrees(ex.theta), abs=0.07)


@pytest.mark.parametrize(
    "old, case",
    [
        ("WAVE_ANTENNA_HIGH_RHO", WAVE_ANTENNA_10_OHM_M),
        ("WAVE_ANTENNA_LOW_RHO", WAVE_ANTENNA_1000_OHM_M),
    ],
)
def test_old_wave_antenna_names_keep_their_case(old: str, case) -> None:
    """The swapped labels still return the case they always held, and warn."""
    with pytest.warns(DeprecationWarning, match="OHM_M instead"):
        assert getattr(reference, old) is case
    assert old not in reference.__all__


def test_unknown_reference_name_is_an_attribute_error() -> None:
    """The hook for the old names does not swallow other names."""
    with pytest.raises(AttributeError, match="WAVE_ANTENNA_100_OHM_M"):
        reference.WAVE_ANTENNA_100_OHM_M  # noqa: B018


def test_wave_antenna_10_ohm_m_explicit() -> None:
    """Carson 1926, p. 552: r = 4.0 → J = 0.126 + j 0.168."""
    P, Q = carson_p_q(4.0, 0.0)
    assert P == pytest.approx(0.126, abs=0.0005)
    assert Q == pytest.approx(0.168, abs=0.0005)


def test_wave_antenna_1000_ohm_m_printed_q_is_too_high() -> None:
    """Carson 1926, p. 552: r = 0.4 → J = 0.323 + j 0.871 as printed.

    P agrees within 0.001. The printed Q is 2.1 % above the integral;
    neither the short form of Eq. (35) nor the unrounded r = 0.3974 gives it.
    """
    P, Q = carson_p_q(0.4, 0.0)
    assert P == pytest.approx(0.323, abs=0.001)
    assert 0.871 / Q - 1.0 == pytest.approx(0.0207, abs=1e-4)
    short_form = -0.0386 + 0.5 * math.log(2.0 / 0.4) + 0.4 / (3.0 * math.sqrt(2.0))
    assert short_form == pytest.approx(0.8604, abs=1e-4)
    assert carson_p_q(0.3974, 0.0)[1] == pytest.approx(0.8561, abs=1e-4)


def test_railway_25hz_explicit() -> None:
    """Carson 1926, p. 553: r = 0.2, θ = 63°30' → J = 0.369 + j 1.135."""
    P, Q = carson_p_q(0.2, math.radians(63.5))
    assert P == pytest.approx(0.369, abs=0.0005)
    assert Q == pytest.approx(1.135, abs=0.0005)


# ---------------------------------------------------------------------
# 2. Regime-boundary continuity
# ---------------------------------------------------------------------


@pytest.mark.parametrize("theta", [0.0, math.pi / 6.0, math.pi / 3.0])
def test_continuity_small_to_quadrature(theta: float) -> None:
    """At $a = 0.25$ Carson's series (Eqs. 32/33, to $a^{12}$) and the
    quadrature give the same $P$ and $Q$ (measured difference ≤ 9e-11)."""
    P_small, Q_small = _p_q_small(0.25, theta)
    P_quad, Q_quad = _p_q_quadrature(0.25, theta)
    assert P_small == pytest.approx(P_quad, abs=1e-9)
    assert Q_small == pytest.approx(Q_quad, abs=1e-9)


@pytest.mark.parametrize("a, bound", [(5.0, 1e-3), (15.0, 1e-7)])
@pytest.mark.parametrize("theta", [0.0, math.pi / 6.0, math.pi / 3.0])
def test_continuity_quadrature_to_asymptotic(a: float, bound: float, theta) -> None:
    """The asymptotic form against the quadrature at the same $a$.

    Carson gives Eqs. 36/37 for $a > 5$, where the form (here with the own
    $a^{-7}$ term) is up to 6e-4 off at these angles; the module switches
    at $a = 15$, where 5e-8 remain."""
    P_quad, Q_quad = _p_q_quadrature(a, theta)
    P_large, Q_large = _p_q_large(a, theta)
    assert abs(P_quad - P_large) <= bound
    assert abs(Q_quad - Q_large) <= bound


# ---------------------------------------------------------------------
# 3. Limits and short-circuits
# ---------------------------------------------------------------------


def test_zero_omega_returns_zero() -> None:
    """At $\\omega = 0$ the Carson correction vanishes — the
    pre-factor $\\omega \\mu_0 / \\pi$ is zero."""
    Z_self = carson_self_correction(0.0, 1.0, 0.01)
    Z_mut = carson_mutual_correction(0.0, 1.0, 1.0, 5.0, 0.01)
    assert Z_self == 0.0 + 0.0j
    assert Z_mut == 0.0 + 0.0j


def test_zero_sigma_returns_zero() -> None:
    """At $\\sigma_\\text{earth} = 0$ the earth-return path does not
    exist — Carson short-circuits to zero."""
    omega = 2.0 * math.pi * 50.0
    Z_self = carson_self_correction(omega, 1.0, 0.0)
    Z_mut = carson_mutual_correction(omega, 1.0, 1.0, 5.0, 0.0)
    assert Z_self == 0.0 + 0.0j
    assert Z_mut == 0.0 + 0.0j


def test_high_sigma_collapses_to_perfect_mirror() -> None:
    """For $\\sigma_\\text{earth} \\to \\infty$ the Carson correction becomes
    negligible against the image term of a perfectly conducting earth."""
    omega = 2.0 * math.pi * 50.0
    h = 1.0
    sigma = 1e9  # essentially a perfect conductor
    Z_carson = carson_self_correction(omega, h, sigma)
    # The image term jω·μ_0/(2π)·ln(2h/a) is much larger for any realistic
    # radius — pick a = 5 mm.
    radius = 0.005
    Z_perfect = 1j * omega * MU_0 / (2.0 * math.pi) * math.log(2.0 * h / radius)
    assert abs(Z_carson) <= 0.05 * abs(Z_perfect), (
        f"Carson correction should be small at sigma={sigma}, got "
        f"|Z_carson| = {abs(Z_carson):.3e} vs. |Z_perfect| = {abs(Z_perfect):.3e}"
    )


# ---------------------------------------------------------------------
# 4. Skin depth and Carson parameter
# ---------------------------------------------------------------------


def test_skin_depth_textbook_formula() -> None:
    """$\\delta = 503 \\sqrt{\\rho / f}$ in meters (with rho in Ωm,
    f in Hz)."""
    f = 50.0
    rho = 100.0
    sigma = 1.0 / rho
    omega = 2.0 * math.pi * f
    delta = skin_depth(omega, sigma)
    expected = 503.292 * math.sqrt(rho / f)
    assert delta == pytest.approx(expected, rel=1e-3)


def test_carson_parameter_relation_to_skin_depth() -> None:
    """$a = D \\sqrt{2} / \\delta$ — the dimensionless Carson
    parameter is the ratio of the geometric distance to the skin depth,
    up to the $\\sqrt{2}$ factor."""
    omega = 2.0 * math.pi * 100.0
    sigma = 0.01
    D = 5.0
    a = carson_parameter(D, omega, sigma)
    delta = skin_depth(omega, sigma)
    assert a == pytest.approx(D * math.sqrt(2.0) / delta, rel=1e-12)


# ---------------------------------------------------------------------
# 5. Complex-depth formula of Deri et al. against Carson
# ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "h, d", [(1.0, 5.0), (0.7, 0.5), (10.0, 1.0), (10.0, 40.0), (0.7, 0.005)]
)
def test_carson_vs_deri_semlyen_agree_at_50hz(h: float, d: float) -> None:
    """The complex-depth formula against the image term plus Carson.

    ``deri_semlyen_correction`` returns the whole external impedance, so the
    counterpart is $j\\omega\\mu_0/(2\\pi)\\ln(D_\\text{image}/D)$ plus
    ``carson_mutual_correction``. The difference is 1.2 to 2.3 % of the
    correction in these geometries, nearly all of it Carson's constant
    -0.0386 of $Q$. Against the correction alone, the comparison made here
    up to 2026.12.0, the first four geometries give 3 to 78 %. The last one
    is the self impedance of a wire of 5 mm radius."""
    omega = 2.0 * math.pi * 50.0
    sigma = 0.01  # rho = 100 ohm-m
    image = 1j * omega * MU_0 / (2.0 * math.pi) * math.log(math.hypot(2.0 * h, d) / d)
    correction = carson_mutual_correction(omega, h, h, d, sigma)
    Z_deri = deri_semlyen_correction(omega, h, h, d, sigma)
    rel = abs(Z_deri - (image + correction)) / abs(correction)
    assert rel < 0.025, f"|Deri - Carson|/|correction| = {rel:.4f}"
    # The image term is reactive, so the real parts compare directly.
    assert Z_deri.real == pytest.approx(correction.real, rel=0.01)


@pytest.mark.parametrize(
    "theta_deg, maximum",
    [(0.0, 2.530), (30.0, 2.643), (60.0, 3.095), (75.0, 4.819), (90.0, 13.341)],
)
def test_largest_error_of_the_complex_depth_formula(
    theta_deg: float, maximum: float
) -> None:
    """Maximum over $a$ in percent of Carson's correction, per angle.

    Both sides without the image term. The maximum grows with the angle; it
    lies at $a = 0.39$ for one wire ($\\theta = 0$) and at $a = 3.5$, i.e.
    2.5 skin depths, for two wires at the surface (90 degrees)."""
    omega = 2.0 * math.pi * 50.0
    sigma = 0.01
    theta = math.radians(theta_deg)
    errors = []
    for a in np.geomspace(0.01, 100.0, 161):
        D_image = a / math.sqrt(omega * MU_0 * sigma)
        h_sum = D_image * math.cos(theta)
        d = D_image * math.sin(theta)
        wires = (omega, 0.75 * h_sum, 0.25 * h_sum, d, sigma)
        D = math.hypot(0.5 * h_sum, d)
        image = 1j * omega * MU_0 / (2.0 * math.pi) * math.log(D_image / D)
        correction = carson_mutual_correction(*wires)
        deviation = deri_semlyen_correction(*wires) - image - correction
        errors.append(100.0 * abs(deviation) / abs(correction))
    assert max(errors) == pytest.approx(maximum, abs=0.005)


# ---------------------------------------------------------------------
# 6. Solver-level integration tests
# ---------------------------------------------------------------------

SEG = 0.5
RHO_SOIL = 100.0
ROD_LEN = 2.0
ROD_R = 0.0075
SEPARATION = 30.0
PEN_RHO = 2.82e-8
PEN_A = 50.0e-6


def _galvanic_world(
    *,
    n_seg: int,
    earth_inductive_model: str = "perfect_mirror",
    frequencies=None,
) -> tuple[gf.World, gf.Engine]:
    """Two-rod world with a galvanic distributed PEN conductor between."""
    soil = gf.HomogeneousSoil(resistivity=RHO_SOIL)
    w = gf.create_world(soil=soil)
    gf.create_electrode(
        w, "rod", name="g1", position=(0, 0, 0.5), length=ROD_LEN, wire_radius=ROD_R
    )
    gf.create_electrode(
        w,
        "rod",
        name="g2",
        position=(SEPARATION, 0, 0.5),
        length=ROD_LEN,
        wire_radius=ROD_R,
    )
    gf.create_conductor(
        w,
        name="pen",
        start="g1",
        end="g2",
        conductor_type="bare_copper",
        wire_radius=0.004,
        resistivity=PEN_RHO,
        cross_section=PEN_A,
        discretize_segment_length=SEPARATION / n_seg + 1e-9,
        coupling_to_soil="galvanic",
        inductance_model="neumann",
    )
    gf.create_source(w, attached_to="g1", magnitude=1.0)
    eng = gf.create_engine(
        backend="image",
        segment_length=SEG,
        frequencies=list(frequencies) if frequencies else [50.0],
        earth_inductive_model=earth_inductive_model,
    )
    return w, eng


def test_engine_default_is_sommerfeld() -> None:
    """Default ``earth_inductive_model`` is ``sommerfeld`` (0.13.0); the
    ``perfect_mirror`` baseline must now be requested explicitly."""
    eng = gf.create_engine(backend="image", segment_length=SEG)
    assert eng.earth_inductive_model == "sommerfeld"


def test_engine_carson_perfect_mirror_regression() -> None:
    """Two solves with ``earth_inductive_model="perfect_mirror"``, named and by
    the default of the helper, give the same currents."""
    w_a, eng_a = _galvanic_world(n_seg=4, earth_inductive_model="perfect_mirror")
    w_b, eng_b = _galvanic_world(n_seg=4)
    res_a = eng_a.solve(w_a)
    res_b = eng_b.solve(w_b)
    for ename in ("g1", "g2"):
        I_a = res_a.electrode_currents[ename][0]
        I_b = res_b.electrode_currents[ename][0]
        assert abs(I_a - I_b) <= 1e-15


def test_engine_carson_increases_real_part() -> None:
    """At 50 Hz the Carson correction adds a positive real part to
    the diagonal branch impedance — the per-electrode current
    magnitude with Carson active is *not the same* as with the
    perfect mirror, and the difference is dominated by the Carson
    earth-return resistance."""
    w_p, eng_p = _galvanic_world(
        n_seg=4, earth_inductive_model="perfect_mirror", frequencies=[50.0]
    )
    w_c, eng_c = _galvanic_world(
        n_seg=4, earth_inductive_model="carson_series", frequencies=[50.0]
    )
    res_p = eng_p.solve(w_p)
    res_c = eng_c.solve(w_c)
    # The two solutions must differ — Carson is doing something.
    I_p = res_p.electrode_currents["g1"][0]
    I_c = res_c.electrode_currents["g1"][0]
    assert abs(I_p - I_c) > 1e-9, (
        f"Carson should change the source-electrode current. Got I_p={I_p}, I_c={I_c}"
    )


def test_engine_carson_dc_reproducibility() -> None:
    """At $\\omega = 0$ the Carson correction is short-circuited;
    the inductive and Carson-active solutions agree with the DC
    reference."""
    w_p, _ = _galvanic_world(
        n_seg=4, earth_inductive_model="perfect_mirror", frequencies=[0.0]
    )
    w_c, _ = _galvanic_world(
        n_seg=4, earth_inductive_model="carson_series", frequencies=[0.0]
    )
    eng_p = gf.create_engine(
        backend="image",
        segment_length=SEG,
        frequencies=[0.0],
        earth_inductive_model="perfect_mirror",
    )
    eng_c = gf.create_engine(
        backend="image",
        segment_length=SEG,
        frequencies=[0.0],
        earth_inductive_model="carson_series",
    )
    res_p = eng_p.solve(w_p)
    res_c = eng_c.solve(w_c)
    for ename in ("g1", "g2"):
        I_p = res_p.electrode_currents[ename][0]
        I_c = res_c.electrode_currents[ename][0]
        assert abs(I_p - I_c) < 1e-12


def test_field_result_exposes_penetration_depth() -> None:
    """ADR-0005 §"Eindringtiefen-Diagnostik": the FieldResult metadata
    exposes the skin depth at every frequency for every Carson-aware
    engine."""
    w, eng = _galvanic_world(
        n_seg=4,
        earth_inductive_model="carson_series",
        frequencies=[50.0, 500.0],
    )
    res = eng.solve(w)
    pd = res.metadata.get("penetration_depth")
    assert pd is not None
    assert set(pd.keys()) == {50.0, 500.0}
    # delta should decrease with frequency.
    assert pd[50.0] > pd[500.0]
    # At rho=100 ohm-m, f=50 Hz: delta ~ 712 m.
    assert pd[50.0] == pytest.approx(503.292 * math.sqrt(RHO_SOIL / 50.0), rel=1e-2)


# ---------------------------------------------------------------------
# 7. Layered-earth handling
# ---------------------------------------------------------------------


def test_two_layer_soil_emits_warning_under_carson() -> None:
    """Building an Engine with ``earth_inductive_model="carson_series"``
    against a TwoLayerSoil emits the documented UserWarning. We pick
    ``h_1 = 5 m`` so the 2 m rods comfortably fit inside the upper
    layer (image_2layer's precondition)."""
    soil = gf.TwoLayerSoil(rho_1=100.0, rho_2=1000.0, h_1=5.0)
    w = gf.create_world(soil=soil)
    gf.create_electrode(
        w, "rod", name="g1", position=(0, 0, 0.5), length=ROD_LEN, wire_radius=ROD_R
    )
    gf.create_electrode(
        w,
        "rod",
        name="g2",
        position=(SEPARATION, 0, 0.5),
        length=ROD_LEN,
        wire_radius=ROD_R,
    )
    gf.create_conductor(
        w,
        name="pen",
        start="g1",
        end="g2",
        conductor_type="bare_copper",
        wire_radius=0.004,
        resistivity=PEN_RHO,
        cross_section=PEN_A,
        discretize_segment_length=10.0,
        coupling_to_soil="galvanic",
        inductance_model="neumann",
    )
    gf.create_source(w, attached_to="g1", magnitude=1.0)
    eng = gf.create_engine(
        backend="image",
        segment_length=SEG,
        frequencies=[50.0],
        earth_inductive_model="carson_series",
    )
    with pytest.warns(UserWarning, match="upper-layer rho_1"):
        eng.solve(w)


# ---------------------------------------------------------------------
# 8. Engineering benchmark — PEN conductor at 50 Hz
# ---------------------------------------------------------------------


def test_pen_self_impedance_against_the_integral_and_the_closed_form() -> None:
    """Bare-copper PEN of 4 mm radius at 0.6 m, 100 Ω·m, 50 Hz ($a = 0.0024$).

    :func:`carson_self_correction` is compared with Carson's integral
    (Eq. 29) from an independent quadrature. Together with the image term
    it is the closed form with an equivalent earth-return depth
    (IEC 60909-3:2009, Eq. 34, without the conductor's own resistance and
    internal inductance), whose omitted terms are below 0.2 % here.
    """
    rho_earth, frequency = 100.0, 50.0
    h, radius = 0.6, 0.004
    omega = 2.0 * math.pi * frequency
    sigma = 1.0 / rho_earth
    Z_carson = carson_self_correction(omega, h, sigma)
    a = carson_parameter(2.0 * h, omega, sigma)
    assert a == pytest.approx(0.00238, abs=1e-5)
    Z_ref = omega * MU_0 / math.pi * _carson_integral(a, 0.0)
    assert Z_carson == pytest.approx(Z_ref, rel=1e-10)

    image = 1j * omega * MU_0 / (2.0 * math.pi) * math.log(2.0 * h / radius)
    total = image + Z_carson
    closed = carson_self_impedance(rho_earth, frequency, gmr=radius)
    assert total.real == pytest.approx(closed.real, rel=2e-3)
    assert total.imag == pytest.approx(closed.imag, rel=2e-4)


def test_pen_mutual_resistance_is_near_the_first_term_at_50hz() -> None:
    """Two parallel PEN conductors at 0.6 m, 50 m apart, 100 Ω·m, 50 Hz.

    The real part is close to the first term $P = \\pi/8$ of Carson's
    Eq. (34), i.e. $\\omega\\mu_0/8 = 49.3$ mΩ/km; at $a = 0.099$ it is
    0.7 % lower.
    """
    omega = 2.0 * math.pi * 50.0
    sigma = 1.0 / 100.0
    Z_per_m = carson_mutual_correction(
        omega=omega,
        height_i=0.6,
        height_j=0.6,
        horizontal_distance=50.0,
        sigma_earth=sigma,
    )
    first_term = omega * MU_0 / 8.0
    assert first_term * 1e6 == pytest.approx(49.35, abs=0.01)  # mΩ/km
    assert Z_per_m.real == pytest.approx(first_term * (1.0 - 0.0071), rel=1e-4)


# ---------------------------------------------------------------------
# 9. Cross-engine consistency at 50 Hz
# ---------------------------------------------------------------------


@pytest.mark.parametrize("backend", ["image", "mom", "cim", "bem"])
def test_cross_engine_carson_consistency_at_50hz(backend: str) -> None:
    """All distributed-capable backends (image, mom, cim, bem) must
    agree on the source-electrode current with Carson active at 50 Hz
    to within 5 % of the image reference."""
    w_ref, _ = _galvanic_world(
        n_seg=4, earth_inductive_model="carson_series", frequencies=[50.0]
    )
    w_be, _ = _galvanic_world(
        n_seg=4, earth_inductive_model="carson_series", frequencies=[50.0]
    )
    eng_ref = gf.create_engine(
        kernel="point",
        backend="image",
        segment_length=SEG,
        frequencies=[50.0],
        earth_inductive_model="carson_series",
    )
    eng_be = gf.create_engine(
        kernel="point",
        backend=backend,
        segment_length=SEG,
        frequencies=[50.0],
        earth_inductive_model="carson_series",
    )
    res_ref = eng_ref.solve(w_ref)
    res_be = eng_be.solve(w_be)
    I_ref = res_ref.electrode_currents["g1"][0]
    I_be = res_be.electrode_currents["g1"][0]
    rel = abs(I_be - I_ref) / abs(I_ref)
    assert rel <= 0.05, (
        f"Backend {backend} disagrees with image at 50 Hz with Carson: "
        f"I_image={I_ref}, I_{backend}={I_be}, rel={rel:.3f}"
    )
