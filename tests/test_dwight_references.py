"""Comparison tests of the reference module and the engines vs. Dwight 1936.

Source for every reference value: Dwight, H. B., *Calculation of
Resistances to Ground*, Electrical Engineering, December 1936,
pp. 1319-1328 (Table I, the worked examples on pp. 1321-1324, figure 4 on
p. 1323 and Hallén's formula, Eq. (1) on p. 1319), read in the paper.

Layout
------
1. **Pure reference module vs. paper examples** — verifies the formulas
   against the numbers printed in the paper, independent of the solver.

2. **Image backend vs. Dwight** — for every geometry that
   ``groundfield`` currently supports, compare the numerical result
   from the image backend with the corresponding Dwight formula.
   Tolerance: 10 % for the image vs. Dwight comparison (15 % for the
   ring). Both sides take a uniform current and the average potential,
   so the image backend with its default line kernel stays within 0.3 %
   of the formulas in every case below. The error of that assumption does
   not show here: against ``mom`` the star formulas lie 2 % (3 arms) to
   11 % (8 arms) high.

3. **Engines vs. the printed numbers** — the worked examples, the groups
   of rods of figure 4 and Hallén's formula for the rod, without the
   reference module in between.

How to extend
-------------
Whenever a new geometry is added to the data model, add another entry
to the parametric test list — every geometry should have *at least*
one comparison test against Dwight.
"""

from __future__ import annotations

import math

import pytest

import groundfield as gf
from groundfield.references import dwight1936 as dw

FOOT = 0.3048
INCH = 0.0254

# ---------------------------------------------------------------------
# 1. Pure reference module vs. paper examples
# ---------------------------------------------------------------------


def test_dwight_horizontal_wire_paper_example() -> None:
    """Dwight 1936, p. 1323: horizontal wire 200 ft, 10 ft deep,
    No. 4/0, rho = 200,000 Ω·cm → R = 57.6 Ω."""
    R = dw.horizontal_wire(rho=2000.0, length=30.48, radius=0.005842, depth=3.048)
    assert R == pytest.approx(57.6, abs=0.2)


def test_dwight_right_angle_paper_example() -> None:
    """Dwight 1936, p. 1324: right-angle wire 2 × 100 ft → R = 59.4 Ω."""
    R = dw.right_angle_wire(rho=2000.0, arm_length=30.48, radius=0.005842, depth=3.048)
    assert R == pytest.approx(59.4, abs=0.2)


@pytest.mark.parametrize(
    "n_arms, expected",
    [(3, 43.9), (4, 37.3), (6, 31.1), (8, 28.2)],
)
def test_dwight_star_paper_examples(n_arms: int, expected: float) -> None:
    """Dwight 1936, p. 1324: 3/4/6/8-point star, same dimensions
    as the right-angle example."""
    R = dw.n_point_star(
        rho=2000.0, arm_length=30.48, radius=0.005842, depth=3.048, n_arms=n_arms
    )
    assert R == pytest.approx(expected, abs=0.2)


def test_dwight_hemisphere_basic() -> None:
    """Hemisphere, R = ρ/(2πA). Dwight 1936, p. 1321."""
    R = dw.hemisphere(rho=100.0, radius=0.5)
    assert R == pytest.approx(100.0 / (2 * math.pi * 0.5))


def test_dwight_rod_paper_example() -> None:
    """Dwight 1936, p. 1321: rod 3/4 in thick, 10 ft deep.

    ln(4L/a) - 1 = 6.155; the hemisphere of the same resistance has a
    radius of 1.625 ft.
    """
    length = 10.0 * FOOT
    R = dw.rod(rho=1.0, length=length, radius=0.375 * INCH)
    assert R * 2.0 * math.pi * length == pytest.approx(6.155, abs=6e-4)
    assert 1.0 / (2.0 * math.pi * R) / FOOT == pytest.approx(1.625, abs=6e-4)


def test_dwight_star_constants_follow_from_eq_27() -> None:
    """The constants of Eqs. (22) to (26) follow from Eq. (27), p. 1325.

    Two wires of one length that meet at the angle θ give each other the
    mean potential ``2 q ln(1 + 1/sin(θ/2))``.
    """
    printed = {n: coefficients[0] for n, coefficients in dw._STAR_COEFFS.items()}
    for n, constant in printed.items():
        angles = [2.0 * math.pi * k / n for k in range(1, n)]
        mean = sum(math.log(1.0 + 1.0 / math.sin(0.5 * t)) for t in angles)
        assert 2.0 * mean - 2.0 == pytest.approx(constant, abs=5e-3)
    corner = 2.0 * math.log(1.0 + 1.0 / math.sin(math.pi / 4.0)) - 2.0
    # arms so long that the terms with s/L vanish
    arm, radius, depth = 1e6, 0.005, 1.0
    bracket = 4.0 * math.pi * arm * dw.right_angle_wire(1.0, arm, radius, depth)
    constant = bracket - math.log(2.0 * arm / radius) - math.log(arm / depth)
    assert corner == pytest.approx(constant, abs=5e-5)


def test_dwight_two_rods_far_self_term_equals_single_rod() -> None:
    """For very wide spacing (s → ∞): R → 0.5 · R_single (parallel
    combination of two completely decoupled electrodes, no mutual
    term)."""
    L, a = 1.5, 0.005
    R_single = dw.rod(rho=100.0, length=L, radius=a)
    R_pair = dw.two_rods_far(rho=100.0, length=L, radius=a, spacing=10000.0)
    assert R_pair == pytest.approx(0.5 * R_single, rel=1e-3)


# ---------------------------------------------------------------------
# 2. Image backend vs. Dwight
# ---------------------------------------------------------------------


SOIL = gf.HomogeneousSoil(resistivity=100.0)
ENG = gf.create_engine(backend="image", segment_length=0.05)


@pytest.mark.parametrize(
    "L, wire_radius",
    [(1.5, 0.005), (3.0, 0.005), (1.5, 0.01)],
)
def test_image_rod_vs_dwight(L: float, wire_radius: float) -> None:
    """Driven rod: image backend must agree with Dwight to within 10 %."""
    world = gf.create_world(soil=SOIL)
    gf.create_electrode(
        world, "rod", name="g1", position=(0, 0, 0.0), length=L, wire_radius=wire_radius
    )
    gf.create_source(world, attached_to="g1", magnitude=1.0)
    Z = ENG.solve(world).cluster_impedance("g1")[0].real
    R_dw = dw.rod(rho=100.0, length=L, radius=wire_radius)
    rel = abs(Z - R_dw) / R_dw
    assert rel < 0.10, f"image {Z:.2f} Ω vs. Dwight {R_dw:.2f} Ω, Δ = {rel * 100:.1f} %"


@pytest.mark.parametrize(
    "spacing",
    [3.0, 5.0, 10.0],
)
def test_image_two_rods_vs_dwight(spacing: float) -> None:
    """Two parallel rods (galvanically connected, equal current per rod):
    cluster impedance of both rods in parallel must match Dwight's
    `two_rods_far`."""
    L, a = 1.5, 0.005
    world = gf.create_world(soil=SOIL)
    g1 = gf.create_electrode(
        world, "rod", name="g1", position=(0.0, 0.0, 0.0), length=L, wire_radius=a
    )
    g2 = gf.create_electrode(
        world, "rod", name="g2", position=(spacing, 0.0, 0.0), length=L, wire_radius=a
    )
    # Connect with a conductor → cluster impedance is the parallel
    # combination of both rods including mutual coupling.
    gf.create_conductor(world, name="l1", start=g1, end=g2)
    gf.create_source(world, attached_to=g1, magnitude=1.0)
    Z = ENG.solve(world).cluster_impedance("g1")[0].real

    R_dw = dw.two_rods_far(rho=100.0, length=L, radius=a, spacing=spacing)
    rel = abs(Z - R_dw) / R_dw
    assert rel < 0.10, (
        f"spacing={spacing}: image {Z:.2f} Ω vs. Dwight {R_dw:.2f} Ω, "
        f"Δ = {rel * 100:.1f} %"
    )


def test_image_buried_ring_vs_dwight() -> None:
    """Buried ring electrode against Dwight Eq. (29).

    Dwight's preconditions: d ≪ s ≪ D. We pick D = 4 m, d = 10 mm,
    depth = 0.5 m → s = 1.0 m.
    """
    D = 4.0
    radius = D / 2.0
    wire_radius = 0.005
    depth = 0.5

    world = gf.create_world(soil=SOIL)
    gf.create_electrode(
        world,
        "ring",
        name="g1",
        center=(0.0, 0.0, depth),
        radius=radius,
        wire_radius=wire_radius,
    )
    gf.create_source(world, attached_to="g1", magnitude=1.0)
    Z = ENG.solve(world).cluster_impedance("g1")[0].real

    R_dw = dw.buried_ring(
        rho=100.0, ring_diameter=D, wire_diameter=2 * wire_radius, depth=depth
    )
    rel = abs(Z - R_dw) / R_dw
    assert rel < 0.15, (
        f"ring electrode: image {Z:.2f} Ω vs. Dwight {R_dw:.2f} Ω, "
        f"Δ = {rel * 100:.1f} %"
    )


@pytest.mark.parametrize(
    "total_length, wire_radius, depth",
    [(10.0, 0.005, 0.5), (20.0, 0.005, 0.5), (10.0, 0.01, 1.0)],
)
def test_image_horizontal_wire_vs_dwight(
    total_length: float, wire_radius: float, depth: float
) -> None:
    """Buried straight horizontal wire (StripElectrode) vs. Dwight, Table I.

    Dwight's ``horizontal_wire`` formula uses the half-length ``L``
    (total length is ``2 L``). The image backend must agree to within
    10 % across a few aspect ratios.
    """
    world = gf.create_world(soil=SOIL)
    gf.create_electrode(
        world,
        "strip",
        name="g1",
        start=(-total_length / 2.0, 0.0, depth),
        end=(+total_length / 2.0, 0.0, depth),
        wire_radius=wire_radius,
    )
    gf.create_source(world, attached_to="g1", magnitude=1.0)
    Z = ENG.solve(world).cluster_impedance("g1")[0].real
    R_dw = dw.horizontal_wire(
        rho=100.0,
        length=total_length / 2.0,
        radius=wire_radius,
        depth=depth,
    )
    rel = abs(Z - R_dw) / R_dw
    assert rel < 0.10, f"strip {Z:.2f} Ω vs. Dwight {R_dw:.2f} Ω, Δ = {rel * 100:.1f} %"


@pytest.mark.parametrize("n_arms", [3, 4, 6, 8])
def test_image_n_point_star_vs_dwight(n_arms: int) -> None:
    """Star electrode (3/4/6/8) against Dwight Eqs. (23)–(26).

    ``n_arms`` equal horizontal wires of length ``L`` radiate from a
    common centre at depth ``t``; the image backend must agree with
    Dwight's closed-form n-point-star resistance to within 10 %.
    """
    L, a, depth = 5.0, 0.005, 0.5
    world = gf.create_world(soil=SOIL)
    gf.create_electrode(
        world,
        "star",
        name="g1",
        center=(0.0, 0.0, depth),
        n_arms=n_arms,
        arm_length=L,
        wire_radius=a,
    )
    gf.create_source(world, attached_to="g1", magnitude=1.0)
    Z = ENG.solve(world).cluster_impedance("g1")[0].real
    R_dw = dw.n_point_star(
        rho=100.0, arm_length=L, radius=a, depth=depth, n_arms=n_arms
    )
    rel = abs(Z - R_dw) / R_dw
    assert rel < 0.10, (
        f"star n={n_arms}: {Z:.2f} Ω vs. Dwight {R_dw:.2f} Ω, Δ = {rel * 100:.1f} %"
    )


# ---------------------------------------------------------------------
# 3. Engines vs. the printed numbers
# ---------------------------------------------------------------------

#: Dwight's wire: No. 4/0 (0.46 in thick), arms of 100 ft, 10 ft deep.
_WIRE = 0.23 * INCH
_ARM = 100.0 * FOOT
_DEPTH = 10.0 * FOOT


def _paper_world(case: str) -> gf.World:
    """World of one of the seven worked examples, 200,000 Ω·cm, 1 A into ``g1``."""
    world = gf.create_world(soil=gf.HomogeneousSoil(rho=2000.0))
    if case == "wire":
        gf.create_electrode(
            world,
            "strip",
            name="g1",
            start=(-_ARM, 0.0, _DEPTH),
            end=(_ARM, 0.0, _DEPTH),
            wire_radius=_WIRE,
        )
    elif case == "two wires":
        wires = [
            gf.create_electrode(
                world,
                "strip",
                name=f"g{k + 1}",
                start=(0.0, y, _DEPTH),
                end=(_ARM, y, _DEPTH),
                wire_radius=_WIRE,
            )
            for k, y in enumerate((0.0, 7.0 * FOOT))
        ]
        gf.create_conductor(world, name="bond", start=wires[0], end=wires[1])
    elif case == "right angle":
        gf.create_electrode(
            world,
            "polyline",
            name="g1",
            vertices=[(_ARM, 0.0, _DEPTH), (0.0, 0.0, _DEPTH), (0.0, _ARM, _DEPTH)],
            closed=False,
            wire_radius=_WIRE,
        )
    else:
        gf.create_electrode(
            world,
            "star",
            name="g1",
            center=(0.0, 0.0, _DEPTH),
            n_arms=int(case.split()[1]),
            arm_length=_ARM,
            wire_radius=_WIRE,
        )
    gf.create_source(world, attached_to="g1", magnitude=1.0)
    return world


@pytest.mark.parametrize(
    "case, printed, mom",
    [
        ("wire", 57.6, -0.004),
        ("two wires", 71.1, -0.010),
        ("right angle", 59.4, -0.007),
        ("star 3", 43.9, -0.015),
        ("star 4", 37.3, -0.027),
        ("star 6", 31.1, -0.055),
        ("star 8", 28.2, -0.080),
    ],
)
def test_engines_against_the_worked_examples(
    case: str, printed: float, mom: float
) -> None:
    """Dwight 1936, pp. 1323-1324: seven resistances printed to 0.1 Ω.

    ``image`` takes the even current of the paper and stays within 0.2 % of
    the printed values; ``mom`` lets the current vary along the wires and
    lies below them by what the even current costs.
    """
    world = _paper_world(case)
    z_image = (
        gf.create_engine(backend="image", segment_length=1.0)
        .solve(world)
        .cluster_impedance("g1")[0]
        .real
    )
    z_mom = (
        gf.create_engine(backend="mom", segment_length=1.0)
        .solve(world)
        .cluster_impedance("g1")[0]
        .real
    )
    assert z_image == pytest.approx(printed, abs=0.08)
    assert z_mom / printed - 1.0 == pytest.approx(mom, abs=2e-3)


def _rods(points: list[tuple[float, float]]) -> float:
    """Resistance of bonded rods, 3/4 in thick, 10 ft deep, in 100 Ω·m (``mom``)."""
    world = gf.create_world(soil=SOIL)
    rods = [
        gf.create_electrode(
            world,
            "rod",
            name=f"g{k + 1}",
            position=(x, y, 0.0),
            length=10.0 * FOOT,
            wire_radius=0.375 * INCH,
        )
        for k, (x, y) in enumerate(points)
    ]
    for k, rod in enumerate(rods[1:]):
        gf.create_conductor(world, name=f"bond{k}", start=rods[0], end=rod)
    gf.create_source(world, attached_to="g1", magnitude=1.0)
    engine = gf.create_engine(backend="mom", segment_length=0.25)
    return engine.solve(world).cluster_impedance("g1")[0].real


@pytest.mark.parametrize(
    "spacing_ft, printed",
    [
        (10.0, (0.88, 0.785, 0.73)),
        (20.0, (0.93, 0.867, 0.828)),
        (50.0, (0.97, 0.94, 0.92)),
    ],
)
def test_mom_groups_of_rods_against_figure_4(
    spacing_ft: float, printed: tuple[float, float, float]
) -> None:
    """Dwight 1936, figure 4 (p. 1323): two, three and four rods in parallel.

    The figure gives their conductance divided by that of as many rods
    standing alone, for a pair, a triangle and a square. The values are read
    off the curves, to about 0.005.
    """
    s = spacing_ft * FOOT
    groups = (
        [(0.0, 0.0), (s, 0.0)],
        [(0.0, 0.0), (s, 0.0), (0.5 * s, 0.5 * math.sqrt(3.0) * s)],
        [(0.0, 0.0), (s, 0.0), (s, s), (0.0, s)],
    )
    single = _rods([(0.0, 0.0)])
    for points, value in zip(groups, printed, strict=True):
        assert single / (len(points) * _rods(points)) == pytest.approx(value, abs=6e-3)


@pytest.mark.parametrize(
    "length, radius", [(10.0 * FOOT, 0.375 * INCH), (3.0, 0.008), (6.0, 0.01)]
)
def test_mom_rod_against_hallen(length: float, radius: float) -> None:
    """A rod against Hallén's expansion, Dwight 1936, Eq. (1), p. 1319.

    It holds for the true, uneven charge of a thin cylinder. With its image
    a rod of the length ``L`` is a cylinder of ``2 L``. The even current of
    Eq. (13) lies 0.5 to 0.7 % above it.
    """
    lam = math.log(2.0 * length / radius)
    bracket = lam - 0.306852 - 0.17753 / lam - 0.5519 / lam**2
    hallen = 100.0 / (2.0 * math.pi * length) * bracket
    world = gf.create_world(soil=SOIL)
    gf.create_electrode(
        world,
        "rod",
        name="g1",
        position=(0.0, 0.0, 0.0),
        length=length,
        wire_radius=radius,
    )
    gf.create_source(world, attached_to="g1", magnitude=1.0)
    for segment_length in (0.5, 0.25, 0.05):
        engine = gf.create_engine(backend="mom", segment_length=segment_length)
        z = engine.solve(world).cluster_impedance("g1")[0].real
        assert z == pytest.approx(hallen, rel=2e-3)
    even = dw.rod(rho=100.0, length=length, radius=radius)
    assert 0.005 < even / hallen - 1.0 < 0.008


# ---------------------------------------------------------------------
# 4. Consistency sanity checks
# ---------------------------------------------------------------------


def test_dwight_module_units_consistent() -> None:
    """Doubling ρ doubles R (every formula is linear in ρ)."""
    args = dict(rho=1.0, length=1.5, radius=0.005)
    R1 = dw.rod(**args)
    args["rho"] = 2.0
    R2 = dw.rod(**args)
    assert R2 == pytest.approx(2.0 * R1)


def test_dwight_rod_decreases_with_length() -> None:
    """Longer rod → lower grounding resistance."""
    R_short = dw.rod(rho=100, length=1.5, radius=0.005)
    R_long = dw.rod(rho=100, length=3.0, radius=0.005)
    assert R_long < R_short
