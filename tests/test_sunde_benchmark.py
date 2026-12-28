"""Layered soil, earthed wires and stars after Sunde, and Stefanesco's three layers.

E. D. Sunde, *Earth Conduction Effects in Transmission Systems* (Dover; the pages below
are those of this edition), prints

* the potential of a point source over any number of layers, Eqs. (2.46) and (2.47),
  p. 55. S. Stefanesco with C. and M. Schlumberger (*J. Phys. Radium* 1(4), 1930)
  gives the kernel of three layers, p. 136. Source and observer at the surface;
* the mutual impedance of two earthed wires on two layers at frequency: the part per
  length ``P``, Eq. (4.25), and the part of the earthed ends ``Q``, Eq. (4.26), p. 105.
  In homogeneous soil ``P`` has a closed form, Eq. (4.71), p. 123;
* resistances: stars, pp. 82 and 83, and electrodes in two-layer soil, p. 88.

The equations are evaluated as printed, with two exceptions: in Eq. (2.47) the
denominator of the lowest reflection factor is ``rho_(n-1) + rho_n`` (the book has
``rho_1`` for ``rho_n``), and displacement currents are left out. Sunde's reflection
factors have the opposite sign of those of groundfield and of Stefanesco.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.special import j0

import groundfield as gf
from groundfield.coupling.inductance import parallel_segments_mutual
from groundfield.coupling.sommerfeld_inductance import (
    LayeredEarth,
    _mixed_layer1_weight,
    _same_layer_weight,
    _vertical_wavenumbers,
    sommerfeld_pair_integral_homogeneous,
)
from groundfield.references.pollaczek import layered_effective_wavenumber
from groundfield.solver._frequency_term import _voltage
from groundfield.solver._layered import LayerStack, reflection_gamma

MU_0 = 4.0e-7 * math.pi

# ---------------------------------------------------------------------
# Direct current: a point source at the surface of layered soil
# ---------------------------------------------------------------------

#: resistivities in Ω·m, thicknesses in m
STACKS = [
    ((100.0, 1000.0), (2.0,)),
    ((100.0, 1000.0, 30.0), (2.0, 8.0)),
    ((1000.0, 20.0, 500.0), (1.0, 4.0)),
    ((100.0, 1000.0, 30.0, 400.0), (2.0, 3.0, 6.0)),
]


def _sunde_kernel(lam: np.ndarray, rhos, thicknesses) -> np.ndarray:
    """``k`` of Eqs. (2.46) and (2.47): ``Q(r) = rho_1 / (2 pi) int k J0(lam r) dlam``."""
    k = np.ones_like(lam)
    for m in range(len(rhos) - 2, -1, -1):
        mu = (rhos[m] - rhos[m + 1] * k) / (rhos[m] + rhos[m + 1] * k)
        decay = np.exp(-2.0 * lam * thicknesses[m])
        k = (1.0 - mu * decay) / (1.0 + mu * decay)
    return k


def _stefanesco_kernel(lam: np.ndarray, rhos, thicknesses) -> np.ndarray:
    """``theta`` of three layers, p. 136: ``Q = rho_1 / (2 pi) [1/r + 2 int theta J0]``."""
    k_1, k_2 = ((b - a) / (b + a) for a, b in zip(rhos, rhos[1:], strict=False))
    h_1, h_2 = np.cumsum(thicknesses)
    first, second = np.exp(-2.0 * lam * h_1), np.exp(-2.0 * lam * h_2)
    between = np.exp(-2.0 * lam * (h_2 - h_1))
    return (k_1 * first + k_2 * second) / (
        1.0 - k_1 * first - k_2 * second + k_1 * k_2 * between
    )


@pytest.mark.parametrize(("rhos", "thicknesses"), STACKS)
def test_reflection_coefficient_of_the_layers(rhos, thicknesses) -> None:
    """``(1 + G e) / (1 - G e)``, ``e = exp(-2 lam h_1)``, is Sunde's kernel."""
    lam = np.logspace(-5, 1, 200)
    stack = LayerStack(rhos=np.array(rhos), h=np.array(thicknesses))
    reflected = reflection_gamma(stack, lam) * np.exp(-2.0 * lam * thicknesses[0])
    kernel = (1.0 + reflected) / (1.0 - reflected)
    assert kernel == pytest.approx(_sunde_kernel(lam, rhos, thicknesses), rel=1e-12)
    if len(rhos) == 3:
        stefanesco = 1.0 + 2.0 * _stefanesco_kernel(lam, rhos, thicknesses)
        assert kernel == pytest.approx(stefanesco, rel=1e-12)


def _transfer_resistance(r: float, rhos, thicknesses) -> float:
    """``Q(r)`` in Ω by Gauss panels between 0 and the end of the kernel."""
    node, weight = np.polynomial.legendre.leggauss(20)
    end = 20.0 / thicknesses[0]
    step = min(0.5 * math.pi / r, 0.05 / sum(thicknesses))
    edges = np.linspace(0.0, end, int(end / step) + 2)
    half = 0.5 * np.diff(edges)[:, None]
    lam = (0.5 * (edges[1:] + edges[:-1])[:, None] + half * node).ravel()
    reflected = _sunde_kernel(lam, rhos, thicknesses) - 1.0
    integral = np.sum((half * weight).ravel() * reflected * j0(lam * r))
    return rhos[0] / (2.0 * math.pi) * (1.0 / r + integral)


@pytest.mark.parametrize(("rhos", "thicknesses"), STACKS[1:])
def test_potential_of_the_surface_around_an_electrode(rhos, thicknesses) -> None:
    """``mom_sommerfeld``: rods of 1 cm, 2 to 100 m from the one that leaks 1 A."""
    distances = [2.0, 5.0, 10.0, 20.0, 50.0, 100.0]
    layers = [
        gf.SoilLayer(rho=rho, h=h)
        for rho, h in zip(rhos, (*thicknesses, None), strict=True)
    ]
    world = gf.create_world(soil=gf.MultiLayerSoil(layers=layers))
    for k, x in enumerate([0.0, *distances]):
        gf.create_electrode(
            world,
            "rod",
            name=f"E{k}",
            position=(x, 0, 0),
            length=0.01,
            wire_radius=1e-3,
        )
    gf.create_source(world, attached_to="E0", magnitude=1.0)
    engine = gf.create_engine(
        backend="mom_sommerfeld", segment_length=0.01, frequencies=[0.0]
    )
    potentials = world.solve(engine).electrode_potentials
    solved = [potentials[f"E{k + 1}"][0].real for k in range(len(distances))]
    printed = [_transfer_resistance(r, rhos, thicknesses) for r in distances]
    np.testing.assert_allclose(solved, printed, rtol=1e-4)


# ---------------------------------------------------------------------
# At frequency: two earthed wires on two layers
# ---------------------------------------------------------------------


def _sunde_integrands(
    u: np.ndarray, omega: float, rhos, d: float, height: float = 0.0
) -> tuple[np.ndarray, np.ndarray]:
    """Factors of ``J0(u r) du`` in ``P`` and ``Q``, Eqs. (4.25) and (4.26).

    One wire lies on the surface, the other one at ``height``. No displacement
    currents: the propagation constant of the air is zero.
    """
    g_0, g_1, g_2 = 0.0, 1j * omega * MU_0 / rhos[0], 1j * omega * MU_0 / rhos[1]
    a_0, a_1, a_2 = u, np.sqrt(u**2 + g_1), np.sqrt(u**2 + g_2)
    e = np.exp(-2.0 * d * a_1)
    delta = (a_0 + a_1) * (a_1 + a_2) + (a_0 - a_1) * (a_1 - a_2) * e
    delta_1 = (a_0 * g_1 + a_1 * g_0) * (a_1 * g_2 + a_2 * g_1) + (
        a_0 * g_1 - a_1 * g_0
    ) * (a_1 * g_2 - a_2 * g_1) * e
    delta_2 = (a_0 + a_1) * (a_1 * g_2 + a_2 * g_1) + (a_0 - a_1) * (
        a_1 * g_2 - a_2 * g_1
    ) * e
    both = a_1 + a_2 + (a_1 - a_2) * e
    factor = 1j * omega * MU_0 / (2.0 * math.pi) * u * np.exp(-a_0 * height) / delta
    ends = 4.0 * (g_1 - g_2) * a_0 * a_1**2 * e + both * delta_2
    return factor * both, factor * ends / delta_1


@pytest.mark.parametrize(
    ("rhos", "d"),
    [
        ((100.0, 1000.0), 10.0),
        ((1000.0, 30.0), 5.0),
        ((30.0, 1000.0), 5.0),
        ((10.0, 1000.0), 40.0),
        ((100.0, 100.0), 3.0),
    ],
)
@pytest.mark.parametrize("frequency", [50.0, 1.0e3, 1.0e5])
def test_two_layers_at_frequency(rhos, d, frequency) -> None:
    """The part per length and the part of the ends of the default earth models.

    ``P`` is the kernel of ``earth_inductive_model="sommerfeld"`` and the transverse
    electric part of ADR-0017. It also follows from the effective wavenumber of the
    layers in ``references.pollaczek``. ``Q`` is the leakage part ``K(r; omega)`` of
    ADR-0017, which ``earth_galvanic_model="frequency"`` puts in the place of
    ``K(r; 0)``. In the last check one wire is 8 m above the ground.
    """
    omega = 2.0 * math.pi * frequency
    lam = np.logspace(-7, 2, 300)
    per_length, ends = _sunde_integrands(lam, omega, rhos, d)

    electric = _voltage(lam, omega, rhos, (d,), 0.0, magnetic=True)
    magnetic = _voltage(lam, omega, rhos, (d,), 0.0, magnetic=False)
    assert np.abs(electric * lam / (2.0 * math.pi) / per_length - 1.0).max() < 1e-13
    ours = (magnetic - electric) / (2.0 * math.pi * lam)
    assert np.abs(ours / ends - 1.0).max() < 5e-9

    earth = LayeredEarth(rhos=rhos, thicknesses=(d,))
    u = _vertical_wavenumbers(lam, omega, earth)
    scale = 1j * omega * MU_0 / (4.0 * math.pi)
    direct = lam / u[1] + _same_layer_weight(lam, u, earth, 1, 0.0, 0.0)
    assert np.abs(scale * direct / per_length - 1.0).max() < 1e-13
    layers = np.array(
        [layered_effective_wavenumber(x, *rhos, d, omega) for x in lam.tolist()]
    )
    ours = 2.0 * scale * lam / (lam + layers)
    assert np.abs(ours / per_length - 1.0).max() < 1e-13
    overhead = _sunde_integrands(lam, omega, rhos, d, height=8.0)[0]
    ours = scale * _mixed_layer1_weight(lam, u, earth, 0.0, 8.0)
    np.testing.assert_allclose(ours, overhead, rtol=1e-12, atol=0.0)


@pytest.mark.parametrize(("length", "distance"), [(30.0, 3.0), (100.0, 50.0)])
def test_two_parallel_wires_on_homogeneous_soil(length, distance) -> None:
    """The double integral of ``P``, Eq. (4.71), at 1 kHz in 100 Ω·m.

    groundfield adds the integral of Neumann, Eq. (4.76), and the earth return; its
    wires lie 0.01 mm deep.
    """
    omega, rho = 2.0e3 * math.pi, 100.0
    gamma = np.sqrt(1j * omega * MU_0 / rho)
    node, weight = np.polynomial.legendre.leggauss(300)
    s, w = 0.5 * length * (node + 1.0), 0.5 * length * weight
    x = gamma * np.hypot(s[:, None] - s, distance)
    p = 1j * omega * MU_0 * gamma / (2.0 * math.pi)
    p = p * (1.0 - (1.0 + x) * np.exp(-x)) / x**3
    printed = w @ p @ w

    z = 1e-5
    solved = 1j * omega * parallel_segments_mutual(length, distance)
    solved += sommerfeld_pair_integral_homogeneous(
        np.array([0.0, 0.0, z]),
        np.array([length, 0.0, z]),
        np.array([0.0, distance, z]),
        np.array([length, distance, z]),
        omega=omega,
        sigma_earth=1.0 / rho,
        image="none",
    )
    assert solved == pytest.approx(printed, rel=1e-5)


# ---------------------------------------------------------------------
# Printed resistances
# ---------------------------------------------------------------------


def _resistance(world: gf.World, name: str, **options) -> float:
    """Resistance in Ω of the electrode ``name``."""
    gf.create_source(world, attached_to=name, magnitude=1.0)
    engine = gf.create_engine(frequencies=[0.0], **options)
    return world.solve(engine).input_impedance()[0].real


#: number of arms: resistance in Ω in 100 Ω·m for arms of 3, 6, 15, 30 and 60 m, 0.3 m
#: deep, radius 0.125 cm
STARS = {
    1: (47.0, 27.0, 12.8, 7.1, 3.9),
    2: (27.0, 15.4, 7.1, 3.9, 2.15),
    3: (21.0, 11.6, 5.4, 2.9, 1.55),
    4: (18.0, 10.0, 4.5, 2.4, 1.3),
    6: (15.5, 8.4, 3.65, 2.0, 1.05),
    8: (14.5, 7.7, 3.3, 1.75, 0.92),
    12: (13.6, 7.1, 3.0, 1.57, 0.81),
}
#: the stars with arms of 30 m by ``mom`` with segments of 1 m
STARS_MOM = {1: 7.08, 2: 3.90, 3: 2.88, 4: 2.37, 6: 1.86, 8: 1.61, 12: 1.36}


def _star_formula(arms: int, length: float) -> float:
    """Eqs. (3.41) and (3.42), p. 82, for the stars of the table: resistance in Ω."""
    sines = [math.sin(math.pi * m / arms) for m in range(1, arms)]
    crowding = sum(math.log((1.0 + sine) / sine) for sine in sines)
    radius = math.sqrt(2.0 * 1.25e-3 * 0.3)  # stands for a wire 0.3 m deep
    bracket = math.log(2.0 * length / radius) - 1.0 + crowding
    return 100.0 * bracket / (arms * math.pi * length)


def _star(arms: int, length: float) -> gf.World:
    """Star ``E`` in 100 Ω·m, for one arm a strip."""
    world = gf.create_world(soil=gf.HomogeneousSoil(rho=100.0))
    wire = {"name": "E", "wire_radius": 1.25e-3}
    if arms == 1:
        line = {"start": (0.0, 0.0, 0.3), "end": (length, 0.0, 0.3)}
        gf.create_electrode(world, "strip", **line, **wire)
    else:
        star = {"center": (0.0, 0.0, 0.3), "arm_length": length, "n_arms": arms}
        gf.create_electrode(world, "star", **star, **wire)
    return world


@pytest.mark.filterwarnings("ignore::groundfield.solver.LongElectrodeWarning")
@pytest.mark.parametrize("arms", list(STARS))
def test_stars_of_page_83(arms) -> None:
    """``image`` within 2.5 % for arms of 15 to 60 m, with the even current of the book.

    The text calls the 0.125 cm a diameter, but the numbers fit only that radius. The
    equation behind the table holds for a depth that is small against the length of the
    arms: for arms of 3 and 6 m ``image`` lies up to 7.6 % below the table. ``mom`` lets
    the current crowd towards the tips and lies below ``image``, at 30 m by 0.5 % for
    one arm and 11 % for twelve.
    """
    for length, printed in zip((3.0, 6.0, 15.0, 30.0, 60.0), STARS[arms], strict=True):
        assert _star_formula(arms, length) == pytest.approx(printed, rel=0.025)
        even = _resistance(_star(arms, length), "E", backend="image")
        assert (0.92 if length < 15.0 else 0.975) < even / printed < 1.025
    options = {"backend": "mom", "segment_length": 1.0}
    uneven = _resistance(_star(arms, 30.0), "E", **options)
    assert uneven == pytest.approx(STARS_MOM[arms], abs=0.01)


@pytest.mark.parametrize(
    "options",
    [
        {"backend": "image_2layer"},
        {"backend": "mom", "segment_length": 1.0},
        {"backend": "mom_sommerfeld", "segment_length": 1.0},
    ],
    ids=lambda o: o["backend"],
)
def test_wires_and_pipe_in_two_layers_of_page_88(options) -> None:
    """5 m of 10 000 Ω·m over 100 Ω·m: 170 Ω for 150 m of wire, about 18 Ω for a pipe.

    The wire of 0.2 cm radius lies in the surface. groundfield takes no such wire; one of
    half the radius, 0.2 cm deep, has the same mean potential (groundfield reads 0.2 %
    less, because it takes the distance to the image beside the wire). The pipe has 5 cm
    diameter and reaches 10 m deep, half of it in the lower layer. The page also names
    about 120 Ω for the wire 0.3 m deep. Its own Eq. (3.51) gives 109 Ω for that; this
    value is compared.
    """
    options = {"image_max_terms": 1000, **options}
    soil = gf.TwoLayerSoil(rho_1=1.0e4, rho_2=100.0, h_1=5.0)
    world = gf.create_world(soil=soil)
    line = {"start": (0.0, 0.0, 2e-3), "end": (150.0, 0.0, 2e-3)}
    gf.create_electrode(world, "strip", name="wire", wire_radius=1e-3, **line)
    assert _resistance(world, "wire", **options) == pytest.approx(170.0, rel=0.01)
    world = gf.create_world(soil=soil)
    line = {"start": (0.0, 0.0, 0.3), "end": (150.0, 0.0, 0.3)}
    gf.create_electrode(world, "strip", name="wire", wire_radius=2e-3, **line)
    assert _resistance(world, "wire", **options) == pytest.approx(109.0, rel=0.02)
    world = gf.create_world(soil=soil)
    gf.create_electrode(
        world, "rod", name="pipe", position=(0, 0, 0), length=10.0, wire_radius=0.025
    )
    assert _resistance(world, "pipe", **options) == pytest.approx(18.0, rel=0.02)
