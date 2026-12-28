"""Mombello et al. (1996): a ring electrode in two, three and four layers.

The article solves a ring of 10 m radius, 1 m deep, with a wire radius of 5 mm in ten
soils of three or four layers, and once more in a two-layer soil that replaces each of
them (*Electric Power Systems Research* 37, 67-78, Tables 1 to 6). The tests have no
other published values for ``mom_sommerfeld`` in more than two layers; for ``fem`` there
are also the rods of :mod:`tests.benchmarks.test_published_networks`.

The article takes the potential at the upper edge of the wire, groundfield the mean
around it. That explains the differences of up to -0.03 % in the resistance.
"""

from __future__ import annotations

import warnings

import pytest

import groundfield as gf
from groundfield.solver import ExperimentalBackendWarning

#: Tables 1 and 2 (p. 72): resistivities of the layers in Ω·m, resistance in Ω that the
#: article calls exact. The first layer is 5 m thick, the second 15 m and, in the soils
#: of four layers, the third 20 m.
MULTI_LAYER = {
    "A": ((50, 500, 50, 500), 3.2026),
    "B": ((500, 50, 500, 50), 11.6948),
    "C": ((10, 50, 100, 500), 0.8883),
    "D": ((500, 100, 50, 10), 11.7020),
    "E": ((10, 20, 500, 1000), 0.8314),
    "F": ((1000, 500, 20, 10), 25.5074),
    "G": ((50, 200, 50, 20), 2.1964),
    "H": ((100, 20, 500), 2.9031),
    "I": ((50, 500, 50), 2.7945),
    "J": ((500, 50, 500), 12.1592),
}

#: Table 4 (p. 74): resistivity in Ω·m below 5 m of the first layer that gives the same
#: resistance. Tables 5 and 6 (p. 78): potential of the surface in V over the centre of
#: the ring and over its wire, for a ring at 10 kV in this soil.
EQUIVALENT = {
    "A": (302.975, 7519.6, 8169.6),
    "B": (73.605, 1840.9, 5026.6),
    "C": (160.068, 8309.4, 8677.8),
    "D": (74.087, 1846.5, 5029.6),
    "E": (129.857, 8175.4, 8587.7),
    "F": (295.302, 2605.3, 5436.1),
    "G": (108.377, 6098.2, 7338.0),
    "H": (56.791, 3628.6, 5985.5),
    "I": (208.497, 7079.6, 7904.1),
    "J": (105.381, 2193.0, 5215.2),
}

#: Table 3 (p. 73): two-layer soils from fits to a measured curve: resistivities in Ω·m,
#: thickness of the first layer in m, resistance in Ω. Case A is left out: 9.5430 Ω is
#: printed, but its three inputs give 5.467 Ω.
FITTED = {
    "B": (509.038, 86.189, 4.3987, 11.7697),
    "C": (13.515, 633.807, 14.7740, 0.9045),
    "D": (487.153, 26.018, 6.5560, 11.4047),
    "E": (0.519, 2011.460, 0.7821, 23.3210),
    "F": (952.361, 30.797, 11.2469, 24.8715),
    "G": (75.684, 16.607, 66.3554, 2.4730),
    "H": (68.176, 521.138, 57.6926, 2.5821),
    "I": (82.04, 148.383, 11.1209, 3.1263),
    "J": (549.126, 268.563, 1.9920, 13.9325),
}


def _solve(soil, backend: str, segment_length: float, **options) -> gf.FieldResult:
    """Solution of the ring at direct current, fed with 1 A."""
    world = gf.create_world(soil=soil)
    gf.create_electrode(
        world,
        "ring",
        name="ring",
        center=(0.0, 0.0, 1.0),
        radius=10.0,
        wire_radius=0.005,
    )
    gf.create_source(world, attached_to="ring", magnitude=1.0)
    engine = gf.create_engine(
        backend=backend, segment_length=segment_length, frequencies=[0.0], **options
    )
    return world.solve(engine)


def _resistance(result: gf.FieldResult) -> float:
    return result.input_impedance()[0].real


@pytest.mark.parametrize("backend", ["mom_sommerfeld", "fem"])
@pytest.mark.parametrize("case", list(MULTI_LAYER))
def test_ring_in_three_and_four_layers(case, backend) -> None:
    """Both engines lie 0.009 to 0.032 % below the ten printed resistances."""
    rhos, printed = MULTI_LAYER[case]
    upper = zip(rhos[:-1], (5.0, 15.0, 20.0), strict=False)
    layers = [gf.SoilLayer(rho=rho, h=h) for rho, h in upper]
    layers.append(gf.SoilLayer(rho=rhos[-1], h=None))
    soil = gf.MultiLayerSoil(layers=layers)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalBackendWarning)
        solved = _resistance(_solve(soil, backend, 0.25))
    assert -0.0004 < solved / printed - 1.0 < 0.0


@pytest.mark.parametrize("backend", ["image_2layer", "mom"])
@pytest.mark.parametrize("case", list(EQUIVALENT))
def test_ring_in_the_equivalent_two_layer_soil(case, backend) -> None:
    """Resistance within 0.05 %, potential of the surface within 0.06 %."""
    rhos, printed = MULTI_LAYER[case]
    rho_2, *potentials = EQUIVALENT[case]
    soil = gf.TwoLayerSoil(rho_1=rhos[0], rho_2=rho_2, h_1=5.0)
    result = _solve(soil, backend, 0.5)
    resistance = _resistance(result)
    assert resistance == pytest.approx(printed, rel=5e-4)
    surface = result.potential([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]]).real
    assert 1e4 * surface / resistance == pytest.approx(potentials, rel=6e-4)


@pytest.mark.parametrize("case", list(FITTED))
def test_ring_in_the_fitted_two_layer_soil(case) -> None:
    """Within 0.05 %; case E, with 0.5 over 2011 Ω·m, reads 0.21 % more.

    The ring of case E lies below a well conducting layer of 0.78 m. The potential at
    the upper edge of its wire is 0.25 % lower than the mean around it.
    """
    rho_1, rho_2, h_1, printed = FITTED[case]
    soil = gf.TwoLayerSoil(rho_1=rho_1, rho_2=rho_2, h_1=h_1)
    # Case C (|K| = 0.958) needs more image terms than the default of 300.
    solved = _resistance(_solve(soil, "image_2layer", 0.5, image_max_terms=400))
    assert solved == pytest.approx(printed, rel=2.5e-3 if case == "E" else 5e-4)
