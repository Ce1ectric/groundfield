"""Published earthing benchmarks: IEEE Std 80 Annex B, rods in three layers, line ends.

Three sets of values that groundfield did not help to compute:

* **IEEE Std 80-2013 Annex B, examples 1 to 4** — grids of 7 m meshes in
  400 Ω·m, 0.5 m deep, conductor diameter 10 mm, 1908 A. Reference: the
  computer program of EPRI TR-100622 as printed in the standard (resistance
  and corner-mesh voltage). Taken second-hand from the validation cases of
  the open-source program ``Earthing`` (github.com/manuvarkey/Earthing), which
  also gives the rod positions read from Figures B.3 and B.4.
* **Four rods through three layers** — finite-volume values tabulated in the
  tests of the open-source program ``Earthing_System`` (second-hand). The
  integral backends take one interface only, so the axisymmetric ``fem`` model
  answers here; the cases stand ready for a many-layer thin-wire kernel.
* **Two earthed lines over layered soil** — ``empymod`` 2.7.0 (Werthmüller
  2017, exact kernels of the layered half-space, 31 x 31 point bipoles,
  digital-filter transform of its default settings). The values are fixed
  here, so the test needs no ``empymod``.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

import groundfield as gf
from groundfield.solver._advisories import frequency_term
from groundfield.solver._layered import as_layer_stack

# ---------------------------------------------------------------------
# IEEE Std 80-2013 Annex B
# ---------------------------------------------------------------------

_PERIMETER_70 = (
    [(7.0 * k, 0.0) for k in range(10)]
    + [(70.0, 7.0 * k) for k in range(10)]
    + [(70.0 - 7.0 * k, 70.0) for k in range(10)]
    + [(0.0, 70.0 - 7.0 * k) for k in range(10)]
)


def _on(xs, ys) -> list[tuple[float, float]]:
    return [(float(x), float(y)) for y in ys for x in xs]


_B3_RODS = (
    _on((0, 7, 21, 35, 49, 63, 77, 84), (0, 63))
    + _on((0, 14, 28, 42, 56, 70, 84), (7, 56))
    + _on((0, 14, 70, 84), (21, 42))
)
_B4_RODS = (
    _on((0, 14, 28, 42, 56, 70), (0,))
    + _on((70,), (14,))
    + _on((42, 56, 70), (35,))
    + _on((35,), (42, 56, 70, 84, 98))
    + _on((0, 14, 28), (105,))
    + _on((0,), (14, 28, 42, 56, 70, 84))
)

#: grids (corner, size, nx, ny), rods, rod length, EPRI resistance in Ω, EPRI
#: corner-mesh voltage in V.
ANNEX_B = {
    "B-1": ([((0.0, 0.0), (70.0, 70.0), 10, 10)], [], 0.0, 2.67, 984.3),
    "B-2": (
        [((0.0, 0.0), (70.0, 70.0), 10, 10)],
        _PERIMETER_70[::2],
        7.5,
        2.52,
        756.2,
    ),
    "B-3": ([((0.0, 0.0), (84.0, 63.0), 12, 9)], _B3_RODS, 10.0, 2.28, 519.4),
    "B-4": (None, _B4_RODS, 7.5, 2.34, 742.9),
}
_FAULT_CURRENT = 1908.0


def _annex_b_world(example: str) -> gf.World:
    grids, rods, rod_length, _, _ = ANNEX_B[example]
    w = gf.create_world(soil=gf.HomogeneousSoil(rho=400.0))
    if grids is not None:
        for (x, y), size, n_x, n_y in grids:
            gf.create_electrode(
                w,
                "grid_mesh",
                name="G",
                corner=(x, y, 0.5),
                size=size,
                n_x=n_x,
                n_y=n_y,
                wire_radius=0.005,
            )
    else:  # the L shape of example 4, 1575 m of wire
        lines = [((7.0 * k, 0.0), (7.0 * k, 105.0)) for k in range(6)]
        lines += [((7.0 * k, 0.0), (7.0 * k, 35.0)) for k in range(6, 11)]
        lines += [((0.0, 7.0 * k), (70.0, 7.0 * k)) for k in range(6)]
        lines += [((0.0, 7.0 * k), (35.0, 7.0 * k)) for k in range(6, 16)]
        for k, (a, b) in enumerate(lines):
            gf.create_electrode(
                w,
                "strip",
                name="G" if k == 0 else f"G{k}",
                start=(*a, 0.5),
                end=(*b, 0.5),
                wire_radius=0.005,
            )
            if k:
                gf.create_conductor(w, start="G", end=f"G{k}")
    for k, (x, y) in enumerate(rods):
        gf.create_electrode(
            w,
            "rod",
            name=f"r{k}",
            position=(x, y, 0.5),
            length=rod_length,
            wire_radius=0.008,
        )
        gf.create_conductor(w, start="G", end=f"r{k}")
    gf.create_source(w, attached_to="G", magnitude=1.0)
    return w


@pytest.mark.parametrize(("backend", "bound"), [("image", 0.01), ("mom", 0.015)])
@pytest.mark.parametrize("example", list(ANNEX_B))
def test_ieee80_annex_b_grid_resistance(example, backend, bound) -> None:
    """Resistance of the four grids of Annex B against the EPRI program.

    Measured: ``image`` -0.13 / -0.51 / -0.06 / -0.10 %, ``mom`` -0.84 / -1.16
    / -0.93 / -0.94 % for examples 1 to 4 (the reference has two decimals, 0.2 %).
    The mesh voltages of the table are for information: the standard does not
    say where in the corner mesh the program evaluates them.
    """
    engine = gf.create_engine(backend=backend, segment_length=1.75)
    result = _annex_b_world(example).solve(engine)
    resistance = result.electrode_potentials["G"][0].real
    assert resistance == pytest.approx(ANNEX_B[example][3], rel=bound)


# ---------------------------------------------------------------------
# Rods through three layers
# ---------------------------------------------------------------------

#: resistivities in Ω·m, thicknesses, top depth, length, radius in m, value in Ω
ROD_IN_THREE_LAYERS = [
    ((300.0, 30.0, 3000.0), (1.0, 1.5), 0.3, 4.0, 0.008, 29.88514),
    ((50.0, 800.0, 20.0), (1.0, 2.0), 0.5, 6.0, 0.008, 5.419591),
    ((164.5, 71.6, 203.7), (1.2, 10.6), 0.0, 15.0, 0.008, 8.038),
    ((1000.0, 100.0, 10.0), (0.5, 2.0), 0.2, 5.0, 0.010, 3.285367),
]


@pytest.mark.parametrize("case", ROD_IN_THREE_LAYERS)
def test_rod_through_three_layers(case) -> None:
    """Axisymmetric ``fem`` against finite volumes (measured +0.03 … +0.08 %)."""
    rhos, thicknesses, top, length, radius, reference = case
    layers = [
        gf.SoilLayer(rho=rho, h=h)
        for rho, h in zip(rhos, (*thicknesses, None), strict=True)
    ]
    w = gf.create_world(soil=gf.MultiLayerSoil(layers=layers))
    gf.create_electrode(
        w,
        "rod",
        name="R",
        position=(0.0, 0.0, top),
        length=length,
        wire_radius=radius,
    )
    gf.create_source(w, attached_to="R", magnitude=1.0)
    result = w.solve(gf.create_engine(backend="fem"))
    assert result.input_impedance()[0].real == pytest.approx(reference, rel=2e-3)


# ---------------------------------------------------------------------
# Two earthed lines over layered soil: empymod
# ---------------------------------------------------------------------

#: (rho_1, rho_2) in Ω·m, h_1 in m, mutual impedance in Ω at 0.1 mHz, 50 Hz and
#: 1 kHz of two parallel earthed lines of 100 m, 50 m apart, 0.7 m deep.
EMPYMOD_LINES = [
    (
        (100.0, 1000.0),
        10.0,
        1.56472091,
        1.564819824 + 0.002730207j,
        1.573738553 + 0.047366315j,
    ),
    (
        (30.0, 1000.0),
        5.0,
        1.10135956,
        1.101464388 + 0.00210603j,
        1.111395245 + 0.034215268j,
    ),
    (
        (30.0, 200.0),
        10.0,
        0.39591991,
        0.396136717 + 0.002996984j,
        0.413075874 + 0.043501037j,
    ),
    (
        (1000.0, 30.0),
        10.0,
        0.12570957,
        0.126166961 + 0.005491714j,
        0.150820656 + 0.078209123j,
    ),
]


def _line_impedance_change(soil: gf.TwoLayerSoil) -> np.ndarray:
    """``Z(f) - Z(0)`` in Ω of the two lines from the public API, 50 Hz and 1 kHz."""
    w = gf.create_world(soil=soil)
    corners = {"A": (0, 0), "B": (100, 0), "C": (0, 50), "D": (100, 50)}
    for name, (x, y) in corners.items():
        gf.create_electrode(
            w, "ring", name=name, center=(x, y, 0.7), radius=0.6, wire_radius=0.005
        )
    gf.create_junction(w, name="J", position=(0, 0, 0.7))
    line = {"cross_section": 50e-6, "inductance_model": "neumann"}
    gf.create_conductor(w, name="l1", start="J", end="B", **line)
    # An open second line: 10 MΩ in series, its voltage read off its current.
    ohm = 1e7
    gf.create_conductor(
        w, name="l2", start="C", end="D", lumped_series_resistance_ohm=ohm, **line
    )
    gf.create_source(w, attached_to="J", return_to="A", magnitude=1.0)
    r = w.solve(gf.create_engine(frequencies=[1e-3, 50.0, 1000.0]))
    z = -np.asarray(r.electrode_currents["D"]) / np.asarray(r.electrode_currents["B"])
    return ohm * (z[1:] - z[0].real)


@pytest.mark.parametrize("case", EMPYMOD_LINES, ids=lambda c: f"{c[0]}")
def test_lines_over_layered_soil_against_empymod(case) -> None:
    """The per-length part and the term of the line ends add up to empymod.

    The solve holds the ends at direct current (finding 1 of the solver
    comparison of 2026-12, :class:`~groundfield.solver.GalvanicFrequencyWarning`);
    with ``frequency_term`` the change of the mutual impedance with frequency
    agrees within 2 % (rings of 0.6 m radius stand for the point ends). Without
    it the 1 kHz reactance over a conductive top layer is 1.8 to 2.7 times the
    true one.
    """
    rhos, h_1, direct, *at_frequency = case
    soil = gf.TwoLayerSoil(rho_1=rhos[0], rho_2=rhos[1], h_1=h_1)
    solved = _line_impedance_change(soil)
    stack = as_layer_stack(soil)
    for k, (f, z) in enumerate(zip((50.0, 1000.0), at_frequency, strict=True)):
        near, far = frequency_term([50.0, math.hypot(50.0, 100.0)], f, stack, 0.7)
        true = z - direct
        assert abs(solved[k] + 2.0 * (near - far) - true) <= 0.02 * abs(true)
        if rhos[0] < rhos[1] and f == 1000.0:
            assert solved[k].imag > 1.7 * true.imag
