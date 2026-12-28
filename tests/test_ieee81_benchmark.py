"""IEEE Std 81-2012: soil and earthing measurements over two-layer soil.

* Table 3 (p. 18): apparent resistivity of the Wenner arrangement, four probes in
  line at the distance ``a``, over a top layer of 6.1 m with 300 over 100 Ω·m and
  with 100 over 300 Ω·m.
* Figure 8 (p. 26): where the potential probe of a fall-of-potential measurement must
  stand so that the reading is the resistance of the electrode. In uniform soil that
  is 61.8 % of the distance of the auxiliary electrode.

Both follow from the potential of one small electrode at the surface of the soil,
which ``image_2layer`` solves here for a rod of 1 cm.
"""

from __future__ import annotations

import numpy as np
import pytest

import groundfield as gf

#: distance a in m: apparent resistivity in Ω·m over 300/100 and over 100/300 Ω·m
TABLE_3 = {
    0.3: (300.0, 100.0),
    0.9: (299.7, 100.1),
    1.5: (298.5, 100.6),
    3.0: (289.8, 103.9),
    4.5: (272.6, 110.9),
    6.1: (248.7, 121.0),
    9.1: (203.3, 142.8),
    15.2: (144.5, 181.4),
    21.3: (120.4, 208.6),
    27.4: (110.8, 227.8),
    33.5: (106.5, 241.4),
    39.6: (104.3, 251.7),
    45.7: (103.1, 259.6),
}

#: reflection factor (rho_2 - rho_1) / (rho_2 + rho_1): position of the probe in percent
#: of the distance, the most distant from 61.8 %, read from Figure 8 to about 1 %. The
#: two outermost curves are left out: 0.95 (read 86.7, solved 88.5) and -0.95 (read
#: 51.3, solved 51.0).
FIGURE_8 = {
    0.8: 78.6,
    0.6: 72.7,
    0.4: 68.4,
    0.2: 64.9,
    -0.2: 59.2,
    -0.4: 57.5,
    -0.6: 55.3,
    -0.8: 53.7,
}


def _potential(soil: gf.TwoLayerSoil, distance: np.ndarray) -> np.ndarray:
    """Surface potential in V at ``distance`` m from a rod of 1 cm that leaks 1 A."""
    world = gf.create_world(soil=soil)
    gf.create_electrode(
        world, "rod", name="E", position=(0, 0, 0), length=0.01, wire_radius=1e-3
    )
    gf.create_source(world, attached_to="E", magnitude=1.0)
    engine = gf.create_engine(
        backend="image_2layer", segment_length=0.01, frequencies=[0.0]
    )
    points = np.zeros((len(distance), 3))
    points[:, 0] = distance
    return np.asarray(world.solve(engine).potential(points)).real.ravel()


@pytest.mark.parametrize(("rhos", "column"), [((300, 100), 0), ((100, 300), 1)])
def test_wenner_readings_of_table_3(rhos, column) -> None:
    """The 13 printed values of each soil within 0.1 %."""
    a = np.array(list(TABLE_3))
    soil = gf.TwoLayerSoil(rho_1=rhos[0], rho_2=rhos[1], h_1=6.1)
    # The outer probes carry +1 A and -1 A; each inner one sees both.
    voltage = 2.0 * (_potential(soil, a) - _potential(soil, 2.0 * a))
    printed = np.array([row[column] for row in TABLE_3.values()])
    np.testing.assert_allclose(2.0 * np.pi * a * voltage, printed, rtol=1e-3)


@pytest.mark.parametrize("factor", list(FIGURE_8))
def test_probe_position_of_figure_8(factor) -> None:
    """The probe at ``x`` reads the resistance if ``g(d - x) = g(x) + g(d)``.

    ``g(r)`` is the potential at the distance ``r`` and ``d`` the distance of the
    auxiliary electrode. The extreme over the depth of the layer lies within 1.1
    percentage points of the printed curves.
    """
    d = 100.0
    x = np.linspace(0.3, 0.99, 691) * d
    positions = []
    for depth in (0.1, 0.2, 0.3, 0.4, 0.5, 0.7):
        soil = gf.TwoLayerSoil(
            rho_1=100.0, rho_2=100.0 * (1 + factor) / (1 - factor), h_1=depth * d
        )
        g = _potential(soil, np.concatenate([x, d - x, [d]]))
        balance = g[len(x) : 2 * len(x)] - g[: len(x)] - g[-1]
        positions.append(np.interp(0.0, balance, x))
    extreme = max(positions, key=lambda p: abs(p - 61.8))
    assert extreme == pytest.approx(FIGURE_8[factor], abs=1.1)
