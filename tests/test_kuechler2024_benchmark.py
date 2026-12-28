"""Küchler (2024): a fault in a cable network and the cables that lead away from it.

The dissertation (TU Dresden) computes how a medium-voltage cable couples into the PEN
conductors of the low-voltage network at the faulty substation. The whole fault current
returns through the earth, since the sheaths are earthed at one end only. The figures
give the potential of node 1, at the fault, for 1 A in Ω, at the first harmonics of
50 Hz.

All cases: soil of 100 Ω·m, 1500 m of medium-voltage cable to node 1, low-voltage cables
NAYY-J 4x150, and an earthing resistance with an inductance in series at every node.
The angle is the one between the medium-voltage cable and a strand of the low-voltage
network, 0° if the strand runs back beside the cable. Not stated there and assumed here:
0.206 Ω/km and 6.9 mm radius for the PEN conductor, and a depth of 0.8 m for all cables
(0.6 to 1.2 m change the potentials by less than 0.01 %).
"""

from __future__ import annotations

import math

import numpy as np
import pytest

import groundfield as gf

# The rod of 2 cm is shorter than a segment; it does not matter here.
pytestmark = pytest.mark.filterwarnings("ignore:resolution")

AREA = 150e-6
CABLE = {
    "wire_radius": math.sqrt(AREA / math.pi),
    "cross_section": AREA,
    "resistivity": 0.206e-3 * AREA,
    "inductance_model": "neumann",
}

#: Figure 5.4 (inputs in Table 5.1, p. 102): one strand of 300 m, 2 Ω + 0.1 mH at
#: node 1 and 1.5 Ω + 0.1 mH at its end. Angle: values at 50, 150, 250 and 350 Hz.
FIGURE_5_4 = {
    30: (0.875, 0.911, 0.972, 1.047),
    90: (0.885, 0.939, 1.024, 1.121),
    180: (0.889, 0.953, 1.048, 1.152),
}

#: Figure 5.13 (p. 113, inputs in Table 5.2, p. 108): two strands of 3 x 150 m,
#: 2 Ω + 0.1 mH at node 1 and 9 Ω + 0.6 mH at each of the other six. Angles of the two
#: strands: frequencies in Hz, values at nodes of this network.
FIGURE_5_13 = {
    # P13 is the far end of the strand beside the cable, node 4 of the dissertation.
    (0, 180): ((350.0,), {"N1": (0.853,), "P13": (1.285,)}),
    (90, 90): ((50.0, 350.0), {"N1": (0.867, 0.929)}),
}


def _network(strands, spans, length, at_node_1, elsewhere) -> gf.World:
    """Cable from S to N1 and strands of ``spans`` spans from N1, 1 A from S.

    ``strands`` holds angle, side and distance from the cable in m of each strand.
    """
    depth = 0.8
    world = gf.create_world(soil=gf.HomogeneousSoil(rho=100.0))
    gf.create_junction(world, name="S", position=(-1500.0, 0.0, depth))
    gf.create_junction(world, name="N1", position=(0.0, 0.0, depth))
    gf.create_conductor(world, start="S", end="N1", **CABLE)
    # The solver needs an electrode: a rod of 2 cm, 1.05 kΩ beside the 2 Ω of node 1.
    gf.create_electrode(
        world,
        "rod",
        name="E",
        position=(0.0, 0.0, depth),
        length=0.02,
        wire_radius=0.005,
    )
    gf.create_conductor(world, start="N1", end="E")
    earthed = [("N1", at_node_1)]
    for s, (angle, side, offset) in enumerate(strands, start=1):
        step = length * np.array(
            [-math.cos(math.radians(angle)), side * math.sin(math.radians(angle))]
        )
        previous = "N1"
        if offset:
            previous = f"Q{s}"
            gf.create_junction(world, name=previous, position=(0.0, offset, depth))
            gf.create_conductor(world, start="N1", end=previous)
        for k in range(1, spans + 1):
            x, y = k * step + (0.0, offset)
            gf.create_junction(world, name=f"P{s}{k}", position=(x, y, depth))
            gf.create_conductor(world, start=previous, end=f"P{s}{k}", **CABLE)
            previous = f"P{s}{k}"
            earthed.append((previous, elsewhere))
    for node, (resistance, inductance) in earthed:
        gf.create_source(
            world,
            kind="voltage",
            attached_to=node,
            magnitude=0.0,
            internal_resistance_ohm=resistance,
            internal_inductance_h=inductance,
            name=f"Z_{node}",
        )
    gf.create_source(world, attached_to="S", magnitude=1.0, name="fault")
    return world


def _potentials(world, frequencies, model="sommerfeld") -> dict[str, np.ndarray]:
    """Magnitude of the potential of every node in V."""
    engine = gf.create_engine(
        backend="image",
        segment_length=50.0,
        frequencies=list(frequencies),
        earth_inductive_model=model,
    )
    potentials = world.solve(engine).metadata["junction_potentials"]
    return {node: np.abs(values) for node, values in potentials.items()}


def _example_with_one_strand(angle: int) -> gf.World:
    return _network([(angle, 1, 0.0)], 1, 300.0, (2.0, 1e-4), (1.5, 1e-4))


HARMONICS = (50.0, 150.0, 250.0, 350.0)


@pytest.mark.parametrize("angle", list(FIGURE_5_4))
def test_one_strand_with_finite_lines(angle) -> None:
    """The default ``"sommerfeld"`` is within 0.2 %, at 30° and 50 Hz 0.4 %."""
    solved = _potentials(_example_with_one_strand(angle), HARMONICS)
    assert solved["N1"] == pytest.approx(FIGURE_5_4[angle], rel=5e-3)


@pytest.mark.parametrize("angle", [90, 180])
def test_one_strand_with_infinite_lines_or_a_mirror(angle) -> None:
    """``"carson_series"`` reads up to 2.8 % more, ``"perfect_mirror"`` up to 23 %."""
    world = _example_with_one_strand(angle)
    printed = np.array(FIGURE_5_4[angle])
    series = _potentials(world, HARMONICS, "carson_series")["N1"] / printed
    mirror = _potentials(world, HARMONICS, "perfect_mirror")["N1"] / printed
    assert np.all((series > 1.0) & (series < 1.03))
    assert np.all(mirror > series)
    assert mirror[-1] > 1.13


@pytest.mark.parametrize("angles", list(FIGURE_5_13))
def test_two_strands(angles) -> None:
    """Within 0.7 %, which is less than the figure can be read to (1 %)."""
    frequencies, printed = FIGURE_5_13[angles]
    strands = [
        (angle, side, float(side) if angle == 0 else 0.0)
        for angle, side in zip(angles, (1, -1), strict=True)
    ]
    world = _network(strands, 3, 150.0, (2.0, 1e-4), (9.0, 6e-4))
    solved = _potentials(world, frequencies)
    for node, values in printed.items():
        assert solved[node] == pytest.approx(values, rel=1e-2)
