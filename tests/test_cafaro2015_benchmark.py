"""Cafaro et al. (2015): stations, houses and pipes with a low-voltage neutral.

G. Cafaro et al., "Influence of LV neutral grounding on global earthing systems",
*IEEE 15th International Conference on Environment and Electrical Engineering*, 2015.
In 100 Ω·m lie 36 square ring electrodes and three water pipes. 100 A enter the ring of
station 21, first without and then with a neutral conductor that connects the rings of
the stations 2, 16 and 21 and 37 rods. Reference: Tables II and IV and Figure 6 of the
paper.

The side and depth of the rings, the length of the rods, the depth of the pipes and all
radii are printed. The positions and the lengths of the pipes and of the neutral are
read from Figure 3, which has no dimensions. The neutral is insulated from the soil: in
Figure 6 the rods and the rings of the stations take all the current that it carries.
Not printed, and taken here because it fits the printed values: the pipes are not bonded
where they cross, and the rods begin 0.5 m deep. Solved at direct current.
"""

from __future__ import annotations

import pytest

import groundfield as gf

RING_X = (22.5, 45.0, 67.5, 117.5, 140.0, 162.5, 212.5, 235.0, 257.5)
#: y in m: number of the rings from left to right
RINGS = {
    117.5: (1, 2, 3, 7, 8, 9, 13, 14, 15),
    95.0: (4, 5, 6, 10, 11, 12, 16, 17, 18),
    45.0: (19, 20, 21, 25, 26, 27, 31, 32, 33),
    22.5: (22, 23, 24, 28, 29, 30, 34, 35, 36),
}
STATIONS = (2, 16, 21)

#: nodes of the four rows of the neutral, joined at x = 80 m
NODE_X = (22.5, 45.0, 67.5, 80.0, 117.5, 140.0, 162.5, 212.5, 235.0, 257.5)
NODE_Y = (130.0, 82.5, 57.5, 10.0)
#: at three nodes the neutral runs to the ring of a station, 5 m away, not to a rod
AT_STATION = {(45.0, 130.0): 2, (212.5, 82.5): 16, (67.5, 57.5): 21}

PIPES = (
    ((0.0, 70.0, 1.0), (280.0, 70.0, 1.0)),
    ((92.5, 0.0, 1.3), (92.5, 140.0, 1.3)),
    ((187.5, 0.0, 1.3), (187.5, 140.0, 1.3)),
)


def _district(neutral: bool) -> gf.World:
    world = gf.create_world(soil=gf.HomogeneousSoil(rho=100.0))
    side = ((-7.5, -7.5), (7.5, -7.5), (7.5, 7.5), (-7.5, 7.5))
    for y, numbers in RINGS.items():
        for x, number in zip(RING_X, numbers, strict=True):
            gf.create_electrode(
                world,
                "polyline",
                name=f"ring{number}",
                vertices=[(x + dx, y + dy, 0.5) for dx, dy in side],
                closed=True,
                wire_radius=4e-3,
            )
    for k, (start, end) in enumerate(PIPES):
        gf.create_junction(world, position=start, name=f"pipe{k}a")
        gf.create_junction(world, position=end, name=f"pipe{k}b")
        gf.create_conductor(
            world,
            name=f"pipe{k}",
            start=f"pipe{k}a",
            end=f"pipe{k}b",
            wire_radius=0.05,
            resistivity=2e-7,
            cross_section=2e-7 * 1.555e3,  # 1.555 S km
            coupling_to_soil="galvanic",
            discretize_segment_length=5.0,
        )
    if neutral:
        _add_neutral(world)
    gf.create_source(world, attached_to="ring21", magnitude=100.0)
    return world


def _add_neutral(world: gf.World) -> None:
    """Rods and the neutral with 0.393 Ω/km.

    The reactance of 0.101 Ω/km is left out; it would turn the phases by 0.3° at most.
    """
    node = {}
    for y in NODE_Y:
        for x in NODE_X:
            if (x, y) in AT_STATION:
                node[x, y] = f"ring{AT_STATION[x, y]}"
                continue
            node[x, y] = f"rod_{x}_{y}"
            gf.create_electrode(
                world,
                "rod",
                name=node[x, y],
                position=(x, y, 0.5),
                length=1.5,
                wire_radius=0.01,
            )

    def connect(a, b) -> None:
        length = abs(a[0] - b[0]) + abs(a[1] - b[1])
        length += 5.0 * ((a in AT_STATION) + (b in AT_STATION))
        gf.create_conductor(
            world,
            start=node[a],
            end=node[b],
            wire_radius=3.99e-3,
            cross_section="from_radius",
            lumped_series_resistance_ohm=0.393e-3 * length,
        )

    for y in NODE_Y:
        for left, right in zip(NODE_X, NODE_X[1:], strict=False):
            connect((left, y), (right, y))
    for upper, lower in zip(NODE_Y, NODE_Y[1:], strict=False):
        connect((80.0, upper), (80.0, lower))


@pytest.mark.parametrize("backend", ["image", "mom"])
@pytest.mark.parametrize(
    ("neutral", "potentials", "ring", "transferred"),
    [
        (False, (19.6, 13.6, 379.2), 24, 18.70),
        (True, (84.5, 84.1, 86.2), 5, 35.01),
    ],
    ids=["rings and pipes", "with neutral"],
)
def test_stations_with_and_without_neutral(
    neutral, potentials, ring, transferred, backend
) -> None:
    """Potentials of the stations in V and the largest of the other rings in %.

    The latter is given in percent of station 21 and occurs at the printed ring. With
    the neutral also the currents that the rings of the stations leak: 18.3, 18.6 and
    18.4 A of 100 A. The limit of 1 % is the accuracy that the paper names for its own
    method. A rod is one segment here; in ``mom`` segments of 0.3 m lower the potentials
    and the currents with the neutral by 0.2 to 0.3 %.
    """
    engine = gf.create_engine(backend=backend, segment_length=1.5, frequencies=[0.0])
    result = _district(neutral).solve(engine)
    solved = [abs(result.electrode_potentials[f"ring{k}"][0]) for k in STATIONS]
    assert solved == pytest.approx(potentials, rel=0.01)

    share = {
        k: 100.0 * abs(result.electrode_potentials[f"ring{k}"][0]) / solved[-1]
        for k in range(1, 37)
        if k not in STATIONS
    }
    assert max(share, key=share.get) == ring
    assert share[ring] == pytest.approx(transferred, rel=0.01)
    if neutral:
        leaked = [abs(result.electrode_currents[f"ring{k}"][0]) for k in STATIONS]
        assert leaked == pytest.approx((18.3, 18.6, 18.4), rel=0.01)
