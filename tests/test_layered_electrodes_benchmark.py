"""Electrodes in two to eight layers against resistances printed in four articles.

* Dan et al., *Int. J. Electr. Power Energy Syst.* 126 (2021) 106586, Tables 1 to 4,
  pp. 2, 6 and 7: a wire, the electrode of a mast and a grid. Reference: the program
  CDEGS, as printed there.
* Dawalibi, Ma and Southey, *IEEE Trans. Power Delivery* 9(1), 1994, Tables 1 to 3,
  pp. 335 and 338, and pp. 336 and 337: two grids in three and six layers. The radius of
  the wires is not printed there but in Zou, Du and Zhou, *IEEE Trans. Magnetics* 51(3),
  2015, 7201204, who solve the same grids.
* Li et al., *IEEE Trans. Power Delivery* 21(3), 2006, Table I, p. 1270: a thick wire
  in two-layer soil. Reference: the values of Rancic et al. (1996), as printed there.
* Güemes and Hernando, *IEEE Trans. Power Delivery* 19(2), 2004, p. 598: a grid with
  six rods under a resistive surface layer, finite elements and a measurement.

All cases are solved at direct current.
"""

from __future__ import annotations

import math

import pytest

import groundfield as gf
from groundfield.solver import FemOptions


def _world(rhos, thicknesses) -> gf.World:
    """World with layers of ``rhos`` in Ω·m and ``thicknesses`` in m."""
    if len(rhos) == 2:
        soil = gf.TwoLayerSoil(rho_1=rhos[0], rho_2=rhos[1], h_1=thicknesses[0])
    else:
        below = (*thicknesses, None)
        soil = gf.MultiLayerSoil(
            layers=[
                gf.SoilLayer(rho=rho, h=h) for rho, h in zip(rhos, below, strict=True)
            ]
        )
    return gf.create_world(soil=soil)


def _resistance(world: gf.World, **options) -> float:
    """Resistance in Ω of the electrode ``E`` and everything bonded to it."""
    gf.create_source(world, attached_to="E", magnitude=1.0)
    engine = gf.create_engine(frequencies=[0.0], **options)
    return world.solve(engine).input_impedance()[0].real


def _grid(world: gf.World, size, meshes, depth: float, radius: float) -> None:
    gf.create_electrode(
        world,
        "grid_mesh",
        name="E",
        corner=(0.0, 0.0, depth),
        size=size,
        n_x=meshes[0],
        n_y=meshes[1],
        wire_radius=radius,
    )


# ---------------------------------------------------------------------
# Dan et al. (2021): 12 mm round steel, 0.8 m deep
# ---------------------------------------------------------------------

DAN_SOILS = {
    "A": ((100.0, 50.0), (2.0,)),
    "B": ((150.0, 500.0, 200.0, 50.0), (2.0, 1.5, 2.0)),
    "C": (
        (100.0, 550.0, 250.0, 190.0, 30.0, 900.0, 350.0, 50.0),
        (2.0, 10.0, 30.0, 130.0, 50.0, 350.0, 450.0),
    ),
}
DAN = {
    "wire": {"A": 12.19, "B": 21.98, "C": 20.41},
    "mast": {"A": 2.91, "B": 5.50, "C": 7.50},
    "grid": {"A": 2.61, "B": 5.40, "C": 8.08},
}


@pytest.mark.parametrize("soil", list(DAN_SOILS))
@pytest.mark.parametrize("electrode", list(DAN))
def test_wire_mast_and_grid_of_dan(electrode, soil) -> None:
    """``mom_sommerfeld`` within 0.6 % of CDEGS in two, four and eight layers.

    A wire of 10 m; a square of 5 m with an arm of 10 m from each corner outwards along
    the diagonal (the article prints the angle at one arm only); a grid of 12 m with
    nine meshes.
    """
    world, z, wire = _world(*DAN_SOILS[soil]), 0.8, {"wire_radius": 6e-3}
    if electrode == "wire":
        ends = {"start": (0.0, 0.0, z), "end": (10.0, 0.0, z)}
        gf.create_electrode(world, "strip", name="E", **ends, **wire)
    elif electrode == "grid":
        _grid(world, (12.0, 12.0), (3, 3), z, 6e-3)
    else:
        corners = [(0.0, 0.0, z), (5.0, 0.0, z), (5.0, 5.0, z), (0.0, 5.0, z)]
        gf.create_electrode(
            world, "polyline", name="E", vertices=corners, closed=True, **wire
        )
        for k, (x, y, _) in enumerate(corners):
            step = 10.0 / math.sqrt(2.0)
            far = (
                x + math.copysign(step, x - 2.5),
                y + math.copysign(step, y - 2.5),
                z,
            )
            gf.create_electrode(
                world, "strip", name=f"arm{k}", start=(x, y, z), end=far, **wire
            )
            gf.create_conductor(world, start="E", end=f"arm{k}")
    solved = _resistance(world, backend="mom_sommerfeld", segment_length=1.0)
    assert solved == pytest.approx(DAN[electrode][soil], rel=0.0075)


# ---------------------------------------------------------------------
# Dawalibi, Ma and Southey (1994): grids of 20 m, wires of 1 cm radius
# ---------------------------------------------------------------------

DAWALIBI_SOILS = {
    "a": ((2000.0, 100.0, 1000.0), (3.0, 3.0)),
    "b": ((50.0, 1000.0, 100.0), (3.0, 3.0)),
    "c": ((1000.0, 750.0, 500.0, 250.0, 150.0, 100.0), (2.0,) * 5),
    "d": ((100.0, 150.0, 250.0, 500.0, 750.0, 1000.0), (2.0,) * 5),
}


@pytest.mark.parametrize(
    ("soil", "depth", "meshes", "printed"),
    [
        ("a", 1.5, 2, 24.46),
        ("a", 1.5, 4, 19.40),
        # 2.65 and 2.57 kV on pp. 336 and 337; by Table 2 this grid takes 1000 A
        ("b", 0.1, 4, 2.65),
        ("b", 0.5, 4, 2.57),
        ("b", 1.5, 2, 2.57),
        ("b", 1.5, 4, 2.51),
        ("c", 1.0, 2, 12.95),
        ("c", 1.0, 4, 10.48),
        ("d", 1.0, 2, 7.01),
        ("d", 1.0, 4, 6.86),
    ],
)
def test_grids_of_dawalibi_in_the_top_layer(soil, depth, meshes, printed) -> None:
    """``mom_sommerfeld`` within 0.7 % for grids with 4 and 16 meshes."""
    world = _world(*DAWALIBI_SOILS[soil])
    _grid(world, (20.0, 20.0), (meshes, meshes), depth, 0.01)
    segment = 1.0 if depth < 1.0 else 2.0
    solved = _resistance(world, backend="mom_sommerfeld", segment_length=segment)
    assert solved == pytest.approx(printed, rel=0.0075)


@pytest.mark.slow
def test_a_grid_of_dawalibi_in_the_second_of_three_layers() -> None:
    """The 3-D ``fem`` takes the grids in deeper layers, this one within 0.4 %.

    ``mom_sommerfeld`` takes wires in the top layer only. The default mesh of the 3-D
    model is too large for 120 m of wire, so this one is coarser. Run once with it, the
    40 grids that the article has in deeper layers lie within 0.6 %.
    """
    pytest.importorskip("skfem")
    pytest.importorskip("pyamg")
    world = _world(*DAWALIBI_SOILS["b"])
    _grid(world, (20.0, 20.0), (2, 2), 4.5, 0.01)
    options = {"fem": FemOptions(source_radius=0.5, growth=1.0)}
    solved = _resistance(world, backend="fem", options=options)
    assert solved == pytest.approx(8.67, rel=0.0075)


# ---------------------------------------------------------------------
# Li et al. (2006): 20 m of wire with a radius of 0.16 m, 1 m deep
# ---------------------------------------------------------------------

#: resistivity in Ω·m below 2 m of 100 Ω·m: resistance in Ω
LI = {
    10.0: 2.526,
    20.0: 2.894,
    50.0: 3.870,
    100.0: 5.210,
    200.0: 7.266,
    500.0: 11.252,
    1000.0: 15.137,
}


@pytest.mark.parametrize("rho_2", list(LI))
def test_thick_wire_of_li(rho_2) -> None:
    """``mom`` lies 0.6 to 1.2 % below the reference.

    ``image_2layer`` with its even current lies 0.1 % below it over 10 Ω·m and up to
    2.3 % above it over 1000 Ω·m.
    """
    solved = {}
    for backend in ("mom", "image_2layer"):
        world = _world((100.0, rho_2), (2.0,))
        ends = {"start": (0.0, 0.0, 1.0), "end": (20.0, 0.0, 1.0)}
        gf.create_electrode(world, "strip", name="E", wire_radius=0.16, **ends)
        solved[backend] = _resistance(world, backend=backend, segment_length=1.0)
    assert 0.985 < solved["mom"] / LI[rho_2] < 0.997
    assert 0.997 < solved["image_2layer"] / LI[rho_2] < 1.025


# ---------------------------------------------------------------------
# Güemes and Hernando (2004): 22 Ω·m under 0.2 m of 3000 Ω·m
# ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("options", "upper"),
    [({"backend": "mom"}, 1.015), ({"backend": "image_2layer"}, 1.025)],
    ids=["mom", "image_2layer"],
)
def test_grid_with_rods_of_guemes(options, upper) -> None:
    """Between 0.988 Ω (from finite elements) and 1 Ω (measured), or close above.

    A frame of 12 m by 8 m with a middle wire, 0.6 m deep, and rods of 2 m at its six
    corners and ends. The article prints the diameter as 0.016 mm; 16 mm is meant. Where
    the rods begin is not said; here at the depth of the grid.
    """
    world = _world((3000.0, 22.0), (0.2,))
    _grid(world, (12.0, 8.0), (2, 1), 0.6, 8e-3)
    for k, (x, y) in enumerate((x, y) for x in (0.0, 6.0, 12.0) for y in (0.0, 8.0)):
        gf.create_electrode(
            world,
            "rod",
            name=f"rod{k}",
            position=(x, y, 0.6),
            length=2.0,
            wire_radius=8e-3,
        )
        gf.create_conductor(world, start="E", end=f"rod{k}")
    options = {"segment_length": 0.5, "image_max_terms": 2000, **options}
    assert 1.0 < _resistance(world, **options) / 0.988 < upper
