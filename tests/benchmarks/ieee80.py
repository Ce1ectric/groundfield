"""Grids and printed results of IEEE Std 80-2013, Annexes B, G and H.

All numbers are those of the standard itself (IEEE Std 80-2013 with
Corrigendum 1-2015); the page numbers are the printed ones. Nothing here solves
anything: the module holds the geometry, the printed results and the points at
which the standard evaluates its voltages.

* **Annex B** (pp. 129-145): six examples with the results of the computer
  program of EPRI TR-100622. The conductor is 10 mm thick. The standard does not
  give the diameter of the rods of examples 2 to 4 and 6; 16 mm is an assumption
  (:data:`ROD_B`). Neither does it say where the program evaluates the voltages of
  examples 1 to 4.
* **Annex G** (pp. 188-193): potentials over model grids in an electrolytic tank, which
  Koch published in 1950. The four regular grids are used. The fifth one, of which one
  quarter has 16 meshes, is left out: Figure G.8 draws a wire between its two lower
  quarters, Figure G.7 does not.
* **Annex H** (pp. 195-208): two soil measurements and six grids with the results
  of CDEGS and WinIGS. Its conductor is "2/0" copper and its rods are
  "5/8 in (nominal)" without a diameter. 10.5 mm is the stranded 2/0 conductor of
  p. 131. 14.22 mm is the one diameter that reproduces, with Eq. (51), the
  apparent resistivities of all 26 readings of Table H.3.

Conventions: SI units, origin in the lower left corner of the grid, ``z`` positive
into the soil. The grids of Annexes B and H lie 0.5 m deep, those of Annex G one
wire radius; probes, driven rod and fence posts start at the surface.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np

import groundfield as gf

__all__ = [
    "ANNEX_B",
    "ANNEX_H",
    "DRIVEN_ROD",
    "FOUR_PROBE",
    "GRID_CURRENT_B",
    "GRID_CURRENT_H",
    "KOCH",
    "annex_b_results",
    "annex_b_world",
    "annex_g_results",
    "annex_g_world",
    "annex_h_results",
    "annex_h_world",
    "potential",
    "step_voltage",
    "touch_voltage",
]

Point = tuple[float, float]
Wire = tuple[Point, Point]

DEPTH = 0.5
#: wire and rod radii in m (see the module docstring for the assumptions)
WIRE_B, ROD_B, ROD_B5 = 0.005, 0.008, 0.00635
WIRE_H, ROD_H, POST_H = 0.5 * 10.5e-3, 0.5 * 14.22e-3, 0.5 * 0.051
#: grid currents in A: 0.6 x 3180 A (p. 133) and the value of all tables of Annex H
GRID_CURRENT_B, GRID_CURRENT_H = 1908.0, 744.8
#: two-layer soils of Annex H: 300/100 and 100/300 Ω·m, 20 ft thick
H_1 = 6.096

# ---------------------------------------------------------------------
# Printed results
# ---------------------------------------------------------------------

#: Annex B: total length L_T in m, area in m², resistance in Ω of Eq. (57) and of the
#: EPRI program; voltages of the program in V at 1908 A for B-1 to B-4 and as a
#: fraction of the potential rise for B-5 and B-6: touch voltage in the corner mesh,
#: largest touch voltage in an inner mesh (B-6), step voltage over the corner.
ANNEX_B: dict[str, dict[str, float]] = {
    "B-1": dict(L_T=1540, A=4900, hand=2.78, R_g=2.67, touch=984.3),
    "B-2": dict(L_T=1690, A=4900, hand=2.75, R_g=2.52, touch=756.2, step=459.1),
    "B-3": dict(L_T=2039, A=5292, hand=2.62, R_g=2.28, touch=519.4, step=349.7),
    "B-4": dict(L_T=1755, A=4900, hand=2.74, R_g=2.34, touch=742.9, step=441.8),
    "B-5": dict(R_g=1.353, touch=0.4966, step=0.1833),
    "B-6": dict(L_T=1876, A=8361.3, hand=1.61, R_g=1.416, touch=0.0929, inner=0.1708),
}

#: Annex G, Koch's square grids in uniform soil with 1, 4, 16 and 64 meshes (key: meshes
#: per side): potential over the centres of the meshes in percent of the potential of
#: the grid, for one quarter of the grid, the first value at its corner.
KOCH: dict[int, list[list[float]]] = {
    1: [[36]],
    2: [[55]],
    4: [[70, 77], [77, 80]],
    8: [[80, 83, 85, 86], [83, 87, 88, 88], [85, 88, 88, 89], [86, 88, 89, 89]],
}
#: side of the grid and radius of its wire in m, scaled up from 120 mm and 0.1 mm
SIDE_G, WIRE_G = 13.8, 0.0115

#: Annex H, Tables H.5 to H.10: resistance in Ω, potential rise and voltages in V.
#: T1 centre of the corner mesh (grids 5 and 6: largest value inside), T2 above the
#: corner, T3 largest value on the diagonal, T4 above the corner of the fence
#: conductor against the fence, S1 and S2 one metre outwards on the diagonal from the
#: corner of the grid and of the fence conductor. The values of ETAP differ from both
#: other programs by up to 18 % and are left out, except for grid 5, where the WinIGS
#: line repeats them. The step voltages of grid 6 are left out as well: text and figure
#: define them differently.
ANNEX_H: dict[int, dict[str, dict[str, float]]] = {
    1: {
        "CDEGS": dict(R_g=1.0, GPR=743.9, T1=194.9, T2=147.4, T3=202.7, S1=89.3),
        "WinIGS": dict(R_g=1.0, GPR=744.9, T1=196.3, T2=151.2, T3=203.4, S1=88.7),
    },
    2: {
        "CDEGS": dict(R_g=0.917, GPR=682.8, T1=145.4, T2=85.8, T3=149.6, S1=70.7),
        "WinIGS": dict(R_g=0.919, GPR=684.8, T1=146.9, T2=91.0, T3=151.3, S1=71.5),
    },
    3: {
        "CDEGS": dict(R_g=0.97, GPR=719.5, T1=261.0, T2=128.1, T3=262.5, S1=101.9),
        "WinIGS": dict(R_g=0.972, GPR=723.8, T1=264.5, T2=136.3, T3=266.2, S1=103.5),
    },
    4: {
        "CDEGS": dict(
            R_g=0.96, GPR=717.9, T1=259.7, T2=127.1, T3=261.1, S1=97.4,
            T4=51.1, S2=38.1, grid_to_fence=309.2,
        ),
        "WinIGS": dict(
            R_g=0.97, GPR=722.6, T1=263.6, T2=130.1, T3=264.9, S1=97.0,
            T4=49.9, S2=37.4, grid_to_fence=312.4,
        ),
    },
    5: {
        "CDEGS": dict(R_g=0.81, GPR=602.7, T1=131.6, S1=83.0),
        "ETAP": dict(R_g=0.81, GPR=606.4, T1=138.1, S1=90.7),
    },
    6: {
        "CDEGS": dict(R_g=1.42, GPR=1054.4, T1=134.4),
        "WinIGS": dict(R_g=1.43, GPR=1063.1, T1=136.6),
    },
}  # fmt: skip

#: Table H.1, four probes in line at equal distances: distance in m, resistance in Ω
#: over 300/100 and over 100/300 Ω·m.
FOUR_PROBE = (
    (0.3048, 109.38, 36.46),
    (0.9144, 48.84, 16.32),
    (1.524, 30.40, 10.25),
    (3.048, 15.01, 5.40),
    (4.572, 9.42, 3.86),
    (6.096, 6.48, 3.16),
    (9.144, 3.52, 2.49),
    (15.24, 1.50, 1.90),
    (21.336, 0.90, 1.56),
    (27.432, 0.64, 1.32),
    (33.528, 0.51, 1.15),
    (39.624, 0.42, 1.01),
    (45.72, 0.36, 0.90),
)

#: Table H.3, driven rod: length in m, resistance in Ω over 300/100 and 100/300 Ω·m.
DRIVEN_ROD = (
    (0.3048, 647.6, 218.3),
    (0.9144, 270.6, 92.68),
    (1.524, 177.1, 61.52),
    (3.048, 97.63, 35.13),
    (4.572, 67.85, 25.43),
    (6.096, 50.82, 20.63),
    (9.144, 21.77, 18.22),
    (15.24, 10.91, 14.58),
    (21.336, 7.41, 12.16),
    (27.432, 5.64, 10.42),
    (33.528, 4.57, 9.13),
    (39.624, 3.84, 8.12),
    (45.72, 3.32, 7.31),
)


# ---------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------


def _at(xs: Iterable[float], ys: Iterable[float]) -> list[Point]:
    """All points ``(x, y)`` of two sets of coordinates."""
    ys = tuple(ys)
    return [(float(x), float(y)) for x in xs for y in ys]


def _rim(side: float, n: int) -> list[Point]:
    """The ``4 n`` points that divide the sides of a square into ``n`` parts."""
    s = [side * k / n for k in range(n)]
    return (
        [(x, 0.0) for x in s]
        + [(side, y) for y in s]
        + [(side - x, side) for x in s]
        + [(0.0, side - y) for y in s]
    )


def _lattice(xs: Sequence[float]) -> list[Wire]:
    """Wires of a square grid with conductors at ``xs``, cut at the crossings."""
    out: list[Wire] = []
    for x in xs:
        for a, b in zip(xs, xs[1:], strict=False):
            out += [((x, a), (x, b)), ((a, x), (b, x))]
    return out


#: L shape of example B-4 and of grid 5: 7 m meshes, two arms of 35 m width
_L_SHAPE: list[Wire] = (
    [((7.0 * k, 0.0), (7.0 * k, 105.0)) for k in range(6)]
    + [((7.0 * k, 0.0), (7.0 * k, 35.0)) for k in range(6, 11)]
    + [((0.0, 7.0 * k), (70.0, 7.0 * k)) for k in range(6)]
    + [((0.0, 7.0 * k), (35.0, 7.0 * k)) for k in range(6, 16)]
)
_L_RODS = (
    _at(range(0, 71, 14), (0,))
    + _at((70,), (14,))
    + _at((42, 56, 70), (35,))
    + _at((35,), range(42, 99, 14))
    + _at((0, 14, 28), (105,))
    + _at((0,), range(14, 85, 14))
)
#: outer corners of the L shape with the signs of the outward direction
_L_CORNERS: dict[Point, Point] = {
    (0, 0): (-1, -1),
    (70, 0): (1, -1),
    (70, 35): (1, 1),
    (35, 105): (1, 1),
    (0, 105): (-1, 1),
}
_B3_RODS = (
    _at((0, 7, 21, 35, 49, 63, 77, 84), (0, 63))
    + _at(range(0, 85, 14), (7, 56))
    + _at((0, 14, 70, 84), (21, 42))
)
#: example B-6: spacings of 10, 30, 40 and 70 ft, mirrored
_B6_LINES = [0.0, 3.048, 12.192, 24.384, 45.72, 67.056, 79.248, 88.392, 91.44]
_B6_RODS = _at(_B6_LINES[::2], _B6_LINES[::2])


class _Net:
    """One bonded electrode made of wires and rods; ``name`` is its first wire."""

    def __init__(self, world: gf.World, name: str) -> None:
        self.world, self.name, self._n = world, name, 0

    def _bond(self, **geometry: object) -> None:
        name = self.name if self._n == 0 else f"{self.name}-{self._n}"
        gf.create_electrode(self.world, name=name, **geometry)  # type: ignore[arg-type]
        if self._n:
            gf.create_conductor(self.world, start=self.name, end=name)
        self._n += 1

    def square(self, size: Point, n_x: int, n_y: int, radius: float) -> None:
        self._bond(
            kind="grid_mesh",
            corner=(0.0, 0.0, DEPTH),
            size=size,
            n_x=n_x,
            n_y=n_y,
            wire_radius=radius,
        )

    def wires(self, wires: Iterable[Wire], radius: float) -> None:
        for a, b in wires:
            self._bond(
                kind="strip", start=(*a, DEPTH), end=(*b, DEPTH), wire_radius=radius
            )

    def rods(
        self, places: Iterable[Point], length: float, radius: float, top: float = DEPTH
    ) -> None:
        for x, y in places:
            self._bond(
                kind="rod", position=(x, y, top), length=length, wire_radius=radius
            )


def _two_layers(rho_1: float, rho_2: float, h_1: float) -> gf.TwoLayerSoil:
    return gf.TwoLayerSoil(rho_1=rho_1, rho_2=rho_2, h_1=h_1)


def annex_b_world(
    example: str,
    *,
    wire_radius: float = WIRE_B,
    rod_radius: float | None = None,
    rods_to_interface: bool = False,
) -> gf.World:
    """World of an example of Annex B, electrode ``"G"``, 1 A into the grid.

    Parameters
    ----------
    example
        ``"B-1"`` to ``"B-6"``.
    wire_radius
        Radius of the grid conductor in m.
    rod_radius
        Radius of the rods in m; default :data:`ROD_B`, for ``"B-5"`` the printed
        :data:`ROD_B5`.
    rods_to_interface
        Only ``"B-5"``: end the rods 2 cm above the layer interface instead of
        9.144 m below the grid.
    """
    if rod_radius is None:
        rod_radius = ROD_B5 if example == "B-5" else ROD_B
    world = gf.create_world(
        soil=_two_layers(300.0, 100.0, 4.572)
        if example == "B-5"
        else gf.HomogeneousSoil(rho=300.0 if example == "B-6" else 400.0)
    )
    net = _Net(world, "G")
    if example in ("B-1", "B-2"):
        net.square((70.0, 70.0), 10, 10, wire_radius)
        if example == "B-2":
            net.rods(_rim(70.0, 5), 7.5, rod_radius)
    elif example == "B-3":
        net.square((84.0, 63.0), 12, 9, wire_radius)
        net.rods(_B3_RODS, 10.0, rod_radius)
    elif example == "B-4":
        net.wires(_L_SHAPE, wire_radius)
        net.rods(_L_RODS, 7.5, rod_radius)
    elif example == "B-5":
        net.square((60.96, 60.96), 4, 4, wire_radius)
        thirds = (0.0, 30.48, 60.96)
        length = 4.552 - DEPTH if rods_to_interface else 9.144
        net.rods(_at(thirds, thirds), length, rod_radius)
    elif example == "B-6":
        net.wires(_lattice(_B6_LINES), wire_radius)
        net.rods(_B6_RODS, 9.2, rod_radius)
    else:
        raise ValueError(f"no example {example!r} in Annex B")
    gf.create_source(world, attached_to="G", magnitude=1.0)
    return world


def annex_g_world(n: int) -> gf.World:
    """World of Koch's grid with ``n`` meshes per side, electrode ``"G"``, 1 A into it.

    The wires of the model lie on the surface of the electrolyte. Here they lie one
    wire radius deep and have half the radius. The potential of a thin wire near the
    surface depends on the product of its radius and the distance to its image, which
    is the same for both: ``(a / 2) (2 a) = a ** 2``.
    """
    world = gf.create_world(soil=gf.HomogeneousSoil(rho=100.0))
    gf.create_electrode(
        world,
        "grid_mesh",
        name="G",
        corner=(0.0, 0.0, WIRE_G),
        size=(SIDE_G, SIDE_G),
        n_x=n,
        n_y=n,
        wire_radius=0.5 * WIRE_G,
    )
    gf.create_source(world, attached_to="G", magnitude=1.0)
    return world


def _posts(corners: Sequence[Point], distance: float) -> list[Point]:
    """Posts at about ``distance`` along a closed fence, one in every corner."""
    out: list[Point] = []
    for (x0, y0), (x1, y1) in zip(corners, [*corners[1:], corners[0]], strict=True):
        n = max(1, round(float(np.hypot(x1 - x0, y1 - y0)) / distance))
        out += [(x0 + (x1 - x0) * k / n, y0 + (y1 - y0) * k / n) for k in range(n)]
    return out


def annex_h_world(grid: int) -> gf.World:
    """World of a benchmark grid of Annex H, electrode ``"G"``, 744.8 A into it.

    The fence of grid 4 is the floating electrode ``"F"``. The standard gives neither
    the depth of its conductor (0.5 m here) nor a consistent distance of the
    posts ("3.28 m (10 ft)"; 3.048 m here).
    """
    if grid in (1, 2):
        soil: gf.SoilModel = gf.HomogeneousSoil(rho=140.0)
    elif grid == 6:
        soil = _two_layers(100.0, 300.0, H_1)
    else:
        soil = _two_layers(300.0, 100.0, H_1)
    world = gf.create_world(soil=soil)
    net = _Net(world, "G")
    if grid <= 4:
        net.square((70.0, 70.0), 5, 5, WIRE_H)
        if grid >= 2:
            net.rods(_rim(70.0, 5), 7.5, ROD_H)
    if grid == 4:
        fence = _Net(world, "F")
        a, b = -4.0, 74.0
        ring = [(a, a), (b, a), (b, b), (a, b)]
        fence.wires(zip(ring, [*ring[1:], ring[0]], strict=True), WIRE_H)
        a, b = -3.0, 73.0
        fence.rods(_posts([(a, a), (b, a), (b, b), (a, b)], 3.048), 0.762, POST_H, 0.0)
    elif grid == 5:
        net.wires(_L_SHAPE, WIRE_H)
        net.rods(_L_RODS, 7.5, ROD_H)
        line = [(1, 1), (69, 1), (69, 34), (34, 34), (34, 104), (1, 104)]
        net.rods(_posts(line, 3.048), 0.762, POST_H, 0.0)
    elif grid == 6:
        net.wires(_lattice([0.0, 14.0, 56.0, 70.0]), WIRE_H)
        marks = [0.0, 14.0, 35.0, 56.0, 70.0]
        for a, b in zip(marks, marks[1:], strict=False):
            net.wires([((a, a), (b, b)), ((a, 70.0 - a), (b, 70.0 - b))], WIRE_H)
        net.rods(_at((0, 70), (0, 70)), 7.5, ROD_H)
        net.rods([*_at((14, 56), (14, 56)), (35.0, 35.0)], 2.5, ROD_H)
    elif not 1 <= grid <= 4:
        raise ValueError(f"no grid {grid!r} in Annex H")
    gf.create_source(world, attached_to="G", magnitude=GRID_CURRENT_H)
    return world


# ---------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------


def potential(result: gf.FieldResult, points: Iterable[Point]) -> np.ndarray:
    """Potential of the soil surface in V above the points ``(x, y)``, real part."""
    xyz = np.array([(x, y, 0.0) for x, y in points], dtype=float)
    return np.asarray(result.potential(xyz, frequency_index=0)).real.ravel()


def touch_voltage(
    result: gf.FieldResult, points: Iterable[Point], name: str = "G"
) -> np.ndarray:
    """Potential of the electrode ``name`` minus the surface potential, in V."""
    return result.electrode_potentials[name][0].real - potential(result, points)


def step_voltage(result: gf.FieldResult, corner: Point, outwards: Point) -> float:
    """Step voltage in V from above a corner to a point 1 m outwards on the diagonal.

    ``outwards`` holds the signs of the direction, for example ``(-1, -1)``.
    """
    d = float(np.sqrt(0.5))
    far = (corner[0] + d * outwards[0], corner[1] + d * outwards[1])
    near_v, far_v = potential(result, [corner, far])
    return float(near_v - far_v)


def annex_b_results(example: str, result: gf.FieldResult) -> dict[str, float]:
    """Resistance and voltages of a solved example, keyed like :data:`ANNEX_B`.

    ``touch`` is the largest value at the centres of the outer corner meshes, ``step``
    the largest one over the outer corners (:func:`step_voltage`).
    """
    resistance = result.input_impedance()[0].real
    scale = 1.0 / resistance if example in ("B-5", "B-6") else GRID_CURRENT_B
    corners = _L_CORNERS if example == "B-4" else {(0.0, 0.0): (-1.0, -1.0)}
    half = {"B-5": 7.62, "B-6": 1.524}.get(example, 3.5)
    centres = [(x - half * sx, y - half * sy) for (x, y), (sx, sy) in corners.items()]
    out = {
        "R_g": resistance,
        "touch": touch_voltage(result, centres).max() * scale,
        "step": max(step_voltage(result, c, o) for c, o in corners.items()) * scale,
    }
    if example == "B-6":
        out["inner"] = touch_voltage(result, [(35.052, 35.052)])[0] * scale
    return {key: float(value) for key, value in out.items()}


def annex_g_results(n: int, result: gf.FieldResult) -> np.ndarray:
    """Potentials of a solved grid of Koch in percent, arranged like :data:`KOCH`."""
    centres = (np.arange((n + 1) // 2) + 0.5) * SIDE_G / n
    solved = potential(result, [(x, y) for y in centres for x in centres])
    percent = 100.0 * solved / result.electrode_potentials["G"][0].real
    return percent.reshape(len(centres), len(centres))


def annex_h_results(grid: int, result: gf.FieldResult) -> dict[str, float]:
    """Resistance and voltages of a solved grid, keyed like :data:`ANNEX_H`."""
    rise = result.electrode_potentials["G"][0].real
    out = {"R_g": rise / GRID_CURRENT_H, "GPR": rise}
    if grid == 5:
        # T1 on a raster of 0.5 m in the corner meshes
        s = np.arange(0.0, 7.1, 0.5)
        raster = [
            (x - sx * u, y - sy * v)
            for (x, y), (sx, sy) in _L_CORNERS.items()
            for u in s
            for v in s
        ]
        out["T1"] = touch_voltage(result, raster).max()
        out["S1"] = max(step_voltage(result, c, o) for c, o in _L_CORNERS.items())
    elif grid == 6:
        # T1 on a raster of 0.5 m in half of a long outer mesh; the others hold less
        half = _at(np.arange(0.0, 14.1, 0.5), np.arange(14.0, 35.1, 0.5))
        out["T1"] = touch_voltage(result, half).max()
    else:
        diagonal = touch_voltage(result, [(x, x) for x in np.arange(0.0, 35.1, 0.5)])
        out |= {"T1": diagonal[14], "T2": diagonal[0], "T3": diagonal.max()}
        out["S1"] = step_voltage(result, (0, 0), (-1, -1))
    if grid == 4:
        out["T4"] = touch_voltage(result, [(-4, -4)], "F")[0]
        out["S2"] = step_voltage(result, (-4, -4), (-1, -1))
        out["grid_to_fence"] = rise - result.electrode_potentials["F"][0].real
    return {key: float(value) for key, value in out.items()}
