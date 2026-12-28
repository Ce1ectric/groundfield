# Published earthing networks

This page compares groundfield with values that others published: worked examples,
figures and formulas of standards, textbooks, articles and a dissertation, two
measurements, and results of other programs, among them the commercial programs
CDEGS and WinIGS. The page [Engines](engines/index.md) explains `image`, `mom` and
`fem`. The generated [validation page](validation.md) covers closed forms and
comparisons between the engines.

| Case | Reference | Difference (+: groundfield reads higher) |
|---|---|---|
| [Six grids](#ieee-std-80-2013-annex-h-six-grids) | CDEGS and WinIGS in IEEE Std 80, Annex H | `mom`: 25 … 29 of 34 values between the two programs or at most 0.2 % outside, the others up to 2.2 % outside, one 4.4 … 5.2 % |
| [Soil measurements](#soil-measurements) | IEEE Std 80, Annex H; IEEE Std 81 | four probes: `mom` within 0.2 % or the last printed digit, 0.8 % at the smallest distance; driven rod: `image_2layer` within 0.7 % after one fitted offset, 5.8 % without it; apparent resistivity: `image_2layer` within 0.1 %; place of the potential probe: `image_2layer` within 1 percentage point, 1.8 for the outermost curve |
| [Worked examples of grids](#ieee-std-80-2013-annex-b-the-worked-examples) | EPRI program in IEEE Std 80, Annex B | resistance: B-1 to B-4 `image` −0.1 … −0.5 %, `mom` −0.8 … −1.2 %; B-6 +3 … +4 %; B-5 −15 … −16 %, its printed data and results do not fit together; touch voltage: `mom` −6 … −10 %, B-5 −12 % |
| [Potentials over model grids](#ieee-std-80-2013-annex-g-a-measurement-in-an-electrolytic-tank) | a measurement, in IEEE Std 80, Annex G | `mom`: −3.4 … +3.2 percentage points in four of five grids, the fifth is left out |
| [Ring in up to four layers](#a-ring-in-two-three-and-four-layers) | Mombello et al. (1996) | `mom_sommerfeld` and `fem`: −0.03 … −0.01 % |
| [Electrodes in two to eight layers](#electrodes-in-two-to-eight-layers) | Dan et al. (2021), values of CDEGS; Dawalibi et al. (1994); Li et al. (2006), values of an earlier paper; Güemes and Hernando (2004), finite elements and a measurement | electrodes in the top layer, `mom_sommerfeld`: −0.6 … +0.7 %; grids in deeper layers, `fem`: −0.3 … +0.6 %; two layers, `mom`: thick wire −1.2 … −0.6 %, grid with rods 0.997 Ω against 0.988 Ω (finite elements) and 1 Ω (measured) |
| [Rod through three layers](#a-rod-through-three-layers) | finite volumes, program `Earthing_System` | `fem`: +0.03 … +0.07 % |
| [Long horizontal conductor](#en-505222022-figures-j4-and-j5-a-long-horizontal-conductor) | curves of EN 50522, Annex J; Sunde's formulas for a long wire | `mom`: +3 … +13.5 % against the curves, −1.1 … −1.4 % against the formulas at the ends of the curves |
| [Low-voltage district](#a-low-voltage-district-with-three-stations) with 36 rings, 37 rods and pipes | Cafaro et al. (2015) | `mom`: potentials of the stations −0.6 … +0.2 %, their currents −0.8 … −0.2 % |
| [Reduction factor](#reduction-factor-of-cable-sheaths-and-earth-wires) of cable sheaths and earth wires | examples of IEC 60909-3; a figure of Oeding and Oswald | `mom` with the earth model `"carson_series"`: within 0.04 %; within the reading accuracy of 0.01 |
| [Cables near a fault](#cables-near-a-fault) | Küchler (2024) | earth model `"sommerfeld"`: −0.4 … +0.7 % |
| [Earth return of short lines](#earth-return-of-short-lines) | approximation of Meyer (1984), in Oeding and Oswald | earth model `"sommerfeld"`: reactance −0.5 … 0 %, resistance +1 … +9 % |
| [Cables in two-layer soil](#cables-in-two-layer-soil) | Tsiamitros et al. (2005): curves for six soils | the integral behind the earth model `"sommerfeld"`: within 0.4 percentage points; the curves can be read to about 0.5 |
| [Wires, stars and rods](#wires-stars-and-rods-after-dwight) | Dwight (1936): seven worked examples, curves for groups of rods | `image`: within 0.2 %; `mom`: −0.4 … −8 % where the reference takes an even current, groups of rods within the reading accuracy |
| [Layered soil and stars](#layered-soil-and-stars-after-sunde-and-stefanesco) | formulas of Stefanesco et al. (1930) and Sunde (1968), resistances printed by Sunde | potential of 1 cm rods on three and four layers: `mom_sommerfeld` within 0.01 %; stars with arms of 15 … 60 m: `image` −2.4 … +1.8 %, `mom` −14 … +1 %, because the book takes an even current; electrodes in two-layer soil: `image_2layer` within 0.6 % for two, −8 % for a third, whose printed value does not follow from the book's own formula |
| [Several rods, rod in concrete](#two-rules-of-the-ieee-standards-for-rods) | rules of IEEE Std 142 and IEEE Std 80; Fagan and Lee (1970) | `mom`: rods on the sides of a square −6 … 0 %, in one line −17 … −5 %; rod in concrete −0.9 … 0 % (formula) and −1.9 … +3.0 % (table of the article) |
| [Skin effect](#skin-effect-of-a-round-conductor) | CIGRE Technical Brochure 880 | `resistance_model="skin"`: within 0.02 % |
| [Earthed lines in layered soil](#earthed-lines-in-layered-soil) | empymod | `image_2layer`: within 2 % |

What the cases say about the choice of an engine:

- **Resistance of a grid.** The default `image` is enough. In the twelve grids of IEEE
  Std 80 below it lies 0.4 … 0.9 % above `mom`.
- **Touch and step voltages.** Take `mom`. Above a corner without a rod `image` reads the
  touch voltage 26 … 48 % too high and the step voltage 16 … 29 % too low (grids 1 and 5,
  examples B-1 and B-4), above the corner of a fence conductor 67 % too high and 39 % too
  low.
- **Rods, wires and stars.** Several references assume a current that is even along each
  wire: Table H.3 and Eq. (63) of IEEE Std 80, Fagan and Lee, Dwight and Sunde. `image` and
  `image_2layer` do the same and fit most of them better than `mom`. That is no sign of a
  higher accuracy. For a star take `mom`: with arms of 30 m `image` reads 2 … 3 % higher
  for 4 arms, 8 % for 8 and 13 % for 12.
- **Three or more layers.** `mom_sommerfeld` for electrodes in the top layer. Deeper, `fem`
  (experimental): its axisymmetric model for coaxial rods and rings, its 3-D model (extra
  `fem3d`) for everything else. A grid with more than about 40 m of wire needs a
  [coarser mesh](#electrodes-in-two-to-eight-layers) there than the default.
- **Conductors of some 100 m.** They need a model with a
  [voltage drop](#en-505222022-figures-j4-and-j5-a-long-horizontal-conductor).

The comparisons run as tests: `tests/test_*_benchmark.py`, `tests/test_dwight_references.py`,
`tests/test_skin_effect.py` and `tests/benchmarks/test_published_networks.py`. They hold the
inputs and segment lengths that the text does not name. Some numbers come from further runs
of the same models and have no test, for example those for other segment lengths and
diameters, rods in one line, the fifth grid of Annex G, all grids in deeper layers but one, a
cable of 20 km, neighbouring cables and frequencies above 1 kHz in two-layer soil, and the
points of the EN 50522 curves that the table does not list. Electrodes alone and the low-voltage district are solved at direct
current. The numbers of the standards, the textbooks, the articles and the dissertation are
those printed in the editions listed [below](#literature).

## Mathematical and physical context

The earthing resistance $R_g$ of a grid is the ratio of its potential rise to the
current it leaks, $R_g = \varphi_\text{grid}/I$. The wires share one potential, and
the current crowds to the edge of the grid. The hand formula of IEEE Std 80 (Sverak,
Eq. (57), `groundfield.references.ieee80`) takes the grid as a plate of the same area
and adds $\rho/L_T$ for the finite length of the wires. It holds for uniform soil:

$$
R_g = \rho\left[\frac{1}{L_T} + \frac{1}{\sqrt{20A}}
\left(1 + \frac{1}{1 + h\sqrt{20/A}}\right)\right],
$$

with the soil resistivity $\rho$ in Ω·m, the total length $L_T$ of wires and rods
in m, the area $A$ in m² and the depth $h$ in m. For example B-1 of Annex B it gives
2.78 Ω, the computer program behind that annex 2.67 Ω.

The voltages below are prospective values in V, without a current through a body
($U_{vT}$ and $U_{vS}$ in the [glossary](../reference/glossary.md#quantities)). A touch
voltage is the potential of the grid minus that of the soil surface at the named point:

| Symbol | Voltage |
|---|---|
| T1 | touch voltage above the centre of the corner mesh |
| T2 | touch voltage above the corner of the grid |
| S1 | step voltage from above the corner to 1 m further out on the diagonal |

## IEEE Std 80-2013, Annex H: six grids

Annex H (Tables H.5 to H.10, in the version of Corrigendum 1-2015) prints what the
programs CDEGS and WinIGS found for six grids. All are 0.5 m deep and carry 744.8 A; grids
1 to 4 and 6 measure 70 m × 70 m. "300 / 100, 6.1 m" stands for 300 Ω·m, 6.1 m thick, over
100 Ω·m. Each cell gives the value of `mom` and, in brackets, the range from CDEGS to
WinIGS. The tables also hold values of a third program, ETAP, which differ from both
others by up to 18 %. They are used for grid 5 only, where the standard repeats them under
WinIGS.

| Grid | Soil in Ω·m | $R_g$ in Ω | T1 in V | T2 in V | S1 in V |
|---|---|---|---|---|---|
| 1: meshes of 14 m | 140 | 1.000 (1.0) | 195.7 (194.9 … 196.3) | 150.3 (147.4 … 151.2) | 91.0 (88.7 … 89.3) |
| 2: as 1, 20 rods of 7.5 m | 140 | 0.919 (0.917 … 0.919) | 146.5 (145.4 … 146.9) | 90.9 (85.8 … 91.0) | 71.2 (70.7 … 71.5) |
| 3: as 2 | 300 / 100, 6.1 m | 0.970 (0.970 … 0.972) | 263.5 (261.0 … 264.5) | 136.2 (128.1 … 136.3) | 102.9 (101.9 … 103.5) |
| 4: as 3, separate fence 3 m outside | 300 / 100, 6.1 m | 0.968 (0.96 … 0.97) | 262.4 (259.7 … 263.6) | 130.6 (127.1 … 130.1) | 96.2 (97.0 … 97.4) |
| 5: L shape, 24 rods, bonded fence | 300 / 100, 6.1 m | 0.811 (0.81) | 132.3 (131.6 … 138.1) | not printed | 86.5 (83.0 … 90.7) |
| 6: unequal meshes, two diagonals | 100 / 300, 6.1 m | 1.427 (1.42 … 1.43) | 136.5 (134.4 … 136.6) | not printed | not compared |

For grids 5 and 6 T1 is the largest touch voltage inside the grid, as in the standard. S1
of grid 5 is the largest value over its outer corners; text and figure of the standard
name different areas for the search. The tests compare 34 printed values, among them the
potential rise and the voltages at the fence. With segments of 1 m, as in the table, 29 of
them lie between the two programs or at most 0.2 % outside, and four at most 2 % outside.
With 0.5 m it is 25, and eight at most 2.2 %: the resistances move by less than 0.1 %, T1
by at most 0.3 % and the voltages at the corners by at most 1.4 %. The exception is the
step voltage over the corner of the fence conductor, 39.8 V (40.1 V with 0.5 m) against
37.4 … 38.1 V. It depends on the depth of that conductor, which the standard does not
state: at 0.55 m instead of 0.5 m it is 38.3 V, and the touch voltage there 50.9 V (49.9 …
51.1 V).

The image family spreads the current of a wire evenly over it. It finds $R_g$ 0.4 … 0.9 %
and T1 above the centre of a mesh 4 … 8 % higher than `mom`. Above a corner without a rod
it is further off, in both directions. In grid 1 it gives 190 V instead of 150 V for T2,
but 77 V instead of 91 V for S1, which is the unsafe side. The largest differences are those
of example B-4 [below](#ieee-std-80-2013-annex-b-the-worked-examples), +48 % and −29 %
above its one corner without a rod. In grid 5 the largest touch voltage of `image_2layer`
lies above such a corner as well, 167 V instead of 132 V. Above the corner of the fence
conductor of grid 4 the touch voltage is 83 V instead of 50 V and the step voltage 24 V
instead of 40 V. Use `mom` for touch and step voltages
([engines](engines/index.md#decision-path)).

Further inputs that are missing or unclear in the standard: the conductor is copper of the
American size 2/0 without a diameter; the comparison takes the stranded one of Annex B,
10.5 mm. With the solid one, 9.3 mm, T1 would be 1.0 … 1.5 % higher. The rods are named
5/8 in (nominal); the comparison takes 14.22 mm, the diameter behind the resistivities the
standard prints for its driven rod. The distance of the fence posts is printed as 3.28 m
and as 10 ft; 3.05 m is taken, and 3.28 m would move no value by more than 0.7 %. The step
voltages of grid 6 are left out, because text and figure of the standard define them
differently.

## Soil measurements

Annex H of IEEE Std 80 also prints what an instrument would read over a top layer
of 6.096 m, once with 300 Ω·m over 100 Ω·m and once with 100 Ω·m over 300 Ω·m:

- **Four probes in line** (Table H.1), 0.3 … 46 m apart. Solved as four short rods
  with a current through the outer two, `mom` gives 24 of the 26 readings within 0.2 % or
  half a unit of the last printed digit. At 0.3 m the probes are as long as their
  distance, and the two readings depend on the segments: −0.2 % with 5 cm, −0.8 % with
  1.3 cm. The probes are 0.30 m long in this comparison. With the 0.15 m of the text the
  reading at the smallest distance would be a quarter higher.
- **A driven rod** (Table H.3), 0.3 … 46 m long. `image_2layer` gives all 26 readings
  within 0.7 % after subtracting $\rho_2/(2\pi \cdot 115\,\text{m})$, where $\rho_2$ is the
  resistivity of the lower layer. This is at most 5.7 % of the reading. An offset of this
  form belongs to auxiliary electrodes at a finite distance. The standard states no
  distance; the 115 m are fitted, and 100 … 127 m do as well. The readings are calculated:
  for rods in the top layer they are those of a current that is even along the rod, within
  0.4 %. `mom` solves for the current and lies up to 2.2 % lower.

IEEE Std 81-2012 adds two cases over two layers:

- **Apparent resistivity** (Table 3): four probes in line, 0.3 … 46 m apart, over a top
  layer of 6.1 m, 300 over 100 Ω·m and 100 over 300 Ω·m. `image_2layer` gives all 26
  values within 0.1 %.
- **Place of the potential probe** (Figure 8). A
  [fall-of-potential measurement](sources-and-measurement.md#the-fall-of-potential-measurement)
  reads the resistance of the electrode if the probe stands at 61.8 % of the
  distance $D$ of the auxiliary electrode. That holds in uniform soil for electrodes that
  are small against $D$. Over two layers the right place $x$ follows from
  $g(D - x) = g(x) + g(D)$, where $g(s)$ is the surface potential per ampere at the
  distance $s$ from a small electrode. For
  $K = (\rho_2 - \rho_1)/(\rho_2 + \rho_1)$ ($\rho_1$ upper, $\rho_2$ lower layer)
  between −0.8 and +0.8 it moves between 53 and 79 % of $D$, depending on the depth of
  the layer. `image_2layer` and the printed curves agree within one percentage point; for
  the outermost curve, $K = 0.95$, `image_2layer` gives 88.5 % where the figure reads
  86.7 %.

## IEEE Std 80-2013, Annex B: the worked examples

Grids 0.5 m deep with a conductor diameter of 10 mm; B-1 to B-4 have 7 m meshes in
400 Ω·m. Reference: the program of EPRI TR-100622 as printed in the standard, for B-1 to
B-4 with two decimals (0.2 %). The standard states the rod diameter only for B-5
(12.7 mm); the comparison takes 16 mm for the others.

| Example | Grid | Rods | Reference | `image` | `mom` |
|---|---|---|---|---|---|
| B-1 | 70 m × 70 m | none | 2.67 Ω | −0.13 % | −0.84 % |
| B-2 | 70 m × 70 m | 20 of 7.5 m | 2.52 Ω | −0.51 % | −1.16 % |
| B-3 | 84 m × 63 m | 38 of 10 m | 2.28 Ω | −0.06 % | −0.93 % |
| B-4 | L shape, 1575 m of wire | 24 of 7.5 m | 2.34 Ω | −0.10 % | −0.94 % |
| B-5 | 61 m × 61 m, 15.2 m meshes, 300 over 100 Ω·m | 9 of 9.1 m | 1.353 Ω | −15.4 % | −15.8 % |
| B-6 | 91 m × 91 m, unequal meshes, 300 Ω·m | 25 of 9.2 m | 1.416 Ω | +3.9 % | +3.3 % |

Both engines ran with 1.75 m segments (B-5: 2.5 m, B-6: 1.5 m); halving them moves `mom` by
−0.04 % in B-1. `mom` lies 0.6 … 0.9 % below `image`, whose even current along a wire
reads a little high
([known limitations](../reference/known-limitations.md#current-ansatz-and-source-kernels)).
That `image` lies closer to the reference in B-1 to B-4 is a coincidence, as the voltages
show.

**Voltages.** For 1908 A the standard also prints a touch voltage for B-1 to B-4 (984.3,
756.2, 519.4 and 742.9 V) and a step voltage for B-2 to B-4, but not the points at which
its program evaluates them. At the centre of the corner mesh `mom` finds 6 … 10 % less
than printed; its largest value in that mesh is 1.5 … 5.5 % below the printed one. A
thinner wire closes the gap. With a radius of 3 mm instead of 5 mm, and 4 mm for the rods
(both fitted, segments of 1 m), `mom` meets the four resistances within 0.3 %, the touch
voltages at the centre within 0.5 % and two of the three step voltages within 1 %; that of
B-3 stays 6 % above the printed one. `image` with this wire reads the resistances 0.6 …
1.2 % too high. If the printed values belong to the centre, the program behind the annex
seems to treat the wire of these four examples as thinner than it is. B-5 does not fit
this reading, and CDEGS and WinIGS do not either: with 60 % of the radii of wires and rods
`mom` would read T1 of their grids 6 … 8 % too high.

**B-5** has rods of 9.144 m that pass a layer interface 4.572 m below the surface. With
these data `mom` gives 1.139 Ω, 16 % below the printed 1.353 Ω, and an independent
thin-wire program written for the tests (`tests/benchmarks/thin_wire.py`) 1.140 Ω. The
touch voltage in the corner mesh is 43.7 % of the potential rise against the printed
49.66 %. If the rods end just above the interface, the two programs give 1.358 and 1.359 Ω,
and the touch voltage follows with 49.4 %, both with the printed diameters. The printed
values therefore look like those of rods that stop at the interface. The figure of the
standard for this example shows a third value, about 53 %.

**B-6** is a coarse reference. The figure for this example shows surface potentials up to
0.8 % above the potential of the grid, which no soil has. A program that spreads the current
evenly over a wire can show this all the same: `image` finds up to 104 % over the rods of
this grid, `mom` at most 98 %. The touch voltages of `mom` are 6 and 10 % lower than printed
(8.7 and 15.4 % of the potential rise against 9.29 and 17.08 %, corner mesh and largest).

Example B-1 with the default engine `image`:

```python
import groundfield as gf

world = gf.create_world(soil=gf.HomogeneousSoil(rho=400.0))
gf.create_electrode(
    world, "grid_mesh", name="grid", corner=(0.0, 0.0, 0.5), size=(70.0, 70.0),
    n_x=10, n_y=10, wire_radius=0.005,
)
gf.create_source(world, attached_to="grid", magnitude=1908.0)   # A

result = world.solve(gf.create_engine(segment_length=3.5))
print(abs(result.input_impedance()[0]))        # 2.666 Ω, reference 2.67 Ω
print(abs(result.electrode_potentials["grid"][0]))   # 5088 V, the potential rise
```

<!-- doctest-check
assert abs(abs(result.input_impedance()[0]) / 2.67 - 1.0) < 0.005
assert abs(abs(result.electrode_potentials["grid"][0]) - 5088.0) < 1.0
_A, _L, _h = 4900.0, 1540.0, 0.5
_sverak = 400.0 * (1 / _L + 1 / (20 * _A) ** 0.5 * (1 + 1 / (1 + _h * (20 / _A) ** 0.5)))
assert abs(_sverak - 2.78) < 0.005
-->

## IEEE Std 80-2013, Annex G: a measurement in an electrolytic tank

The annex reports potentials over model grids that Koch published in 1950: wire of
0.2 mm in a square of 120 mm on the surface of an electrolyte. Apart from one
[grid in the field](#electrodes-in-two-to-eight-layers) these are the only measured values on
this page. The table gives the potential over the centres of the meshes in percent of the
potential of the grid.

| Meshes | Place | Measured | `mom` |
|---|---|---|---|
| 1 | centre | 36 | 39.2 |
| 4 | centre of a mesh | 55 | 56.8 |
| 16 | corner, side, middle | 70, 77, 80 | 69.5, 73.6, 77.8 |
| 64 | from the corner along the side | 80, 83, 85, 86 | 78.5, 82.5, 83.8, 84.3 |
| 64 | from the corner along the diagonal | 80, 87, 88, 89 | 78.5, 86.4, 89.1, 90.1 |

`mom` differs from the 22 values of these four grids by −3.4 … +3.2 percentage points, in
the grid with 64 meshes by −1.7 … +1.1, `image` by −4.1 … +3.2. A fifth grid, one quarter
of which has 16 meshes, is left out, because the standard draws it in two ways: Figure G.8
shows a wire between its two lower quarters, Figure G.7 does not. With or without this wire
`mom` reads up to 5 points less. The grids are solved at the scale 115 : 1 (13.8 m, wire of
23 mm). groundfield takes no wire in the plane of the surface; the wires lie 11.5 mm deep
and have half the radius (5.75 mm), which gives the same potential.

## A ring in two, three and four layers

Mombello et al. (1996) solve a ring of 10 m radius, 1 m deep, with a wire radius of 5 mm,
in ten soils of three or four layers. The first layer is 5 m thick, the second 15 m and,
in the soils of four layers, the third 20 m. `mom_sommerfeld` with segments of 0.25 m and
the axisymmetric `fem` model find all ten resistances 0.01 … 0.03 % below the printed ones.
Four of the ten:

| Layers in Ω·m | Article | `mom_sommerfeld` | `fem` |
|---|---|---|---|
| 50 / 500 / 50 / 500 | 3.2026 Ω | 3.2023 Ω | 3.2023 Ω |
| 500 / 50 / 500 / 50 | 11.6948 Ω | 11.6911 Ω | 11.6911 Ω |
| 1000 / 500 / 20 / 10 | 25.5074 Ω | 25.5000 Ω | 25.5001 Ω |
| 100 / 20 / 500 | 2.9031 Ω | 2.9023 Ω | 2.9023 Ω |

The article takes the potential at the upper edge of the wire, groundfield the mean around
it; that explains the rest.

For each soil the article also gives a two-layer soil in which the ring has the same
resistance: the first layer stays, and everything below it gets one resistivity. There
`image_2layer` and `mom` meet the resistance within 0.05 % and the potential of the surface,
over the centre of the ring and over its wire, within 0.06 %. In more than two layers
groundfield computes no potentials of the surface
([known limitations](../reference/known-limitations.md#soil-layers)).

## Electrodes in two to eight layers

**Wire, mast and grid.** Dan et al. (2021) print what CDEGS finds for three electrodes of
12 mm round steel, 0.8 m deep, in soils of two, four and eight layers. Each cell gives CDEGS /
`mom_sommerfeld` in Ω.

| Electrode | Soil A | Soil B | Soil C |
|---|---|---|---|
| wire of 10 m | 12.19 / 12.12 | 21.98 / 21.86 | 20.41 / 20.31 |
| mast: square of 5 m, from each corner 10 m of wire outwards along the diagonal | 2.91 / 2.92 | 5.50 / 5.50 | 7.50 / 7.49 |
| grid of 12 m × 12 m with 9 meshes | 2.61 / 2.62 | 5.40 / 5.41 | 8.08 / 8.05 |

Soil A has 2 m of 100 Ω·m over 50 Ω·m. Soil B has 150, 500 and 200 Ω·m (2, 1.5 and 2 m) over
50 Ω·m. Soil C has 100, 550, 250, 190, 30, 900 and 350 Ω·m (2, 10, 30, 130, 50, 350 and
450 m) over 50 Ω·m.

**Grids of 20 m × 20 m.** Dawalibi et al. (1994) vary the depth of two grids in four soils.
Each cell gives article / groundfield in Ω. The first depth of each soil lies in the top layer
(`mom_sommerfeld`), the others lie deeper (3-D `fem`).

| Layers in Ω·m (thickness of all but the last) | Depth | 4 meshes | 16 meshes |
|---|---|---|---|
| 2000 / 100 / 1000 (3 m) | 1.5 m | 24.46 / 24.37 | 19.40 / 19.41 |
| 2000 / 100 / 1000 (3 m) | 4.5 m | 7.99 / 7.97 | 7.86 / 7.85 |
| 2000 / 100 / 1000 (3 m) | 15 m | 16.16 / 16.15 | 13.86 / 13.87 |
| 50 / 1000 / 100 (3 m) | 1.5 m | 2.57 / 2.58 | 2.51 / 2.51 |
| 50 / 1000 / 100 (3 m) | 4.5 m | 8.67 / 8.70 | 6.15 / 6.19 |
| 50 / 1000 / 100 (3 m) | 15 m | 1.85 / 1.85 | 1.63 / 1.63 |
| 1000 / 750 / 500 / 250 / 150 / 100 (2 m) | 1 m | 12.95 / 12.98 | 10.48 / 10.55 |
| 1000 / 750 / 500 / 250 / 150 / 100 (2 m) | 5 m | 6.06 / 6.07 | 4.87 / 4.88 |
| 1000 / 750 / 500 / 250 / 150 / 100 (2 m) | 15 m | 1.97 / 1.97 | 1.75 / 1.75 |
| 100 / 150 / 250 / 500 / 750 / 1000 (2 m) | 1 m | 7.01 / 7.02 | 6.86 / 6.87 |
| 100 / 150 / 250 / 500 / 750 / 1000 (2 m) | 5 m | 8.01 / 8.00 | 7.50 / 7.50 |
| 100 / 150 / 250 / 500 / 750 / 1000 (2 m) | 15 m | 15.48 / 15.47 | 13.16 / 13.17 |

The wires have a radius of 1 cm. The article does not state it; Zou et al. (2015) do, who
solve the same grids.

In three or more layers `mom_sommerfeld` takes electrodes in the top layer only. The 3-D `fem`
takes them in any layer, but its default mesh would have 6 and 10 million nodes for these two
grids, more than the limit of 2 million. The wires lie at least 1 m from every interface, so a
coarser mesh is possible: with `FemOptions(source_radius=0.5, growth=1.0)` it has
0.5 … 0.7 million nodes for the grid with 4 meshes and 0.7 … 0.9 million for the one with 16. A
solve takes half a minute to two minutes and up to 2.5 GB. `fem` then meets all 40 resistances
that the article prints for deeper layers, down to 50 m, within −0.3 … +0.6 %.

**A thick wire in two-layer soil.** Li et al. (2006) quote from an earlier paper the
resistance of a wire of 20 m with a radius of 16 cm, 1 m deep in 2 m of 100 Ω·m over
10 … 1000 Ω·m. `mom` reads the seven values 0.6 … 1.2 % too low (segments of 1 m).
`image_2layer` with its even current reads them from 0.1 % too low over 10 Ω·m to 2.3 % too
high over 1000 Ω·m. The new model of the article itself is up to 10 % off its reference.

**A measured grid.** Güemes and Hernando (2004) report a grid of 12 m × 8 m with one middle
wire and six rods of 2 m, 0.6 m deep in 22 Ω·m under 0.2 m of 3000 Ω·m. They measured 1 Ω,
without saying how, and extrapolate 0.988 Ω from finite-element models of three sizes
(0.69 … 0.83 Ω). `mom` finds 0.997 Ω, `image_2layer` 1.006 Ω. The article prints a diameter
of 0.016 mm for wires and rods; 16 mm is taken here, because 0.016 mm would give 1.41 Ω. It
does not say where the rods begin; here they begin at the grid. Rods that begin at the
surface would give 1.03 and 1.05 Ω.

## A rod through three layers

Four cases, each with one vertical rod that crosses both interfaces of a three-layer soil.
Reference: finite-volume values from the tests of the open-source program
`Earthing_System`. In soil of three layers the integral engines take electrodes in the top
layer only (`mom_sommerfeld`), so the axisymmetric `fem` model answers.

| Layers in Ω·m (thicknesses in m) | Rod (diameter) | Reference | `fem` |
|---|---|---|---|
| 300 / 30 / 3000 (1.0, 1.5) | 0.3 … 4.3 m (16 mm) | 29.885 Ω | +0.03 % |
| 50 / 800 / 20 (1.0, 2.0) | 0.5 … 6.5 m (16 mm) | 5.4196 Ω | +0.07 % |
| 164.5 / 71.6 / 203.7 (1.2, 10.6) | 0 … 15 m (16 mm) | 8.038 Ω | +0.04 % |
| 1000 / 100 / 10 (0.5, 2.0) | 0.2 … 5.2 m (20 mm) | 3.2854 Ω | +0.07 % |

## EN 50522:2022, Figures J.4 and J.5: a long horizontal conductor

The two figures show the impedance of a horizontal copper conductor of 95 mm², 0.6 m
deep, against its length, for soils of 50 … 10 000 Ω·m. A long conductor is not at one
potential, because the current meets its resistance and its inductance. A conductor of the
length at which a curve ends leaks about 35 % of its current in the first quarter and 60 %
in the first half.

| Soil in Ω·m | Length | Curve | `mom` | Difference |
|---|---|---|---|---|
| 100 | 100 m | 2.06 Ω | 2.14 Ω | +4 % |
| 100 | 500 m | 0.51 Ω | 0.579 Ω | +13.5 % |
| 100 | 1000 m | 0.41 Ω | 0.436 Ω | +6 % |
| 1000 | 200 m | 11.4 Ω | 11.8 Ω | +4 % |
| 1000 | 1000 m | 2.75 Ω | 2.95 Ω | +7 % |
| 1000 | 3200 m | 1.43 Ω | 1.53 Ω | +7 % |
| 10 000 | 2000 m | 15.2 Ω | 15.6 Ω | +3 % |
| 10 000 | 10 000 m | 5.03 Ω | 5.30 Ω | +5.5 % |

At all 59 points read from the ten curves `mom` lies 2.7 … 13.5 % above the curve. Large
values can be read to about 1 %, small ones only to 0.03 … 0.05 Ω, which is 6 … 10 % at
0.51 Ω. The standard does not state the diameter of the conductor, whether it is bare, the
frequency and the point at which the current enters. Taken here: bare, 12.5 mm,
0.193 Ω/km (IEC 60228), 50 Hz and one end. A thicker conductor would fit better: with 25 mm
the differences in the table are −1 … +9 %, and the values for the shortest conductors, on
which resistance, frequency and feed have no effect, belong to 20 … 24 mm in all ten soils.
Fed in its middle, a conductor of the length at which a curve ends would lie 21 … 24 % below
it.

The standard also names the length beyond which a longer conductor no longer helps,
from 0.7 km in 50 Ω·m to 10.3 km in 10 000 Ω·m. `mom` confirms it: at that length the
impedance is within 0.6 % of its flat minimum, which lies about 10 % further on. With twice
the length it is about 5 % higher again.

Sunde's formulas for a long bare wire (1968, Eqs. (5.39) and (5.47), with the finite length
after Eq. (6.11), which the book prints for direct current) support `mom`. At the ends of the
curves for 100, 1000 and 10 000 Ω·m they give 0.443, 1.55 and 5.37 Ω, 1.2 … 1.5 % more than
`mom` and 7 … 8 % more than the curves. They take the leakage and the inductance per metre
from an infinitely long wire and hold only for long conductors: at the five shorter lengths
of the table they read 7 … 37 % more than `mom`. The radius $\sqrt{2ad}$ that stands for a
buried wire of radius $a$ at the depth $d$ (page 257 of the book) enters the leakage only. In
the inductance as well it would bring the formulas to 1 … 2 % above the curves, but the
inductance would then be about 20 % too low.

The conductor is modelled as described in the entry "Long electrodes are equipotential" of
the [known limitations](../reference/known-limitations.md#earth-return-and-conductors): a
short electrode at the feed and a conductor with `coupling_to_soil="galvanic"`,
`inductance_model="neumann"` and a `discretize_segment_length`, here a twentieth of the
length. A `strip` electrode has one potential and would read 0.287 Ω instead of 0.436 Ω
for 1 km in 100 Ω·m.

## A low-voltage district with three stations

Cafaro et al. (2015) compute how far the neutral conductor of a low-voltage network joins
the earthing systems of its MV/LV substations (here: stations) into one global earthing
system. In 100 Ω·m lie three water pipes and the ring electrodes of 36 buildings
(15 m × 15 m, 0.5 m deep); numbers 2, 16 and 21 of the paper are the stations. A fault feeds
100 A into the ring of station 21, first without a neutral, then with one that connects the
three stations and is earthed by 37 rods of 1.5 m, which exist only in this case. The rings
of the other 33 buildings (TT system) are connected to nothing.

| Neutral | Quantity | Paper | `mom` | `image` |
|---|---|---|---|---|
| without | potentials of stations 21, 2 and 16 | 379.2, 19.6 and 13.6 V | 379.1, 19.6 and 13.6 V | 379.7, 19.6 and 13.6 V |
| without | largest potential of the other 33 buildings, in percent of station 21 | 18.70 % | 18.71 % | 18.73 % |
| with | potentials of stations 21, 2 and 16 | 86.2, 84.5 and 84.1 V | 86.0, 84.0 and 83.6 V | 86.0, 84.1 and 83.7 V |
| with | currents from their rings into the soil | 18.4, 18.3 and 18.6 A | 18.36, 18.21 and 18.45 A | 18.35, 18.19 and 18.44 A |
| with | largest potential of the other 33 buildings, in percent of station 21 | 35.01 % | 35.07 % | 35.12 % |

The segments are 1.5 m long, so a rod carries an even current. With 0.3 m `mom` reads the
potentials with the neutral up to 0.8 % and the currents up to 1.1 % below the paper.

The positions of buildings, rods and pipes and the lengths of the pipes and of the neutral
are read from a figure of the paper that gives no dimensions. The neutral is insulated: the
currents that the paper prints along it fall only by what the rods and rings take. Two inputs
are not in the paper, and the choice made here is the one that fits its values: the pipes are
not bonded where they cross, and the rods begin 0.5 m deep, like the rings. Without a
neutral, bonded pipes would put station 16 at 15.2 V instead of 13.6 V. With the neutral,
rods that begin at the surface would raise the potentials to 2 % above the paper.

The paper solves at power frequency and gives the neutral 0.393 + j0.101 Ω/km. Here the
resistance alone enters, at direct current; the reactance would only turn the phases, by at
most 0.3°.

The rings and rods are electrodes and the pipes galvanic conductors with their resistance.
The neutral is made of 39 conductors from node to node, each with its
`lumped_series_resistance_ohm`. This value needs a `cross_section` next to it: without one a
conductor is an ideal bond.

## Reduction factor of cable sheaths and earth wires

In an earth fault the current returns partly through the earth wire or the sheaths of
the cable and partly through the earth. The reduction factor $r$ is the part in the
earth. For $n$ parallel sheaths, each with the resistance $R'_S$ in Ω/m, IEC 60909-3
gives (Eq. (37) for one, Eq. (48) for three)

$$
r = \frac{R'_S}{R'_S + n\left(\dfrac{\omega\mu_0}{8}
+ \mathrm j\,\dfrac{\omega\mu_0}{2\pi}\ln\dfrac{D_e}{r_S}\right)}
$$

with the angular frequency $\omega$ in 1/s, the magnetic constant $\mu_0$ in H/m, the mean
radius $r_S$ of the sheath in m (for $n$ sheaths the geometric mean of the bundle) and the
[equivalent depth](earth-return.md#closed-form-with-an-equivalent-depth)
$D_e = 658.87\sqrt{\rho/f}$ m of the earth return with $\rho$ in Ω·m and $f$ in Hz, 932 m
in the examples below. The standard writes $\delta$ for it, which in this documentation is
the skin depth of the soil. The solver does not use the formula. It gets the faulty core,
the sheaths and the earth electrodes, a current that enters the core at one end and passes
to the sheath at the other, and finds how the current returns.

| Cable, 50 Hz, 100 Ω·m | $r$ in IEC 60909-3 | $r$ with `mom`, 41 km |
|---|---|---|
| 10 kV, three cores in one screen (Annex C) | 0.5318 − j0.4633 | 0.5317 − j0.4633 |
| 110 kV, three single-core cables in trefoil (Annex D) | 0.0572 − j0.1945 | 0.0571 − j0.1944 |

The sheaths are earthed every kilometre, and $r$ is read in the middle of the line, far
from both ends. This uses `earth_inductive_model="carson_series"`, which counts per
metre of a long line, as the standard does; the formula above holds the first terms of the
same series. The default `"sommerfeld"` takes the ends of a line into account: for one
section of the 10-kV cable $r$ is 1.2 % larger at 5 km and 0.3 % at 20 km.

Oeding and Oswald (2016, Figure 16.13) plot $\lvert r\rvert$ of an overhead line with one
earth wire (aluminium-steel 240/40, 100 Ω·m) against the distance between earth wire and
phase conductor. The figure names neither the radius and the resistance of the earth wire
nor its height. With 10.95 mm and 0.1188 Ω/km from Tables 9.1 and 9.2 of the book and an
assumed height of 40 m the same solve gives:

| Distance in m | 5 | 10 | 15 | 20 | 30 |
|---|---|---|---|---|---|
| Figure 16.13, read to 0.01 | 0.56 | 0.61 | 0.645 | 0.67 | 0.70 |
| `mom` | 0.556 | 0.612 | 0.645 | 0.669 | 0.702 |

A steel earth wire is possible as well, although the solver has no permeability. As long
as the wire is insulated from the soil, its radius $a$ sets only the inductance; the radius
$a\,\mathrm e^{-(\mu_r-1)/4}$ gives that of a wire with the relative permeability $\mu_r$,
and `cross_section` and `resistivity` set the resistance. For the line of Annex A in
IEC 60909-3 (4.5 mm, $\mu_r = 75$, 2.92 Ω/km, 1000 Ω·m) `mom` then finds
$r$ = 0.928 − j0.082, as printed.

The formulas of `groundfield.references.earth_return` give the equivalent depths in Table 2
of IEC 60909-3 within 0.4 % and the impedance of the steel wire of Annex A in all printed
digits.

## Cables near a fault

A fault in a substation returns the current of a medium-voltage cable through the earth.
The cable induces a voltage in the PEN conductors that leave the substation, and that
changes the share of the earthing systems connected to them. Küchler (2024) computes the
potential of the substation per ampere up to 350 Hz. The table gives his smallest example,
dissertation / `image`, in Ω: 1500 m of cable, a PEN conductor of 300 m, an earthing
impedance of 2 Ω + 0.1 mH at the substation and of 1.5 Ω + 0.1 mH at the far end, 100 Ω·m.

| Angle between cable and PEN | 50 Hz | 150 Hz | 250 Hz | 350 Hz |
|---|---|---|---|---|
| 30° | 0.875 / 0.878 | 0.911 / 0.910 | 0.972 / 0.971 | 1.047 / 1.046 |
| 90° | 0.885 / 0.884 | 0.939 / 0.938 | 1.024 / 1.024 | 1.121 / 1.122 |
| 180° | 0.889 / 0.888 | 0.953 / 0.953 | 1.048 / 1.048 | 1.152 / 1.152 |

At 0° the PEN conductor would run back beside the cable, at 180° it continues its line. A
larger network of the dissertation, with two strands of three sections each, agrees within
0.7 %; its figure can be read to 1 %. The dissertation names only the type of the PEN
conductor (NAYY-J 4×150); taken here: 0.206 Ω/km and 6.9 mm radius.

The earth model matters here. The values in the table belong to the default
`"sommerfeld"`, which knows the ends and the angle of the conductors. `"carson_series"`
gives up to 3.1 % more, `"perfect_mirror"` up to 23 % more.

An earthing impedance $R + \mathrm j\omega L$ is a voltage source of 0 V between the node
and remote earth, with `internal_resistance_ohm` and `internal_inductance_h`.

## Earth return of short lines

The current of a line that is shorter than the equivalent depth $D_e$
([above](#reduction-factor-of-cable-sheaths-and-earth-wires)) returns less deep. For a
line of the length $l \le 1.36\,D_e$ Oeding and Oswald (Eqs. (10.61) and (10.62), after
Meyer 1984) replace $D_e$ in the reactance by the depth

$$
d_E = \frac{2}{\mathrm e}\,l\,\mathrm e^{-l/(\mathrm e\,D_e)}
$$

(with Euler's number $\mathrm e$; lengths in m) and the earth resistance $\omega\mu_0/8$ per
metre by $0.75\,(\omega\mu_0/8)\,d_E/D_e$. For a wire of 5 mm radius, 0.6 m deep and 30 m to
$1.36\,D_e$ long, in 100 and 1000 Ω·m at 50 Hz, the default earth model `"sommerfeld"` gives a
reactance 0 … 0.5 % below and a resistance 1 … 9 % above this approximation.

## Cables in two-layer soil

Tsiamitros et al. (2005) derive the impedance per metre of cables buried in two-layer soil
and show how far it moves when the lower layer takes its own resistivity instead of that of
the upper layer. For their six soils the table gives the change of $\lvert Z'\rvert$,
article / groundfield, in percent.

| Soil in Ω·m (thickness of the upper layer) | two cables 0.5 m apart, 50 Hz | 1 kHz | one cable, 50 Hz | 1 kHz |
|---|---|---|---|---|
| 372.7 / 145.3 (2.69 m) | −5.8 / −5.7 | −7.0 / −6.8 | −4.2 / −4.1 | −4.7 / −4.7 |
| 246.8 / 1058.8 (2.14 m) | 9.0 / 9.0 | 10.7 / 10.9 | 6.4 / 6.4 | 7.4 / 7.4 |
| 57.3 / 96.7 (1.65 m) | 3.5 / 3.5 | 4.1 / 4.4 | 2.4 / 2.5 | 2.7 / 2.8 |
| 494.9 / 93.7 (4.37 m) | −10.0 / −9.8 | −11.9 / −11.7 | −7.1 / −7.1 | −8.1 / −8.1 |
| 160.8 / 34.1 (1.85 m) | −10.0 / −9.9 | −12.4 / −12.0 | −7.1 / −7.0 | −8.1 / −8.1 |
| 125.5 / 1093.1 (2.71 m) | 14.0 / 13.9 | 16.5 / 16.7 | 9.8 / 9.8 | 11.0 / 11.1 |

The first pair of columns is the mutual impedance of two cables 1.2 m deep, the second the
self impedance of one cable 0.75 m deep with a copper conductor of 23.4 mm radius, its
internal impedance included. The curves can be read to about half a percentage point. The
article treats three cables, side by side 0.25 m apart or one above the other, and does not
say which of them a figure shows. The two outer cables fit all points of the first figure,
neighbours do not. In the second one the depth of the cable and the internal impedance make
no more than 0.2 points; the top cable is taken here. Above about 10 kHz the curves and
groundfield differ. The authors explain the course of their curves there by approximations
in EMTP, the program they compared with.

The values come from `groundfield.references.pollaczek`. It gives Eqs. (8) and (A.16) of the
article, without their displacement currents, for two cables in the upper layer and for one
in each layer, to 13 digits. The kernel of the earth model `"sommerfeld"` gives the same
values ([earth return](earth-return.md#sommerfeld-pollaczek-kernel)).

## Skin effect of a round conductor

CIGRE Technical Brochure 880 prints the factor $y_s$ of IEC 60287-1-1 for five copper
conductors at 90 °C and 50 Hz, from $y_s = 0.0088$ (240 mm²) to 0.1444 (1000 mm²). It is the
increase of the resistance by the skin effect. `resistance_model="skin"` takes the exact
solution for a round solid wire; it gives $1 + y_s$ within 0.02 %.

## Wires, stars and rods after Dwight

Dwight (1936) is the source of the closed formulas in `groundfield.references.dwight1936`.
The paper also prints the resistance of seven electrodes in 2000 Ω·m: a wire of 11.7 mm
diameter, 3.05 m deep, in pieces of 30.5 m.

| Electrode | Dwight | `image` | `mom` |
|---|---|---|---|
| straight wire of two pieces | 57.6 Ω | 57.64 Ω | 57.34 Ω, −0.4 % |
| two pieces side by side, 2.13 m apart | 71.1 Ω | 71.08 Ω | 70.42 Ω, −1.0 % |
| right angle | 59.4 Ω | 59.35 Ω | 58.98 Ω, −0.7 % |
| star with 3 arms | 43.9 Ω | 43.84 Ω | 43.22 Ω, −1.5 % |
| star with 4 arms | 37.3 Ω | 37.28 Ω | 36.28 Ω, −2.7 % |
| star with 6 arms | 31.1 Ω | 31.07 Ω | 29.40 Ω, −5.5 % |
| star with 8 arms | 28.2 Ω | 28.15 Ω | 25.95 Ω, −8.0 % |

`image` takes the same even current along each arm as Dwight and stays within 0.2 % of the
printed values. `mom` solves for the current along the arms: little of it leaks near the
crowded centre of a star and more towards the tips. This gives a lower resistance. Dwight
expects a few per cent of error for the stars.

**Rods side by side** (Figure 4 of the paper). The figure gives the conductance of two, three
and four rods in parallel, 3.05 m long and 19 mm thick, divided by that of as many rods that
stand alone. Each cell gives this ratio, first from the figure, read to 0.005, then from
`mom`:

| Distance | pair | triangle | square |
|---|---|---|---|
| 3.05 m | 0.88 / 0.882 | 0.785 / 0.789 | 0.73 / 0.731 |
| 6.10 m | 0.93 / 0.929 | 0.867 / 0.868 | 0.828 / 0.828 |
| 15.24 m | 0.97 / 0.969 | 0.94 / 0.939 | 0.92 / 0.920 |

**One rod.** For a thin cylinder Dwight quotes a series of Hallén that does not assume an
even current. For rods of 3 and 6 m `mom` agrees with it within 0.2 % at segments between
0.5 and 0.05 m. The formula for a rod with an even current lies 0.5 … 0.7 % above it.

## Layered soil and stars after Sunde and Stefanesco

Sunde (1968) gives the potential of a point source on the surface of any number of layers
and, for two layers, the mutual impedance of two earthed lines at frequency. Stefanesco et
al. (1930) give the potential over three layers. Two things are changed before the
comparison. In Sunde's Eq. (2.47) the denominator of the lowest reflection factor must be
$\rho_{n-1} + \rho_n$; the book prints $\rho_1$ for $\rho_n$. Displacement currents, which
groundfield neglects, are left out of the equations at frequency. Then the formulas confirm
the kernels of groundfield:

- **Direct current.** The reflection coefficient of two, three and four layers is the same
  to 12 digits. Over three and four layers `mom_sommerfeld` finds the potential of 1 cm rods
  without a current, 2 … 100 m from one that leaks 1 A, within 0.01 %. At points without an
  electrode groundfield gives no potentials in more than two layers.
- **Alternating current.** The part per length and the part of the ends
  ([earth return](earth-return.md#the-leakage-part-at-frequency)) agree to 13 and 8 digits
  in five soils at 50 Hz, 1 kHz and 100 kHz. That compares formulas; groundfield itself is
  meant for frequencies [below 1 kHz](../reference/known-limitations.md#scope-of-the-physics).

The book also prints resistances. Stars with arms of 30 m, 0.3 m deep in 100 Ω·m, wire radius
1.25 mm (one arm is a straight wire), in Ω:

| Arms | 1 | 2 | 3 | 4 | 6 | 8 | 12 |
|---|---|---|---|---|---|---|---|
| Sunde | 7.1 | 3.9 | 2.9 | 2.4 | 2.0 | 1.75 | 1.57 |
| `image` | 7.11 | 3.92 | 2.91 | 2.42 | 1.96 | 1.74 | 1.53 |
| `mom` | 7.08 | 3.90 | 2.88 | 2.37 | 1.86 | 1.61 | 1.36 |

Book and `image` take an even current along each arm, as Dwight does. `mom` lets the current
crowd towards the tips and lies below `image`, by 0.5 % for one arm and 11 % for twelve. With
arms of 15 and 60 m `image` stays within 2.4 % of the book as well. With arms of 3 and 6 m,
which the table of the book also has, the difference grows to −7.6 %, because the equation of
the book holds only for a depth that is small against the length of the arms. The book calls
the 1.25 mm a diameter, but its numbers fit only if this is the radius.

For 5 m of 10 000 Ω·m over 100 Ω·m the book names three resistances: 170 Ω for 150 m of wire
of 2 mm radius on the surface, about 120 Ω for the same wire 0.3 m deep, and about 18 Ω for a
pipe of 5 cm diameter that reaches 10 m deep, into the lower layer. `image_2layer` finds
170.9, 110.7 and 18.0 Ω, `mom` 170.8, 110.6 and 17.8 Ω. The wire on the surface is solved 2 mm
deep with half the radius, as the grids of
[Annex G](#ieee-std-80-2013-annex-g-a-measurement-in-an-electrolytic-tank). The value of 120 Ω
does not follow from the book's own Eq. (3.51) either, which gives 109 Ω.

## Two rules of the IEEE standards for rods

- **Several rods in parallel** (IEEE Std 142-2007, Table 4-6). The resistance of $n$ rods
  that stand one rod length apart is $F R/n$ with the resistance $R$ of one rod. The table
  gives one $F$ for rods in a line, a triangle, a circle or a square. The square fits it
  best: for 4, 8, 12, 16, 20 and 24 rods on its sides, 3 m long and 16 mm thick, `mom` gives
  $F$ = 1.36, 1.63, 1.78, 1.89, 1.97 and 2.03 against 1.36, 1.68, 1.80, 1.92, 2.00 and 2.16.
  A pair and a triangle have 1.13 and 1.26 against 1.16 and 1.29. For 4 to 24 rods in one
  line `mom` lies 5 … 17 % below the table.
- **A rod in concrete** (IEEE Std 80-2013, Eq. (63), after Fagan and Lee). For a rod of
  3 m and 16 mm in a concrete cylinder of 200 mm diameter with 30 … 200 Ω·m, in soil of
  100 Ω·m, `image` lies up to 0.4 % above the formula, which assumes an even current along
  the rod, and `mom` up to 0.9 % below it ([concrete shells](concrete-shells.md)). The
  article itself (1970, Table VII) prints 15 resistances, computed with the same formula: a
  rod of 3.05 m and 19 mm in a concrete cylinder of 0.41 m diameter, with 30 … 80 Ω·m in the
  concrete and 5 … 500 Ω·m in the soil. `image` lies 0.9 … 3.0 % above them; `mom` differs by
  −1.9 … +3.0 % with segments of 0.25 m and by −0.7 … +3.0 % with 1.5 m. Part of this comes
  from the table: where the concrete makes up nearly all of the resistance, it lies 3 % below
  its own formula. `image` lies at most 1 % above the formula.

## Earthed lines in layered soil

Two parallel lines of 100 m, 50 m apart and 0.7 m deep, earthed at both ends, in soils of
100 / 1000, 30 / 1000, 30 / 200 and 1000 / 30 Ω·m. Reference: `empymod` 2.7.0 (Werthmüller
2017), which evaluates the full electromagnetic field of the layered half-space.
`image_2layer` with the default earth models finds the change of the mutual impedance
between direct current and 50 Hz or 1 kHz within 2 %. What the older setting
`earth_galvanic_model="dc"` gives instead is told under
[the leakage part at frequency](earth-return.md#the-leakage-part-at-frequency).

## Literature

- IEEE Std 80-2013 with Corrigendum 1-2015, which holds Tables H.5 to H.10. *IEEE Guide for
  Safety in AC Substation Grounding*. Eq. (57), Sverak's formula for $R_g$; Eq. (63), rod in
  concrete, page 72; Annex B, pages 129 to 145; Annex G, pages 188 to 193; Annex H,
  pages 195 to 208.
- IEEE Std 81-2012. *IEEE Guide for Measuring Earth Resistivity, Ground Impedance, and
  Earth Surface Potentials of a Grounding System*. Table 3, page 18; Figure 8, page 26;
  61.8 % rule, 8.2.2.4 and Annex C.5.
- IEEE Std 142-2007. *IEEE Recommended Practice for Grounding of Industrial and
  Commercial Power Systems*. Table 4-6, page 168, with the rule on page 165.
- EN 50522:2022. *Earthing of power installations exceeding 1 kV a.c.* Annex J, Figures
  J.4 and J.5 (pages 60 and 61 of DIN EN 50522:2023-10).
- IEC 60228:2023. *Conductors of insulated cables*. 95 mm² of plain copper, class 2: 0.193 Ω/km
  at 20 °C (Table 4, page 17 of DIN EN IEC 60228:2024-12).
- IEC 60287-1-1:2014. *Electric cables — Calculation of the current rating — Part 1-1: Current
  rating equations (100 % load factor) and calculation of losses — General*. Clause 2.1.2, skin
  effect factor $y_s$, the edition that CIGRE Technical Brochure 880 uses (clause 5.1.3 of the
  edition of 2023).
- IEC 60909-3:2009. *Short-circuit currents in three-phase AC systems — Part 3: Currents
  during two separate simultaneous line-to-earth short circuits and partial
  short-circuit currents flowing through earth*. Table 2, Eqs. (37) and (48), Annexes A, C
  and D (pages 19, 22, 26, 30, 42 and 47 of DIN EN 60909-3:2010-08).
- Oeding, D., & Oswald, B. R. (2016). *Elektrische Kraftwerke und Netze*, 8th ed.,
  Springer. Tables 9.1 and 9.2, pages 264 and 283 (aluminium-steel 240/40: radius
  10.95 mm, 0.1188 Ω/km); Eqs. (10.61) and (10.62), page 354; Figure 16.13, page 795.
- Meyer, E.-P. (1984). Impedanzbeläge von endlich langen Leitern mit Erdrückleitung. *etz
  Archiv* 6, 91–97 (as quoted by Oeding and Oswald).
- Dwight, H. B. (1936). Calculation of resistances to ground. *Electrical Engineering* 55,
  1319–1328. Examples on pages 1323 and 1324; Figure 4, page 1323; Hallén's series, Eq. (1),
  page 1319.
- Sunde, E. D. (1968). *Earth Conduction Effects in Transmission Systems*. Dover, New York
  (first edition Van Nostrand, 1949). Layers: Eqs. (2.46) and (2.47), page 55; two earthed
  lines: Eqs. (4.25) and (4.26), page 105; stars: Eqs. (3.41) and (3.42), page 82, and page
  83; electrodes in two-layer soil: page 88; long bare wire: pages 148, 149 and 187, with the
  radius of page 257 for the leakage of a buried wire.
- Stefanesco, S., Schlumberger, C., & Schlumberger, M. (1930). Sur la distribution
  électrique potentielle autour d'une prise de terre ponctuelle dans un terrain à couches
  horizontales, homogènes et isotropes. *Journal de Physique et le Radium* 1(4), 132–140.
  Three layers: page 136.
- Fagan, E. J., & Lee, R. H. (1970). The use of concrete-enclosed reinforcing rods as
  grounding electrodes. *IEEE Transactions on Industry and General Applications* IGA-6(4),
  337–348. Table VII, page 344; formula, page 345.
- Tsiamitros, D. A., Papagiannis, G. K., Labridis, D. P., & Dokopoulos, P. S. (2005). Earth
  return path impedances of underground cables for the two-layer earth case. *IEEE
  Transactions on Power Delivery* 20(3), 2174–2181. Table I, page 2177; Figures 7 and 8,
  page 2178.
- Mombello, E., Trad, O., Rivera, J., & Andreoni, A. (1996). Two-layer soil model for power
  station grounding system calculation considering multilayer soil stratification. *Electric
  Power Systems Research* 37, 67–78.
- Dan, Y., Zhang, Z., Zhao, H., Li, Y., Ye, H., & Deng, J. (2021). A novel segmented sampling
  numerical calculation method for grounding parameters in horizontally multilayered soil.
  *International Journal of Electrical Power & Energy Systems* 126, 106586. Tables 1 to 4,
  pages 2, 6 and 7.
- Dawalibi, F. P., Ma, J., & Southey, R. D. (1994). Behaviour of grounding systems in
  multilayer soils: a parametric analysis. *IEEE Transactions on Power Delivery* 9(1),
  334–342. Tables 1 to 3, pages 335 and 338.
- Zou, J., Du, X., & Zhou, C. (2015). Fast calculation of the Green function of a point
  current source in a horizontal layered soil with a new complex path and its application in
  grounding system. *IEEE Transactions on Magnetics* 51(3), 7201204.
- Li, Z.-X., Chen, W., Fan, J.-B., & Lu, J. (2006). A novel mathematical modeling of grounding
  system buried in multilayer earth. *IEEE Transactions on Power Delivery* 21(3), 1267–1272.
  Table I, page 1270, with the values of Rancic, P. D., Stefanovic, L. V., & Djordjevic, D. R.
  (1996). An improved linear grounding system analysis in two-layer earth. *IEEE Transactions
  on Magnetics* 32(5), 5179–5187.
- Güemes, J. A., & Hernando, F. E. (2004). Method for calculating the ground resistance of
  grounding grids using FEM. *IEEE Transactions on Power Delivery* 19(2), 595–600. Page 598.
- Cafaro, G., Montegiglio, P., Torelli, F., et al. (2015). Influence of LV neutral grounding on
  global earthing systems. *IEEE 15th International Conference on Environment and Electrical
  Engineering*. Tables I, II and IV, Figures 3 and 6.
- Küchler, B. (2024). *Modellbasierte Berechnung der frequenzabhängigen Stromverteilung in
  räumlich ausgedehnten Erdungssystemen*. Dissertation, TU Dresden. Table 5.1, page 102,
  and Figure 5.4, page 105; Table 5.2, page 108, and Figure 5.13, page 113.
  [PDF](https://www.econs-dresden.de/wp-content/uploads/2024/08/2024-Benjamin-Kuechler.pdf)
- CIGRE Technical Brochure 880 (2022). *Power cable rating examples for calculation tool
  verification*. Working Group B1.56.
- Koch, W. (1950). Erdungsmaßnahmen für Höchstspannungsanlagen mit geerdetem Sternpunkt.
  *Elektrotechnische Zeitschrift* 71, 89–91 (entry after Oeding and Oswald, page 1088; the
  measurement as reported in IEEE Std 80-2013, Annex G).
- EPRI TR-100622 (1992). *Substation Grounding Programs*, volumes 1 to 5 (as quoted in IEEE
  Std 80-2013).
- *Earthing_System*, open-source program for earthing systems (GPL-3.0). Values of its test
  `tests/test_v140_three_layer.py`: <https://github.com/emadroshandel/Earthing_System>
- Werthmüller, D. (2017). An open-source full 3D electromagnetic modeler for
  1D VTI media in Python: empymod. *Geophysics* 82(6), WB9–WB19.
