# Published earthing networks

This page compares groundfield with earthing resistances and line impedances
that other people computed with other programs: the grids of IEEE Std 80
Annex B, rods through three soil layers, and earthed lines over layered soil.
Read it to judge the engines on cases from the literature. The generated
[validation page](validation.md) covers closed forms and comparisons between
the engines.

The comparisons run as tests: `tests/benchmarks/test_published_networks.py`.

## Mathematical and physical context

The earthing resistance $R_g$ of a grid in uniform soil is the ratio of its
potential rise to the current it leaks, $R_g = \varphi_\text{grid}/I$. The
wires share one potential, and the current crowds to the edge of the grid. The
standard's own hand formula (Sverak, `groundfield.references.ieee80`) replaces
the wires by an equivalent plate,

$$
R_g = \rho\left[\frac{1}{L_T} + \frac{1}{\sqrt{20A}}
\left(1 + \frac{1}{1 + h\sqrt{20/A}}\right)\right],
$$

with the soil resistivity $\rho$ in Ω·m, the total wire length $L_T$ in m, the
area $A$ in m² and the depth $h$ in m. For example B-1 it gives 2.78 Ω, the
computer program behind Annex B 2.67 Ω. The reference values below are those
of the computer program.

## IEEE Std 80-2013, Annex B

Grids of 7 m meshes in 400 Ω·m, 0.5 m deep, conductor diameter 10 mm.
Reference: the EPRI TR-100622 program as printed in the standard, with two
decimals (0.2 %). The values and the rod positions of examples B-3 and B-4
were taken second-hand from the test cases of the open-source program
`Earthing` (github.com/manuvarkey/Earthing).

| Example | Grid | Rods | Reference | `image` | `mom` |
|---|---|---|---|---|---|
| B-1 | 70 m × 70 m | none | 2.67 Ω | −0.13 % | −0.84 % |
| B-2 | 70 m × 70 m | 20 of 7.5 m | 2.52 Ω | −0.51 % | −1.16 % |
| B-3 | 84 m × 63 m | 38 of 10 m | 2.28 Ω | −0.06 % | −0.93 % |
| B-4 | L shape, 1575 m of wire | 24 of 7.5 m | 2.34 Ω | −0.10 % | −0.94 % |

Both engines ran with 1.75 m segments. `mom` lies 0.7 … 0.9 % below `image`,
because it solves the current of every segment, while `image` spreads the
current of a wire evenly over it, which reads a little high
([known limitations](../reference/known-limitations.md#current-ansatz-and-source-kernels)).
Halving the segments moves `mom` by −0.04 % for example B-1.
The corner-mesh voltages of the annex are not compared, because the standard
does not say where in the mesh the program evaluates them.

Example B-1:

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

## A rod through three layers

Four rods that cross both interfaces of a three-layer soil. Reference:
finite-volume values from the tests of the open-source program
`Earthing_System`. The integral engines take rods through one interface, so
the axisymmetric `fem` model answers.

| Layers in Ω·m (thicknesses in m) | Rod | Reference | `fem` |
|---|---|---|---|
| 300 / 30 / 3000 (1.0, 1.5) | 0.3 … 4.3 m | 29.885 Ω | within 0.1 % |
| 50 / 800 / 20 (1.0, 2.0) | 0.5 … 6.5 m | 5.4196 Ω | within 0.1 % |
| 164.5 / 71.6 / 203.7 (1.2, 10.6) | 0 … 15 m | 8.038 Ω | within 0.1 % |
| 1000 / 100 / 10 (0.5, 2.0) | 0.2 … 5.2 m | 3.2854 Ω | within 0.1 % |

## Earthed lines over layered soil

Two parallel lines of 100 m, 50 m apart and 0.7 m deep, earthed at both ends.
Reference: `empymod` 2.7.0 (Werthmüller 2017), which evaluates the full
electromagnetic field of the layered half-space. Compared is the change of
the mutual impedance between direct current and 50 Hz or 1 kHz. The solve
evaluates the part per length at every frequency and keeps the part of the
line ends at direct current; with the missing term added the change agrees
within 2 % in all four soils. Without it the reactance reads 1.7 to 2.7 times
too high over a conductive top layer and 15 … 18 % too low over the
conductive lower layer (1000 / 30 Ω·m). The term, its size in
networks and the warning are described under
[line ends in layered soil](earth-return.md#line-ends-in-layered-soil).

## Literature

- IEEE Std 80-2013. *IEEE Guide for Safety in AC Substation Grounding*,
  Annex B (sample calculations) and Sverak's formula for $R_g$.
- EPRI TR-100622 (1992). *Substation Grounding Programs*.
- Werthmüller, D. (2017). An open-source full 3D electromagnetic modeler for
  1D VTI media in Python: empymod. *Geophysics* 82(6), WB9–WB19.
