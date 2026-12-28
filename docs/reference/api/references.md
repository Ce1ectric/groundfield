# References

`groundfield.references` collects the closed-form results of the
classical literature that the numerical backends are validated
against. They are independent of the solver code. Rods, rings, strips,
stars and grids are checked against them; other shapes are compared with
the same wires in another form and between the engines, and `fem` with
independent solutions (see the
[validation page](../../explanation/validation.md)).

| Module | Source | Content | Used to check |
|---|---|---|---|
| `dwight1936` | Dwight, *Calculation of Resistances to Ground*, AIEE Trans., Dec. 1936, Table I | rod, two rods (close / far), horizontal wire, right-angle wire, 3/4/6/8-point star, buried ring, strip, round and vertical plate, hemisphere | grounding resistance of the image and MoM families in homogeneous soil |
| `ieee80` | IEEE Std 80-2013, Eq. 57 (Sverak) | resistance of a horizontal grid | grids; the examples of Annex B and Annex H of the standard are solved in `tests/test_ieee80_benchmark.py`, see [published earthing networks](../../explanation/published-networks.md) |
| `oeding` | Oeding and Oswald, *Elektrische Kraftwerke und Netze* (Springer, 2016), ch. 9 | loop self and mutual inductance per unit length, internal inductance | Neumann inductance of distributed conductors |
| `carson` | Carson, Bell Syst. Tech. J. 5(4), 1926, pp. 552–554 | the five examples printed in the paper and four values of its integral from an own quadrature | the Carson correction $P, Q$ |
| `earth_return` | first terms of Carson's series (Eqs. 34, 35), in the form of IEC 60909-3:2009, Eqs. (34) to (36) | self and mutual earth-return impedance per unit length, equivalent depth $D_e$, $R' = \omega\mu_0/8$ | the assembled Sommerfeld/Pollaczek stack |
| `pollaczek` | Pollaczek (1926) for the homogeneous earth, Tsiamitros et al. (2005) for two layers: Eq. (8) with both conductors in the upper layer, Eq. (A.16) with one in each; with both in the lower layer, which the article leaves out, from the same continuity conditions | earth-return impedance of buried conductors (self, mutual, conductor–earth loop) | layered earth return |

## Mathematical and physical context

All formulas assume the same physics as the solver — quasi-static
fields, linear isotropic soil — but in idealised geometries where the
boundary-value problem has a closed or semi-closed solution. Two
examples:

- **Driven rod** of length $L$ and radius $a$, top at the surface of a
  homogeneous soil (Dwight 1936):
  $R = \dfrac{\rho}{2\pi L}\left(\ln\dfrac{4L}{a} - 1\right)$.
- **Buried conductor** in the upper layer of a two-layer soil (Tsiamitros et
  al. 2005; homogeneous soil: Pollaczek 1926): the self impedance per unit
  length is
  $Z' = \dfrac{j\omega\mu_0}{2\pi}\left[K_0(\gamma_1 r) +
  \int_0^\infty F(\lambda)\,d\lambda\right]$ with the geometric mean radius
  $r$, $\gamma_1 = \sqrt{j\omega\mu_0/\rho_1}$ and the modified Bessel function
  $K_0$ for the direct field; $F$ holds the exact reflections at the
  surface and at the lower layer. For $\rho_1 = \rho_2$ the reactance agrees
  with the closed form of `earth_return` within 0.2 % down to a depth of
  1 m (30 … 3000 Ω·m, 50 Hz … 1 kHz). For $\rho_1 \neq \rho_2$ it lies
  between the values of the two homogeneous soils as long as the upper
  layer is thinner than about 0.65 of its skin depth.

The references differ in accuracy. Dwight's formulas take an even current
along the wire. The rod formula reads 0.9 % high in benchmark B2 (3 m long,
radius 8 mm), the ring formula 0.5 % in B3 and 0.1 % for the ring of
tutorial T01.
Sverak's grid formula is an estimate and reads high: 4 … 5 % above the
engines for the 70 m grid of IEEE Std 80, example B-1, 11 % for 20 m with
meshes of 5 m, 18 % for 10 m with the same meshes and 29 % for a single mesh
of 5 m.

## Example

```python
import groundfield as gf
from groundfield.references import dwight1936, ieee80


def resistance(kind, **geometry):
    """Grounding resistance in Ω of one electrode in 100 Ω·m soil."""
    world = gf.create_world(soil=gf.HomogeneousSoil(rho=100.0))
    electrode = gf.create_electrode(world, kind, name="e", **geometry)
    gf.create_source(world, attached_to="e", magnitude=1.0)
    return gf.create_engine().solve(world).input_impedance()[0].real, electrode


R_rod, rod = resistance("rod", position=(0.0, 0.0, 0.0), length=3.0)        # 35.99 Ω
R_grid, grid = resistance(
    "grid_mesh", corner=(-10.0, -10.0, 0.5), size=(20.0, 20.0), n_x=5, n_y=5
)                                                                             # 2.31 Ω

R_dwight = dwight1936.rod(rho=100.0, length=3.0, radius=0.005)               # 35.99 Ω
R_sverak = ieee80.grid_resistance_sverak(
    rho=100.0, total_conductor_length=grid.total_length(), area=400.0, depth=0.5
)                                                                             # 2.54 Ω
assert abs(R_rod / R_dwight - 1) < 1e-3     # closed form: agreement to 0.01 %
assert abs(R_grid / R_sverak - 1) < 0.10    # empirical estimate: 9 % for this small grid
```

## API reference

::: groundfield.references.dwight1936
    options:
      heading_level: 3

::: groundfield.references.ieee80
    options:
      heading_level: 3

::: groundfield.references.oeding
    options:
      heading_level: 3

::: groundfield.references.carson
    options:
      heading_level: 3

::: groundfield.references.earth_return
    options:
      heading_level: 3

::: groundfield.references.pollaczek
    options:
      heading_level: 3
