# Postprocess

The `postprocess` package turns a `FieldResult` into engineering
quantities: potentials and their plots, touch and step voltages with the
EN 50522 limits, the current sharing between electrodes and conductors,
parameter sweeps and convergence studies, and the reduced `rho-f` models
that are exported to `groundinsight`. Every function is available at the
top level (`gf.touch_voltage`) and in the namespaces `gf.plot`,
`gf.safety` and `gf.fit`.

## Mathematical and physical context

**Potentials.** After the solve the leakage currents $I_k$ of the
segments are known, and the potential anywhere in or on the soil is the
superposition $\varphi(\mathbf{r}) = \sum_k G(\mathbf{r}, \mathbf{r}_k)\,I_k$
with the Green's function of the soil (homogeneous or two-layer).

**Touch and step voltage** (EN 50522:2022, IEC 61936-1). A person
touches an accessible conductive part at the potential
$U_\text{part}$ of the earthing system it is bonded to and stands on the
surface 1 m away from it (EN 50522's conventional position):

$$
U_{vT} = U_\text{part} - \varphi(\mathbf{r}_\text{feet}),
\qquad
U_{vS} = \varphi(\mathbf{r}_1) - \varphi(\mathbf{r}_1 + d_\text{step}\,\hat{\mathbf{e}}).
$$

These are the prospective (open-circuit) values, without a body current.
The touch voltage $U_T$ under body current is smaller, so comparing
$U_{vT}$ with the permissible touch voltage $U_{Tp}$ is on the safe side.

`touch_voltage_at_part` evaluates $U_{vT}$ at a touch point, an accessible
metal part above ground (a station housing or door, a mast, a fence
post, a service connection box): the feet stand on the circle of radius
$d$ (default 1 m) around the part, optionally only in given directions
or outside the outlines where nobody can stand, and $U_\text{part}$ is
the potential of the electrode or junction the part is bonded to — a
PEN junction at a house gives the transferred potential. Where the
parts are not known, `touch_voltage` and `touch_voltage_envelope` take
the electrode itself as the touched part, $U_\text{part} = U_E =
\varphi_\text{cluster}$, with the feet at distance $d$ from its
footprint, the horizontal projection of its wires; the envelope walks
all around it. It samples nothing inside the footprint by default (there
stands the station, the house, the steel structure or the mast); for
open-air grids such as a substation yard, `interior="meshes"` adds the
centres of the meshes (the analogue of the IEEE 80 mesh voltage) and of
a ring, `interior=True` also the inside of closed polylines.
`permissible_touch_voltage_en50522(t_f)` follows Figure 8 / Table B.4 of
EN 50522:2022 up to 10 s and returns 80 V for every $t_f > 10$ s,
including an uncleared fault (`math.inf`), the value the standard allows
for current-flow durations considerably longer than 10 s;
`permissible_prospective_touch_voltage_en50522` returns the limit
$U_{vTp}$ for $U_{vT}$: it adds the body current times the resistances of
hand, footwear and surface layer to $U_{Tp}$ (Equation (A.3) in A.2 of the
standard, repeated in B.4), which itself contains the body impedance. For a
fault current with harmonics, `touch_voltage_spectrum` returns the true-RMS
value $U_{vT,\text{rms}} = \sqrt{\sum_k \lvert U_{vT,k}\rvert^2}$ over the
frequencies of the spectrum.

**Current sharing.** `cluster_current_balance` and
`electrode_current_table` list the current every cluster and electrode
leaks into the soil; `split_factor` is the share of a source current
that leaves through the soil at the feeding cluster (the rest flows
away through conductors). No function returns the reduction factor
$r = I_E/(3 I_0)$ of a line with cable screens or an earth wire; a model
that contains the line and its earthed screens includes the reduction.

**Reduced models.** The quantity a reduced model describes is selected
with `quantity=` (`"input"`, the default, `"cluster"` or `"electrode"`,
see the [quickstart](../../getting-started/quickstart.md)). Two families:

- *vector fitting* (Gustavsen and Semlyen 1999) of a rational function
  in $s = j\omega$ at a fixed soil,
  $Z(s) \approx R_\infty + sL_\infty + \sum_k r_k/(s - p_k)$, with a
  passivity check ($\operatorname{Re}Z \ge 0$) before export;
- the *standard form* fitted over a $\rho$ and $f$ sweep (for layered
  soil $\rho$ is the effective resistivity of each solved soil, see
  [Soil](soil.md#effective-resistivity)),

  $$
  Z(\rho, f) = k_0 + k_1\rho + (k_2 + jk_3)\,f + (k_4 + jk_5)\,f\rho ,
  $$

  with relative weights by default; `max_relative` is the quality figure
  to check (a fit above 5 % warns with `RhoFStandardQualityWarning`).

**Validity.** Quasi-static range $f < 1\,\mathrm{kHz}$. The image family
assumes a uniform current per unit length on each straight wire of an
electrode (user decision Q30): near grids,
meshes, stars, strip ends, bonded multi-electrode clusters, passive rings, and
rings and closed polylines with an uneven current (other wires near them, or a
long foundation) its surface potentials are impedance-grade, not field-grade, and the safety helpers warn with
`UniformCurrentFieldWarning` (re-solve with `backend="mom"` for field-grade
values). `FieldResult.potential` takes the segments as the solve did, as lines
or, with `kernel="point"`, as points at their midpoints. For such a result the
helpers evaluate line sources with the same currents as well where a foot is
within 1.25 segment lengths of a segment, and warn with
`PointKernelDistanceWarning` where the largest voltage changes by 5 % or more
(use the default line kernel). `FieldResult.potential` and everything built on it
support homogeneous and two-layer soil only.

## Example

A ring earth carrying a fault current of 100 A at 50 Hz, the touch
voltage 1 m outside its footprint, checked against a second backend and
against the EN 50522 limit for a fault cleared in 0.5 s:

```python
import groundfield as gf

world = gf.create_world(soil=gf.TwoLayerSoil(rho_1=100.0, rho_2=300.0, h_1=2.0))
gf.create_electrode(world, "ring", name="g1", center=(0.0, 0.0, 0.8), radius=3.0)
gf.create_source(world, attached_to="g1", magnitude=100.0)
result = gf.create_engine(frequencies=[50.0]).solve(world)

U_E = result.electrode_potentials["g1"][0]                       # 1381 V
U_vT = gf.touch_voltage(result, world, electrode="g1", distance=1.0)  # 525 V
U_vS = gf.step_voltage(result, position=(3.0, 0.0, 0.0), direction=(1.0, 0.0, 0.0), world=world)
U_Tp = gf.permissible_touch_voltage_en50522(0.5)                  # 225 V (Table B.4)

mom = gf.create_engine(backend="mom", frequencies=[50.0]).solve(world)
U_vT_mom = gf.touch_voltage(mom, world, electrode="g1", distance=1.0)  # 525 V

assert abs(U_E - 1380.9) < 0.5 and abs(U_vT - 525.3) < 0.5
assert abs(U_vT - U_vT_mom) < 1e-6 * abs(U_vT)  # a lone ring has a uniform current
assert U_Tp == 225.0 and abs(U_vT) > U_Tp       # this earth needs a closer look
assert 0 < U_vS.real < U_vT.real
```

The how-to guide [Assess touch voltages](../../how-to/assess-touch-voltages.md)
and tutorial T08 show the complete assessment (touch points, transferred
potential, envelope, prospective touch voltage, spectrum); tutorial T04
the frequency response and the `rho-f` fits.

## Safety (touch and step voltage)

::: groundfield.postprocess.safety
    options:
      heading_level: 3

## Current sharing

::: groundfield.postprocess.current_balance
    options:
      heading_level: 3

## Sweeps and convergence studies

::: groundfield.postprocess.sweep
    options:
      heading_level: 3

::: groundfield.postprocess.convergence
    options:
      heading_level: 3

## Vector fitting

::: groundfield.postprocess.vector_fitting
    options:
      heading_level: 3

## Standard rho-f form

::: groundfield.postprocess.rho_f_standard
    options:
      heading_level: 3

## Potential plots

::: groundfield.postprocess.plotting
    options:
      heading_level: 3

## Geometry plots

::: groundfield.postprocess.geometry_plot
    options:
      heading_level: 3
