# ADR-0007: Cross-layer electrodes and conductors

| | |
|---|---|
| **Status** | Accepted — step 1 (interface split), layer-aware post-processing and the mom lift implemented 2026-07-09 (audit WP-D; see the amendment at the end); amended 2026.11 (review pass 10: one owner per layer, slivers, reciprocity; wave 3), 2026-12 (line form of the field, cut conductors) and 2026-12-26 (the limits of the point form next to $h_1$ concern `kernel="point"` only); limits of $\rho_2$, number of image terms and validation list corrected 2026-12-28 (last section) |
| **Date** | 2026-05-07 |
| **Deciders** | Project maintainers |
| **Scope** | `groundfield` |

## Context

Every layered-soil backend currently rejects worlds in which any
electrode segment crosses a layer interface:

```
ValueError: image_2layer: a segment lies below the layer interface
(z_max = 2.500 m, h_1 = 1.000 m). The current backend assumes all
electrodes sit in the upper layer.
```

This precondition exists in `image_2layer`, `mom_sommerfeld`,
`cim` and `bem`. The reason is purely numerical: the Tagg/Sunde
image series and the Sommerfeld kernel as currently implemented
both assume **source and observer in the same upper layer**. The
mathematical Green's function for two-layer earth supports
arbitrary layer combinations, the implementation just hasn't been
extended yet.

For typical applications this is a **blocking limitation**.
Realistic geometries that we *must* be able to compute include:

- **Driven rods (Tiefenerder)** of 1.5–3 m length at house
  connections that pass through the typical $h_1 = 0.5\,$m to
  $5\,$m upper layer into the lower one.
- **Foundation electrodes** at depths around 0.8–1.5 m that may
  straddle a thin top layer.
- **MV cable shields** routed at 1.0–1.5 m depth, often below the
  resistive top layer of dry-fill / paving.
- **Cable cabinets and substations** with deep grounding stars.

Without cross-layer support the user has to either truncate the
geometry artificially (wrong physics) or thicken the upper layer
beyond physical reality (wrong soil model). Neither option is
acceptable for typical cases.

## Decision

### Physical model

For a 2-layer earth (upper layer $\rho_1$ thick $h_1$, lower
layer $\rho_2$ semi-infinite), the electric Green's function for
a source at depth $z_s$ observed at depth $z$ has four pair-type
cases that depend on which layer the source and the observer
inhabit:

$$
G(\vec r, \vec r')\;=\;\begin{cases}
G_{uu}(\vec r,\vec r') & 0\le z, z_s\le h_1 \quad\text{(both upper)} \\
G_{ul}(\vec r,\vec r') & 0\le z\le h_1,\; z_s>h_1 \\
G_{lu}(\vec r,\vec r') & z>h_1,\; 0\le z_s\le h_1 \\
G_{ll}(\vec r,\vec r') & z, z_s>h_1 \quad\text{(both lower)}
\end{cases}
$$

With $G_{ul} = G_{lu}$ by reciprocity. Each of the four kernels
has a closed-form image-series representation *and* a direct
Sommerfeld-quadrature representation. For source and observer
at the surface both are printed in Sunde 1968 (Eqs. (2.38) and
(2.39), p. 51). With
$K = (\rho_2 - \rho_1)/(\rho_2 + \rho_1)$ the limits are:

- $\rho_2 = \rho_1$ ($K = 0$): all four collapse to the homogeneous
  kernel.
- $\rho_2 \to \infty$ ($K \to 1$), an **insulating** bottom: no current
  enters the lower layer, but the potential there does not vanish. The
  factor $2\rho_1\rho_2/(\rho_1 + \rho_2)$ of $G_{ul}$ tends to
  $2\rho_1$. The current has to leave sideways through the upper layer,
  so $G_{uu}$ and $G_{ul}$ both grow without bound, like
  $\rho_1/(2\pi h_1)\,\ln(\rho_2/\rho_1)$.
- $\rho_2 \to 0$ ($K \to -1$), a perfectly **conducting** bottom:
  $G_{ul} \to 0$, and $G_{uu}$ tends to the image series with $K = -1$.

### Implementation strategy — three phases

This ADR ships **Phase A** in the same release. **Phase B** and
**C** are explicit follow-up work documented here so the API
contract is stable.

#### Phase A — Discretiser split + uniform numerical kernel

1. **Discretiser split.** `_discretize_electrode` and
   `_discretize_conductor` get a new optional argument
   `layer_interfaces=[h_1, h_2, ...]`. When a segment would cross
   a layer boundary at depth $h_k$, it is split at that depth
   into two segments. After this step every segment lies fully
   in exactly one layer; a new `_Segment.layer_index` field
   records which.
2. **Layered Green's-function kernel.** A new
   `coupling.layered_green` module evaluates
   $G_{ij}(\vec r, \vec r';\,\rho_1,\rho_2,h_1)$ for any pair
   $(i, j) \in \{u, l\}^2$ via direct Hankel-transform numerical
   integration of the spectral solution to the 2-layer matching
   problem. The kernel is consumed by all four layered backends.
3. **Lift the preconditions.** `z_max < h_1` is replaced by a
   discretiser-split call. Every segment-pair entry in the
   reaction matrix uses the appropriate kernel
   $G_{uu}, G_{ul}, G_{ll}$ depending on the layer indices.
4. **Image-series fast path** (Tagg/Sunde) is preserved for the
   common $G_{uu}$ case; the slower spectral-quadrature path is
   used for $G_{ul}$, $G_{lu}$, $G_{ll}$.

#### Phase B — Closed-form image series for ll and ul (planned)

The Tagg/Sunde image series for $G_{ll}$ uses the lower-to-upper
reflection coefficient $-K$ and an image structure analogous to
the $uu$ series; the $ul$ case carries a transmission factor
$(1 + K)$ and progressively deeper "transmitted-then-reflected"
images. Both are derivable in closed form and will replace the
slower spectral-quadrature path in `_layered_green_kernel` for
typical worlds with many cross-layer segments.

**Speedup target**: Phase A's geometric Sommerfeld quadrature is
$\mathcal{O}(N_\lambda)$ per pair (≈ 128 spectral evaluations
per pair × 9 line-line samples = 1 152 evaluations per diagonal
entry, 128 per off-diagonal). Phase B's truncated image series
stops, like the $uu$ series of the code, at the tail bound
$|K|^{n+1}/(1 - |K|) < \text{tol}$: after 20 terms for $|K| = 0.5$, 77
for 0.818 (contrast 10) and 277 for 0.942 (1000 / 30 Ω·m) at the default
$\text{tol} = 10^{-6}$. Each term is a cheap $1/r$ — speedup factor ≈
**30–100x**, estimated with 10–30 terms.

**API contract**: no public API change. The dispatcher in
`_two_layer_self_kernel_factory(allow_cross_layer=True)` will
automatically pick the closed-form path when both
$z_i, z_j \le h_1$ + Tagg/Sunde-uu (already implemented), and
the new closed-form $ll$ and $ul$ helpers when one or both
segments are in the lower layer. The Sommerfeld quadrature stays
as a sanity check.

**Validation programme for Phase B** (when implemented):

1. ll vs Phase-A Sommerfeld at $f = 0$ Hz, ρ_2/ρ_1 = 10, h_1 = 1 m,
   z = z_s = 2 m, s = 0.1 m → ≤ 0.5 % rel difference.
2. ul vs Phase-A Sommerfeld in the symmetric configuration
   (same parameters, different z, z_s) → reciprocity check
   ≤ 1e-9 abs.
3. ρ_1 = ρ_2 limit: every term beyond $K^0$ vanishes, the series
   reduces to the homogeneous free-surface image — bit-exact.
4. End-to-end: 1 km PEN on a 2-layer world with rod tip 1 m below
   h_1 — Phase B vs Phase A on the cluster impedance ≤ 1 % rel,
   wall-clock speedup ≥ 30x.

**Status**: deferred to a focused follow-up where the
derivation can be cross-checked against published
worked examples. For production-grade single-frequency runs at $\lesssim
500$ segments, the Phase A path is acceptable (a few seconds per
solve); Phase B becomes essential for the **parameter-sweep
phase** of large parameter studies (many EFH counts × multiple soil
models × multiple frequencies).

#### Phase C — `n \ge 3` layers (deferred)

The `MultiLayerSoil` case generalises the 2-layer image series
to a recursion over the layers (Sunde 1968, Eqs. (2.46) and (2.47))
with reflection coefficients $\Gamma_k(\lambda)$ at each interface.
This is consistent with
the existing `image_nlayer` dispatcher and the Sommerfeld
formulation in `solver/cim.py` / `solver/bem.py`. Phase C is a
straightforward extension once Phase A is stable.

### API impact

- `Engine` schema is unchanged.
- `World` / `Conductor` / `Electrode` are unchanged.
- `_Segment` gains a `layer_index: int` field.
- `_discretize_electrode`, `_discretize_conductor` accept
  `layer_interfaces` and split there.
- All four layered backends drop the `if z_max >= h_1: raise`
  check and dispatch the kernel by `(layer_i, layer_j)`.
- The user-visible behaviour is **strictly additive**: every
  geometry that worked before continues to produce the same
  result; geometries that were rejected before now produce a
  meaningful FieldResult.

## Validation

`tests/test_cross_layer.py`, unless another file is named:

1. **Homogeneous limit** ($\rho_1 = \rho_2$): the cross-layer kernel
   reproduces the homogeneous kernel (within 1 %; at equal depths within
   $10^{-8}$, `tests/test_pass9_layered_green.py`), and a rod through
   $h_1$ has the impedance of the homogeneous backend to round-off
   (`tests/test_cross_layer_owners.py`).
2. **Insulating limit** ($\rho_2 \to \infty$): every tenfold $\rho_2$
   raises $G_{uu}$ and $G_{ul}$ by $\rho_1 \ln 10/(2\pi h_1)$, within
   $10^{-3}$.
3. **Conducting limit** ($\rho_2 \to 0$): $G_{ul}$ vanishes, and $G_{uu}$
   equals the image series with $K = -1$ within $10^{-5}$.
4. **Discretiser split**: no segment of a rod through $h_1$ lies in both
   layers (`tests/test_audit_layer2.py`). With `segment_length` = 1 m a 3 m
   rod with its head at 0.5 m and $h_1 = 1.5$ m has one segment in layer 1
   and two in layer 2.
5. **Cross-engine consistency** for a rod through the interface: the
   image family is within 2 % of `mom`
   (`tests/test_cross_layer_owners.py`). `cim` and `bem` are names of
   these two since 2026.11 ([ADR-0002](0002-engine-family.md)).
6. **Driven rod**: the resistance of a 2 m rod through $h_1 = 1$ m in
   100 / 1000 Ω·m lies between the values of the same rod in either soil
   alone. Also checked are the potential, which is continuous at $h_1$
   (`tests/test_audit_layer2.py`), and the reciprocity of the kernel and,
   in `tests/test_reciprocity.py`, of the reaction matrix and of the
   transfer impedances. There is no closed formula for a rod in two layers
   in the tests.
7. **Layered sweep**: a notebook of that time, which is not in the
   repository, ran through every $h_1 \in \{0.5, 1.0, 2.0, 5.0, 10.0\}$
   without error.
8. **DC reproducibility regression**: every old test that uses
   `z_max < h_1` continues to pass bit-exact.

## Consequences

### Positive

- **realistic geometries run.** Driven rods, foundation
  electrodes, deep meshes — all supported on every layered
  backend.
- The Sommerfeld kernel in `mom_sommerfeld` becomes more
  general; this also lifts ADR-0006's Pillar B layered
  Sommerfeld coupling for cross-layer wires.
- Layered earth no longer needs a `UserWarning` anywhere in the
  stack. Carson series remains as the asymptotic option but is
  honest about its limitation: per-meter formula × length, top
  layer only.

### Negative

- Phase A's spectral-quadrature path for cross-layer pairs is
  slower than the closed-form image series. For typical worlds with
  ≲ 1000 segments and a single-frequency or short-frequency
  sweep this is acceptable; for very large worlds Phase B is
  the optimisation lever.
- Discretiser splits add segments at layer interfaces; the total
  segment count grows by ~$O(n_\text{cross})$ where
  $n_\text{cross}$ is the number of conductors crossing
  interfaces. For typical this is small.

### Neutral

- Default behaviour unchanged for all geometries that previously
  worked.
- The new `_Segment.layer_index` field is exposed but not
  documented as a public API — internal solver detail.

## References

- **Sunde, E. D.** (1968). *Earth Conduction Effects in
  Transmission Systems*, Dover. Two layers: 2.5, Eqs. (2.27) to (2.39);
  any number of layers: 2.7, Eqs. (2.44) to (2.50). Source and
  observer at the surface.
- **Tagg, G. F.** (1964). *Earth Resistances*, George Newnes.
- **Wait, J. R.** (1970). *Electromagnetic Waves in Stratified
  Media*, 2nd ed., Pergamon. Ch. II — general
  reflection-coefficient algebra.


---

## Amendment 2026-07-09 — WP-D (audit 2026-07-08)

Three gaps between this ADR and the implementation were closed:

1. **Step 1 (interface-split discretiser) is now implemented.** The
   original phase plan promised segments that never straddle the
   interface; the discretiser had ignored `layer_interfaces` and
   assigned straddling segments by midpoint (mis-assignment up to
   `ds/2`). Rods and sloped strips now split at `h_1` in every
   layered backend; a margin warning fires when the deepest segment
   ends within `2·segment_length` above `h_1`.
2. **Post-solve field evaluation dispatches by layer.**
   `FieldResult.potential` and the `solve_mutual_*` probe kernels
   used the upper-layer image series for all points (measured +7 %
   at z = 7 m, +25 % at z = 12 m for K = +0.818); layer-2 pairs now
   use the spectral kernel (`two_layer_probe_matrix`).
3. **`mom` no longer rejects cross-layer worlds** — the action item
   "lift the remaining backends" is done for the n = 2 family
   (mom/cim/bem and the mom_sommerfeld diagonal all dispatch the
   cross-layer kernel; n ≥ 3 cross-layer raises everywhere).

Performance note: the cross-layer reaction-matrix correction is now
grouped by depth pairs (one spectral BVP solve per (z_i, z_j) group
instead of per matrix entry) and cached across the kernel calls of
one solve — a 3-rod cross-layer world dropped from 33.7 s to 4.6 s
on the audit sandbox with identical results.

---

## Amendment 2026.11 — one owner per layer, slivers, reciprocity, line kernel (review pass 10)

Findings 10.15 (F02), 10.25, 10.26, 10.28, 10.32 and 10.50 (F43).

1. **Current per layer.** The image family carries one uniform current per
   owner. An electrode that crosses an interface is now one owner **per
   layer it reaches**, all in its cluster — the model of two rods bonded
   at $h_1$ (10.15). With one owner across the interface a 12 m rod
   through $h_1 = 5$ m in 1000 / 30 Ω·m soil was 566 % above the
   per-segment `mom` solution; it is now within the ansatz error of
   `mom`. `solve_mutual_matrix` / `solve_mutual_field` follow the same
   split, and the diagonal of the mutual matrix is the length-weighted
   cluster impedance over all owners (10.26).
2. **Slivers.** The point kernel takes the Galerkin self term below
   $L/a = 2.99$ (10.32). Every interface cut is kept, however short the
   piece beyond it. (A first version dropped cuts that would leave a
   piece shorter than the wire diameter, `SLIVER_RADII = 2`; that
   ignored the contact with the other layer — a 4.5 m rod in
   1000 / 30 Ω·m jumped from 195.0 to 128.6 Ω between 15.9 and 16.1 mm of
   tip penetration — and was replaced before the release, second
   adversarial audit A2S-01. The Galerkin self term and the line
   kernel's parallel-pair integral are evaluated without cancellation
   for such pieces.) The diagonal evaluates the closed-form $1/R$ terms
   of the layered correction at the wire radius instead of their
   default clamp $h_1/200$, which took 68–84 % of the correction of every
   piece within $h_1/400$ of the interface (a ring at $h_1$ = 5 m read
   −5.29 Ω; third adversarial audit A3S-01); off the diagonal they are
   regularised at the 1 mm of the point forms. What remains at a rod end
   is a limit of the thin-wire model, which has no end face: +21 % with
   the tip exactly at $h_1$ against a solid-rod reference, −4.6 % 1 mm
   past it; such ends warn (`InterfaceContactWarning`, A3S-05).
3. **Reciprocity and the line kernel.** With the exact line kernel
   (ADR-0015) the direct term of a pair in different layers carries the
   transmitted resistivity $2\rho_1\rho_2/(\rho_1+\rho_2)$ and the
   near-singular interface image of the layered correction is a Galerkin
   integral for near pairs; the reaction matrix is reciprocal to round-off
   and the impedance of a rod through the interface changes by less than
   $10^{-4}$ per halving of the segment length.
4. **Point form on both sides.** The point-form guard of a horizontal
   wire within 0.387 (error) or 0.6 (warning) segment lengths of $h_1$
   applies above the interface too, where the series takes the image of
   the segment in the interface as a point source: a ring 1 µm above
   $h_1$ read −1931 Ω with the point kernel and the `mom` family (A3S-02).
   Since the amendment of 2026-12 below these limits hold only with every wire
   above $h_1$.
5. **Series bookkeeping.** Cross-layer solves report `series_used = False`
   and no false `SeriesTruncationWarning` (10.50); the post-solve field
   evaluation uses the series controls of the solve (10.25).
6. **`fem`** raises for an electrode through an interface its equivalent
   hemisphere does not reach (ADR-0002 amendment 2026.11).

## Amendment 2026.11 (wave 3) — line form, memory, speed

Finding 10.28 (the line kernel on the cross-layer path), 10.56 (memory),
the roadmap row *Vectorise the ADR-0007 cross-layer Sommerfeld path*.

1. **Line form of the layered correction.** With the line kernel the
   layered correction was evaluated between segment midpoints, except the
   interface image of near pairs in one layer. In two-layer soil it is an
   exact superposition of images in every layer combination (the
   generations of `layered_green._image_generation`): with
   $K = (\rho_2 - \rho_1)/(\rho_2 + \rho_1)$,
   $c = 2\rho_1\rho_2/(\rho_1 + \rho_2)$, $q = 2h_1$ and relative to the
   baseline of the source layer, $\rho_1 K^m$ at the four Tagg/Sunde images
   for two points in layer 1; $-\rho_2 K$ at $q - z_s$, $-\rho_2 K^2$ at
   $-z_s$ and $\rho_2(1 - K^2)K^m$ at $-z_s - mq$ in layer 2; $cK^m$ at
   $z_s \pm mq$ and $-z_s - mq$ ($m \ge 1$) across the interface. The
   spectral values stay the point form; each image adds its line-kernel
   correction as on the series path (far quadrupole term, blended Galerkin
   integrals of near pairs, Galerkin self images). A rod through the
   interface no longer depends on the segment length (within 9e-7 from
   2 m to 0.125 m, before 1.3e-4 … 2.4e-4) and the path reproduces the
   series for wires in the upper layer to 1.7e-7 (before 6.2e-4). The
   field of sources in the lower layer (`FieldResult.potential`,
   `solve_mutual_field`) stays in point form (until 2026.11.0; line form
   since, see the amendment 2026-12 below).
2. **Memory.** A depth group larger than one block is planned once from
   the range of its distances and evaluated in row chunks (bit-identical),
   and beyond the matrix budget the path works in row blocks like the
   series path: the AP1 station at 40 % penetration ($N$ = 2711) needs
   134 instead of 278 MiB (the within-layer path 126 MiB).
3. **Speed.** The path was grouped by depth since the 2026-07-08 audit;
   what remained were one LAPACK solve of a 3 × 3 system per quadrature
   node, twice per group — half the time of a cross-layer solve, and
   batching them into one call gains nothing. The system is eliminated in
   closed form, vectorised over the nodes: with the point kernel, which
   sees only that change, the AP1 station solves 1.6 … 2.0 times faster
   (5 … 40 % penetration); results move by round-off (the elimination is at
   least as accurate as LAPACK against a 50-digit reference). With the line
   kernel the far terms of point 1 cost about as much again at 40 %
   (performance page).

## Amendment 2026.11 (wave 3, audit W3A) — image pairs, cost, the point form

Audit W3A and the author's decision of 2026-11-15 (stream fw3xl; ADR-0015,
amendment W3A).

1. The images of the layered correction take the transverse distance of the
   wire from the image (ADR-0015); a ring 1 cm above a 1000 / 30 Ω·m
   interface is within 0.004 % of its exact thin ring (+1.60 % before), the
   rod through the interface within 1.4e-6 of the auditor's exact two-owner
   value, and the two paths agree to 1.8e-7 where both apply.
2. A segment's own image on the diagonal follows the rule of every pair:
   only where the segment reaches the image (before, a short segment took
   every far image of the world's longest segment); the far terms are
   evaluated on the upper half of the symmetric correction.
   The AP1 station at 40 % penetration solves in 1.35 s again (1.86 s at
   wave 3, 1.34 s before it; 2.35 s without numba), 16 house grids below
   $h_1$ = 0.5 m in 0.54 s (0.91 s, 0.29 s), with `image_far_field="point"`
   in 0.93 and 0.32 s (performance page).
3. With `Engine.image_far_field = "point"` the layered correction is in
   line form for the interface image of pairs in one layer only — near pairs
   blended, the diagonal at every distance — as before wave 3.

---

## Amendment 2026-12 — line form of the field, cut conductors

Findings 4 and 5 of the solver comparison of December 2026.

1. **Field of sources in the lower layer.** `FieldResult.potential` and
    `solve_mutual_field` took one point per segment for every pair that
    involves layer 2. They now add the line-kernel correction of point 1 of
    the wave-3 amendment to the spectral point values, per image generation,
    like the reaction matrix. With the image depths $z'$ of that list the
    potential of a segment with current $I$, length $L$ and centre
    $\mathbf r_c$ is

    $$
    \varphi(\mathbf r) = \sum_g \frac{w_g I}{4\pi L} \int_{-L/2}^{L/2}
    \frac{\mathrm ds}{\lvert\mathbf r - \mathbf r_c^{(g)}(s)\rvert} ,
    $$

    with $w_g$ the weight of image $g$ in Ω·m and $\mathbf r_c^{(g)}(s)$ the
    point at the arc length $s$ of its axis. What is left against an independent
    evaluation is the interpolation of the spectral point kernel: up to 3e-5
    along the surface in 500 / 100, 1000 / 30 and 30 / 1000 Ω·m, and some 1e-4
    over a lower layer that conducts much better (3.7e-4 in 100 / 1.02 Ω·m,
    $h_1$ = 7.8 m). The points put the potential at the surface above a bare conductor
    0.3 m below $h_1$ = 0.5 m in 500 / 100 Ω·m up to 131 / 51 / 9 / 1.5 % off
    with pieces of 10 / 5 / 2 / 1 m. The touch voltages there were too low,
    with 10 m pieces even of the wrong sign.

    Below a thin top layer with a high contrast the series has thousands of
    images. The first ones are summed one by one, the tail with a Gauss rule of
    the measure $K^m$ on panels for $K > 0$ and with the Euler transform for
    $K < 0$, so that a map costs at most some sixty images. The sum is good to
    5e-7 of the total against the plain series ($h_1$ = 0.01 … 2 m,
    $\lvert K\rvert$ up to 0.9999, pieces of 0.1 … 60 m). Every image, near or far, is
    evaluated with the exact logarithm and the 1 mm regularisation, so the
    potential on the axis of a wire at the interface is right for top layers of
    a few millimetres too. Tests:
    `tests/test_solver_comparison_2026_12.py::test_finding_4_potential_of_sources_in_the_lower_layer`,
    `::test_finding_4_mutual_field_agrees_with_the_solve`.

2. **Bare conductors are cut at the interfaces.** A leaking sub-piece of a
    distributed conductor (ADR-0003) that crosses a layer interface had one
    current density in both layers and was evaluated in the layer of its
    midpoint. It is now cut there, as electrodes are; each part is an owner of
    its own, and the longitudinal resistance is shared by length. A 30 m wire
    sloping from 0.8 m to 2 m through $h_1$ = 1.5 m in 300 / 50 Ω·m read up to
    +86 % in one piece and up to 6 % off in 2 … 6 pieces (12 % in
    1000 / 30 Ω·m). It reads
    +0.4 … +1.0 % now (against an independent Galerkin solution with 48
    segments). The 3-D `fem` makes the same cut, and each part is a port of its
    own. Tests: `::test_finding_5_bare_conductor_through_the_interface`,
    `::test_finding_5_resistance_is_shared_by_length`,
    `::test_finding_5_fem_potential_beside_the_conductor`.

3. **The point form takes the direction of the wire.** On the cross-layer path
    the three nodes of the diagonal (`mom`, `mom_sommerfeld`, `kernel="point"`)
    lay on a vertical line through the segment midpoint, whatever the direction
    of the wire. They lie on the segment now: with the length $L$, the midpoint
    depth $z$, the direction cosine $t_z$ and the Gauss nodes $x_i$ on
    $[-1, 1]$, at the depths $z + \tfrac{x_i}{2} L\,t_z$ and at the horizontal
    distances $\sqrt{a^2 + (x_i - x_j)^2 L^2 (1 - t_z^2)/4}$. A ring 0.2 m
    below $h_1$ = 1.2 m read +8 … −22 % and reads −1.0 … −1.3 % now (3 m radius,
    0.5 m segments, four soils). Rods keep their numbers.

    The guard refused every segment within 0.387 segment lengths of $h_1$, which
    is most bare conductors through it. On this path the limit is now 0.1
    segment lengths, without a warning. A conductor that is cut at $h_1$ keeps
    $0.5\,L\sin\alpha$ from it at every piece length, so the point form solves it
    from about 12° to the horizontal on: 384 leads at 52 … 64° in six soils read
    −1.2 … +0.1 % with two to five pieces, a lead at 15° in one piece +5.3 %. A
    flatter one is refused, and `image_2layer` takes it. The series path, with
    every wire above $h_1$, keeps its rule and the limits 0.387 and 0.6. Tests:
    `::test_finding_5_point_form_solves_a_sloping_lead`,
    `::test_finding_5_horizontal_wire_beside_a_wire_through_the_interface`,
    `::test_finding_5_point_form_refuses_a_wire_along_the_interface`,
    `::test_finding_5_the_limit_is_continuous_at_the_interface`.

## Amendment 2026-12-26 — the point form next to the interface is `kernel="point"` only

Since the [amendment of the same day to ADR-0015](0015-line-source-kernel-default.md#amendment-2026-12-26-the-line-kernel-is-the-default-of-the-mom-family-too)
`mom` and `mom_sommerfeld` use the line kernel by default, on the series path
and on the cross-layer path. The limits of point 4 of the amendment 2026.11
(0.387 and 0.6 segment lengths, "the point kernel and the `mom` family") and of
point 3 of the amendment 2026-12 (0.1 segment lengths, leads from about 12° to
the horizontal on) therefore concern `kernel="point"` only, in every backend.
The numbers given there for `mom` are those of the point kernel.

With the line kernel `mom` solves these wires like the image family. A ring of
3 m radius 1, 5 and 20 cm above and below $h_1$ in 1000 / 30 Ω·m
($h_1$ = 1.2 m) and 100 / 1000 Ω·m ($h_1$ = 0.75 m) has the impedance of
`image_2layer` to round-off, that of `mom_sommerfeld` within 5e-8. A bare 20 m
conductor that slopes from 0.7 m to 2.2 m through $h_1$ = 1.5 m, which the point
form refuses at every piece length, reads −0.02 … +0.19 % with pieces of 1 m and
+0.4 … +1.2 % in one piece against an independent thin-wire solution.

In three or more layers the images of `mom_sommerfeld` in the deeper interfaces
stay points. There the limits 0.387 (`BackendCapabilityError`) and 0.6
(`PointKernelInterfaceWarning`) hold at the second interface.

## Corrections (2026-12-28)

The places above are corrected in the text. The decision and the numbers
of the code do not change.

- **Limits of $\rho_2$** ("Physical model", items 2 and 3 of the validation
  list). The limit $\rho_2 \to \infty$ was called a perfect conductor at
  $z = h_1$ to which all four kernels collapse. It is an insulating bottom.
  In 100 Ω·m with $h_1$ = 2 m every tenfold $\rho_2$ adds 18.3 Ω to $G_{uu}$
  and to $G_{ul}$. The perfect conductor is the limit $\rho_2 \to 0$.
- **Number of image terms** (Phase B). The text gave the criterion
  $|K|^n < \text{tol}$ and 10–30 terms as typical. At the default tolerance
  30 terms are enough only up to about $|K| = 0.6$.
- **Validation list.** Item 6 named a formula of Dwight adapted to two
  layers, which exists neither in the code nor in the tests. Items 1, 4 and
  5 gave bounds and counts that are not tested, item 4 with the segments of
  the two layers interchanged. The list now says what the tests check;
  item 7 is a notebook that no longer exists. The rod of the old item 6
  (3 m long, radius 10 mm, head at 0.5 m, 300 / 50 Ω·m, $h_1$ = 1 m) has
  18.1 Ω with `image_2layer` and 18.0 Ω with `mom` and `mom_sommerfeld`; in
  homogeneous soil it has 15.4 Ω in 50 Ω·m and 92.7 Ω in 300 Ω·m.
- **References.** The sections of Sunde that the list named (3.5 to 3.7)
  and the equations named in Phase B ((3.32) to (3.34)) treat electrodes in
  uniform soil. The layered soil is in 2.5 and 2.7, with source and observer
  at the surface only. The text credited all four kernels to Sunde and Tagg;
  the series for buried points follow by the same method of images and are
  checked against the quadrature. Phase C credited the recursion over the
  layers to Tagg as well, which could not be confirmed; Tagg's book was not
  at hand. The entry of Tleis (2008),
  cited for a layered Green's function that could not be confirmed, is
  gone. The book of Wait was cited with the year 1972; the second edition is
  of 1970.
