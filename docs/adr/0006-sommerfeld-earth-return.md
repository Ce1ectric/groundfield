# ADR-0006: Geometric Sommerfeld earth-return Green function

| | |
|---|---|
| **Status** | Accepted — kernel corrected to the genuine Pollaczek form 2026-07-09 (audit 2026-07-08, WP-C1; see the amendment at the end of this document); amended 2026.11 (review pass 10: image-free baseline, exact layered kernel, λ grid); skin depths, layered reflection coefficient and superseded passages corrected 2026-12-28 (last section) |
| **Amended by** | [ADR-0017](0017-soil-kernel-at-frequency.md) (2026-12-26): in worlds with inductive conductors the leakage part of the soil kernel depends on frequency too |
| **Date** | 2026-05-07 |
| **Deciders** | Project maintainers |
| **Scope** | `groundfield` |

## Context

ADR-0005 added Carson 1926's earth-return correction
$\Delta Z_\text{Carson}(\omega)$ in the form

$$
\Delta Z_b^{(i,j)}(\omega) \;\approx\; z'_\text{Carson}(\omega, h_i, h_j, d_{ij})\,\cdot\,\ell_{ij},
$$

where $z'_\text{Carson}$ is Carson's per-meter closed form and
$\ell_{ij}$ is the projected geometric length of the segment pair.
This is the standard **transmission-line modelling** convention used
in EMTP/PSCAD/ATP. It is exact for **infinite parallel wires over a
homogeneous earth**, but it has two structural limitations that
matter for typical applications:

1. **Short conductors / arbitrary geometry.** Carson's per-meter
   formula assumes translation invariance along the wire axis. For
   wires whose length is comparable to the earth skin depth
   $\delta$, or for non-parallel / 3-D arrangements, the per-meter
   closed form does not capture end effects. The typical frequency
   range (50 Hz to 1 kHz) and soil resistivities
   ($\rho_e \in [50, 5000]\,\Omega\,\mathrm{m}$) yield skin depths
   from 113 m (1 kHz, 50 Ωm) to 5.0 km (50 Hz, 5000 Ωm) — comparable to
   or larger than typical TN low-voltage distances. Many electrodes
   and short connection wires therefore live in the regime
   $L \lesssim \delta$ where Carson is the wrong asymptote.
2. **Layered earth.** Carson's series is rigorously derived for a
   homogeneous half-space. Layered configurations
   ($\rho_1, \rho_2, h_1$) appear in every typical study, and ADR-0005
   handles them only with a `UserWarning` and the upper-layer
   $\rho_1$ — a documented approximation, not a model.

This ADR establishes the **rigorous geometric formulation** of the
earth-return inductive coupling: the vector-potential Green's
function with the σ- (and layer-) dependent earth correction is
integrated over the actual segment-pair geometry. ADR-0005's Carson
series then becomes a **fast asymptotic option**, and ADR-0006
becomes the **default for relevant studies** where the
asymptotic assumptions break down.

## Decision

### Physical model

For a horizontal current source $I\,d\vec{l}'$ at position $\vec{r}'$
over (or in) a conducting half-space, the quasi-static
vector-potential Green's function is

$$
G_\text{mag}(\vec{r}, \vec{r}';\,\omega,\sigma_e) \;=\;
\frac{1}{R} \;+\; \int_0^{\infty}\!\frac{u_e-\lambda}{u_e+\lambda}\,
e^{-\lambda(z+z')}\,J_0(\lambda\rho)\,d\lambda,
\qquad u_e \;=\; \sqrt{\lambda^2 + j\omega\mu_0\sigma_e}\,,
$$

with $R = |\vec{r}-\vec{r}'|$ the direct distance, $\rho$ the
horizontal distance and $z, z'$ the depths (positive into the
soil). The integrand has the structure
"reflection coefficient × exponential decay × Bessel kernel" —
exactly the same family as the **electric** Sommerfeld kernel
already implemented in `solver/mom_sommerfeld.py`.

*(First version of the kernel, superseded by the amendment 2026-07-09.
For overhead wires the reflected part has the opposite sign, for buried
wires the field is also attenuated in the soil. Both formulas are in the
corrections at the end.)*

The partial mutual impedance between two finite-length 3-D segments
is then

$$
Z_{ij}(\omega) \;=\;
j\omega\,\frac{\mu_0}{4\pi}\!\int_{C_i}\!\!\int_{C_j}
(\hat{l}_i\cdot\hat{l}_j)\,G_\text{mag}(\vec{r}_i, \vec{r}_j;\,\omega,\sigma_e)\,
dl_i\,dl_j .
$$

This is the analogue of ADR-0004's Neumann integral, but with the
σ-dependent kernel replacing the perfect-mirror $1/R + 1/R'$.

### Limit checks (built into the test suite)

*(Limits of the first kernel. The corrected limit table of the amendment
2026-07-09 replaces them.)*

| Limit | Result | Validates |
|---|---|---|
| $\sigma_e \to \infty$ | $G_\text{mag}\to 1/R + 1/R'$ → ADR-0004 perfect mirror, **bit-exact regression** | ADR-0004 unchanged |
| $\sigma_e \to 0$ | $G_\text{mag}\to 1/R$ → free space, no image | $\omega \to 0$ same |
| Long parallel wires + homogeneous earth | $\int Z_{ij}$ collapses to Carson's per-m × $\ell$ | ADR-0005 recovered as asymptote |
| Short wires over homogeneous earth | $Z_{ij}$ deviates from Carson by $\mathcal{O}((L/\delta)^2)$ | New physics captured |
| Layered earth | $G_\text{mag}$ uses the **layered** reflection coefficient $\Gamma_\text{mag}^{(n)}(\lambda)$ | layered-earth studies |

### Two pillars in one ADR

This ADR explicitly addresses both homogeneous and layered earth.
The implementation rolls out in two pillars, but the API and the
mathematical formulation are designed for both from the start so
that no second renaming is needed when the layered piece comes
online.

#### Pillar A — Homogeneous earth (this release)

The reflection coefficient is the Fresnel form

$$
\Gamma_\text{mag}^{(1)}(\lambda;\sigma_e) \;=\; \frac{u_e - \lambda}{u_e + \lambda}.
$$

Implementation:

<!-- skip-doctest: signature sketch, not runnable code -->
```python
def earth_return_green_homogeneous(
    *, rho: float, z_i: float, z_j: float,
    omega: float, sigma_earth: float,
) -> complex:
    """G_mag(r, r') - 1/R, the σ-dependent earth correction."""
```

#### Pillar B — Layered earth (same ADR, planned for the typical sweep)

For an `n`-layer earth, the reflection coefficient is built from
a recursive formula (in another form Sunde 1968, Eqs. (4.58) to (4.61))

$$
\Gamma_\text{mag}^{(n)}(\lambda;\rho_1,\dots,\rho_n,h_1,\dots,h_{n-1};\omega) \;=\;
\frac{u_1 - \lambda - (u_1+\lambda)\,\Gamma_2(\lambda)\,e^{-2u_1 h_1}}
     {u_1 + \lambda - (u_1-\lambda)\,\Gamma_2(\lambda)\,e^{-2u_1 h_1}},
$$

with $u_k = \sqrt{\lambda^2 + j\omega\mu_0\sigma_k}$. $\Gamma_2$ is the
reflection coefficient of everything below the upper layer, seen from
that layer. It is built from the deepest interface upwards:

$$
\Gamma_n = r_n, \qquad
\Gamma_k = \frac{r_k + \Gamma_{k+1}\,e^{-2u_k h_k}}
                {1 + r_k\,\Gamma_{k+1}\,e^{-2u_k h_k}}, \qquad
r_k = \frac{u_{k-1} - u_k}{u_{k-1} + u_k}.
$$

For $n=2$ (two-layer) $\Gamma_2 = (u_1 - u_2)/(u_1 + u_2)$, a closed form
that the test suite can compare against. This is the coefficient for wires
above the ground; the amplitudes for wires in the soil are those of item 2
of the amendment 2026.11.

Implementation:

<!-- skip-doctest: signature sketch, not runnable code -->
```python
def earth_return_green_layered(
    *, rho: float, z_i: float, z_j: float,
    omega: float, layers: list[SoilLayer],
) -> complex:
    ...
```

`HomogeneousSoil` is implemented as the `n=1` case of the layered
function. Both share the same Sommerfeld-quadrature backend —
only the reflection coefficient differs.

### Engine-side switch

`Engine.earth_inductive_model` gains a third value:

<!-- skip-doctest: type-alias sketch, not runnable code -->
```python
EarthInductiveModel = Literal[
    "perfect_mirror",   # ADR-0004
    "carson_series",    # ADR-0005 (asymptotic per-m Carson)
    "sommerfeld",       # ADR-0006 (geometric Sommerfeld kernel)
]
```

Default remains `"perfect_mirror"` — every existing notebook and
test continues to produce its current bit-exact result. typical
notebooks opt into `"sommerfeld"` for the production-grade
runs; `"carson_series"` is preserved as the cheap asymptotic
diagnostic and is documented as such. (Since 0.13.0 the default is
`"sommerfeld"`.)

### Numerics — Sommerfeld quadrature

Each segment-pair contributes one σ-dependent matrix entry
$\Delta Z_{ij}^{Sommerfeld}$. The double integral splits into:

- **Outer (geometry)**: 16×16 Gauss–Legendre over the two segment
  parameterisations. Reuses the `_GL_NODES, _GL_WEIGHTS` set in
  `coupling/inductance.py`.
- **Inner (Sommerfeld)**: adaptive quadrature on $[0, \lambda_\max]$
  with $\lambda_\max = M / (z_i + z_j + \rho)$ chosen so that the
  exponential factor $e^{-\lambda_\max (z_i+z_j)} \le 10^{-13}$.
  64-point Gauss–Legendre is the production scheme; for very small
  $z_i + z_j$ (wires near the surface) we split
  $[0, \lambda_\max]$ into a logarithmic and a linear part to
  resolve the Bessel oscillations.

For horizontal segments at constant depth, the kernel
$K(\lambda) = \Gamma_\text{mag}(\lambda)\,e^{-\lambda(z_i+z_j)}$
factors out of the outer-integration loop and is computed once per
segment-pair. The total cost is

$$
T_{Sommerfeld} \;=\; \mathcal{O}\bigl(N_f \cdot M^2 \cdot N_\lambda\bigr)
$$

evaluations of $J_0$ per outer node, fully vectorised through
`numpy`. For typical ($M \le 5000$, $N_\lambda \le 200$, $N_f \le 20$)
this is ≲ 5 minutes total — tolerable for the planned parameter
sweeps.

### `mom_sommerfeld` reuse

The existing electric Sommerfeld backend already evaluates a
similar (but scalar-potential) Sommerfeld kernel. We **do not**
fold the magnetic kernel into `mom_sommerfeld`'s solver loop —
keeping the two separate makes the code path clearer and lets
ADR-0006 land without touching an existing backend. Both kernels
share helper code in a new `coupling/sommerfeld_inductance.py`
module.

## Validation

`tests/test_sommerfeld_inductance.py`. *(Items 1 and 3 describe the first
kernel. The corrected limit table of the amendment 2026-07-09 replaces
them.)*

1. **σ → ∞ collapses to ADR-0004**: with `sigma_earth = 1e9` and a
   buried PEN, the Sommerfeld solution agrees with the perfect-
   mirror solution to within $10^{-6}$ on the cluster impedance.
2. **σ → 0 collapses to free space**: with `sigma_earth = 1e-9`,
   the Sommerfeld correction is negligible compared to the
   self-inductance term.
3. **ω → 0 collapses to perfect mirror**: at DC the correction
   vanishes; the full DC test suite from ADR-0003 must continue
   to pass.
4. **Long-wire homogeneous limit recovers Carson**:
   for a straight wire of 4 mm radius, 0.6 m deep, at 50 Hz and
   $\rho_e = 100\,\Omega\,\mathrm{m}$, the series impedances under
   `sommerfeld` and `carson_series` differ by 7 % for 1 km and by 0.8 %
   for 10 km. The test compares the cluster impedance of two rods
   joined by a 30 m PEN (within 10 %).
5. **Short-wire deviation**: for $L = 10\,\mathrm{m}$ of the same wire the
   series impedance under the per-m × $\ell$ Carson approximation is 62 %
   off.
   The deviation grows with $L/\delta \to 0$.
6. **Cross-engine consistency at 50 Hz with `"sommerfeld"`
   active**: `image` and `mom` agree on the cluster impedance to
   within 10 % (`cim` and `bem` are names of these two since 2026.11,
   [ADR-0002](0002-engine-family.md)).
7. **Two-layer regression**: a `TwoLayerSoil` world with
   $\rho_2/\rho_1 = 10$ produces results that *differ* from the
   homogeneous Sommerfeld baseline by a controlled, frequency-
   monotone amount — i.e. the layered correction kicks in as the
   skin depth in the upper layer crosses $h_1$.
8. **Two-layer textbook check**: at the limit $\rho_2/\rho_1 = 1$
   the layered Sommerfeld solution reproduces the homogeneous
   Sommerfeld solution to within $10^{-9}$.
9. **Field-point consistency**: for given electrode currents the
   potentials reported by `result.potential(...)` are unchanged when only
   the inductive model switches. Since
   [ADR-0017](0017-soil-kernel-at-frequency.md) this holds for the
   direct-current part of the electric Green's function only.

## Consequences

### Positive

- **Reference computations run on a physically rigorous model.**
  Layered earth, short wires, non-parallel geometries — all are
  treated correctly within the same numerical machinery.
- The Carson series stays available as a cheap asymptotic
  reference. Users get a **two-engine self-validation** for free:
  if the two disagree, the geometry is outside the asymptotic
  regime.
- The penetration-depth diagnostic in `FieldResult.metadata`
  becomes more meaningful — the actual physics of the layered
  earth is now in the kernel, so the diagnostic can be augmented
  with a per-pair Carson parameter $a_{ij}$ that diagnoses
  *which* pairs are in the long-wire regime.
- Layered-earth handling no longer needs a `UserWarning` —
  the Pollaczek/Sommerfeld kernel is the production path.

### Negative

- Computational cost grows by $\mathcal{O}(N_\lambda)$ per
  segment-pair per frequency. Modest for typical cases (5 min sweep) but
  substantial for very large worlds (>10 000 segments). For those
  cases the asymptotic Carson model remains available as the
  fallback.
- Three earth-inductive models in the engine schema increases the
  test matrix; we mitigate by parametrising the cross-engine
  tests over the model.

### Neutral

- Default behaviour unchanged. Existing notebooks and tests
  produce identical results.
- Pillar B (layered earth) ships in the same release as Pillar A;
  the API is layered-aware from day one.

## References

- **Sommerfeld, A.** (1909). Über die Ausbreitung der Wellen in
  der drahtlosen Telegraphie. *Ann. Phys.* **28**(4), 665–736.
- **Carson, J. R.** (1926). Wave propagation in overhead wires
  with ground return. *Bell Syst. Tech. J.* **5**(4), 539–554.
- **Pollaczek, F.** (1926). Über das Feld einer unendlich langen
  wechselstromdurchflossenen Einfachleitung. *Elektrische
  Nachrichtentechnik* 3(9), 339–359. Homogeneous earth.
- **Sunde, E. D.** (1968). *Earth Conduction Effects in Transmission
  Systems*, Dover. Buried wires: Eq. (4.44), p. 113; any number of
  layers: Eqs. (4.58) to (4.61), pp. 120 and 121.
- **Wait, J. R.** (1970). *Electromagnetic Waves in Stratified
  Media*, 2nd ed., Pergamon. Ch. II — reflection from horizontally
  stratified media (generalised reflection coefficients
  $\Gamma^{(n)}_\text{mag}$).
- **Stratton, J. A.** (1941). *Electromagnetic Theory*,
  McGraw-Hill. §§9.28–9.31 — effect of the earth on the propagation
  of radio waves (Sommerfeld's solution).

---

## Amendment 2026-07-09 — Pollaczek kernel (audit 2026-07-08, WP-C1)

The 2026-07-08 physics audit found two structural defects in the
kernel as originally implemented (`1/R + ∫Γ e^{-λ(z+z')}J0`):

1. The primary term kept the **static** `1/R` instead of the in-soil
   attenuated `e^{-γR}/R`. For buried conductors the attenuation is
   precisely where the earth-return **resistance** lives; the
   remaining `(Γ-1)` correction accumulated to ≈ `-ωμ0/8` per metre —
   Carson's value with the **wrong sign** (verified numerically).
   The "Carson recovered as long-wire asymptote" row in the limit
   table above was never actually implemented as a test and does not
   hold for the historic kernel's real part.
2. The soil-side reflection `+Γ` was applied to **overhead**
   conductors as well; the air-side boundary condition requires `-Γ`
   (Carson's geometry).

The implementation now dispatches per segment pair (buried–buried /
overhead–overhead / mixed) with the genuine quasi-static Pollaczek
kernels (see the module docstring of
`coupling/sommerfeld_inductance.py`), keeps the mirror deduplication
`-1/R'` and the buried direct-term attenuation `(e^{-γR}-1)/R` in
closed form, and integrates only the smooth reflected/transmitted
remainder (interpolated over ρ — the historic `(16,16,nλ)` tensor
evaluation cost up to ~2 s per distant segment pair, now
milliseconds).

**Corrected limit table** (regression-tested in
`tests/test_audit_inductive_stack.py` and
`tests/test_sommerfeld_inductance.py`):

| Limit | Result |
|---|---|
| $\sigma_e \to 0$ | free space, **no image** (magnetically transparent earth) |
| $\sigma_e \to \infty$, overhead pair | **anti-parallel PEC image** $1/R - 1/R'$ (Carson baseline) |
| $\sigma_e \to \infty$, buried pair | total coupling → 0 (conductor screened by the medium) |
| Long parallel buried wires | Pollaczek's $\frac{j\omega\mu_0}{2\pi}[K_0(\gamma d) - K_0(\gamma D') + J_P]$, with $\mathrm{Re} \to +\omega\mu_0/8$ per m at low frequency — validated to ~1 % (Im) / few % (Re, chain truncation) |

Consequence for `perfect_mirror`: the default remains available and
bit-stable, but it is now documented as a frequency-independent
*baseline* whose additive image is far from the f < 1 kHz physics of
buried conductors (audit finding F5) — use `"sommerfeld"` whenever
quantitative Z(f) matters.

---

## Amendment 2026-07-20 — closed per-unit-length companion (`references.pollaczek`)

The kernel above assembles a **PEEC segment inductance matrix**: it is
rigorous for arbitrary wire lengths and orientations, but a single
per-unit-length line impedance $z'(f)$ cannot be read back from it
without an ill-defined return-path assumption (the self term is
log-divergent in the segment length; PEEC $\neq$ per-unit-length). Some
consumers need exactly that scalar — a reduced nodal network of an
earthing system whose line elements are $L_\text{red}/z'(f)$, and an
independent analytic reference for the assembled stack's earth-return
reactance.

`groundfield.references.pollaczek.pollaczek_self_impedance` supplies it:
the rigorous **two-layer, buried-conductor** self impedance per unit
length in the closed Pollaczek/Sunde spectral-integral form
$Z' = j(\omega\mu_0/2\pi)[\ln(2h/\mathrm{GMR}) + 2\int_0^\infty
e^{-2h\,u_\text{eff}(\lambda)}/(\lambda + u_\text{eff}(\lambda))\,d\lambda]$,
with the effective vertical wavenumber of Sunde and Wait
$u_\text{eff} = u_1(u_2 + u_1\tanh u_1 h_1)/(u_1 + u_2\tanh u_1 h_1)$,
$u_i = \sqrt{\lambda^2 + j\omega\mu_0/\rho_i}$. *(Since 2026.11 the
function evaluates the exact two-layer amplitude instead, item 5 of the
amendment 2026.11.)*

!!! note "Corrected in 0.15.0 (review pass 9, finding F09)"

    Until 0.14.1 both this ADR and the implementation carried
    $e^{-2h\lambda}$ in the exponent — Carson's **air** kernel, correct
    only because $\gamma_\text{air}\approx 0$. For a conductor *buried in
    the earth* the Pollaczek/Sunde form requires
    $e^{-2h\,u}$. The consequence of the old exponent was a
    systematically **under**-estimated earth-return resistance whose
    deficit grew with frequency and with burial depth (−0.5 % at 50 Hz /
    $h=1$ m, −5.8 % at 1 kHz / $h=3$ m, −54 % at 1 MHz), and — misleading
    at the time — an $R'$ that sat *below* $\omega\mu_0/8$ and *fell*
    with depth. Both are the opposite of the correct behaviour. That
    inverted trend had been recorded as a physical nuance in the 0.14.0
    notes; it was the bug's signature.

It is earth-return only (same convention as
`references.earth_return.carson_self_impedance`) and reduces to the
homogeneous value for $\rho_1 = \rho_2$. In two layers its reactance lies
between the values of the two homogeneous soils while the upper layer is
thinner than about 0.65 of its skin depth, close to that of the lower layer
when it is much thinner. It is the
**analytic per-unit-length companion** to this ADR's assembled kernel:
the two are the same quasi-static earth-return physics reached two
different ways. A loop-closure test
(`tests/test_earth_return_benchmark.py`) takes the two soils and the cable
of Case V of Tsiamitros et al. (2005) at 1 kHz: what the assembled stack
gains per metre between a line of 500 m and one of 1000 m agrees with the
Pollaczek reference within $10^{-5}$ in the reactance and is 1.1 % low in
the resistance. The reference itself agrees with an own quadrature of the
two-layer integral of that paper (Eq. 8) within $10^{-6}$. See
`docs/reference/api/references.md` and `tests/test_pollaczek_reference.py`.

---

## Amendment 2026.11 — image-free baseline, exact layered kernel, resolved λ grid (review pass 10)

Findings 10.35, 10.36, 10.45, 10.46 (F50, F52) and 10.60.

1. **Image-free baseline.** The correction is computed against free space
   ($\Delta G = G - 1/R$) and the solver builds the Neumann matrix without
   an image (`image="none"`); the numbers equal the former additive
   pairing to round-off. Conductors that cross the soil surface or lie in
   it are solved; the pair integrals are split at $z = 0$ (F52). The
   image is removed exactly where another convention is requested (F50:
   the layered point kernel had the wrong sign).
2. **Exact layered kernel.** For any number of layers the same-layer
   spectral amplitude uses generalised reflection coefficients and the
   pairs in different media a batched interface solve (10.35). Pillar B
   of this ADR is thereby complete: a three-layer earth whose lower two
   layers are equal reproduces the two-layer earth (the single-air-image
   form was +17 … +25 % in $X'$).
3. **λ grid.** The logarithmic region ends before $J_0$ oscillates, the
   linear region carries 16 nodes per $J_0$ period up to four times the
   largest physical scale, and an exhausted node budget raises
   `SommerfeldResolutionWarning` instead of truncating silently (10.36;
   distant pair entries were −24 % at 200 m and +274 % at 400 m).
4. **Assembly.** Geometry, λ grid and Bessel tables are built once per
   segment pair for the whole frequency set (10.60, bit-identical). The
   tabulated assembly (`Engine.sommerfeld_assembly="tabulated"`, one
   table per pair of depth groups and frequency) is faster on large
   networks and closer to a converged reference than the per-pair rule;
   by the user decision of 2026-11-08 (Q16) it is the default, and the
   per-pair rule stays available as `"exact"`.
5. **Pollaczek reference.** `references.pollaczek` uses the exact
   two-layer amplitude and the $K_0$ head (10.45). Benchmark B13 compares
   the solver's per-metre line impedance with it.
6. **Long segments (second adversarial audit, A2C-2).** The correction of a
   segment pair was one 16 × 16 Gauss–Legendre rule, which cannot resolve
   $e^{-\gamma R}$ along a segment much longer than the skin depth, and
   every lumped inductive conductor is one such segment (3 km at 1 kHz in
   100 Ω·m: +13.4 % earth-return resistance). A segment longer than a
   quarter skin depth of the most conductive layer gets a composite outer
   rule (16 nodes per piece, at most 512 pieces, beyond that a
   `SommerfeldResolutionWarning`) and a correspondingly dense $S(\rho)$
   table. Frequencies with equal piece counts share one pass, so every
   frequency still equals a single-frequency assembly bit for bit;
   segments below the threshold keep the previous rule bit for bit.
7. **Accuracy of a segment's correction (third adversarial audit,
   A3C-4).** The "1e-4" of item 6 was measured on buried conductors in
   100 Ω·m. Against a refined rule (pieces δ/32, $S(\rho)$ spacing
   0.005), at 50 Hz and 1 kHz, 0.3 … 60 skin depths up to 3 km, buried
   in 100 Ω·m or in 1000/30 Ω·m and overhead at 10 m over 10 Ω·m, the
   exact assembly is within 5.9e-4 in the earth-return resistance and
   2.4e-4 in the reactance (worst: a 3 km overhead line at 1 kHz; buried
   in 100 Ω·m 1.7e-4), the tabulated one within 3.3e-4 / 9.6e-5. The
   spacing of the $S(\rho)$ table dominates. Below δ/4 the historic single
   rule reaches 4.8e-4 at δ/4, so the correction steps by 3.5e-4
   (resistance) and 1.2e-5 (reactance) where the composite rule takes
   over; the step is kept because removing it would change every short
   segment.
8. **Self terms and close pairs (user decision Q34; audit W2B-05).** The
   tensor rule of items 6 and 7 misses the kink of the integrand along the
   line of closest approach — of a segment with itself (the diagonal) and
   of two segments that come close (wires beside each other, a core in its
   shield) — formed by the $\gamma^2R/2$ term of the direct part and its
   counterpart in $S(\rho)$, smoothed only over the decay length $z + z'$.
   That, not the table spacing, is the error of item 7 for buried
   conductors (with $S$ summed exactly at every node the single rule was
   still 3.9e-4 off at δ/4); for two wires 1 mm apart in 30 over
   1000 Ω·m it was 1.5e-3. The self term of every (plane-split)
   sub-segment is now the exact one-dimensional reduction
   $2\int_0^L (L - u)\,g(u)\,du$ (one spectral plan per segment, as
   before, so $g$ depends on $u = |s - s'|$ only), with 16-node panels
   doubling from $z + z'$ up to δ/4, uniform up to 40 δ and doubling beyond,
   and $S$ summed at the nodes or, for long segments, from a cubic spline
   (spacing 0.02 in $\ln(\rho + z)$). A pair whose Gauss nodes come closer
   than half the longer segment gets a graded rule along the line of
   closest approach (outer rule over one segment split at the projections
   of the other's ends, inner rule split at the closest point, both graded
   from $z + z'$); one segment twice gets the self rule, so a core and its
   shield on one axis keep a loop without earth-return correction. Other
   pairs keep the tensor rule bit for bit. Against a refined rule (panels
   δ/128, first panel $(z + z')/16$, spacing 0.005, 1024 logarithmic λ
   nodes) and an independent reference (closed-form direct part, the
   $\mathrm{Ji}_0$ kernel of the spectral part; audit W3B), at 50 Hz and
   1 kHz from 1 m and 0.01 δ to 3 km (buried at 0.7 m in 100, 1000/30 and
   30/1000 Ω·m, overhead at 10 m over 10 Ω·m), the self correction is
   within 1.1e-9 and has no step where the rule changes (below 3e-13); close
   pairs (wires 1 mm … 1 m apart, a core tilted by 1e-4 rad, collinear
   neighbours, a 30° junction) are within about 4e-8 (3.5e-8 for two 1 m
   wires 1 mm apart in 30 over 1000 Ω·m at 1 kHz, 2.7e-9 at a quarter skin
   depth). The logarithmic region of the λ grid has 256 nodes since audit
   W3B-01: with 64 the skin-scale part of $S$ was under-resolved, and
   segments of 1 m … 0.01 δ were 1e-5 … 3e-4 off (about 1e-8 of a solved
   impedance); 256 cost nothing measurable. Cost (W2B-05): the pieces of a
   long sub-segment stood at different depths when it was inclined, each
   pair of them got its own λ grid, and the grid cache held 512 of them —
   one lumped conductor of 2 km from a rod at 0.5 m to a junction at
   0.7 m took 28 s and 1.6 GB (about $L^{2.7}$; 100 km more than 7.8 GB).
   The self rule costs $O(L)$; a single segment is not cut into pieces;
   close pairs involving a long segment are evaluated whole in the
   tabulated assembly; λ grids above $2^{16}$ nodes go to a cache of eight
   entries, and $J_0$ tables above $2^{21}$ entries are evaluated in row
   chunks (bit-identical below that size). The same conductor now solves in
   1.1 s within 0.21 GB (100 km: 10.6 s, 0.24 GB; the $J_0$ work grows
   2.2-fold per doubling of the length instead of 7-fold). The λ budget of
   $2^{17}$ panels resolves $J_0$ up to $2^{17}\cdot 2\pi\,(z + z')/30$:
   beyond 33 km this conductor (38 km for one at 0.7 m) warns
   `SommerfeldResolutionWarning` and is not converged, so the 100 km solve
   is a cost figure, not a result (audit W3B-10). The input
   impedance of that world is within 3.6e-7 (X) of a chain of 25 m pieces
   at 2 km, 1 kHz (2026.11.0: −2.0e-6, and its lumped value 2.9e-6 off in
   R). Five golden cases move by 8e-10 … 4.9e-7.

## Corrections (2026-12-28)

The places above are corrected in the text. No number of the code changes.

- **Skin depth** ("Context"). The range was given as 350 m to 35 km. From
  50 Hz to 1 kHz and 50 to 5000 Ωm it runs from 113 m to 5.0 km, as in
  [ADR-0005](0005-carson-earth-return.md).
- **First kernel.** The Green function of "Physical model", the limit
  table below it and items 1 and 3 of the validation list describe the
  first version. They now point to the amendment 2026-07-09. With
  $\gamma = \sqrt{j\omega\mu_0\sigma_e}$ and
  $\Gamma = (u_e - \lambda)/(u_e + \lambda)$ the kernel of a homogeneous
  earth is, for two overhead and for two buried wires,

    $$
    \begin{aligned}
    G_\text{overhead} &= \frac{1}{R} - \int_0^\infty \Gamma\,
    e^{-\lambda(|z|+|z'|)}\,J_0(\lambda\rho)\,d\lambda, \\
    G_\text{buried} &= \frac{e^{-\gamma R}}{R} + \int_0^\infty
    \frac{\lambda}{u_e}\,\Gamma\,e^{-u_e(z+z')}\,
    J_0(\lambda\rho)\,d\lambda .
    \end{aligned}
    $$

- **Layered reflection coefficient** ("Pillar B"). $\Gamma_2$ was not
  defined. Its sign is the one of the wavenumbers, $u_1 - u_2$: with the
  definition now given the formula equals `reflection_coefficient_layered`
  for two, three and four layers.
- **Recursion over the layers** ("Pillar B" and amendment 2026-07-20). It
  was also credited to Tagg, which could not be confirmed. Sunde (1968) has
  it on pp. 120 and 121.
- **Validation.** The bounds of item 4 (2 % for 1 km, 0.5 % for 10 km)
  were never tested and do not hold for the series impedance. The test of
  item 6 allows 10 %, not 5 %. Item 9 did not say that the potentials
  follow the electrode currents, which do change with the model.
- **Two-layer line formula** (amendment 2026-07-20). It was replaced in
  2026.11, which the text did not say. The reactance does not always lie
  between the values of the two homogeneous soils: with an upper layer
  thicker than about 0.7 of its skin depth it overshoots that of the upper
  soil by up to 6 % of the difference.
- **Pollaczek 1926** treats a homogeneous earth. The list named it as the
  layered extension.
- **Loop-closure test** (amendment 2026-07-20). It compared a line of 500 m,
  whose self terms hold the internal inductance of the wire, with references
  without it, and its bound was 2 %, not 1 %. The 0.8 % it found came from
  the length of the line: the difference grew to 2.9 % for 4 km. With the
  mean radius $a\,e^{-1/4}$ in the references, and without the end effect,
  both agree as now stated.
- **Wait 1970** ("References"). The list gave the year 1972 and chapter 3.
  The second edition is of 1970, and the reflection from horizontally
  stratified media is its chapter II.
- **Tleis 2008 and Stratton 1941** ("References"). A Sommerfeld kernel in
  chapter 3 of Tleis could not be confirmed; the entry is gone. The section
  given for Stratton, 9-10, is about plane sheets; Sommerfeld's solution is
  in 9.28 to 9.31.

