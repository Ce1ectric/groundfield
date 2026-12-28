# ADR-0005: Carson correction for the earth-return path

| | |
|---|---|
| **Status** | Accepted — amended 2026.11 (review pass 10: Carson on its anti-parallel baseline, F32); formulas and statements corrected 2026-12-28; see the sections at the end of this document |
| **Amended by** | [ADR-0017](0017-soil-kernel-at-frequency.md) (2026-12-26): in worlds with inductive conductors the leakage part of the soil kernel depends on frequency too |
| **Date** | 2026-05-06 |
| **Deciders** | Project maintainers |
| **Scope** | `groundfield` |

## Context

ADR-0004 added the Neumann self- and mutual-inductance integrals
between distributed-conductor segments and assembled them into a
per-frequency branch-impedance block

$$
Z_b(\omega) \;=\; R \;+\; j\omega\, L_\text{Neumann}.
$$

For the magnetic image the earth was treated as a **perfect mirror**:
the image is added to the Neumann integral. This additive image belongs
to a perfect *magnetic* conductor and to no limit of a real soil
([ADR-0004](0004-inductive-coupling.md), section *Earth return*). What
the soil does to the magnetic field depends on its electromagnetic skin
depth

$$
\delta(\omega) \;=\; \sqrt{\frac{2}{\omega\,\mu_0\,\sigma_\text{earth}}}
\;\approx\; 503\,\sqrt{\rho_\text{earth} \big/ f}\quad[\text{m}].
$$

A perfectly conducting earth ($\delta \to 0$) has the anti-parallel
image. Soil whose skin depth is large against the distances is
transparent to the magnetic field and has no image at all.

For the quasi-static frequency window ($f \le 1\,\mathrm{kHz}$) and typical
soil resistivities ($\rho_\text{earth} \in [50, 5000]\,\Omega\,\mathrm{m}$)
the skin depth $\delta$ ranges from roughly **113 m** (1 kHz, 50 Ωm)
to **5.0 km** (50 Hz, 5000 Ωm); at 50 Hz and 50 Ωm it is 503 m. The
relevant geometric dimensions of a TN low-voltage distribution network —
house-to-station distance < 200 m, PEN-cable length up to 1 km,
separation between measurement-lead and current injection 10–100 m — are
*not always* small compared to $\delta$.
The perfect-mirror model has **no resistive part** of the earth return
and **overestimates** the reactance. For a 1 km wire (radius 4 mm, 0.7 m
deep, 100 Ωm) it gives 1.17 Ω instead of 0.75 Ω at 50 Hz and 23.4 Ω
instead of 13.8 Ω at 1 kHz, compared with the Sommerfeld kernel of
[ADR-0006](0006-sommerfeld-earth-return.md). The discrepancy is the very
quantity that the research question

> *"diffusion field and Carson relevance for earth currents"*

asks us to put a number on.

This ADR adds the Carson 1926 correction to close that gap. The
result is a frequency-dependent, complex-valued addition to the
branch-impedance block,

$$
Z_b(\omega) \;=\; \underbrace{R}_{\text{ohmic}}
   \;+\;\underbrace{j\omega\, L_\text{Neumann}^{\text{(perfect mirror)}}}_{\text{ADR-0004}}
   \;+\;\underbrace{\Delta Z_\text{Carson}(\omega, \sigma_\text{earth}, h_i, h_j, d_{ij})}_{\text{this ADR}},
$$

evaluated per frequency on the same per-branch endpoint geometry
that ADR-0004 already exposes. *(This baseline is superseded. Carson's
correction belongs to the anti-parallel image, see item 1 of the
amendment 2026.11.)*

## Decision

### Physical model

The starting point is John R. Carson, *"Wave propagation in
overhead wires with ground return"*, Bell Syst. Tech. J. 5(4)
(1926), pp. 539–554. Carson solves Maxwell's equations for a
straight horizontal wire above a homogeneous semi-infinite
conductive half-space and writes the ground-return self-impedance
correction as

$$
Z'_\text{Carson} \;=\; 4\omega\,J(2h\sqrt{\alpha},\,0),
\qquad
\alpha \;=\; 4\pi\lambda\omega \;\;[\text{CGS-emu}],
$$

with

$$
J(p, q) \;=\; \int_0^{\infty}\!\!\bigl(\sqrt{\mu^2 + j} \;-\; \mu\bigr)\,
e^{-p\mu}\cos(q\mu)\;d\mu
\quad\text{(Carson eq. 29).}
$$

The mutual-impedance correction between two parallel wires at
heights $h_1, h_2$ with horizontal separation $x$ is

$$
Z'_{12,\text{Carson}} \;=\; 4\omega\,J\bigl((h_1+h_2)\sqrt{\alpha},\,x\sqrt{\alpha}\bigr).
$$

In **SI units** this becomes (Carson eq. 30/31, converted by
$4\omega \to \omega\mu_0/\pi$ and $\alpha = 4\pi\lambda\omega \to
\omega\mu_0\sigma_\text{earth}$):

$$
\boxed{\;
\Delta Z_\text{Carson}(\omega) \;=\; \frac{\omega\mu_0}{\pi}\,
\bigl[P(a,\theta) \;+\; jQ(a,\theta)\bigr],
\;}
$$

with the dimensionless Carson parameters

$$
a \;=\; D\sqrt{\omega\mu_0\sigma_\text{earth}} \;=\; \frac{D\sqrt{2}}{\delta(\omega)},
\qquad
D \;=\; \begin{cases}
2h_i & \text{(self impedance, $\theta = 0$)} \\
\sqrt{(h_i+h_j)^2 + d_{ij}^2} & \text{(mutual impedance)}
\end{cases},
\qquad
\theta \;=\; \arctan\!\bigl(d_{ij}\big/(h_i+h_j)\bigr).
$$

The functions $P(a,\theta)$, $Q(a,\theta)$ are the real and
imaginary parts of the Carson integral $J$. For them Carson (pp.
546–548, with $r$ for our $a$) gives a convergent series (eqs. 32, 33),
its first terms as a short form for $r \le 1/4$ (eqs. 34, 35) and an
asymptotic form for $r > 5$ (eqs. 36, 37).

### Three evaluation regimes

The functions $P, Q$ are evaluated in one of three ways according to
the magnitude of $a$. The limits are those of the code since 2026.11
(item 2 of the amendment).

#### Regime 1 — small a (a ≤ 0.25, series)

Carson's short form, eqs. 34, 35:

$$
P_\text{small}(a,\theta) \;=\; \frac{\pi}{8}
\;-\; \frac{a}{3\sqrt{2}}\cos\theta
\;+\; \frac{a^2}{16}\cos(2\theta)\,
   \bigl(0.6728 + \ln(2/a)\bigr)
\;+\; \frac{a^2}{16}\theta\,\sin(2\theta),
$$

$$
Q_\text{small}(a,\theta) \;=\; -0.0386
\;+\; \tfrac{1}{2}\,\ln(2/a)
\;+\; \frac{a}{3\sqrt{2}}\cos\theta.
$$

The code sums the full series (eqs. 32, 33) up to $a^{12}$ instead. At
$a = 0.25$ the short form is up to $2.4\cdot10^{-4}$ ($P$) and
$3.0\cdot10^{-3}$ ($Q$) off; in $Q$ it lacks the next term of the
series, $-\tfrac{\pi}{64}\,a^2\cos(2\theta)$.

#### Regime 2 — intermediate a (0.25 < a ≤ 15, direct quadrature)

*(Rewritten after the 2026-07-08 audit, WP-B2, and on 2026-12-28. The
originally planned $\sigma_i$-series implementation was never built; the
code evaluates Carson's integral $J(p, q)$ numerically.)*

This regime also takes every larger $a$ at $\theta > 1.4$ rad (see
regime 3). With $z = p + jq = a\,e^{j\theta}$ the integral is the mean of
two without a cosine,

$$
J \;=\; \tfrac{1}{2}\,\bigl[F(z) + F(\bar z)\bigr],
\qquad
F(z) \;=\; \int_0^\infty \bigl(\sqrt{\mu^2 + j} - \mu\bigr)\,
e^{-z\mu}\,d\mu ,
$$

and each is taken along a ray in the complex plane instead of the real
axis, which does not change its value:

- $F(\bar z)$ along $\mu = t\,e^{j\theta}$, where
  $e^{-\bar z\mu} = e^{-at}$ does not oscillate;
- $F(z)$ along $\mu = t\,e^{-j\min(\theta,\,30°)}$. This ray keeps its
  distance from the branch point of the root at $-45°$, and
  $|e^{-z\mu}|$ still falls at least like $e^{-at/2}$.

The rule has 32 Gauss–Legendre nodes on each of its panels, which double
in length up to $|e^{-z\mu}| = e^{-40}$. At every angle it is within
$10^{-14}$ of the closed form of the integral in Struve and Neumann
functions (`tests/test_carson_pq.py`).

Two earlier versions integrated along the real axis and failed at some
angles:

- 64 Gauss–Legendre nodes on $[0, 30/p]$, up to the audit of 2026-07-08.
  For $\theta \to \pi/2$ (small $p$) they did not resolve the
  oscillation of $\cos(q\mu)$: for pairs of buried wires for example
  $-36\,\%$ in $P$ ($a = 0.44$, $\theta = 88.6°$) and $+67\,\%$ in $Q$
  ($a = 1.6$, 89.3°; `tests/test_audit_quadratures.py`).
- QUADPACK's Fourier integrator for $q > 0$, up to 2026.12.0. For two
  wires whose horizontal distance is not zero but below about $10^{-3}$ of
  the sum of their heights (almost above each other, or side by side a few
  centimetres apart) its nodes missed the integrand: for $0.25 < a \le 15$
  and angles from about $10^{-9}$ rad to $1.1\cdot10^{-3}$ rad (smallest
  $a$) or $0.7\cdot10^{-3}$ rad (largest $a$) it gave $P = 0$, and below
  $6.3\cdot10^{-4}$ rad $Q = 0$ as well.
  At rare single points it was up to $3\cdot10^{-5}$ off.

#### Regime 3 — large a (a > 15, asymptotic expansion)

Carson eqs. 36, 37:

$$
P_\text{large}(a,\theta) \;=\; \frac{1}{\sqrt{2}}\,\frac{\cos\theta}{a}
\;-\; \frac{\cos(2\theta)}{a^2}
\;+\; \frac{1}{\sqrt{2}}\,\frac{\cos(3\theta)}{a^3}
\;+\; \frac{3}{\sqrt{2}}\,\frac{\cos(5\theta)}{a^5} \;-\; \dots,
$$

$$
Q_\text{large}(a,\theta) \;=\; \frac{1}{\sqrt{2}}\,\frac{\cos\theta}{a}
\;-\; \frac{1}{\sqrt{2}}\,\frac{\cos(3\theta)}{a^3}
\;+\; \frac{3}{\sqrt{2}}\,\frac{\cos(5\theta)}{a^5} \;+\; \dots
$$

Carson prints the terms up to $a^{-5}$ and uses them for $a > 5$. The
code adds the next term, $45\cos(7\theta)/(\sqrt{2}\,a^7)$, with a
minus sign in $P$ and a plus sign in $Q$; it is an extension of this
project. So is the limit $a = 15$: at $a = 5$ the expansion is up to
$1.6\cdot10^{-3}$ off for $\theta \le 1.4$ rad ($1.3\cdot10^{-3}$
with the printed terms alone), at $a = 15$ less than $10^{-7}$. Two audit
corrections (2026-07-08, WP-B2): the $a^{-3}$ term of $Q$ carries
the factor $1/\sqrt{2}$ (previously missing — $\sim 6\cdot10^{-4}$
absolute at $a = 8$), and for $\theta > 1.4$ rad ($\approx 80°$)
the expansion degrades and the dispatcher routes through the
regime-2 quadrature instead.

### Linear-system integration

The Carson correction enters the existing per-branch impedance
block as **one extra complex contribution** per branch pair
$(i, j)$:

$$
Z_b^{(i,j)}(\omega) \;=\; \delta_{ij}\,R^{(i)}
   \;+\; j\omega\, L_\text{Neumann}^{(i,j)}
   \;+\; \Delta Z_\text{Carson}^{(i,j)}(\omega).
$$

Since 2026.11 $L_\text{Neumann}$ is assembled here with the
anti-parallel image (item 1 of the amendment).

The matrix $\Delta Z_\text{Carson}$ is dense and symmetric (the
Carson kernel is reciprocal). Assembly cost is the same as the
Neumann matrix — one closed-form evaluation per $M(M-1)/2$ pairs —
but it must be **rebuilt at every frequency**, because the kernel
itself depends on $\omega$ through $a$. The Neumann part stays
frequency-independent and is built once, exactly as in ADR-0004.

The branch block consumed by `_solve_cluster_currents` is therefore
formed at run time as

```
Z_b(omega) = R_diag + 1j * omega * L_neumann + dZ_carson(omega)
```

with `R_diag`, `L_neumann` precomputed and `dZ_carson` recomputed
per frequency. The complex linear system

$$
\begin{pmatrix}
Z & -C & 0 \\
C^\top & 0 & B^\top \\
0 & B & -Z_b(\omega)
\end{pmatrix}
\begin{pmatrix} I_e \\ \varphi_n \\ I_b \end{pmatrix}
\;=\;
\begin{pmatrix} 0 \\ I_\text{in} \\ 0 \end{pmatrix}
$$

is solved per frequency, exactly as in ADR-0004.

### Earth-conductivity source

The earth conductivity $\sigma_\text{earth}$ is taken from the
soil model:

| Soil model | Source for $\sigma_\text{earth}$ |
|---|---|
| `HomogeneousSoil` | $\sigma = 1/\rho$ — exact |
| `TwoLayerSoil` | $\sigma = 1/\rho_1$ (upper layer) **with a runtime warning**; see "Layered earth" below |
| `MultiLayerSoil` | $\sigma = 1/\rho_1$ with a warning, identical strategy |

For the homogeneous case the Carson series is **exact** for infinitely
long parallel wires above a plane earth, as long as the displacement
currents in the soil are negligible. Lines of finite length are an
approximation (items 4 and 8 of the amendment), and so are buried wires,
which enter with their depth as the height. For a single wire in 100 Ωm,
down to 1 m deep and up to 1 kHz, the resistance of the earth return comes
out up to 2 % low and the reactance is within 0.2 %. The mutual reactance
of two such wires is 1 % high at a distance of 50 m and 4 % at 200 m
(1 kHz). For layered soils the pure Carson series is approximate; we keep
it as a default for usability and document the escape hatch
(`mom_sommerfeld`) explicitly.

### Engine-side switch

A new field is added to `Engine`:

<!-- skip-doctest: schema sketch with a ``...`` body -->
```python
class Engine(BaseModel):
    ...
    earth_inductive_model: Literal["perfect_mirror", "carson_series"] = "perfect_mirror"
```

`Conductor.inductance_model = "neumann"` continues to mean *use
the Neumann self/mutual integrals* — no change. Whether the
**earth** behaves like a perfect mirror or like a finite-σ Carson
half-space is now a property of the **engine** rather than of each
conductor, because every distributed conductor in the same world
sits above the same earth. Default is `"perfect_mirror"` for
backward compatibility (every existing test and notebook keeps its
exact result).

`Conductor.inductance_model = None` is unchanged — the system stays
real and the DC fast path is preserved bit-exact, regardless of
`earth_inductive_model`.

### What about the electric Green's function?

The Carson correction in this ADR addresses the **magnetic** image
only — i.e. the mutual-impedance contribution to the longitudinal
branch block. The **electric** image (charge image used by the
existing image / image_2layer / mom kernels for the leakage
current to soil) is *not* affected. That part already uses the
appropriate static Green's function for the soil model
(homogeneous, two-layer, n-layer). The two pieces are physically
decoupled in the quasi-static regime: the conductive current in
the wires sees the earth via the magnetic Green's function (Carson
territory), the leakage current sees it via the electric Green's
function (already implemented). For full electromagnetic coupling
one would have to upgrade `mom_sommerfeld` to the Pollaczek
kernel; that is left as a follow-up — see ADR-0006 (deferred).

## Alternatives considered

### Deri/Semlyen complex depth

The approximation of Deri et al. 1981 replaces Carson's integral by a
closed form for the **whole** external impedance per metre (image term
and correction together)

$$
Z'_\text{Deri}(\omega) \;=\;
\frac{j\omega\mu_0}{2\pi}\,
\ln\frac{D'}{D},
\qquad
p \;=\; 1\Big/\sqrt{j\omega\mu_0\sigma_\text{earth}},
$$

$$
D' \;=\; \sqrt{(h_i + h_j + 2p)^2 + d_{ij}^2},
\qquad
D \;=\; \sqrt{(h_i - h_j)^2 + d_{ij}^2},
$$

that is, the image in a perfectly conducting plane at the **complex
depth** $p$ below the soil surface; for the self impedance $D$ is the
wire radius. It is appealingly cheap (no series). Without the image term
it deviates from Carson's $P + jQ$ by at most 2.5 % for $\theta = 0$,
3.1 % up to 60° and 13 % at 90° (near $a = 3.5$). We keep it as
an internal sanity check in `coupling/carson.py`
(`deri_semlyen_correction`) and use it in tests as a second
opinion against the series implementation; we do **not** use it as
the production code path.

### Direct numerical Sommerfeld quadrature

Pollaczek 1926 treats a homogeneous earth, like Carson. For a layered
half-space the integral contains the reflection coefficient of the whole
layer stack and has to be evaluated numerically. This is already
implemented for the **electric** Green's function in
`solver/mom_sommerfeld.py`. The **magnetic** Sommerfeld kernel
would slot into the same backend and would be the rigorous answer
for the layered case. Cost: every frequency requires a 2-D
Sommerfeld quadrature *per segment pair* — orders of magnitude
slower than the closed-form Carson series. We defer this to a
follow-up ADR (ADR-0006) and use `mom_sommerfeld` (electric only)
plus Carson series (magnetic) as the typical working configuration.

### Layered earth via effective resistivity

A pragmatic middle ground: when the soil is layered we replace
$\rho_\text{earth}$ in the Carson series by an **effective**
resistivity $\rho_\text{eff}(\omega)$ that interpolates between
$\rho_1$ (when $\delta(\omega) \ll h_1$, the first-layer regime)
and $\rho_2$ (when $\delta(\omega) \gg h_1$, the deep regime).
We keep this as a **future option** and currently emit a runtime
warning instead. The reason: the depth-blending is itself an
approximation whose validity range is the same as the layered
integral we are trying to avoid. Better to be explicit about the
approximation than to hide it inside an interpolation rule.

## Validation

Every test below is implemented in `tests/test_carson_coupling.py`
unless noted otherwise.

### Unit tests against Carson 1926

The printed values and their tolerances are kept in
`groundfield.references.carson`. All wires are 1000 cm above the ground;
the conductivity is given in electromagnetic cgs units,
$\lambda = 10^{-12}$ emu is 10 Ωm and $10^{-14}$ emu 1000 Ωm.

1. **Wave antenna, 10 Ωm (Carson p. 552)**
   $f = 50\,\mathrm{kHz}$ → $a = 4.0$, $\theta = 0$ →
   $J = 0.126 + j0.168$. Tolerance: 0.0005.
2. **Wave antenna, 1000 Ωm (p. 552)**
   Same geometry → $a = 0.4$ → $J = 0.323 + j0.871$ as printed. The exact
   value is $0.3222 + j0.8534$; the printed $Q$ is 2 % too high, so the
   test allows 2.1 %.
3. **Railway (pp. 553, 554)**
   $f = 25\,\mathrm{Hz}$, second wire 40 m apart. In 10 Ωm $a = 0.2$,
   $\theta = 63.5°$ → $J = 0.369 + j1.135$ (tolerance 0.0005); from the
   rail at the surface $a = 0.184$, $\theta = 76°$ →
   $J = 0.378 + j1.165$ (0.0015). In 1000 Ωm $a = 0.02$,
   $\theta = 63.5°$ → $J = 0.391 + j2.27$ (0.005).
4. **Between the two forms**
   Four values of an own quadrature of eq. 29, at $a = 0.5$ and 1
   ($\theta = 0$) and at $a = 2$ and 6 ($\theta = 45°$). Tolerance:
   $10^{-6}$. Carson's curves (Figs. 2, 3) can be read to about 0.002 in
   $P$ and 0.004 to 0.01 in $Q$. `tests/test_carson_pq.py` compares 15
   points with them ($a = 1$ to 5; $\theta = 0$, 45° and 90°) and allows
   0.003 in $P$ and 0.007 to 0.008 in $Q$.

### Regime-boundary continuity

5. At $a = 0.25$ the series (regime 1) and the quadrature (regime 2)
   agree within $10^{-13}$ in $P, Q$ ($\theta = 0$, 30° and 60°).
6. At $a = 15$ the quadrature (regime 2) and the asymptotic expansion
   (regime 3) agree within $10^{-7}$ in $P, Q$ at these angles and within
   $10^{-6}$ up to 1.39 rad (`tests/test_carson_pq.py`). At $a = 5$, the
   limit of the first version, they differ by up to $1.6\cdot10^{-3}$.

### Limit checks

7. **$\sigma_\text{earth} \to \infty$** (perfect conductor) →
   $\Delta Z_\text{Carson} \to 0$. The branch block then tends to the
   Neumann matrix with the anti-parallel image, not to that of ADR-0004.
   Test: at $10^9\,\mathrm{S/m}$ the correction is below 5 % of the
   image term.
8. **$\omega \to 0$** → $\Delta Z_\text{Carson} \to 0$. At $f = 0$ the
   electrode currents equal those without Carson.
9. **Frequency monotonicity** — for fixed $\sigma_\text{earth}$
   and a 1 km PEN the real part of the diagonal
   $Z_b(\omega)$ grows monotonically with $\omega$ in
   $[10\,\mathrm{Hz}, 1\,\mathrm{kHz}]$. Sanity check: ohmic
   earth-return contribution increases with frequency. (Holds for 10, 100
   and 1000 Ωm; there is no test for it.)

### Engineering benchmarks

10. **1 km PEN self impedance**.
    `scripts/benchmarks/pen_1km_carson.py` solves a network with a 1 km
    PEN (radius 4 mm, 0.5 m deep, 100 Ωm) with the distributed-capable
    backends at $f \in \{50, 150, 500, 1000\}\,\mathrm{Hz}$ and lists
    the closed form per kilometre (for 0.6 m) next to it. Test: the
    reactance of an isolated 1 km PEN equals the closed form within 1 %
    at 50 Hz and 1 kHz (`tests/test_inductive_solver_integration.py`).
11. **Loop coupling with vs. without Carson**.
    Two parallel conductors, 1 km long, separation 50 m, 0.6 m deep in
    100 Ωm. The open-circuit voltage on the second one at
    $f = 50\,\mathrm{Hz}$ is 0.34 V per ampere with the perfect mirror
    and 0.19 V with Carson; the Sommerfeld kernel gives 0.15 V. The text
    first expected an *increase* of at least 5 %. There is no test for it.
12. **Cross-engine consistency at 50 Hz with Carson active**.
    `image` and `mom` must agree on the current of the source electrode
    within 5 % (`cim` and `bem` are names of these two since 2026.11,
    [ADR-0002](0002-engine-family.md)). `fem` first solved such a world as
    a resistive one, with a warning; its axisymmetric model now refuses a
    conductor that leaks along its route.

### Layered-earth handling

13. **Two-layer warning**. Solving a `TwoLayerSoil` world with
    `earth_inductive_model = "carson_series"` emits a `UserWarning`
    containing the string `"Carson series uses upper-layer rho_1"`.
14. **Carson with $\rho_1$ vs. the layered kernel**. For a TwoLayerSoil
    with $\rho_1 = 100\,\Omega\,\mathrm{m}$, $\rho_2 = 1000\,\Omega\,\mathrm{m}$,
    $h_1 = 1\,\mathrm{m}$ and wires 0.6 m deep the impedance per metre
    differs from that of the layered Sommerfeld kernel by 8 % (50 Hz) and
    9 % (1 kHz) for one wire and by 28 % and 41 % for two wires 50 m
    apart. The bounds first stated here (20 % and 10 %) hold for the one
    wire only. There is no test for them.

### Cross-references

15. **DC reproducibility** — `inductance_model = None` keeps the
    system real for any setting of `earth_inductive_model`
    (regression).
16. **Bit-exact perfect-mirror regression** — the full ADR-0004
    test suite continues to pass with `earth_inductive_model =
    "perfect_mirror"` (default).

## Consequences

### Positive

- Quantifies the relevance of the Carson correction for earth
  currents: "at which frequency / soil resistivity does the
  perfect-mirror approximation break down" can now be answered
  numerically, checked against Carson's printed examples
  (`tests/test_carson_coupling.py`).
- The closed-form Carson series adds essentially zero cost
  ($\mathcal{O}(M^2)$ scalar evaluations per frequency, vectorised
  via `numpy`). Frequency sweeps with $N_f \le 20$ on
  relevant geometries ($M \le 5\,000$) remain inside the
  workstation budget.
- The implementation is **physically transparent**: the
  series and the asymptotic form Carson published in 1926, with a
  quadrature of his integral in between.
  Tests against Carson's own worked examples are the gold
  standard.
- The earth conductivity now enters the inductance assembly
  explicitly, which makes the **penetration depth** $\delta$ a
  first-class diagnostic. The new
  `FieldResult.metadata["penetration_depth"]` exposes
  $\delta(\omega)$ per frequency for every engine.

### Negative

- For layered soil the series is an approximation. We document
  the limit and provide a quantified comparison against
  `mom_sommerfeld` in the validation notebook. A user who needs
  rigor on layered soil must switch backends.
- The branch block is rebuilt at every frequency. With Carson on
  and $N_f$ frequencies, $N$ segments, the assembly cost is
  $\mathcal{O}(N_f \cdot M^2)$ closed-form evaluations on top of
  the existing $\mathcal{O}(N_f \cdot N^3)$ LU. For typical
  ($M \le 5\,000$, $N_f \le 20$) the assembly is still
  $\le 10\,\mathrm{s}$ in the worst case; the LU dominates.

### Neutral

- Default behaviour (`earth_inductive_model = "perfect_mirror"`)
  is unchanged. Existing notebooks, tests and benchmarks produce
  identical results to ADR-0004. (Since 0.13.0 the default is
  `"sommerfeld"`, [ADR-0006](0006-sommerfeld-earth-return.md).)
- The Sommerfeld kernel for the magnetic Green's function on a
  layered soil is deferred to ADR-0006 (open). That ADR will
  add `solver/mom_sommerfeld.py` magnetic-kernel support and
  will reuse the same `engine.earth_inductive_model` switch with
  a third value `"sommerfeld"`.

## References

- **Carson, J. R.** (1926). Wave propagation in overhead wires
  with ground return. *Bell Syst. Tech. J.* **5**(4), 539–554.
  Primary source — equation 29 (the integral), 32–35 (series) and
  36, 37 (asymptotic form).
- **Pollaczek, F.** (1926). Über das Feld einer unendlich langen
  wechselstromdurchflossenen Einfachleitung. *Elektrische
  Nachrichtentechnik* 3(9), 339–359. Homogeneous earth.
- **Deri, A.; Tevan, G.; Semlyen, A.; Castanheira, A.** (1981).
  The complex ground return plane: a simplified model for
  homogeneous and multi-layer earth return. *IEEE Trans. PAS*
  **100**(8), 3686–3693. Used as a sanity check.
- **Oeding, D. & Oswald, B. R.** (2016). *Elektrische Kraftwerke
  und Netze*, 8. Aufl., Springer. §9.4 "Erdrückleiter".
- **Tleis, N. D.** (2008). *Power Systems Modelling and Fault
  Analysis: Theory and Practice*, Newnes. Ch. 3 — modelling of
  multi-conductor overhead lines and cables.
- **Sunde, E. D.** (1968). *Earth Conduction Effects in
  Transmission Systems*, Dover. Overhead lines: Eqs. (4.38) and (4.39),
  p. 112; buried wires: Eq. (4.44), p. 113; two layers: Eqs. (4.47),
  p. 114, and (4.55), p. 119; any number of layers: Eqs. (4.58) to (4.61),
  pp. 120 and 121.

---

## Amendment 2026.11 — Carson on its own baseline (review pass 10, F32)

Findings 10.20 (F32), 10.46 and 10.63.

1. **Baseline.** Carson's correction is the change of the impedance of a
   line and its **anti-parallel** image in a perfectly conducting earth.
   Section *Linear-system integration* added it to the Neumann matrix of
   ADR-0004 with its **additive** perfect-mirror image, which roughly
   doubled the earth-return reactance: 1.66–2.25 times Carson's value for
   100 m – 1 km lines and +41 % on $|Z|$ at 1 kHz for a TN network with
   inductive PEN conductors (review pass 10). Since 2026.11
   `carson_series` assembles the inductance matrix with
   `image="antiparallel"`; a 1 km isolated PEN reproduces
   $l\,X'_\text{Carson}$ within 1 %
   (`tests/test_inductive_solver_integration.py::test_carson_series_reactance_matches_carson`).
2. **Regimes.** The small-$a$ regime ($a \le 0.25$) evaluates Carson's
   series to $a^{12}$, with the sign rule read as the sign of each
   coefficient (the literal recursion is $10^{-9}$ off at $a = 0.25$); the
   self-term quadrature at $\theta = 0$ uses a graded composite rule and is
   at round-off; the asymptotic expansion is used only for $a > 15$, with
   the sign of the $a^{-7}$ term of $Q$ corrected. At $a = 5$, the boundary
   until then, the result jumped by up to $9.3 \cdot 10^{-4}$; with the
   correct sign it would be $1.6 \cdot 10^{-3}$. Regime 2 therefore covers
   $0.25 < a \le 15$.
3. **Cost.** $P$ and $Q$ are memoised (bit-identical) and the corrections
   of all frequencies are built in one assembly.
4. **Positioning.** `carson_series` is the fast approximation for long
   parallel lines over homogeneous earth; it is not a general replacement
   of `sommerfeld`, and the documentation no longer calls the two
   "identical".
5. **Validity domain (second adversarial audit, A2C-1).** The per-metre
   tiling — the per-metre correction at the horizontal axis distance times
   the length over which the two segments overlap — is kept for
   near-parallel pairs ($|\cos\varphi| > 0.99$) of near-horizontal
   segments (inclination below 8.1°) on one side of the surface. A pair
   with one wire overhead and one buried has no anti-parallel baseline (a
   perfect conductor screens the soil) and couples through the field
   transmitted into the soil, `carson_mixed_mutual_correction` (Carson's
   $J$ and the remainder of the buried wire's attenuation; Ametani et al.
   2009). Against an independent quadrature it agrees to 4.2e-9 for
   x ≤ 300 m ($q = x\sqrt{\omega\mu_0\sigma} \le 8.4$ at 1 kHz in
   10 Ω·m; 1e-10 at 50 Hz) and to 1.2e-7 at x = 1 km ($q = 28$), where
   Carson's $J$ itself was evaluated by QUADPACK's Fourier rule (the "1e-9"
   first stated here was measured up to 300 m). With the quadrature of
   2026-12-28 (regime 2) the two agree within a relative 1e-12 up to 300 m
   and 1e-10 at 1 km. Oblique pairs and every
   pair and self term of a segment inclined by more than 8.1° get the
   Sommerfeld correction of a homogeneous earth of the same conductivity;
   before, an oblique pair got the per-metre value once per segment pair,
   which grew with the number of segments (two 1 km leads at 9°: 20× the
   Sommerfeld coupling). At the 8.1° boundary the result steps by the
   error of the per-metre model there (12 % for two 1 km leads 2 m apart
   at 1 kHz; 12.8 % after item 6).
6. **Order of the segments (third adversarial audit).** Near-parallel
   pairs that are not exactly parallel were projected on the axis of the
   pair's first segment: reversing the segment order moved entries by up
   to 3.1 % of the largest one, and a pair could get an overlap in one
   order and none in the other. They are projected on the bisector of the
   two axes from the mean of the mid-points; every order and direction
   gives the same matrix. Exactly parallel pairs keep their projection.
   The step at 8.1° of item 5 becomes 12.8 % for two 1 km leads 2 m apart
   at 1 kHz (12.3 % with the old projection; 42 % for two 300 m leads at
   50 Hz).
7. **Tilted pairs per stretch (audit W1R3-07).** A near-parallel pair that
   is not parallel took the per-metre value at its mid-point distance for
   the whole overlap, so a lumped pair and its pieces differed: a core
   crossing its shield's axis at mid-length, loop reactance at 1 kHz,
   4.3e-4 at 2e-3 rad, 1.4e-3 / 4.4e-3 / 1.9e-2 / 5.2e-2 at 4e-3 / 8e-3 /
   2e-2 / 4e-2 rad. Where the pair comes close within its overlap — its
   smallest distance there is below 30 times the change of its horizontal
   offset along the overlap — the correction is integrated over the
   overlap with Gauss–Legendre nodes (4, plus 8 per change of the offset
   by $h_i + h_j$, at most 32; on one depth no closer than touching).
   Elsewhere the mid-point value is exact to second order (an error of
   about $(\text{change}/d)^2/24$ of the entry, below 5e-5) and the pair
   keeps its single entry, as do pairs parallel up to round-off (bit for
   bit; the golden cases do not move). Lumped pair and pieces now agree
   within 2.9e-6 in the matrix and 8.0e-6 of the solved loop. The
   100-house star has 3173 tilted entries among its 6710, none of which
   comes that close: it keeps every entry and its cost (integrating all of
   them cost 5.5 s of QUADPACK per frequency for 1.8e-6 of X).
8. **Accuracy for networks of short cables (stream w3perf, item 7).**
   Carson's correction belongs to infinitely long lines; tiled over the
   pieces of short service drops (30 … 60 m at a skin depth of 159 m,
   1 kHz, 100 Ω·m) it overstates the earth return of a generated LV
   network. Against `sommerfeld` with a refined discretisation (PEN in
   2.5 m pieces, 1 m segments; the default `sommerfeld` agrees with it to
   4e-5 … 1e-3, 1e-3 for the 5-house radial network), the input impedance
   of the generated star (100 houses) and grid
   (100 and 50 houses) networks with an insulated Neumann PEN reads X
   +9.3 … +14.9 % and R +5.5 … +10.9 % high at 1 kHz under
   `carson_series`; over the generated star, radial and grid networks of
   5 … 100 houses (100 Ω·m and 30 … 200 Ω·m) X is 4 … 21 % and R up to 11 %
   high at 1 kHz and X 21 … 50 % and R up to 0.9 % high at 50 Hz (values of
   2026.11.0 with the leakage part of the soil at direct current, for today's see
   [earth return](../explanation/earth-return.md); audits W3B-02, W3R2B-03; at 1 kHz / 50 Hz the 5-house radial network
   +13 % / +31 %, the 10-house radial network +20 % / +41 %, the 30-house
   star +17 % / +44 %, the 80-house radial network +19 % / +50 %; R of the
   100-house radial network +11 % / +0.9 %). `perfect_mirror` reads
   +38 % / +40 % (10-house radial), +26 % / +37 % (30-house star),
   +36 % / +41 % (80-house radial) and +44 % / +45 % (5-house radial), so
   at 50 Hz `carson_series` is no closer than `perfect_mirror` except for
   the 5-house radial network.
   This error changes with the geometry. A change of
   the network is therefore reproduced by `carson_series` only to within
   that error: across the cabinet fix of audit W1B-01/02 the star's X
   moves by +1.18 % under `carson_series` and −3.54 % under `sommerfeld`
   (the refined reference: −3.54 %), across the cabinet threshold of the
   100-house grid by +1.81 / −2.77 % (reference −2.77 %), of the 50-house
   grid by −21.6 / −18.9 % (reference −18.9 %). For such networks use
   `sommerfeld`; `carson_series` is the fast choice for long parallel
   lines.

## Corrections (2026-12-28)

The places above are corrected in the text. Except for the quadrature, no
number of the code changes.

- **Quadrature** (regime 2). QUADPACK's Fourier integrator gave 0 for two
  wires whose horizontal distance is not zero but below about $10^{-3}$ of
  the sum of their heights. Two rays in the complex plane replace it.
  Elsewhere $P$ and $Q$ move by at most $3\cdot10^{-10}$, at rare single
  points by up to $3\cdot10^{-5}$.
- **Perfect mirror** ("Context"). The additive mirror was called the limit
  $\sigma_\text{earth} \to \infty$ and accurate for distances small
  against the skin depth, with a reference to Sunde. It is neither (see
  the corrections of [ADR-0004](0004-inductive-coupling.md)), and Sunde has
  the image with the negative sign (Eq. (4.38), p. 112); the reference is
  dropped. The excess of its reactance was called slight. In the example
  now given it is 56 % at 50 Hz and 70 % at 1 kHz.
- **Regimes.** The formula for small $a$ is Carson's short form (eqs. 34,
  35), not his series (eqs. 32, 33). In $Q_\text{large}$ the factor
  $1/\sqrt{2}$ of the $a^{-3}$ term was missing, although the text below
  the formula named it, and the term after $a^{-5}$ had the wrong sign. The
  error at $a = 5$ is up to $1.6\cdot10^{-3}$, not $5\cdot10^{-4}$. The
  limits and the rule for $\theta \approx 0$ were those from before item 2
  of the amendment. The $a^{-7}$ term and the limit $a = 15$ are not
  Carson's.
- **Exactness** ("Earth-conductivity source"). The text did not say that
  the series holds for infinitely long wires above the earth only.
- **Complex depth.** The formula read $\ln((D' + p)/D)$ and was called a
  correction. The depth enters as $2p$ inside $D'$, and the result is the
  whole external impedance. The deviations from Carson's integral are now
  measured values.
- **Pollaczek 1926** treats a homogeneous earth. The text named the paper
  as the source of the layered kernel.
- **Sunde 1968** ("References"). The list named chapter 7 for a
  buried-wire equivalent. The impedances with earth return are in chapter 4,
  that of buried wires in 4.6.
- **Tleis 2008** ("References"). The list named chapter 3 for a modern
  Carson series in SI units, which could not be confirmed. It now gives the
  subject of the chapter.
- **Validation.** Several items named tolerances or tests that do not
  exist. They now state what the tests check. Three have no test: the
  frequency monotonicity, the loop coupling and the comparison with the
  layered kernel. The wires in Carson's examples are 1000 cm high, not
  30 ft. His printed $Q$ for $a = 0.4$ is 2 % off the exact value, so 0.5 %
  could not hold. ADR-0004 was given as the limit of a perfect conductor,
  and the item on the loop coupling expected the opposite of what is
  computed.

