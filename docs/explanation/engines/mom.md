# `mom` — method of moments, one current per segment

This page explains the engine that solves for one current per segment:
the integral equation behind it, its two source kernels, how accurate it is
and where its limits are. Read it when you use `mom` for touch and step
voltages near grids and stars, or to cross-check `image` and
`image_2layer`.

!!! abstract "At a glance"

    | | |
    |---|---|
    | Soil | homogeneous or two layers (a `MultiLayerSoil` whose canonical stack has at most two layers) |
    | Green's function | the kernels of the image family: source plus air image, Tagg / Sunde series, the Sommerfeld kernel of ADR-0007 across the interface |
    | Current model | one pulse current per segment |
    | Source kernel | line (default: Galerkin, each segment a uniform line current) or point (`kernel="point"`: point matching, each segment a point at its midpoint; the only one up to 2026.11.0) |
    | Accuracy | converges to the thin-wire solution: impedances of rods, strips and rings and touch voltages 1 m beside them within 1 % at 0.5 m segments in homogeneous soil ([Numerics](#numerics)) |
    | Status | current; `bem` is a deprecated name that runs it |

## What it solves

`mom` solves the same physical problem as the image family — the
quasi-static current field of thin-wire electrodes in homogeneous or
two-layer soil, see [`image`](image.md#what-it-solves) and
[`image_2layer`](image_2layer.md#what-it-solves) — but drops the
uniform-current ansatz. Each segment carries its own leakage current, so
the solve resolves how current distributes along an electrode (end and
corner effects), between the electrodes of a bonded cluster and across a
layer interface.

Its role in the family is twofold: it **checks the current model** of the
image family on the same kernel and discretisation, and it gives the
**reference values of field quantities** — touch and step voltages near
corners, tips and passive wires, transferred potentials — for which the
image family is too coarse.

## Mathematical and physical context

### The integral equation

With the Green's function $G(\mathbf r, \mathbf r')$ of the soil (the
potential at $\mathbf r$ per ampere injected at $\mathbf r'$, homogeneous
or two-layer, see [`image`](image.md) and
[`image_2layer`](image_2layer.md)) the potential on the surface of a thin
wire is the integral of the leakage current density $\iota(l)$ (in A/m,
$l$ the arc length) along all wires,

$$
\varphi(\mathbf r) = \int_{\text{wires}} G(\mathbf r, \mathbf r')\,\iota(l')\,\mathrm dl' .
$$

Every point of an electrode must sit at the potential of its cluster, so
the left-hand side is known on the wires and $\iota$ is the unknown: a
Fredholm integral equation of the first kind. Physically, the current
distributes itself so that the metal is an equipotential.

### Method of moments: line kernel and point kernel

The method of moments (Harrington 1968) expands $\iota$ in basis functions
and enforces the equation with test functions. The basis of `mom` is one
constant current $I_j$ per segment $j$ (pulse functions). `Engine.kernel`
selects how the equation is tested:

- **`"line"`** (default) tests with the basis functions, the **Galerkin**
  scheme. The source is the line current, and the potential is averaged
  along the receiving segment:

    $$
    Z_{ij} = \frac{1}{L_i L_j}\int_{L_i}\!\int_{L_j}
    G(\mathbf r, \mathbf r')\,\mathrm dl'\,\mathrm dl ,
    $$

    with the wire radius as the distance on the segment itself. The direct
    term and the near images are integrated in closed form, far ones by their
    expansion: it is the [line kernel of the image family](../kernels.md),
    with one current per segment instead of one per wire.

- **`"point"`** tests at the segment midpoints (delta functions, **point
  matching** or collocation) and takes the source as a point at its midpoint:

    $$
    Z_{ij} = \frac{\rho}{4\pi}\,K_{ij},\qquad
    K_{ij} =
    \begin{cases}
    \text{potential at midpoint } i \text{ of a unit point source at midpoint } j, & i \ne j,\\[2pt]
    2\ln(L_i/a_i)/L_i + \text{images}, & i = j,
    \end{cases}
    $$

    with $L_i$ the length and $a_i$ the wire radius of segment $i$. It
    reproduces the results up to 2026.11.0, except for horizontal and sloping
    wires once a wire of the world reaches $h_1$, bare conductors with a piece
    across $h_1$, and worlds with inductive conductors, which also need
    `earth_galvanic_model="dc"`
    ([point kernel](../../reference/known-limitations.md#current-ansatz-and-source-kernels)).

`metadata["solver"]` says which ran (`"galerkin"` or `"point_matching"`),
`metadata["kernel"]` names the kernel, and `FieldResult.potential` takes the
segments the same way, as lines or as points. The matrix is assembled
directly, entry by entry.

### Network solve

The segment currents $\mathbf I_\text{seg}$ and the node potentials
$\boldsymbol\varphi_n$ enter the bordered system

$$
\begin{bmatrix} Z & -C \\ C^{\top} & 0 \end{bmatrix}
\begin{bmatrix} \mathbf I_\text{seg} \\ \boldsymbol\varphi_n \end{bmatrix}
= \begin{bmatrix} \mathbf 0 \\ \mathbf I_\text{in} \end{bmatrix},
$$

with the incidence matrix $C$ ($C_{in} = 1$ if segment $i$ belongs to node
$n$) and the injected node currents $\mathbf I_\text{in}$, plus one row and
column per finite conductor branch, as in the
[engine family](index.md#network-equations). The first block row says that
every segment of a node sits at the node potential, the second that the
segment currents of a node add up to its injected current. $Z$ is
symmetric; the bordered matrix as assembled is not, and is solved with a
dense LU.

Every node with soil contact is an unknown, also without a source: a
source-free cluster floats with zero net current, so transfer impedances
are reciprocal (B8) and passive networks carry their equalising currents.
The node potential is reported as the mean of its segment potentials,
which the solve makes equal.

`mom` runs the shared pipeline of the image family (discretise, inject,
topology, branches; ADR-0014): two-terminal sources (`return_to`), voltage
sources (one current unknown and one constraint row each), junction nodes
and inductive conductors behave exactly as with `image`.

### Concrete-encased wires

A concrete-encased wire (`concrete_shell_coefficient_ohm_m` $= C$, in
Ω·m; ADR-0012) adds the radial resistance of each segment's shell,
$C/\Delta s_k$ for a segment of length $\Delta s_k$, to the segment's
diagonal entry, and the drop $C I_k/\Delta s_k$ to its potential: the
reported potential is that of the metal. With one owner per segment the
image family solves the same system: the two agree to $7\cdot10^{-16}$
with shells, in homogeneous, two-layer and cross-layer soil, and a ring,
whose current stays uniform, rises by exactly $C/(2\pi r)$ (to
$10^{-14}$; see [concrete shells](../concrete-shells.md#in-the-moment-method)).

### Bare conductors

A bare conductor (`coupling_to_soil="galvanic"`) is a chain of pieces of
`Conductor.discretize_segment_length`: each piece is one node of the network,
with half of its series resistance to either side. With the line kernel the
leakage of a piece is resolved like that of an electrode: the piece is cut into
segments of at most `Engine.segment_length`, all at the potential of the node,
each with its own current. A PEN in pieces of 10 m therefore gives the same touch
voltages as one in pieces of 1 m (at a ring of 3 m radius within 0.2 % of each
other), and the piece length only has to resolve the voltage drop along the
conductor. With `kernel="point"` a piece is one segment, as up to 2026.11.0, and in
the image family it carries one uniform current.

## Numerics

### Convergence

Deviation from an independent thin-wire Galerkin solution (it shares no code
with groundfield; its segments shorten to 1.5 … 2 wire radii at the wire ends).
Impedance and touch voltage 1 m beside the wire, with segments of
1 / 0.5 / 0.25 m:

| Case, 100 Ω·m unless noted | Line kernel | Point kernel |
|---|---|---|
| rod 3 m, $a$ = 8 mm, from the surface | Z +0.55 / +0.39 / +0.27 %, touch +0.58 / +0.44 / +0.31 % | Z +0.16 / −0.63 / −1.10 %, touch −0.25 / −1.16 / −1.69 % |
| the same rod through $h_1$ = 2 m, 1000 / 30 Ω·m | Z +1.41 / +1.03 / +0.74 %, touch +1.44 / +1.10 / +0.80 % | Z +6.0 / +2.4 / +0.44 %, touch +6.0 / +2.2 / +0.10 % |
| two bonded 10 m strips 5 cm apart | Z +0.40 / +0.26 / +0.16 %, touch +0.46 / +0.32 / +0.21 % | Z +45 / +17 / +4.7 %, touch +91 / +34 / +9.0 % |
| passive 10 m strip 5 cm beside a live one | its potential +0.46 / +0.29 / +0.18 % | its potential +107 / +40 / +12 % |

- **The line kernel converges.** What is left is the discretisation of the
  current, which crowds at wire ends and jumps at a layer interface; it falls
  by about 30 % each time the segments are halved. A rod whose head lies 0.5 m
  deep has two ends in the soil and reads Z +0.90 / +0.66 / +0.47 %, touch
  +1.34 / +0.96 / +0.67 %. A ring has a uniform current by symmetry and shows
  the polygon error of the segments alone (−0.24 % at 0.5 m, −1.5e-4 at
  0.125 m, benchmark B3).
- **The point kernel does not.** The exact potential of a collinear
  neighbour at the midpoint is the line integral
  $\frac{1}{\Delta s}\int_{\Delta s/2}^{3\Delta s/2}\mathrm dx/x = \ln 3/\Delta s$
  per unit current; the point source gives $1/\Delta s$ (−9 %). The self
  image of a shallow segment is a point image, too. Both errors scale with
  the near-field terms themselves, so the solution drifts under refinement
  and ends below the thin-wire limit. Wires closer than about a segment
  length need the line kernel.

`mom` against `image` isolates the effect of the current model: both use the
same kernel, so their difference is the uniform-current ansatz (validation:
B6, B10, B13 and the
[field quantities](../validation.md#field-quantities-near-the-electrode)).

### Cost

The matrix is dense, $N \times N$ for $N$ segments, and its LU
factorisation costs $O(N^3)$: it dominates for large $N$, and an inductive
world needs one factorisation per frequency. Memory and timings are on
the [performance page](../performance.md).

## Validation

The benchmarks compare `mom` with an independent thin-wire solver for rods,
rings, a rod through a layer interface and a ring with three bonded rods
(B2, B3, B6, B7, B10). Near-field quantities next to grid corners and star
tips, where the uniform current of the image family fails, are compared on the
[`image`](image.md#field-quantities-and-the-uniform-current-ansatz) page.
Reciprocity holds to $10^{-8}$ (B8).

<!-- generated:begin mom -->
Generated from the benchmark run measured on 2026-12-27 with groundfield 2026.12.0 (Python 3.12.16, NumPy 2.4.4, SciPy 1.17.1, numba installed: yes; Darwin arm64); bounds from `tests/benchmarks/tolerances.py`. Details and all cases: [Validation and benchmarks](../validation.md).

| Benchmark | Measure | Bound | Worst measured | Cases | Status | Note |
|---|---|---|---|---|---|---|
| B2 Rod, homogeneous soil | abs(Z/Z_ref - 1) | 0.5 % | 0.39 % | 3 | pass | converges with the segments; point kernel -0.63 / -1.10 / -1.39 % (10.31) |
| B3 Ring, homogeneous soil | abs(Z/Z_ref - 1) | 0.3 % | 0.24 % | 3 | pass | uniform current by symmetry |
| B6 Top-layer electrodes, two-layer soil | abs(Z/Z_ref - 1) | 0.5 % | 0.38 % | 10 | pass | one current per segment |
| B7 Rod through the layer interface | abs(Z/Z_ref - 1) | 0.5 % | 0.45 % | 2 | pass | point kernel +0.19 / -1.1 % |
| B8 Two-port reciprocity | abs(Z_AB/Z_BA - 1) | 1e-7 | 7.3e-9 | 2 | pass |  |
| B9 Limits of the layered kernels (`equal_rho_integral`) | abs(Z/Z_ref - 1) | 1e-10 | 0 | 3 | pass | image_2layer, mom, mom_sommerfeld, cim, bem |
| B9 Limits of the layered kernels (`layer_limit_integral`) | abs(Z/Z_ref - 1) | 0.1 % | 5.0e-4 | 2 | pass | physical limit |
| B10 Ring with three bonded rods | abs(Z/Z_ref - 1) | 0.2 % | 2.2e-4 | 2 | pass | one current per segment; point kernel -0.79 / -1.02 % |
| B11 Grid refinement | abs(Z(ds)/Z(ds/2) - 1) | 0.6 % | 0.45 % | 2 | pass | from above, monotone; point kernel 0.86 / 0.14 % |
| B13 Ring with an inductive 400 m line (`image_vs_mom`) | compare_engines row deviation (Re and Im) | 5 % | 0.23 % | 1 | pass | inductive branch shared; galvanic part differs by the ansatz |
<!-- generated:end mom -->

## Validity range

| Condition | Limit | Behaviour outside |
|---|---|---|
| Soil | one or two distinct layers | `BackendCapabilityError` for three distinct layers (use `mom_sommerfeld`) |
| Concrete shells | thin shell per segment, $C/\Delta s$ on the diagonal (ADR-0012) | — |
| Bare leads and rods that end inside a more conductive layer | the end at least about 0.5 m beyond the interface (1000 / 30 Ω·m, 0.5 m segments: up to +3.7 % 5 cm beyond, +2.8 % 20 cm, +2.0 % 50 cm; in 10000 / 100 Ω·m up to +6.5 %) | none; segments shorter than half of the part beyond it reduce it ([table](../../reference/known-limitations.md#current-ansatz-and-source-kernels)) |
| `kernel="point"`: wires beside each other, crossing wires; feet of touch and step voltages | at least half a segment length away; 1.25 segment lengths | `PointKernelDistanceWarning` with the estimated change ([size](../../reference/known-limitations.md#current-ansatz-and-source-kernels)) |
| `kernel="point"`: wires near or through $h_1$ | segment midpoints at least 0.1 segment lengths from $h_1$ once a wire reaches it, 0.6 with every wire above it | `BackendCapabilityError`; with every wire above $h_1$ `PointKernelInterfaceWarning` between 0.387 and 0.6 |
| `kernel="point"`: shallow segments | at most four times as long as deep | `ShallowSegmentWarning` |
| Ends of rods and bare conductors at an interface | more than one wire radius away (+20 % with the tip of a 4.5 m rod at $h_1$ in 1000 / 30 Ω·m) | `InterfaceContactWarning` |
| Horizontal wires next to an interface | axis outside the reach (3.9 wire radii at contrast 33; +3.6 % at 2 radii) | `InterfaceContactWarning` |
| Size | dense $N \times N$ matrix, one LU per inductive frequency, $O(N^3)$ | memory and time ([performance](../performance.md)) |
| Frequency | quasi-static, $f < 1$ kHz | — |

The interface limits of rod ends and horizontal wires are those of every
thin-wire engine: the thin wire has no end face and no current crowding to its
near side. They are explained on the
[`image_2layer`](image_2layer.md#electrodes-that-reach-the-interface) page.
What to do instead, and the other limits:
known limitations of the [current ansatz and kernels](../../reference/known-limitations.md#current-ansatz-and-source-kernels)
and of the [soil layers](../../reference/known-limitations.md#soil-layers);
the warnings: [warnings reference](../../reference/warnings.md).

## Literature

- Harrington, R. F. (1968). *Field Computation by Moment Methods*.
  Macmillan, New York.
- Meliopoulos, A. P. S., Xia, F., Joy, E. B., & Cokkinides, G. J. (1993).
  An advanced computer model for grounding system analysis. *IEEE
  Transactions on Power Delivery* 8(1), 13–23.
- Heppe, R. J. (1979). Computation of potential at surface above an
  energized grid or other electrode, allowing for non-uniform current
  distribution. *IEEE Transactions on Power Apparatus and Systems*
  PAS-98(6), 1978–1989.
- Colominas, I., Navarrina, F., & Casteleiro, M. (2007). Numerical
  simulation of transferred potentials in earthing grids considering
  layered soil models. *IEEE Transactions on Power Delivery* 22(3),
  1514–1522 (Galerkin boundary elements for earthing grids).

Architecture decisions: [ADR-0001](../../adr/0001-two-layer-method.md),
[ADR-0002](../../adr/0002-engine-family.md),
[ADR-0014](../../adr/0014-backend-registry-and-pipeline.md),
[ADR-0015](../../adr/0015-line-source-kernel-default.md) (line kernel),
[ADR-0017](../../adr/0017-soil-kernel-at-frequency.md) (soil at frequency). API:
`groundfield.solver.mom.solve_mom`.

## Audit trail

??? note "Line kernel (since 2026.12)"

    Up to 2026.11.0 `mom` had the point kernel only. The comparison of the
    solvers with independent calculations in December 2026 (findings C3, C7 and
    C8) measured what that costs: impedances 0.6 … 1.9 % low, touch voltages up
    to 2.3 % low and drifting, close parallel wires wrong by tens of per cent.

??? note "Assembly, naming and passive clusters (findings 10.29, 10.31, 10.59)"

    - Up to 0.15.0 the reaction matrix was extracted by applying the
      image-family operator to an identity matrix, an $O(N^3)$ product per
      image term with bit-identical entries; it is now assembled directly
      (finding 10.59).
    - Review pass 10 corrected the name of the scheme of that time, the point
      kernel: point matching, not Galerkin (finding 10.31).
    - Up to 0.15.0 passive clusters were dropped from the unknowns and read
      back as an unweighted field mean, which broke reciprocity; every node
      with soil contact is now an unknown (finding 10.29).

??? note "Concrete shells (since 2026.11)"

    Up to 0.15.0 `mom` rejected concrete-encased electrodes. Since then it
    carries the per-segment shell term of ADR-0012.
