# ADR-0017: The leakage part of the soil kernel at frequency

| | |
|---|---|
| **Status** | Accepted |
| **Date** | 2026-12-26 |
| **Deciders** | Project maintainers |
| **Scope** | `Engine.earth_galvanic_model`; the reaction matrix and the segment potentials of every backend, `FieldResult.potential`, `solve_mutual_matrix`, `solve_mutual_field`; metadata `earth_galvanic_model`, `earth_galvanic_depth` |

## Context

ADR-0004 to ADR-0006 made the longitudinal impedance of the conductors depend
on frequency and left the soil kernel at direct current: the two pieces were
taken as "physically decoupled in the quasi-static regime" (ADR-0005). That
holds nearly in homogeneous soil only. The impedance between two earthed lines $a$–$b$ and
$c$–$d$ is

$$
Z(\omega) = \iint P(r;\omega)\,\mathrm d\mathbf l\cdot\mathrm d\mathbf l'
+ K_{ac} - K_{ad} - K_{bc} + K_{bd} ,
$$

and only the sum has a meaning: how it splits into a part per length and a part
of the ends depends on the gauge of the vector potential. The kernel $P$ of
ADR-0006 belongs to the gauge in which the vector potential of a horizontal wire
is parallel to it. The end part that belongs to it is $K(r;\omega)$, not
$K(r;0)$.

The comparison of the solvers of December 2026 (finding C1) measured the
error. Over a resistive lower layer a network of 21 rings read 0.8 % too high at
50 Hz and 16 % at 1 kHz in 30 / 1000 Ω·m with $h_1$ = 5 m, 3.5 and 54 % with
15 m, and 17 and 111 % in 10 / 1000 Ω·m with 15 m.

## Decision

1. **The kernel.** With the voltages $V^{TM}$ and $V^{TE}$ of the transmission
   lines in depth for a unit shunt current

    $$
    K(r;z,z';\omega) = \frac{1}{2\pi}\int_0^\infty
    \frac{V^{TM}(z|z') - V^{TE}(z|z')}{\lambda}\,J_0(\lambda r)\,
    \mathrm d\lambda ,
    $$

    for any number of layers and any layer of source and observer.

2. **A term, not a second kernel.** Every backend keeps its assembly of
   $K(r;0)$. The difference $\Delta K = K(\omega) - K(0)$ is bounded and smooth
   (a cone of slope $j\omega\mu_0/8\pi$, 0.3 mΩ/m at 1 kHz, at $r$ = 0; in
   layered soil up to 0.6 mΩ/m some 10 m away), so the
   midpoints of the segments suffice, whatever the kernel. It is one table per
   frequency: $\lambda$ from 1e-8 to 1e3 1/m with 12 nodes per decade, a fixed
   real matrix to the distances of the table, cubic lookup in
   $\operatorname{asinh} r$ (error below 3e-5 of $\lvert K\rvert$ up to 1 kHz).
   Beyond 1000 km the term falls as $1/r$.

3. **In the matrix and in every potential.** The term is part of the reaction
   matrix, of the segment potentials (electrode potentials) and of
   `FieldResult.potential` and `solve_mutual_*`. With the term in the matrix
   alone touch voltages at 1 kHz are 3.6 to 5.3 times too high.

4. **One depth.** Source and observer lie at the depth of the inductive wires
   (median by horizontal length, 0 in the air), without any at that of the
   shallowest point of the electrodes, where the current enters them. The
   induction along vertical wires is not modelled. For a rod it cancels the change of $K$ with depth nearly: with
   the depth of the wires a network with 6 m rods is within 0.6 % of a solution
   that has both, with the depth of the leakage up to 2 % off. Single rods of
   9 … 30 m, fed at the top, are within 0.03 % in $\lvert Z\rvert$ over a resistive
   lower layer and 0.9 % over a conductive one, with the mean depth of the leakage
   up to 2 %. For the
   same reason the field at the surface takes the table of the wires: the
   difference to a table for the depths 0 and 0.8 m is the voltage induced in
   the bonding conductor. The mean in place of the median let any cable 30 m deep
   shift the depth of a network 1 km away; the median does so only where the deep
   wires are the longer half (a cable of 2 km beside a network of 300 m: 4.7 % at
   1 kHz, 0.5 % at 50 Hz). Buried and
   overhead lines in one world differ by less than 0.4 % with either depth; wires
   10 … 30 m below the others keep an error of up to 5 % at 1 kHz. The median
   jumps where two depths share the length equally: 2 cm more or less of a wire of
   200 m, beside another one 0.8 m deep, change the impedance at 1 kHz by up to
   0.4 % with the wire at up to 4 m and by up to 2.5 % with it at 30 m. A depth
   for every connected network would cure both, but transfer impedances between
   networks at different depths would no longer be reciprocal.

5. **The option.** `Engine.earth_galvanic_model` is `"frequency"`, `"dc"` or
   `None`. `None`, the default, takes the term where the branches carry the other
   part of the impedance: with an inductive conductor and `"sommerfeld"` or
   `"carson_series"`. Homogeneous soil is included, so that a two-layer soil with
   nearly equal layers gives nearly the same result. Where the default stays at
   direct current and that changes the potential of a fed electrode for the same
   currents by 5 % or more, `GalvanicFrequencyWarning` gives the size: over its own potential, since
   that of a small return electrode, or of a rod among the anchors of a grounding
   matrix, can be a hundred times that of the station. For a grounding matrix the
   anchors are also taken together, since a network of many small electrodes changes
   more than each of them. A backend without the capability
   `galvanic_frequency` refuses `"frequency"`.

6. **Up to 3000 positions exactly, more in cells.** Segments at up to 3000
   different horizontal positions are nodes themselves. Of more, all in one
   square cell share a node at their mean position; the cells are as small as
   3000 nodes allow, however far a single electrode lies from the rest. $\Delta K = W D W^\top$ keeps the matrix symmetric. A
   station grid of 100 m x 100 m with 1000 rings of 12 segments in 10 x 10 km gets
   cells of 13 m; at 1 kHz the term of the station by itself is 0.2 of 278 mΩ
   off, that of one ring 1.1 of 299 mΩ on average and 2.5 mΩ at most. (A grid with bilinear weights, tried
   first, needs four nodes for every electrode standing alone and was 27 and
   85 mΩ off there with half the nodes.)

7. **Result files.** `save_result` writes a result with the term as schema
   version 2: a reader of version 1 would evaluate its potentials without the
   term and put touch voltages at 1 kHz several times too high in the network
   above, and far too low in a small one.

## Consequences

- ⚠ Every world with inductive conductors changes at frequencies above zero.
  At direct current, without inductive conductors, with `"perfect_mirror"`
  and with `"dc"` results stay bit-identical.
- The input impedance of a source against remote earth can have a negative
  reactance over a resistive lower layer (1.110 − 0.014j Ω at 50 Hz in the network
  above). The loop of the return current is not part of it.
- Worlds without inductive conductors stay at direct current by default, also
  networks of resistive conductors. In 30 / 1000 Ω·m with $h_1$ = 10 m a
  ring of 10 m radius reads 0.7 % too high at 50 Hz and 10 % at 1 kHz, a grid of
  100 m x 100 m 1.6 and 23 %; `"frequency"` corrects it, but then every frequency
  needs a solve of its own.
- ⚠ The reduction of a network to its grounding matrix,
  $(Y_L + Z_G^{-1})\,u = i$, needs `"frequency"` and one $Z_G$ per frequency as
  soon as the branches $Y_L$ are inductive: the world of the electrodes alone has
  no inductive conductor. With the default the network above comes out at its old
  value, 16 % too high at 1 kHz.
- $K$ is the exact complement of `"sommerfeld"` for horizontal wires in the soil.
  For a line on poles it lacks the vertical current in the air: the mutual reactance
  of two parallel lines of 100 m in 100 Ω·m is 12 … 13 % too low, of 1 km 2 %, as
  before.
  `"carson_series"` gains in networks of short lines over a
  resistive lower layer (27 → 2.8 % error in the network above at 1 kHz),
  loses a little over a conductive one (1.45 → 1.83 % in 1000 / 30 Ω·m with $h_1$ =
  10 m) and loses 0.7 … 2.8 percentage points for single lines of 1 … 3 km.
- The voltage along a lead is $\varphi_a - \varphi_b - \int j\omega\mathbf A\cdot
  \mathrm d\mathbf l$. The last part is not included in touch, step and probe
  voltages; it is zero for a lead at right angles to the conductors.

## Alternatives considered

- **A warning with an estimate of the error in place of the term.** Built first
  and never released. It needed about as much code as the term and left the
  result wrong. It stays for the worlds that the default keeps at direct current.
- **Two depths for the field** (surface and wires). Within 0.1 to 1.7 % of the
  touch voltage with the full loop at 1 kHz, against 0.2 to 1.7 % with one depth: no
  gain for a second table.
- **`"frequency"` in every world.** The most consistent choice. It changes
  every result above 0 Hz, also of worlds that so far gave one number for all
  frequencies, and takes one solve per frequency.
- **Layered soil only.** Leaves homogeneous results alone, but makes a jump of
  up to 0.4 % at 1 kHz between homogeneous soil and two nearly equal layers.

## Verification

- `empymod` 2.7 (exact layered half-space): the change of the impedance of two wires
  with frequency within 3e-4 (the formula by itself 1e-7), and the public API
  within 2 % with rings of 0.6 m radius for the wire ends.
- The closed form for homogeneous soil, the far limit $\rho_c/(2\pi r)$ and a
  second implementation with adaptive quadrature.
- Sunde's integrands of $P$ and $K$ (there $Q$) for two layers, without
  displacement currents, points at the surface: within 1e-14 and 1e-9 in five
  soils from 50 Hz to 100 kHz (added 2026-12-28).
- A network solver written for the comparison that shares no code with
  groundfield: input impedance within 0.4 %, touch voltages at 1 kHz within 2 %.

Tests: `tests/test_frequency_term.py`,
`tests/benchmarks/test_published_networks.py`, `tests/test_sunde_benchmark.py`.

## References

- E. D. Sunde, *Earth Conduction Effects in Transmission Systems*, Dover, 1968.
  Eqs. (4.25) and (4.26), p. 105: $P$ and $Q$ for two layers; Eqs. (4.27) to
  (4.31), pp. 105 and 106: the mutual impedance of two earthed lines; Eqs. (4.71)
  and (4.72), p. 123: homogeneous soil.
- K. A. Michalski and J. R. Mosig, "Multilayered media Green's functions in
  integral equation formulations", *IEEE Trans. Antennas Propag.* 45 (1997)
  508–519.
