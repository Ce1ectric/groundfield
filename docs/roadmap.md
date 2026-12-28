---
title: Roadmap
description: Planned, proposed and possible work on groundfield and the items left open by 2026.11.0.
---

# Roadmap

This page collects work that is planned or possible. The first section lists
what is scheduled for the release after 2026.12.0, the second what is planned
after that. Nothing in the other sections is scheduled: the
[proposals of December 2026](#proposed-in-december-2026), the items
[left open by 2026.11.0](#left-open-by-2026110), the
[performance work](#performance-work-from-the-hardware-benchmark-2026-11-28) and the
[older items](#status-of-the-roadmap-items-carried-in-the-changelog) of the
changelog. Up to 0.15.0 the roadmap was the last section of the changelog; it
moved here in 2026.11.0, when the release notes were condensed (see the
[changelog](changelog.md)). Ideas that a review pass recorded as *roadmap
candidates* stay on the page of that pass in the
[audit history](audit/index.md).

## Scheduled for the next release

A comparison of the solvers with other open-source engines and with
independent calculations (December 2026) set the order of the work. Its first
three steps came with 2026.12.0: the corrections and benchmarks, the line
kernel in `mom` and `mom_sommerfeld`, and the
[leakage part of the soil kernel at frequency](explanation/earth-return.md#the-leakage-part-at-frequency)
(see the [changelog](changelog.md)). Scheduled next:

- **A built-in benchmark to compare machines** (requested and scheduled by
  the author on 2026-11-29). groundfield gets a performance benchmark that
  runs the same fixed workloads on any computer and puts the results of
  several machines and releases side by side, so that a new machine, a
  pool PC or a release can be judged with one command instead of a study
  like the
  [hardware benchmark of 2026-11-28](#performance-work-from-the-hardware-benchmark-2026-11-28)
  below. Planned content:
    - **Entry points.** `python -m groundfield.benchmark run` and
      `python -m groundfield.benchmark compare`, and the same as
      functions. The module belongs to the package, so that an installed
      release runs it without a checkout and without network (unlike the
      maintenance tools in `scripts/`, finding 10.02).
    - **Workloads.** Fixed and versioned, built through the public API
      with fixed seeds, one per cost class of the workload table of that
      benchmark: the homogeneous image family with the kept matrix and in
      row blocks, the two-layer series, the cross-layer path, inductive
      conductors with the tabulated Sommerfeld assembly, `mom`, an AP1-like
      station from the generator and, with the extra `fem3d`, a 3-D `fem`
      solve. Quick, standard and full tiers (minutes to about an hour), so
      that a quick run fits a laptop.
    - **Measurements.** Time per case (median of repetitions, after a
      warm-up that compiles the numba kernels), peak memory, throughput
      and efficiency with 1, 2, 4, … and all cores in a process pool as in
      `sweep`, and optional probes of the memory bandwidth (triad), the
      rate of dense products (on Apple silicon the matrix unit) and the
      cache.
    - **Fingerprint.** CPU model, cores per performance level, RAM,
      operating system, power state where it can be read (Low Power Mode),
      Python, numpy, scipy, the BLAS library, numba and the groundfield
      version.
    - **Correctness guard.** Every workload's result is compared with
      stored reference values to round-off (BLAS libraries differ by up to
      2e-12), so that a fast but wrong environment is flagged instead of
      ranked.
    - **Output and comparison.** One JSON file per run with a versioned
      schema; `compare` reads several of them and tabulates or plots every
      machine against a reference machine (time per case, throughput of a
      study, efficiency, memory per worker) and does not mix workload
      versions. The M1 Pro of 2026-11-28, measured again with these
      workloads, is the first reference.
    - **Platforms.** macOS, Linux and Windows without a new required
      dependency (`resource` for the peak memory on macOS and Linux,
      psutil on Windows).
    - **Tests and documentation.** A pytest of the quick tier on small
      sizes (schema, determinism, the guard), a notebook that compares
      result files, a how-to *Compare machines* and the reference results
      on the performance page.
    - **Starting point.** The harness of 2026-11-28 (macOS only, outside
      the repository; its matrix-unit and cache probes take about two
      minutes each) and the timing gates of
      `tests/test_kernel_performance.py`. The accuracy benchmarks B1–B13
      in `tests/benchmarks/` are a different thing and stay as they are.

## Planned after that

These steps follow the three that came with 2026.12.0, in this order and not tied to a
release. None has begun; so far there are only trials outside the package. The author has
agreed to step 2, which need not wait for step 1, but not yet to steps 1 and 3: step 1
changes existing results, and step 3 is the largest of the three.

### 1. Several currents along each straight wire (image family)

In `image`, the default engine, and in `image_2layer` every straight wire of an electrode
has one leakage current per unit length, the same over its whole length (user decisions Q30
and Q44), while the real current into the soil crowds to corners, tips and ends. Most
impedances are still right, but not those of stars, nor that of an electrode beside a wire
without a source, for example a pipe. Touch and step voltages next to corners, tips and
ends are not right either: in the grids of IEEE Std 80 the step voltage at a corner without
a rod comes out 16 … 29 % too low, which is the unsafe side
([known limitations](reference/known-limitations.md#current-ansatz-and-source-kernels)).

With several currents along each wire `image` could be used for nearly all of these, if the
pieces are short beside other electrodes too (*What is left* below). Until then take
`backend="mom"` for them. The step changes existing results and so needs a decision of the
author: the resistance of the 70 m grids of IEEE Std 80 falls by 0.4 … 0.6 %, that of a star
with eight arms by 9 %.

A trial cut every wire into seven pieces, each with a current of its own. From the middle
of the wire towards both ends, each piece is a third as long as the one before it. The
table gives the deviation from `mom` on the same segments.

| Case | Quantity | One current per wire | Seven per wire |
|---|---|---|---|
| grid B-1 of IEEE Std 80: 70 m × 70 m, no rods | step voltage from the corner outwards | −20 % | −0.3 % |
| the same grid | touch voltage above the corner | +34 % | +1.2 % |
| the same grid | touch voltage above the centre of a corner mesh | +18 % | +0.7 % |
| the same grid | touch voltage above the centre of a mesh in the middle of the grid | −20 % | +0.9 % |
| stars with 3, 4 and 8 arms of 10 m, 0.8 m deep in 100 Ω·m | resistance | +1.8, +3.5 and +10.2 % | +0.1, +0.1 and +0.4 % |
| ring of 3 m radius, 1 m from the near end of a strip of 50 m without a source, in 100 and in 30 over 1000 Ω·m ($h_1$ = 2 m) | resistance of the ring | +2.4 and +12 % | +0.1 and +0.3 % |
| the same ring, 1 m from the middle of the strip, which runs past it | resistance of the ring | +4.9 and +14 % | +2.1 and +3.2 % |
| strip of 50 m without a source that begins 1 m from a fed rod of 3 m and leads away from it, in 100 Ω·m | potential of the surface 1 m beyond the far end of the strip | −43 % | −1.2 % |

- **Values for the tests.** The six grids of IEEE Std 80-2013, Annex H, each with the
  results of two programs. With segments of 1 m, 33 of the 34 values of `mom` lie between
  the two or at most 2 % outside; the voltages of `image` are further off
  ([published networks](explanation/published-networks.md#ieee-std-80-2013-annex-h-six-grids)).
- **Independent check.** For grid B-1 a separately written program confirms the trial:
  against its own converged solution the step voltage at the corner is 19 % too low with one
  current per wire and 0.6 % too low with seven. The other cases were compared with `mom`
  only.
- **Fewer pieces.** In grid B-1 five pieces leave up to 4 %. Three are not enough: at the
  corner the step voltage stays 14 % too low and the touch voltage 20 % too high.
- **What is left.** The trial has short pieces only at the ends of a wire, but they are
  needed beside other electrodes too. Where the strip runs past the ring, the resistance of
  the ring stays 2.1 and 3.2 % too high. With a further cut at the point nearest to the ring,
  and seven pieces on either side of it, 0.3 and 0.6 % are left. Rings have no ends: between
  two joined rings 1 m apart, in 100 Ω·m, the touch voltage stays 8 … 21 % too low,
  depending on where the trial cuts them, and 1 % with the cuts at the nearest points. So
  the step needs a rule for the cuts and more currents than the trial. Inside five of the
  six grids of Annex H the touch voltage still reads 2 … 3 % too high, above the centre of
  the star with eight arms 9 % too low. With pieces that differ by a factor of two instead
  of three it is 3 % for the star, but then 2 … 3 % are left at the corner of grid B-1.
- **Cost.** A network of 80 houses with foundations of 2 × 2 meshes, the default of the
  generators (9 626 segments, one thread), takes about 17 s instead of 10 s, with `mom` 20 s
  and twice the memory; its impedance falls by 0.07 %. With 200 houses of one square of wire
  each (16 026 segments) it takes 98 … 114 s instead of 39 s, and 2.4 GB instead of 0.4 GB.
  Nearly all of the extra time goes into one dense product that grows with the number of
  currents. *The excitation product as a sparse sum* [below](#every-machine) removes it: in
  a test the 200 houses then took 28 … 33 s with seven currents. That item, a decision too,
  should therefore come first.
- **Not tried yet: bare conductors.** Each of their pieces carries one even current as well.
  Above a bare PEN conductor in pieces of 5 m that leaves a grid of 10 m × 10 m in
  100 Ω·m, the touch voltage 1 m outside the grid reads 13 % too low, and still 7 % with
  seven currents along each wire of the grid. With pieces of 1 m it is 5 % and 0.4 %.

### 2. A soil model from measurements

Today the layers of the soil have to be given; groundfield cannot derive them from
soundings. This step fits a layered soil to Wenner and Schlumberger sounding curves, and it
should also read them from `groundmeas`, the sister package for measurements. The
uncertainty of the soil model usually exceeds the error of the solvers. One uniform
resistivity in place of two layers, for example, misses the resistance of a grid by −28 and
+61 % in the two cases of IEEE Std 80-2013, Table E.1 (page 170).

Values for the tests:

- **IEEE Std 81-2012, Table 3 (page 18):** two calculated curves of 13 readings each, 300 over
  100 Ω·m and 100 over 300 Ω·m with a top layer of 6.1 m. A least-squares fit gives both
  soils back within 0.02 %. So far the tests only go from the soil to the readings.
- **IEEE Std 80-2013, Table H.2 (page 197):** the models that the graphical method of the
  standard and four programs derive from such readings. One program is far off: 84 over
  238 Ω·m with a top layer of 2.5 m instead of 100 over 300 Ω·m with 6.1 m.
- **Chang and Lee (2006), Table I:** soundings measured at three sites. The probes were
  2.4 m long at distances of 5 … 10 m, so the fit has to allow for their length.

Annex B of IEEE Std 81 (pages 50 to 52) describes a gradient method with all derivatives. The
open-source programs pyGIMLi (Apache-2.0) and SimPEG (MIT) evaluate soundings too and can
serve as a second reference.

### 3. Conductors in any layer of an `n`-layer soil

This step allows electrodes and bare conductors in every layer of a soil with three or more
layers, and it adds the potential of the surface there, and with it touch and step voltages.
Today `mom_sommerfeld` takes them in the top layer only. Above a thin second layer they must
not lie close to the second interface either, because the images in the deeper interfaces are
still point sources. The 3-D `fem` takes them in any layer, but for a grid of 20 m × 20 m it
needs a coarser mesh than its default, half a minute to two minutes and up to 2.5 GB. Neither
gives the potential of the surface in such soil
([known limitations](reference/known-limitations.md#soil-layers)).

Values for the tests:

- **Dawalibi et al. (1994), Tables 2 and 3:** 48 resistances of grids in soils of three and
  six layers, 40 of them below the top layer; Zou et al. (2015) print 28 values for the same
  grids. The 3-D `fem` meets the 40 within −0.3 … +0.6 %
  ([published networks](explanation/published-networks.md#electrodes-in-two-to-eight-layers)),
  a small separate program with a kernel for `n` layers all 48 within 1 %.
- **Mombello et al. (1996):** potential of the surface above the centre and above the wire of
  a ring, in ten soils of three and four layers. For these soils the paper prints potentials
  from finite elements only. They are up to 0.9 % off a separate calculation, probably
  because their zero of potential is only about 5 km away. The test therefore has to take
  the values of that calculation.

## Proposed in December 2026

The comparison of the solvers with other programs, standards and publications also led to
the proposals below. None of them is scheduled, and their order is no ranking. *A decision*
marks those that change the results of existing models. The items under
[Only if a study needs it](#only-if-a-study-needs-it) are no more than ideas.

### Solvers

- **A faster frequency sweep in `mom`.** With inductive conductors `mom` solves a dense
  complex system at every frequency. In a network of 30 houses with an inductive PEN
  conductor in 100 Ω·m (2 426 segments, 11 frequencies, one thread) these solves take 10 of
  22 s, over two layers about a fifth of the whole time; `image` needs 10.5 s in 100 Ω·m.
  One factorisation for all frequencies made these solves 17 times as fast in a trial with
  2026.11.0. It is no longer enough, because since 2026.12.0 the soil matrix changes with
  the frequency ([leakage part](explanation/earth-return.md#the-leakage-part-at-frequency)).
  Two ways are left, and both worked in a first check on this network. An iterative solver
  (GMRES), with the factorised matrix for direct current as its preconditioner, needs 6 … 18
  steps per frequency up to 1 kHz and about a fifth of the time of the direct solves, with
  the same result. Or neighbouring segments share a node in the change of the matrix, as
  they do today beyond 3 000 positions
  ([ADR-0017](adr/0017-soil-kernel-at-frequency.md)), so that each frequency needs only a
  small system (a decision): with 100 nodes the impedance at 1 kHz moves by up to 0.02 % in
  30 over 1000 Ω·m, where leaving the change out would move it by 12 … 26 %. *Peak memory of
  `mom`* [below](#every-machine) changes the same solve, so the two belong together.
- **A voltage drop along grids and long electrodes** (a decision, if it becomes the
  default). Every electrode is one equipotential body. The impedance of a grid of
  100 m × 100 m with 4 × 4 meshes in 100 Ω·m, fed at a corner, therefore comes out 7 % too
  low at 50 Hz and 20 % at 1 kHz with the resistivity of steel, and lower still with its
  permeability ([known limitations](reference/known-limitations.md#earth-return-and-conductors)).
  Today such a grid has to be built from bare conductors. Grids, strips and stars could get
  the longitudinal impedance of their wires, with a relative permeability for steel. Values
  for the tests: Zhang et al. (2015), Tables II, III, V and VI (pages 5118 to 5121), grids of
  100 … 500 m of steel, copper-clad steel and copper. In the steel grids that are fed at one
  corner, in 100 Ω·m, the voltage between this corner and the opposite one is 15 … 69 % of
  the potential of the fed corner. The paper does not state the frequency, and three of its
  values (the ratios 0.950 and 0.988, the touch voltage 569.3 V) do not fit the others.
- **A series resistance that counts without a cross section** (a decision). A conductor
  without a `cross_section` is an ideal bond, so its `lumped_series_resistance_ohm` has no
  effect; `InertConfigurationWarning` says so. If the resistance counted, models that set it
  today would give other results.
- **The default place of the potential probe** (a decision). `MeasurementProbeConfig` puts
  the probe at 60 m, `MeasurementInjectionConfig` the auxiliary electrode at 200 m, so the
  probe stands at 30 % of the distance instead of 62 %. The resistance of a small electrode
  then reads 0.23 Ω per 100 Ω·m too low; with the probe at 124 m it would read 0.0015 Ω per
  100 Ω·m too high
  ([measurement](explanation/sources-and-measurement.md#the-fall-of-potential-measurement)).
- **Bare conductors that rise to the surface at a flat angle.** `mom` and `mom_sommerfeld`
  refuse a bare conductor that ends at $z = 0$ if it is longer than about depth ×
  `Engine.segment_length` / wire radius. From a depth of 0.8 m, with the default segments of
  0.5 m and a wire radius of 5 mm, the limit is about 80 m. Today it helps to end the
  conductor one wire radius below the surface, or to take a longer `segment_length`, at most
  as long as the pieces of the conductor (`discretize_segment_length`). The solver could make
  the last segment longer by itself, up to the length of the last piece.
- **Long conductors side by side with the earth model `sommerfeld`.** Two cables 1 m apart
  take about 1 s per frequency if they are 1 km long and 4 s if they are 5 km long (one
  thread). At 1 km four fifths of the time goes into the spectral integrals of each cable
  with itself and of the two with each other. Conductors farther apart than half the length
  of the longer one take these integrals from a table. A table for close conductors as well,
  or a quicker quadrature, could save most of the time; neither has been tried.

### Comparison with measurements and other programs

- **A measured medium-voltage network.** Küchler (2024), Annex H (pages 183 to 186): a fault
  in a 20 kV cable network with a measured earth potential rise of 9.90, 1.71, 1.61 and
  0.42 V at 50, 150, 250 and 350 Hz. The model of the dissertation reads 11 … 18 % less, so
  a comparison can be expected to come within about 20 % of the measurement, not closer. So
  far the tests hold only the calculated networks of the dissertation
  ([published networks](explanation/published-networks.md#cables-near-a-fault)). The angle of
  the conductor current between nodes 2 and 3 at 350 Hz has to be 75°, not 115° as printed.
  Annex I (pages 187 to 193) holds a second measurement, 75 … 975 Hz.
- **Smaller published cases.** Cafaro et al. (2017), page 5215, in 100 Ω·m: a square ring of
  10 m × 10 m with 5.2 Ω and a rod of 1 m with 72.1 Ω (`mom` in a first run: 5.215 and
  73.3 Ω). Thapar et al. (1990), Table I (page 133): five groups of four rods, measured on a
  model in water; a first recalculation reads 10 … 19 % lower, and the reason is open. Kostic
  and Shirkoohi (1993), Table II (page 1085): four concrete foundations in two-layer soil,
  calculated there. In two other cases of that paper groundfield reads 5 % lower and 2 %
  higher.
- **Other programs as a second reference.** NGSolve (LGPL-2.1) for the 3-D `fem` and
  `Earthing_System` (GPL-3.0) for electrodes in three and four layers, each through a script
  outside the package. GetDP (GPL) and Elmer (GPL and LGPL) could check the 3-D `fem` in the
  same way. groundfield takes no dependency under these licences, so the repository would
  hold fixed values only. `Earthing_System` itself has not been run yet; the present
  comparison takes values from its tests.

### For `groundinsight`

These printed cases are about networks of lines and earthing systems, not about the field.
They could become tests of `groundinsight`, the sister package that calculates such
networks.

??? note "Eleven printed cases"

    | Source | Case | Printed result | Note |
    |---|---|---|---|
    | IEC 60909-3:2009, Annex B (pages 32 to 41 of DIN EN 60909-3:2010-08) | 132 kV line with an earth wire, earth fault in the station, at a distant tower and at the tenth tower | earth potential rise of 0.972 kV in the station, 1.912 kV at the distant tower and 5.571 kV at the tenth | Eq. (1), page 8, prints "=" in place of "+" |
    | Oeding and Oswald (2016), pages 801 to 804 | 220 kV network with three stations, faults at the towers near one of them | earth potential rise of up to 8.8 kV at a tower and 4.7 kV in the station | Table 16.5 prints 0.98 kV for station A with the fault in B; its data give 1.40 kV |
    | Oeding and Oswald (2016), Table 9.7 (page 292) | overhead lines of 110 … 380 kV with one and two circuits | zero-sequence impedances in Ω/km | the values with the steel earth wire St 50 follow only with its direct-current resistance, 3.0 Ω/km; the footnote gives 4.5 Ω/km |
    | Oeding and Oswald (2016), pages 814 and 815 | three single-core cables of 110 kV, earth fault fed from one side | 12.63 kA in the sheaths, 2.83 kA in the earth | – |
    | IEEE Std 80-2013, Table H.11 (page 206) | current split of a distribution substation | split factor 0.50 and 0.49 from two programs | the reactive power of the load is cut off in print |
    | IEEE Std 80-2013, Table H.12 (page 208) | current split of a transmission substation with four overhead lines | split factor 0.33 and 0.34 from two programs | the table does not say whether these two values are for a fault on the 230 kV or on the 115 kV side; the total current fits the 230 kV side |
    | Campoccia et al. (2008), pages 1767 and 1768 | cable sheath that joins 20 substations, each earthed with 5 or with 20 Ω | input impedance of 1.420 and 2.657 Ω | soil and frequency are not printed; 100 Ω·m and 50 Hz give these values |
    | Geis-Schroer et al. (2021), pages 24 to 27 | German low-voltage network (TN-C-S) with 19 nodes, base case | 81 A in the PEN conductor behind the busbar, 10 A through the earthing of the transformer | Tables 9 and 10 differ in the order of phases b and c; a recalculation agrees with Table 10 |
    | Lindinger (2012), Table 4-16 (page 134) | PEN conductor with ten earth electrodes in the potential funnel of a station at 1000 V | potential of the PEN conductor at each electrode, 794 V at the last | a recalculation gives 963 V at the first electrode, 953 V is printed; the other values agree within 1 V |
    | Wang et al. (2022), pages 2534 and 2535 | earthing grid of a substation: alone, with earth wires, and the whole system | 0.873 Ω, 0.690 + j0.034 Ω and 0.396 + j0.087 Ω | the radius of the conductors is missing, and the rods are only drawn |
    | Horton et al. (2011), page 4 | line with three phases and a neutral conductor, 60 Hz, 100 Ω·m | self and mutual impedances after Carson in Ω per mile | a recalculation agrees within 0.0003 Ω per mile |

### Only if a study needs it

- **`fem` with elements of higher order.** NGSolve with such elements handled layer contrasts
  of up to 1000 and took about half the memory, but was no faster. The 3-D `fem` is tested up
  to about 300 and does not converge at 1000; the other way to raise this limit is *A 3-D
  `fem` preconditioner for high layer contrast* [below](#left-open-by-2026110).
- **Import of electrodes from DXF drawings.** Today their coordinates have to be given in
  Python.
- **A vertical boundary between two soils.** Today all layers are horizontal.
- **A compressed matrix (H-matrix) for `mom`.** In a trial in uniform soil it was solved
  faster than the full matrix from about 3 000 segments on, not counting the time to compute
  its entries. It would serve what is left of *Scaling the integral solvers* in the
  [status table](#status-of-the-roadmap-items-carried-in-the-changelog).

### Upkeep

- **A pillow release without the security flaw CVE-2026-137940.** pillow is the image library
  that matplotlib needs. Its latest version in December 2026, 13.0.0, has the flaw;
  groundfield does not use the module concerned (`ImageMath`). The supply-chain check, which
  blocks nothing, stays red until a fixed version is out and `poetry.lock` is updated.
- **IEC 60479-1:2018.** `postprocess.safety` cites this edition, as EN 50522 does. The numbers
  in the module were compared with EN 50522 and with the edition of 2005; the comparison with
  the text of 2018 is still to be done.
- **Presets of the effective resistivity** (a decision). The presets of
  `effective_resistivity` come from networks calculated with groundfield 0.14.0. Release
  2026.11.0 changed such networks by up to 13.6 % in the input impedance, and 2026.12.0
  changed those with inductive conductors again. The presets should be derived anew once the
  networks have been calculated again
  ([known limitations](reference/known-limitations.md#soil-layers)).

??? note "Sources"

    Sources that are listed under
    [Published earthing networks](explanation/published-networks.md#literature) are not
    repeated here.

    - Cafaro, G., Colella, P., Montegiglio, P., Pons, E., Tommasini, R., Torelli, F., &
      Valtorta, G. (2017). Ground resistance of buried metallic parts in urban areas: an
      extensive measurement campaign. *IEEE Transactions on Industry Applications* 53(6),
      5209–5216.
    - Campoccia, A., Mineo, L., & Zizzo, G. (2008). A method to evaluate voltages to earth
      during an earth fault in an HV network in a system of interconnected earth electrodes of
      MV/LV substations. *IEEE Transactions on Power Delivery* 23(4), 1763–1772.
    - Chang, C.-N., & Lee, C.-H. (2006). Computation of ground resistances and assessment of
      ground grid safety at 161/23.9-kV indoor-type substation. *IEEE Transactions on Power
      Delivery* 21(3), 1250–1260.
    - Geis-Schroer, J., Hubschneider, S., Held, L., Gielnik, F., Armbruster, M., Suriyah, M., &
      Leibfried, T. (2021). Modeling of German low voltage cables with ground return path.
      *Energies* 14(5), 1265.
    - Horton, R., Sunderman, W. G., Arritt, R. F., & Dugan, R. C. (2011). Effect of line
      modeling methods on neutral-to-earth voltage analysis of multi-grounded distribution
      feeders. *IEEE/PES Power Systems Conference and Exposition*.
    - Kostic, M. B., & Shirkoohi, G. H. (1993). Numerical analysis of a class of foundation
      grounding systems surrounded by two-layer soil. *IEEE Transactions on Power Delivery*
      8(3), 1080–1087.
    - Lindinger, M. J. (2012). *Nachweis globaler Erdungssysteme durch Messung und Berechnung
      von verteilten Erdungsanlagen*. Dissertation, TU Graz.
    - Thapar, B., Ferrer, O., & Blank, D. A. (1990). Ground resistance of concrete foundations
      in substation yards. *IEEE Transactions on Power Delivery* 5(1), 130–136.
    - Wang, X., Yong, J., & Xu, W. (2022). An online method for monitoring substation grounding
      grid impedances — Part II: verifications and applications. *IEEE Transactions on Power
      Delivery* 37(4), 2533–2542.
    - Zhang, B., He, J., & Jiang, Y. (2015). Safety performance of large grounding grid with
      fault current injected from multiple grounding points. *IEEE Transactions on Industry
      Applications* 51(6), 5116–5122.

## Left open by 2026.11.0

The work of release 2026.11.0 left these items open on purpose. Where an item
limits a result, the reference documentation states the limit.

- **A current that varies along each wire in the image family** is now
  [step 1](#1-several-currents-along-each-straight-wire-image-family) of the
  planned work.
- **Group rule for wide groups.** A group of about 180° is served by one main to its
  far-end building; a street-row rule or a minimum of two groups for buildings
  around the substation would serve it better (a decision).
- **One cabinet around the substation.** Ten houses in a row through the substation get
  their only cabinet at one end; the other half is fed from the substation.
- **A cabinet that cannot keep its clearance** raises; moving it on along the ray past
  the blocking site would always place it (dense random layouts only so far).
- **A continuous cabinet rule** (user decision D7: not in 2026.11). The 20 m threshold
  between the centroid ray and the far-end ray is a step: a group that crosses it moves its
  cabinet by up to the width of the group (141.8 m in the 50-house grid for a 0.2 m change
  of the house spacing, X at 1 kHz about −20 %). A rule that moves the cabinet continuously
  with the group's geometry would remove the step; the plan's `cabinet_rule` /
  `centroid_ray_gap_m` show meanwhile where a study crosses it.
- **A faster far-image kernel.** The compiled far-image term is not
  vectorised by numba on arm64 (nor is the series kernel); a hand-vectorised
  or fused point + quadrupole kernel would cut the +60 … +90 % of two-layer
  line solves.
- **Cost of `carson_series` on large networks.** The Sommerfeld fallback of
  the oblique pairs takes 72 % of a 100-house sweep and the Python loop of
  the Carson pair plan 15 % of a 40-house sweep. Compiled Carson integrals
  were measured and not built (5 … 13 % of an inductive sweep after
  memoisation, below the 20 % threshold; 10.63).
- **Spacing of service drops in a trench.** The drops of one tap and
  direction lie side by side at the touching distance (user decision D9); a
  spacing parameter of the generator would cover wider trenches (5 cm moves
  the 5-house radial network's X at 1 kHz by −12.5 / −14.6 %,
  `carson_series` / `sommerfeld`).
- **Galerkin near image pairs of long pieces.** A long piece below a thin top
  layer is within 7.5 segment lengths of the image of every short segment
  (1.15 M pairs, 5 times the solve before wave 3); integrating them with the
  shorter segment as observer and mirroring the result (the corrections are
  symmetric) would remove it. Since audit W3R2A-01 the point form keeps them
  too: 16 house grids with eight 9.4 m pieces below a 0.5 m top layer solve
  in 1.44 s instead of 0.39 s with `image_far_field="point"`, 4.5 times the
  solve before wave 3.
- **Far term per image family** (audit W3A-01, proposal 2). Thin top layers
  and high contrasts put hundreds of images within reach (3.6 … 4.5 times the
  solve before wave 3 with the default far-image form).
- **The soil-surface image at the transverse distance.** Image pairs use the
  transverse distance since audit W3A-02; the soil-surface image keeps the
  reduced kernel so that homogeneous worlds stay as they are in 2026.11
  (applied to it, homogeneous house grids would move by +3.9e-7 at 0.8 m,
  +8.8e-7 at 0.5 m and +1.7e-5 at 0.1 m).
- **A finer 3-D `fem` for groups.** The 3-D model refuses the house mesh at
  its defaults (`max_nodes_3d`) and the solve adds about 2.9 GB per million
  nodes; a
  third level with the observed order of convergence (instead of the assumed
  second order) would tighten its 2e-3, and per-feature grading or a
  matrix-free multigrid would reach foundations and groups at the defaults.
- **Ties of the star topology under placement jitter.** The cabinet
  placement and the contact rule of the star topology have ties that a
  jitter of 1e-7 … 1e-6 m flips (the 10-house star: −0.24 % and −11.8 % X at
  1 kHz); making them robust, or documenting the realisations as discrete,
  would serve Monte Carlo studies.
- **The point form at the interface.** A wire on the interface differs by
  up to 3e-4 between the series and the cross-layer path with
  `image_far_field="point"`, because the far terms are split differently
  (the default: 1.3e-6); a consistent split was not attempted.
- **Reciprocity of cross-layer worlds.** `solve_mutual_matrix(symmetrize=False)`
  shows an asymmetry of 2.3e-8 on a cross-layer world (a strip below h₁, a
  rod through it, a grid above), in both far-image forms.
- **A 3-D `fem` preconditioner for high layer contrast.** The multigrid of
  the stiffness stalls above a contrast of about 300 (the coupling diagonal
  does not help, stream fw4fem3d); such worlds are refused.
- **A source radius per wire in the 3-D `fem`.** One source radius serves
  the whole world, so the closest pair of wires that run beside each other
  refines the whole mesh (nodes grow as $1/R$): one PEN 5 cm beside a strip
  triples the station's nodes (audits W4R2B-03, W4R2A-01). A per-wire radius
  needs a per-wire disc quadrature, energy radius and mesh size. `diagnose()`
  does not report such wires yet; the solve refuses the closest ones before
  meshing.
- **The transfer estimate in the axisymmetric `fem`.**
  `fem_error_estimate_transfer` exists in the 3-D model only; the same
  estimate would give both models one metadata schema.
- **The reach of the interface warning beyond rings.** The reach of
  `InterfaceContactWarning` for horizontal wires is measured on rings with
  $r_0/a \ge 18$ against the solid torus (audit W4R2A-04); straight wires
  against a solid reference and thicker wires on smaller rings are not
  covered. The conductive nodes come from the thin wire at one segment
  length; converged in it, the measured distances lie 0.004 … 0.17 a inside
  the table (the documented rule on converged values would add 0.1 a at
  contrasts 5.5 … 100).
- **Converged Q40 junction numbers.** A third level of the prism faces (more
  than 3 million nodes) would settle the sign of the junction effect, today a
  few cm of wire at most (audit W4B-05).
- **A proximity correction for horizontal wires next to an interface** in
  the image family: the exact 2-D equipotential-cylinder correction
  (`tests/benchmarks/references.wire_proximity_correction`) brings the thin
  ring to 5e-4 of the torus down to 1.1 radii (a decision; today the solve
  warns, audit W4A-07).

## Performance work from the hardware benchmark (2026-11-28)

A benchmark of release 2026.11.0 measured which hardware resource limits a
solve and a parameter study. It ran on one machine, an Apple M1 Pro (six
performance cores in two clusters of three with 12 MiB of L2 per cluster,
two efficiency cores, 32 GB, numpy and scipy on Accelerate), with the
workloads in the table below. In short:

- **A single case is bound by the speed of one core.** 86 … 97 % of its time
  is kernel assembly, the two-layer image series or the Sommerfeld tables,
  at 2.5 … 4.8 instructions per cycle. Capping the clock (Low Power Mode)
  slows every workload like a pure compute loop (1.25 … 1.29 × against
  1.29 … 1.30 ×); BLAS threads give 1.00 … 1.10 × (`mom` 1.44 ×).
- **Parallel cases lose to what the cores share.** With six workers on the
  six performance cores the efficiency is 0.74 … 0.92 (0.86 or better up
  to four workers). The loss comes from the L2 of a cluster, from the
  matrix coprocessor of a cluster, which Accelerate uses for dense
  products, and from DRAM bandwidth; their shares were not separated.
- **Every case moves 15 … 25 GB/s per worker** beyond the L2 at the speed of
  this machine (an upper bound), the 200-house network in row blocks
  63 GB/s. That is a property of the implementation, not of the physics,
  and it decides how far a study scales on a machine with many cores.
- **Results do not depend on any of this.** They were bit-identical across
  1 … 8 workers, 1 … 8 BLAS threads, numba on and off and block sizes of
  1 … 64 MiB (row blocks against the kept matrix within 2.1e-15); OpenBLAS
  instead of Accelerate moved them by at most 2e-12.

A machine without a matrix unit (x86) was not measured. Apart from the
benchmark of the first section, none of the items below is scheduled;
within each part they are ordered by expected value for the effort, and
times are of one process unless stated.

| Workload | Segments | One process |
|---|---:|---:|
| TN network, 80 houses, homogeneous 100 Ω·m, 50 Hz | 9 683 | 2.49 s |
| the same, 200 houses (row blocks) | 24 101 | 41.5 s |
| TN network, 30 houses, 1000 / 30 Ω·m, $h_1$ = 5 m, 11 frequencies, 277 series terms | 3 677 | 8.67 s |
| the same, 80 houses (row blocks) | 9 683 | 63.3 s |
| TN network, 80 houses, 500 / 100 Ω·m, station rods through $h_1$ (row blocks) | 9 711 | 14.6 s |
| TN network, 80 houses, Neumann PEN (148 inductive conductors), tabulated Sommerfeld, 4 frequencies | 4 846 | 11.6 s |
| `mom`, 100 house grids | 12 000 | 10.3 s, 5.7 GB |
| 3-D `fem`, AP1 station, 1000 / 30 Ω·m, $h_1$ = 5 m | — | 202 s, 3.3 … 4.0 GB |
| AP1 stations: real layouts of 30 … 495 buildings, 20 / 40 % penetration, two soils, 11 frequencies | — | 4.1 … 51.5 s |

??? note "How it was measured"

    Default engine settings (line kernel; `mom` had only the point kernel
    then, so the share of its LU, 70 % below, is
    [smaller today](explanation/performance.md#the-line-kernel-in-mom)),
    seed 0, the public API; the stations ran the AP1 catalogue
    pipeline unchanged. The time split comes
    from two profilers (sampling and call timers) and from native sampling;
    the dense-BLAS share also from exchanging Accelerate for OpenBLAS of
    the same numpy and scipy versions (both within 10 points). Scaling was
    measured with identical cases and with a heavy-tailed mix of 19 jobs,
    contention with co-runner processes that load only the cores, the L2
    (working sets of 1 … 4 MiB), DRAM (768 MiB) or the matrix unit, and the
    memory traffic per case with three triad probes calibrated against
    consumers of known traffic (within ±12 %). The probes also evict a
    case from the shared L2, so the traffic is an upper bound.

### Every machine

- **Image depths inside the series kernel.** `series_rows` (numba) reads the
  depth array of all images once per observer row: four images per series
  term, so 1 108 rows of $N$ values for 277 terms, 33 MB for the 30-house
  two-layer network and 86 MB for 80 houses, while a row needs only three
  vectors of length $N$. By the loop structure that is about 120 GB per
  solve of the 30-house network, three quarters of the 162 GB measured for
  it (19 GB/s per worker). An image depth is `offset + sign · z` of its
  source depth, so the kernel can form it in the loop with the same two
  operations (the fast-math flags do not allow contraction, so the matrix
  stays bit-identical), or work on tiles of sources. One process gains
  little, because the case is compute-bound (1.13 × under DRAM co-runners,
  1.05 × under compute co-runners), but the traffic of a two-layer worker
  would fall to about a quarter (an estimate), and that traffic is what
  limits a study on many cores.
- **The excitation product as a sparse sum.** The multi-port step of the
  image family (`_multiport_matrix`, which `solve_mutual_matrix` runs as
  well) multiplies the reaction matrix with the excitation matrix $E$, one
  column per owner and at most one non-zero per row, as a dense product:
  $2N^2 N_\text{own}$ floating-point operations where a sum over the
  segments of each owner needs $N^2$ ($N_\text{own}$ = 489 owners for 80
  houses, 1 215 for 200). It is the dense-BLAS share that the profilers
  charged to the kernels: 16 … 19 % of the homogeneous 80-house network,
  about 10 % of the AP1 stations (not split by call there) and 71 … 77 % of
  the 200-house network, where each row block of 16 rows multiplies all of
  $E$ (24 101 × 1 215, 234 MB) at 47 GFLOP/s against 294 for a square
  product; that case moves 63 GB/s, 2.5 … 4 times the others. On cores
  instead of a matrix unit the product costs more (OpenBLAS: the 80-house
  network 4.07 s instead of 2.45 s). A segmented sum over the owner
  columns of each kernel block, right after the block is built, removes
  the product and its traffic. The sums run in another order than in BLAS,
  so results move by round-off (about 1e-15, as the series accumulation of
  10.58 did): a decision. Expected, an estimate: the BLAS share in one
  process (the 200-house network from 41 s to 10 … 12 s), more in parallel
  runs. [Step 1](#1-several-currents-along-each-straight-wire-image-family) of the
  planned work multiplies the number of owners and needs this item first.
- **A notice when the compiled kernels are missing.** Without numba (extra
  `fast`) the 30-house two-layer network took 3.77 × as long, an AP1
  station 2.69 ×, the 80-house network with rods through $h_1$ 2.16 ×, the
  homogeneous 80-house network 1.58 × and the inductive one 1.02 ×.
  Nothing tells the user, and a study environment without numba turned up
  during the benchmark. A once-per-process notice, or an info finding of
  `gf.diagnose`, when a workload above `NUMBA_MIN_WORK` runs on the numpy
  path, and the state in the result metadata, would close that.
- **Longest jobs first in `sweep`.** `sweep(n_jobs=k)` hands the
  combinations to the pool in grid order. In a heavy-tailed mix of 19 jobs
  (the longest 41 s, the others 2.5 … 30 s), starting the longest first
  took 11 … 22 % less wall time than starting the cheapest first, on 2 … 8
  workers; from four workers on the longest job sets the wall time. A
  `cost` argument (`cost(**combination) -> float`, for example buildings ×
  penetration) that submits the combinations in descending cost and
  returns the rows in grid order would do it; the cells are independent,
  so no result changes.
- **A compiled point kernel.** `_half_space_block` forms the direct and the
  surface-image term of a row block in about 20 numpy passes over three
  `(b, N)` arrays, 12 MiB per worker at the default block of 4 MiB, more
  than a performance core's share of its cluster's L2. In the homogeneous
  80-house network numpy ufuncs take 34 % of the solve (the numba kernels
  34 %, dense BLAS 16 … 19 %), and with six workers in row blocks this part
  slows 1.3 … 1.5 ×. One compiled pass with the same IEEE operations in the
  same order, as the series and far-field kernels already do, keeps the
  matrix bit-identical and the working set at a few vectors of length $N$;
  together with *A faster far-image kernel* above it can become one point
  and quadrupole kernel.
- **Traffic of the tabulated Sommerfeld assembly.** The inductive 80-house
  network spends 76 % of its solve in the Sommerfeld tables; by native
  frames the solve is 63 % numpy ufuncs and 26 % libm. It moves 25 GB/s per
  worker, the most of all workloads, and is the most cache-sensitive one:
  co-runners that stay in the L2 cause 66 … 78 % of its slowdown, and six
  workers run at 1.33 × the time of one. A compiled evaluation of the node
  geometry and the spline per block, or row chunks that fit a core's share
  of the L2, would lower both. The threshold of 20 % for compiled
  earth-return integrals (*Cost of `carson_series` on large networks*
  above) is far exceeded here.
- **Row blocks of 16 MiB.** Beyond the matrix budget, above 11 585 segments
  in homogeneous soil and 8 192 on the two-layer series path (which the
  two-layer 80-house networks cross), the kernels work in blocks of
  `BLOCK_BYTES` = 4 MiB. Blocks of 16 MiB took 6 … 15 % less time in one
  process and cut the contention of six workers from 1.88 to 1.40 (the
  homogeneous 80-house network, row blocks forced) and from 1.26 to 1.13
  (80 houses, rods through $h_1$), for 100 … 120 MiB more per process;
  64 MiB gained nothing more, and the impedances stayed bit-identical.
  Most of the effect is the narrow product of the excitation item (its
  contention 4.40 / 3.12 / 1.99 at 1 / 4 / 16 MiB), so the block size
  should be measured again after that item; until then the larger block is
  a one-line change.
- **Phase times and the environment in the metadata.** A result records
  its total `solve_time_s`; profilers charge a `@` product to the function
  that calls it, so it took native sampling and a BLAS swap to find that
  10 … 19 % of a solve is a dense product. Times per phase (kernel
  assembly, series, products, network solve, post-processing) in
  `result.metadata`, and in the provenance, which has the Python, numpy
  and scipy versions and the platform, also the BLAS library, the numba
  version (or none) and the CPU, would make the timings of catalogue runs
  comparable across machines and releases.
- **Peak memory of `mom`.** `mom` peaks at 39 bytes · $N^2$ (5.7 GB at
  12 000 segments, about 16 GB at the default limit of 20 000), against
  8 bytes · $N^2$ for one real matrix: the reaction matrix, its copy on the
  active segments, the augmented system and the copy that
  `numpy.linalg.solve` factorises exist at the same time (one more with
  concrete shells). Building the augmented system directly and factorising
  it in place (`scipy.linalg.lu_factor(..., overwrite_a=True)`) would leave
  two matrices, about 16 bytes · $N^2$ (an estimate). The LU is 70 % of the
  12 000-segment solve.
- **A memory estimate per solve.** `expected_segments` predicts $N$ but not
  the memory. The measured rules, the image family at most about 1.1 GB per
  process because of the 1 GiB matrix budget, `mom` 0.2 GB + 39 bytes ·
  $N^2$ (about twice as much with inductive conductors, see the
  [memory model](explanation/performance.md#memory-model)) and the 3-D
  `fem` 3.3 … 4 GB for the AP1 station (about 2.9 GB per million nodes),
  could become a peak-memory estimate in `expected_segments` and
  `diagnose`, and `sweep(n_jobs=-1)` could cap the workers by the free
  memory instead of running into swap.

### Apple silicon

These items concern Macs with Apple silicon, the platform of the benchmark.

- **The matrix coprocessor is shared per cluster.** Accelerate runs dense
  products on the matrix coprocessor of the cluster, not on the core: one
  process reached 330 GFLOP/s in float64 (about seven times the NEON peak
  of a core), two 662, three to six saturated at 720 … 740, which is one
  unit per performance cluster of the M1 Pro. Every workload uses it, and
  co-runners that keep it busy slowed a case 1.31 … 2.80 × (upper bounds).
  On a Mac the sparse excitation sum therefore also removes a cost that
  grows with the workers per cluster; until then larger row blocks matter
  more than elsewhere (the narrow product runs at 47 instead of
  294 GFLOP/s). BLAS threads are no lever: the unit is used at any thread
  setting.
- **NEON vectorisation of the compiled kernels.** The item *A faster
  far-image kernel* above records that numba does not vectorise the
  far-image term and the series kernel on arm64. With numba installed
  these kernels take 97 % of the 30-house two-layer network and 49 … 58 %
  of the AP1 stations. NEON has two float64 lanes with exact vector square
  root and division, so vectorised loops keep the results bit-identical
  and could at best halve the time of these loops (an estimate); numba's
  assembly output (`inspect_asm`) shows which loops vectorise. As one case
  on a Mac is bound by the speed of one core, this is the largest
  single-case lever there.
- **Accelerate rather than OpenBLAS.** The current arm64 wheels of numpy and
  scipy for recent macOS use Accelerate; wheels built for macOS 11 / 12,
  and conda environments, may bring OpenBLAS, with which the AP1 stations
  took 1.48 … 1.54 × and the homogeneous 80-house network 1.66 × as long
  (results within 2e-12). The
  [installation page](getting-started/installation.md) could say so, and
  the provenance should record the BLAS (item above).
  `threadpoolctl.threadpool_info()` returns an empty list for Accelerate,
  so the worker initialiser of `sweep` pins nothing there;
  `VECLIB_MAXIMUM_THREADS=1`, which `sweep` sets as well, does (CPU time
  over wall time 1.00 per worker), and Accelerate gave bit-identical
  results at 1 … 8 threads. The docstring of `sweep` names only
  `OPENBLAS_NUM_THREADS`.
- **`mom` on Accelerate.** The dense LU, 70 % of the 12 000-segment solve,
  ran on about 1.5 cores at any thread setting from two to eight (1.44 ×).
  Whether OpenBLAS with more threads is faster for large $N$ on Apple
  silicon was not measured; the peak memory of `mom` (above) matters more
  on a machine whose RAM cannot be extended.
- **RAM is fixed at purchase.** The unified memory of a Mac cannot be
  extended, and it sets how many workers a study can run. With 6 GB for the
  system, 48 GB hold 16 workers of the largest AP1 stations (about 2.5 GB
  each, extrapolated) or 10 parallel 3-D `fem` solves (4 GB each; four ran
  at 1.22 × the time of one), which can be fewer than the machine's cores.
  The memory items above and the memory of the 3-D `fem` (*A finer 3-D
  `fem` for groups*) raise that number; a study that swaps does so without
  a warning.
- **Efficiency cores and `n_jobs=-1`.** `n_jobs=-1` takes `os.cpu_count()`,
  which on a Mac (no SMT) counts every core of every level. On the M1 Pro,
  8 workers instead of 6 gave 2 … 12 % more throughput on identical cases
  and 0 … 4 % on the mix, but every solve ran 1.4 … 1.65 × slower, which
  lengthens the tail of a study. Counting only the cores of the fast levels
  (`sysctl hw.perflevel0.physicalcpu` gives the fastest) or documenting the
  trade-off is a decision; on chips whose second level is fast as well all
  cores count. SMT siblings on x86 were not measured.
- **Low Power Mode, Spotlight and synced folders.** Two macOS matters belong
  in the how-to for large studies: Low Power Mode slowed every workload
  1.25 … 1.29 ×, and while the benchmark wrote its results into a folder
  that Spotlight indexes and a sync client watches, indexing kept about one
  core busy at times. A study should write its shards to a scratch folder
  that is neither indexed nor synced and copy them at the end.
- **No GPU path.** Apple GPUs have no float64 arithmetic, and the kernels
  and solves need it (results are checked to round-off), so Metal or MLX is
  not a path. The float64 accelerator of a Mac is the matrix coprocessor,
  which the dense products already use through Accelerate.

### Documentation and tooling

- **A built-in benchmark to compare machines** is scheduled for the next
  release; the plan is in the [first section](#scheduled-for-the-next-release).
- **Timings on dedicated hardware.** The timings of the
  [performance page](explanation/performance.md) were measured on a shared
  machine with two cores under load, where wall-clock times vary with the
  load (the page says so). Measured again with the built-in benchmark on a
  machine without other load, and with a section on hardware, the page
  would answer what a study needs: per-core speed sets every single case
  and the tail of a study; one worker per performance core; per worker
  1.2 GB for the image family, 2.5 GB for the largest AP1 stations,
  0.2 GB + 39 bytes · $N^2$ for `mom` and 4 GB for the 3-D `fem`, plus
  6 GB for the system; 15 … 25 GB/s of memory traffic per worker at M1
  speed; BLAS threads and GPUs are no lever.
- **numba first.** *What to change first* on the performance page lists
  numba fourth; for two-layer studies it is the largest software lever
  measured (2.2 … 3.8 ×, 2.7 × on an AP1 station).
- **The size notice and the memory sentence.** `SOFT_LIMIT` (5 000) is
  documented as the size where solves take minutes rather than seconds on a
  typical laptop. The benchmark solved 9 683 segments in 2.5 s
  (homogeneous), 24 101 in 41 s (beyond the default hard limit), 3 677
  two-layer segments with 277 series terms in 8.7 s and 9 683 of them in
  63 s, and 12 000 with `mom` in 10 s: the cost depends on the backend and
  the series length more than on $N$, and the notice and its docstring
  could say so. The
  [how-to for large studies](how-to/speed-up-large-studies.md) says that
  40 000 segments need 12 GiB for the matrix alone; the image family keeps
  no matrix beyond 1 GiB (about 1 GB in all at 24 101 segments), and `mom`
  would need about 58 GiB there (39 bytes · $N^2$).

## Status of the roadmap items carried in the changelog

| Item (verbatim list below) | Status after 2026.11.0 |
|---|---|
| Vectorise the ADR-0007 cross-layer Sommerfeld path | done in 2026.11.0: the spectral amplitudes in closed form (1.6 … 2.0 × at the AP1 station, round-off); the path was grouped by depth since 2026-07-08, the remaining cost is the `J0` contraction |
| Exact buried two-layer inductive kernel for `n ≥ 3` layers | done in 2026.11.0: the Sommerfeld kernel uses generalised reflection coefficients for any number of layers and any layer; a buried source no longer falls back to the single air image (10.35) |
| FEM support for distributed conductors | done in 2026.11.0: isolated chains in both `fem` models, galvanic ones in the 3-D model (every leaking piece a port) |
| Full-3-D FEM backend | done in 2026.11.0: the 3-D model of `fem` (scikit-fem + pyamg as the optional `fem3d` extra; no separate backend; user decisions Q37, D6) |
| Scaling the integral solvers to ~10 000 segments | partly: the image-family kernels need memory linear in the segment count, the cross-layer path included (10.56); the dense LU solve remains. Measured on 2026-11-28: the image family solves 24 101 segments in 41 s within about 1 GB, `mom` needs 39 bytes · $N^2$ ([hardware benchmark](#performance-work-from-the-hardware-benchmark-2026-11-28)) |
| `ParameterSweep` API | partly: `sweep(..., n_jobs=...)` runs the sweep in a process pool (10.64); job order and worker count are open ([hardware benchmark](#performance-work-from-the-hardware-benchmark-2026-11-28)) |
| TN-Ortsnetz topology generator | implemented in 0.7.0; service drops keep the shortest connection (user decision Q42), cabinets per building group (user decisions Q22, Q35) |
| Penetration depth for multilayer soil | done in 2026.11.0: `penetration_depth` (complex depth and equivalent resistivity of any layered soil) |
| Export of `BusType` and `BranchType` into groundinsight databases | `BusType`: `save_bustype_to_db`; `BranchType` open |
| Import of measurement geometries from groundmeas | open; [step 2](#2-a-soil-model-from-measurements) of the planned work reads soundings from it, not geometries |
| Reference-case library for AP1 | open |
| Notebook suite | the tutorials T01–T10 cover the main workflows (2026.11.0) |

## Roadmap as carried in the changelog up to 0.15.0

The list below is the *Roadmap* section of `CHANGELOG.md` as it stood before
2026.11.0, moved verbatim (reST roles rendered as code). Its references to the
`[Unreleased]` block and its statements on the code are of that time; the table
above has the status. The fallback of a buried source in `n ≥ 3` layers to the
single air image, for example, is gone since 2026.11.0.

<!-- verbatim roadmap: begin -->

Backlog of feature ideas that are not yet scheduled. Updated as
work package 1 progresses.

### Performance

- **Vectorise the ADR-0007 cross-layer Sommerfeld path.** After caching the
  Gauss–Legendre nodes (see `[Unreleased]`), the remaining cost of the
  cross-layer fallback is the genuine $O(N^2)$ per-segment-pair work in
  `coupling/layered_green.py::two_layer_layered_correction_real_space` /
  `_spectral_amplitudes`: many small `np.linalg.solve` calls (one
  spectral-amplitude system per pair) plus per-pair quadrature. Batching the
  per-pair spectral solves into a single vectorised `np.linalg.solve` over the
  pair axis, and evaluating the Bessel/exponential kernels on the shared
  quadrature grid in one array op, should give another ~2–5×. Motivation: AP1
  catalogues two-layer soils with a thin upper layer (`h_1 = 5 m`) where a deep
  station rod can cross the interface — currently the dominant per-station cost
  even after the leggauss cache (~155 s vs ~3 s within-layer at 5 %
  penetration). Cost scales $O(N^2)$ in segment count, so larger /
  higher-penetration geometries benefit most.

### Core functionality

- **Exact buried two-layer inductive kernel → `n ≥ 3` layers.** The 0.13.0
  fix (`coupling/sommerfeld_inductance.py::_two_layer_reflected_weight`)
  solves the exact boundary-value problem for a conductor buried in the
  upper layer of a **two-layer** earth, validated against Tsiamitros (2005)
  Eq. (8) across 50 Hz – 1 MHz. For **`n ≥ 3`** layers a *buried* source
  still falls back to the approximate single-air-image correction (the
  surface reflection cascade `reflection_coefficient_layered` is already
  exact for any `n`); a general `n`-layer buried spectral kernel would
  extend the exact inductive earth-return to arbitrary multilayer soils.
  The `n ≥ 3` buried path is currently pinned only by the homogeneous and
  bounding checks — there is no exact multilayer reference for it yet.
  Galvanic multilayer solves are unaffected (they use `layered_green`).
- **FEM support for distributed conductors.** The current FEM
  backend falls back to a lumped branch and logs a warning when
  it sees a distributed conductor — the equivalent-hemisphere
  reduction does not resolve the midpoint pseudo-electrodes. A
  full-3-D FEM (deferred below) would lift this restriction.
- Full-3-D FEM backend (via `scikit-fem` or comparable) replacing
  the equivalent-hemisphere reduction in the current `fem` engine.
  **Deferred** — explicitly *not* on the AP1 roadmap. The target
  AP1 geometries (~20 houses with foundation electrodes plus a
  transformer station with ring + driven rods plus driven rods at
  cable cabinets) already push the integral solvers towards the
  ~1000-segment regime where the dense $O(N^3)$ LU solve dominates;
  a 3-D volume FEM on the same configuration would be one to two
  orders of magnitude more expensive without adding physical
  insight. This task is therefore reserved for follow-up work where
  a multi-cluster volume computation is genuinely needed.
- Scaling the integral solvers to ~10 000-segment networks: replace
  the dense LU solve in `mom`, `bem` and `cim` by a preconditioned
  iterative solver (GMRES with a block-diagonal or fast-multipole
  preconditioner). Unlocks the full AP1 parameter space (large
  TN-Ortsnetz with foundation electrodes, drives, and cable
  cabinets) without giving up the per-segment current resolution.
  Concrete prerequisites: ACA (adaptive cross approximation) for
  the dense reaction matrix to bring memory from $O(N^2)$ down to
  $O(N \log N)$ and a block-Jacobi preconditioner per cluster.

### Studies and tooling

- **`ParameterSweep` API** — wrap a `world_factory(**params)` plus a
  parameter grid into a parallel sweep (`joblib`-driven, target 12
  cores) that returns a `pandas.DataFrame` of cluster impedances,
  EPRs and per-electrode currents. Drives the AP1 statistical
  studies (soil layering, electrode count and position, Monte Carlo
  realisations).
- **TN-Ortsnetz topology generator** — *implemented 2026-05-18 in
  the `[Unreleased]` block above.* The radial-trunk PEN topology
  (`RadialTrunkTopology`) and the integration with
  `OsmBuildingPlacement` are live; what remains as a v2
  enhancement is the *corner-routed* service drop (tap → axis-
  aligned corner → building), which currently runs as a single
  straight line between anchors. For typical street-aligned plots
  the corner offset is small compared with the full feeder length
  and the residual error in the longitudinal branch impedance
  stays well below 1 % at 50 Hz.

- **penetration depth** Calculate the depth of the earth current as it is used in Carson integrals. It should be possible to create the earth current depth of any soild multilayer problem to use an equivilent for the typical formulas for calculating the self and coupling impedances of a cable or overheadline with earth return part.

### Integration

- Direct export of `BusType` and `BranchType` into `groundinsight`
  databases.
- Import of measurement geometries from `groundmeas` (positions,
  lengths, auxiliary-electrode set-up).

### Documentation and typing

- Reference-case library for AP1: clusters of single-family houses
  (5 / 10 / 30 / 80 / 200), small and medium commercial buildings,
  cable cabinets.
- Notebook suite that covers the full parameter space described in
  the dissertation proposal.

<!-- verbatim roadmap: end -->
