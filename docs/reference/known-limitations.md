# Known limitations

This page lists what `groundfield` does not do, does only approximately,
or does only with certain engines, with the size of the effect where it has
been measured. Read the entries of your engine and topic before you rely on
a number near one of these limits.

Each entry says **what** the limit is, **how large** its effect is, and
**what to do instead**. Measurement lists, audit references and history are
collapsed under *Details and audit trail*. The numbers are recorded in the
docstrings of the modules named in each entry (they are the authority and
are updated with the code) and in the [changelog](../changelog.md) of the
release that measured them. The [validation page](../explanation/validation.md)
shows what agrees with independent references and how well, the
[warnings reference](warnings.md) explains every warning named here, and
[`diagnose()`](api/diagnostics.md) reports most geometric limits before a
solve.

| Group | Covers |
|---|---|
| [Scope of the physics](#scope-of-the-physics) | frequency range, soil model, what is not computed |
| [Coordinates](#coordinates) | projected and local coordinates in one world |
| [Current ansatz and source kernels](#current-ansatz-and-source-kernels) | one uniform current per wire (image family) or per segment (`mom` family); the point and the line kernel |
| [Soil layers](#soil-layers) | three or more layers, wire ends and wires at an interface, high contrast, effective resistivity |
| [Backends](#backends): [the `fem` engine](#the-fem-engine), [concrete shells](#concrete-shells) | the axisymmetric and the 3-D model of `fem`, their accuracy, size and cost; overlapping concrete shells at junctions |
| [Earth return and conductors](#earth-return-and-conductors) | `carson_series`, `perfect_mirror`, the Sommerfeld rules, skin effect, concentric cables |
| [Post-processing and export](#post-processing-and-export) | EN 50522 curve, touch-voltage envelope, reduced models |
| [Generators and OSM](#generators-and-osm) | foundation outlines, service drops, cabinets, Overpass |
| [Diagnostics and problem size](#diagnostics-and-problem-size) | segment limits, touching electrodes, backend aliases |

## Scope of the physics

- **Quasi-static, below 1 kHz.** Displacement currents in the soil and
  wave propagation along conductors are neglected; impulse and lightning
  transients are out of scope.

    **How large:** the ratio of displacement to conduction current,
    $\omega\varepsilon_0\varepsilon_r\rho$, is below $10^{-2}$ up to 1 kHz
    for $\rho \le 1000\,\Omega\,\mathrm{m}$ and $\varepsilon_r = 81$, but
    reaches about $4.5\cdot10^{-2}$ in rock of 10 kΩ·m ([Soil](api/soil.md)).

    **Instead:** stay below 1 kHz. Higher frequencies are accepted without a
    warning but are outside the validated range.

- **Linear, isotropic, horizontally layered soil.** No soil ionisation,
  no lateral changes of resistivity, no anisotropy, no frequency
  dependence of $\rho$; soil and metal are non-magnetic.

- **No capacitive coupling** between conductors (negligible below
  1 kHz for buried conductors).

- **Voltage sources.** The internal impedance of a `VoltageSource` is a
  lumped $R + j\omega L$ with constant $R$ and $L$. Voltage sources without
  internal resistance that form a loop (through ideal bonds or remote
  earth) are rejected, also when one of them has an inductance (it vanishes
  at $f = 0$; `World.check` does not know the frequencies).

    **Instead:** for a frequency-dependent source impedance, solve once per
    frequency with its values.

- **Not computed:** the inductive reduction factor of cable screens and
  earth wires (no function returns it; a world that contains the line and
  its earthed screens, both with an `inductance_model`, includes the
  effect); mutual impedances (`BranchType`) for groundinsight — one
  `BusType` describes one terminal.

## Coordinates

- **Projected and local coordinates in one world.** Projected coordinates
  are solved in an exactly shifted local frame beyond 10 km from the
  origin. A world that mixes projected and local coordinates — points
  within 10 km of the origin and beyond 1000 km from it, typically a return
  electrode, a cabinet or a cable end entered in a local system in a UTM
  world — gains nothing from the frame and is solved as given: its two
  groups lie some 33 000 km apart and a conductor between them is that
  long.

    **How large:** a return rod at local (80, 15) m for an outline at UTM
    coordinates: Z_in +0.43 %; a PEN cable to a cabinet at local
    coordinates: a 33 118 km conductor, 7494 + j25396 Ω instead of
    5.39 + j0.19 Ω with `carson_series`, and `sommerfeld` does not finish.

    **Instead:** give every point in one coordinate system. The solve warns
    with [`MixedCoordinatesWarning`](warnings.md#mixedcoordinateswarning)
    and `diagnose()` reports it under `coordinates`. Field and probe points
    are never checked.

    ??? note "Details and audit trail"

        Its round-off is that of the UTM world (1.5e-11 instead of 1.0e-11,
        point kernel). Since 2026.11 the solve warns with
        `MixedCoordinatesWarning` and `diagnose()` reports it under
        `coordinates` (user decision D5). A world wholly in projected or
        wholly in local coordinates is never warned about at the solve;
        `diagnose()` reports one wider than 100 km as information. The rule
        is a point within 10 km of the origin together with one beyond
        1000 km: a stray point between 10 and 1000 km, a northing missing a
        digit, an easting without its zone prefix or a position given in km
        are silent at the solve (`diagnose()` reports them as information
        through their extent, 5 231 / 32 000 / 33 085 km for a rod beside
        one at UTM coordinates), and field and probe points
        (`FieldResult.potential(points)`, `touch_voltage(position=…)`,
        `step_voltage`, the probe and field points of `solve_mutual_*`) are
        never checked (a potential at local (1, 0, 0) m of a UTM world is
        4.8e-7 V, without a warning; audit W2R2-11). The measurements of
        the mixed world are those of audit W2B-04.

- **Straight runs of a polyline at UTM coordinates.** The straight runs of
  a polyline (one owner per run) are found with a round-off allowance of 64
  units of the coordinates, 0.46 µm at a UTM easting, and are grown
  greedily from the first vertex.

    **How large:** an arc whose vertices lie closer than that to the chord
    of their neighbours (R = 50 m in 6 mm edges) gets one owner per two
    edges instead of one per edge: +5.5e-4 in Z against the same arc at
    local coordinates. The same arc given in reverse order has as many
    wires, in another partition, and its impedance differs by 2.4e-8
    (closed) / 4.9e-8 (open).

    **Instead:** for such finely divided arcs give the whole world in local
    coordinates (the reverse-order difference is 4e-15 there).

    ??? note "Details and audit trail"

        The partition depends on the vertex order only where vertices lie
        within the allowance off the chord (audit W1R3-06).

## Current ansatz and source kernels

- **Uniform current per straight wire (image family).** `image` and
  `image_2layer` assume a uniform current per unit length on each straight
  wire of an electrode (and soil layer): a full wire line of a grid, an arm
  of a star, a straight run of a polyline; rods, strips and rings are one
  wire. Most impedances are close to the per-segment `mom` solution; surface
  potentials next to grid corners, star tips, strip ends and bonded
  multi-electrode clusters are not, because the real current crowds there.

    **How large:** impedances of rods and rings within about 1 % of the
    per-segment `mom` solution, grids +0.4 … +0.9 %, stars +1.8 %
    (3 arms) … +10.5 % (8 arms of 10 m), a ring beside a wire without a source
    up to +8.2 % in 100 Ω·m and +21 % in 30 / 1000 Ω·m (entry *Passive wires*
    below). Touch voltage 1 m outside the corner of a 20 m × 20 m grid +5.2 %,
    step voltage from the corner outwards −11 %. In the
    grids of IEEE Std 80 with sides of 61 … 105 m it is more at a corner without a rod:
    touch voltage above the corner +26 … +48 % and 1 m outside +10 … +18 %, step voltage
    from the corner outwards −16 … −29 %, the unsafe side; at a corner with a rod
    −19 … +20 %, −4 … +8 % and −6 … +13 %
    ([published networks](../explanation/published-networks.md#ieee-std-80-2013-annex-h-six-grids)).
    Touch / step voltage beyond a tip of a star with four
    arms of 5 m +7.5 % / −10 %, between two of its arms touch −19 % and step
    +41 %. Above a bare PEN of 60 m that leaves a 10 m × 10 m grid the touch
    voltage 1 m outside is too low, the unsafe side: −5 / −13 / −23 % with pieces of
    1 / 5 / 10 m in 100 Ω·m and −17 / −33 / −62 % in 30 / 1000 Ω·m ($h_1$ = 2 m),
    where `mom` does not depend on the pieces. Farther out above a PEN in pieces of
    10 m the image family is off without a warning: +18 % 8 m from the same grid in
    30 / 1000 Ω·m, +11 … −13 % 1 … 8 m from a rod of 3 m (below 1 % in 100 Ω·m); with
    pieces of 2 m 0.3 and 0.1 %. Single rings, rods and closed squares are within about 1 % in
    homogeneous soil (long closed rectangles, resistive lower layers and loops
    near other wires: entry below). A bonded cluster is not: a bare ring bonded
    1 m outside a house's foundation mesh reads the touch voltage +4 … +14 %
    above `mom` with the feet right above the ring (the foundation alone within
    2 %). Two-layer soil can make the grid figures much larger, most of all over
    a resistive bottom: a 60 m × 40 m grid with 5 m meshes in 50 over 300 Ω·m
    reads the touch voltage 1 m outside +11 %, at the mesh centres +40 % and the
    step voltage at a corner −5.1 % (the unsafe side); in 300 over 50 Ω·m
    +0.1 %, +3.8 % and +3.3 % (case study E03).

    **Instead:** for field values near such geometries solve with
    `backend="mom"` (or compare both); the safety functions warn with
    [`UniformCurrentFieldWarning`](warnings.md#uniformcurrentfieldwarning).
    Take `mom` also for the impedance of a star and of an electrode beside a wire
    without a source. For other impedances, rho-f samples and far-field
    potentials the image family is the right tool.

    ??? note "Details and audit trail"

        The current model is that of user decisions Q30 and Q44. The
        impedances of grids (10 m 2 × 2 … 40 m 8 × 8, 0.5 m deep) and stars are
        measured in 100 Ω·m with 1 m segments. In 5 cm of wet concrete
        (50 Ω·m) the grids stay within +0.7 %. The error of a star grows with
        the number of arms (+3.5 % for 4 arms of 10 m), because the current
        crowds to the tips, which one current per arm cannot represent; with 8
        arms it is up to +12.6 % in 1000 over 100 Ω·m and +19.5 % there in the
        concrete.

        Rectangles without cross-braces, given by their size or as an
        outline (one owner per side), with a short side of at least 1 m, an
        aspect ratio up to 50 and sides up to 150 m are at most 1.4 % high
        over the AP1 soils, bare or encased (150 m × 3 m bare in 30 over
        200 Ω·m: +1.34 %; 0.9 % for 150 m × 7.75 m; at most 0.25 % up to
        aspect ratio 4); narrower ones more (150 m × 1 m: +1.65 %). For
        shells as thick as 0.2 m these numbers carry about 0.2 percentage
        points of model uncertainty.

        The field quantities are measured in 100 Ω·m with 0.5 m segments and
        electrodes 0.5 m deep: touch voltage with the feet 1 m outside the
        footprint, step voltage from 1 m to 2 m outside. The step from the point
        above the corner of the grid (4 × 4 meshes) 1 m outwards is −11 %, the
        step at the middle of its edge +5.9 %, the step beyond the end of a 10 m
        strip −7.7 % (`groundfield.postprocess.safety`).

        The bonded cluster is the 10 m × 10 m mesh foundation of the
        generators' `residential` house (2 × 2 cells, 0.8 m deep, 5 mm bar in
        5 cm of 150 Ω·m concrete) with a bare ring 1 m outside (example
        `docs/examples/E02_single_family_house.ipynb`). The largest touch
        voltage of `touch_voltage_envelope` 1 m from the bars (72 directions, the
        feet right above the ring), relative to the earth potential rise,
        `image` against `mom`: +7.6 % in 100 Ω·m, +3.7 % in 300 over 30 Ω·m and
        +13.7 % in 50 over 500 Ω·m ($h_1$ = 2 m); the foundation alone
        +0.8 … +1.6 %. The image family is high there (the safe side), and
        `UniformCurrentFieldWarning` fires for the bonded cluster.

- **One current per segment (`mom`, `mom_sommerfeld`).** The current is constant
  along a segment, of electrodes and bare conductors alike. Its crowding at wire
  ends, at a layer interface and next to other wires is resolved only as finely
  as the segments are.

    **How large:** with 0.5 m segments `mom` reads the impedance of a 3 m rod
    +0.4 % (head at the surface) and +0.7 % (head 0.5 m deep), of a 10 m strip
    +0.2 % and of a ring of 3 m radius −0.1 % (the polygon), and it converges
    with shorter segments ([`mom`](../explanation/engines/mom.md#convergence)).
    A star of 24 arms of 3 m as one segment per arm reads 22 % too high, with 1 m
    segments 1 %: where many wires meet, the current crowds to the tips.
    Touch voltages with the feet 1 m away are within 1 %. The step from the point
    above the buried rod head outwards is 4.4 % too low, with 0.125 m segments
    1.5 % (`image` 6.9 %).

    Where a bare PEN of 30 or 60 m leaves a station ring of 3 m radius, the touch
    voltage is within 1 %, and above the PEN within 0.2 % (0.4 % at its end), with
    pieces (`Conductor.discretize_segment_length`) up to about 10 m: the leakage of
    a piece is resolved with `Engine.segment_length`. Longer pieces miss the
    voltage drop along the conductor: with 50 mm² Cu in one piece the touch voltage
    1 m outside the ring is up to 2 % too high for 60 m, up to 19 % for 200 m
    (30 / 1000 Ω·m); beside a 10 m × 10 m grid 4 and 37 %.

    A bare lead or a rod that ends a short way inside a more conductive layer
    reads high, because its current crowds at the end. A rod of 8 mm radius whose
    head lies 0.8 m deep, $h_1$ = 2 m, 1000 / 30 Ω·m, against the axisymmetric
    `fem`:

    | Segments | 5 cm beyond $h_1$ | 10 cm | 20 cm | 50 cm | 1 m |
    |---|---|---|---|---|---|
    | 0.5 m | +3.7 % | +3.5 % | +2.8 % | +2.0 % | +1.1 % |
    | 0.1 m | +3.6 % | +3.4 % | +2.0 % | +0.9 % | +0.5 % |
    | 0.025 m | +1.8 % | +1.1 % | +0.7 % | +0.3 % | +0.2 % |

    A lead at a 4 m strip, $h_1$ = 1.5 m, 2 … 90° to the horizontal and 0.5 m
    segments reads +1.5 … +3.3 % when it ends 5 cm below $h_1$, up to +6.5 % in
    10000 / 100 Ω·m, and at most +2.4 % when it ends 20 cm below. No warning names
    this. An end closer than one wire radius to the interface is a different limit
    ([below](#soil-layers), *Wire ends at a layer interface*).

    **Instead:** end the wire above the interface or at least 0.5 m beyond it, or
    take segments shorter than half of the part beyond it, and make a
    [convergence study](../tutorials/T09_choosing_an_engine_and_convergence.ipynb).
    The axisymmetric `fem` solves a single rod.

- **One current per piece of a bare conductor (image family).** With the image
  family, and in every engine with `kernel="point"`, a piece of a bare conductor
  is one segment.

    **How large:** touch voltage 0.8 m above a bare 60 m PEN in 100 Ω·m with the
    line kernel: within 0.3 % above the middle of the pieces, but towards the end
    of the PEN up to 5 / 3 % too low with pieces of 10 / 5 m and right above the
    end up to 7 / 4 % too high (2 m pieces −0.7 / +1.5 %). Beside an electrode it
    is worse, see *Uniform current* below. No warning names this more than 5 m
    from an electrode, where a PEN in 10 m pieces that leaves a grid or a rod can
    still read the touch voltage −13 … +18 % off.

    **Instead:** `mom`, or pieces of 1 … 2 m.

- **Wires inside one another.** The thin-wire model puts every current on its own
  axis. Of two wires drawn along the same axis with different radii, only the outer
  one touches the soil; the engines let both leak.

    **How large:** most for almost equal radii and short wires. Impedance in
    100 Ω·m against the thicker wire alone:

    | Radii | 1 m | 3 m | 10 m |
    |---|---|---|---|
    | 5 and 5.1 mm | −9.2 % | −7.2 % | −5.6 % |
    | 8 and 10 mm | −8.5 % | −6.5 % | −4.9 % |
    | 5 and 8 mm | −6.3 % | −4.9 % | −3.7 % |
    | 2 and 20 mm, 5 and 50 mm | | | −1.0 %, −1.1 % |

    Two wires of one radius in the same place read right, with an arbitrary split
    of their current.

    **Instead:** draw them as one wire. With different radii the solve warns with
    a `UserWarning` ([list](warnings.md#other-warnings-plain-userwarning));
    `diagnose()` lists both kinds (`nested`).

- **Point kernel** (`kernel="point"`). It places the current of a segment at its
  midpoint. It is there to reproduce old results: those of 0.15.0, and those of
  `mom` and `mom_sommerfeld` up to 2026.11.0, which had no other kernel
  ([what moved for other reasons](../explanation/kernels.md#the-point-kernel)).

    **How large:** with fine segments grounding resistances of rods, rings and
    strips come out 0.9–1.9 % below those of the line kernel; no refinement
    removes that. One point per segment is accurate from about one segment
    length on. A parallel wire closer than half a segment length, a foot closer
    than about one, and a crossing wire whose segment midpoint nearly meets the
    other's see the midpoint and not the wire. In 100 Ω·m:

    | Case | Impedance | Touch voltage |
    |---|---|---|
    | two bonded 10 m strips, 5 / 10 / 20 cm apart, 0.5 m segments | +16.8 / +5.0 / +0.7 % | 1 m beside them +33 / +9.8 / +1 % |
    | the same 5 cm apart, 5 m segments | +301 % | |
    | two strips that cross 5 cm apart, midpoints above each other | −2.4 instead of 13.8 Ω | |
    | 0.8 m above a bare conductor in pieces of 10 / 5 / 2 / 1 m | | up to 141 (wrong sign) / 50 / 8 / 3 % off |
    | rod 0.5 m deep, 0.5 m segments | | step from above its head 12 … 15 % too low |

    **Instead:** the line kernel, the default of every integral engine. If you need
    the points, take segments (`Engine.segment_length`,
    `Conductor.discretize_segment_length`) of at most twice the distance between
    wires, for a foot at most its distance to the wire and a quarter of it above
    the end of a wire. The solve warns with
    [`PointKernelDistanceWarning`](warnings.md#pointkerneldistancewarning) from an
    estimated 3 % of the largest potential on, the safety functions from 5 % of
    the largest voltage on; `diagnose()` lists the wires under `segment_spacing`.
    Next to the layer interface the solve refuses segments that the point form
    cannot evaluate, with `BackendCapabilityError`.

    ??? note "Details and audit trail"

        The row sums of the point kernel carry an error of about $-0.23/L$
        ([kernels](../explanation/kernels.md)).

        **Limits at the interface.** What counts is the distance of the
        segment midpoint from $h_1$. Once a wire of the world reaches $h_1$,
        a segment closer than 0.1 segment lengths is refused. With every wire
        above $h_1$ one closer than 0.387 segment lengths is refused, and one
        closer than 0.6 warns with
        [`PointKernelInterfaceWarning`](warnings.md#pointkernelinterfacewarning)
        (−2.5 % for a ring 0.2 m above $h_1$ in 1000 / 30 Ω·m). A ring 1 µm
        above the interface read −1931 Ω instead of 4.18 Ω before these
        limits.

        A ring of 3 m radius 5 cm below the interface of 100 over
        1000 Ω·m ($h_1$ = 0.75 m) reads +0.8 / −1.4 / −1.7 % with segments of
        0.5 / 0.1 / 0.05 m. Up to 2026.11.0 it read −46 % at 0.5 m, because the
        three points of the diagonal lay on a vertical line and not on the wire
        (changelog 2026.11.0, finding 10.28, and finding C5 of the solver
        comparison of 2026-12).

        **Conductors through the interface.** A bare conductor that crosses
        the interface is cut there, so its two parts touch the interface
        whatever their length. The point kernel solves it from about 12° to
        the horizontal on: a lead from 0.8 m to 4 m at a ring of 2 m radius in
        1000 / 30 Ω·m with $h_1$ = 3 m reads +3.6 % at 90° and 52°, +3.8 % at
        30° and +5.3 % at 15° in one piece, +1.1 … +1.6 % in six. A flatter one
        is refused at every piece length, for example a 20 m PEN that slopes
        from 0.7 m to 2.2 m through $h_1$ = 1.5 m; the line kernel solves that
        one within 0.3 % with pieces of 1 m.

        **Different segment lengths beside each other** are the worst case for
        distances: a 30 m strip with 0.5 m segments and a bonded bare conductor
        in 5 m pieces 10 cm beside it read the impedance −8 %, and −23 % when
        the conductor goes 2 m beyond both ends of the strip (`mom` with the
        line kernel +0.2 / +0.9 %).

- **Passive wires in the image family.** An electrode without a source has
  no net current. With one uniform current per wire that means no current at
  all, while the real wire takes current up at its near end and gives it back
  at its far end. The potential it carries to the far end is missing.

    **How large** (0.5 … 5 m beside a station ring of 3 m radius, 100,
    1000 / 30, 30 / 1000 and 300 / 50 Ω·m with $h_1$ = 2 and 5 m): its own
    potential is right within 3 % (ring of 5 m radius) and 11 % (strip of
    50 m that leads away from the station ring). The potentials at the surface
    are not:

    | Passive wire | Surface potential (rings: 1 m outside) | Touch voltage at its far side |
    |---|---|---|
    | ring, 100 Ω·m | down to −26 % | +49 … +51 % |
    | ring, all soils | −73 … +17 % | +24 … +98 % |
    | strip, 100 Ω·m | −52 … +48 % | +25 … +29 % |
    | strip, all soils | −90 … +62 % | +1 … +102 % |

    The surface potential is too low on the far side, so the touch voltage
    there is too high (the safe side). Rods stay within 0.8 %.

    Above a strip that runs past the station ring the surface potential goes down
    to −63 % in 100 Ω·m and −96 % in all soils, and the touch voltage at its far
    end up to +36 and +113 %.

    The impedance of the station ring beside the passive wire is too high, most
    of all over a resistive lower layer: beside the strip that leads away from it
    by up to 3.1 % in 100 Ω·m and 13.4 % in 30 / 1000 Ω·m, beside one that runs
    past it by up to 8.2 and 21 %, beside the second ring by up to 4.0 and 6.9 %.
    The solve does not warn of it.

    **Instead:** `backend="mom"` for this impedance and for transferred
    potentials: its potentials of the wire and of the surface and its touch
    voltages were within 1.2 % in all 24 cases of the table's soils and
    distances (0.5 m segments). `diagnose()`
    lists such electrodes under `passive`; the safety functions warn with
    [`UniformCurrentFieldWarning`](warnings.md#uniformcurrentfieldwarning) near
    a strip, and near a ring from an estimated 5 % of the largest voltage on.

- **Uneven current of a ring or closed polyline (image family).** A galvanic
  PEN that leaves the loop, crosses it or ends near it takes over part of the
  current there, and so does another electrode beside it. The corners of a long
  foundation carry more current than the middle of its sides. A ring keeps one
  uniform current, a closed polyline one per straight side.

    **How large:** the touch voltage is too low (the unsafe side) next to the
    PEN, on the side that faces another loop and along the middle of the sides of a
    large or long foundation (near its corners it is too high). All wires are 0.8 m
    deep, the PEN is 60 m long, in 1 m pieces:

    | Loop | Soil | Above the wire | 1 m outside |
    |---|---|---|---|
    | ring, 3 m radius, PEN at it | 100 Ω·m | −13 % | −6 % |
    | | 1000 / 30 Ω·m, $h_1$ = 5 m | −10 % | −4 % |
    | | 300 / 50 Ω·m, $h_1$ = 2 m | −7 % | −2 % |
    | | 30 / 1000 Ω·m, $h_1$ = 2 m | −48 % | −25 % |
    | ring, 3 m radius, PEN 10 m away | 100 Ω·m | −2 % | −1 % |
    | | 30 / 1000 Ω·m, $h_1$ = 2 m | −20 % | −12 % |
    | closed square, 10 m side, PEN at a corner | 100 Ω·m | −11 % | −4 % |
    | | 30 / 1000 Ω·m, $h_1$ = 2 m | −27 % | −13 % |
    | two rings, 3 m radius, 1 m apart, side between them | 100 Ω·m | −32 % | −32 % |
    | | 50 / 500 Ω·m, $h_1$ = 2 m | −98 % | −98 % |
    | | 30 / 1000 Ω·m, $h_1$ = 2 m | −124 % (wrong sign) | −124 % |
    | two closed squares, 10 m side, 1 m apart, all around one | 100 Ω·m | −8 … +5 % | −7 … +3 % |
    | | 30 / 1000 Ω·m, $h_1$ = 2 m | −23 … +17 % | −22 … +9 % |
    | closed square, 10 m side, 1 m inside another one at 0.5 m | 100 Ω·m | −2 … +4 % | −5 … +10 % |
    | | 30 / 1000 Ω·m, $h_1$ = 2 m | −26 … +24 % | −25 … +28 % |
    | closed rectangle alone, 40 m × 6 m | 100 Ω·m | −6 … +6 % | −4 … +4 % |
    | | 30 / 1000 Ω·m, $h_1$ = 2 m | −67 … +40 % | −38 … +23 % |
    | closed square alone, 10 / 20 / 40 m side | 30 / 1000 Ω·m, $h_1$ = 2 m | ±6 / ±18 / −36 … +42 % | ±3 / ±9 / ±22 % |

    Longer pieces of the PEN add to it, because each carries one uniform current:
    1 m outside a closed rectangle of 12 m × 10 m with the PEN at it the touch
    voltage is up to 1 / 6 / 11 % too low with pieces of 1 / 10 / 30 m in 100 Ω·m,
    and 8 / 15 % with 10 / 30 m in 50 / 500 Ω·m. A rod of 20 m, 0.7 m beside a
    foundation of 10 m × 8 m and joined to it by a cable, takes 8 % off in 100 Ω·m.

    **Instead:** `backend="mom"`, within 1 % for the ring with a PEN in pieces of
    up to about 10 m. The
    safety functions solve the currents of the loop and of the wires around it
    again, in short pieces, and warn with
    [`UniformCurrentFieldWarning`](warnings.md#uniformcurrentfieldwarning) where
    that changes a voltage of the call by 5 % or more of the largest one. The message
    gives the change in V. Without a warning the touch voltage
    1 m beside a loop was −6.5 … +5.1 % of its largest value off in 756 worlds
    (rings and squares of 6 and 14 m, other loops and bare conductors 1 … 30 m
    away, contrasts of 0.17 … 33); each of the 270 warnings stood for 5 % or more.

    **What the estimate does not see:** wires farther from the loop than three of
    its widths, or beyond the 400 nearest ones, count with their solved currents
    (−6.5 % at a ring of 3 m radius with one of 20 m radius 25 m away; 14 % too
    high at a ring of 1 m radius that no source reaches, whose PEN runs 8 m from it
    and 2 m beside the PEN of the source, both in pieces of 10 m). A change
    below 0.1 % of the largest electrode potential is not reported: voltages of
    about 1 % of it were up to 13 % off without a warning.

- **Line kernel in two-layer soil.** The exact line kernel leaves three
  small remainders in two-layer soil: the ends of a finite wire next to the
  interface, the reduced kernel of direct pairs of different wires, and the
  form of far images.

    **How large:** a 2 m strip 5 mm above a 1000 / 30 Ω·m interface reads
    +3.0e-4 against the circumference average, a 10 m strip +5.5e-5; two
    strips 1 cm above that interface, 5 cm apart, −3.5e-4 in their mutual
    resistance. With `Engine.image_far_field = "point"` a wire on the
    interface is up to 3.0e-4 apart between the two paths (the default:
    1.3e-6).

    **Instead:** keep the default `Engine.image_far_field`.

    ??? note "Details and audit trail"

        Image pairs take the image's potential at the transverse distance of
        the wire from the image's axis (audit W3A-02). That is its average
        over the wire's circumference for a long wire; the ends of a finite
        one add a remainder of order a²/(d·ℓ) (audit W3R2A-05): a 2 m strip
        5 mm above a 1000 / 30 Ω·m interface reads +3.0e-4 against the
        circumference average, a 10 m strip +5.5e-5; rings have no ends.

        A ring 1 cm above a 1000 / 30 Ω·m interface is within 0.004 % of its
        exact thin ring. A straight 10 m strip in 1000 / 50 Ω·m with
        $h_1$ = 1 m is within 3.6e-6 of its uniform-current resistance for
        segment lengths of 0.125 … 2 m, not monotonically. A rod through
        the interface is within 1.4e-6 of its exact two-owner value.

        Direct pairs of different wires and the soil-surface image keep the
        reduced kernel of the direct term (audit W3R2A-06). Two strips 1 cm
        above a 1000 / 30 Ω·m interface, 5 cm apart, read −3.5e-4 against
        their mutual resistance with the circumference average of the direct
        term too. A house grid at 0.8 m is 4e-7 lower than with the
        transverse distance on the surface image, at 0.1 m 1.7e-5.

        Far images carry the quadrupole term up to a vertical distance of
        120 segment lengths (tapered from 60) and where it exceeds 1e-9 of a
        unit point term. With `Engine.image_far_field = "point"` they stay
        point sources and their near pairs stay Galerkin integrals. In that
        form a wire on the interface is up to 3.0e-4 apart between the
        series and the cross-layer path (the default: 1.3e-6), and a rod
        through the interface depends on the segment length by up to 6e-5
        (ds 1 … 0.25 m; the default 4e-7).

        The field of sources in the lower layer (`FieldResult.potential`,
        `solve_mutual_field`) is evaluated with line sources as well since
        2026.12; up to 2026.11.0 it took one point per segment. The number
        of pieces of a galvanic distributed conductor beside an electrode
        through the interface matters by at most 0.8 % (a 30 m bare wire
        between two 3 m rods, one piece against 64, in 300 / 50, 1000 / 30
        and 30 / 1000 Ω·m), because the reaction matrix has the line form
        since 2026.11.0; the advice of finding 10.24 (pieces of the order
        of $h_1$) is out of date.

- **Cost of the line kernel.** The near pairs and the quadrupole far field
  over all pairs make the line kernel more expensive than the point kernel;
  the extra work grows like $N^2$.

    **How large:** for 16 house grids ($N$ = 1920) 3.8 times the solve time
    of the point kernel in homogeneous soil and 1.6 times in two-layer soil
    ($h_1$ = 5 m) with numba, 5.8 and 1.4 times without (`image`,
    `Engine.kernel`). `mom`, whose dense solve does not depend on the kernel:
    1.2 … 2.2 times with numba for 1440 … 4200 segments
    ([table](../explanation/performance.md#the-line-kernel-in-mom)), 5 … 6 times
    for a few hundred segments in homogeneous soil. The line kernel of `mom` also cuts the leaking pieces of
    bare conductors at `Engine.segment_length`, so a network with long bare
    conductors has more segments than the point kernel gives it and takes three to
    four times as long with pieces of 10 m.

    **Instead:** install numba (extra `fast`); for large two-layer studies
    `Engine.image_far_field = "point"` takes 0.49 … 0.94 of the default's
    time. See [performance](../explanation/performance.md).

    ??? note "Details and audit trail"

        In two-layer soil the far images cost with the image density: a
        40-house network in 1000 / 30 Ω·m with $h_1$ = 1.5 m takes 1.8 times
        the solve before wave 3 (3.6 times without numba), 16 house grids
        below a 0.1 m top layer 4 times, and with eight 9.4 m pieces below a
        0.5 m top layer 5 times (their near image pairs are Galerkin
        integrals). `Engine.image_far_field = "point"`: 1.1 … 1.3 times
        within the upper layer; on the cross-layer path its near image pairs
        stay Galerkin integrals (audit W3R2A-01): 0.7 … 0.9 times at the AP1
        station and the 40-house network, 1.5 … 2.4 times below thin top
        layers, 4.3 … 4.5 times with long pieces there — 0.49 … 0.94 of the
        default's time.

- **Line-kernel switch.** Pairs closer than six segment lengths are
  integrated exactly, pairs beyond 7.5 use the far form, and between the
  two the values are blended.

    **How large:** results of the same world at different positions agree
    to 8e-14 over local shifts of 0.1 m … 8.8 km and to 5e-11 (impedance)
    at UTM coordinates — the rounding of the input vertices, as with the
    point kernel. Nothing to do.

    ??? note "Details and audit trail"

        The blend is user decision D2.

## Soil layers

- **Three or more layers** are solved only by `mom_sommerfeld` and `fem`.
  `mom_sommerfeld` takes electrodes and bare conductors in the top layer only: one
  that goes below the first interface raises `BackendCapabilityError`. Insulated
  conductors may lie in any layer.
  `FieldResult.potential` — and with it touch and step voltages, potential
  plots, potential-path CSV and the VTK field export — supports
  homogeneous and two-layer soil only and raises `NotImplementedError` for
  three or more layers.

    The line kernel of `mom_sommerfeld` covers the soil down to the first
    interface and its images there. The reflections of the deeper interfaces stay
    point sources, so what counts there is the distance of a segment midpoint from
    the second interface: below 0.6 segment lengths the solve warns with
    [`PointKernelInterfaceWarning`](warnings.md#pointkernelinterfacewarning),
    below 0.387 it raises `BackendCapabilityError`.

    **Instead:** for an electrode below the first interface take `fem`: the
    axisymmetric model for coaxial rods and rings, the 3-D model for all others,
    with a larger `source_radius` and `growth` for more than about 40 m of wire
    ([example](../explanation/published-networks.md#electrodes-in-two-to-eight-layers)).
    Read impedances, electrode potentials and currents from the result; only the
    field evaluation after the solve is missing. With `mom_sommerfeld`, near the
    second interface, take segments of at most 1.6 times the distance to it.

- **Wire ends at a layer interface.** The thin-wire model has no end face,
  so the contact of the end of a rod or of a bare conductor with the layer beyond
  is all or nothing.

    **How large:** against the conforming `fem` model and a finite-volume
    model of the solid rod (4.5 m, $a$ = 8 mm, 1000 / 30 Ω·m) the thin wire
    reads +22 % with its tip at the interface, +7.2 % 1 mm above it and
    −4.4 % 1 mm below it (+3.3 % / +2.1 % 16 mm above / below).

    The 3-D `fem` smears the current over a disc and does not resolve a
    short end either: it reads +6.7 / +3.1 / +1.8 / +1.0 % when 2 / 5 / 10 /
    20 cm of a rod reach into the 30 Ω·m of 1000 / 30 Ω·m. From an estimated
    1 % on it warns; for a vertical bare rod in two layers it names the size
    and, where one works, a source radius that resolves the end. A sloping
    bare conductor that ends a little inside a more conductive layer takes a
    smaller source radius, which refines the whole mesh: one of 2.5 m length
    that ends 5 cm beyond $h_1$ = 1.5 m in 1000 / 30 Ω·m takes 3.3 cm and reads
    +2.0 % instead of +3.6 %. Where the other wires or the node limit do not
    allow the radius, the solve warns up to an estimated 7 % and refuses the
    world beyond that. The end of an encased wire does not warn; with 10 cm in
    the lower layer it reads −2.5 … +1.9 % in 1000 / 30, 1000 / 100, 300 / 10 and
    2000 / 100 Ω·m, but +4.0 % in 3000 / 30 and +5.2 % in 3000 / 100 Ω·m.

    **Instead:** keep wire ends a few wire radii from an interface, or
    bracket the result by moving the end by ±2 wire radii; the axisymmetric
    `fem` solves the solid rod. A rod head or tip, or the free end of a bare
    conductor that is steeper than 1 in 10, within one wire radius of
    a layer at least 1.3 times more conductive warns with
    [`InterfaceContactWarning`](warnings.md#interfacecontactwarning) and is
    listed by `diagnose()` (`interface_contact`).

- **Wires within one radius of the layer interface.** A wire at least one
  wire radius from the interface is integrated exactly by the line kernel.
  Closer, its surface crosses the interface and the thin-wire model does
  not apply.

    **How large:** a ring 5 mm above a 1000 / 30 Ω·m interface is within
    4.1e-5 of its exact thin ring (two references). At half a radius the two
    references (image sum, Hankel transform) differ by 8 %, and the line
    kernel lies 2 … 11 % below them.

    **Instead:** solve a ring that touches or crosses an interface with the
    axisymmetric `fem` (solid torus). Such wires lie within the reach of the
    next entry, so the solve warns with `InterfaceContactWarning` wherever
    the contrast is at least 1.3; `kernel="point"` keeps its own warning for
    wires within two segment lengths of the interface.

    ??? note "Details and audit trail"

        At half a radius the line kernel read +65 % before audit W3A-02.
        Within a/20 of the interface the image blends into the reduced
        kernel of the direct pair, so a wire on the interface is the same on
        both sides (4.1806 Ω for a 3 m ring at $h_1$ = 5 m). Through ±a the
        impedance moves with wiggles of at most 0.17 % against its direction
        (strips and rings in 1000 / 30 and 30 / 1000 Ω·m; up to 24 % with
        the blend over one radius before audit W3R2A-03).

        The horizontal-wire rule of `InterfaceContactWarning` (audits
        W4A-07, W4R2A-04, W4R3A-02) covers every wire that the interface
        cuts at a contrast of 1.3 or more.

- **A horizontal wire within a few wire radii of an interface.** The
  thin-wire engines (the image family, `mom`, `mom_sommerfeld`) and the 3-D
  `fem` carry the current on the wire axis; next to a more conductive
  layer the solid wire's current crowds to its near side.

    **How large:** against the solid torus a ring of $a$ = 5 mm over a layer
    33 times more conductive reads +0.59 % at 4 radii, +1.2 % at 3, +3.6 %
    at 2, +8.6 % at 1.5, +32 % at 1.1 and +89 % when the interface cuts the
    wire at 0.99 radii; under a more resistive layer up to +2.6 %. The 3-D
    `fem` reads +9.2e-3 for a ring with its axis 1.5 cm above
    1000 / 30 Ω·m, and a rod tip on such an interface +43 %.

    **Instead:** keep horizontal wires outside the reach below, or solve
    rings with the axisymmetric `fem`, which takes them as solid tori
    (within 5.1e-5 of a boundary-element model down to contact, up to a
    contrast of 1000). Within the reach the solve warns with
    [`InterfaceContactWarning`](warnings.md#interfacecontactwarning)
    (`diagnose()` category `interface_contact`).

    Reach of the interface, wire axis to interface, in wire radii $a$
    (values in brackets interpolated; the warning holds the last value
    beyond 1000):

    | contrast | more conductive beyond | more resistive beyond |
    |---|---|---|
    | 1.4 | 1.0 a | 1.0 a |
    | 2 | 1.3 a | (1.14 a) |
    | 3 | 1.9 a | 1.3 a |
    | 5.5 | 2.7 a | (1.60 a) |
    | 10 | 3.3 a | 1.9 a |
    | 18 | 3.7 a | (2.05 a) |
    | 33 | 3.9 a | 2.2 a |
    | 100 | 4.1 a | 2.2 a |
    | 1000 | 4.3 a | 2.3 a |

    (1.0 a: only a wire the interface cuts; below a contrast of 1.3 nothing
    is reported, a cut wire is within 0.96 % there.) Measured on rings with
    $r_0/a \ge 18$; a thicker wire on a smaller ring, and straight wires
    against a solid reference, are not covered. No generated network and no
    world of the AP1 soils is reported.

    ??? note "Details and audit trail"

        The solid torus is the axisymmetric `fem`; a Hankel thin ring plus
        the exact 2-D proximity correction agrees with it to 5e-4. The
        +2.6 % under a more resistive layer is a 55 mm wire on a 1 m ring at
        1.01 radii, contrast 1000. The 3-D `fem` is a thin wire too: its
        +9.2e-3 for the ring ($r$ = 1 m) at 1.5 cm lies above its error
        estimate. The reach is the largest distance at which the thin wire
        is 1 % off in five ring geometries ($r_0/a$ = 18 … 400, the layer
        beyond below and above the wire), rounded up to 0.1 a, plus 0.1 a
        between the nodes; no measured point 1 % or more off lies outside it
        (the thin wire converged in its segment length). The full
        measurement is under
        [`InterfaceContactWarning`](warnings.md#interfacecontactwarning).
        Audits W4A-07, W4B-02, W4R2A-03, W4R2A-04, W4R3A-02.

- **High layer contrast.** The Tagg/Sunde series converges like
  $\lvert K\rvert^n$; the default cap of 300 terms covers
  $\lvert K\rvert = 0.94$ and warns
  ([`SeriesTruncationWarning`](warnings.md#seriestruncationwarning))
  beyond. `mom_sommerfeld` may not converge for $\lvert K\rvert \to 1$
  ([`SommerfeldConvergenceWarning`](warnings.md#sommerfeldconvergencewarning)).

    **Instead:** raise `Engine.image_max_terms`; use `image_2layer` for two
    layers.

- **Effective resistivity** (`effective_resistivity`, the `rho` of a
  BusType in layered soil) is an empirical calibration on the LV networks
  of the AP1 catalogue ($h_1$ = 5 … 30 m, $\rho_1$ = 30 … 1000 Ω·m,
  $\rho_2$ = 30 … 200 Ω·m), defined for homogeneous and two-layer soil only
  (three distinct layers raise `ValueError`).

    **How large:** its weight is limited to $[0, 1]$, so an upper layer
    thinner than 0.28 … 1.34 m, depending on the preset (0.78 m with the
    default), gives $\rho_2$. A preset holds for its class only (the AP1
    station with `"lv_group_4_p40"`: rms 39.9 %); even `"station"` leaves up
    to 15.7 % at $h_1$ = 5 m. The presets were derived with groundfield 0.14.0
    and have not been re-derived since: release 2026.11.0 changed LV-network results against 0.15.0 alone by up to
    +13.6 % in the input impedance and +42 % in a house's $Z_G$ diagonal, and
    2026.12.0 changes networks with inductive conductors again (changelog, C1).

    **Instead:** name the preset of your bus (`rho_preset`) and check
    `max_relative` of a fit over $\rho_\text{eff}$ (see
    [Soil](api/soil.md#effective-resistivity)); a mismatch of presets warns
    with [`RhoPresetMismatchWarning`](warnings.md#rhopresetmismatchwarning).

    ??? note "Details and audit trail"

        The weight presets per electrode class
        (`groundfield.soil.EFFECTIVE_RESISTIVITY_PRESETS`) are the q50
        values of the AP2 hand-over, derived from the catalogue computed with
        groundfield 0.14.0 and not re-derived since; release 2026.11.0
        changed LV-network results against 0.15.0 alone by up to +13.6 % in
        the input impedance and +42 % in a house's $Z_G$ diagonal at
        $\rho_1$ = 30 Ω·m (concrete shell, line kernel; *Numbers that
        change* in the changelog). Even `"station"` leaves up to 15.7 % at
        $h_1$ = 5 m, where the station rods end 0.4 m above the interface.
        A BusType records the preset you name (`rho_preset`, user decision
        Q39): the JSON document in `metadata["rho_preset"]`, the live
        `groundinsight.BusType` and the groundinsight database in the last
        line of the description, `groundfield rho_preset: <name>`
        (`bustype_rho_preset` reads it back; audit W3B-06; a document's
        `metadata["rho_preset"]` must be a preset name or null, as the
        exporters write it, and only the exact line is the record, audit
        W3R2B-06); `evaluate_spec` and `bustype_from_spec` warn when the bus
        uses another one, nothing checks `rho_at_fit` against it, and a
        document without a recorded preset is not checked.

- **Penetration depth of layered soil.** `penetration_depth` matches the
  layered earth return to second order in the horizontal wavenumber; it is
  exact only in limits (homogeneous soil, very thin or thick top layers,
  large separations).

    **How large:** in between, the earth-return correction of two wires is
    off by up to 28 % / 33 % (overhead / buried, AP1 soils, separations near
    $\lvert p\rvert$), on top of the complex-depth formula's own error (up
    to 13 % in homogeneous soil); three layers up to 46 %, four layers up to
    77 % at 1 km, 1 kHz (37 % at 50 Hz).

    **Instead:** the reference integral `per_metre_mutual_impedance`, within
    6e-8 of the earth-return correction up to 300 m and 7e-7 at 1 km for
    buried pairs.

    ??? note "Details and audit trail"

        Measured in audit W3B-08.

## Backends

The limits that belong to one backend: the `fem` engine and the concrete
shells of every backend. The limits of the integral engines' current model
and kernels are under [current ansatz and source kernels](#current-ansatz-and-source-kernels),
those at layer interfaces under [soil layers](#soil-layers).

### The `fem` engine

- **`fem` is experimental** (`ExperimentalBackendWarning` once per
  process). It has two conforming models (ADR-0016);
  `FemOptions.model = "auto"` takes the axisymmetric one wherever it
  applies and the three-dimensional one (optional extra `fem3d`; without it
  `ImportError`) for every other world. `fem` is a reference for single
  clusters and small groups, not for networks. Like every backend,
  `FieldResult.potential` of a `fem` result supports homogeneous and
  two-layer soil only.

    ??? note "Details and audit trail"

        The automatic choice of the model is user decision Q37.

- **Axisymmetric model.** Rods on one vertical axis and horizontal rings
  centred on it, solved as the solid bodies they are in any horizontally
  layered soil, bare or encased. A concrete shell enters as the surface
  conductance $1/(2\pi r_b C)$ (exact for a cylindrical shell). A ring wire
  must lie 5 % of its radius below the surface (the thin-wire engines
  accept $2z > a$).

    **How large:** port resistances agree with independent references to
    about 1e-4 at the default (within 5.1e-5 for a ring wire within 1.05
    radii of an interface up to a contrast of 1000, −8.5e-4 at 10 000).
    Eight rings with a central rod need about a million nodes and 17 s
    (1.2 million nodes and 26 s when one ring lies on an interface).

    **Instead:** raise `FemOptions.refinement` for a smaller error;
    `FemOptions.max_nodes` (2 million, about 8 GB at about 4 GB per million
    nodes) refuses larger meshes, raise it on purpose.

    ??? note "Details and audit trail"

        The error estimate is about the finer level's error (0.94 … 1.07 of
        it next to an interface) and 10 … 130 times that of the extrapolated
        value. Audits W4A-01, W4R2A-02 (accuracy next to an interface),
        W4A-05 (mesh size).

- **3-D model: accuracy.** The wires are thin wires like those of the
  integral engines (a smoothed line source with an analytic radius
  correction: uniform around the wire, no end faces), the soil an isotropic
  tetrahedral mesh with immersed layer interfaces.

    **How large:** away from layer interfaces it agrees with the
    axisymmetric model to 2e-3 for rods and rings in one to three layers.
    Its two mesh levels are not asymptotic for every geometry (error ratios
    3.0 … 4.4): the reported error estimate (3 … 5e-3;
    `fem_error_estimate_transfer` for the transfer entries) bounds the error
    while the ratio is at least 2.5, and differences below about 2e-3 are
    not resolved. Next to a strongly contrasting interface the thin-wire
    error applies (see *A horizontal wire within a few wire radii of an
    interface*).

    **Instead:** check a 3-D result with an integral engine as the second
    method; solve rods on one axis and rings around it with the
    axisymmetric model.

    ??? note "Details and audit trail"

        For rings the estimate is 2.1 … 4.4 times the error. Audits W4B-01,
        W4B-02.

- **3-D model: wires beside each other.** Wires that do not meet but run
  beside each other (side by side within 30° of parallel, a folded arm, a
  small ring around a rod head) are kept at least $1.5\,R$ apart ($R$ =
  `source_radius`, 6 cm), two wires end to end in line with a gap, such as
  stacked rods of two electrodes, at least $5\,R$. The model takes a
  smaller $R$ for the whole world, and the nodes grow as $1/R$.

    **How large:** coaxial rings 4.5 cm apart need 1.0 million nodes,
    stacked 8 mm rods 10 cm apart 0.47 million; coaxial rings 4.5 … 10 cm
    apart lie within 1.8e-3 of the solid tori. The model refuses, before
    meshing, wires closer than 3.3 radii of the thickest bare wire of the
    world, axis to axis (end to end 11, so stacked 8 mm rods up to 8.8 cm
    apart; `BackendCapabilityError`).

    **Instead:** an integral engine for such wires (the refusal names them),
    or the axisymmetric model where the world allows it.

    ??? note "Details and audit trail"

        End to end, the transfer entry's error falls with $R$ / gap; at
        $3\,R$ it was still up to 1.18 times its estimate. Wires that meet
        at 10° or more are left alone, so a V or a branch of 10 … 30° is
        solved; wires that meet at less than 10°, nearly parallel or
        touching along their length, count as running beside each other
        (audit W4R3B-02). Two encased wires of different ports whose shells
        touch count as one conductor in the radius correction, so their
        separate port entries are not resolved. Audits W4R2B-03, W4R2A-01,
        W4R3B-01, W4R3B-05.

- **3-D model: encased wires in resistive soil.** The disc of radius
  `source_radius` lies partly inside the concrete shell, which the model
  corrects by a negative resistance per length. In resistive soil that
  correction would outweigh the shell, so the model enlarges the disc by
  itself, no more than needed.

    **How large:** a 5 mm bar in 5 cm of 100 Ω·m concrete takes the default
    6 cm up to about 440 Ω·m, 8.1 cm in 1000 Ω·m and 9.5 cm in 3000 Ω·m; at
    the centre of a star with six arms the disc grows from about 160 Ω·m on. A
    3 m strip stays within 0.3 % of an independent thin-wire solution from 200
    to 3000 Ω·m. One radius serves the whole world: a bare rod with a short end
    below an interface beside such a wire reads up to about 1 % higher, and the
    transfer resistance between the two is up to about 5 % off (8 mm rod with
    30 cm in the lower layer of 1000 / 100 Ω·m inside a ring of 0.6 m radius
    with a 15 cm shell). A very thick
    shell on a small ring (15 cm on 0.6 m radius) reads +2 to +3 % in 1000 to
    3000 Ω·m whatever the radius, the limit of the thin wire.

    **Instead:** leave `FemOptions.source_radius` at `None`; a requested
    value that is too small is refused with one that works.

- **3-D model: layer contrast.** Its conjugate gradients are tested up to a
  layer contrast of about 300.

    **How large:** at 1000 they do not converge and the solve raises
    `BackendCapabilityError`.

    **Instead:** the axisymmetric model (any contrast) where it takes the
    world, otherwise an integral engine.

    ??? note "Details and audit trail"

        Audit W4B-03.

- **3-D model: wires near the surface or an interface.** A horizontal wire
  within $R/0.8$ of the soil surface or a layer interface ($R$ =
  `source_radius`, 6 cm) gets a smaller disc and a finer mesh.

    **How large:** a bare one within about 2.8 wire radii is refused
    (`BackendCapabilityError`); an encased one is solved. A bare conductor that
    slopes through an interface keeps the default disc unless it ends a little
    inside a much more conductive layer (from about ten times on); then its
    disc is smaller, or it is refused.

    **Instead:** an integral engine (the refusal names them).

- **3-D model: size, time and ports.** The finer mesh and the number of
  ports set the cost.

    **How large:** the AP1 station (28 m of wire) takes 1.5 … 3 minutes and
    4.1 … 4.3 GB. `FemOptions.max_nodes_3d` (2 million nodes of the finer
    mesh; the solve adds about 2.9 GB per million) refuses larger meshes
    before they are built, the house mesh of the generators (60 m) at the
    defaults included (it solves at `source_radius = 0.1`, `growth = 0.6`:
    1.5 million nodes, 1.5 minutes, 4.6 GB). Grids of 20 m × 20 m, 3 m deep and more,
    solve at `source_radius = 0.5`, `growth = 1.0`: 0.5 … 0.7 million nodes with
    120 m of wire, 0.7 … 0.9 million with 200 m, half a minute to two minutes, up to
    2.5 GB. More than
    `FemOptions.max_ports_3d` ports (100; every leaking piece of a galvanic
    distributed conductor is one) are refused before meshing
    (`ResourceLimitError`).

    **Instead:** raise the option to solve such a world on purpose, or use
    an integral engine for networks.

    ??? note "Details and audit trail"

        The port limit is audit W4B-08.

- **3-D model: resolved concrete** (`concrete_resistivity`) needs straight
  axis-parallel encased wires and converges at first order. It serves
  differences on one mesh, not the shell term itself.

    **How large:** its per-metre shell conductance reads 2.8 … 4.6 % high at
    the default levels: the square prism's concrete is 3.8 % less resistive
    than the circular shell in the shell-dominated limit, and its faces
    converge at first order; its error estimate is no bound. A cover so thin
    that the smoothed source does not reach beyond the metal (a 5 mm bar
    with 5 mm cover) is refused before meshing.

    **Instead:** the per-wire shell coefficient (the default of both
    models) for absolute values.

    ??? note "Details and audit trail"

        Resolved concrete is user decision Q40; audits W4B-04 (accuracy) and
        W4R2B-04 (thin cover).

### Concrete shells

- **Overlapping shells at junctions.** Concrete shells
  (`concrete_shell_coefficient_ohm_m`) are represented by the image
  family, `solve_mutual_*`, `mom` and `mom_sommerfeld`, and `fem` (each
  wire its own shell; the axisymmetric model as a surface conductance, the
  3-D model as a radial resistance per length). Each wire carries its own
  radial shell; where wires meet — the corners of a ring, the crossings and
  T-joints of a mesh foundation, whose braces are encased since 2026.11 —
  the shells overlap within about $r_b$ of the junction and each wire
  counts the shared concrete as its own.

    **How large:** against the concrete resolved as a volume in the
    three-dimensional `fem` model a junction acts like a few cm of wire, at
    most about $2\,r_b$, sign not settled; the house mesh of the generators
    (60 m, nine junctions) changes by about 1 % or less (0.35 … 0.85 % with
    every sign aligned).

    **Instead:** no correction is applied, because the junction numbers are
    not converged ([concrete shells](../explanation/concrete-shells.md)).

    ??? note "Details and audit trail"

        The volume model is user decision Q40 (5 mm bar, 5 cm cover, 1 000
        and 5 000 Ω·m concrete in 100 Ω·m soil). The junction numbers are
        not converged — one refinement of the prism faces moved the corner
        by about 5 cm, and two decompositions of the same runs differ in
        sign (audit W4B-05) — so no correction is applied.

## Earth return and conductors

- **Voltages along a lead.** Touch, step and probe voltages are differences of
  the potential $\varphi$. The voltage that the magnetic field of the conductors
  induces along the lead, or in the loop of the person, is not included.

    **How large:** for 1 m directly above a cable about 0.5 mV per ampere of
    cable current at 50 Hz and 6 … 8 mV at 1 kHz. In networks of 21 rings that
    is at most 0.3 % of the largest touch voltage at 50 Hz and 3 % at 1 kHz,
    and up to 11 % of the largest step voltage at 1 kHz. It is zero for a lead
    at right angles to all conductors.

    **Instead:** model a long measuring lead as an inductive conductor between
    junctions; its reading then contains the induced part.

- **Worlds without an inductive conductor stay at direct current.** The leakage
  part of the soil kernel is taken at frequency
  ([earth return](../explanation/earth-return.md#the-leakage-part-at-frequency))
  where an inductive conductor is present. One such conductor switches the kernel
  for the whole world.

    **How large:** the more, the larger the earthing system and the thicker the
    conductive top layer. $|Z|$ reads too high at 50 Hz / 1 kHz in
    30 / 1000 Ω·m by 0.7 / 10 % for a ring of 10 m radius ($h_1$ = 10 m), by
    1.6 / 23 % for a grid of 100 m × 100 m with 10 × 10 meshes ($h_1$ = 10 m), by
    3.8 / 42 % for a ring
    of 50 m radius ($h_1$ = 20 m) and by 3.4 / 45 % for a network of 21 rings with
    resistive conductors ($h_1$ = 15 m; 13 % at 1 kHz with 5 m). The grid in
    10 / 1000 Ω·m reads 8 / 84 %. Over a more conductive lower layer $|Z|$ reads too
    low, for the same grid by 0.3 / 4.6 % in 100 / 10 Ω·m ($h_1$ = 15 m) and by
    0.7 / 10 % in 50 / 10 Ω·m ($h_1$ = 30 m). In homogeneous soil of 10 … 100 Ω·m it is
    at most 1.3 % too high.

    **Instead:** `Engine(earth_galvanic_model="frequency")`, also for the
    grounding matrix of a network whose branches are inductive. From a change of
    5 % on the solve warns with
    [`GalvanicFrequencyWarning`](warnings.md#galvanicfrequencywarning).

- **One depth for the leakage part at frequency.** The difference between $K$ at
  frequency and at direct current is taken at the depth of the inductive wires
  (median by horizontal length) for every source and observer.

    **How large:** a network with 6 m rods is within 0.6 % of a solution with the
    induction of the rods at 1 kHz. Wires 10 … 30 m below most of the others keep
    an error of up to 5 % at 1 kHz; if the deep ones are the longer half, the
    shallow network has it (0.5 % at 50 Hz). Where two depths share the length of the wires
    equally, a few centimetres of wire change the depth: the impedance then jumps
    by up to 0.4 % with wires at up to 4 m and by up to 2.5 % with wires at 30 m.

    **Instead:** no switch; a second solve with `earth_galvanic_model="dc"` shows
    how much the whole term changes.

- **Coupling of short lines on poles.** The mutual reactance of two parallel lines
  reads too low if one or both are on poles: the voltage that the current of one
  induces along the risers of the other is only partly in the model.

    **How large** (100 Ω·m, 6 m high, 5 … 50 m apart, 1 kHz): 12 … 13 % too low for
    two lines of 100 m on poles, 4 … 5 % for 300 m and 2 % for 1 km; beside a buried
    line 6 … 7 %, 2 … 3 % and 1 %. The magnitude of the mutual impedance is within
    2 %.

    **Instead:** no switch. `inductance_model="neumann"` on the risers corrects the
    reactance of the line itself, of the coupling at most a quarter of the error.

- **Long electrodes are equipotential.** Every electrode is one
  equipotential body. The voltage drop along a strip, an open polyline, the
  arms of a star or the wires of a grid of some 100 m is missing.

    **How large** (resistivity of steel, non-magnetic): a 300 m strip in
    100 Ω·m, fed at one end, reads the impedance 18 % too low at 50 Hz and
    50 % at 1 kHz, a 100 m strip 2 and 5 %, a star with four arms of 300 m 15
    and 44 %. A grid of 100 m × 100 m with 4 × 4 meshes, fed at a corner, reads
    7 and 20 % too low in 100 Ω·m, 13 and 40 % in 50 Ω·m. Real steel drops
    more: the estimate for the 300 m strip at 50 Hz grows from 19 to 23 % with
    a relative permeability of 100 and to 32 % with 300.

    **Instead:** a conductor with `coupling_to_soil="galvanic"`,
    `inductance_model="neumann"`, `discretize_segment_length`,
    `cross_section="from_radius"` and the `resistivity` of the metal, starting at
    an electrode that holds the source. From 10 %
    on the solve warns for strips, open polylines and stars with
    [`LongElectrodeWarning`](warnings.md#longelectrodewarning); grids, closed
    loops and strips bonded into a grid are not checked.

- **Bare conductors need a piece length.** A conductor with
  `coupling_to_soil="galvanic"` leaks through its sub-pieces. Without
  `discretize_segment_length` it has none, and the solve of such a conductor
  between two nodes raises `ValueError`
  (up to 2026.11.0 it was solved as an insulated wire: 22.1 instead of 3.6 Ω
  for a 50 m wire between two 2 m rods in 100 Ω·m).

    **Instead:** pieces of 1 … 2 m; up to about 10 m in `mom` with the line
    kernel, which resolves the leakage more finely, so that the pieces only follow
    the voltage drop along the conductor. Pieces that cross a layer interface are
    cut there. In soil of three or more layers only the 3-D `fem` takes a bare
    conductor that reaches below the first interface; `mom_sommerfeld` refuses it (up to 2026.11.0 it solved one whose piece had its midpoint in
    the top layer, with the whole piece there).

- **`carson_series`** is a per-metre approximation for long parallel
  conductors over homogeneous soil; in layered soil it uses $\rho_1$
  (with a warning), and it rejects conductor segments in the soil-surface
  plane. It tiles only near-parallel pairs of segments inclined by less
  than 8.1° and hands every other pair to the Sommerfeld kernel.

    **How large:** at that boundary the result steps by the error of the
    per-metre model (13 % for two 1 km leads 2 m apart at 1 kHz, 42 % for
    two 300 m leads at 50 Hz; [earth return](../explanation/earth-return.md)).
    It overstates the earth return of LV networks of short service drops
    (shorter than the skin depth): the generated star, radial and grid
    networks of 5 … 100 houses in 100 Ω·m read X 4 … 21 % and R up to 11 % high
    at 1 kHz and X 21 … 51 % and R up to 0.9 % high at 50 Hz against
    `sommerfeld`. $\lvert Z\rvert$ is within 1 % at 50 Hz and 8 % at 1 kHz. Over a more
    resistive lower layer X passes near zero and a percentage says little
    (30 / 200 Ω·m at 50 Hz: +72 and −150 %, 0.5 and 0.7 % of $\lvert Z\rvert$).

    **Instead:** use the default `sommerfeld` for numbers and for networks.

    ??? note "Details and audit trail"

        The 80-house radial network reads +50 % at 50 Hz; the default
        `sommerfeld` agrees with a refined discretisation to 1e-3 for the
        5-house radial network and 4e-5 for the 80- and 100-house ones. At
        50 Hz `carson_series` is no closer than `perfect_mirror` for the
        10-house radial network, the 30-house star and the 80- and 100-house
        radial networks, but closer for the 5-house radial network (+31 %
        against +45 %; audits W3B-02, W3R2B-03). The error changes with the
        geometry, so a geometry change can move the two models in opposite
        directions (the 100-house star across the cabinet fix: +1.2 %
        against −3.5 %). Under `carson_series` the stretch rule of tilted
        pairs (audit W1R3-07) moves generated networks by up to 3e-7 (the
        10-house star with 5 small and 2 medium sites 2.8e-7, the 80-house
        radial network 3.4e-8; the 30-house star and radial networks are
        bit-identical; audit W3B-07).

- **`perfect_mirror`** is a frequency-independent diagnostic baseline, not
  a model of buried conductors below 1 kHz.

    **How large:** across the soil surface its additive image has no
    physical basis (a lead 1 m above a PEN 0.7 m deep: 2.28 / 2.77 times
    the mutual reactance of `sommerfeld` at 50 Hz / 1 kHz), and such a
    solve warns.

    **Instead:** use the default `sommerfeld` for numbers.

- **Sommerfeld segment rules.** Under `sommerfeld` the self term of every
  segment is integrated exactly in one dimension and close pairs along
  their line of closest approach. Pairs of long segments that are not
  close keep a composite 16×16 rule (pieces of a quarter skin depth, at
  most 512 per segment, then a `SommerfeldResolutionWarning`). The spectral
  quadrature resolves the most distant points of a conductor up to
  2^17 · 2π (z + z′)/30 — 38 km for a conductor at 0.7 m, 33 km from a rod
  head at 0.5 m to a junction at 0.7 m.

    **How large:** the self terms are within 1.1e-9 of a refined rule from
    1 m and 0.01 skin depths to 3 km (up to 3.4e-9 in high-contrast soils),
    close pairs within about 4e-8. A longer conductor than the spectral
    range warns (`SommerfeldResolutionWarning`) and is not converged (a
    lumped 100 km conductor solves in 10.6 s but warns).

    **Instead:** treat a result that carries
    [`SommerfeldResolutionWarning`](warnings.md#sommerfeldresolutionwarning)
    as not converged.

    ??? note "Details and audit trail"

        The segment rules are user decision Q34: within 1.1e-9 of a refined
        rule from 1 m and 0.01 skin depths to 3 km for the soils tested
        (100, 1000, 30 over 1000 and 300/50/2000 Ω·m; up to 3.4e-9 in
        high-contrast soils: 10 over 10 000 Ω·m, 1.8e-9 under a 0.3 m top
        layer; independent references, audits W3B-01, W3R2B-08), close
        pairs within about 4e-8 (3.5e-8 for 1 m wires 1 mm apart in 30 over
        1000 Ω·m at 1 kHz), continuous in the length. The spectral range is
        audit W3B-10. Two long close conductors (two lumped cables 1 m
        apart) cost a few seconds (1.2 / 4.8 s at 1 / 5 km).

- **Cost of the Sommerfeld assembly** grows with the number of segment
  pairs and frequencies. The default `sommerfeld_assembly="tabulated"`
  shares one table of the spectral integral per pair of depth groups and
  frequency (17–25× less CPU than the per-pair rule on TN networks of 8
  and 30 houses); blocks of fewer than 64 sub-segment pairs and
  conductors in the surface plane keep the per-pair rule (`"exact"`),
  whose cost grows with every pair.

- **Skin effect** is opt-in (`resistance_model="skin"`, solid round
  conductors); the proximity effect between conductors is not modelled.

- **Concentric cables** are read only with the marker: a thinner conductor
  parallel inside a conductor with `conductor_type="cable_shield"` is its
  core and couples at the shield radius, at every axial offset (so a shield
  of several conductors and a cable in sections add up); the shield has no
  internal inductance of a solid wire. The skin effect of a shield (a tube)
  is not modelled (`resistance_model="skin"` raises for a shield); a
  three-core cable in one shield is three cores at the shield radius each.

    **Instead:** mark the shield with `conductor_type="cable_shield"`; any
    two other conductors drawn on one axis are separate cables touching each
    other.

    ??? note "Details and audit trail"

        The marker and the coupling at the shield radius are user decisions
        Q32 and Q33. Any two other conductors drawn on one axis are separate
        cables touching each other; their sub-pieces add up to the lumped
        pair. Two unmarked cables in *sections* couple as filaments on the
        axis between sections that do not overlap, and a core tilted against
        the shield axis, or crossing it, is read the same way at any angle
        and in pieces of any length (they add up to the lumped pair within
        3e-12; audits W1R2-01, W1R3-01). Under `carson_series` a tilted pair
        that comes close within its overlap is tiled per stretch, so a
        lumped pair and its pieces add up within 8e-6 of the loop reactance
        (audit W1R3-07; 5.2e-2 apart before at 4e-2 rad); a pair whose
        distance stays above 30 times its change keeps the mid-point value
        (within 5e-5 of that entry).

## Post-processing and export

- **EN 50522 permissible touch voltage** (EN 50522:2022) is interpolated in
  Table B.4 for fault durations from 50 ms to 10 s and clamped to 725 V
  below 50 ms; every duration beyond 10 s, including an uncleared fault
  (`math.inf`), gets 80 V (the curve of Figure 8 ends at 10 s), so the value
  steps from 85 V at 10 s to 80 V just above. The log-log interpolation
  between the table values, the constant value below 50 ms and the 80 V
  immediately above 10 s are choices of groundfield; the standard allows 80 V
  for current durations considerably longer than 10 s. The limits are given
  for AC up to 60 Hz, not for higher frequencies.

- **Touch-voltage envelope** samples 24 equally spaced directions around
  the electrode's footprint and nine feet on the arc around every corner of
  the footprint's convex hull (`corners=True`), a proxy for touched parts
  that are not known. Re-entrant corners of a non-convex outline get no
  corner feet; there the equally spaced directions apply. Up to the final
  documentation pass of 2026.11.0 the directions alone were sampled, and
  they miss the corners of a non-square grid: a 60 m × 40 m grid read
  11 … 27 % low (case study E03; `corners=False` reproduces it). With the
  corner feet every probed outline (rectangles from 1 cm to 10 km, rotated,
  L- and U-shaped outlines, stars, at the origin and at projected
  coordinates) lies within 0.001 % of dense sampling. It
  samples nothing inside the footprint unless asked: `interior="meshes"`
  adds the centres of the meshes of grids, of rings and of the generated
  mesh foundations (bonded wires, one per wire line), `interior=True` also
  the inside of a closed polyline. The modes cannot see buildings.

    **Instead:** define the accessible metal parts with
    `touch_voltage_at_part` where they are known; use the interior modes
    where the inside is accessible open ground (a substation yard), not for
    foundations or a ring around a housing or a mast.

- **Touch points** (`touch_voltage_at_part`) take the part's potential
  from the electrode or junction it is bonded to.

    **Instead:** a part bonded to a point along a distributed conductor
    between two nodes needs a junction there.

- **Reduced models.** The standard form is a fixed ansatz; a vector fit
  belongs to one soil (`rho_at_fit`); passivity is checked from 0 Hz to
  twice the highest fitted frequency only.

    **Instead:** check `max_relative` (warning above 5 %,
    [`RhoFStandardQualityWarning`](warnings.md#rhofstandardqualitywarning)).

## Generators and OSM

- **Foundation outline.** By default a footprint becomes its oriented
  minimum bounding rectangle; `foundation_outline="polygon"` follows the
  outline (ring-style specs only). Outlines smaller than 1 m are widened
  with a warning. Every `building=*` object is a footprint unless excluded
  with `exclude_building_tags`. A rectangle is one owner per side and so is
  a building outline (one owner per straight side): a rectangular outline
  equals the same rectangle given by its size. The connection point of a
  rectangular foundation is the start of its local −y side, a corner (also
  at multiples of 90°, which are exact rotations), that of an outline its
  first vertex; conductors attached by name and
  `anchor="connection_point"` use it. The generators end their cables and
  service drops at the point of the foundation nearest to each conductor
  instead.

    ??? note "Details and audit trail"

        One owner per side is user decision Q38 for rectangles and user
        decisions Q30 and Q44 for building outlines. The twelve outlines of
        the tutorial T06 layout moved by at most −0.004 % each with that
        decision, the layout with an AP1-like station by −0.03 … −0.40 %.
        The nearest-point rule of the generators is user decision Q41.

- **Generated service drops** are straight conductors from the closest
  point of the feeding cable to the closest point of the building's
  foundation (horizontal at the PEN depth in `TnNetworkGenerator`). Drops
  keep the shortest connection and are not routed around foundations, so a
  drop to a house behind another runs 0.2 m above that house's side wire
  (PEN 0.6 m, foundations 0.8 m). The field model has no inductive coupling
  between a drop and an electrode; a bare PEN couples through the soil.

    **How large:** moved 1 m aside as a whole, those drops change
    $\lvert Z\rvert$ by at most 0.006 % with an insulated PEN and by up to
    −0.40 % with a bare one (default grids of 30 and 150 houses, 50 Hz and
    1 kHz, `carson_series` and `sommerfeld`).

    ??? note "Details and audit trail"

        A cable parallel to the facing side meets it at the corner where
        that side's wire starts (the tie rule). A building that a cable of
        its feeding path crosses is joined to it and fed by it without a
        drop (radial: any trunk; star: the main that crosses it, whose
        cabinet then feeds it), and no drop runs along a cable farther than
        one minimum section (1 cm; "along" means both ends of a cable
        section within 1 cm of the drop's line, so a drop that leaves a node
        at a small angle to a cable and stays within 1 cm of it only over
        part of the section keeps its route; a foundation that touches the
        end node of its cable from beyond is tapped 1 cm before the node and
        its drop shares that 1 cm).

        The shortest connection is user decision Q42: since the contact lies
        at the corner of the side facing the cable, a drop to a house behind
        another runs over that house's side wire — with the cabinets per
        building group 0 … 100 % of the drops of the default grids of 10 to
        200 houses (star, 30 houses: all 20 drops, 5 m each over the
        middle-row house next to the main, 100 m; star 50, 150, 200: none;
        radial 150: 87 of 140, 1 805 m).

        Every site with a horizontal earth electrode — foundation,
        `RingElectrodeSpec` circle, strip — is met at its nearest point
        (Q41, Q43); only sites with rods alone keep the head of their first
        rod. A house whose horizontal electrode touches or crosses the
        substation's (e.g. 10 m houses 5 m from the default 4 m ring) gets a
        drop of no length: the star topology feeds it from its main instead
        (drops of 2.39 / 1.61 m in the touching / crossing cases of audit
        W1B), the radial topology raises and names both sites.

        The following values were measured before user decisions Q22, Q35
        and Q43 (see the release notes for the change they bring): with an
        isolated PEN the end of a drop changes the resistive model only
        through its length (radial default grid with 2 ring houses, 50 Hz:
        −0.025 %); the joints and the star reassignment of user decision
        Q41 move it by −0.12 … +0.13 % (star 50 houses −0.117 %, radial
        30 / 50 houses +0.118 / +0.125 %). A galvanic (bare) PEN leaks along
        its drops, so their route moves its earthing too (the radial default
        grid with 2 ring houses, 50 Hz: Re +7.8 % against −0.025 %
        isolated). The inductive coupling of drops and cables depends on
        where the drops end: with a Neumann PEN at 1 kHz (seed 1, default
        grid, `sommerfeld` default and `carson_series`) the reactance moved
        by −3.1 … +16.3 % (star) and −8.6 … +37.7 % (radial) between the
        anchor corner and the nearest point, and lies −10.8 … +14.0 % from
        drops to the centre as in 0.15.0 (12 m × 8 m ring houses
        +5.7 … +14.0 %; default 10 m ring houses: star +1.2 … +2.1 % for the
        30-house network — the networks of 1 … 5 houses have no drop, all on
        the main, and move by +0.6 … +10.4 % through the joint and the Q38
        owner —, radial −10.8 … −1.1 %).

        A layout cable is joined to the substation and to every cabinet
        whose closed earth electrode it passes through, not only at its
        ends; a cable through a house foundation is not joined to it (the
        house keeps its drop, of no length in plan there).
        `LvNetworkLayout.plot(world=...)` draws the drops as built; without
        a world it draws the layout's stubs (centroid to tap).

- **Cabinets per building group.** The star topology groups the buildings
  by bearing around the substation and puts each cabinet on the ray
  through its group's centroid, 1 m beyond the group; a cabinet that would
  stand there farther than `CabinetConfig.max_far_end_gap_m` (20 m) from
  its houses stands on the ray through the group's far-end building
  instead. The threshold is a step, and the results jump where a group
  crosses it. The houses share their group's main (a tree), so results of
  default `TnNetworkGenerator` networks depend on this topology choice.

    **How large:** with the house columns of the 50-house grid 32.0 /
    32.2 m apart one cabinet moves 141.8 m, the drops by −19 %, the input
    resistance at 50 Hz by −0.14 % beyond the smooth trend and, with an
    inductive PEN, the reactance at 1 kHz by −21.6 / −18.9 %
    (`carson_series` / `sommerfeld`). With an inductive PEN the network
    reactance at 1 kHz is +55 … +64 % above the former cabinet strip with
    its parallel drops.

    **Instead:** read per cabinet which rule placed it and its distance on
    the centroid ray (`PlannedSite.cabinet_rule`,
    `PlannedSite.centroid_ray_gap_m`) to see where a group crosses; a given
    `CabinetConfig.placement` fixes the cabinets.

    ??? note "Details and audit trail"

        The groups have equal sizes, starting from the widest gap. A group
        of about 180°, e.g. 10 houses and one small commercial building,
        would put its cabinet 50.4 m from its houses on the centroid ray.
        The threshold is a step, not a separation of two populations (kept
        for 2026.11, user decision D7): groups lie on both sides of it — on
        the centroid ray the groups of the default 50-house grid stand
        8.8 … 12.8 m from their houses (a wide group there, 206 … 341°,
        still has drops up to 113 m to its outer houses), those of the
        100-house grid 10.05 … 23.01 m (15 / 20 / 25 m put four / two / none
        of its five groups on the far-end ray), and over the 80 AP1 mixes
        the 118 groups beyond 20 m stand 20.21 … 53.56 m from their houses
        while the largest gap kept is 18.84 m. The 100-house grid across
        22.95 m moves two cabinets by 65.6 m (X at 1 kHz +1.5 / −3.1 %), and
        80 houses with 5 medium commercial buildings (a group at 20.21 m)
        move one by 31.4 m when the threshold is 20.5 m (X +1.5 / +1.1 %).

        A single group around the substation (one cabinet for a row through
        it) has its cabinet on one side only. A cabinet whose electrodes
        would come closer than `end_clearance_m` to another site raises (3
        of 100 random 200-house layouts 12 m apart); a given
        `CabinetConfig.placement` avoids it. The +55 … +64 % of the tree
        topology are the default star of 30 houses (`sommerfeld` /
        `carson_series`). Planning 8 000 default star houses takes about
        14 s (6.9 s with the former strip). Audits W1R2-02, W1R2-04.

- **Measurement leads** of the in-line set-up are laid side by side; their
  mutual inductance depends on the logarithm of that spacing, which is a
  modelling choice, not a measured value.

- **Overpass** answers are capped at 16 MiB; live queries need network
  access (tests and tutorials use stored answers).

- **Service drops of one tap.** The service drops that leave one tap in
  one direction lie side by side at the touching distance, as cables in one
  trench; a wider spacing is not modelled.

    **How large:** 5 cm apart the 5-house radial network's X at 1 kHz is
    12.5 / 14.6 % lower (`carson_series` / `sommerfeld`).

    ??? note "Details and audit trail"

        The touching distance is user decision D9. Drops that are not
        exactly parallel (placement jitter) lie along one common normal,
        and a drop that would come closer than touching to a drop of a row
        joins it, also a drop of a tap 1 … 4 cm away on the same trunk. No
        generated network reports an overlap in `diagnose()`, also with
        `jitter_m` 0 … 0.1 m (audit W3R2B-01). A drop of a row starts up to
        (n − 1)/2 touching distances off its tap (2 cm in a row of five).
        With a bare PEN, `diagnose()` lists those starts against the
        substation ring (the 10-house radial network without an engine: 9
        "interpenetrating" pairs at 0.5 … 5.0 mm; with an engine the ring is
        the polygon of its segments, and most of them cross or touch it) and
        the row neighbours as "close". With the default line kernel, and
        without an engine, all of these are information; with
        `kernel="point"` the "interpenetrating" and "close" pairs are
        warnings (audit W3R2B-07).

- **Ties of the star topology under placement jitter.** Two ties of the
  10-house star move its reactance by steps.

    **How large:** from about 1e-7 m of jitter the cabinet main joins
    `residential_4` at another foundation wire (−0.24 % at 1 kHz), and from
    1e-6 m it runs to the other side (−x → +x, −11.8 % `carson_series`,
    −12.1 % `sommerfeld`).

    **Instead:** expect these steps in a Monte Carlo study over the jitter.

## Diagnostics and problem size

- **Problem size.** More segments or nodal unknowns than the engine's
  limit (`Engine.max_segments`, default `HARD_LIMIT` = 20 000) raise
  [`ResourceLimitError`](warnings.md#resourcelimiterror) before any
  allocation; the dense system grows like $N^2$ in memory and work per
  excitation. The notice that a solve may take minutes comes from
  `Engine.solve` (not from `solve_mutual_*`, which enforce the limit but
  emit no notice) from `Engine.warn_segments` on (default `SOFT_LIMIT` =
  5 000); it is not checked against `max_segments`, so a notice size above
  the hard limit never shows.

    **Instead:** raise the limit per engine to solve a larger world on
    purpose.

- **Touching electrodes.** `diagnose` reports wires of different
  electrodes that are closer than five times the sum of their radii, but
  not two electrodes that meet at a common segment end point (for example
  a rod through a node of a separate grid).

    **Instead:** metal in contact is one galvanic cluster: bond such
    electrodes with a conductor.

- **Aliases.** `cim`, `bem` and `image_nlayer` run `image` and `mom`;
  comparing them with their targets adds no independent information.
