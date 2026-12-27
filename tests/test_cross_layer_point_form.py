"""Point form of the cross-layer path with horizontal wires (ADR-0007, 10.28).

On the cross-layer path of a two-layer soil (a wire reaches the interface
h_1) the point form of the reaction matrix — ``kernel="point"`` of the image
and the ``mom`` family, the only form of ``mom`` up to 2026.11.0 — averages the
layered correction on the diagonal over three nodes per segment. Up to
2026.11.0 the nodes lay on a vertical line whatever the segment's
orientation: beside a horizontal wire they left the soil or crossed h_1 (a rod
through h_1 = 1.2 m with a 20 m strip at 0.8 m, 300/50 Ohm m, ds = 2 m:
-19.37 Ohm against 9.62 Ohm with the line kernel), and the solve refused such a
wire. Since the solver comparison of
2026-12 the nodes lie on the segment. A wire closer to h_1 than 0.1 segment
lengths raises :class:`BackendCapabilityError` naming the line kernel: its nodes
stand too far apart for its own image in the interface. Rods, cut at h_1, are
unaffected; the line kernel integrates every case exactly.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

import groundfield as gf
from groundfield.solver._guards import PointKernelInterfaceWarning
from groundfield.solver.registry import BackendCapabilityError

_FINDING = pytest.mark.finding("10.28")


def _rod_and_strip(strip_depth: float) -> gf.World:
    w = gf.create_world(soil=gf.TwoLayerSoil(rho_1=300.0, rho_2=50.0, h_1=1.2))
    gf.create_electrode(w, "rod", name="rod", position=(0.0, 0.0, 0.0), length=3.0)
    gf.create_electrode(
        w,
        "strip",
        name="strip",
        start=(5.0, 0.0, strip_depth),
        end=(25.0, 0.0, strip_depth),
    )
    gf.create_conductor(w, name="link", start="rod", end="strip")
    gf.create_source(w, attached_to="rod", magnitude=1.0)
    return w


def _ring_below_interface(below: float) -> gf.World:
    w = gf.create_world(soil=gf.TwoLayerSoil(rho_1=100.0, rho_2=1000.0, h_1=2.0))
    gf.create_electrode(
        w, "ring", name="ring", center=(0.0, 0.0, 2.0 + below), radius=3.0
    )
    gf.create_source(w, attached_to="ring", magnitude=1.0)
    return w


def _solve(world: gf.World, **engine_kw):
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        result = world.solve(gf.create_engine(**engine_kw))
    hits = [r for r in rec if issubclass(r.category, PointKernelInterfaceWarning)]
    return result, hits


_ENGINES = [
    {"backend": backend, "kernel": "point"}
    for backend in ("image", "mom", "mom_sommerfeld")
]


@_FINDING
@pytest.mark.parametrize("engine_kw", _ENGINES)
def test_point_form_rejects_a_horizontal_wire_beside_the_interface(
    engine_kw: dict,
) -> None:
    """A strip 5 cm above h_1 with 2 m segments (0.025 segment lengths)."""
    # docb item, audit round 2
    with pytest.raises(BackendCapabilityError, match="0.1 segment lengths") as info:
        _solve(_rod_and_strip(1.15), segment_length=2.0, **engine_kw)
    assert "kernel=None or 'line'" in str(info.value)
    assert "electrode 'strip', segment at z = 1.15 m" in str(info.value)


@_FINDING
@pytest.mark.parametrize("engine_kw", _ENGINES)
def test_point_form_solves_a_horizontal_wire_near_the_interface(
    engine_kw: dict,
) -> None:
    """The strip 0.4 m above h_1 (0.2 segment lengths): -19.37 instead of 9.62 Ohm.

    The value of v0.15.0; 2026.11.0 refused the world.
    """
    # docb item, audit round 2
    result, hits = _solve(_rod_and_strip(0.8), segment_length=2.0, **engine_kw)
    assert not hits
    line, _ = _solve(_rod_and_strip(0.8), segment_length=2.0)
    expected = line.input_impedance()[0].real
    assert result.input_impedance()[0].real == pytest.approx(expected, rel=0.03)


@_FINDING
@pytest.mark.parametrize("engine_kw", _ENGINES[:2])
def test_point_form_beyond_the_matrix_budget(monkeypatch, engine_kw: dict) -> None:
    """The evaluation in row blocks takes the nodes on the strip as well."""
    from groundfield.solver import _kernels

    world = _rod_and_strip(0.8)
    kept = _solve(world, segment_length=2.0, **engine_kw)[0].input_impedance()[0]
    monkeypatch.setattr(_kernels, "MATRIX_BUDGET_BYTES", 0)
    blocks = _solve(world, segment_length=2.0, **engine_kw)[0].input_impedance()[0]
    assert blocks == pytest.approx(kept, rel=1e-10)


@_FINDING
def test_line_kernel_solves_the_same_worlds() -> None:
    # docb item, audit round 2
    for depth in (0.1, 0.8):
        result, hits = _solve(_rod_and_strip(depth), segment_length=2.0)
        assert not hits
        assert 9.0 < result.input_impedance()[0].real < 12.0


@_FINDING
@pytest.mark.parametrize("ds", [0.5, 0.25])
def test_point_form_of_a_ring_below_the_interface(ds: float) -> None:
    """Ring 0.2 m below h_1: -16.7 % at ds = 0.5 m and -2.1 % at 0.25 m before."""
    # docb item, audit round 2
    world = _ring_below_interface(0.2)
    result, hits = _solve(world, segment_length=ds, kernel="point")
    assert not hits
    expected = _solve(world, segment_length=ds)[0].input_impedance()[0].real
    assert result.input_impedance()[0].real == pytest.approx(expected, rel=0.025)


@_FINDING
def test_rods_through_the_interface_are_unaffected() -> None:
    """Vertical segments cut at h_1: the rule is their own extent."""
    # docb item, audit round 2
    w = gf.create_world(soil=gf.TwoLayerSoil(rho_1=100.0, rho_2=1000.0, h_1=1.0))
    gf.create_electrode(w, "rod", name="g0", position=(0.0, 0.0, 0.5), length=3.0)
    gf.create_electrode(w, "rod", name="g1", position=(6.0, 0.0, 0.0), length=1.005)
    gf.create_conductor(w, name="b", start="g0", end="g1")
    gf.create_source(w, attached_to="g0", magnitude=1.0)
    for kw in _ENGINES[:2]:
        result, hits = _solve(w, segment_length=0.5, **kw)
        assert not hits
        assert np.isfinite(result.input_impedance()[0].real)


@_FINDING
def test_mutual_matrix_point_form_is_guarded_too() -> None:
    # docb item, audit round 2
    from groundfield.solver.mutual import solve_mutual_matrix

    w = _rod_and_strip(1.15)
    engine = gf.create_engine(segment_length=2.0, kernel="point")
    with pytest.raises(BackendCapabilityError, match="0.1 segment lengths"):
        solve_mutual_matrix(w, engine, ["rod"])
    # 0.4 m above h_1 the nodes on the strip give the value of the line kernel
    w = _rod_and_strip(0.8)
    point = solve_mutual_matrix(w, engine, ["rod"])[0, 0]
    line = solve_mutual_matrix(w, gf.create_engine(segment_length=2.0), ["rod"])[0, 0]
    assert point.real == pytest.approx(line.real, rel=0.03)


@_FINDING
@pytest.mark.parametrize("kernel", ["point", "line"])
def test_no_physical_interface_nothing_to_check(kernel: str) -> None:
    """TwoLayerSoil(rho, rho, h): wires are not cut at h, the result is homogeneous.

    The guard must not mistake the absent interface for one (the rod's
    segments straddle h = 2.15 m), neither in Engine.solve nor in
    solve_mutual_matrix, which cut such soils at h up to audit round 2.
    """
    # docb item and audit A2S-07
    from groundfield.solver.mutual import solve_mutual_matrix

    def world(soil) -> gf.World:
        w = gf.create_world(soil=soil)
        gf.create_electrode(w, "rod", name="r", position=(0.0, 0.0, 0.3), length=6.0)
        gf.create_source(w, attached_to="r")
        return w

    equal = world(gf.TwoLayerSoil(rho_1=100.0, rho_2=100.0, h_1=2.15))
    hom = world(gf.HomogeneousSoil(rho=100.0))
    engine = gf.create_engine(segment_length=0.5, kernel=kernel)
    result, hits = _solve(equal, segment_length=0.5, kernel=kernel)
    assert not hits
    z_hom = engine.solve(hom).cluster_impedance("r")[0]
    assert result.cluster_impedance("r")[0] == pytest.approx(z_hom, rel=1e-14)
    z_mutual = solve_mutual_matrix(equal, engine, ["r"])[0, 0]
    assert z_mutual == pytest.approx(
        solve_mutual_matrix(hom, engine, ["r"])[0, 0], rel=1e-13
    )


# ---------------------------------------------------------------------
# Audit A3S-02: the same guard above the interface (series path)
# ---------------------------------------------------------------------
#
# With every segment above h_1 no electrode reaches the interface and the
# point form takes the Tagg/Sunde image of a segment in the interface as a
# point source 2(h_1 - z) away. For a horizontal wire just above h_1 the image
# *line* runs much closer to the wire than that point: a ring r = 3 m
# (ds = 0.5 m) 1 um / 1 mm / 1 cm / 5 cm above h_1 = 5 m read -1931 / -945 /
# -57.9 / 21.2 Ohm (line kernel 4.18 / 4.77 / 15.4 / 28.0 Ohm) with the point
# kernel, mom, mom_sommerfeld (two and three layers) and solve_mutual_matrix,
# also in 0.15.0; mom had no other kernel up to 2026.11.0. The guard now
# applies on both sides of the interface.


def _ring_above_interface(
    dz: float, rho: tuple[float, float] = (1000.0, 30.0), three: bool = False
) -> gf.World:
    if three:
        soil = gf.MultiLayerSoil(
            layers=[
                gf.SoilLayer(rho=rho[0], h=5.0),
                gf.SoilLayer(rho=rho[1], h=2000.0),
                gf.SoilLayer(rho=1.01 * rho[1]),
            ]
        )
    else:
        soil = gf.TwoLayerSoil(rho_1=rho[0], rho_2=rho[1], h_1=5.0)
    w = gf.create_world(soil=soil)
    gf.create_electrode(
        w, "ring", name="e", center=(0.0, 0.0, 5.0 - dz), radius=3.0, wire_radius=0.005
    )
    gf.create_source(w, attached_to="e", magnitude=1.0)
    return w


_POINT_FORMS = [
    *((engine_kw, "kernel=None or 'line'", False) for engine_kw in _ENGINES),
    (_ENGINES[2], "kernel=None or 'line'", True),
]


def _ring_value(dz: float, engine_kw: dict, three: bool = False, **kw):
    return _solve(
        _ring_above_interface(dz, three=three, **kw), segment_length=0.5, **engine_kw
    )


@_FINDING
@pytest.mark.parametrize("dz", [1e-6, 1e-3, 1e-2, 0.1])
@pytest.mark.parametrize(("engine_kw", "names", "three"), _POINT_FORMS)
def test_point_form_rejects_a_horizontal_wire_just_above_the_interface(
    dz: float, engine_kw: dict, names: str, three: bool
) -> None:
    """-1931 / -945 / -57.9 Ohm at 1 um / 1 mm / 1 cm (line kernel 4.18 / 4.77 / 15.4)."""
    # audit A3S-02
    with pytest.raises(BackendCapabilityError, match="0.387 segment lengths") as info:
        _ring_value(dz, engine_kw, three)
    assert names in str(info.value)
    assert "electrode 'e'" in str(info.value)


@_FINDING
@pytest.mark.parametrize("dz", [1e-6, 1e-2])
def test_mutual_matrix_point_form_is_guarded_above_the_interface(dz: float) -> None:
    # audit A3S-02
    from groundfield.solver.mutual import solve_mutual_matrix

    w = _ring_above_interface(dz)
    with pytest.raises(BackendCapabilityError, match="0.387 segment lengths"):
        solve_mutual_matrix(
            w, gf.create_engine(segment_length=0.5, kernel="point"), ["e"]
        )
    Z = solve_mutual_matrix(w, gf.create_engine(segment_length=0.5), ["e"])
    assert Z[0, 0].real > 0.0


@_FINDING
@pytest.mark.parametrize(("dz", "warned"), [(0.2, True), (0.3, False)])
@pytest.mark.parametrize(("engine_kw", "names", "three"), _POINT_FORMS)
def test_point_form_warns_for_a_horizontal_wire_above_the_interface(
    dz: float, warned: bool, engine_kw: dict, names: str, three: bool
) -> None:
    """0.2 m above h_1 (0.4 L): -2.5 % against the line kernel, warned; 0.3 m (0.6 L): -2.2 %."""
    # audit A3S-02
    result, hits = _ring_value(dz, engine_kw, three)
    assert bool(hits) is warned
    if warned:
        assert "0.6 segment lengths" in str(hits[0].message)
    line, _ = _ring_value(dz, {"kernel": "line"})
    value = result.cluster_impedance("e")[0].real
    assert value == pytest.approx(line.cluster_impedance("e")[0].real, rel=0.03)


@_FINDING
@pytest.mark.parametrize("dz", [1e-6, 1e-3, 1e-2, 0.05])
@pytest.mark.parametrize(
    ("backend", "three"),
    [("image", False), ("mom", False), ("mom_sommerfeld", False)]
    + [("mom_sommerfeld", True)],
)
def test_line_kernel_solves_wires_just_above_the_interface(
    dz: float, backend: str, three: bool
) -> None:
    """Continuous through h_1: 4.1826 Ohm 1 um above, 4.1805 Ohm at h_1 (A3S-01).

    The current of a ring is uniform, so every backend gives the same value;
    the lower layer of the three-layer soil is 2 km thick.
    """
    # audit A3S-02
    result, hits = _ring_value(dz, {"backend": backend}, three)
    assert not hits
    value = result.cluster_impedance("e")[0].real
    assert value > 4.0
    image = _ring_value(dz, {})[0].cluster_impedance("e")[0].real
    assert value == pytest.approx(image, rel=1e-4)


@_FINDING
@pytest.mark.parametrize("engine_kw", _ENGINES[:2])
def test_rods_ending_just_above_the_interface_are_not_refused(engine_kw: dict) -> None:
    """A vertical segment keeps L/2 from h_1: the series-path guard never fires."""
    # audit A3S-02
    w = gf.create_world(soil=gf.TwoLayerSoil(rho_1=1000.0, rho_2=30.0, h_1=5.001))
    gf.create_electrode(
        w, "rod", name="r", position=(0.0, 0.0, 0.5), length=4.5, wire_radius=0.008
    )
    gf.create_source(w, attached_to="r", magnitude=1.0)
    result, hits = _solve(w, segment_length=0.5, **engine_kw)
    assert not hits
    assert result.cluster_impedance("r")[0].real > 150.0


@_FINDING
def test_the_message_names_the_conductor_knob_for_a_conductor_piece() -> None:
    """A sloped galvanic conductor ending 5 cm above h_1 (series path)."""
    # audit A3S-02 (self-check of the fix)
    w = gf.create_world(soil=gf.TwoLayerSoil(rho_1=1000.0, rho_2=30.0, h_1=2.0))
    gf.create_electrode(w, "rod", name="a", position=(0, 0, 0.5), length=1.0)
    gf.create_junction(w, name="j", position=(10.0, 0.0, 1.95))
    gf.create_conductor(
        w,
        name="c",
        start="a",
        end="j",
        cross_section=50e-6,
        discretize_segment_length=1.0,
        coupling_to_soil="galvanic",
    )
    gf.create_source(w, attached_to="a", magnitude=1.0)
    with pytest.raises(BackendCapabilityError, match="conductor 'c'") as info:
        _solve(w, segment_length=0.5, kernel="point")
    assert "Conductor.discretize_segment_length" in str(info.value)
    result, hits = _solve(w, segment_length=0.5)  # the line kernel solves it
    assert not hits and result.cluster_impedance("a")[0].real > 0.0
