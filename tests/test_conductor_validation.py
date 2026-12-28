"""Validation of conductor inputs (review pass 10, findings 10.43, 10.67)."""

from __future__ import annotations

import math
import warnings

import pytest

import groundfield as gf
from groundfield.conductors import Conductor


def _world():
    w = gf.create_world(soil=gf.HomogeneousSoil(resistivity=100.0))
    gf.create_electrode(w, "rod", name="a", position=(0.0, 0.0, 0.5), length=2.0)
    gf.create_electrode(w, "rod", name="b", position=(20.0, 0.0, 0.5), length=2.0)
    return w


@pytest.mark.finding("10.67")
@pytest.mark.parametrize("value", [0.0, -50e-6, math.nan, math.inf])
def test_nonpositive_or_nonfinite_cross_section_raises(value: float) -> None:
    """v0.15.0: 0 -> ZeroDivisionError at solve, negative -> active element."""
    with pytest.raises(ValueError, match="cross_section"):
        gf.create_conductor(_world(), start="a", end="b", cross_section=value)


@pytest.mark.finding("10.67")
def test_cross_section_in_mm2_warns() -> None:
    """cross_section=50 (mm² meant) was a silent ideal short of 6.7 nΩ."""
    from groundfield.conductors import CrossSectionUnitWarning

    with pytest.warns(CrossSectionUnitWarning, match="mm²") as caught:
        gf.create_conductor(_world(), start="a", end="b", cross_section=50.0)
    [unit] = [w for w in caught if w.category is CrossSectionUnitWarning]
    assert unit.filename == __file__  # the user's line, not pydantic's
    with warnings.catch_warnings():
        warnings.simplefilter("error", CrossSectionUnitWarning)
        gf.create_conductor(_world(), start="a", end="b", cross_section=50e-6)


@pytest.mark.parametrize(
    ("setting", "ideal", "real"),
    [
        (
            {"lumped_series_resistance_ohm": 10.0},
            {"cross_section": None},
            {"cross_section": "from_radius"},
        ),
        (
            {"inductance_model": "neumann"},
            {"cross_section": None},
            {"cross_section": "from_radius"},
        ),
        (
            {"inductance_model": "neumann", "cross_section": "from_radius"},
            {"lumped_series_resistance_ohm": 1e-6},
            {"lumped_series_resistance_ohm": 1e-5},
        ),
    ],
    ids=["resistance", "inductance", "inductance without losses"],
)
def test_impedance_of_an_ideal_bond_warns(setting, ideal, real) -> None:
    """It has no effect: the solver joins the two ends of the conductor to one node."""
    from groundfield.utils import InertConfigurationWarning

    drop = []
    for more, expected in ((ideal, 1), (real, 0)):
        world = _world()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            gf.create_conductor(world, name="ab", start="a", end="b", **setting, **more)
        inert = [w for w in caught if w.category is InertConfigurationWarning]
        assert len(inert) == expected
        for warning in inert:
            text = str(warning.message)
            assert "'ab'" in text and next(iter(setting)) in text
            assert warning.filename == __file__  # the user's line, not pydantic's
        listed = [f.subjects for f in gf.diagnose(world).by_category("inert")]
        assert listed == [("ab",)] * expected

        gf.create_source(world, attached_to="a", magnitude=1.0)
        result = world.solve(gf.create_engine(frequencies=[1000.0]))
        near, far = (result.electrode_potentials[name][0] for name in "ab")
        drop.append(abs(near - far))
    assert drop[0] == pytest.approx(0.0, abs=1e-9)
    assert drop[1] > 0.05


def test_a_conductor_of_zero_length_has_no_inductance_to_lose() -> None:
    """A rod and a strip that start at one point: nothing to warn about."""
    world = gf.create_world(soil=gf.HomogeneousSoil(rho=100.0))
    top = (0.0, 0.0, 0.5)
    gf.create_electrode(world, "rod", name="a", position=top, length=2.0)
    gf.create_electrode(world, "strip", name="b", start=top, end=(9.0, 0.0, 0.5))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for name, section in (("bond", None), ("lead", "from_radius")):
            gf.create_conductor(
                world,
                name=name,
                start="a",
                end="b",
                cross_section=section,
                inductance_model="neumann",
            )
    assert gf.diagnose(world).by_category("inert") == []


@pytest.mark.finding("10.67")
@pytest.mark.parametrize("field", ["resistivity", "wire_radius"])
@pytest.mark.parametrize("value", [math.inf, math.nan])
def test_nonfinite_material_values_raise(field: str, value: float) -> None:
    """v0.15.0: resistivity=inf -> LinAlgError at solve."""
    kw = dict(name="c", start=(0.0, 0.0, 0.5), end=(1.0, 0.0, 0.5), cross_section=50e-6)
    kw[field] = value
    with pytest.raises(ValueError, match=field):
        Conductor(**kw)


@pytest.mark.finding("10.67")
def test_nonfinite_end_point_raises() -> None:
    with pytest.raises(ValueError, match="end"):
        Conductor(name="c", start=(0.0, 0.0, 0.5), end=(math.nan, 0.0, 0.5))


@pytest.mark.finding("10.43")
@pytest.mark.parametrize("coupling", ["isolated", "galvanic"])
def test_ideal_distributed_conductor_raises_with_parameter_name(coupling: str) -> None:
    """v0.15.0: LinAlgError: Singular matrix at solve time.

    A lumped resistance does not help without a ``cross_section``, and the message must
    not call it too small.
    """
    for resistance in (None, 10.0):
        with pytest.raises(ValueError, match="cross_section is None, which makes it"):
            gf.create_conductor(
                _world(),
                start="a",
                end="b",
                discretize_segment_length=5.0,
                coupling_to_soil=coupling,
                lumped_series_resistance_ohm=resistance,
            )


@pytest.mark.finding("10.43")
def test_finite_distributed_conductor_still_solves() -> None:
    w = _world()
    gf.create_conductor(
        w, start="a", end="b", cross_section=50e-6, discretize_segment_length=5.0
    )
    gf.create_source(w, attached_to="a")
    res = w.solve(gf.create_engine(backend="image", segment_length=0.5))
    assert math.isfinite(res.cluster_impedance("a")[0].real)
