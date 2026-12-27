"""Per-engine resource limit ``Engine.max_segments`` (finding 10.06, user decision Q17).

The hard problem-size limit of the segment backends (the number of leakage
segments and the size of the dense nodal system) was the process-wide
module constant :data:`groundfield.diagnostics.HARD_LIMIT` (20 000): a
world above it could only be solved by changing the constant for every
engine of the process. The user decided (2026-11-08, question Q17) that
the limit is adjustable per engine: ``Engine(max_segments=...)`` raises or
lowers it for one engine, is validated, recorded in the result metadata,
and honoured by :func:`~groundfield.diagnostics.diagnose`,
:func:`~groundfield.diagnostics.check_segment_budget`,
:func:`~groundfield.diagnostics.expected_segments` and every solve path,
``solve_mutual_*`` included; the module constants stay the defaults.

Every test here fails on the base (``1e587cc``) because the field does
not exist (``extra="forbid"``).

The soft notice (a ``UserWarning`` of every ``Engine.solve`` and an *info*
finding of ``diagnose`` that the solve may take minutes) stayed at the module constant
:data:`groundfield.diagnostics.SOFT_LIMIT` (5 000). User decision Q31
(2026-11-08): ``Engine(warn_segments=...)`` sets it per engine, ``None``
reads the constant at call time, no cross-check against ``max_segments``.
The tests of that section fail on ``bbaea9f`` for the same reason.
"""

from __future__ import annotations

import tracemalloc
import warnings

import numpy as np
import pytest

import groundfield as gf
from groundfield import diagnostics
from groundfield.diagnostics import (
    ResourceLimitError,
    check_budget_ok,
    check_segment_budget,
    expected_segments,
)

pytestmark = pytest.mark.finding("10.06")

#: A 5 m ring at ds = 0.5 m: 63 segments.
N_RING = 63


def _ring_world(*, source: bool = True) -> gf.World:
    w = gf.create_world(soil=gf.HomogeneousSoil(rho=100.0))
    gf.create_electrode(w, "ring", name="g1", center=(0.0, 0.0, 0.7), radius=5.0)
    if source:
        gf.create_source(w, attached_to="g1", magnitude=1.0)
    return w


def _two_rings() -> gf.World:
    w = gf.create_world(soil=gf.TwoLayerSoil(rho_1=300.0, rho_2=60.0, h_1=4.0))
    for name, x in (("a", 0.0), ("b", 30.0)):
        gf.create_electrode(w, "ring", name=name, center=(x, 0.0, 0.7), radius=5.0)
    return w


def _engine(**kw: object) -> gf.Engine:
    return gf.Engine(segment_length=0.5, frequencies=[50.0], **kw)


def _solve(world: gf.World, engine: gf.Engine) -> gf.FieldResult:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return engine.solve(world)


# ---------------------------------------------------------------------
# The field
# ---------------------------------------------------------------------


def test_max_segments_is_a_validated_engine_field() -> None:
    """Default ``None`` (the module constant); positive integers only."""
    # user decision Q17
    assert gf.Engine().max_segments is None
    assert gf.Engine(max_segments=50_000).max_segments == 50_000
    assert gf.create_engine(max_segments=123).max_segments == 123
    for bad in (0, -5, 2.5, "many", True):
        with pytest.raises(ValueError):
            gf.Engine(max_segments=bad)
    assert gf.Engine(max_segments=np.int64(5000)).max_segments == 5000
    engine = gf.Engine(max_segments=1000)
    with pytest.raises(ValueError):
        engine.max_segments = 0  # validated on assignment too
    assert engine.max_segments == 1000
    # JSON round trip; engine JSON written before the field existed loads
    # with the default.
    assert gf.Engine.model_validate_json(engine.model_dump_json()) == engine
    old = {k: v for k, v in gf.Engine().model_dump().items() if k != "max_segments"}
    assert gf.Engine.model_validate(old).max_segments is None
    # copies keep it
    assert engine.with_frequencies(50.0, 1000.0).max_segments == 1000
    assert engine.model_copy(update={"segment_length": 1.0}).max_segments == 1000


def test_the_refusal_of_long_bare_conductors_names_the_way_out() -> None:
    """``mom`` cuts their pieces at ``Engine.segment_length``, ``image`` does not."""
    w = gf.create_world(soil=gf.HomogeneousSoil(rho=100.0))
    for name, x in (("a", 0.0), ("b", 15e3)):
        gf.create_electrode(w, "rod", name=name, position=(x, 0, 0.8), length=2.0)
    gf.create_conductor(
        w,
        name="pen",
        start="a",
        end="b",
        cross_section=50e-6,
        coupling_to_soil="galvanic",
        discretize_segment_length=50.0,
    )
    gf.create_source(w, attached_to="a", magnitude=1.0)
    engine = gf.create_engine(backend="mom", segment_length=0.5)
    with pytest.raises(ResourceLimitError, match="Of these, 30000 are parts of bare"):
        w.solve(engine)
    # Sparser pieces would not help here, as they do where they alone are too many.
    few = gf.create_engine(backend="image", max_segments=300)
    few_in_mom = engine.model_copy(update={"max_segments": 300})
    for e, sparser in ((engine, False), (few, True), (few_in_mom, True)):
        (found,) = [d for d in gf.diagnose(w, e) if d.category == "budget"]
        assert ("sparser distributed-conductor" in found.message) is sparser
    for lifted in ({"segment_length": 25.0}, {"backend": "image"}):
        w.solve(engine.model_copy(update=lifted))


# ---------------------------------------------------------------------
# Every solve path honours the engine's limit
# ---------------------------------------------------------------------


@pytest.mark.parametrize("backend", ["image", "image_2layer", "mom", "mom_sommerfeld"])
def test_engine_limit_lowers_the_limit_for_one_engine(backend: str) -> None:
    """63 segments: refused by an engine with ``max_segments=50`` only."""
    # user decision Q17
    world = _ring_world()
    if backend in ("image_2layer", "mom_sommerfeld"):
        world.soil = gf.TwoLayerSoil(rho_1=300.0, rho_2=60.0, h_1=4.0)
    tracemalloc.start()
    try:
        with pytest.raises(ResourceLimitError, match=r"Engine\.max_segments = 50"):
            _solve(world, _engine(backend=backend, max_segments=50))
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 20 * 2**20  # bytes: refused before the problem is built
    res = _solve(world, _engine(backend=backend, max_segments=N_RING))
    assert res.metadata["n_segments"] == N_RING
    assert len(_solve(world, _engine(backend=backend)).point_sources) == N_RING


def test_engine_limit_overrides_the_module_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The module constant is the default only: an engine raises it."""
    # user decision Q17
    monkeypatch.setattr(diagnostics, "HARD_LIMIT", 50)
    world = _ring_world()
    with pytest.raises(ResourceLimitError, match=r"HARD_LIMIT = 50"):
        _solve(world, _engine())
    res = _solve(world, _engine(max_segments=100))
    assert len(res.point_sources) == N_RING


def test_the_limit_is_recorded_in_the_result_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``metadata["max_segments"]``: the limit the solve was checked against."""
    # user decision Q17
    world = _ring_world()
    assert _solve(world, _engine(max_segments=777)).metadata["max_segments"] == 777
    assert _solve(world, _engine()).metadata["max_segments"] == diagnostics.HARD_LIMIT
    monkeypatch.setattr(diagnostics, "HARD_LIMIT", 4321)
    res = _solve(world, _engine())
    assert res.metadata["max_segments"] == 4321
    # the engine block of the provenance keeps the request itself
    assert res.metadata["provenance"]["engine"]["max_segments"] is None
    assert gf.Engine.model_validate(res.metadata["provenance"]["engine"]) == _engine()


@pytest.mark.parametrize("which", ["matrix", "field"])
def test_mutual_paths_honour_the_engine_limit(
    monkeypatch: pytest.MonkeyPatch, which: str
) -> None:
    """``solve_mutual_matrix`` / ``solve_mutual_field`` (2 × 63 segments)."""
    # user decision Q17
    world = _two_rings()

    def run(engine: gf.Engine) -> np.ndarray:
        if which == "matrix":
            return gf.solve_mutual_matrix(world, engine, ["a", "b"])
        points = np.array([[15.0, 0.0, 0.0]])
        return gf.solve_mutual_field(world, engine, ["a", "b"], points)

    with pytest.raises(ResourceLimitError, match=r"Engine\.max_segments = 100"):
        run(_engine(max_segments=100))
    monkeypatch.setattr(diagnostics, "HARD_LIMIT", 100)
    with pytest.raises(ResourceLimitError, match=r"HARD_LIMIT = 100"):
        run(_engine())
    assert np.all(np.isfinite(run(_engine(max_segments=2 * N_RING))))


def test_the_nodal_system_check_honours_the_engine_limit() -> None:
    """A 100-piece isolated chain: 199 + 4 unknowns, 12 segments."""
    # user decision Q17
    w = gf.create_world(soil=gf.HomogeneousSoil(rho=100.0))
    gf.create_electrode(w, "rod", name="a", position=(0.0, 0.0, 0.5), length=3.0)
    gf.create_electrode(w, "rod", name="b", position=(100.0, 0.0, 0.5), length=3.0)
    gf.create_conductor(
        w,
        start="a",
        end="b",
        name="pen",
        cross_section=50e-6,
        discretize_segment_length=1.0,
        coupling_to_soil="isolated",
    )
    gf.create_source(w, attached_to="a")
    with pytest.raises(ResourceLimitError, match=r"203 unknowns.*max_segments = 150"):
        _solve(w, _engine(max_segments=150))
    assert _solve(w, _engine(max_segments=203)).metadata["max_segments"] == 203


# ---------------------------------------------------------------------
# Diagnostics follow the engine
# ---------------------------------------------------------------------


def test_check_segment_budget_and_expected_segments_honour_the_engine_limit() -> None:
    # user decision Q17
    world = _ring_world()
    with pytest.raises(ResourceLimitError, match=r"Engine\.max_segments = 10\b"):
        check_segment_budget(world, _engine(max_segments=10))
    assert check_segment_budget(world, _engine(max_segments=N_RING)) == N_RING
    assert not check_budget_ok(world, _engine(max_segments=10))
    assert check_budget_ok(world, _engine())
    pred = expected_segments(world, _engine(max_segments=10))
    assert pred["limit"] == 10
    assert pred["total"] == N_RING
    assert expected_segments(world, _engine())["limit"] == diagnostics.HARD_LIMIT


def test_expected_segments_counts_by_the_bound_above_the_engine_limit() -> None:
    """A ring entered in mm (62 832 segments): beyond the engine's limit the
    closed-form bound is returned without discretising, below it the count is
    exact."""
    # user decision Q17
    w = gf.create_world(soil=gf.HomogeneousSoil(rho=100.0))
    gf.create_electrode(w, "ring", name="g1", center=(0.0, 0.0, 800.0), radius=5000.0)
    tracemalloc.start()
    try:
        pred = expected_segments(w, _engine(max_segments=1000))
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert pred["total"] >= 62_832 and pred["limit"] == 1000
    assert peak < 5 * 2**20
    exact = expected_segments(w, _engine(max_segments=100_000))
    assert exact["total"] == 62_832 and exact["limit"] == 100_000


def test_diagnose_honours_the_engine_limit() -> None:
    # user decision Q17
    world = _ring_world()
    report = diagnostics.diagnose(world, _engine(max_segments=50))
    budget = report.by_category("budget")
    assert len(budget) == 1 and budget[0].severity == "warning"
    assert budget[0].data["limit"] == 50
    assert "Engine.max_segments = 50" in budget[0].message
    assert report.context["max_segments"] == 50
    assert not diagnostics.diagnose(world, _engine()).by_category("budget")
    # the solve emits the same cause as one warning before it refuses
    with pytest.warns(UserWarning, match="budget: .*max_segments = 50"):
        with pytest.raises(ResourceLimitError):
            _engine(max_segments=50).solve(world)


def test_raising_the_engine_limit_silences_the_budget_warning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Above the module default but within the engine's limit: no warning."""
    # user decision Q17
    monkeypatch.setattr(diagnostics, "HARD_LIMIT", 50)
    world = _ring_world()
    assert diagnostics.diagnose(world, _engine()).by_category("budget")
    assert not diagnostics.diagnose(world, _engine(max_segments=100)).by_category(
        "budget"
    )


# ---------------------------------------------------------------------
# User decision Q31 — the soft size notice is adjustable per engine
# ---------------------------------------------------------------------


def _budget_notices(report: diagnostics.DiagnosticsReport) -> list:
    return [d for d in report.by_category("budget") if d.severity == "info"]


@pytest.mark.finding("10.06")
def test_warn_segments_is_a_validated_engine_field() -> None:
    """Default ``None`` (the module constant); positive integers only."""
    # user decision Q31
    assert gf.Engine().warn_segments is None
    assert gf.Engine(warn_segments=12_000).warn_segments == 12_000
    assert gf.create_engine(warn_segments=321).warn_segments == 321
    assert gf.create_engine().warn_segments is None
    for bad in (0, -5, 2.5, "many", True, False):
        with pytest.raises(ValueError):
            gf.Engine(warn_segments=bad)
    assert gf.Engine(warn_segments=np.int64(8000)).warn_segments == 8000
    engine = gf.Engine(warn_segments=8000, max_segments=50_000)
    with pytest.raises(ValueError):
        engine.warn_segments = 0  # validated on assignment too
    assert engine.warn_segments == 8000
    # JSON round trip; engine JSON without the field (0.15.0 and the
    # release candidate) loads with the default.
    assert gf.Engine.model_validate_json(engine.model_dump_json()) == engine
    old = {k: v for k, v in gf.Engine().model_dump().items() if k != "warn_segments"}
    assert gf.Engine.model_validate(old).warn_segments is None
    # copies keep it
    assert engine.with_frequencies(50.0, 1000.0).warn_segments == 8000
    assert engine.model_copy(update={"segment_length": 1.0}).warn_segments == 8000
    assert engine.model_copy(update={"warn_segments": None}).warn_segments is None


@pytest.mark.finding("10.06")
def test_diagnose_reports_the_notice_at_the_engines_size() -> None:
    """63 segments: an info finding at ``warn_segments=50``, none by default."""
    # user decision Q31
    world = _ring_world()
    report = diagnostics.diagnose(world, _engine(warn_segments=50))
    notice = _budget_notices(report)
    assert len(notice) == 1 and len(report.by_category("budget")) == 1
    assert notice[0].data["limit"] == 50
    assert "Engine.warn_segments = 50" in notice[0].message
    assert report.context["warn_segments"] == 50
    assert report.context["max_segments"] == diagnostics.HARD_LIMIT
    default = diagnostics.diagnose(world, _engine())
    assert not default.by_category("budget")
    assert default.context["warn_segments"] == diagnostics.SOFT_LIMIT
    assert "warn_segments" not in diagnostics.diagnose(world).context  # no engine
    # check_segment_resolution: the same cause as a plain string
    lines = diagnostics.check_segment_resolution(world, _engine(warn_segments=50))
    assert len(lines) == 1 and lines[0].startswith("budget: ")


@pytest.mark.finding("10.06")
def test_the_solve_emits_the_notice_at_the_engines_size() -> None:
    """The pre-flight ``UserWarning``: at 63 segments for ``warn_segments=63``."""
    # user decision Q31
    world = _ring_world()

    def notices(engine: gf.Engine) -> list[str]:
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            engine.solve(world)
        return [str(w.message) for w in rec if str(w.message).startswith("budget: ")]

    hits = notices(_engine(warn_segments=N_RING))  # at the threshold
    assert len(hits) == 1 and "Engine.warn_segments = 63" in hits[0], hits
    assert "seconds to minutes" in hits[0]
    assert notices(_engine(warn_segments=N_RING + 1)) == []
    assert notices(_engine()) == []


@pytest.mark.finding("10.06")
def test_warn_segments_none_reads_the_module_constant_at_call_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``SOFT_LIMIT`` stays the default; an engine value overrides it."""
    # user decision Q31
    monkeypatch.setattr(diagnostics, "SOFT_LIMIT", 60)
    world = _ring_world()
    notice = _budget_notices(diagnostics.diagnose(world, _engine()))
    assert len(notice) == 1, notice
    assert "SOFT_LIMIT = 60 (the default of Engine.warn_segments)" in notice[0].message
    assert not diagnostics.diagnose(world, _engine(warn_segments=100)).by_category(
        "budget"
    )


@pytest.mark.finding("10.06")
def test_warn_segments_is_not_checked_against_max_segments() -> None:
    """A notice above the hard limit is accepted and simply never shows."""
    # user decision Q31
    engine = _engine(max_segments=50, warn_segments=100)  # no error
    world = _ring_world()
    report = diagnostics.diagnose(world, engine)
    assert [d.severity for d in report.by_category("budget")] == ["warning"]
    with pytest.raises(ResourceLimitError, match=r"Engine\.max_segments = 50"):
        _solve(world, engine)
    # within both: a lowered notice below a raised limit
    both = _engine(max_segments=100, warn_segments=60)
    assert [
        d.severity for d in diagnostics.diagnose(world, both).by_category("budget")
    ] == ["info"]


@pytest.mark.finding("10.06")
def test_the_size_notice_is_documented_for_the_entry_points_that_emit_it() -> None:
    """``Engine.solve`` emits the notice (fem included); ``solve_mutual_*`` not.

    The docs said "every solve" emits the notice, but ``solve_mutual_matrix``
    and ``solve_mutual_field`` never do (they check the hard limit only), and
    ``fem`` emits it from a segment count it does not use (audit D2A-09).
    Decision of this fix: keep the behaviour, document it.
    """
    # audit D2A-09
    from pathlib import Path

    from groundfield.solver.mutual import solve_mutual_matrix

    def world() -> gf.World:
        w = gf.create_world(soil=gf.HomogeneousSoil(rho=100.0))
        gf.create_electrode(w, "ring", name="g1", center=(0, 0, 0.8), radius=10.0)
        gf.create_source(w, attached_to="g1", magnitude=1.0)
        return w

    def notices(fn) -> int:
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            fn()
        return sum("seconds to minutes" in str(r.message) for r in rec)

    engine = gf.Engine(segment_length=0.5, warn_segments=10)
    for backend in ("image", "fem"):
        assert (
            notices(
                lambda b=backend: engine.model_copy(update={"backend": b}).solve(
                    world()
                )
            )
            == 1
        )
    assert notices(lambda: solve_mutual_matrix(world(), engine, ["g1"])) == 0

    docs = Path(__file__).resolve().parents[1] / "docs"
    for page in (
        docs / "reference/api/diagnostics.md",
        docs / "explanation/performance.md",
        docs / "how-to/speed-up-large-studies.md",
    ):
        text = " ".join(page.read_text(encoding="utf-8").split())
        assert "every solve emits" not in text and "every solve at or above" not in text
        assert "Engine.solve" in text and "solve_mutual" in text, page
        assert "fem" in text, page
    module = " ".join(diagnostics.__doc__.split())
    assert "every solve warns" not in module
    assert (
        "solve_mutual_matrix`` and ``solve_mutual_field`` check the hard limit but emit no notice"
        in module
    )
