"""Tests for the segment-length convergence study.

Validates :mod:`groundfield.postprocess.convergence` against:

- monotone refinement (n_segments grows as ``segment_length`` shrinks),
- the resistance of a driven rod against its closed form (Dwight 1936),
- the engine is **cloned** (not mutated) by the helper,
- the ``segment_lengths`` validation error paths,
- the plot helper smoke tests with and without a reference line.
"""

from __future__ import annotations

import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.figure  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

import groundfield as gf  # noqa: E402
from groundfield.postprocess.convergence import (  # noqa: E402
    convergence_study,
    plot_convergence,
)


# ---------------------------------------------------------------------
# Worlds
# ---------------------------------------------------------------------


def _single_rod_world(
    *, rho: float = 100.0, length: float = 1.5, head_depth: float = 0.5
) -> gf.World:
    soil = gf.HomogeneousSoil(resistivity=rho)
    world = gf.create_world(soil=soil)
    gf.create_electrode(
        world,
        "rod",
        name="g1",
        position=(0.0, 0.0, head_depth),
        length=length,
        wire_radius=0.005,
    )
    gf.create_source(world, attached_to="g1", magnitude=1.0)
    return world


# ---------------------------------------------------------------------
# convergence_study
# ---------------------------------------------------------------------


def test_convergence_study_n_segments_grows_with_refinement() -> None:
    world = _single_rod_world()
    eng = gf.create_engine(backend="image", segment_length=0.5)
    df = convergence_study(world, eng, segment_lengths=[0.5, 0.2, 0.1, 0.05])
    df = df.sort_values("segment_length_m", ascending=False).reset_index(drop=True)
    diffs = np.diff(df["n_segments"].to_numpy())
    # n_segments must monotonically grow (>= since same ds shouldn't repeat).
    assert (diffs >= 0).all()
    # Strict growth between distinct segment lengths.
    assert df["n_segments"].iloc[-1] > df["n_segments"].iloc[0]


def test_convergence_study_of_a_driven_rod_against_sunde() -> None:
    """Rod from the surface: rho/(2 pi L) (ln(4 L/a) - 1), a = wire radius.

    The line kernel meets the closed form at every segment length. The
    point kernel does not converge to it: refined, it settles just under
    2 % below (ADR-0015). Until 2026.12.0 this test compared a rod with its
    head 0.5 m deep with the formula of a rod from the surface, read the
    diameter for the radius, and took the result for convergence.
    """
    rho, L, a = 100.0, 1.5, 0.005
    R_sunde = rho / (2.0 * math.pi * L) * (math.log(4.0 * L / a) - 1.0)
    world = _single_rod_world(rho=rho, length=L, head_depth=0.0)

    def deviations(kernel: str) -> np.ndarray:
        eng = gf.create_engine(kernel=kernel, backend="image", segment_length=0.5)
        df = convergence_study(world, eng, segment_lengths=[0.5, 0.2, 0.1, 0.05, 0.02])
        df = df.sort_values("segment_length_m", ascending=False)
        return df["abs_Z"].to_numpy() / R_sunde - 1.0

    np.testing.assert_allclose(deviations("line"), 0.0, atol=5e-4)
    steps = np.diff(deviations("point"))
    assert (steps < 0.0).all() and (np.diff(steps) > 0.0).all(), steps
    assert -0.02 < deviations("point")[-1] < -0.015


def test_convergence_study_does_not_mutate_engine() -> None:
    """Engine.segment_length must be unchanged after the helper runs."""
    world = _single_rod_world()
    eng = gf.create_engine(backend="image", segment_length=0.5)
    original = eng.segment_length
    _ = convergence_study(world, eng, segment_lengths=[0.5, 0.1, 0.05])
    assert eng.segment_length == original


def test_convergence_study_rejects_empty_or_too_few() -> None:
    world = _single_rod_world()
    eng = gf.create_engine(backend="image", segment_length=0.5)
    with pytest.raises(ValueError, match="at least 2"):
        convergence_study(world, eng, segment_lengths=[0.1])
    with pytest.raises(ValueError, match="distinct values"):
        convergence_study(world, eng, segment_lengths=[0.1, 0.1])


def test_convergence_study_rejects_non_positive_segment_lengths() -> None:
    world = _single_rod_world()
    eng = gf.create_engine(backend="image", segment_length=0.5)
    with pytest.raises(ValueError, match="strictly positive"):
        convergence_study(world, eng, segment_lengths=[0.1, 0.0, 0.05])
    with pytest.raises(ValueError, match="strictly positive"):
        convergence_study(world, eng, segment_lengths=[0.1, -0.05, 0.02])


def test_convergence_study_multi_frequency() -> None:
    """rows = len(segment_lengths) * len(frequencies)."""
    world = _single_rod_world()
    eng = gf.create_engine(
        backend="image",
        segment_length=0.5,
        frequencies=[50.0, 200.0],
    )
    df = convergence_study(world, eng, segment_lengths=[0.2, 0.1, 0.05])
    assert len(df) == 3 * 2
    assert set(df["frequency_Hz"].unique()) == {50.0, 200.0}


# ---------------------------------------------------------------------
# plot_convergence
# ---------------------------------------------------------------------


def test_plot_convergence_smoke_single_frequency() -> None:
    world = _single_rod_world()
    eng = gf.create_engine(backend="image", segment_length=0.5)
    df = convergence_study(world, eng, segment_lengths=[0.5, 0.2, 0.1])
    fig = plot_convergence(df)
    assert isinstance(fig, matplotlib.figure.Figure)
    plt.close(fig)


def test_plot_convergence_smoke_multi_frequency() -> None:
    world = _single_rod_world()
    eng = gf.create_engine(
        backend="image",
        segment_length=0.5,
        frequencies=[50.0, 200.0],
    )
    df = convergence_study(world, eng, segment_lengths=[0.5, 0.2, 0.1])
    fig = plot_convergence(df, response="abs_Z")
    assert isinstance(fig, matplotlib.figure.Figure)
    plt.close(fig)


def test_plot_convergence_with_reference_line() -> None:
    world = _single_rod_world()
    eng = gf.create_engine(backend="image", segment_length=0.5)
    df = convergence_study(world, eng, segment_lengths=[0.5, 0.2, 0.1])
    fig = plot_convergence(df, response="abs_Z", reference=60.0)
    # Reference shows up as an extra line in the axes.
    assert isinstance(fig, matplotlib.figure.Figure)
    plt.close(fig)


def test_plot_convergence_inverts_x_axis() -> None:
    """The x-axis must be inverted so finer ds lands on the right."""
    world = _single_rod_world()
    eng = gf.create_engine(backend="image", segment_length=0.5)
    df = convergence_study(world, eng, segment_lengths=[0.5, 0.2, 0.1])
    fig = plot_convergence(df)
    ax = fig.axes[0]
    x_lo, x_hi = ax.get_xlim()
    # Inverted -> first value > second value.
    assert x_lo > x_hi
    plt.close(fig)


def test_plot_convergence_rejects_unknown_response() -> None:
    world = _single_rod_world()
    eng = gf.create_engine(backend="image", segment_length=0.5)
    df = convergence_study(world, eng, segment_lengths=[0.2, 0.1])
    with pytest.raises(KeyError):
        plot_convergence(df, response="bogus")


# ---------------------------------------------------------------------
# Top-level exports
# ---------------------------------------------------------------------


def test_top_level_exports_convergence_helpers() -> None:
    needed = {"convergence_study", "plot_convergence"}
    assert needed.issubset(set(gf.__all__))
    assert all(hasattr(gf, name) for name in needed)


@pytest.mark.finding("A1-02")
@pytest.mark.parametrize(
    ("backend", "kernel"),
    [("image", "point"), ("mom_sommerfeld", "point"), ("mom_sommerfeld", "line")],
)
def test_convergence_study_shows_each_distinct_warning_once(backend, kernel) -> None:
    """Nothing on the way of a solve resets the 'shown once' registries.

    ``warnings.catch_warnings`` does: in the validating ``Engine.model_copy``
    four steps of a shallow strip showed the same ShallowSegmentWarning four
    times. A plain loop over the same engines shows each distinct message once.
    """
    # audit A2S-08
    import warnings

    w = gf.create_world(soil=gf.HomogeneousSoil(rho=100.0))
    for name, radius in (("s", 0.005), ("around it", 0.008)):
        ends = {"start": (0.0, 0.0, 0.1), "end": (10.0, 0.0, 0.1)}
        gf.create_electrode(w, "strip", name=name, wire_radius=radius, **ends)
    gf.create_source(w, attached_to="s")
    shown: list[str] = []
    original = warnings.showwarning

    def hook(message, category, filename, lineno, file=None, line=None):  # noqa: ANN001, ANN202
        shown.append(str(message))

    engine = gf.Engine(backend=backend, segment_length=2.0, kernel=kernel)
    with warnings.catch_warnings():
        warnings.resetwarnings()
        warnings.simplefilter("default")
        warnings.showwarning = hook
        try:
            convergence_study(w, engine, segment_lengths=[2.0, 1.9, 1.8, 1.7])
        finally:
            warnings.showwarning = original
    assert shown and len(shown) == len(set(shown)), shown
    assert engine.segment_length == 2.0  # the original engine is untouched


@pytest.mark.finding("A1-02")
@pytest.mark.parametrize("bad", [float("inf"), float("nan"), -1.0])
def test_convergence_study_rejects_non_finite_segment_lengths(bad: float) -> None:
    # audit A2S-08 (the internal copy is not validated by the engine)
    w = gf.create_world(soil=gf.HomogeneousSoil(rho=100.0))
    gf.create_electrode(w, "rod", name="r", position=(0.0, 0.0, 0.5), length=3.0)
    gf.create_source(w, attached_to="r")
    with pytest.raises(ValueError, match="finite and strictly positive"):
        convergence_study(w, gf.Engine(), segment_lengths=[1.0, bad])
