"""Image-charge backend dispatcher for n-layer soil (``image_nlayer``).

Mathematical / physical model
-----------------------------
The image-charge family of grounding solvers represents the layered
half-space Green's function as a (truncated) sum of point sources at
mirrored positions in the soil. This sum is **closed-form** for two
regimes:

- **n = 1 (homogeneous soil).** A single source plus its air-mirror
  at $z = -z_s$ reproduces the Neumann boundary at $z = 0$
  exactly. This is the classical ``image`` backend.
- **n = 2 (two-layer soil).** The recursive reflection
  $\\Gamma_1(\\lambda) \\equiv K_1$ is constant in
  $\\lambda$, and the geometric expansion of the multiple
  reflection between the air boundary and the layer interface gives
  the **Tagg / Sunde series**
  $$
  \\varphi(s, z) \\;=\\; \\frac{\\rho_1\\, I}{4\\pi}\\,\\Bigl[
  \\tfrac{1}{r_0^{+}} + \\tfrac{1}{r_0^{-}}
  + \\sum_{n=1}^{\\infty} K_1^{n}\\,
  \\Bigl(\\tfrac{1}{r_n^{++}} + \\tfrac{1}{r_n^{+-}}
       + \\tfrac{1}{r_n^{-+}} + \\tfrac{1}{r_n^{--}}\\Bigr)\\Bigr]
  $$
  with the distances of :mod:`groundfield.solver.image_2layer`; the
  source and its image in the surface ($r_0^{\\pm}$) count once.
For $n \\ge 3$ the upward reflection $\\Gamma_1(\\lambda)$
becomes a non-trivial function of $\\lambda$ (see
:func:`groundfield.solver._layered.reflection_gamma`). A series of
*real* image charges exists (Stefanesco et al. 1930, pp. 137 and 138, for
three layers with source and observer at the surface, written out for the
first orders only), but the implementation is fragile for hard contrasts
because of the doubly-nested geometric expansion.
Within the ``groundfield`` engine family this regime is therefore
covered by

- ``mom_sommerfeld`` — direct numerical Sommerfeld quadrature
  (reference engine; electrodes in the top layer);
- ``fem`` — finite elements (experimental).

``cim`` and ``bem`` are deprecated names of ``image`` and ``mom`` and
reject three layers as well.

Dispatch behaviour
------------------
``solve_image_nlayer`` is a small wrapper that recognises the layer
count and forwards the call to the matching closed-form backend:

=========  ===============  ===========================
n_layers   actual backend   note
=========  ===============  ===========================
1          ``image``        homogeneous case
2          ``image_2layer`` Tagg / Sunde geometric series
≥ 3        — (raises)       use ``mom_sommerfeld`` / ``fem``
=========  ===============  ===========================

The backend tag of the returned :class:`FieldResult` is rewritten to
``"image_nlayer"`` so that comparisons across engines see a single
identifier per backend selection.

Validity
--------
- Quasi-static, $f < 1\\,\\mathrm{kHz}$.
- Electrodes in, below and across the interface of two layers, as in
  :mod:`groundfield.solver.image_2layer`.

References
----------
- Tagg 1964; Sunde 1968, Eq. (2.39), p. 51 (series for two layers), and
  Eqs. (2.46) and (2.47), p. 55 (recursion for any number of layers), both
  for source and observer at the surface.
- Stefanesco, S., Schlumberger, C., & Schlumberger, M. (1930). Sur la
  distribution électrique potentielle autour d'une prise de terre
  ponctuelle dans un terrain à couches horizontales, homogènes et
  isotropes, Journal de Physique et le Radium 1(4), 132–140.
- Dawalibi, F. P., & Barbeito, N. (1991). Measurements and computations
  of the performance of grounding systems buried in multilayer soils,
  IEEE PWRD 6(4), 1483–1490.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from groundfield.soil.models import (
    HomogeneousSoil,
    MultiLayerSoil,
    TwoLayerSoil,
)
from groundfield.solver._layered import as_layer_stack
from groundfield.solver.image import solve_image
from groundfield.solver.image_2layer import solve_image_2layer
from groundfield.solver.result import FieldResult
from groundfield.utils.logging import get_logger

if TYPE_CHECKING:  # pragma: no cover
    from groundfield.solver.engine import Engine
    from groundfield.world import World

__all__ = ["solve_image_nlayer"]

_log = get_logger(__name__)


def solve_image_nlayer(
    world: "World",
    engine: "Engine",
    *,
    max_terms: int | None = None,
    tol: float | None = None,
) -> FieldResult:
    """Image-charge dispatcher for n-layer soil.

    Routes to ``image`` for ``n = 1`` and to ``image_2layer`` for
    ``n = 2``. For ``n \\ge 3`` raises a clear :class:`ValueError`
    pointing the caller to the engines that actually support that
    regime.

    Parameters
    ----------
    world
        World whose soil is any layered soil model.
    engine
        Engine configuration; ``engine.segment_length`` controls the
        discretisation.
    max_terms, tol
        Series controls forwarded to :func:`solve_image_2layer` for
        ``n = 2`` (``None``, the default, takes ``engine.image_max_terms``
        / ``engine.image_series_tol``); ignored otherwise.

    Returns
    -------
    FieldResult
        ``backend`` is rewritten to ``"image_nlayer"`` so that
        cross-engine reports use one unified label.

    Raises
    ------
    TypeError
        If the soil is not a :class:`HomogeneousSoil`,
        :class:`TwoLayerSoil` or :class:`MultiLayerSoil`.
    ValueError
        If the world has no electrodes.
    BackendCapabilityError
        If the soil has three or more layers (a :class:`ValueError`
        subclass).
    """
    if not isinstance(world.soil, (HomogeneousSoil, TwoLayerSoil, MultiLayerSoil)):
        raise TypeError(
            "Backend 'image_nlayer' supports HomogeneousSoil, "
            "TwoLayerSoil, and MultiLayerSoil. "
            f"Got: {type(world.soil).__name__}."
        )
    if not world.electrodes:
        raise ValueError("World contains no electrodes.")

    stack = as_layer_stack(world.soil)
    n = stack.n_layers
    _log.info("image_nlayer: dispatching for n_layers=%d", n)

    if n == 1:
        # Forward to the homogeneous backend; HomogeneousSoil is the
        # only soil it accepts. If the user supplied a degenerate
        # MultiLayerSoil with one layer, build an equivalent
        # HomogeneousSoil on the fly.
        if isinstance(world.soil, HomogeneousSoil):
            res = solve_image(world, engine)
        else:
            # A copy keeps every other field of the world (junctions too).
            tmp = world.model_copy(
                update={"soil": HomogeneousSoil(rho=float(stack.rhos[0]))}
            )
            res = solve_image(tmp, engine)
    elif n == 2:
        # Forward to the closed-form Tagg/Sunde series.
        if isinstance(world.soil, TwoLayerSoil):
            res = solve_image_2layer(world, engine, max_terms=max_terms, tol=tol)
        else:
            # MultiLayerSoil with exactly two layers: cast to TwoLayerSoil.
            two = TwoLayerSoil(
                rho_1=float(stack.rhos[0]),
                rho_2=float(stack.rhos[1]),
                h_1=float(stack.h[0]),
            )
            tmp = world.model_copy(update={"soil": two})
            res = solve_image_2layer(tmp, engine, max_terms=max_terms, tol=tol)
    else:
        from groundfield.solver.registry import BackendCapabilityError

        raise BackendCapabilityError(
            f"image_nlayer: layer count {n} ≥ 3 is not supported by "
            "the real image-charge series (Γ_1(λ) is no longer "
            "constant in λ). Use 'mom_sommerfeld' (direct Sommerfeld "
            "quadrature of the full layered Green's function) or "
            "'fem' — the 'cim'/'bem' n ≥ 3 kernels were found "
            "structurally incomplete in the 2026-07-08 audit and "
            "are rejected as well."
        )

    # Rewrite backend tag so that cross-engine reports use the unified label.
    res = res.model_copy(
        update={
            "backend": "image_nlayer",
            "metadata": {
                **res.metadata,
                "n_layers": int(n),
                "dispatched_to": res.backend,
            },
        }
    )
    return res
