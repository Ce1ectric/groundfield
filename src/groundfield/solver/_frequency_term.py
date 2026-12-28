r"""The leakage part of the soil kernel at frequency, $K(r; \omega)$ (private).

The impedance between two earthed points of a line has a part per length
(Pollaczek, Sommerfeld), which the branch block carries
(:mod:`groundfield.solver._inductive`), and a part of the points where the
current enters the soil, $K(r; \omega)$ (ADR-0017). Every backend assembles
$K(r; 0)$. The rest, $\Delta K = K(r; \omega) - K(r; 0)$, is smooth, bounded
at $r = 0$ and the same for every backend: :class:`FrequencyTerm` holds it
between the segments of a solve, for the reaction matrix, the segment
potentials and the potential of the result.

References
----------
- Sunde, E. D. (1968). *Earth Conduction Effects in Transmission Systems*,
  Dover, Eqs. (4.25) and (4.26), p. 105: both parts for two layers, points at
  the surface; Eqs. (4.27) to (4.31), pp. 105 and 106: their sum for two wires.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass, field
from functools import lru_cache
from typing import TYPE_CHECKING, Self

import numpy as np

from groundfield.solver._layered import as_layer_stack

if TYPE_CHECKING:  # pragma: no cover
    from scipy.sparse import csr_matrix

    from groundfield.soil.models import SoilModel
    from groundfield.solver._pipeline import BranchModel
    from groundfield.solver.engine import Engine
    from groundfield.world import World

__all__: list[str] = []

_MU_0 = 4.0e-7 * math.pi

#: Most nodes between which the term is evaluated (:func:`_nodes`).
_MAX_NODES = 3000

#: Step of the table in asinh(r / 1 m) and its last distance in m.
_TABLE_STEP, _TABLE_END = 0.08, 1.0e6

#: Pairs of points looked up at once.
_PAIR_BLOCK = 200_000


# ---------------------------------------------------------------------
# Kernel
# ---------------------------------------------------------------------


def _reflection(start: np.ndarray, line: np.ndarray, decay: np.ndarray) -> np.ndarray:
    """Reflection seen from the last of the layers ``line`` towards the first.

    ``line`` holds the characteristic impedances, ``decay`` the factors
    $e^{-2uh}$ of the layers and ``start`` the reflection at the far side of
    the first one.
    """
    gamma = start
    for k in range(1, len(line)):
        far = gamma * decay[k - 1]
        near = (line[k - 1] - line[k]) / (line[k - 1] + line[k])
        gamma = (near + far) / (1.0 + near * far)
    return gamma


def _voltage(
    lam: np.ndarray,
    omega: float,
    rhos: tuple[float, ...],
    h: tuple[float, ...],
    z: float,
    *,
    magnetic: bool,
) -> np.ndarray:
    r"""Voltage of the transmission line in depth for a unit shunt current.

    Source and observer lie at depth ``z`` of the soil with the resistivities
    ``rhos`` and the finite thicknesses ``h``. The line has the propagation
    constant $u_k = \sqrt{\lambda^2 + j\omega\mu_0/\rho_k}$ and, for the TM part
    (``magnetic=False``), the impedance $\rho_k u_k$ with an open end at the
    surface; for the TE part (``magnetic=True``) $j\omega\mu_0/u_k$ with the
    air, $j\omega\mu_0/\lambda$, at the surface.
    """
    rho = np.array(rhos)[:, None]
    u = np.sqrt(lam**2 + 1j * omega * _MU_0 / rho)
    line = 1j * omega * _MU_0 / u if magnetic else rho * u
    surface = (u[0] - lam) / (u[0] + lam) if magnetic else np.ones_like(u[0])
    # The half-space below reflects nothing: its thickness is never used.
    decay = np.exp(-2.0 * u * np.array([*h, 0.0])[:, None])
    tops = np.concatenate([[0.0], np.cumsum(h)])
    layer = int(np.searchsorted(tops, z, side="right")) - 1 if z > 0.0 else 0
    above = _reflection(surface, line[: layer + 1], decay)
    below = _reflection(np.zeros_like(u[0]), line[layer:][::-1], decay[layer:][::-1])
    up = above * np.exp(-2.0 * u[layer] * (z - tops[layer]))
    down = below
    if layer < len(h):
        down = below * np.exp(-2.0 * u[layer] * (tops[layer + 1] - z))
    return 0.5 * line[layer] * (1.0 + up) * (1.0 + down) / (1.0 - up * down)


@lru_cache(maxsize=1)
def _hankel_operator() -> tuple[np.ndarray, np.ndarray]:
    r"""Nodes $\lambda$ and matrix $B$ of $\int_0^\infty g(\lambda) J_0(\lambda r)
    \,\mathrm d\lambda = B\,g$ at the distances of the table.

    For functions $g$ that are smooth in $\ln\lambda$, constant towards 0 and
    fall as $\lambda^{-2}$: a spline in $\ln\lambda$ between the nodes,
    integrated by Gauss panels, two per decade up to the first zero of $J_0$ and
    one between consecutive zeros after it. The tail alternates, so the last
    partial sums are averaged with binomial weights (Euler transformation).
    """
    from scipy.interpolate import make_interp_spline
    from scipy.special import j0, jn_zeros

    log_lam = np.linspace(math.log(1e-8), math.log(1e3), 133)
    lam = np.exp(log_lam)
    n_periods, n_averaged = 20, 12
    zeros = jn_zeros(0, n_periods + 1)
    edges = np.concatenate([[0.0], np.geomspace(1e-9, zeros[0], 19), zeros[1:]])
    node, weight = np.polynomial.legendre.leggauss(8)
    half = 0.5 * np.diff(edges)[:, None]
    x = (0.5 * (edges[:-1] + edges[1:])[:, None] + half * node).ravel()
    share = np.ones(half.size)
    binomial = [math.comb(n_averaged, k) / 2.0**n_averaged for k in range(n_averaged)]
    share[-n_averaged:] = 1.0 - np.cumsum(binomial)
    w = (share[:, None] * half * weight).ravel() * j0(x)

    spline = make_interp_spline(log_lam, np.eye(lam.size), k=5)
    # Three steps past _TABLE_END: a lookup takes four entries around its place.
    end = math.asinh(_TABLE_END) + 3.0 * _TABLE_STEP
    r = np.sinh(np.arange(0.0, end, _TABLE_STEP))
    matrix = np.empty((r.size, lam.size))
    # r = 0: trapezoidal rule in ln(lambda) with the constant start and the tail
    matrix[0] = lam * (log_lam[1] - log_lam[0])
    matrix[0, [0, -1]] = 0.5 * matrix[0, [0, -1]] + lam[[0, -1]]
    for k in range(1, r.size):
        at = np.log(x / r[k])
        inside = at <= log_lam[-1]
        matrix[k] = w[inside] / r[k] @ spline(np.maximum(at[inside], log_lam[0]))
    return lam, matrix


@lru_cache(maxsize=256)
def _kernel_table(
    rhos: tuple[float, ...], h: tuple[float, ...], z: float, omega: float
) -> np.ndarray:
    r"""$K(r; \omega) - K(r; 0)$ in Ω at the distances of the table.

    With the voltages $V^{TM}$, $V^{TE}$ of :func:`_voltage`

    $$
    K(r; \omega) = \frac{1}{2\pi} \int_0^\infty
        \frac{V^{TM}(\lambda, \omega) - V^{TE}(\lambda, \omega)}{\lambda}
        \,J_0(\lambda r)\,\mathrm d\lambda .
    $$
    """
    lam, matrix = _hankel_operator()
    g = (
        _voltage(lam, omega, rhos, h, z, magnetic=False)
        - _voltage(lam, 0.0, rhos, h, z, magnetic=False)
        - _voltage(lam, omega, rhos, h, z, magnetic=True)
    ) / (2.0 * math.pi * lam)
    return matrix @ g.real + 1j * (matrix @ g.imag)


def _between(a: np.ndarray, b: np.ndarray, table: np.ndarray) -> np.ndarray:
    """Cubic interpolation of the table between points ``(n, 2)`` and ``(m, 2)``.

    Beyond :data:`_TABLE_END` the term falls as $1/r$.
    """
    from scipy.spatial.distance import cdist

    r = cdist(a, b)
    s = np.arcsinh(np.minimum(r, _TABLE_END)) / _TABLE_STEP
    first = np.maximum(s.astype(np.intp) - 1, 0)
    t = s - first
    values = (
        (1.0 - t) * (2.0 - t) * (3.0 - t) / 6.0 * table[first]
        + t * (2.0 - t) * (3.0 - t) / 2.0 * table[first + 1]
        + t * (t - 1.0) * (3.0 - t) / 2.0 * table[first + 2]
        + t * (t - 1.0) * (t - 2.0) / 6.0 * table[first + 3]
    )
    if r.size and r.max() > _TABLE_END:
        values *= _TABLE_END / np.maximum(r, _TABLE_END)
    return values


# ---------------------------------------------------------------------
# Term of a solve
# ---------------------------------------------------------------------


def _nodes(points: np.ndarray) -> tuple[np.ndarray, csr_matrix]:
    """Nodes ``(m, 2)`` for points ``(n, 2)`` and the weights ``(n, m)`` on them.

    Up to :data:`_MAX_NODES` different points are the nodes themselves. Of more,
    those in one square cell share a node at their mean position; the cells are
    as small as the number of nodes allows, to about 1 %.
    """
    from scipy.sparse import csr_matrix

    nodes, index = np.unique(points, axis=0, return_inverse=True)
    if len(nodes) > _MAX_NODES:
        first = points.min(axis=0)
        extent = float(np.ptp(points, axis=0).max())

        def in_cells(octaves: float) -> tuple[np.ndarray, np.ndarray]:
            """Occupied cells of the size ``extent`` / 2**``octaves``."""
            cells = ((points - first) * (2.0**octaves / extent)).astype(np.int64)
            return np.unique(cells @ [1 << 31, 1], return_inverse=True)

        coarse, fine = 0.0, 30.0
        while fine - coarse > 0.01:
            middle = 0.5 * (coarse + fine)
            if len(in_cells(middle)[0]) > _MAX_NODES:
                fine = middle
            else:
                coarse = middle
        index = in_cells(coarse)[1]
    n, node = len(points), index.ravel()
    weights = csr_matrix((np.ones(n), (np.arange(n), node)))
    return weights.T @ points / np.bincount(node)[:, None], weights


def _blocks(n: int, m: int) -> Iterator[slice]:
    """Slices of ``n`` rows of ``m`` pairs, :data:`_PAIR_BLOCK` pairs in each."""
    size = max(_PAIR_BLOCK // max(m, 1), 1)
    return (slice(k, k + size) for k in range(0, n, size))


@dataclass(frozen=True)
class FrequencyTerm:
    r"""$\Delta K(\omega) = W D(\omega) W^\top$ between the segments of a solve.

    $D$ is $K(r; \omega) - K(r; 0)$ between nodes, $W$ the weights of the
    segments on them (:func:`_nodes`): symmetric, so that transfer impedances
    stay reciprocal.

    Attributes
    ----------
    rhos, h
        Resistivities in Ω·m and finite thicknesses in m of the layers.
    depth
        Depth in m of source and observer, one for all segments
        (:func:`term_of_solve`).
    nodes
        Horizontal positions in m, shape ``(m, 2)``.
    weights
        Weights of the segments (or ports) on the nodes, shape ``(n, m)``.
    """

    rhos: tuple[float, ...]
    h: tuple[float, ...]
    depth: float
    nodes: np.ndarray
    weights: csr_matrix
    _last: dict[float, np.ndarray] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )

    @classmethod
    def of(cls, points: np.ndarray, soil: SoilModel, depth: float) -> Self:
        """The term between segments with the midpoints ``points``, ``(n, 3)``."""
        stack = as_layer_stack(soil)
        rhos = tuple(float(rho) for rho in stack.rhos)
        h = tuple(float(t) for t in stack.h)
        return cls(rhos, h, float(depth), *_nodes(points[:, :2]))

    def _table(self, omega: float) -> np.ndarray:
        return _kernel_table(self.rhos, self.h, self.depth, float(omega))

    def at_one_place(self, omega: float) -> complex:
        r"""$\Delta K$ in Ω between two points above each other, $r = 0$."""
        return complex(self._table(omega)[0])

    def _between_nodes(self, omega: float) -> np.ndarray:
        """$D$ in Ω, shape ``(m, m)``; the last one is kept."""
        if omega not in self._last:
            self._last.clear()
            table, m = self._table(omega), len(self.nodes)
            between = np.empty((m, m), dtype=complex)
            for rows in _blocks(m, m):
                upper = slice(rows.start, None)
                block = _between(self.nodes[rows], self.nodes[upper], table)
                between[rows, upper], between[upper, rows] = block, block.T
            self._last[omega] = between
        return self._last[omega]

    def reduced(self, omega: float, excitation: np.ndarray) -> np.ndarray:
        r"""$E^\top \Delta K E$ in Ω for the excitation ``(n, k)`` of the owners."""
        share = self.weights.T @ excitation
        return share.T @ self._between_nodes(omega) @ share

    def add_to(self, omega: float, block: np.ndarray, segments: np.ndarray) -> None:
        r"""Add $\Delta K$ in Ω between ``segments`` to the complex ``block``."""
        weights, between = self.weights[segments], self._between_nodes(omega)
        for rows in _blocks(*block.shape):
            block[rows] += (weights @ (weights[rows] @ between).T).T

    def potentials(self, omega: float, currents: np.ndarray) -> np.ndarray:
        r"""$\Delta K I$ in V at the segments for currents ``(n,)`` or ``(n, k)``."""
        return self.weights @ (self._between_nodes(omega) @ (self.weights.T @ currents))

    def potentials_at(
        self, omega: float, currents: np.ndarray, points: np.ndarray
    ) -> np.ndarray:
        r"""$\Delta K I$ in V at field points ``(k, 3)``."""
        leaked, table = self.weights.T @ currents, self._table(omega)
        phi = np.empty((len(points), *leaked.shape[1:]), dtype=complex)
        for rows in _blocks(len(points), len(self.nodes)):
            phi[rows] = _between(points[rows, :2], self.nodes, table) @ leaked
        return phi


def shallowest_point(world: World) -> float:
    """Depth in m of the shallowest point of the electrodes."""
    return min(float(e.bounds()[0][2]) for e in world.electrodes)


def term_of_solve(
    world: World, engine: Engine, branches: BranchModel, points: np.ndarray
) -> FrequencyTerm | None:
    """The term that a solve adds, or ``None`` for direct current throughout.

    With ``Engine.earth_galvanic_model=None`` it is added where the branches
    carry the other part of the same impedance: with an inductive conductor and
    a model of the earth return. ``"frequency"`` adds it to every solve,
    ``"dc"`` to none.

    The depth is that of the inductive wires, or of the shallowest point of the
    electrodes in a world without them, not that of the leakage. The solve leaves out the
    voltage induced by the current down a rod, and that current changes with
    the depth of the leakage just as the term does, with the opposite sign: a
    network with rods of 6 m is within 0.6 % of the solve with their induction
    at 1 kHz, up to 2 % with the depth of the leakage.

    Parameters
    ----------
    world
        World with its soil and electrodes.
    engine
        Engine; ``earth_galvanic_model`` and ``earth_inductive_model`` count.
    branches
        Branch block of the solve.
    points
        Midpoints ``(n, 3)`` of the segments in m.
    """
    model = engine.earth_galvanic_model
    if model == "dc" or (
        model is None
        and (
            branches.inductive_depth is None
            or engine.earth_inductive_model == "perfect_mirror"
        )
    ):
        return None
    depth = branches.inductive_depth
    if depth is None:
        depth = shallowest_point(world)
    assert world.soil is not None  # checked by every entry point
    return FrequencyTerm.of(points, world.soil, depth)


def galvanic_metadata(term: FrequencyTerm | None) -> dict[str, str | float]:
    """What a result records of the term; its potential is evaluated with it."""
    if term is None:
        return {"earth_galvanic_model": "dc"}
    return {"earth_galvanic_model": "frequency", "earth_galvanic_depth": term.depth}
