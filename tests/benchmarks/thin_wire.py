"""Independent thin-wire solver for reference values (homogeneous, two-layer).

A Galerkin method of moments with exact line-segment potentials, written from
the image series of the two-layer earth (Sunde 1968, Eq. (2.39), for points at
the surface; for buried points by the same method of images). It shares no code
with groundfield and imports nothing from it. Every segment carries its own
current; the segments of one net have one potential.

Conventions: SI units (Ω·m, m, A, V), soil surface at ``z = 0``, ``z`` positive
into the soil. A soil is ``(rho,)`` or ``(rho_1, rho_2, h_1)``.
"""

from __future__ import annotations

import math

import numpy as np

__all__ = ["ThinWire", "segment_potential"]

_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(8)
_NODES, _WEIGHTS = 0.5 * (_NODES + 1.0), 0.5 * _WEIGHTS


def _mean_inverse_distance(
    points: np.ndarray, start: np.ndarray, end: np.ndarray, radius: np.ndarray
) -> np.ndarray:
    """Mean of ``1/R`` over the segments ``start``-``end``, ``(n, m)``.

    Closed form ``ln((r1 + r2 + L) / (r1 + r2 - L)) / L`` with the distances to
    the segment ends taken to the wire surface (``radius``).
    """
    length = np.linalg.norm(end - start, axis=1)
    r1 = np.sqrt(((points[:, None] - start[None]) ** 2).sum(-1) + radius**2)
    r2 = np.sqrt(((points[:, None] - end[None]) ** 2).sum(-1) + radius**2)
    total = r1 + r2
    return np.log((total + length) / (total - length)) / length


def _images(
    soil: tuple[float, float, float], field: int, source: int, tol: float
) -> list[tuple[float, int, float]]:
    """Images ``(factor, sign, shift)``: a source depth ``z`` acts at ``sign z + shift``.

    ``field`` and ``source`` are the layers (1 or 2) of the observer and of the
    source; the factors contain ``rho / (4 pi)``. The series ends where
    ``|K|^n < tol``.
    """
    rho_1, rho_2, h = soil
    unit = 1.0 / (4.0 * math.pi)
    if rho_1 == rho_2:
        return [(rho_1 * unit, 1, 0.0), (rho_1 * unit, -1, 0.0)]
    k = (rho_2 - rho_1) / (rho_2 + rho_1)
    terms = range(int(math.log(tol) / math.log(abs(k))) + 2)
    c = rho_1 * unit
    if (field, source) == (1, 1):
        out = [(c, 1, 0.0), (c, -1, 0.0)]
        for n in terms:
            if n:
                f = c * k**n
                out += [(f, s, d * 2.0 * n * h) for s in (1, -1) for d in (1.0, -1.0)]
        return out
    if (field, source) == (2, 2):
        d = rho_2 * unit
        out = [(d, 1, 0.0), (-d * k, -1, 2.0 * h)]
        return out + [(d * (1.0 - k * k) * k**n, -1, -2.0 * n * h) for n in terms]
    up = -1.0 if source == 1 else 1.0
    out = []
    for n in terms:
        f = c * (1.0 + k) * k**n
        out += [(f, 1, up * 2.0 * n * h), (f, -1, -2.0 * n * h)]
    return out


def segment_potential(
    soil: tuple[float, ...],
    points: np.ndarray,
    start: np.ndarray,
    end: np.ndarray,
    radius: np.ndarray | float,
    *,
    tol: float = 1e-9,
    field_layer: np.ndarray | None = None,
) -> np.ndarray:
    """Potential in V per ampere of every segment at every point, ``(n, m)``.

    ``start`` and ``end`` are ``(m, 3)``; every segment lies in one layer. A
    point on the interface counts to the upper layer unless ``field_layer``
    gives the layer of every point.
    """
    full = (soil[0], soil[0], 1e9) if len(soil) == 1 else tuple(soil)
    points = np.atleast_2d(np.asarray(points, dtype=float))
    radius = np.broadcast_to(np.asarray(radius, dtype=float), (len(start),))
    source_layer = np.where(0.5 * (start + end)[:, 2] > full[2], 2, 1)
    if field_layer is None:
        field_layer = np.where(points[:, 2] > full[2], 2, 1)
    out = np.zeros((len(points), len(start)))
    for f in (1, 2):
        for s in (1, 2):
            i, j = np.nonzero(field_layer == f)[0], np.nonzero(source_layer == s)[0]
            if not i.size or not j.size:
                continue
            block = np.zeros((i.size, j.size))
            for factor, sign, shift in _images(full, f, s, tol):
                a, b = start[j].copy(), end[j].copy()
                a[:, 2] = sign * a[:, 2] + shift
                b[:, 2] = sign * b[:, 2] + shift
                block += factor * _mean_inverse_distance(points[i], a, b, radius[j])
            out[np.ix_(i, j)] = block
    return out


class ThinWire:
    """Thin-wire system; add wires, :meth:`solve`, then :meth:`potential`.

    Parameters
    ----------
    soil
        ``(rho,)`` or ``(rho_1, rho_2, h_1)`` in Ω·m and m.
    """

    def __init__(self, soil: tuple[float, ...]) -> None:
        self.soil = tuple(soil)
        self._start: list[np.ndarray] = []
        self._end: list[np.ndarray] = []
        self._radius: list[float] = []
        self._net: list[int] = []
        self._shell: list[float] = []
        self.currents = np.zeros(0)

    def wire(
        self, start, end, n: int, radius: float, net: int = 0, shell: float = 0.0
    ) -> None:
        """Straight wire in ``n`` equal segments, cut at the interface too.

        ``shell`` is the resistance per length in Ω·m of a concrete shell of
        outer radius ``radius``.
        """
        p, q = np.asarray(start, dtype=float), np.asarray(end, dtype=float)
        t = list(np.linspace(0.0, 1.0, n + 1))
        if len(self.soil) == 3 and (p[2] - self.soil[2]) * (q[2] - self.soil[2]) < 0:
            t.append((self.soil[2] - p[2]) / (q[2] - p[2]))
        t = np.unique(np.round(t, 12))
        for a, b in zip(t[:-1], t[1:], strict=True):
            self._start.append(p + (q - p) * a)
            self._end.append(p + (q - p) * b)
            self._radius.append(radius)
            self._net.append(net)
            self._shell.append(shell)

    def ring(self, center, ring_radius: float, n: int, radius: float, net=0) -> None:
        """Horizontal ring as a polygon of ``n`` sides and the same perimeter."""
        r = ring_radius * (math.pi / n) / math.sin(math.pi / n)
        angle = 2.0 * math.pi * np.arange(n + 1) / n
        x, y = center[0] + r * np.cos(angle), center[1] + r * np.sin(angle)
        corner = np.stack([x, y, np.full(n + 1, float(center[2]))], axis=1)
        for k in range(n):
            self.wire(corner[k], corner[k + 1], 1, radius, net)

    def _matrix(self, points: np.ndarray, layers: np.ndarray | None) -> np.ndarray:
        return segment_potential(
            self.soil,
            points,
            np.array(self._start),
            np.array(self._end),
            np.array(self._radius),
            field_layer=layers,
        )

    def solve(self, injected: dict[int, float]) -> np.ndarray:
        """Potential in V of every net for the injected currents in A.

        A net that is missing from ``injected`` is passive (0 A).
        """
        start, end = np.array(self._start), np.array(self._end)
        layers = None
        if len(self.soil) == 3:
            layers = np.where(0.5 * (start + end)[:, 2] > self.soil[2], 2, 1)
        matrix = np.zeros((len(start), len(start)))
        for x, w in zip(_NODES, _WEIGHTS, strict=True):
            matrix += w * self._matrix(start + (end - start) * x, layers)
        matrix = 0.5 * (matrix + matrix.T)
        length = np.linalg.norm(end - start, axis=1)
        matrix[np.diag_indices(len(start))] += np.array(self._shell) / length
        net = np.array(self._net)
        incidence = np.zeros((len(net), int(net.max()) + 1))
        incidence[np.arange(len(net)), net] = 1.0
        solved = np.linalg.solve(matrix, incidence)
        total = np.array([injected.get(k, 0.0) for k in range(incidence.shape[1])])
        nets = np.linalg.solve(incidence.T @ solved, total)
        self.currents = solved @ nets
        return nets

    def potential(self, points: np.ndarray) -> np.ndarray:
        """Potential in V at ``points`` ``(n, 3)`` after :meth:`solve`."""
        return self._matrix(np.atleast_2d(points), None) @ self.currents
