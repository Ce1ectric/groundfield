"""Method-of-moments backend with one current per segment (``mom``).

Resolution-scheme counterpart of the image backends (ADR-0001). The
``image`` backends approximate the current along an electrode by a
*uniform per unit length* profile; this backend solves for one current
per segment, so it resolves how the current distributes along and
between the electrodes of a cluster.

Method
------
1. Discretise every electrode into wire segments (same routine as the
   image backends; for two-layer soil the segments are split at the
   layer interface). With the line kernel the leaking pieces of a bare
   conductor are cut the same way; each piece stays one node.
2. Assemble the $N \\times N$ segment reaction matrix $Z$ from the
   Green's-function kernel of the matching image backend (homogeneous:
   source plus air image; two-layer: Tagg/Sunde series; geometries
   reaching below $h_1$: the cross-layer kernel of
   :mod:`groundfield.coupling.layered_green`). ``Engine.kernel`` selects
   how a segment enters it:

   - ``"line"`` (default): the current is spread evenly along
     the segment and the potential averaged along segment $i$, the
     **Galerkin** scheme with pulse functions
     (:mod:`groundfield.solver._line_kernel`);
   - ``"point"`` (the only one up to 2026.11.0): $Z_{ij}$ is the potential at
     the midpoint of segment $i$ of a unit point source at the midpoint of
     segment $j$, $Z_{ii}$ the analytic potential of the evenly loaded segment
     at its own surface plus images. This is **point matching**
     (collocation), a delta as test function (review pass 10, 10.31).

   Concrete-encased wires (``concrete_shell_coefficient_ohm_m``
   $= C$, ADR-0012) add the radial shell resistance of the segment,
   $C / \\Delta s_i$, to $Z_{ii}$ and the shell drop
   $C I_i / \\Delta s_i$ to the segment potential (the potential of
   the metal); the wire radius of such a wire is the outer radius of
   the shell. Since 2026.11; the image family carries the same term,
   and with one owner per segment it solves the same system.

   The matrix is assembled directly, entry by entry (review pass 10,
   10.59); up to 0.15.0 it was extracted by applying the kernel to the
   identity matrix, an $O(N^3)$ product per image term.
3. Solve the bordered system

   $$
   \\begin{bmatrix} Z & -C \\\\ C^{\\top} & 0 \\end{bmatrix}
   \\begin{bmatrix} I_\\text{seg} \\\\ \\varphi_c \\end{bmatrix}
   = \\begin{bmatrix} 0 \\\\ I_\\text{in} \\end{bmatrix}
   $$

   (plus one row and column per finite conductor branch and per
   impressed voltage source, whose current is an unknown and whose row
   fixes $\\varphi_a - \\varphi_r + Z_q I = U$, with the internal
   impedance $Z_q$ of the source), where $C$ is
   the segment-to-node membership matrix: every segment of a
   node sits at the node potential, and the segment currents of a node
   add up to its injected current. $Z$ is symmetric; the bordered
   matrix as assembled is not, and it is solved with a dense general LU
   (:func:`numpy.linalg.solve`).
4. Every node with galvanic contact to the soil is an unknown, also
   when it carries no source: a source-free cluster floats with zero
   net current (review pass 10, 10.29), which keeps transfer impedances
   reciprocal.
5. Report the node potentials and the segment currents with position,
   length and direction (the field evaluation takes them as lines or
   points like the matrix), in the same :class:`FieldResult` layout as the image
   backends.

Solve flow (review pass 10, 10.75)
----------------------------------
The backends of the ``mom`` family (``mom``, ``mom_sommerfeld`` and the
deprecated alias ``bem``) run through the shared solve pipeline of the
image family, :mod:`groundfield.solver._pipeline`:
:func:`~groundfield.solver._pipeline.discretise`,
:func:`~groundfield.solver._pipeline.inject` (impressed source
currents), :func:`~groundfield.solver._pipeline.build_topology`
(clusters, finite branches, distributed conductors),
:func:`~groundfield.solver._pipeline.assemble_branches` (inductive
branch block) and the burial-depth guard of the image family. Only the
solve step (one unknown current per segment instead of per electrode)
and the read-back of the node potentials are specific to the family;
they live in :func:`solve_point_matching`. Each backend supplies a
Green's-function object implementing the
:class:`~groundfield.solver._pipeline.ImageGreen` protocol plus the
reaction matrix and the segment-potential evaluation
(:class:`_PointMatchingGreen`). Up to 0.15.0 each backend carried its own
copy of the whole pipeline.

Accuracy
--------
- With the line kernel ``mom`` converges to the thin-wire solution. Against an
  independent Galerkin solution with graded segments, impedance with segments
  of 1 / 0.5 / 0.25 m: a 3 m rod (radius 8 mm, 100 Ω·m) +0.6 / +0.4 / +0.3 %,
  the same rod through $h_1$ = 2 m in 1000/30 Ω·m +1.4 / +1.0 / +0.7 %, two
  bonded 10 m strips 5 cm apart +0.4 / +0.3 / +0.2 %; the touch voltage 1 m
  beside them deviates by the same amounts. The remainder is the current that
  crowds at wire ends and at the interface.
- With the point kernel it does not converge: the exact potential of a
  collinear neighbour at the midpoint is $\\ln 3 / \\Delta s$ per unit current,
  the point source gives $1 / \\Delta s$ (−9 %), at every $\\Delta s$. The rod
  above drifts from −0.6 % (0.5 m) to −1.6 % (0.0625 m), its touch voltage to
  −2.2 %; the strips read +45 / +17 / +5 %
  (:class:`~groundfield.solver.PointKernelDistanceWarning`).
- A rod or a bare lead that ends a short way inside a more conductive layer reads
  high, because its current crowds at the end. With 0.5 m segments in
  1000/30 Ω·m: up to +3.7 % 5 cm beyond $h_1$, +2.8 % 20 cm and +2.0 % 50 cm, up
  to +6.5 % in 10000/100 Ω·m; segments shorter than half of the part beyond
  $h_1$ reduce it. An end within one wire radius of the interface is a
  limit of the thin-wire model
  (:class:`~groundfield.solver.InterfaceContactWarning`).
- For $\\rho_2 = \\rho_1$ the two-layer kernel collapses onto the
  homogeneous one bit-exactly; a :class:`MultiLayerSoil` is solved on
  its canonical stack (equal adjacent layers merged, 10.48) and must
  reduce to at most two layers.

Limitations
-----------
- Dense $N \\times N$ matrix and one dense LU per inductive frequency.
  A galvanic world is factorised once for all frequencies, also when a
  voltage source has an internal inductance (its $j\\omega L$ enters a
  V × V Schur complement per frequency, :func:`_point_matching_source_sweep`;
  audit W2R2-02).
- $n \\ge 3$ distinct soil layers: use ``mom_sommerfeld``, which
  shares this discretisation and evaluates the layered kernel by
  quadrature.
- With ``kernel="point"`` wires close along a layer interface raise
  (:func:`~groundfield.solver._guards._check_point_interface_diagonal`): the
  midpoint of a segment has to lie at least 0.1 segment lengths from the
  interface, 0.387 with every wire above it. The line kernel solves them.
"""

from __future__ import annotations

import warnings
from functools import partial
from typing import TYPE_CHECKING, NamedTuple, Protocol

import numpy as np

from groundfield.soil.models import HomogeneousSoil, MultiLayerSoil, TwoLayerSoil
from groundfield.solver import _frame, _pipeline
from groundfield.solver._frequency_term import (
    FrequencyTerm,
    galvanic_metadata,
    term_of_solve,
)
from groundfield.solver._guards import (
    _check_point_interface_diagonal,
    _check_segment_depths,
    _warn_nested_wires,
)
from groundfield.solver._kernels import DEFAULT_KERNEL, HalfSpaceKernel
from groundfield.solver._layered import canonical_soil
from groundfield.solver._pipeline import (
    SegmentArrays,
    Solution,
)
from groundfield.solver._series import (
    ImageSeries,
    SeriesTruncationWarning,
    _series_tail_bound,
)
from groundfield.solver._topology import (
    _has_source_reactance,
    _shell_diagonal,
    _source_reactance_entries,
    _voltage_source_entries,
    _voltage_source_rhs,
)
from groundfield.solver.image_2layer import (
    _two_layer_self_kernel_factory,
    _TwoLayerKernel,
)
from groundfield.solver.result import FieldResult, PointSource
from groundfield.utils.logging import get_logger

if TYPE_CHECKING:  # pragma: no cover
    from collections.abc import Callable, Sequence

    from groundfield.soil.models import SoilModel
    from groundfield.solver._discretize import _Segment
    from groundfield.solver._pipeline import (
        BranchModel,
        Discretisation,
        ImpressedVoltage,
        Topology,
    )
    from groundfield.solver._topology import VoltageTerminals
    from groundfield.solver.engine import Engine
    from groundfield.world import World

__all__ = ["solve_mom"]

_log = get_logger(__name__)


# ---------------------------------------------------------------------
# Z-matrix assembly
# ---------------------------------------------------------------------


def _build_Z_homogeneous(
    seg_points: np.ndarray,
    seg_lengths: np.ndarray,
    wire_radii: np.ndarray,
    rho: float,
) -> np.ndarray:
    """Full N×N point-kernel reaction matrix for homogeneous soil, in Ω.

    Assembled directly by :meth:`HalfSpaceKernel.matrix` (10.59):
    $\\rho/(4\\pi)$ times the point kernel $1/r + 1/r'$ off the
    diagonal and the line self-potential on it. Bit-identical to the
    historic extraction ``_self_corrected_kernel(..., eye(N), rho)``
    without its $O(N^3)$ product.

    Parameters
    ----------
    seg_points, seg_lengths, wire_radii
        Segment midpoints (m), lengths (m) and wire radii (m).
    rho
        Soil resistivity in Ω·m.
    """
    return HalfSpaceKernel(rho).matrix(seg_points, seg_lengths, wire_radii)


def _build_Z_two_layer(
    seg_points: np.ndarray,
    seg_lengths: np.ndarray,
    wire_radii: np.ndarray,
    soil: TwoLayerSoil,
    max_terms: int,
    tol: float,
    directions: np.ndarray | None = None,
) -> np.ndarray:
    """Full N×N point-kernel reaction matrix for 2-layer soil, in Ω.

    Assembled directly by the Tagg/Sunde reaction operator of
    :func:`groundfield.solver.image_2layer._two_layer_self_kernel_factory`
    (``matrix()``, 10.59; the cross-layer path of ADR-0007 when a
    segment reaches the interface). Bit-identical to the historic
    ``kernel(..., eye(N))`` extraction, which cost one $N \\times N$ by
    $N \\times N$ product per image term.

    Parameters
    ----------
    seg_points, seg_lengths, wire_radii
        Segment midpoints (m), lengths (m) and wire radii (m).
    soil
        Two-layer soil.
    max_terms, tol
        Tagg/Sunde truncation (term count, dimensionless tail bound).
    directions
        Unit tangents, shape ``(N, 3)``, for the cross-layer diagonal;
        ``None`` takes every segment as vertical.
    """
    kernel = _two_layer_self_kernel_factory(
        soil,
        max_terms,
        tol,
        allow_cross_layer=True,
        directions=directions,
    )
    return kernel.matrix(seg_points, seg_lengths, wire_radii)


# ---------------------------------------------------------------------
# Per-segment solve
# ---------------------------------------------------------------------


def _solvable_nodes(
    cluster_id: dict[str, str],
    elec_to_segidx: dict[str, list[int]],
    finite_branches: list[tuple[str, str, float]],
) -> set[str]:
    """Nodes that enter the linear system of the per-segment solve.

    A node is a galvanic cluster root, a conductor pseudo-node or an
    interior node of a distributed conductor. Nodes connected through
    finite branches form components; every node of a component that
    owns at least one leakage segment is an unknown. A component
    without any segment (no galvanic contact to the soil anywhere)
    would have an undetermined potential and is left out.

    Parameters
    ----------
    cluster_id
        Node name -> cluster root, including pseudo- and interior nodes.
    elec_to_segidx
        Node name -> indices of its leakage segments.
    finite_branches
        ``(node_a, node_b, R)`` branch list (R in Ω, unused here).

    Returns
    -------
    set[str]
        Cluster roots / node names of the unknown potentials.
    """
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    nodes = set(cluster_id.values())
    for n in nodes:
        find(n)
    for a, b, _R in finite_branches:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    grounded = {find(cluster_id[name]) for name, idxs in elec_to_segidx.items() if idxs}
    return {n for n in parent if find(n) in grounded}


def _floating_clusters(
    elec_input_current: dict[str, complex],
    cluster_id: dict[str, str],
    finite_branches: list[tuple[str, str, float]],
    electrode_names: set[str],
    driven_nodes=(),
) -> set[str]:
    """Electrode clusters with neither a source nor a finite branch.

    Their net leakage current is zero by Kirchhoff's current law; the
    reported per-electrode currents are made to sum to exactly zero (see
    :func:`_node_results`), so :meth:`FieldResult.cluster_impedance`
    returns ``nan`` for them instead of a ratio of round-off.
    ``driven_nodes`` names further driven nodes (the terminals of the
    voltage sources).
    """
    sourced = {cluster_id[e] for e, ic in elec_input_current.items() if ic != 0j}
    sourced |= {cluster_id[n] for n in driven_nodes}
    linked = {a for a, _b, _R in finite_branches} | {b for _a, b, _R in finite_branches}
    roots = {cluster_id[e] for e in electrode_names}
    return roots - sourced - linked


def _node_results(
    *,
    elec_to_segidx: dict[str, list[int]],
    phi_per_freq: list[np.ndarray],
    sc_per_freq: list[np.ndarray],
    cluster_id: dict[str, str],
    electrode_names: set[str],
    floating: set[str],
    n_freq: int,
) -> tuple[
    dict[str, list[complex]],
    dict[str, list[complex]],
    dict[str, list[complex]],
    dict[str, list[complex]],
]:
    """Per-node potentials (V) and leakage currents (A) of a solve.

    The scheme gives every segment of a node the same potential, so the
    plain segment mean is the node potential (to round-off). Members of a floating cluster report currents that sum
    to exactly zero in the member order of :attr:`FieldResult.clusters`
    (sorted names): a single member reports ``0``; with several members
    the last one absorbs the round-off residual of the solve.

    Returns
    -------
    electrode_potentials, electrode_currents, conductor_potentials, conductor_currents
        Mappings ``name -> value per frequency``.
    """
    electrode_potentials: dict[str, list[complex]] = {}
    electrode_currents: dict[str, list[complex]] = {}
    conductor_potentials: dict[str, list[complex]] = {}
    conductor_currents: dict[str, list[complex]] = {}
    for ename, idxs in elec_to_segidx.items():
        if not idxs:
            continue
        u_list = [complex(np.mean(phi_per_freq[k][idxs])) for k in range(n_freq)]
        i_list = [complex(sc_per_freq[k][idxs].sum()) for k in range(n_freq)]
        if ename in electrode_names:
            electrode_potentials[ename] = u_list
            electrode_currents[ename] = i_list
        else:
            conductor_potentials[ename] = u_list
            conductor_currents[ename] = i_list
    for root in floating:
        members = sorted(
            n
            for n in electrode_currents
            if n in electrode_names and cluster_id[n] == root
        )
        if not members:
            continue
        for k in range(n_freq):
            if len(members) == 1:
                electrode_currents[members[0]][k] = 0j
                continue
            # Same left-to-right summation as FieldResult.cluster_impedance,
            # so the cluster total is s + (-s) == 0 exactly.
            rest = sum(electrode_currents[m][k] for m in members[:-1])
            electrode_currents[members[-1]][k] = -complex(rest)
    return (
        electrode_potentials,
        electrode_currents,
        conductor_potentials,
        conductor_currents,
    )


class _PointMatchingSystem(NamedTuple):
    """Real augmented system of the per-segment solve (private).

    Assembled by :func:`_point_matching_system`; the unknowns are, in this
    order, the currents of the ``n_seg`` active segments (A), the
    potentials of the ``n_nodes`` active nodes (V), the currents of the
    ``n_branches`` active finite branches (A) and one current (A) per
    voltage source. The voltage-source rows carry $\\operatorname{Re} Z_q$
    only (:func:`~groundfield.solver._topology._voltage_source_entries`).
    """

    A: np.ndarray
    b_re: np.ndarray
    b_im: np.ndarray
    n_seg: int
    n_nodes: int
    n_branches: int
    active_segments: np.ndarray
    active_clusters: list[str]
    active_branch_indices: list[int]


def _point_matching_system(
    Z: np.ndarray,
    elec_input_current: dict[str, complex],
    cluster_id: dict[str, str],
    elec_to_segidx: dict[str, list[int]],
    finite_branches: list[tuple[str, str, float]],
    voltage_sources: list[VoltageTerminals],
    soil_term: Callable[[np.ndarray, np.ndarray], None] | None = None,
) -> _PointMatchingSystem | None:
    """Assemble the system of :func:`_point_matching_solve`.

    It is real unless ``soil_term`` adds to the block of the segments.

    Returns ``None`` when the solution is zero: no source at all, or no
    node with galvanic contact to the soil.
    """
    # Aggregate input current per cluster.
    cluster_input: dict[str, complex] = {}
    for ename, ic in elec_input_current.items():
        if ic == 0j:
            continue
        cluster_input.setdefault(cluster_id[ename], 0j)
        cluster_input[cluster_id[ename]] += ic

    if not cluster_input and not voltage_sources:
        # No source anywhere: the (non-singular) system has the zero
        # solution.
        return None

    # Unknowns (review pass 10, 10.29): every node of every connected
    # component that owns at least one leakage segment — not only the
    # components that carry a source. A component without a source is
    # a floating conductor system: zero net current, potential set by
    # the field of the others, current distribution free. Up to 0.15.0
    # such clusters were dropped and their potential read back as the
    # mean of the incident field, which broke the reciprocity of
    # transfer impedances (1.1 % to 146 %). For worlds in which every
    # component carries a source the unknown set, its ordering and
    # hence the solution are bit-identical to the historic scheme.
    active_set = _solvable_nodes(cluster_id, elec_to_segidx, finite_branches)
    if not active_set:
        return None

    active_clusters = sorted(active_set)
    K_a = len(active_clusters)
    cluster_idx = {c: k for k, c in enumerate(active_clusters)}

    # Active segments: those whose owning node lies in the solvable set
    # (in practice every segment).
    active_seg_indices: list[int] = []
    seg_to_active_cluster: list[int] = []
    for ename, idxs in elec_to_segidx.items():
        c = cluster_id[ename]
        if c not in active_set:
            continue
        for s in idxs:
            active_seg_indices.append(s)
            seg_to_active_cluster.append(cluster_idx[c])
    active_seg_indices_arr = np.array(active_seg_indices, dtype=int)
    N_a = active_seg_indices_arr.size

    # Active branches: those entirely inside the active set, plus
    # their original ordinal so that an inductance matrix passed in
    # with the same ordering as ``finite_branches`` can be restricted
    # to the active subset.
    active_branch_indices: list[int] = []
    active_branches: list[tuple[str, str, float]] = []
    for idx, (a, b, R) in enumerate(finite_branches):
        if a in active_set and b in active_set:
            active_branch_indices.append(idx)
            active_branches.append((a, b, R))
    M_a = len(active_branches)

    # Build the augmented system A · x = b (voltage sources last).
    n_volt = len(voltage_sources)
    n_unknowns = N_a + K_a + M_a + n_volt
    A = np.zeros((n_unknowns, n_unknowns), dtype=complex if soil_term else float)
    # Block 1: Z_seg · I_seg − C_s · phi_n = 0
    A[:N_a, :N_a] = Z[np.ix_(active_seg_indices_arr, active_seg_indices_arr)]
    if soil_term is not None:
        soil_term(A[:N_a, :N_a], active_seg_indices_arr)
    for i, k in enumerate(seg_to_active_cluster):
        A[i, N_a + k] = -1.0
    # Block 2: KCL per cluster:  C_s^T · I_seg + B^T · I_b = I_in
    for k in range(K_a):
        for i, kk in enumerate(seg_to_active_cluster):
            if kk == k:
                A[N_a + k, i] = 1.0
    for m, (a, b, _R) in enumerate(active_branches):
        ka = cluster_idx[a]
        kb = cluster_idx[b]
        A[N_a + ka, N_a + K_a + m] = +1.0
        A[N_a + kb, N_a + K_a + m] = -1.0
    # Block 3: Branch Ohm's law:  phi_a − phi_b = R · I_b
    #   ⇔  +phi_a − phi_b − R · I_b = 0
    for m, (a, b, R) in enumerate(active_branches):
        ka = cluster_idx[a]
        kb = cluster_idx[b]
        A[N_a + K_a + m, N_a + ka] = +1.0
        A[N_a + K_a + m, N_a + kb] = -1.0
        A[N_a + K_a + m, N_a + K_a + m] = -R
    if n_volt:
        _voltage_source_entries(
            A, voltage_sources, cluster_idx, node_offset=N_a, first=N_a + K_a + M_a
        )

    # Right-hand side.
    b_re = np.zeros(n_unknowns)
    b_im = np.zeros(n_unknowns)
    for k, c in enumerate(active_clusters):
        ic = cluster_input.get(c, 0j)
        b_re[N_a + k] = ic.real
        b_im[N_a + k] = ic.imag
    if n_volt:
        _voltage_source_rhs(b_re, b_im, voltage_sources, first=N_a + K_a + M_a)

    return _PointMatchingSystem(
        A=A,
        b_re=b_re,
        b_im=b_im,
        n_seg=N_a,
        n_nodes=K_a,
        n_branches=M_a,
        active_segments=active_seg_indices_arr,
        active_clusters=active_clusters,
        active_branch_indices=active_branch_indices,
    )


def _point_matching_solve(
    Z: np.ndarray,
    elec_input_current: dict[str, complex],
    cluster_id: dict[str, str],
    elec_to_segidx: dict[str, list[int]],
    n_segments: int,
    finite_branches: list[tuple[str, str, float]] | None = None,
    omega: float = 0.0,
    inductance_matrix: np.ndarray | None = None,
    carson_correction: np.ndarray | None = None,
    voltage_sources: list[VoltageTerminals] | None = None,
    source_currents: list[complex] | None = None,
    soil_term: Callable[[np.ndarray, np.ndarray], None] | None = None,
) -> tuple[np.ndarray, dict[str, complex]]:
    """Solve the linear system with one current per segment.

    In addition to the per-segment leakage currents and the per-node
    potentials, the system carries one branch current per
    finite-impedance conductor that connects two nodes. (Up to 0.15.0
    this function was called ``_galerkin_solve``, which is kept as an
    alias. Whether the scheme is Galerkin or point matching is decided by
    the kernel that filled $Z_\\text{seg}$, see the module docstring.)

    Mathematically the linear system is

    $$
    \\begin{bmatrix}
        Z_\\text{seg} & -C_s & 0 \\\\
        C_s^{\\top} & 0 & B^{\\top} \\\\
        0 & B & R_b
    \\end{bmatrix}
    \\begin{bmatrix}
        \\mathbf{I}_\\text{seg} \\\\
        \\boldsymbol{\\varphi}_n \\\\
        \\mathbf{I}_b
    \\end{bmatrix} =
    \\begin{bmatrix}
        \\mathbf{0} \\\\ \\mathbf{I}_\\text{in} \\\\ \\mathbf{0}
    \\end{bmatrix},
    $$

    with $C_s$ the segment-to-cluster incidence matrix and
    $B$ the branch-to-cluster incidence matrix (``+1`` at the
    branch start, ``−1`` at its end). For
    ``finite_branches in (None, [])`` the system collapses exactly to
    the bordered (N_a + K_a) × (N_a + K_a) system of the module docstring.

    Impressed voltage sources (2026.11) border the system once more, as
    in the image family (modified nodal analysis,
    :func:`~groundfield.solver._topology._voltage_source_entries`): one
    unknown per source, its current, after the branch currents, and one
    row $\\varphi_a - \\varphi_r + Z_q I_v = U$ with the internal
    impedance $Z_q$ of the source on the diagonal (user decision D1).
    ``voltage_sources`` holds one
    :class:`~groundfield.solver._topology.VoltageTerminals` per source
    (cluster roots, ``root_r`` ``None`` for remote earth, U in V, Z_q in
    Ω at ``omega``); ``source_currents``, if given, receives their
    currents in A. A reactive $Z_q$ takes the complex path also without
    inductive branches.

    ``soil_term(block, segments)`` adds the part of $Z_\\text{seg}$ at
    ``omega`` between ``segments`` to the complex ``block`` in place
    (:meth:`FrequencyTerm.add_to
    <groundfield.solver._frequency_term.FrequencyTerm.add_to>`).

    Unknown set (review pass 10, 10.29): *every* node of a component
    (nodes joined by finite branches) that has galvanic contact to the
    soil, also when the component carries no source. A source-free
    component is a floating conductor system — its KCL rows have a zero
    right-hand side, so its net leakage current vanishes while its
    segment currents redistribute until its surface is an equipotential
    at the potential the field of the other clusters imposes. Because
    the segment matrix is symmetric, transfer impedances obtained from
    two solves are then reciprocal. Up to 0.15.0 source-free components
    were dropped (zero current) and their potential was read back as the
    incident field, non-reciprocal by up to 146 %.

    Returns
    -------
    seg_currents : np.ndarray, shape (N,)
        Per-segment leakage current in A (complex).
    cluster_potential : dict[cluster_root, complex]
        Common potential per node in V (also solved as part of the
        linear system).
    """
    if finite_branches is None:
        finite_branches = []
    voltage_sources = list(voltage_sources or [])
    seg_currents = np.zeros(n_segments, dtype=complex)
    cluster_potential: dict[str, complex] = {}
    system = _point_matching_system(
        Z,
        elec_input_current,
        cluster_id,
        elec_to_segidx,
        finite_branches,
        voltage_sources,
        soil_term,
    )
    if system is None:
        return seg_currents, cluster_potential
    A, b_re, b_im = system.A, system.b_re, system.b_im
    N_a, K_a, M_a = system.n_seg, system.n_nodes, system.n_branches
    active_seg_indices_arr = system.active_segments
    active_clusters = system.active_clusters
    active_branch_indices = system.active_branch_indices

    use_inductive = inductance_matrix is not None and omega != 0.0 and M_a > 0
    reactive = _has_source_reactance(voltage_sources)

    I_active: np.ndarray
    phi_active: np.ndarray
    i_volt: np.ndarray
    if not use_inductive and not reactive:
        # DC / no-inductive fast path: A is real; one LU factorisation
        # for both right-hand sides (multi-RHS, ADR-0010 Tier 1).
        sol = np.linalg.solve(A, np.column_stack([b_re, b_im]))
        sol_re, sol_im = sol[:, 0], sol[:, 1]
        I_active = sol_re[:N_a] + 1j * sol_im[:N_a]
        phi_active = sol_re[N_a : N_a + K_a] + 1j * sol_im[N_a : N_a + K_a]
        i_volt = sol_re[N_a + K_a + M_a :] + 1j * sol_im[N_a + K_a + M_a :]
    elif not use_inductive:
        # A reactive internal impedance of a voltage source (D1) in a
        # system without inductive branches: complex constraint rows.
        A_c = A.astype(complex, copy=False)
        _source_reactance_entries(A_c, voltage_sources, first=N_a + K_a + M_a)
        sol = np.linalg.solve(A_c, b_re + 1j * b_im)
        I_active = sol[:N_a]
        phi_active = sol[N_a : N_a + K_a]
        i_volt = sol[N_a + K_a + M_a :]
    else:
        # Inductive coupling: the branch block carries jω·L, with
        # ``inductance_matrix`` covering the full ``finite_branches``
        # ordering; restrict to the active subset.
        assert inductance_matrix is not None  # part of use_inductive
        n_total_branches = inductance_matrix.shape[0]
        if inductance_matrix.shape != (
            n_total_branches,
            n_total_branches,
        ) or n_total_branches != len(finite_branches):
            raise ValueError(
                f"inductance_matrix shape {inductance_matrix.shape} does "
                f"not match number of finite_branches "
                f"({len(finite_branches)})."
            )
        L_active = inductance_matrix[
            np.ix_(active_branch_indices, active_branch_indices)
        ]
        # ADR-0005 optional Carson correction.
        dZ_carson_active: np.ndarray | None = None
        if carson_correction is not None:
            if carson_correction.shape != inductance_matrix.shape:
                raise ValueError(
                    f"carson_correction shape {carson_correction.shape} "
                    f"must match inductance_matrix {inductance_matrix.shape}."
                )
            dZ_carson_active = carson_correction[
                np.ix_(active_branch_indices, active_branch_indices)
            ]
        A_c = A.astype(complex, copy=False)
        for m in range(M_a):
            row = N_a + K_a + m
            for m_prime in range(M_a):
                contrib = 1j * omega * L_active[m, m_prime]
                if dZ_carson_active is not None:
                    contrib += dZ_carson_active[m, m_prime]
                if m_prime == m:
                    A_c[row, N_a + K_a + m_prime] -= contrib
                else:
                    A_c[row, N_a + K_a + m_prime] = -contrib
        if reactive:
            _source_reactance_entries(A_c, voltage_sources, first=N_a + K_a + M_a)
        b_c = b_re + 1j * b_im
        sol = np.linalg.solve(A_c, b_c)
        I_active = sol[:N_a]
        phi_active = sol[N_a : N_a + K_a]
        i_volt = sol[N_a + K_a + M_a :]

    seg_currents[active_seg_indices_arr] = I_active
    for k, c in enumerate(active_clusters):
        cluster_potential[c] = complex(phi_active[k])
    if source_currents is not None:
        source_currents[:] = [complex(i) for i in i_volt]

    return seg_currents, cluster_potential


def _point_matching_source_sweep(
    Z: np.ndarray,
    elec_input_current: dict[str, complex],
    cluster_id: dict[str, str],
    elec_to_segidx: dict[str, list[int]],
    n_segments: int,
    finite_branches: list[tuple[str, str, float]],
    voltage_sources: Sequence[list[VoltageTerminals]],
    potentials: Callable[[np.ndarray], np.ndarray],
) -> list[tuple[np.ndarray, np.ndarray, dict[str, complex], list[complex]]] | None:
    """Galvanic per-segment solves at several reactances of the sources.

    The system of a galvanic world (no inductive branch) depends on the
    frequency only through the reactance $\\omega L$ of its voltage
    sources, on the diagonal of their constraint rows (user decision D1).
    With the unknowns split into $x_1$ (segment currents, node
    potentials, branch currents) and $x_2$ (the V source currents),

    $$
    \\begin{bmatrix} A_{11} & A_{12} \\\\ A_{21} & A_{22} + j\\omega L
    \\end{bmatrix}
    \\begin{bmatrix} x_1 \\\\ x_2 \\end{bmatrix} =
    \\begin{bmatrix} b_1 \\\\ b_2 \\end{bmatrix},
    $$

    the real block $A_{11}$ (the system of the same world with its
    voltage sources open) is factorised **once**, with the V + 2 real
    right-hand sides $[\\operatorname{Re} b_1, \\operatorname{Im} b_1,
    A_{12}]$, and every frequency solves only the V × V Schur complement

    $$
    \\bigl(A_{22} - A_{21} A_{11}^{-1} A_{12} + j\\omega L\\bigr)\\,x_2
    = b_2 - A_{21} A_{11}^{-1} b_1 ,
    \\qquad x_1 = A_{11}^{-1} b_1 - A_{11}^{-1} A_{12}\\,x_2 ,
    $$

    exactly (audit W2R2-02; the complement is $\\operatorname{diag} Z_q$
    plus the transfer impedances between the source terminals). The
    segment potentials are linear in the segment currents, so they are
    evaluated once for the V + 1 columns of $x_1$ and combined per
    frequency the same way. Up to then the whole complex segment system
    was factorised at every frequency, ×28 the R-only solve at 20
    frequencies on 1 488 segments.

    Parameters
    ----------
    Z, elec_input_current, cluster_id, elec_to_segidx, n_segments, finite_branches
        As for :func:`_point_matching_solve`.
    voltage_sources
        The :class:`~groundfield.solver._topology.VoltageTerminals` of the
        sources at each angular frequency, in source order; they differ in
        $\\operatorname{Im} Z_q$ only.
    potentials
        ``seg_currents -> segment-midpoint potentials`` (A → V), linear.

    Returns
    -------
    list of tuple, or None
        Per entry of ``voltage_sources``: the segment currents in A, the
        segment-midpoint potentials in V, the node potentials in V and the
        source currents in A, as :func:`_point_matching_solve` returns and
        fills them; ``None`` if the solution is zero (no node with soil
        contact), which the caller solves the usual way.
    """
    terminals_0 = list(voltage_sources[0])
    system = _point_matching_system(
        Z,
        elec_input_current,
        cluster_id,
        elec_to_segidx,
        finite_branches,
        terminals_0,
    )
    if system is None:
        return None
    A, b_re, b_im = system.A, system.b_re, system.b_im
    N_a, K_a = system.n_seg, system.n_nodes
    n1 = N_a + K_a + system.n_branches
    A21 = A[n1:, :n1]
    # The one factorisation: A11 with V + 2 real right-hand sides.
    Y = np.linalg.solve(
        A[:n1, :n1], np.column_stack([b_re[:n1], b_im[:n1], A[:n1, n1:]])
    )
    y = Y[:, 0] + 1j * Y[:, 1]
    W = Y[:, 2:]
    S0 = A[n1:, n1:] - A21 @ W
    g = (b_re[n1:] + 1j * b_im[n1:]) - (A21 @ Y[:, 0] + 1j * (A21 @ Y[:, 1]))
    active = system.active_segments

    def on_segments(column: np.ndarray) -> np.ndarray:
        seg = np.zeros(n_segments, dtype=complex)
        seg[active] = column[:N_a]
        return seg

    # Segment potentials of the V + 1 solution columns (the map is linear).
    phi_y = potentials(on_segments(y))
    phi_w = np.column_stack(
        [potentials(on_segments(W[:, v])) for v in range(W.shape[1])]
    )
    out: list[tuple[np.ndarray, np.ndarray, dict[str, complex], list[complex]]] = []
    for terminals in voltage_sources:
        S = S0.astype(complex)
        _source_reactance_entries(S, list(terminals), first=0)
        i_volt = np.linalg.solve(S, g)
        x1 = y - (W @ i_volt.real + 1j * (W @ i_volt.imag))
        cluster_potential = {
            c: complex(x1[N_a + k]) for k, c in enumerate(system.active_clusters)
        }
        out.append(
            (
                on_segments(x1),
                phi_y - phi_w @ i_volt,
                cluster_potential,
                [complex(i) for i in i_volt],
            )
        )
    return out


#: Historic name (up to 0.15.0; 10.31).
_galerkin_solve = _point_matching_solve


# ---------------------------------------------------------------------
# Shared pipeline of the ``mom`` family (10.75)
# ---------------------------------------------------------------------


class _ReactionKernel(Protocol):
    """Reaction operator that can also return its full matrix.

    A :data:`~groundfield.solver._pipeline.SelfKernel` with
    :meth:`matrix`, which the per-segment solve needs.
    """

    @property
    def materialised(self) -> bool:
        """Whether a call uses stored matrices."""
        ...

    def matrix(
        self, seg_points: np.ndarray, seg_lengths: np.ndarray, wire_radii: np.ndarray
    ) -> np.ndarray:
        """Reaction matrix in Ω, ``N × N``."""
        ...

    def __call__(
        self,
        seg_points: np.ndarray,
        seg_lengths: np.ndarray,
        wire_radii: np.ndarray,
        currents: np.ndarray,
    ) -> np.ndarray:
        """Segment-midpoint potentials in V of ``currents`` in A."""
        ...


class _PointMatchingGreen:
    """Soil-specific part of the backends of the ``mom`` family.

    Implements the :class:`~groundfield.solver._pipeline.ImageGreen`
    protocol of the shared pipeline — ``backend``, ``where``,
    ``layer_interfaces``, ``soil_resistivity``,
    ``reference_resistivity``, :meth:`prepare` and :meth:`metadata` —
    and adds what the per-segment solve needs on top: the full reaction
    matrix (:meth:`reaction_matrix`) and the segment-midpoint potentials
    of a solved current distribution (:meth:`segment_potentials`).

    Subclasses set the attributes in ``__init__`` and implement
    :meth:`prepare`.

    Attributes
    ----------
    backend
        Backend label stored in :attr:`FieldResult.backend`.
    where
        Caller label used in warning and error messages.
    soil
        Canonical soil model (10.48) stored in :attr:`FieldResult.soil`.
    layer_interfaces
        Interface depths in m at which the discretisation splits wires,
        or ``None``.
    soil_resistivity
        Upper-layer resistivity in Ω·m (:attr:`FieldResult.soil_resistivity`).
    reference_resistivity
        Resistivity in Ω·m of the reference skin depth reported for
        inductive worlds without an earth-return conductivity.
    kernel
        Source form of a segment, ``"line"`` or ``"point"``
        (:attr:`Engine.kernel`).
    """

    backend: str
    where: str
    soil: SoilModel
    layer_interfaces: tuple[float, ...] | None
    soil_resistivity: float
    reference_resistivity: float
    kernel: str

    def prepare(
        self, segments: list[_Segment], arrays: SegmentArrays, *, stacklevel: int
    ) -> _ReactionKernel:
        """Reaction operator of the discretised geometry (``matrix()`` and call)."""
        raise NotImplementedError

    def reaction_matrix(
        self, kernel: _ReactionKernel, arrays: SegmentArrays
    ) -> np.ndarray:
        """Full ``N × N`` reaction matrix in Ω, assembled directly (10.59)."""
        return kernel.matrix(arrays.points, arrays.lengths, arrays.radii)

    def segment_potentials(
        self,
        kernel: _ReactionKernel,
        Z: np.ndarray,
        arrays: SegmentArrays,
        seg_currents: np.ndarray,
    ) -> np.ndarray:
        """Segment-midpoint potentials (V) of the segment currents ``seg_currents`` (A).

        The default is the product with the assembled matrix,
        ``Z @ Re(I) + j Z @ Im(I)``.
        """
        return Z @ seg_currents.real + 1j * (Z @ seg_currents.imag)

    def metadata(self, solution: Solution, *, stacklevel: int) -> dict:
        """Backend-specific metadata (may warn about the solve)."""
        return {}


class _MomGreen(_PointMatchingGreen):
    """Green's function of ``mom``: the closed-form image-family kernels.

    Homogeneous soil uses the half-space kernel
    (:class:`~groundfield.solver._kernels.HalfSpaceKernel`), two-layer
    soil the Tagg/Sunde series, and a geometry that reaches the layer
    interface the cross-layer kernel of ADR-0007 for every pair.

    Parameters
    ----------
    soil
        Canonical soil: :class:`HomogeneousSoil` or :class:`TwoLayerSoil`.
    max_terms, tol
        Tagg/Sunde truncation (term count, dimensionless tail bound).
    kernel
        ``"line"`` (every segment a uniform line current, Galerkin entries) or
        ``"point"`` (:attr:`Engine.kernel`).
    far_field
        Form of the far images with the line kernel
        (:attr:`Engine.image_far_field`).
    """

    backend = "mom"
    where = "mom"
    soil: HomogeneousSoil | TwoLayerSoil

    def __init__(
        self,
        soil: HomogeneousSoil | TwoLayerSoil,
        max_terms: int,
        tol: float,
        *,
        kernel: str,
        far_field: str,
    ) -> None:
        self.soil = soil
        self.max_terms = max_terms
        self.tol = tol
        self.kernel = kernel
        self.far_field = far_field
        if isinstance(soil, TwoLayerSoil):
            self.layer_interfaces = (soil.h_1,)
            self.soil_resistivity = float(soil.rho_1)
        else:
            self.layer_interfaces = None
            self.soil_resistivity = float(soil.rho)
        self.reference_resistivity = self.soil_resistivity

    def prepare(
        self, segments: list[_Segment], arrays: SegmentArrays, *, stacklevel: int
    ) -> _ReactionKernel:
        """Reaction operator; the cross-layer path when a segment reaches ``h_1``."""
        soil = self.soil
        if isinstance(soil, HomogeneousSoil):
            return self.reaction_operator(arrays)
        # Cross-layer support (audit 2026-07-08, WP-D3): the shared
        # self-kernel factory dispatches to the rigorous ADR-0007
        # Sommerfeld path when any segment sits at or below h_1. mom is
        # the engine that *solves* the per-segment current distribution —
        # exactly the tool to quantify the image family's uniform-leakage
        # bias across the interface.
        z_max = arrays.points[:, 2].max()
        if z_max >= soil.h_1:
            _log.info(
                "mom: cross-layer geometry (z_max = %.3f m >= h_1 = "
                "%.3f m) — using the ADR-0007 Sommerfeld kernel.",
                z_max,
                soil.h_1,
            )
        if self.kernel == "point":
            _check_point_interface_diagonal(
                segments,
                arrays.points,
                arrays.lengths,
                arrays.tangents(),
                float(soil.h_1),
                backend="'mom' (kernel='point')",
                remedy="Use the default kernel (kernel=None or 'line'), which "
                "integrates these segments exactly",
                cross_layer=bool(z_max >= soil.h_1),
            )
        return self.reaction_operator(arrays)

    def reaction_operator(
        self, arrays: SegmentArrays
    ) -> HalfSpaceKernel | _TwoLayerKernel:
        """Reaction operator of the segments for the kernel of this object."""
        soil = self.soil
        line = arrays.line_segments() if self.kernel == "line" else None
        if isinstance(soil, HomogeneousSoil):
            return HalfSpaceKernel(soil.rho, line=line)
        return _two_layer_self_kernel_factory(
            soil,
            self.max_terms,
            self.tol,
            allow_cross_layer=True,
            line=line,
            far_field=self.far_field,
            directions=arrays.directions,
        )

    def segment_potentials(
        self,
        kernel: _ReactionKernel,
        Z: np.ndarray,
        arrays: SegmentArrays,
        seg_currents: np.ndarray,
    ) -> np.ndarray:
        """Potentials from the reaction operator itself.

        The operator keeps the matrices it assembled for :meth:`reaction_matrix`
        (one assembly per solve, 10.57), so this costs two products; the
        values are bit-identical to ``mom`` of 0.15.0, which applied a
        freshly built kernel to the real and imaginary parts. Beyond the matrix
        budget the operator keeps nothing and would assemble its rows again for
        each product; the matrix ``Z`` is at hand.
        """
        if not kernel.materialised:
            return super().segment_potentials(kernel, Z, arrays, seg_currents)
        points, lengths, radii = arrays.points, arrays.lengths, arrays.radii
        return kernel(points, lengths, radii, seg_currents.real) + 1j * kernel(
            points, lengths, radii, seg_currents.imag
        )

    def metadata(self, solution: Solution, *, stacklevel: int) -> dict:
        """Soil parameters and the series convergence report (two layers)."""
        soil = self.soil
        if not isinstance(soil, TwoLayerSoil):
            return {}
        K = soil.reflection_coefficient
        n_terms_used = ImageSeries.from_coefficients(
            K, soil.h_1, self.max_terms, self.tol
        ).n_terms
        converged = (
            _series_tail_bound(abs(K), n_terms_used) < self.tol
            if n_terms_used
            else True
        )
        if not converged:
            warnings.warn(
                f"mom: the Tagg/Sunde image series was truncated at "
                f"max_terms={self.max_terms} with tail bound > "
                f"tol={self.tol:.2e} (|K| = {abs(K):.3f}). Raise "
                "Engine.image_max_terms for high layer contrasts.",
                SeriesTruncationWarning,
                stacklevel=stacklevel,
            )
        return {
            "K": float(K),
            "rho_1": float(soil.rho_1),
            "rho_2": float(soil.rho_2),
            "h_1": float(soil.h_1),
            "n_terms_used": n_terms_used,
            "converged": bool(converged),
        }


def _with_concrete_shells(
    Z_soil: np.ndarray,
    arrays: SegmentArrays,
    soil_potentials: Callable[[np.ndarray], np.ndarray],
) -> tuple[np.ndarray, Callable[[np.ndarray], np.ndarray]]:
    """Add the concrete-shell series term of ADR-0012 per segment.

    A segment of length $\\Delta s_k$ whose wire carries the shell
    coefficient $C_k$ (Ω·m) drops $C_k I_k / \\Delta s_k$ across its
    shell when it leaks $I_k$: the radial resistance of a cylindrical
    shell of $\\Delta s_k$, $\\rho_c \\ln(r_b/r_a) / (2\\pi\\Delta s_k)$
    (for a rod: Fagan and Lee 1970; IEEE Std 80-2013, Eq. (63)). The shells of
    different segments do not couple, so the term joins the diagonal only,

    $$
    Z = K + \\operatorname{diag}(C_k / \\Delta s_k),
    $$

    with $K$ the soil reaction matrix of the wire of outer radius $r_b$,
    and the segment potentials (the potential of the metal) become
    $K I + C_k I_k / \\Delta s_k$. This is the term the image family puts
    on the diagonal of its segment matrix (``_shell_diagonal``); with one
    owner per segment the image family solves the same system. Field
    points see the leakage currents in the soil: the shell is a series
    element.

    Parameters
    ----------
    Z_soil
        Soil reaction matrix $K$ in Ω, ``N × N``.
    arrays
        Segment arrays (lengths in m, ``shell_coefficients`` in Ω·m).
    soil_potentials
        ``seg_currents -> K @ seg_currents`` (V) of the Green's function.

    Returns
    -------
    Z, potentials
        The system matrix in Ω and the segment-potential map in V. For a
        world without shells (every coefficient 0) ``Z_soil`` and
        ``soil_potentials`` themselves, so such worlds solve bit for bit as
        before.
    """
    shell = _shell_diagonal(arrays.shell_coefficients, arrays.lengths)
    if shell is None:
        return Z_soil, soil_potentials
    Z = Z_soil.copy()
    Z[np.diag_indices_from(Z)] += shell

    def potentials(seg_currents: np.ndarray) -> np.ndarray:
        return soil_potentials(seg_currents) + shell * seg_currents

    return Z, potentials


def _point_matching_step(
    engine: Engine,
    *,
    disc: Discretisation,
    node_currents: dict[str, complex],
    topo: Topology,
    branches: BranchModel,
    Z: np.ndarray,
    potentials: Callable[[np.ndarray], np.ndarray],
    voltages: Sequence[ImpressedVoltage] = (),
    term: FrequencyTerm | None = None,
) -> tuple[Solution, list[dict[str, complex]]]:
    """Solve step of the ``mom`` family (replaces pipeline step 5).

    One unknown current per segment and one potential per node
    (:func:`_point_matching_solve`): per frequency when the branch block
    is inductive, once otherwise. A voltage source with an internal
    inductance in a galvanic world keeps the one factorisation of the
    segment system and solves a V × V system per frequency
    (:func:`_point_matching_source_sweep`, audit W2R2-02).

    Parameters
    ----------
    engine
        Engine; ``frequencies`` in Hz.
    disc, node_currents, topo, branches
        Results of the pipeline steps 1–4.
    Z
        Reaction matrix in Ω, ``N × N``.
    potentials
        ``seg_currents -> segment-midpoint potentials`` of the Green's
        function.
    voltages
        Voltage sources of the world
        (:func:`~groundfield.solver._pipeline.impressed_voltages`); their
        currents are returned in :attr:`Solution.voltage_source_currents`.
    term
        Part of the reaction matrix at frequencies above 0 Hz.

    Returns
    -------
    solution
        Segment currents (A) and potentials (V) per frequency, and the
        leakage current per owner (A).
    node_potentials
        Potential in V of every solved node per frequency (also nodes
        without leakage segments).
    """
    n_freq = len(engine.frequencies)
    n_segments = len(disc.segments)
    v_currents: list[dict[str, complex]] = []
    # A source inductance makes a galvanic system depend on frequency only
    # through the V source rows: one factorisation, a V x V system per
    # frequency (audit W2R2-02). At f = 0 alone it is the R-only system.
    reactive_sweep = (
        not branches.has_inductance
        and term is None
        and any(v.reactive for v in voltages)
        and any(float(f) != 0.0 for f in engine.frequencies)
    )
    per_frequency = branches.has_inductance or term is not None or reactive_sweep

    def _solve_at(omega: float) -> tuple[np.ndarray, np.ndarray, dict[str, complex]]:
        correction = (
            branches.earth_correction(omega)
            if branches.earth_correction is not None
            else None
        )
        terminals = [v.terminals(topo.cluster_id, omega) for v in voltages]
        source_currents: list[complex] = []
        sc, node_phi = _point_matching_solve(
            Z=Z,
            soil_term=partial(term.add_to, omega)
            if term is not None and omega
            else None,
            elec_input_current=node_currents,
            cluster_id=topo.cluster_id,
            elec_to_segidx=disc.owner_segments,
            n_segments=n_segments,
            finite_branches=topo.finite_branches,
            omega=omega if branches.has_inductance else 0.0,
            inductance_matrix=branches.inductance_matrix,
            carson_correction=correction,
            voltage_sources=terminals or None,
            source_currents=source_currents if terminals else None,
        )
        if terminals:
            v_currents.append(
                {v.name: i for v, i in zip(voltages, source_currents, strict=True)}
            )
        ph = np.zeros(n_segments, dtype=complex)
        if sc.any():
            ph = potentials(sc)
            if term is not None and omega:
                ph = ph + term.potentials(omega, sc)
        return sc, ph, node_phi

    swept = None
    if reactive_sweep:
        swept = _point_matching_source_sweep(
            Z,
            node_currents,
            topo.cluster_id,
            disc.owner_segments,
            n_segments,
            topo.finite_branches,
            [
                [v.terminals(topo.cluster_id, 2.0 * np.pi * float(f)) for v in voltages]
                for f in engine.frequencies
            ],
            potentials,
        )
    sc_per_freq: list[np.ndarray]
    phi_per_freq: list[np.ndarray]
    node_phi_per_freq: list[dict[str, complex]]
    if swept is not None:
        sc_per_freq = [sc for sc, _, _, _ in swept]
        phi_per_freq = [ph for _, ph, _, _ in swept]
        node_phi_per_freq = [node_phi for _, _, node_phi, _ in swept]
        v_currents = [
            {v.name: i for v, i in zip(voltages, currents, strict=True)}
            for _, _, _, currents in swept
        ]
    elif per_frequency:
        sc_per_freq = []
        phi_per_freq = []
        node_phi_per_freq = []
        for f in engine.frequencies:
            sc, ph, node_phi = _solve_at(2.0 * np.pi * float(f))
            sc_per_freq.append(sc)
            phi_per_freq.append(ph)
            node_phi_per_freq.append(node_phi)
    else:
        sc, ph, node_phi = _solve_at(0.0)
        sc_per_freq = [sc] * n_freq
        phi_per_freq = [ph] * n_freq
        node_phi_per_freq = [node_phi] * n_freq
        v_currents = v_currents * n_freq
    owner_currents = [
        {
            name: complex(sc[idxs].sum())
            for name, idxs in disc.owner_segments.items()
            if idxs
        }
        for sc in sc_per_freq
    ]
    return (
        Solution(
            owner_currents=owner_currents,
            segment_currents=sc_per_freq,
            segment_potentials=phi_per_freq,
            voltage_source_currents=v_currents,
        ),
        node_phi_per_freq,
    )


def _point_matching_result(
    world: World,
    engine: Engine,
    *,
    green: _PointMatchingGreen,
    disc: Discretisation,
    node_currents: dict[str, complex],
    topo: Topology,
    branches: BranchModel,
    arrays: SegmentArrays,
    solution: Solution,
    node_potentials: list[dict[str, complex]],
    metadata: dict,
    voltages: Sequence[ImpressedVoltage] = (),
) -> FieldResult:
    """Build the result of the ``mom`` family (pipeline step 6).

    Same layout as :func:`groundfield.solver._pipeline.build_result`; the
    node potential is the plain segment mean (the solve enforces it on
    every segment), and floating clusters report an exactly zero
    net current (10.29). Junctions (leakage-free nodes, 10.38) report
    the potential of their node in the solved system in
    ``metadata["junction_potentials"]`` (V per frequency), as the image
    family does.
    """
    n_freq = len(engine.frequencies)
    real_names = [e.name for e in world.electrodes]
    real_set = set(real_names)
    (
        electrode_potentials,
        electrode_currents,
        conductor_potentials,
        conductor_currents,
    ) = _node_results(
        elec_to_segidx=disc.owner_segments,
        phi_per_freq=solution.segment_potentials,
        sc_per_freq=solution.segment_currents,
        cluster_id=topo.cluster_id,
        electrode_names=real_set,
        floating=_floating_clusters(
            node_currents,
            topo.cluster_id,
            topo.finite_branches,
            real_set,
            _pipeline.voltage_terminal_nodes(voltages),
        ),
        n_freq=n_freq,
    )
    sc_per_freq = solution.segment_currents
    directions = arrays.directions
    point_sources = [
        PointSource(
            position=tuple(arrays.points[i].tolist()),
            current=[complex(sc_per_freq[k][i]) for k in range(n_freq)],
            electrode_name=disc.segments[i].electrode_name,
            length=float(arrays.lengths[i]),
            direction=None if directions is None else tuple(directions[i].tolist()),
        )
        for i in range(len(disc.segments))
    ]
    cluster_id = topo.cluster_id
    clusters = {
        ename: sorted(
            n
            for n in cluster_id
            if cluster_id[n] == cluster_id[ename] and n in real_set
        )
        for ename in real_names
    }
    metadata = dict(metadata)
    if branches.has_inductance:
        from groundfield.coupling.carson import skin_depth

        sigma = (
            branches.sigma_earth
            if branches.sigma_earth is not None
            else 1.0 / float(green.reference_resistivity)
        )
        metadata["penetration_depth"] = {
            float(f): skin_depth(2.0 * np.pi * f, sigma) for f in engine.frequencies
        }
    if conductor_currents:
        metadata["conductor_node_currents"] = conductor_currents
        metadata["conductor_node_potentials"] = conductor_potentials
    # Leakage-free junction nodes (10.38): their potentials follow from the
    # conductor network (KCL) and are reported like the image family's.
    junctions = world.junctions
    if junctions:
        metadata["junction_potentials"] = {
            j.name: [
                complex(node_potentials[k].get(cluster_id[j.name], complex("nan")))
                for k in range(n_freq)
            ]
            for j in junctions
        }
    return FieldResult(
        backend=green.backend,
        frequencies=list(engine.frequencies),
        electrode_potentials=electrode_potentials,
        electrode_currents=electrode_currents,
        point_sources=point_sources,
        soil_resistivity=float(green.soil_resistivity),
        soil=green.soil,
        clusters=clusters,
        metadata=metadata,
        sources=_pipeline.solved_source_records(world, n_freq, solution),
    )


def solve_point_matching(
    world: World,
    engine: Engine,
    green: _PointMatchingGreen,
    *,
    stacklevel: int = 3,
) -> FieldResult:
    """Run the ``mom`` family through the shared solve pipeline.

    Steps 1–4 of :mod:`groundfield.solver._pipeline` (discretisation,
    source injection, topology, inductive branch block) and the
    burial-depth guard are those of the image family; the solve and the
    read-back are :func:`_point_matching_step` and
    :func:`_point_matching_result` (review pass 10, 10.75).

    Parameters
    ----------
    world
        World with at least one electrode and a soil ``green`` accepts.
    engine
        Engine configuration (``segment_length`` in m, ``frequencies``
        in Hz, ``earth_inductive_model``).
    green
        Soil-specific part (:class:`_PointMatchingGreen`).
    stacklevel
        ``stacklevel`` that makes the warnings point at the caller of
        the backend entry point (``solve_mom`` / ``solve_mom_sommerfeld``).

    Returns
    -------
    FieldResult
        Node potentials (V) and leakage currents (A) per frequency, the
        segment currents as point sources, and metadata.

    Notes
    -----
    A world with a horizontal coordinate beyond 10 km (projected, UTM
    coordinates) is solved in its local frame and reported in the user's
    coordinates (:mod:`groundfield.solver._frame`, since 2026.11).
    """
    frame = _frame.LocalFrame.of(world)
    with frame.active():
        result = _solve_point_matching(
            frame.world, engine, green, stacklevel=stacklevel + 1
        )
    return frame.to_user(result)


def _solve_point_matching(
    world: World,
    engine: Engine,
    green: _PointMatchingGreen,
    *,
    stacklevel: int,
) -> FieldResult:
    """Body of :func:`solve_point_matching`, in the frame of ``world``."""
    # Steps 1-4 of the shared pipeline, called through the module so that
    # every extension of a step (two-terminal sources and junction nodes
    # in ``inject`` / ``build_topology``, inductive fixes in
    # ``assemble_branches``) reaches this family unchanged.
    # A piece of a bare conductor is one node of the network; with line sources
    # its current varies along it like that of an electrode.
    disc = _pipeline.discretise(
        world,
        engine,
        green.layer_interfaces,
        piece_segment_length=engine.segment_length if green.kernel == "line" else None,
    )
    node_currents = _pipeline.inject(world, where=green.where, stacklevel=stacklevel)
    voltages = _pipeline.impressed_voltages(world)
    topo = _pipeline.build_topology(world, disc)
    branches = _pipeline.assemble_branches(world, engine, topo)
    # Burial-depth validation of the galvanic image construction, as in
    # the image family (F26/F29): segments partly above the surface are
    # rejected, shallow ones warn (ShallowSegmentWarning).
    _check_segment_depths(
        disc.segments,
        where=green.where,
        stacklevel=stacklevel + 1,
        kernel=green.kernel,
    )
    arrays = SegmentArrays.from_segments(disc.segments)
    if green.kernel == "line":
        _warn_nested_wires(disc.segments, arrays.line_segments())
    kernel = green.prepare(disc.segments, arrays, stacklevel=stacklevel + 1)
    Z_soil = green.reaction_matrix(kernel, arrays)
    Z, potentials = _with_concrete_shells(
        Z_soil,
        arrays,
        lambda sc: green.segment_potentials(kernel, Z_soil, arrays, sc),
    )
    term = term_of_solve(world, engine, branches, arrays.points)
    solution, node_potentials = _point_matching_step(
        engine,
        disc=disc,
        node_currents=node_currents,
        topo=topo,
        branches=branches,
        Z=Z,
        potentials=potentials,
        voltages=voltages,
        term=term,
    )
    metadata = {
        "world_name": world.name,
        "n_segments": len(disc.segments),
        "segment_length": engine.segment_length,
        "solver": "galerkin" if green.kernel == "line" else "point_matching",
        "kernel": green.kernel,
        "stub": False,
        "earth_inductive_model": branches.earth_inductive_model,
        **galvanic_metadata(term),
        **green.metadata(solution, stacklevel=stacklevel + 1),
    }
    return _point_matching_result(
        world,
        engine,
        green=green,
        disc=disc,
        node_currents=node_currents,
        topo=topo,
        branches=branches,
        arrays=arrays,
        solution=solution,
        node_potentials=node_potentials,
        metadata=metadata,
        voltages=voltages,
    )


# ---------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------


def solve_mom(
    world: World,
    engine: Engine,
    *,
    two_layer_max_terms: int | None = None,
    two_layer_tol: float | None = None,
) -> FieldResult:
    """Method-of-moments backend: one current per wire segment.

    Supports :class:`HomogeneousSoil`, :class:`TwoLayerSoil` and a
    :class:`MultiLayerSoil` whose canonical stack has at most two layers
    (10.48). The kernel (``engine.kernel``, the line kernel by default)
    is that of the matching image backend; only the current model (one
    current per segment instead of one uniform current per straight wire
    of an electrode) differs. Clusters without a source float
    (zero net current, 10.29). Concrete-encased electrodes carry the
    per-segment shell term of ADR-0012 (since 2026.11). See the module
    docstring for the accuracy of the scheme and the shared solve flow.

    Parameters
    ----------
    world
        World to evaluate.
    engine
        Engine configuration; ``engine.segment_length`` (m) controls the
        discretisation.
    two_layer_max_terms, two_layer_tol
        Truncation parameters for the Tagg/Sunde series (term count,
        dimensionless tail bound), only used for two-layer soil.
        ``None`` (default) takes ``engine.image_max_terms`` /
        ``engine.image_series_tol``, so the engine knob reaches this
        backend consistently with ``image_2layer``.

    Returns
    -------
    FieldResult
        Result object compatible with :class:`FieldResult` from the
        image backends. ``metadata['solver']`` is ``'galerkin'`` with
        the line kernel and ``'point_matching'`` with
        ``kernel="point"``, the only scheme up to 2026.11.0.

    Raises
    ------
    ValueError
        If the world has no electrodes, or a segment lies partly above
        the soil surface.
    BackendCapabilityError
        For a :class:`MultiLayerSoil` with three or more distinct layers
        (a :class:`TypeError` before 2026.11).
    TypeError
        If ``world.soil`` is no soil model.
    """
    if not world.electrodes:
        raise ValueError("World contains no electrodes.")
    if not isinstance(world.soil, (HomogeneousSoil, TwoLayerSoil, MultiLayerSoil)):
        raise TypeError(
            "Backend 'mom' supports HomogeneousSoil, TwoLayerSoil and "
            "MultiLayerSoil stacks with at most two distinct layers. "
            f"Got: {type(world.soil).__name__}."
        )
    # Review pass 10, 10.48: solve the canonical soil — a MultiLayerSoil
    # whose adjacent layers share a resistivity is a two-layer (or
    # homogeneous) soil, and a TwoLayerSoil without contrast is
    # homogeneous.
    soil = canonical_soil(world.soil)
    if isinstance(soil, MultiLayerSoil):
        from groundfield.solver.registry import BackendCapabilityError

        raise BackendCapabilityError(
            "Backend 'mom' supports at most two distinct soil layers; this "
            f"MultiLayerSoil has {len(soil.layers)}. Use "
            "backend='mom_sommerfeld' for n >= 3 soils."
        )
    if two_layer_max_terms is None:
        two_layer_max_terms = engine.image_max_terms
    if two_layer_tol is None:
        two_layer_tol = engine.image_series_tol
    _log.info(
        "mom: soil=%s, segment_length=%.3f",
        type(soil).__name__,
        engine.segment_length,
    )
    green = _MomGreen(
        soil,
        two_layer_max_terms,
        two_layer_tol,
        kernel=engine.kernel or DEFAULT_KERNEL,
        far_field=engine.image_far_field,
    )
    return solve_point_matching(world, engine, green, stacklevel=3)
