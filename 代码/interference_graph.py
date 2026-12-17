"""
code/interference_graph.py
==========================
Dynamic neighbour-interference graph for satellite spectrum-sharing games.

Edges connect agents (satellites or ground-user links) that share the same
frequency channel **and** have non-negligible spatial coupling.  Edge weights
are the interference coupling strength, approximated by inverse-squared
distance scaled by channel-allocation overlap.

The graph is *dynamic*: it is rebuilt every time slot because the set of
visible satellites (and therefore active agents) changes with the visibility
window.

Dependencies
------------
- Python >= 3.9
- numpy   (sole external dependency)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

# We import from the sibling module
from constellation import Constellation, GroundUser, R_EARTH, DEG


# ===================================================================
# InterferenceGraph
# ===================================================================
@dataclass
class InterferenceGraph:
    """Weighted, undirected interference graph over active agents.

    An *agent* is a (satellite, ground-user) link that is currently active
    (satellite is visible to user).  Nodes are identified by integer keys
    that index into ``node_labels``.

    Attributes
    ----------
    node_labels : list of (sat_id, user_id)
        Ordered mapping from node index to the agent it represents.
    edges : dict
        ``(i, j) -> weight`` for every edge (i < j).
    adjacency : dict
        ``i -> {j: weight, ...}``
    time_slot : float
        The time [s] at which this graph snapshot was built.
    """
    node_labels: List[Tuple[int, int]] = field(default_factory=list)
    edges: Dict[Tuple[int, int], float] = field(default_factory=dict)
    adjacency: Dict[int, Dict[int, float]] = field(default_factory=dict)
    time_slot: float = 0.0

    # -- node management --------------------------------------------------- #
    def add_node(self, label: Tuple[int, int]) -> int:
        """Add a node and return its integer index."""
        idx = len(self.node_labels)
        self.node_labels.append(label)
        self.adjacency.setdefault(idx, {})
        return idx

    def add_edge(self, i: int, j: int, weight: float) -> None:
        """Add or update an undirected edge ``(i, j)``."""
        key = (min(i, j), max(i, j))
        self.edges[key] = weight
        self.adjacency[i][j] = weight
        self.adjacency[j][i] = weight

    # -- queries ----------------------------------------------------------- #
    def get_neighbors(self, k: int) -> List[Tuple[int, float]]:
        """Return ``(neighbor_index, weight)`` pairs for node *k*.

        This is the neighbourhood N_k used in the game-theoretic formulation.
        """
        return list(self.adjacency.get(k, {}).items())

    def edge_weight(self, j: int, k: int) -> float:
        """Return the interference coupling weight between nodes *j* and *k*.

        Returns 0.0 if the edge does not exist (no interference).
        """
        key = (min(j, k), max(j, k))
        return self.edges.get(key, 0.0)

    # -- matrix export ----------------------------------------------------- #
    def adjacency_matrix(self) -> np.ndarray:
        """Dense (N, N) adjacency / weight matrix."""
        n = len(self.node_labels)
        A = np.zeros((n, n), dtype=np.float64)
        for (i, j), w in self.edges.items():
            A[i, j] = w
            A[j, i] = w
        return A

    def degree_sequence(self) -> np.ndarray:
        """Weighted degree of every node."""
        return np.array([sum(self.adjacency.get(i, {}).values())
                         for i in range(len(self.node_labels))])

    # -- dunder ------------------------------------------------------------ #
    def __repr__(self) -> str:
        return (f"InterferenceGraph(nodes={len(self.node_labels)}, "
                f"edges={len(self.edges)}, t={self.time_slot:.1f}s)")


# ===================================================================
# Graph construction
# ===================================================================
def build_graph(
    constellation: Constellation,
    users: List[GroundUser],
    t: float,
    actions: np.ndarray,
    elevation_mask_deg: float = 10.0,
    interference_range_km: float = 3000.0,
    path_loss_exp: float = 2.5,
    reference_distance_km: float = 1000.0,
) -> InterferenceGraph:
    """Build the interference-graph snapshot at time *t*.

    Two active links ``(sat_a, user_p)`` and ``(sat_b, user_q)`` interfere
    **iff** they use the same frequency channel *and* their spatial distance
    is within ``interference_range_km``.

    Parameters
    ----------
    constellation : Constellation
        The LEO constellation.
    users : list of GroundUser
        Ground users in the scenario.
    t : float
        Current time [s].
    actions : ndarray, shape (N_sats,)
        Frequency-channel index chosen by each satellite (integer in
        ``[0, C-1]``).  ``actions[sat_id]`` is the channel of satellite
        ``sat_id``.
    elevation_mask_deg : float
        Minimum elevation angle [deg] for a link to be active.
    interference_range_km : float
        Maximum distance between two link mid-points for interference
        to be considered [km].
    path_loss_exp : float
        Path-loss exponent for interference power decay.
    reference_distance_km : float
        Reference distance for normalising the coupling weight.

    Returns
    -------
    InterferenceGraph
    """
    mask_rad = elevation_mask_deg * DEG
    interf_range_m = interference_range_km * 1e3
    ref_dist_m = reference_distance_km * 1e3

    # ---- Step 1: determine active links at time t ----------------------- #
    active_links: List[Tuple[int, int, np.ndarray, np.ndarray]] = []
    # each entry: (sat_id, user_id, sat_pos_ecef, user_pos_ecef)
    for sat in constellation.satellites:
        sp = sat.position_ecef(t)
        for user in users:
            up = user.position_ecef
            up_r = np.linalg.norm(up)
            rho = sp - up
            rho_norm = np.linalg.norm(rho)
            if rho_norm == 0.0:
                continue
            cos_el = np.dot(rho, up) / (rho_norm * up_r)
            cos_el = np.clip(cos_el, -1.0, 1.0)
            el = np.pi / 2.0 - np.arccos(cos_el)
            if el >= mask_rad:
                active_links.append((sat.sat_id, user.user_id, sp, up))

    # ---- Step 2: create graph nodes ------------------------------------- #
    graph = InterferenceGraph(time_slot=t)
    node_idx: Dict[Tuple[int, int], int] = {}
    for sat_id, user_id, sp, up in active_links:
        idx = graph.add_node((sat_id, user_id))
        node_idx[(sat_id, user_id)] = idx

    # ---- Step 3: add interference edges --------------------------------- #
    n_links = len(active_links)
    for a in range(n_links):
        sa, ua, spa, upa = active_links[a]
        chan_a = int(actions[sa])
        # link midpoint (rough proxy for interference locus)
        mid_a = 0.5 * (spa + upa)
        for b in range(a + 1, n_links):
            sb, ub, spb, upb = active_links[b]
            chan_b = int(actions[sb])
            # interference only if same channel
            if chan_a != chan_b:
                continue
            mid_b = 0.5 * (spb + upb)
            dist = np.linalg.norm(mid_a - mid_b)
            if dist > interf_range_m or dist < 1.0:
                continue
            # coupling weight: (ref/dist)^alpha
            w = (ref_dist_m / dist) ** path_loss_exp
            idx_a = node_idx[(sa, ua)]
            idx_b = node_idx[(sb, ub)]
            graph.add_edge(idx_a, idx_b, float(w))

    return graph


# ===================================================================
# Convenience wrappers
# ===================================================================
def get_neighbors(
    graph: InterferenceGraph,
    k: int,
) -> List[Tuple[int, float]]:
    """Thin wrapper around ``graph.get_neighbors(k)``.

    Returns ``[(neighbor_node_index, weight), ...]``.
    """
    return graph.get_neighbors(k)


def edge_weight(
    graph: InterferenceGraph,
    j: int,
    k: int,
) -> float:
    """Thin wrapper around ``graph.edge_weight(j, k)``."""
    return graph.edge_weight(j, k)


# ===================================================================
# Quick self-test
# ===================================================================
if __name__ == "__main__":
    from constellation import (
        generate_walker_delta,
        compute_visibility,
        get_active_sats,
    )

    rng_seed = 42
    np.random.seed(rng_seed)

    # -- Scenario ---------------------------------------------------------- #
    c33 = generate_walker_delta(T=9, P=3, F=1,
                                altitude_km=600, inclination_deg=86.0)
    users = [
        GroundUser(0, 39.9, 116.4),
        GroundUser(1, 31.2, 121.5),
        GroundUser(2, -33.9, 151.2),
    ]
    n_sats = len(c33.satellites)
    n_channels = 4

    print("=" * 60)
    print("Interference-graph self-test  (3x3 constellation)")
    print("=" * 60)
    print(f"  Satellites : {n_sats}")
    print(f"  Users      : {len(users)}")
    print(f"  Channels   : {n_channels}")

    # Random channel assignment
    actions = np.random.randint(0, n_channels, size=n_sats)
    print(f"  Actions    : {actions.tolist()}")

    # -- Build graph at t=0 ------------------------------------------------ #
    t0 = 0.0
    g0 = build_graph(c33, users, t0, actions,
                     elevation_mask_deg=10.0,
                     interference_range_km=5000.0,
                     path_loss_exp=2.5,
                     reference_distance_km=1000.0)
    print()
    print(f"  Graph at t=0: {g0}")
    print(f"  Nodes : {g0.node_labels}")
    A = g0.adjacency_matrix()
    print(f"  Adjacency matrix:\n{np.array2string(A, precision=4, suppress_small=True)}")

    # Neighbourhood of node 0
    if len(g0.node_labels) > 0:
        nbrs = get_neighbors(g0, 0)
        print(f"  N_0 (neighbours of node 0): {nbrs}")
        if len(g0.node_labels) > 1:
            w = edge_weight(g0, 0, 1)
            print(f"  edge_weight(0, 1) = {w:.4f}")

    # -- Build graph at several time slots --------------------------------- #
    period = 2.0 * np.pi / c33.satellites[0].mean_motion
    print()
    print("  Dynamic graph evolution:")
    for frac in [0.0, 0.1, 0.25, 0.5, 0.75, 1.0]:
        t_check = frac * period
        g = build_graph(c33, users, t_check, actions,
                        interference_range_km=5000.0)
        n_nodes = len(g.node_labels)
        n_edges = len(g.edges)
        deg = g.degree_sequence()
        max_deg = float(deg.max()) if len(deg) else 0.0
        print(f"    t/T={frac:.2f}  nodes={n_nodes:2d}  "
              f"edges={n_edges:3d}  max_weighted_deg={max_deg:.3f}")

    # -- 5x5 constellation ------------------------------------------------- #
    print()
    print("=" * 60)
    print("5x5 constellation  (T=25, P=5, F=2)")
    print("=" * 60)
    c55 = generate_walker_delta(T=25, P=5, F=2,
                                altitude_km=1000, inclination_deg=53.0)
    users_5x5 = [
        GroundUser(i, lat, lon)
        for i, (lat, lon) in enumerate([
            (39.9, 116.4), (31.2, 121.5), (35.7, 139.7),
            (1.35, 103.8), (-33.9, 151.2),
        ])
    ]
    actions_5x5 = np.random.randint(0, n_channels, size=25)
    g55 = build_graph(c55, users_5x5, 0.0, actions_5x5,
                      interference_range_km=5000.0)
    print(f"  {g55}")
    print(f"  Nodes : {len(g55.node_labels)}")
    print(f"  Edges : {len(g55.edges)}")
    A55 = g55.adjacency_matrix()
    print(f"  Matrix shape : {A55.shape}, "
          f"non-zero entries = {int((A55 > 0).sum())}")

    print()
    print("[interference_graph.py] OK")
