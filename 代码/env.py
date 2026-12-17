"""
code/env.py
===========
Gym-like multi-agent environment for joint spectrum-beam selection game
in LEO satellite constellations.

The environment ``SpectrumBeamEnv`` implements:
  - Slotted synchronous decisions (all N satellites act each slot).
  - Joint action  a_k = (c_k, b_k),  c_k ∈ {0,…,C-1}, b_k ∈ {0,…,M-1}.
  - Local observation per satellite:
      [interference_per_channel (C), SINR_per_user (U_per_sat),
       channel_state (L=4), last_action_onehot (C+M)]
  - Reward: sigmoid satisfaction + β-altruistic extension
            + λ-potential-function shaping.
  - Quasi-static interference graph (rebuilt every 50 slots).

Dependencies
------------
- numpy
- code/constellation.py      (Walker-delta generator + positions)
- code/interference_graph.py (InterferenceGraph, build_graph)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Sibling imports  (code/constellation.py, code/interference_graph.py)
# ---------------------------------------------------------------------------
from constellation import (
    Constellation,
    GroundUser,
    Satellite,
    R_EARTH,
    DEG,
    generate_walker_delta,
)
from interference_graph import InterferenceGraph, build_graph


# ===================================================================
# Physical / simulation constants
# ===================================================================
_C_LIGHT: float = 2.99792458e8        # speed of light [m/s]
_K_BOLTZMANN: float = 1.380649e-23    # Boltzmann constant [J/K]
_FREQ_C: float = 10e9                 # Ku-band carrier frequency [Hz]
_L_ATM: float = 2.0                   # atmospheric loss [dB]
_P_TX: float = 10.0                   # transmit power [W]
_G_ANT_DBI: float = 30.0             # antenna gain [dBi]
_G_ANT_LIN: float = 10 ** (30.0 / 10.0)  # linear gain ≈ 1000
_NOISE_TEMP: float = 290.0            # noise temperature [K]
_B_CHAN: float = 200e6                # channel bandwidth [Hz]
_SIGMA2: float = _K_BOLTZMANN * _NOISE_TEMP * _B_CHAN  # thermal noise [W]
_R_REQ: float = 500e3                 # throughput requirement [bps] (500 Kbps)
_ETA: float = 1e-5                    # sigmoid slope (scaled to bps)
_D_TH_M: float = 2_000e3             # interference distance threshold [m]
_SLOT_DUR: float = 1.0               # slot duration [s] (logical)
_U_PER_SAT: int = 2                   # ground users per satellite
_L_CSI: int = 4                       # channel-state vector length
_TOPO_REFRESH: int = 50               # slots between graph rebuilds
_MSG_BYTES_PER_NEIGHBOR: int = 264    # 64-d float32 + 2-int overhead


# ===================================================================
# Utility helpers
# ===================================================================
def _sigmoid(x: np.ndarray, eta: float = _ETA,
             threshold: float = _R_REQ) -> np.ndarray:
    """Sigmoid satisfaction  U = 1 / (1 + exp(-η(R - R_req)))."""
    z = np.clip(-eta * (x - threshold), -500, 500)
    return 1.0 / (1.0 + np.exp(z))


def _shannon_rate(snr_lin: np.ndarray) -> np.ndarray:
    """Shannon throughput  R = B·log₂(1 + SNR)  [bps]."""
    return _B_CHAN * np.log2(1.0 + np.maximum(snr_lin, 0.0))


def _path_loss_db(distance_m: np.ndarray,
                  freq: float = _FREQ_C,
                  atm_db: float = _L_ATM) -> np.ndarray:
    """Free-space path loss [dB]: 20·log10(d) + 20·log10(f) + 20·log10(4π/c) + L_atm."""
    d_safe = np.maximum(distance_m, 1.0)
    return (20.0 * np.log10(d_safe)
            + 20.0 * np.log10(freq)
            + 20.0 * np.log10(4.0 * math.pi / _C_LIGHT)
            + atm_db)


def _action_to_cb(action, C: int, M: int) -> Tuple[int, int]:
    """Decode action → (channel, beam). Accepts flat int (a=c*M+b) or tuple (c,b)."""
    if isinstance(action, (tuple, list)):
        return int(action[0]) % C, int(action[1]) % M
    a = int(action)
    c = a // M
    b = a % M
    return c, b


# ===================================================================
# SpectrumBeamEnv
# ===================================================================
class SpectrumBeamEnv:
    """Gym-like multi-agent environment for joint spectrum-beam selection.

    Parameters
    ----------
    C : int
        Number of available frequency channels.
    M : int
        Number of available beams per satellite.
    N : int
        Number of satellites (must match the constellation size).
    beta : float
        Altruistic coefficient in [0, 1].  β=0 → purely selfish;
        β=1 → fully altruistic.
    lam : float
        Potential-function reward-shaping weight (ρ_Φ in the docs).
    seed : int
        Master random seed.
    grid : str
        ``"3x3"`` or ``"5x5"`` — selects default constellation.
    constellation : Constellation, optional
        Override auto-generated constellation.

    Example
    -------
    >>> env = SpectrumBeamEnv(C=8, M=4, N=9, beta=0.3, lam=0.1, seed=42)
    >>> obs_dict = env.reset()
    >>> actions = {k: env.action_space_sample() for k in range(9)}
    >>> obs, rew, done, info = env.step(actions)
    """

    # ---- construction ---------------------------------------------------- #
    def __init__(
        self,
        C: int = 8,
        M: int = 4,
        N: int = 9,
        beta: float = 0.3,
        lam: float = 0.1,
        seed: int = 42,
        grid: str = "3x3",
        constellation: Optional[Constellation] = None,
    ) -> None:
        # Store hyper-parameters
        self.C: int = C
        self.M: int = M
        self.N: int = N
        self.beta: float = float(beta)
        self.lam: float = float(lam)
        self.seed: int = int(seed)
        self.grid: str = grid

        # Action space size per agent
        self.A_size: int = C * M

        # RNG
        self.rng: np.random.Generator = np.random.default_rng(seed)

        # ---- constellation & users -------------------------------------- #
        if constellation is not None:
            self.constellation: Constellation = constellation
        else:
            self.constellation = self._make_constellation(grid, seed)
        self.N = len(self.constellation.satellites)  # ensure consistency

        # Ground users — 2 per satellite (task_brief §2.1)
        self.U_per_sat: int = _U_PER_SAT
        self.n_users: int = self.N * self.U_per_sat
        self.users: List[GroundUser] = self._make_users()
        self.sat_to_users: Dict[int, List[int]] = self._assign_users()

        # ---- derived arrays (rebuilt when topology changes) -------------- #
        self._sat_positions: np.ndarray = np.zeros((self.N, 3))
        self._user_positions: np.ndarray = np.zeros((self.n_users, 3))
        self._dist_matrix: np.ndarray = np.zeros((self.N, self.N))
        self._coupling_matrix: np.ndarray = np.zeros((self.N, self.N))
        self._neighbor_mask: np.ndarray = np.zeros((self.N, self.N), dtype=bool)
        self._signal_power: np.ndarray = np.zeros((self.N, self.U_per_sat))
        self._channel_fading: np.ndarray = np.ones((self.N, _L_CSI))

        self._init_geometry(t=0.0)

        # ---- observation / action space metadata ------------------------- #
        self.obs_dim: int = C + self.U_per_sat + _L_CSI + (C + M)

        # ---- runtime state ---------------------------------------------- #
        self.t: int = 0
        self.current_channels: np.ndarray = np.zeros(self.N, dtype=np.int32)
        self.current_beams: np.ndarray = np.zeros(self.N, dtype=np.int32)
        self.last_channels: np.ndarray = np.zeros(self.N, dtype=np.int32)
        self.last_beams: np.ndarray = np.zeros(self.N, dtype=np.int32)

        self.satisfaction: np.ndarray = np.full(self.N, 0.5)
        self.throughput: np.ndarray = np.zeros(self.N)
        self.sinr_db: np.ndarray = np.zeros(self.N)

        # Cumulative / history tracking
        self.cumulative_satisfaction: float = 0.0
        self.cumulative_reward: np.ndarray = np.zeros(self.N)
        self.history: Dict[str, List[Any]] = {
            "slot": [],
            "mean_satisfaction": [],
            "per_sat_satisfaction": [],
            "comm_overhead_bytes": [],
            "q_norm_delta": [],
        }

        # Previous potential (for shaping ΔΦ)
        self._prev_potential: float = 0.0

    # ---- factory helpers ------------------------------------------------- #
    @staticmethod
    def _make_constellation(grid: str, seed: int) -> Constellation:
        """Return a Walker-delta constellation matching *grid*."""
        if grid == "3x3":
            return generate_walker_delta(T=3, P=3, F=0,
                                         altitude_km=550.0,
                                         inclination_deg=53.0)
        elif grid == "5x5":
            return generate_walker_delta(T=25, P=5, F=0,
                                         altitude_km=550.0,
                                         inclination_deg=53.0)
        else:
            raise ValueError(f"Unknown grid '{grid}'; use '3x3' or '5x5'.")

    def _make_users(self) -> List[GroundUser]:
        """Create *n_users* ground users concentrated around Beijing region."""
        users: List[GroundUser] = []
        rng_u = np.random.default_rng(self.seed + 1)
        for uid in range(self.n_users):
            lat = float(rng_u.uniform(25.0, 45.0))
            lon = float(rng_u.uniform(100.0, 130.0))
            users.append(GroundUser(uid, lat, lon))
        return users

    def _assign_users(self) -> Dict[int, List[int]]:
        """Round-robin assignment of users to satellites."""
        mapping: Dict[int, List[int]] = {}
        for k in range(self.N):
            start = k * self.U_per_sat
            mapping[k] = list(range(start, start + self.U_per_sat))
        return mapping

    # ---- geometry & interference ---------------------------------------- #
    def _init_geometry(self, t: float) -> None:
        """Compute positions, distances, coupling, and signal power."""
        # Satellite positions (ECEF) at time t
        self._sat_positions = self.constellation.all_positions_ecef(t)
        # User positions (static)
        self._user_positions = np.array([u.position_ecef for u in self.users])
        # Pairwise satellite distances [m]
        diff = self._sat_positions[:, None, :] - self._sat_positions[None, :, :]
        self._dist_matrix = np.linalg.norm(diff, axis=-1)
        # Neighbour mask (distance < threshold)
        self._neighbor_mask = (self._dist_matrix < _D_TH_M)
        np.fill_diagonal(self._neighbor_mask, False)
        # Coupling coefficients g_{jk} = P_t · 10^{-L/10} · G_t · G_r
        self._compute_coupling()
        # Beam-dependent signal power per user
        self._compute_signal_power(t)
        # Channel fading (slow Rayleigh-like)
        self._channel_fading = 1.0 + 0.1 * self.rng.standard_normal(
            (self.N, _L_CSI))

    def _compute_coupling(self) -> None:
        """g_{jk} = P_t · 10^{-L_{jk}/10} · G_t · G_r  (linear)."""
        L_db = _path_loss_db(self._dist_matrix)
        g_lin = _P_TX * (10.0 ** (-L_db / 10.0)) * _G_ANT_LIN * _G_ANT_LIN
        np.fill_diagonal(g_lin, 0.0)
        self._coupling_matrix = g_lin

    def _compute_signal_power(self, t: float) -> None:
        """Per-satellite, per-user signal power with beam gain variation.

        Beam *b* has a slightly different directivity:
            G_eff(b) = G_ant_lin × (1 + 0.05·(b - M/2))
        to break beam symmetry and create non-trivial beam selection.
        """
        self._signal_power = np.zeros((self.N, self.U_per_sat))
        for k in range(self.N):
            for ui_local, uid in enumerate(self.sat_to_users[k]):
                dist = np.linalg.norm(
                    self._sat_positions[k] - self._user_positions[uid])
                pl_db = _path_loss_db(np.array([dist]))[0]
                # We store base received power; beam factor applied in step()
                self._signal_power[k, ui_local] = (
                    _P_TX * 10.0 ** (-pl_db / 10.0) * _G_ANT_LIN)

    # =====================================================================
    # Gym-like API
    # =====================================================================
    def reset(self) -> Dict[int, np.ndarray]:
        """Reset environment to slot t=0.  Return initial observations.

        Returns
        -------
        obs_dict : dict  {agent_id: observation_array}
        """
        self.t = 0
        self.current_channels[:] = 0
        self.current_beams[:] = 0
        self.last_channels[:] = 0
        self.last_beams[:] = 0
        self.satisfaction[:] = 0.5
        self.throughput[:] = 0.0
        self.sinr_db[:] = 0.0
        self.cumulative_satisfaction = 0.0
        self.cumulative_reward[:] = 0.0
        self._prev_potential = 0.0

        for key in self.history:
            self.history[key].clear()

        # Re-seed RNG for reproducibility
        self.rng = np.random.default_rng(self.seed)

        # Rebuild geometry
        self._init_geometry(t=0.0)

        # Record slot-0 baseline
        self._record_slot_stats()

        return {k: self.get_obs(k) for k in range(self.N)}

    def step(
        self,
        actions: Dict[int, int],
    ) -> Tuple[Dict[int, np.ndarray], Dict[int, float], bool, Dict[str, Any]]:
        """Execute one time-slot with joint actions from all N agents.

        Parameters
        ----------
        actions : dict  {agent_id: flat_action_index}
            flat_action = channel * M + beam,  in [0, C*M).

        Returns
        -------
        obs_dict  : {k: ndarray}   — next observations
        rewards   : {k: float}     — shaped reward per agent
        done      : bool           — always False (infinite-horizon)
        info      : dict           — diagnostics
        """
        # ---- 1. decode actions ------------------------------------------- #
        for k in range(self.N):
            self.last_channels[k] = self.current_channels[k]
            self.last_beams[k] = self.current_beams[k]
            a_k = actions.get(k, 0)
            c_k, b_k = _action_to_cb(a_k, self.C, self.M)
            self.current_channels[k] = c_k
            self.current_beams[k] = b_k

        # ---- 2. quasi-static topology refresh ---------------------------- #
        if self.t > 0 and self.t % _TOPO_REFRESH == 0:
            slot_time = float(self.t) * _SLOT_DUR
            self._init_geometry(t=slot_time)

        # ---- 3. compute per-user SINR ------------------------------------ #
        sinr_per_user = self._compute_sinr()             # (N, U_per_sat)

        # ---- 4. throughput & satisfaction -------------------------------- #
        rate_per_user = _shannon_rate(sinr_per_user)     # (N, U_per_sat)
        self.throughput = rate_per_user.mean(axis=1)     # per-sat mean rate
        self.satisfaction = _sigmoid(self.throughput)     # sigmoid mapping

        # ---- 5. reward components ---------------------------------------- #
        # 5a. altruistic extension  Ũ_k = (1-β)·U_k + β·mean(U_{nbrs})
        U_tilde = self._altruistic_utility(self.satisfaction)

        # 5b. potential-function shaping  ΔΦ_k
        delta_phi = self._potential_delta()
        self._prev_potential = float(self.satisfaction.sum())

        # 5c. shaped reward   R̃_k = Ũ_k + λ · ΔΦ_k
        rewards_arr = U_tilde + self.lam * delta_phi

        # ---- 6. cumulative tracking -------------------------------------- #
        mean_sat = float(self.satisfaction.mean())
        self.cumulative_satisfaction += mean_sat
        self.cumulative_reward += rewards_arr

        # ---- 7. record history ------------------------------------------- #
        self._record_slot_stats()

        # ---- 8. advance time --------------------------------------------- #
        self.t += 1

        # ---- 9. build outputs -------------------------------------------- #
        obs_dict = {k: self.get_obs(k) for k in range(self.N)}
        rewards = {k: float(rewards_arr[k]) for k in range(self.N)}
        info = self.get_info()
        done = False  # infinite-horizon; externally truncated

        return obs_dict, rewards, done, info

    # =====================================================================
    # Per-agent query methods
    # =====================================================================
    def get_obs(self, k: int) -> np.ndarray:
        """Return the local observation vector for satellite *k*.

        Layout
        ------
        [0 : C]             per-channel interference power
        [C : C+U_per_sat]   per-user SINR (dB, normalised to [0,1] range)
        [C+U : C+U+L]      channel-state vector (fading samples)
        [C+U+L : C+U+L+C+M]  last action one-hot  (C channels + M beams)
        """
        obs = np.zeros(self.obs_dim, dtype=np.float32)
        idx = 0

        # (1) Per-channel interference power [C dims]
        interf = self._per_channel_interference(k)  # (C,)
        obs[idx: idx + self.C] = interf
        idx += self.C

        # (2) Per-user SINR (dB, clipped to [-10, 40] → normalise to [0,1]) [U dims]
        sinr_k = self._sinr_for_users(k)            # (U_per_sat,)
        sinr_db = 10.0 * np.log10(np.maximum(sinr_k, 1e-15))
        sinr_norm = np.clip((sinr_db + 10.0) / 50.0, 0.0, 1.0)
        obs[idx: idx + self.U_per_sat] = sinr_norm
        idx += self.U_per_sat

        # (3) Channel-state vector [L dims]
        obs[idx: idx + _L_CSI] = self._channel_fading[k]
        idx += _L_CSI

        # (4) Last action one-hot [C+M dims]  (clamp to valid range for robustness)
        last_c = int(self.last_channels[k]) % self.C
        last_b = int(self.last_beams[k]) % max(self.M, 1)
        if idx + last_c < self.obs_dim:
            obs[idx + last_c] = 1.0
        if idx + self.C + last_b < self.obs_dim:
            obs[idx + self.C + last_b] = 1.0
        idx += (self.C + self.M)

        return obs

    def get_reward(self, k: int) -> float:
        """Return the most recent shaped reward for satellite *k*."""
        U_tilde = self._altruistic_utility(self.satisfaction)
        delta_phi = self._potential_delta()
        return float(U_tilde[k] + self.lam * delta_phi[k])

    def get_info(self) -> Dict[str, Any]:
        """Diagnostic dictionary for the current slot."""
        comm_per_sat = self._comm_overhead()
        return {
            "slot": self.t - 1,
            "satisfaction": self.satisfaction.copy(),
            "mean_satisfaction": float(self.satisfaction.mean()),
            "throughput_bps": self.throughput.copy(),
            "sinr_db": self.sinr_db.copy(),
            "channels": self.current_channels.copy(),
            "beams": self.current_beams.copy(),
            "cumulative_satisfaction": self.cumulative_satisfaction,
            "cumulative_reward": self.cumulative_reward.copy(),
            "comm_overhead_bytes": comm_per_sat,
            "neighbor_count": self._neighbor_mask.sum(axis=1).astype(int),
            "beta": self.beta,
            "lambda": self.lam,
        }

    # =====================================================================
    # Action / observation space helpers
    # =====================================================================
    def action_space_sample(self) -> int:
        """Uniform random flat action in [0, C·M)."""
        return int(self.rng.integers(0, self.A_size))

    def action_space_sample_all(self) -> Dict[int, int]:
        """Uniform random joint action for all agents."""
        return {k: self.action_space_sample() for k in range(self.N)}

    def observation_shape(self) -> Tuple[int]:
        """Shape of a single-agent observation vector."""
        return (self.obs_dim,)

    # =====================================================================
    # Internal: SINR computation
    # =====================================================================
    def _sinr_for_users(self, k: int) -> np.ndarray:
        """SINR per user served by satellite *k*.  Returns array (U_per_sat,)."""
        c_k = int(self.current_channels[k])
        b_k = int(self.current_beams[k])
        beam_factor = self._beam_gain_factor(b_k, self.M)

        sinr_list = []
        for ui_local, uid in enumerate(self.sat_to_users[k]):
            # Desired signal
            sig = self._signal_power[k, ui_local] * beam_factor

            # Interference from satellites on the same channel
            interf = 0.0
            for j in range(self.N):
                if j == k:
                    continue
                if self.current_channels[j] != c_k:
                    continue
                if not self._neighbor_mask[k, j]:
                    continue
                b_j = int(self.current_beams[j])
                bf_j = self._beam_gain_factor(b_j, self.M)
                g_jk = self._coupling_matrix[j, k]
                interf += g_jk * bf_j

            snr = sig / max(interf + _SIGMA2, 1e-30)
            sinr_list.append(max(snr, 1e-15))

        return np.array(sinr_list, dtype=np.float64)

    def _compute_sinr(self) -> np.ndarray:
        """Vectorised SINR for all satellites × users.  Returns (N, U_per_sat)."""
        sinr = np.zeros((self.N, self.U_per_sat))
        for k in range(self.N):
            sinr[k] = self._sinr_for_users(k)
        self.sinr_db = 10.0 * np.log10(np.maximum(sinr.mean(axis=1), 1e-15))
        return sinr

    def _per_channel_interference(self, k: int) -> np.ndarray:
        """Aggregate interference power at satellite *k* on each channel [C]."""
        interf = np.zeros(self.C, dtype=np.float64)
        for c in range(self.C):
            total = 0.0
            for j in range(self.N):
                if j == k:
                    continue
                if self.current_channels[j] != c:
                    continue
                if not self._neighbor_mask[k, j]:
                    continue
                b_j = int(self.current_beams[j])
                total += self._coupling_matrix[j, k] * self._beam_gain_factor(b_j, self.M)
            interf[c] = total
        return interf

    @staticmethod
    def _beam_gain_factor(beam_idx: int, M: int = 4) -> float:
        """Simplified beam-specific directivity factor.

        Beam 0 (centre) is strongest; edges are slightly weaker.
        """
        centre = (M - 1) / 2.0
        return 1.0 + 0.05 * (centre - beam_idx)

    # =====================================================================
    # Internal: reward components
    # =====================================================================
    def _altruistic_utility(self, U: np.ndarray) -> np.ndarray:
        """Ũ_k = (1-β)·U_k + β · mean_{j ∈ N_k}(U_j).

        If a satellite has no neighbours, the altruistic term defaults
        to its own utility (equivalent to β=0 for that agent).
        """
        beta = self.beta
        if beta < 1e-12:
            return U.copy()

        U_tilde = np.zeros_like(U)
        for k in range(self.N):
            nbrs = np.where(self._neighbor_mask[k])[0]
            if len(nbrs) == 0:
                U_tilde[k] = U[k]
            else:
                mean_nbr = U[nbrs].mean()
                U_tilde[k] = (1.0 - beta) * U[k] + beta * mean_nbr
        return U_tilde

    def _potential_delta(self) -> np.ndarray:
        """Per-agent potential difference ΔΦ_k for reward shaping.

        ΔΦ_k(a_k, a_{-k}) = Φ(a_k, a_{-k}) − Φ(a_k^{prev}, a_{-k})

        Approximated as:
            ΔΦ_k ≈ U_k(a_k, a_{-k}) − U_k(a_k_prev, a_{-k})

        Since we cannot re-run the physics for the previous action after
        the fact, we use the *observed* slot-to-slot change:
            ΔΦ_k(t) = U_k(t) − U_k(t-1)
        This converges to the true potential difference in a potential
        game because others' actions are approximately stationary over
        one slot (standard assumption in slotted MARL reward shaping).
        """
        # Use stored previous satisfaction as proxy for Φ(t-1)
        # satisfaction here is U_k(t)
        # We keep a running _prev_sat array for this purpose
        if not hasattr(self, "_prev_sat"):
            self._prev_sat = np.full(self.N, 0.5)
        delta = self.satisfaction - self._prev_sat
        self._prev_sat = self.satisfaction.copy()
        return delta

    # =====================================================================
    # Internal: counterfactual potential (for potential-difference oracle)
    # =====================================================================
    def _counterfactual_satisfaction(
        self,
        k: int,
        alt_channel: int,
    ) -> np.ndarray:
        """Compute what satisfaction would be if agent *k* chose *alt_channel*.

        Uses a fast approximation: recompute interference at agent k's
        users assuming only the channel of k changes (others' channels fixed).
        """
        orig_c = self.current_channels[k]
        self.current_channels[k] = alt_channel
        sinr_cf = self._sinr_for_users(k)
        rate_cf = _shannon_rate(sinr_cf)
        sat_cf = _sigmoid(np.array([rate_cf.mean()]))
        self.current_channels[k] = orig_c  # restore
        return sat_cf

    def potential_diff_oracle(self, k: int, alt_channel: int) -> float:
        """Exact(ish) ΔΦ_k using counterfactual recomputation.

        Useful for debugging / analysis; too slow for training.
        """
        # Social welfare under current joint action
        phi_now = float(self.satisfaction.sum())
        # Social welfare under counterfactual (only k's channel changed)
        sat_cf = float(self._counterfactual_satisfaction(k, alt_channel)[0])
        # Approximate new social welfare: replace k's contribution
        phi_alt = phi_now - self.satisfaction[k] + sat_cf
        return phi_alt - phi_now

    # =====================================================================
    # Internal: communication overhead
    # =====================================================================
    def _comm_overhead(self) -> np.ndarray:
        """Per-satellite communication overhead in bytes for the current slot.

        GA-FDQN message: d_k neighbours × (64-d float vector + 2-d int action)
                         = d_k × 264 bytes.
        """
        deg = self._neighbor_mask.sum(axis=1)  # (N,)
        return deg * _MSG_BYTES_PER_NEIGHBOR

    # =====================================================================
    # Internal: slot-history recording
    # =====================================================================
    def _record_slot_stats(self) -> None:
        """Append current-slot statistics to self.history."""
        self.history["slot"].append(self.t)
        self.history["mean_satisfaction"].append(
            float(self.satisfaction.mean()))
        self.history["per_sat_satisfaction"].append(
            self.satisfaction.copy())
        self.history["comm_overhead_bytes"].append(
            self._comm_overhead())
        # Q-norm delta placeholder (filled by external agent)
        self.history["q_norm_delta"].append(0.0)

    # =====================================================================
    # Repr
    # =====================================================================
    def __repr__(self) -> str:
        return (f"SpectrumBeamEnv(N={self.N}, C={self.C}, M={self.M}, "
                f"β={self.beta:.2f}, λ={self.lam:.2f}, "
                f"obs_dim={self.obs_dim}, A={self.A_size})")


# ===================================================================
# Quick self-test
# ===================================================================
if __name__ == "__main__":
    print("=" * 64)
    print("SpectrumBeamEnv — self-test")
    print("=" * 64)

    # ---- 3×3 scenario --------------------------------------------------- #
    env = SpectrumBeamEnv(C=8, M=4, N=9, beta=0.3, lam=0.1,
                          seed=42, grid="3x3")
    print(f"\n{env}")
    print(f"  obs_dim  = {env.obs_dim}")
    print(f"  A_size   = {env.A_size}")
    print(f"  users    = {env.n_users}")
    print(f"  neighbors per sat = {env._neighbor_mask.sum(axis=1).tolist()}")

    obs_dict = env.reset()
    print(f"\n  After reset:")
    print(f"    obs keys   = {sorted(obs_dict.keys())}")
    print(f"    obs[0].shape = {obs_dict[0].shape}")
    print(f"    obs[0][:8]  (per-channel interf) = "
          f"{obs_dict[0][:8]}")
    print(f"    obs[0][8:10] (per-user SINR norm) = "
          f"{obs_dict[0][8:10]}")

    # Run 10 slots with random joint actions
    print(f"\n  Running 10 random-policy slots …")
    for step_i in range(10):
        actions = env.action_space_sample_all()
        obs_dict, rewards, done, info = env.step(actions)
        sat_mean = info["mean_satisfaction"]
        channels = info["channels"]
        print(f"    slot {step_i:3d}  "
              f"Ū={sat_mean:.4f}  "
              f"channels={channels.tolist()}  "
              f"rwd[0]={rewards[0]:+.4f}")

    print(f"\n  Cumulative satisfaction = {env.cumulative_satisfaction:.4f}")
    print(f"  Comm overhead (bytes/sat) = "
          f"{env.history['comm_overhead_bytes'][-1].tolist()}")

    # ---- 5×5 scenario --------------------------------------------------- #
    print(f"\n{'=' * 64}")
    print("5×5 scenario")
    print("=" * 64)
    env55 = SpectrumBeamEnv(C=16, M=4, N=25, beta=0.3, lam=0.1,
                            seed=123, grid="5x5")
    print(f"\n{env55}")
    obs55 = env55.reset()
    print(f"  obs_dim = {env55.obs_dim},  obs[0].shape = {obs55[0].shape}")

    # Run 5 slots
    for _ in range(5):
        acts = env55.action_space_sample_all()
        _, rew, _, info55 = env55.step(acts)
    print(f"  After 5 slots: Ū = {info55['mean_satisfaction']:.4f}")

    # ---- Test reward components ----------------------------------------- #
    print(f"\n{'=' * 64}")
    print("Reward-component breakdown (3×3)")
    print("=" * 64)
    env.reset()
    acts = {k: env.rng.integers(0, env.A_size) for k in range(env.N)}
    env.step(acts)
    for k in range(min(3, env.N)):
        U_k = env.satisfaction[k]
        U_tilde = env._altruistic_utility(env.satisfaction)[k]
        d_phi = env._potential_delta()[k]
        total = U_tilde + env.lam * d_phi
        print(f"  sat {k}: U={U_k:.4f}  Ũ={U_tilde:.4f}  "
              f"ΔΦ={d_phi:+.4f}  R̃={total:+.4f}")

    # ---- Test potential-difference oracle -------------------------------- #
    print(f"\n  Potential-difference oracle (sat 0, alt channel):")
    for alt_c in range(min(4, env.C)):
        dp = env.potential_diff_oracle(0, alt_c)
        print(f"    ΔΦ(c=0→c={alt_c}) = {dp:+.6f}")

    print(f"\n[env.py] OK")
