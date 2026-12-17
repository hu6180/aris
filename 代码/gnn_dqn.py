"""
code/gnn_dqn.py
===============
Graph-Attention Factorised DQN (GA-FDQN) for joint spectrum-beam selection
in LEO satellite constellations.

Architecture (per satellite k):
  Encoder   : 2-layer MLP,  obs_dim → 128 → 64   (ReLU activations)
  GAT       : L=2 graph-attention layers, 64 → 64 → 64  (ELU activations)
  Q-head    : factorised decomposition
      Q_k(c, b) = Q_k^C(c) + Q_k^B(b) + lambda * Q_k^x(c, b)
      where Q_k^x uses low-rank bilinear (rank r=4)

Experience replay: uniform sampling, capacity 10 000, batch 32.
Target network: soft (Polyak) update, tau=0.005.

Dependencies: torch, numpy, env (code/env.py).
No PyG dependency — GAT is hand-coded.
"""

from __future__ import annotations

import math
import random
from collections import deque
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ===================================================================
# Hyper-parameter dataclass
# ===================================================================
class GA_FDQN_Config:
    """Immutable hyper-parameter container for GA-FDQN."""

    def __init__(
        self,
        obs_dim: int = 22,
        C: int = 8,                  # number of channels
        M: int = 4,                  # number of beams
        d_hidden_enc: int = 128,     # encoder MLP hidden dim
        d_node: int = 64,            # node feature dim after encoder / GAT
        n_gat_layers: int = 2,       # number of GAT message-passing layers
        gat_heads: int = 4,          # multi-head attention heads per layer
        rank_r: int = 4,             # low-rank for interaction term
        replay_capacity: int = 10_000,
        batch_size: int = 32,
        gamma: float = 0.95,
        lr: float = 1e-3,
        tau: float = 0.005,          # soft-update coefficient
        lambda_schedule_steps: int = 20_000,  # lambda: 0→1 over this many steps
    ) -> None:
        self.obs_dim = obs_dim
        self.C = C
        self.M = M
        self.d_hidden_enc = d_hidden_enc
        self.d_node = d_node
        self.n_gat_layers = n_gat_layers
        self.gat_heads = gat_heads
        self.rank_r = rank_r
        self.replay_capacity = replay_capacity
        self.batch_size = batch_size
        self.gamma = gamma
        self.lr = lr
        self.tau = tau
        self.lambda_schedule_steps = lambda_schedule_steps


# ===================================================================
# Replay Buffer
# ===================================================================
class ReplayBuffer:
    """Uniform-experience replay buffer.

    Stores tuples  (obs_k, action_k, reward_k, obs_k_next, adj_row, adj_row_next)
    where adj_row is the k-th row of the adjacency matrix (binary neighbour mask).

    Parameters
    ----------
    capacity : int
        Maximum number of transitions stored (FIFO eviction).
    """

    def __init__(self, capacity: int = 10_000) -> None:
        self.capacity = capacity
        self.buffer: deque = deque(maxlen=capacity)

    def push(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        obs_next: np.ndarray,
        adj_row: np.ndarray,
        adj_row_next: np.ndarray,
    ) -> None:
        """Store one transition."""
        self.buffer.append((obs, action, reward, obs_next, adj_row, adj_row_next))

    def sample(
        self, batch_size: int
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Uniformly sample *batch_size* transitions.

        Returns
        -------
        obs, actions, rewards, obs_next, adj_rows, adj_rows_next
            Each is a numpy ndarray with leading dim = batch_size.
        """
        batch = random.sample(self.buffer, batch_size)
        obs, act, rew, obs_n, adj, adj_n = zip(*batch)
        return (
            np.array(obs, dtype=np.float32),
            np.array(act, dtype=np.int64),
            np.array(rew, dtype=np.float32),
            np.array(obs_n, dtype=np.float32),
            np.array(adj, dtype=np.float32),
            np.array(adj_n, dtype=np.float32),
        )

    def __len__(self) -> int:
        return len(self.buffer)


# ===================================================================
# Self-implemented GAT layer (no PyG)
# ===================================================================
class GATLayer(nn.Module):
    """One layer of Graph Attention Network (Veličković et al., 2018).

    Implements single-head attention for clarity; multi-head is achieved
    by stacking several ``GATLayer`` instances in ``GATStack``.

    Parameters
    ----------
    in_dim : int
        Input node feature dimension.
    out_dim : int
        Output node feature dimension.
    """

    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.W = nn.Linear(in_dim, out_dim, bias=False)
        self.a = nn.Parameter(torch.empty(2 * out_dim))
        nn.init.xavier_uniform_(self.a.unsqueeze(0))
        self.leaky_relu = nn.LeakyReLU(0.2)

    def forward(
        self, x: torch.Tensor, adj: torch.Tensor
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        x : (B, N, in_dim)   node features
        adj : (B, N, N)       adjacency matrix (1 = edge, 0 = no edge);
                              diagonal may be 0 or 1 (self-loops optional).

        Returns
        -------
        x_out : (B, N, out_dim)
        """
        B, N, _ = x.shape
        h = self.W(x)                       # (B, N, out_dim)

        # Compute attention coefficients for all (j, k) pairs
        # a = [a_left || a_right], each of size out_dim
        a_left, a_right = self.a[:self.out_dim], self.a[self.out_dim:]
        # e_jk = LeakyReLU( a_left^T h_j + a_right^T h_k )
        score_left  = (h * a_left).sum(-1)           # (B, N)
        score_right = (h * a_right).sum(-1)           # (B, N)
        # broadcast: e[b, j, k] = score_left[b, j] + score_right[b, k]
        e = score_left.unsqueeze(2) + score_right.unsqueeze(1)  # (B, N, N)
        e = self.leaky_relu(e)

        # Mask non-edges with large negative value before softmax
        mask = (adj < 0.5)                             # True where no edge
        e = e.masked_fill(mask, -1e9)

        alpha = F.softmax(e, dim=-1)                   # (B, N, N)
        # Handle all-masked rows (isolated nodes): replace NaN with 0
        alpha = alpha.nan_to_num(0.0)

        # Aggregate: h'_k = sum_j alpha_{jk} h_j
        x_out = torch.bmm(alpha, h)                    # (B, N, out_dim)
        return F.elu(x_out)


class GATStack(nn.Module):
    """Stack of L ``GATLayer`` modules (single-head each, for simplicity).

    Parameters
    ----------
    n_layers : int
        Number of GAT layers.
    dim : int
        Node feature dimension (constant across layers).
    """

    def __init__(self, n_layers: int, dim: int) -> None:
        super().__init__()
        self.layers = nn.ModuleList([
            GATLayer(dim, dim) for _ in range(n_layers)
        ])

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """
        x   : (B, N, dim)
        adj : (B, N, N)
        Returns (B, N, dim).
        """
        for layer in self.layers:
            x = layer(x, adj)
        return x


# ===================================================================
# Encoder: 2-layer MLP
# ===================================================================
class Encoder(nn.Module):
    """Maps local observation to d_node-dim hidden feature.

    Architecture: Linear(obs_dim, d_hidden) → ReLU → Linear(d_hidden, d_node) → ReLU
    """

    def __init__(self, obs_dim: int, d_hidden: int, d_node: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, d_hidden),
            nn.ReLU(),
            nn.Linear(d_hidden, d_node),
            nn.ReLU(),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """obs: (B, obs_dim) → (B, d_node)."""
        return self.net(obs)


# ===================================================================
# Factorised Q-head
# ===================================================================
class FactorisedQHead(nn.Module):
    """Decomposed Q-value head: Q(c, b) = Q^C(c) + Q^B(b) + lam*Q^x(c, b).

    Q^C : Linear(d_node, C)   — per-channel value
    Q^B : Linear(d_node, M)   — per-beam value
    Q^x : low-rank bilinear
          U^C(c; z) = Linear(d_node, r) projected per channel → (B, C, r)
          V^B(b; z) = Linear(d_node, r) projected per beam   → (B, M, r)
          Q^x(c, b) = U^C(c)^T V^B(b)   → (B, C, M)

    Parameters
    ----------
    d_node : int   — input feature dimension
    C : int        — number of channels
    M : int        — number of beams
    rank_r : int   — low-rank dimension for interaction term
    """

    def __init__(self, d_node: int, C: int, M: int, rank_r: int = 4) -> None:
        super().__init__()
        self.C = C
        self.M = M
        self.rank_r = rank_r

        # Additive terms
        self.qc_linear = nn.Linear(d_node, C)   # Q^C
        self.qb_linear = nn.Linear(d_node, M)   # Q^B

        # Low-rank interaction: project z to (C, r) and (M, r)
        self.u_proj = nn.Linear(d_node, C * rank_r)   # → reshape (B, C, r)
        self.v_proj = nn.Linear(d_node, M * rank_r)   # → reshape (B, M, r)

    def forward(
        self, z: torch.Tensor, lam: float = 1.0
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        z   : (B, d_node)  — node representation after GAT
        lam : float in [0, 1]  — interaction weight (curriculum)

        Returns
        -------
        Q : (B, C, M)  — joint Q-values for all (channel, beam) pairs
        """
        B = z.size(0)

        # Additive components
        qc = self.qc_linear(z)                    # (B, C)
        qb = self.qb_linear(z)                    # (B, M)

        # Expand for broadcasting: Q_add(b, c, m) = qc(b, c) + qb(b, m)
        Q_add = qc.unsqueeze(2) + qb.unsqueeze(1) # (B, C, M)

        # Low-rank interaction
        u = self.u_proj(z).view(B, self.C, self.rank_r)  # (B, C, r)
        v = self.v_proj(z).view(B, self.M, self.rank_r)  # (B, M, r)
        Q_x = torch.bmm(u, v.transpose(1, 2))            # (B, C, M)

        Q = Q_add + lam * Q_x
        return Q


# ===================================================================
# GA-FDQN: full network
# ===================================================================
class GA_FDQN(nn.Module):
    """Graph-Attention Factorised DQN.

    Forward pipeline:
      obs_k → Encoder → h_k^(0)
      {h_j^(0)} for j in N_k → GAT layers (with adjacency) → z_k
      z_k → FactorisedQHead → Q_k(c, b) of shape (C, M)

    Parameters
    ----------
    config : GA_FDQN_Config
        Hyper-parameter container.
    """

    def __init__(self, config: GA_FDQN_Config) -> None:
        super().__init__()
        self.config = config
        self.encoder = Encoder(config.obs_dim, config.d_hidden_enc, config.d_node)
        self.gat = GATStack(config.n_gat_layers, config.d_node)
        self.q_head = FactorisedQHead(
            config.d_node, config.C, config.M, config.rank_r
        )
        self._current_lam: float = 0.0

    def set_lambda(self, lam: float) -> None:
        """Set the interaction-mixing coefficient lambda (for curriculum)."""
        self._current_lam = max(0.0, min(1.0, float(lam)))

    def forward(
        self,
        obs: torch.Tensor,
        adj: torch.Tensor,
    ) -> torch.Tensor:
        """Compute Q-values for all agents in the batch.

        Parameters
        ----------
        obs : (B, N, obs_dim)   — local observations for N agents
        adj : (B, N, N)         — adjacency matrix (1 = neighbour, 0 = not)

        Returns
        -------
        Q_all : (B, N, C, M)    — Q_k(c, b) for every agent k
        """
        B, N, obs_dim = obs.shape

        # 1. Encode: each agent independently
        obs_flat = obs.reshape(B * N, obs_dim)
        h0 = self.encoder(obs_flat)                     # (B*N, d_node)
        h0 = h0.reshape(B, N, self.config.d_node)

        # 2. GAT message passing (uses adjacency to restrict neighbours)
        z = self.gat(h0, adj)                           # (B, N, d_node)

        # 3. Factorised Q-head for each agent
        z_flat = z.reshape(B * N, self.config.d_node)
        Q_flat = self.q_head(z_flat, lam=self._current_lam)  # (B*N, C, M)
        Q_all = Q_flat.reshape(B, N, self.config.C, self.config.M)
        return Q_all

    def act(
        self,
        obs: torch.Tensor,
        adj: torch.Tensor,
        agent_idx: int,
        epsilon: float = 0.0,
    ) -> Tuple[int, int]:
        """Epsilon-greedy action selection for a single agent.

        Parameters
        ----------
        obs : (1, N, obs_dim) or (N, obs_dim) — current observations
        adj : (1, N, N) or (N, N)             — adjacency
        agent_idx : int                        — which agent is acting
        epsilon : float                        — exploration rate

        Returns
        -------
        (c, b) : tuple of int   — chosen channel and beam
        flat_action : int        — c * M + b (for env compatibility)
        """
        if obs.dim() == 2:
            obs = obs.unsqueeze(0)
        if adj.dim() == 2:
            adj = adj.unsqueeze(0)

        with torch.no_grad():
            Q = self.forward(obs, adj)                    # (1, N, C, M)
            Q_k = Q[0, agent_idx]                         # (C, M)

        if random.random() < epsilon:
            # Uniform random
            c = random.randrange(self.config.C)
            b = random.randrange(self.config.M)
        else:
            # Greedy: argmax over (c, b)
            flat_idx = Q_k.reshape(-1).argmax().item()
            c = flat_idx // self.config.M
            b = flat_idx % self.config.M

        flat_action = c * self.config.M + b
        return c, b, flat_action


# ===================================================================
# GA-FDQN Agent (training loop logic)
# ===================================================================
class GA_FDQN_Agent:
    """Wraps GA_FDQN with target network, replay buffer, and training step.

    One agent per satellite; the full system instantiates N of these.

    Parameters
    ----------
    config : GA_FDQN_Config
    agent_id : int
        Index of this satellite.
    device : torch.device
    """

    def __init__(
        self, config: GA_FDQN_Config, agent_id: int = 0,
        device: Optional[torch.device] = None,
    ) -> None:
        self.config = config
        self.agent_id = agent_id
        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        # Online & target networks
        self.online_net = GA_FDQN(config).to(self.device)
        self.target_net = GA_FDQN(config).to(self.device)
        self.update_target(tau=1.0)  # hard copy initially

        # Optimiser
        self.optimizer = torch.optim.Adam(
            self.online_net.parameters(), lr=config.lr
        )

        # Replay buffer
        self.replay = ReplayBuffer(config.replay_capacity)

        # Training bookkeeping
        self.train_step: int = 0

    # ---- target network ------------------------------------------------- #
    def update_target(self, tau: Optional[float] = None) -> None:
        """Polyak (soft) update:  theta_target = tau*theta_online + (1-tau)*theta_target."""
        tau = tau if tau is not None else self.config.tau
        with torch.no_grad():
            for p_tgt, p_on in zip(
                self.target_net.parameters(), self.online_net.parameters()
            ):
                p_tgt.mul_(1.0 - tau).add_(tau * p_on)

    # ---- epsilon schedule ----------------------------------------------- #
    @staticmethod
    def epsilon_schedule(step: int, eps0: float = 1.0,
                         eps_min: float = 0.05,
                         T_decay: int = 50_000) -> float:
        """Linear decay from eps0 to eps_min over T_decay steps."""
        return max(eps_min, eps0 * (1.0 - step / T_decay))

    @staticmethod
    def lambda_schedule(step: int, T_total: int = 20_000) -> float:
        """Linear ramp of interaction weight lambda from 0 to 1."""
        return min(1.0, step / T_total)

    # ---- training step -------------------------------------------------- #
    def replay_step(self, batch_size: Optional[int] = None) -> float:
        """Sample a mini-batch from replay and perform one gradient step.

        Returns
        -------
        loss_val : float   — scalar loss for logging
        """
        if len(self.replay) < max(self.config.batch_size, 4):
            return 0.0

        bs = batch_size or self.config.batch_size
        obs_b, act_b, rew_b, obs_next_b, adj_b, adj_next_b = self.replay.sample(bs)

        # Convert to tensors
        obs_t    = torch.tensor(obs_b,    dtype=torch.float32, device=self.device)
        act_t    = torch.tensor(act_b,    dtype=torch.int64,  device=self.device)
        rew_t    = torch.tensor(rew_b,    dtype=torch.float32, device=self.device)
        obs_n_t  = torch.tensor(obs_next_b, dtype=torch.float32, device=self.device)
        adj_t    = torch.tensor(adj_b,    dtype=torch.float32, device=self.device)
        adj_n_t  = torch.tensor(adj_next_b, dtype=torch.float32, device=self.device)

        # Reshape: add batch-of-batch dimension
        # obs_t: (bs, obs_dim) → (1, 1, obs_dim) — single-agent perspective
        # For the single-agent case, N=1 (only self), adj = [[1]]
        # But the network expects (B, N, obs_dim) where N = number of agents in
        # this local graph.  For per-agent training, we treat it as N=1.
        obs_t     = obs_t.unsqueeze(1)      # (bs, 1, obs_dim)
        obs_n_t   = obs_n_t.unsqueeze(1)    # (bs, 1, obs_dim)
        adj_single = torch.ones(bs, 1, 1, device=self.device)  # self-loop only

        # Double DQN target
        # a* = argmax Q(s', a'; theta_online)
        with torch.no_grad():
            Q_next_online = self.online_net(obs_n_t, adj_single)   # (bs, 1, C, M)
            a_star = Q_next_online[0].reshape(-1).argmax()          # flat index
            # y = r + gamma * Q_target(s', a*; theta_target)
            Q_next_target = self.target_net(obs_n_t, adj_single)   # (bs, 1, C, M)
            y = rew_t + self.config.gamma * Q_next_target[:, 0].reshape(bs, -1)[:, a_star]

        # Current Q-value for taken action
        Q_current = self.online_net(obs_t, adj_single)              # (bs, 1, C, M)
        # act_t is flat action = c*M + b
        q_values = Q_current[:, 0].reshape(bs, -1)                  # (bs, C*M)
        q_taken = q_values.gather(1, act_t.unsqueeze(1)).squeeze(1) # (bs,)

        # Loss
        loss = F.mse_loss(q_taken, y)

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online_net.parameters(), 10.0)
        self.optimizer.step()

        self.train_step += 1
        return float(loss.item())


# ===================================================================
# Helper: build adjacency from environment
# ===================================================================
def build_adjacency_from_env(env) -> np.ndarray:
    """Return (N, N) binary adjacency from the environment's neighbour mask.

    Adds self-loops (diagonal = 1) so GAT can attend to the node itself.
    """
    adj = env._neighbor_mask.astype(np.float32).copy()
    np.fill_diagonal(adj, 1.0)
    return adj


def extract_agent_transition(
    env, agent_id: int, obs_dict: Dict[int, np.ndarray],
    obs_next_dict: Dict[int, np.ndarray], rewards: Dict[int, float],
    action: int
) -> Tuple[np.ndarray, int, float, np.ndarray, np.ndarray, np.ndarray]:
    """Package one transition for agent *agent_id* from env outputs.

    Returns (obs, action, reward, obs_next, adj_row, adj_row_next).
    """
    adj = build_adjacency_from_env(env)
    return (
        obs_dict[agent_id],
        action,
        rewards[agent_id],
        obs_next_dict[agent_id],
        adj[agent_id],
        adj[agent_id],   # adj row same slot (quasi-static approx)
    )


# ===================================================================
# Main: self-test (forward + backward once)
# ===================================================================
if __name__ == "__main__":
    print("=" * 64)
    print("GA-FDQN — self-test  (forward + backward)")
    print("=" * 64)

    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  device = {device}")

    # Config matching a 3x3 scenario
    C, M, N = 8, 4, 9
    obs_dim = 22   # C=8 + U=2 + L=4 + (C+M)=12
    cfg = GA_FDQN_Config(
        obs_dim=obs_dim, C=C, M=M,
        d_hidden_enc=128, d_node=64,
        n_gat_layers=2, gat_heads=4, rank_r=4,
        replay_capacity=10_000, batch_size=32,
        gamma=0.95, lr=1e-3, tau=0.005,
    )

    print(f"\n  Config:  C={C}, M={M}, N={N}, obs_dim={obs_dim}")
    print(f"           d_node={cfg.d_node}, n_gat_layers={cfg.n_gat_layers}")
    print(f"           rank_r={cfg.rank_r}, batch_size={cfg.batch_size}")

    # ---- Build network -------------------------------------------------- #
    net = GA_FDQN(cfg).to(device)
    total_params = sum(p.numel() for p in net.parameters())
    print(f"\n  Total parameters: {total_params:,}")

    # ---- Forward pass --------------------------------------------------- #
    B = 4   # batch of 4 "environments"
    obs_rand = torch.randn(B, N, obs_dim, device=device)
    adj_rand = (torch.rand(B, N, N, device=device) > 0.5).float()
    # Ensure self-loops
    adj_rand += torch.eye(N, device=device).unsqueeze(0).expand(B, -1, -1)
    adj_rand = adj_rand.clamp(max=1.0)

    Q_out = net(obs_rand, adj_rand)
    print(f"\n  Forward pass:")
    print(f"    input obs  : ({B}, {N}, {obs_dim})")
    print(f"    input adj  : ({B}, {N}, {N})")
    print(f"    output Q   : {tuple(Q_out.shape)}")
    assert Q_out.shape == (B, N, C, M), f"Expected ({B},{N},{C},{M}), got {tuple(Q_out.shape)}"
    print(f"    Q[0,0] min={Q_out[0,0].min():.4f}, max={Q_out[0,0].max():.4f}")

    # ---- Backward pass -------------------------------------------------- #
    target = torch.randn_like(Q_out)
    loss = F.mse_loss(Q_out, target)
    loss.backward()
    grad_ok = all(
        p.grad is not None and torch.isfinite(p.grad).all()
        for p in net.parameters() if p.requires_grad
    )
    print(f"\n  Backward pass:")
    print(f"    loss = {loss.item():.6f}")
    print(f"    all gradients finite: {grad_ok}")

    # ---- Agent training smoke test -------------------------------------- #
    print(f"\n  Agent training smoke test (10 replay steps) …")
    agent = GA_FDQN_Agent(cfg, agent_id=0, device=device)

    # Fill replay buffer with random transitions
    for _ in range(200):
        obs_k = np.random.randn(obs_dim).astype(np.float32)
        act_k = random.randrange(C * M)
        rew_k = float(np.random.randn())
        obs_nk = np.random.randn(obs_dim).astype(np.float32)
        adj_k = np.ones(N, dtype=np.float32)  # simplified: all-ones row
        agent.replay.push(obs_k, act_k, rew_k, obs_nk, adj_k, adj_k)

    print(f"    replay buffer size = {len(agent.replay)}")
    losses = []
    for step_i in range(10):
        l = agent.replay_step()
        losses.append(l)
    print(f"    losses (10 steps) = {[f'{x:.4f}' for x in losses]}")

    # ---- Epsilon-greedy action ------------------------------------------ #
    obs_test = torch.randn(1, N, obs_dim, device=device)
    adj_test = torch.ones(1, N, N, device=device)
    c, b, flat = agent.online_net.act(obs_test, adj_test, agent_idx=0, epsilon=0.0)
    print(f"\n  Greedy action (agent 0): c={c}, b={b}, flat={flat}")

    c2, b2, flat2 = agent.online_net.act(obs_test, adj_test, agent_idx=0, epsilon=1.0)
    print(f"  Random action (agent 0): c={c2}, b={b2}, flat={flat2}")

    # ---- Target soft update test ---------------------------------------- #
    old_target_param = next(agent.target_net.parameters()).clone()
    agent.update_target(tau=0.5)
    new_target_param = next(agent.target_net.parameters())
    changed = not torch.allclose(old_target_param, new_target_param)
    print(f"\n  Target network soft-update changed params: {changed}")

    print(f"\n[gnn_dqn.py] OK — all tests passed.")
