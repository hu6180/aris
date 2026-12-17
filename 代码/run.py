"""
code/run.py
===========
主训练与评估脚本 —— GA-FDQN + 4 基线，覆盖实验 E1–E12。

用法
----
  python run.py --exp E1 --seed 0 --config config.yaml
  python run.py --exp E6 --beta 0.5 --epochs 400
  python run.py --exp E12                     # 自动多种子

命令行参数
----------
  --seed     int    随机种子（默认 0）
  --config   str    配置文件路径（默认 config.yaml）
  --exp      str    实验编号 E1–E12
  --epochs   int    训练迭代数（覆盖 config）
  --beta     float  利他系数 β（覆盖 config）
  --C        int    信道数（覆盖 config）
  --M        int    波束数（覆盖 config）
  --N        int    卫星数（覆盖 config）

类
--
  SystemReplayBuffer   全系统经验回放
  MultiAgentGA         GA-FDQN 多智能体训练封装
  VanillaDQNNet        无 GAT / 无分解的 DQN 网络
  VanillaDQNAgent      Vanilla DQN 多智能体封装
  DCASLAAgent          基于势博弈的对数线性学习（论文[3]）
  GreedySA             集中式贪心 + 模拟退火参照

函数
----
  build_env()          根据配置构建环境
  train()              通用训练循环
  evaluate()           单次评估
  compute_metrics()    指标计算
  run_experiment()     按实验编号调度
  main()               入口

依赖: torch, numpy, env.py, gnn_dqn.py, constellation.py, interference_graph.py
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

# ---------------------------------------------------------------------------
# 将 code/ 加入 sys.path，以便 import 同级模块
# ---------------------------------------------------------------------------
_CODE_DIR = str(Path(__file__).resolve().parent)
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from env import SpectrumBeamEnv  # noqa: E402
from gnn_dqn import (  # noqa: E402
    GA_FDQN,
    GA_FDQN_Agent,
    GA_FDQN_Config,
    GATStack,
    Encoder,
    FactorisedQHead,
    build_adjacency_from_env,
)


# ===================================================================
# 0. 全局工具
# ===================================================================
def set_global_seed(seed: int) -> None:
    """设定所有随机种子以保证可复现。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_config(path: str) -> Dict[str, Any]:
    """读取 YAML 配置文件并返回嵌套字典。"""
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def flat_action(c: int, b: int, M: int) -> int:
    return c * M + b


def decode_action(a: int, M: int) -> Tuple[int, int]:
    return a // M, a % M


# ===================================================================
# 1. 全系统经验回放
# ===================================================================
class SystemReplayBuffer:
    """存储全系统 (obs_all, adj, actions, rewards, obs_next_all) 的回放池。

    与 gnn_dqn.ReplayBuffer 不同，这里每条样本包含 **全部 N 个智能体**
    的观测和动作，保证 GAT 在训练时能看到完整的干扰图。
    """

    def __init__(self, capacity: int = 100_000):
        self.capacity = capacity
        self._buf: deque = deque(maxlen=capacity)

    def push(
        self,
        obs_all: np.ndarray,      # (N, obs_dim)
        adj: np.ndarray,          # (N, N)
        actions: np.ndarray,      # (N,)
        rewards: np.ndarray,      # (N,)
        obs_next_all: np.ndarray, # (N, obs_dim)
    ) -> None:
        self._buf.append((obs_all, adj, actions, rewards, obs_next_all))

    def sample(self, batch_size: int):
        idx = random.sample(range(len(self._buf)), batch_size)
        obs, adj, act, rew, obs_n = zip(*(self._buf[i] for i in idx))
        return (
            np.array(obs, dtype=np.float32),      # (B, N, obs_dim)
            np.array(adj, dtype=np.float32),       # (B, N, N)
            np.array(act, dtype=np.int64),         # (B, N)
            np.array(rew, dtype=np.float32),       # (B, N)
            np.array(obs_n, dtype=np.float32),     # (B, N, obs_dim)
        )

    def __len__(self) -> int:
        return len(self._buf)


# ===================================================================
# 2. MultiAgentGA — GA-FDQN 多智能体训练封装
# ===================================================================
class MultiAgentGA:
    """将 N 个 GA_FDQN_Agent 统一管理，共享系统级回放与训练步。

    Parameters
    ----------
    N : int              卫星数
    cfg : GA_FDQN_Config 网络超参
    device : torch.device
    use_gat : bool       是否启用 GAT 消息传递（消融 E8 设为 False）
    use_decomposition : bool  是否使用分解 Q 头（消融 E9 设为 False）
    """

    def __init__(
        self,
        N: int,
        cfg: GA_FDQN_Config,
        device: torch.device,
        use_gat: bool = True,
        use_decomposition: bool = True,
    ):
        self.N = N
        self.cfg = cfg
        self.device = device
        self.use_gat = use_gat
        self.use_decomposition = use_decomposition

        # 共享网络（所有智能体参数共享——同质智能体）
        self.online_net = GA_FDQN(cfg).to(device)
        self.target_net = GA_FDQN(cfg).to(device)
        self.target_net.load_state_dict(self.online_net.state_dict())

        self.optimizer = torch.optim.Adam(self.online_net.parameters(), lr=cfg.lr)
        self.replay = SystemReplayBuffer(cfg.replay_capacity)

        self.train_step: int = 0
        self._current_lam: float = 0.0
        self._current_eps: float = 1.0

        # ---- 消融：无分解时用 flat Q 头 ----
        if not use_decomposition:
            self.flat_head = nn.Linear(cfg.d_node, cfg.C * cfg.M).to(device)
            self.flat_target = nn.Linear(cfg.d_node, cfg.C * cfg.M).to(device)
            self.flat_target.load_state_dict(self.flat_head.state_dict())
            # 将 flat_head 参数纳入优化器
            self.optimizer.add_param_group(
                {"params": self.flat_head.parameters()}
            )
        else:
            self.flat_head = None
            self.flat_target = None

    # ---- lambda / epsilon 调度 ----
    def set_lambda(self, lam: float) -> None:
        self._current_lam = max(0.0, min(1.0, lam))
        # GA_FDQN.forward reads self._current_lam (on the network),
        # so propagate via the network's own set_lambda method.
        self.online_net.set_lambda(self._current_lam)
        self.target_net.set_lambda(self._current_lam)

    def set_epsilon(self, eps: float) -> None:
        self._current_eps = max(0.0, min(1.0, eps))

    # ---- 动作选择 ----
    def select_actions(
        self,
        obs_all: np.ndarray,   # (N, obs_dim)
        adj: np.ndarray,        # (N, N)
        epsilon: float,
    ) -> np.ndarray:
        """为所有 N 个智能体选择动作。返回 (N,) flat actions。"""
        if not self.use_gat:
            # 消融：屏蔽邻居，只保留自环
            adj_eff = np.eye(adj.shape[0], dtype=np.float32)
        else:
            adj_eff = adj

        obs_t = torch.tensor(obs_all, dtype=torch.float32,
                             device=self.device).unsqueeze(0)   # (1, N, obs_dim)
        adj_t = torch.tensor(adj_eff, dtype=torch.float32,
                             device=self.device).unsqueeze(0)   # (1, N, N)

        with torch.no_grad():
            Q = self.online_net(obs_t, adj_t)  # (1, N, C, M)

        actions = np.zeros(self.N, dtype=np.int64)
        for k in range(self.N):
            if random.random() < epsilon:
                actions[k] = random.randrange(self.cfg.C * self.cfg.M)
            else:
                Qk = Q[0, k]  # (C, M)
                if not self.use_decomposition and self.flat_head is not None:
                    # 用 flat head 的 Q 值
                    z_k = self._encode_node(obs_all[k:k+1], adj_eff[k:k+1])
                    q_flat = self.flat_head(z_k).reshape(-1)  # (C*M,)
                    flat_idx = q_flat.argmax().item()
                else:
                    flat_idx = Qk.reshape(-1).argmax().item()
                actions[k] = flat_idx
        return actions

    def _encode_node(self, obs_k: np.ndarray, adj_row: np.ndarray) -> torch.Tensor:
        """编码单个节点的特征（用于 flat head）。单节点直接过编码器，不走 GAT。"""
        obs_t = torch.tensor(obs_k, dtype=torch.float32,
                             device=self.device)  # (1, obs_dim)
        with torch.no_grad():
            h = self.online_net.encoder(obs_t)  # (1, d_node)
        return h[0]  # (d_node,)

    # ---- 训练步 ----
    def train_step_fn(self, batch_size: int = 32) -> float:
        if len(self.replay) < max(batch_size, 8):
            return 0.0

        obs_b, adj_b, act_b, rew_b, obs_nb = self.replay.sample(batch_size)
        # 消融处理
        if not self.use_gat:
            adj_b = np.eye(adj_b.shape[1], dtype=np.float32)[np.newaxis].repeat(
                batch_size, axis=0)
            obs_nb = obs_nb  # adj 替换即可

        obs_t = torch.tensor(obs_b, dtype=torch.float32, device=self.device)
        adj_t = torch.tensor(adj_b, dtype=torch.float32, device=self.device)
        act_t = torch.tensor(act_b, dtype=torch.int64, device=self.device)
        rew_t = torch.tensor(rew_b, dtype=torch.float32, device=self.device)
        obs_nt = torch.tensor(obs_nb, dtype=torch.float32, device=self.device)

        total_loss = 0.0
        self.optimizer.zero_grad()

        for k in range(self.N):
            # ---- Double DQN target ----
            with torch.no_grad():
                Q_next_on = self.online_net(obs_nt, adj_t)   # (B,N,C,M)
                if self.use_decomposition:
                    a_star = Q_next_on[:, k].reshape(batch_size, -1).argmax(dim=1)
                else:
                    z_next = self._batch_encode(obs_nt, adj_t)
                    q_flat_next = self.flat_target(z_next[:, k]).reshape(batch_size, -1)
                    a_star = q_flat_next.argmax(dim=1)

                Q_next_tgt = self.target_net(obs_nt, adj_t)
                if self.use_decomposition:
                    q_tgt_all = Q_next_tgt[:, k].reshape(batch_size, -1)
                else:
                    z_tgt = self._batch_encode_target(obs_nt, adj_t)
                    q_tgt_all = self.flat_target(z_tgt[:, k]).reshape(batch_size, -1)

                q_next_star = q_tgt_all.gather(1, a_star.unsqueeze(1)).squeeze(1)
                y = rew_t[:, k] + self.cfg.gamma * q_next_star

            # ---- 当前 Q ----
            if self.use_decomposition:
                Q_cur = self.online_net(obs_t, adj_t)   # (B,N,C,M)
                q_all = Q_cur[:, k].reshape(batch_size, -1)
            else:
                z_cur = self._batch_encode(obs_t, adj_t)
                q_all = self.flat_head(z_cur[:, k]).reshape(batch_size, -1)

            q_taken = q_all.gather(1, act_t[:, k].unsqueeze(1)).squeeze(1)
            loss_k = F.mse_loss(q_taken, y)
            total_loss = total_loss + loss_k

        total_loss = total_loss / self.N
        total_loss.backward()
        nn.utils.clip_grad_norm_(self.online_net.parameters(), 10.0)
        if self.flat_head is not None:
            nn.utils.clip_grad_norm_(self.flat_head.parameters(), 10.0)
        self.optimizer.step()

        self.train_step += 1
        return float(total_loss.item())

    def _batch_encode(self, obs: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """(B,N,obs_dim) → (B,N,d_node)"""
        B, N, od = obs.shape
        h = self.online_net.encoder(obs.reshape(B * N, od)).reshape(B, N, -1)
        if self.use_gat:
            return self.online_net.gat(h, adj)
        return h

    def _batch_encode_target(self, obs: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        B, N, od = obs.shape
        h = self.target_net.encoder(obs.reshape(B * N, od)).reshape(B, N, -1)
        if self.use_gat:
            return self.target_net.gat(h, adj)
        return h

    # ---- 目标网络同步 ----
    def sync_target(self) -> None:
        """硬同步目标网络。"""
        self.target_net.load_state_dict(self.online_net.state_dict())
        if self.flat_head is not None:
            self.flat_target.load_state_dict(self.flat_head.state_dict())


# ===================================================================
# 3. Vanilla DQN — 无 GAT / 无分解
# ===================================================================
class VanillaDQNNet(nn.Module):
    """标准 MLP DQN：obs → 128 → 64 → C×M（flat Q 头）。"""

    def __init__(self, obs_dim: int, C: int, M: int, d_hidden: int = 128):
        super().__init__()
        self.C, self.M = C, M
        self.net = nn.Sequential(
            nn.Linear(obs_dim, d_hidden),
            nn.ReLU(),
            nn.Linear(d_hidden, 64),
            nn.ReLU(),
            nn.Linear(64, C * M),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """obs: (B, obs_dim) → (B, C*M)"""
        return self.net(obs)


class VanillaDQNAgent:
    """Vanilla DQN 多智能体封装（每个卫星一个独立网络——不共享参数）。"""

    def __init__(self, N: int, obs_dim: int, C: int, M: int,
                 lr: float = 1e-3, gamma: float = 0.95,
                 replay_cap: int = 100_000, batch_size: int = 32,
                 device: torch.device = None):
        self.N, self.C, self.M = N, C, M
        self.gamma = gamma
        self.batch_size = batch_size
        self.device = device or torch.device("cpu")

        # 每颗卫星独立网络
        self.nets = [VanillaDQNNet(obs_dim, C, M).to(self.device) for _ in range(N)]
        self.targets = [VanillaDQNNet(obs_dim, C, M).to(self.device) for _ in range(N)]
        self.optims = [torch.optim.Adam(n.parameters(), lr=lr) for n in self.nets]
        for i in range(N):
            self.targets[i].load_state_dict(self.nets[i].state_dict())

        self.replays = [SystemReplayBuffer(replay_cap) for _ in range(N)]
        self.train_step_count = 0

    def select_actions(self, obs_all: np.ndarray, epsilon: float) -> np.ndarray:
        actions = np.zeros(self.N, dtype=np.int64)
        for k in range(self.N):
            if random.random() < epsilon:
                actions[k] = random.randrange(self.C * self.M)
            else:
                obs_t = torch.tensor(obs_all[k:k+1], dtype=torch.float32,
                                     device=self.device)
                with torch.no_grad():
                    q = self.nets[k](obs_t).reshape(-1)
                actions[k] = q.argmax().item()
        return actions

    def store(self, k: int, obs_all, adj, actions, rewards, obs_next_all):
        self.replays[k].push(obs_all, adj, actions, rewards, obs_next_all)

    def train_step_fn(self) -> float:
        total_loss = 0.0
        for k in range(self.N):
            if len(self.replays[k]) < max(self.batch_size, 8):
                continue
            obs_b, _, act_b, rew_b, obs_nb = self.replays[k].sample(self.batch_size)
            obs_t = torch.tensor(obs_b[:, k], dtype=torch.float32, device=self.device)
            act_t = torch.tensor(act_b[:, k], dtype=torch.int64, device=self.device)
            rew_t = torch.tensor(rew_b[:, k], dtype=torch.float32, device=self.device)
            obs_nt = torch.tensor(obs_nb[:, k], dtype=torch.float32, device=self.device)

            with torch.no_grad():
                q_next = self.targets[k](obs_nt).max(dim=1)[0]
                y = rew_t + self.gamma * q_next

            q_cur = self.nets[k](obs_t).gather(1, act_t.unsqueeze(1)).squeeze(1)
            loss = F.mse_loss(q_cur, y)
            self.optims[k].zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.nets[k].parameters(), 10.0)
            self.optims[k].step()
            total_loss += loss.item()

        self.train_step_count += 1
        return total_loss / max(self.N, 1)

    def sync_target(self):
        for k in range(self.N):
            self.targets[k].load_state_dict(self.nets[k].state_dict())


# ===================================================================
# 4. DCASLA — 势博弈对数线性学习（论文[3]）
# ===================================================================
class DCASLAAgent:
    """基于势博弈的分布式频谱-波束选择（Li et al., TCOM 2024）。

    每个时隙每个智能体：
      1. 以概率 1-1/(t+2) 做最佳响应（best response）：
         遍历自身动作空间，选使本地效用最大的动作。
      2. 以概率 1/(t+2) 随机探索（对数线性学习）。

    适配：在原始仅选频的基础上扩展为频谱×波束联合动作。
    """

    def __init__(self, N: int, C: int, M: int):
        self.N, self.C, self.M = N, C, M
        self.A = C * M
        self.current_actions = np.zeros(N, dtype=np.int64)

    def select_actions(self, env: SpectrumBeamEnv, t: int) -> np.ndarray:
        actions = np.zeros(self.N, dtype=np.int64)
        explore_prob = 1.0 / (t + 2)

        for k in range(self.N):
            if random.random() < explore_prob:
                # 随机探索
                actions[k] = random.randrange(self.A)
            else:
                # 最佳响应：遍历所有动作，选满意度最高的
                best_a = int(self.current_actions[k])
                best_u = -1.0
                for a in range(self.A):
                    c, b = decode_action(a, self.M)
                    # 临时设定动作
                    env.current_channels[k] = c
                    env.current_beams[k] = b
                    sinr_k = env._sinr_for_users(k)
                    from env import _shannon_rate, _sigmoid
                    rate = _shannon_rate(sinr_k).mean()
                    u = float(_sigmoid(np.array([rate]))[0])
                    # 加上邻居满意度（势博弈利他项）
                    nbrs = np.where(env._neighbor_mask[k])[0]
                    if len(nbrs) > 0 and env.beta > 0:
                        u_nbr = 0.0
                        for j in nbrs:
                            cj = int(env.current_channels[j])
                            bj = int(env.current_beams[j])
                            sinr_j = env._sinr_for_users(j)
                            r_j = _shannon_rate(sinr_j).mean()
                            u_nbr += float(_sigmoid(np.array([r_j]))[0])
                        u = (1 - env.beta) * u + env.beta * u_nbr / len(nbrs)
                    if u > best_u:
                        best_u = u
                        best_a = a
                actions[k] = best_a

        self.current_actions = actions.copy()
        return actions


# ===================================================================
# 5. 集中式贪心 + 模拟退火（近最优参照）
# ===================================================================
class GreedySA:
    """集中式近最优参照：贪心图着色初始化 + 模拟退火精化。

    在仿真开始时运行一次，输出近最优联合动作。
    作为基线，每时隙直接使用此动作。
    """

    def __init__(self, env: SpectrumBeamEnv, sa_iter: int = 1000, T0: float = 1.0):
        self.env = env
        self.sa_iter = sa_iter
        self.T0 = T0

    def solve(self) -> np.ndarray:
        """返回近最优联合动作 (N,) flat actions。"""
        env = self.env
        N, C, M = env.N, env.C, env.M

        # ---- 贪心初始化：按卫星序号逐个选最优信道/波束 ----
        joint = np.zeros(N, dtype=np.int64)
        for k in range(N):
            best_a, best_u = 0, -1.0
            for a in range(C * M):
                c, b = decode_action(a, M)
                env.current_channels[k] = c
                env.current_beams[k] = b
                sinr_k = env._sinr_for_users(k)
                from env import _shannon_rate, _sigmoid
                rate = _shannon_rate(sinr_k).mean()
                u = float(_sigmoid(np.array([rate]))[0])
                if u > best_u:
                    best_u = u
                    best_a = a
            joint[k] = best_a

        # ---- 模拟退火精化 ----
        current = joint.copy()
        current_score = self._eval_joint(current)
        best = current.copy()
        best_score = current_score
        T = self.T0

        for it in range(self.sa_iter):
            # 随机扰动一颗卫星的动作
            k = random.randrange(N)
            old_a = current[k]
            current[k] = random.randrange(C * M)
            new_score = self._eval_joint(current)
            delta = new_score - current_score
            if delta > 0 or random.random() < math.exp(delta / max(T, 1e-10)):
                current_score = new_score
                if current_score > best_score:
                    best = current.copy()
                    best_score = current_score
            else:
                current[k] = old_a
            T *= 0.995

        # 恢复环境状态
        for k in range(N):
            c, b = decode_action(int(joint[k]), M)
            env.current_channels[k] = c
            env.current_beams[k] = b
        return best

    def _eval_joint(self, joint: np.ndarray) -> float:
        env = self.env
        N, M = env.N, env.M
        for k in range(N):
            c, b = decode_action(int(joint[k]), M)
            env.current_channels[k] = c
            env.current_beams[k] = b
        sinr_all = env._compute_sinr()
        from env import _shannon_rate, _sigmoid
        rates = _shannon_rate(sinr_all)
        sats = _sigmoid(rates.mean(axis=1))
        return float(sats.mean())


# ===================================================================
# 6. Beam-only DQN（消融 E11 的对照——仅选波束）
# ===================================================================
class BeamOnlyDQN:
    """仅做波束选择（所有卫星固定信道 0）的 DQN 基线。"""

    def __init__(self, N: int, obs_dim: int, M: int,
                 lr: float = 1e-3, gamma: float = 0.95,
                 device: torch.device = None):
        self.N, self.M = N, M
        self.gamma = gamma
        self.device = device or torch.device("cpu")
        # 波束 Q 网络: obs → 64 → M
        self.nets = [nn.Sequential(
            nn.Linear(obs_dim, 64), nn.ReLU(), nn.Linear(64, M)
        ).to(self.device) for _ in range(N)]
        self.optims = [torch.optim.Adam(n.parameters(), lr=lr) for n in self.nets]
        self.replays = [deque(maxlen=50_000) for _ in range(N)]

    def select_actions(self, obs_all: np.ndarray, epsilon: float) -> np.ndarray:
        """返回 flat action = 0 * M + beam = beam（信道固定为 0）。"""
        actions = np.zeros(self.N, dtype=np.int64)
        for k in range(self.N):
            if random.random() < epsilon:
                b = random.randrange(self.M)
            else:
                obs_t = torch.tensor(obs_all[k:k+1], dtype=torch.float32,
                                     device=self.device)
                with torch.no_grad():
                    q = self.nets[k](obs_t).reshape(-1)
                b = q.argmax().item()
            actions[k] = b  # flat = 0*M + b
        return actions

    def store(self, k, obs, action, reward, obs_next):
        self.replays[k].append((obs, action % self.M, reward, obs_next))

    def train_step_fn(self, batch_size: int = 32) -> float:
        total_loss = 0.0
        for k in range(self.N):
            if len(self.replays[k]) < max(batch_size, 4):
                continue
            idx = random.sample(range(len(self.replays[k])), batch_size)
            batch = [self.replays[k][i] for i in idx]
            obs_b = torch.tensor(np.array([x[0] for x in batch]),
                                 dtype=torch.float32, device=self.device)
            act_b = torch.tensor(np.array([x[1] for x in batch]),
                                 dtype=torch.int64, device=self.device)
            rew_b = torch.tensor(np.array([x[2] for x in batch]),
                                 dtype=torch.float32, device=self.device)
            obs_nb = torch.tensor(np.array([x[3] for x in batch]),
                                  dtype=torch.float32, device=self.device)
            with torch.no_grad():
                q_next = self.nets[k](obs_nb).max(1)[0]
                y = rew_b + self.gamma * q_next
            q_cur = self.nets[k](obs_b).gather(1, act_b.unsqueeze(1)).squeeze(1)
            loss = F.mse_loss(q_cur, y)
            self.optims[k].zero_grad()
            loss.backward()
            self.optims[k].step()
            total_loss += loss.item()
        return total_loss / max(self.N, 1)


# ===================================================================
# 7. 通用训练 & 评估
# ===================================================================
def build_env(cfg: Dict[str, Any], seed: int = 0) -> SpectrumBeamEnv:
    """根据配置字典创建 SpectrumBeamEnv。"""
    con = cfg.get("constellation", {})
    gam = cfg.get("game", {})
    grid = con.get("grid", "3x3")
    N = con.get("N", 9)
    C = con.get("C", 8)
    M = con.get("M", 4)
    beta = gam.get("beta", 0.3)
    rho = gam.get("rho_phi", 0.1)
    return SpectrumBeamEnv(C=C, M=M, N=N, beta=beta, lam=rho,
                           seed=seed, grid=grid)


def train(
    env: SpectrumBeamEnv,
    agent,
    epochs: int = 500,
    batch_size: int = 32,
    target_sync: int = 200,
    eps_start: float = 1.0,
    eps_min: float = 0.05,
    eps_decay: int = 20000,
    lambda_warmup: int = 20000,
    log_interval: int = 50,
    agent_type: str = "ga_fdqn",
    greedy_sa_actions: Optional[np.ndarray] = None,
    dcasla_agent: Optional[DCASLAAgent] = None,
    beam_only_agent: Optional[BeamOnlyDQN] = None,
) -> Dict[str, Any]:
    """通用训练循环。

    返回 dict:
        history: list of {slot, mean_sat, ...}
        cum_satisfaction: float
        conv_iters: int or None
        final_satisfaction: float
    """
    obs_dict = env.reset()
    N = env.N
    adj = build_adjacency_from_env(env)

    history = []
    global_step = 0

    for epoch in range(epochs):
        # ---- epsilon ----
        eps = max(eps_min, eps_start * (1.0 - global_step / max(eps_decay, 1)))

        # ---- lambda (GA-FDQN curriculum) ----
        lam_val = min(1.0, global_step / max(lambda_warmup, 1))

        # ---- 选择联合动作 ----
        obs_all = np.array([obs_dict[k] for k in range(N)])

        if agent_type == "ga_fdqn":
            agent.set_epsilon(eps)
            agent.set_lambda(lam_val)
            actions = agent.select_actions(obs_all, adj, eps)
        elif agent_type == "vanilla_dqn":
            actions = agent.select_actions(obs_all, eps)
        elif agent_type == "dcasla":
            actions = dcasla_agent.select_actions(env, global_step)
        elif agent_type == "greedy_sa":
            actions = greedy_sa_actions
        elif agent_type == "beam_only":
            actions = beam_only_agent.select_actions(obs_all, eps)
        else:
            raise ValueError(f"Unknown agent_type: {agent_type}")

        # ---- 环境步进 ----
        actions_dict = {k: int(actions[k]) for k in range(N)}
        obs_next_dict, rewards_dict, done, info = env.step(actions_dict)

        obs_next_all = np.array([obs_next_dict[k] for k in range(N)])
        rewards_all = np.array([rewards_dict[k] for k in range(N)])

        # ---- 存储经验 ----
        if agent_type == "ga_fdqn":
            agent.replay.push(obs_all, adj, actions, rewards_all, obs_next_all)
        elif agent_type == "vanilla_dqn":
            for k in range(N):
                agent.store(k, obs_all, adj, actions, rewards_all, obs_next_all)
        elif agent_type == "beam_only":
            for k in range(N):
                beam_only_agent.store(k, obs_all[k], int(actions[k]),
                                      rewards_all[k], obs_next_all[k])

        # ---- 训练步 ----
        if agent_type in ("ga_fdqn", "vanilla_dqn", "beam_only"):
            if global_step % 4 == 0:  # 每 4 步训练一次
                if agent_type == "ga_fdqn":
                    agent.train_step_fn(batch_size)
                elif agent_type == "vanilla_dqn":
                    agent.train_step_fn()
                elif agent_type == "beam_only":
                    beam_only_agent.train_step_fn(batch_size)

        # ---- 目标网络同步 ----
        if global_step > 0 and global_step % target_sync == 0:
            if agent_type == "ga_fdqn":
                agent.sync_target()
            elif agent_type == "vanilla_dqn":
                agent.sync_target()

        # ---- 记录 ----
        mean_sat = info["mean_satisfaction"]
        history.append({
            "slot": global_step,
            "mean_satisfaction": mean_sat,
            "per_sat": info["satisfaction"].tolist(),
            "epsilon": eps,
        })

        if global_step % log_interval == 0:
            print(f"  [{agent_type}] step {global_step:4d}  "
                  f"Ū={mean_sat:.4f}  ε={eps:.3f}")

        global_step += 1
        obs_dict = obs_next_dict

    # ---- 汇总指标 ----
    sat_series = [h["mean_satisfaction"] for h in history]
    cum_sat = sum(sat_series)
    final_sat = np.mean(sat_series[-min(100, len(sat_series)):])

    # 收敛迭代数：滑动窗口首次超过 0.95 * final_sat
    conv_iters = _compute_convergence(sat_series, ratio=0.95, window=50)

    return {
        "history": history,
        "cum_satisfaction": cum_sat,
        "conv_iters": conv_iters,
        "final_satisfaction": float(final_sat),
        "sat_series": sat_series,
    }


def evaluate(
    env: SpectrumBeamEnv,
    agent,
    epochs: int = 100,
    agent_type: str = "ga_fdqn",
) -> Dict[str, Any]:
    """纯贪心评估（ε=0），返回与 train() 相同的 dict 格式。"""
    obs_dict = env.reset()
    N = env.N
    adj = build_adjacency_from_env(env)
    history = []

    for t in range(epochs):
        obs_all = np.array([obs_dict[k] for k in range(N)])
        if agent_type == "ga_fdqn":
            actions = agent.select_actions(obs_all, adj, epsilon=0.0)
        elif agent_type == "vanilla_dqn":
            actions = agent.select_actions(obs_all, epsilon=0.0)
        else:
            actions = agent.select_actions(obs_all, epsilon=0.0)

        actions_dict = {k: int(actions[k]) for k in range(N)}
        obs_next_dict, rewards_dict, done, info = env.step(actions_dict)
        history.append({
            "slot": t,
            "mean_satisfaction": info["mean_satisfaction"],
        })
        obs_dict = obs_next_dict

    sat_series = [h["mean_satisfaction"] for h in history]
    return {
        "history": history,
        "cum_satisfaction": sum(sat_series),
        "final_satisfaction": float(np.mean(sat_series[-50:])),
        "sat_series": sat_series,
    }


# ===================================================================
# 8. 指标计算
# ===================================================================
def _compute_convergence(series: List[float], ratio: float = 0.95,
                         window: int = 50) -> Optional[int]:
    """滑动窗口均值首次超过 ratio * final_mean 的索引。"""
    if len(series) < window:
        return None
    final_mean = np.mean(series[-window:])
    threshold = ratio * final_mean
    for i in range(window, len(series)):
        w_mean = np.mean(series[i - window: i])
        if w_mean >= threshold:
            return i
    return None


def compute_comm_overhead(env: SpectrumBeamEnv) -> Dict[str, float]:
    """计算各基线的每时隙每卫星通信开销（KB）。"""
    deg = env._neighbor_mask.sum(axis=1).mean()
    ga_fdqn_kb = deg * 264 / 1024        # 64-d float32 + 2-int × d_k
    dcasla_kb = deg * 4 / 1024           # one-hot action (1 int)
    return {
        "ga_fdqn_kb_per_sat": float(ga_fdqn_kb),
        "dcasla_kb_per_sat": float(dcasla_kb),
        "vanilla_dqn_kb": 0.0,
        "beam_only_kb": 0.0,
    }


def compute_gap_to_optimal(
    alg_sat: float, optimal_sat: float
) -> float:
    """(U_opt - U_alg) / U_opt × 100%"""
    if optimal_sat < 1e-9:
        return 0.0
    return (optimal_sat - alg_sat) / optimal_sat * 100.0


# ===================================================================
# 9. 实验调度
# ===================================================================
def _make_ga_agent(env: SpectrumBeamEnv, cfg: Dict[str, Any],
                   device: torch.device,
                   use_gat: bool = True,
                   use_decomposition: bool = True) -> MultiAgentGA:
    """根据 config 创建 MultiAgentGA。"""
    net_cfg = cfg.get("network", {})
    ga_cfg = GA_FDQN_Config(
        obs_dim=env.obs_dim,
        C=env.C, M=env.M,
        d_hidden_enc=net_cfg.get("d_hidden_enc", 128),
        d_node=net_cfg.get("d_node", 64),
        n_gat_layers=net_cfg.get("n_gat_layers", 2),
        gat_heads=net_cfg.get("gat_heads", 4),
        rank_r=net_cfg.get("rank_r", 4),
        replay_capacity=net_cfg.get("replay_capacity", 100_000),
        batch_size=net_cfg.get("batch_size", 32),
        gamma=net_cfg.get("gamma", 0.95),
        lr=net_cfg.get("lr", 1e-3),
        tau=net_cfg.get("tau", 0.005),
    )
    return MultiAgentGA(env.N, ga_cfg, device,
                        use_gat=use_gat,
                        use_decomposition=use_decomposition)


def _make_vanilla_agent(env: SpectrumBeamEnv, cfg: Dict[str, Any],
                        device: torch.device) -> VanillaDQNAgent:
    net_cfg = cfg.get("network", {})
    return VanillaDQNAgent(
        N=env.N, obs_dim=env.obs_dim,
        C=env.C, M=env.M,
        lr=net_cfg.get("lr", 1e-3),
        gamma=net_cfg.get("gamma", 0.95),
        replay_cap=net_cfg.get("replay_capacity", 100_000),
        batch_size=net_cfg.get("batch_size", 32),
        device=device,
    )


def run_experiment(exp_id: str, cfg: Dict[str, Any],
                   seed: int = 0, override: Optional[Dict] = None) -> Dict[str, Any]:
    """按实验编号执行实验并返回结果字典。

    Parameters
    ----------
    exp_id : str   E1–E12
    cfg : dict     从 config.yaml 读入的配置
    seed : int
    override : dict  可选的键值覆盖（beta / epochs 等）
    """
    set_global_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    exp_cfg = copy.deepcopy(cfg)
    if override:
        for section, vals in override.items():
            if section in exp_cfg:
                exp_cfg[section].update(vals)

    con = exp_cfg["constellation"]
    net = exp_cfg["network"]
    gam = exp_cfg["game"]
    ex = exp_cfg["experiment"]

    epochs = ex.get("epochs", 500)
    batch_size = net.get("batch_size", 32)
    target_sync = net.get("target_sync_steps", 200)
    eps_start = net.get("eps_start", 1.0)
    eps_min = net.get("eps_min", 0.05)
    eps_decay = net.get("eps_decay_steps", 20000)
    lambda_warmup = net.get("lambda_warmup_steps", 20000)

    result: Dict[str, Any] = {"exp_id": exp_id, "seed": seed,
                               "grid": con.get("grid", "3x3")}

    # ---- E6 / E7：β 扫描 ----
    if exp_id in ("E6", "E7"):
        grid = "3x3" if exp_id == "E6" else "5x5"
        sweep = ex.get("beta_sweep", {})
        betas = np.arange(sweep.get("start", 0.0),
                          sweep.get("end", 1.5) + 1e-9,
                          sweep.get("step", 0.1))
        beta_results = []
        for beta_val in betas:
            beta_val = round(float(beta_val), 2)
            env = build_env(exp_cfg, seed=seed)
            env.beta = beta_val
            agent = _make_ga_agent(env, exp_cfg, device)
            res = train(env, agent, epochs=epochs, batch_size=batch_size,
                        target_sync=target_sync, eps_start=eps_start,
                        eps_min=eps_min, eps_decay=eps_decay,
                        lambda_warmup=lambda_warmup, agent_type="ga_fdqn")
            beta_results.append({
                "beta": beta_val,
                "final_sat": res["final_satisfaction"],
                "cum_sat": res["cum_satisfaction"],
            })
            print(f"  β={beta_val:.2f}  final_Ū={res['final_satisfaction']:.4f}")
        result["beta_sweep"] = beta_results
        return result

    # ---- 通用：构建环境和智能体 ----
    env = build_env(exp_cfg, seed=seed)

    # GA-FDQN（主角）
    ga_agent = _make_ga_agent(env, exp_cfg, device)

    # Vanilla DQN
    vdqn_agent = _make_vanilla_agent(env, exp_cfg, device)

    # DCASLA
    dcasla = DCASLAAgent(env.N, env.C, env.M)

    # Beam-only DQN
    beam_agent = BeamOnlyDQN(env.N, env.obs_dim, env.M, device=device)

    # Greedy-SA 参照
    sa_solver = GreedySA(env, sa_iter=ex.get("sa_iter", 1000))

    # ---- 根据实验编号决定训练哪些基线 ----
    results_dict: Dict[str, Any] = {}

    # --- GA-FDQN ---
    ga_env = build_env(exp_cfg, seed=seed)
    ga_agent2 = _make_ga_agent(ga_env, exp_cfg, device)

    # E8：无 GAT
    if exp_id == "E8":
        ga_env2 = build_env(exp_cfg, seed=seed)
        ga_no_gat = _make_ga_agent(ga_env2, exp_cfg, device, use_gat=False)
        res_no_gat = train(ga_env2, ga_no_gat, epochs=epochs,
                           batch_size=batch_size, target_sync=target_sync,
                           agent_type="ga_fdqn")
        results_dict["ga_fdqn_no_gat"] = {
            "cum_sat": res_no_gat["cum_satisfaction"],
            "final_sat": res_no_gat["final_satisfaction"],
            "conv_iters": res_no_gat["conv_iters"],
            "sat_series": res_no_gat["sat_series"],
        }

    # E9：无 Q 分解
    if exp_id == "E9":
        ga_env3 = build_env(exp_cfg, seed=seed)
        ga_no_decomp = _make_ga_agent(ga_env3, exp_cfg, device, use_decomposition=False)
        res_no_dec = train(ga_env3, ga_no_decomp, epochs=epochs,
                           batch_size=batch_size, target_sync=target_sync,
                           agent_type="ga_fdqn")
        results_dict["ga_fdqn_no_decomp"] = {
            "cum_sat": res_no_dec["cum_satisfaction"],
            "final_sat": res_no_dec["final_satisfaction"],
            "conv_iters": res_no_dec["conv_iters"],
            "sat_series": res_no_dec["sat_series"],
        }

    # E10：无势函数奖励塑形
    if exp_id == "E10":
        ga_env4 = build_env(exp_cfg, seed=seed)
        ga_env4.lam = 0.0  # 关闭势函数塑形
        res_no_phi = train(ga_env4, ga_agent2, epochs=epochs,
                           batch_size=batch_size, target_sync=target_sync,
                           agent_type="ga_fdqn")
        results_dict["ga_fdqn_no_phi"] = {
            "cum_sat": res_no_phi["cum_satisfaction"],
            "final_sat": res_no_phi["final_satisfaction"],
            "conv_iters": res_no_phi["conv_iters"],
        }

    # E11：纯频谱（M=1，beam-only 的对照）
    if exp_id == "E11":
        ga_env5 = build_env(exp_cfg, seed=seed)
        ga_env5.M = 1
        ga_env5.A_size = ga_env5.C * 1
        res_spec = train(ga_env5, ga_agent2, epochs=epochs,
                         batch_size=batch_size, target_sync=target_sync,
                         agent_type="ga_fdqn")
        results_dict["ga_fdqn_spectrum_only"] = {
            "cum_sat": res_spec["cum_satisfaction"],
            "final_sat": res_spec["final_satisfaction"],
        }

    # --- 主训练 ---
    # GA-FDQN
    res_ga = train(ga_env, ga_agent2, epochs=epochs, batch_size=batch_size,
                   target_sync=target_sync, eps_start=eps_start,
                   eps_min=eps_min, eps_decay=eps_decay,
                   lambda_warmup=lambda_warmup, agent_type="ga_fdqn")
    results_dict["ga_fdqn"] = {
        "cum_sat": res_ga["cum_satisfaction"],
        "final_sat": res_ga["final_satisfaction"],
        "conv_iters": res_ga["conv_iters"],
        "sat_series": res_ga["sat_series"],
    }

    # Vanilla DQN
    vdqn_env = build_env(exp_cfg, seed=seed)
    vdqn_agent2 = _make_vanilla_agent(vdqn_env, exp_cfg, device)
    res_vdqn = train(vdqn_env, vdqn_agent2, epochs=epochs,
                     batch_size=batch_size, target_sync=target_sync,
                     agent_type="vanilla_dqn")
    results_dict["vanilla_dqn"] = {
        "cum_sat": res_vdqn["cum_satisfaction"],
        "final_sat": res_vdqn["final_satisfaction"],
        "conv_iters": res_vdqn["conv_iters"],
        "sat_series": res_vdqn["sat_series"],
    }

    # DCASLA
    dcasla_env = build_env(exp_cfg, seed=seed)
    dcasla2 = DCASLAAgent(dcasla_env.N, dcasla_env.C, dcasla_env.M)
    res_dc = train(dcasla_env, None, epochs=epochs, agent_type="dcasla",
                   dcasla_agent=dcasla2)
    results_dict["dcasla"] = {
        "cum_sat": res_dc["cum_satisfaction"],
        "final_sat": res_dc["final_satisfaction"],
        "conv_iters": res_dc["conv_iters"],
        "sat_series": res_dc["sat_series"],
    }

    # Greedy-SA 参照
    sa_env = build_env(exp_cfg, seed=seed)
    sa_solver2 = GreedySA(sa_env, sa_iter=ex.get("sa_iter", 1000))
    sa_actions = sa_solver2.solve()
    res_sa = train(sa_env, None, epochs=epochs, agent_type="greedy_sa",
                   greedy_sa_actions=sa_actions)
    results_dict["greedy_sa"] = {
        "cum_sat": res_sa["cum_satisfaction"],
        "final_sat": res_sa["final_satisfaction"],
        "sat_series": res_sa["sat_series"],
    }

    # Beam-only
    beam_env = build_env(exp_cfg, seed=seed)
    beam_agent2 = BeamOnlyDQN(beam_env.N, beam_env.obs_dim, beam_env.M,
                              device=device)
    res_beam = train(beam_env, None, epochs=epochs, agent_type="beam_only",
                     beam_only_agent=beam_agent2)
    results_dict["beam_only"] = {
        "cum_sat": res_beam["cum_satisfaction"],
        "final_sat": res_beam["final_satisfaction"],
        "conv_iters": res_beam["conv_iters"],
        "sat_series": res_beam["sat_series"],
    }

    # ---- 通信开销 ----
    results_dict["comm_overhead"] = compute_comm_overhead(env)

    # ---- 与最优差距 %（E4）----
    if exp_id == "E4":
        opt_sat = results_dict["greedy_sa"]["final_sat"]
        for name in ["ga_fdqn", "vanilla_dqn", "dcasla", "beam_only"]:
            gap = compute_gap_to_optimal(results_dict[name]["final_sat"], opt_sat)
            results_dict[name]["gap_to_optimal_pct"] = gap

    result["methods"] = results_dict
    return result


# ===================================================================
# 10. E12 多种子
# ===================================================================
def run_multi_seed(exp_id: str, cfg: Dict[str, Any],
                   seeds: List[int]) -> Dict[str, Any]:
    """E12：多种子运行，返回均值 ± 标准差。"""
    all_results = []
    for s in seeds:
        print(f"\n  === seed {s} ===")
        res = run_experiment(exp_id, cfg, seed=s)
        all_results.append(res)

    # 汇总
    summary: Dict[str, Any] = {"exp_id": exp_id, "seeds": seeds}
    method_names = ["ga_fdqn", "vanilla_dqn", "dcasla", "beam_only", "greedy_sa"]
    for mname in method_names:
        vals = [r["methods"][mname]["final_sat"] for r in all_results if mname in r.get("methods", {})]
        if vals:
            summary[mname] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals)),
                "values": vals,
            }
    return summary


# ===================================================================
# 11. 结果保存
# ===================================================================
def save_results(result: Dict[str, Any], exp_id: str,
                 output_dir: str = "stage_outputs") -> None:
    """保存实验结果为 JSON + CSV。"""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # JSON
    json_path = out / f"{exp_id}_results.json"
    # 清理不可序列化的对象
    clean = _sanitize_for_json(result)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(clean, f, indent=2, ensure_ascii=False)
    print(f"  结果已保存: {json_path}")

    # CSV: sat_series per method
    csv_path = out / f"{exp_id}_convergence.csv"
    methods = result.get("methods", {})
    if methods:
        # 取最短序列长度
        series_dict = {}
        for mname, mdata in methods.items():
            if isinstance(mdata, dict) and "sat_series" in mdata:
                series_dict[mname] = mdata["sat_series"]
        if series_dict:
            max_len = max(len(s) for s in series_dict.values())
            with open(csv_path, "w", encoding="utf-8") as f:
                header = ["step"] + list(series_dict.keys())
                f.write(",".join(header) + "\n")
                for i in range(max_len):
                    row = [str(i)]
                    for mname in series_dict:
                        s = series_dict[mname]
                        row.append(f"{s[i]:.6f}" if i < len(s) else "")
                    f.write(",".join(row) + "\n")
            print(f"  收敛曲线已保存: {csv_path}")


def _sanitize_for_json(obj):
    """递归清理不可 JSON 序列化的对象。"""
    if isinstance(obj, dict):
        return {k: _sanitize_for_json(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [_sanitize_for_json(v) for v in obj]
    elif isinstance(obj, (np.integer,)):
        return int(obj)
    elif isinstance(obj, (np.floating,)):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, (float, int, str, bool, type(None))):
        if math.isnan(obj) if isinstance(obj, float) else False:
            return None
        return obj
    else:
        return str(obj)


# ===================================================================
# 12. 生成 stage5_results.md 汇总
# ===================================================================
def write_summary_md(all_results: List[Dict], output_dir: str) -> None:
    """写 stage_outputs/stage5_results.md 汇总表。"""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    md_path = out / "stage5_results.md"

    lines = ["# Stage 5 实验结果汇总\n"]
    lines.append(f"| 实验 | 方法 | 累积满意度 | 最终满意度 | 收敛步数 |")
    lines.append(f"|------|------|-----------|-----------|---------|")

    for res in all_results:
        exp_id = res.get("exp_id", "?")
        methods = res.get("methods", {})
        for mname in ["ga_fdqn", "vanilla_dqn", "dcasla", "beam_only", "greedy_sa"]:
            if mname in methods:
                m = methods[mname]
                cum = m.get("cum_sat", 0)
                final = m.get("final_sat", 0)
                conv = m.get("conv_iters", "-")
                if conv is None:
                    conv = "-"
                lines.append(
                    f"| {exp_id} | {mname} | {cum:.2f} | {final:.4f} | {conv} |"
                )

    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"  汇总已写入: {md_path}")


# ===================================================================
# 13. main 入口
# ===================================================================
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="GA-FDQN 训练与评估主脚本")
    p.add_argument("--seed", type=int, default=0, help="随机种子")
    p.add_argument("--config", type=str, default="config.yaml",
                   help="配置文件路径")
    p.add_argument("--exp", type=str, default="E1",
                   help="实验编号 E1–E12")
    p.add_argument("--epochs", type=int, default=None,
                   help="训练迭代数（覆盖 config）")
    p.add_argument("--beta", type=float, default=None,
                   help="利他系数 β（覆盖 config）")
    p.add_argument("--C", type=int, default=None, help="信道数")
    p.add_argument("--M", type=int, default=None, help="波束数")
    p.add_argument("--N", type=int, default=None, help="卫星数")
    p.add_argument("--grid", type=str, default=None, help="星座规模 3x3 / 5x5")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    # ---- 加载配置 ----
    cfg_path = args.config
    if not os.path.isabs(cfg_path):
        cfg_path = os.path.join(_CODE_DIR, cfg_path)
    cfg = load_config(cfg_path)

    # ---- CLI 覆盖 ----
    override: Dict[str, Dict] = {}
    if args.epochs is not None:
        override.setdefault("experiment", {})["epochs"] = args.epochs
    if args.beta is not None:
        override.setdefault("game", {})["beta"] = args.beta
    if args.C is not None:
        override.setdefault("constellation", {})["C"] = args.C
    if args.M is not None:
        override.setdefault("constellation", {})["M"] = args.M
    if args.N is not None:
        override.setdefault("constellation", {})["N"] = args.N
    if args.grid is not None:
        override.setdefault("constellation", {})["grid"] = args.grid
        cfg.setdefault("constellation", {})["grid"] = args.grid

    # ---- 根据 grid 自动调整 N, C ----
    con = cfg.get("constellation", {})
    grid = con.get("grid", "3x3")
    if grid == "5x5":
        if args.N is None:
            con["N"] = 25
        if args.C is None:
            con["C"] = 16
    else:
        if args.N is None:
            con["N"] = 9
        if args.C is None:
            con["C"] = 8
    cfg["constellation"] = con

    print(f"=" * 60)
    print(f"  实验 {args.exp}  |  seed={args.seed}  |  grid={grid}")
    print(f"  N={con.get('N')}, C={con.get('C')}, M={con.get('M')}")
    print(f"=" * 60)

    # ---- 运行实验 ----
    if args.exp == "E12":
        seeds = cfg.get("experiment", {}).get("seeds", [0, 1, 2, 3, 4])
        result = run_multi_seed("E1", cfg, seeds)
        save_results(result, "E12", cfg["paths"]["output_dir"])
    else:
        result = run_experiment(args.exp, cfg, seed=args.seed, override=override)
        save_results(result, args.exp, cfg["paths"]["output_dir"])

    print(f"\n[run.py] 实验 {args.exp} 完成。")


if __name__ == "__main__":
    main()
