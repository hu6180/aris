"""Verify numpy modules with correct API signatures."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

print("=== 1. constellation ===")
from constellation import generate_walker_delta, compute_visibility, GroundUser
import numpy as np
const = generate_walker_delta(T=3, P=3, F=0, altitude_km=550.0, inclination_deg=53.0)
print(f"  satellites: {len(const.satellites)}")
users = [GroundUser(user_id=0, latitude=30.0, longitude=116.0)]
vis, times, windows = compute_visibility(const, users, t_start=0.0, t_end=10800.0, dt=60.0, elevation_mask_deg=10.0)
print(f"  visibility shape: {vis.shape}, windows: {len(windows)} entries")
print("  OK")

print("=== 2. interference_graph ===")
from interference_graph import InterferenceGraph, build_graph
# build_graph takes (constellation, users, t, actions_ndarray, ...)
# actions is np.ndarray of shape (N_sats,) with channel index per satellite
n_sats = len(const.satellites)
actions = np.zeros(n_sats, dtype=np.int32)
ig = build_graph(const, users, t=0.0, actions=actions,
                 elevation_mask_deg=10.0, interference_range_km=5000.0)
print(f"  nodes: {len(ig.node_labels)}, edges: {len(ig.edges)}")
if ig.node_labels:
    k0 = 0
    print(f"  neighbors of {k0}: {ig.get_neighbors(k0)}")
print("  OK")

print("=== 3. env ===")
from env import SpectrumBeamEnv
env = SpectrumBeamEnv(C=8, M=4, N=9, beta=0.3, lam=0.1, seed=0)
obs_dict = env.reset()
n = env.N
print(f"  agents: {n}, obs type: {type(obs_dict).__name__}")
# step takes Dict[int, int]: {agent_id: flat_action}
actions = {k: env.action_space_sample() for k in range(n)}
result = env.step(actions)
print(f"  step result type: {type(result).__name__}, len: {len(result)}")
obs_next, rewards, done, info = result
print(f"  reward keys: {sorted(rewards.keys())}, mean_sat={info['mean_satisfaction']:.4f}")
print("  OK")

print("=== 4. mini rollout (50 steps, random actions) ===")
env = SpectrumBeamEnv(C=8, M=4, N=9, beta=0.3, lam=0.1, seed=0)
obs_dict = env.reset()
n = env.N
cum = 0.0
for t in range(50):
    actions = {k: env.action_space_sample() for k in range(n)}
    obs_next, rewards, done, info = env.step(actions)
    mean_rew = sum(rewards.values()) / max(len(rewards), 1)
    cum += mean_rew
    obs_dict = obs_next
print(f"  50-step cumulative mean reward = {cum:.4f}")
print(f"  final mean_satisfaction = {info['mean_satisfaction']:.4f}")
print("  OK")

print("\n=== ALL NUMPY MODULES PASSED ===")
