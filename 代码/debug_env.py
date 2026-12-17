"""Debug env reward chain."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from env import SpectrumBeamEnv

env = SpectrumBeamEnv(C=8, M=4, beta=0.3, seed=0)
print("env attrs:", [a for a in dir(env) if not a.startswith('_')])
print("env vars:", {k: v for k, v in vars(env).items() if not callable(v) and not isinstance(v, (dict, list, np.ndarray))})

obs = env.reset()
print(f"\nobs type: {type(obs).__name__}")
if isinstance(obs, dict):
    print(f"obs keys: {list(obs.keys())[:5]}")
    k0 = list(obs.keys())[0]
    print(f"obs[{k0}]: shape={getattr(obs[k0],'shape',len(obs[k0]))}")
elif isinstance(obs, np.ndarray):
    print(f"obs shape: {obs.shape}")
elif isinstance(obs, (list, tuple)):
    print(f"obs len: {len(obs)}, first: {type(obs[0]).__name__}")

# try step
n = getattr(env, 'n_agents', None) or getattr(env, 'n_sats', None) or getattr(env, 'N', None)
if n is None:
    # guess from obs
    if isinstance(obs, dict):
        n = len(obs)
    elif isinstance(obs, (list, tuple, np.ndarray)):
        n = len(obs)
    else:
        n = 1
print(f"\nn (guessed): {n}")

actions = []
for i in range(n):
    if hasattr(env, 'sample_action'):
        actions.append(env.sample_action())
    else:
        actions.append((0, 0))
print(f"actions (first 3): {actions[:3]}")

result = env.step(actions)
print(f"\nstep result type: {type(result).__name__}, len: {len(result) if hasattr(result,'__len__') else 'n/a'}")
if isinstance(result, tuple):
    for i, r in enumerate(result):
        print(f"  result[{i}]: type={type(r).__name__}, val={str(r)[:100]}")
    rewards = result[1]
    if isinstance(rewards, dict):
        print(f"  rewards keys: {list(rewards.keys())[:5]}")
        print(f"  rewards values: {list(rewards.values())[:5]}")
    elif hasattr(rewards, 'shape'):
        print(f"  rewards shape: {rewards.shape}, min={rewards.min()}, max={rewards.max()}, mean={rewards.mean()}")
    else:
        print(f"  rewards: {rewards[:5] if hasattr(rewards,'__getitem__') else rewards}")
