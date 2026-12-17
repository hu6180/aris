"""Deep debug: trace reward chain inside env.step."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from env import SpectrumBeamEnv, _sigmoid, _R_REQ, _ETA

env = SpectrumBeamEnv(C=8, M=4, beta=0.3, seed=0)
obs = env.reset()
N = env.N
print(f"N={N}, C={env.C}, M={env.M}, n_users={env.n_users}")
print(f"constellation: T={env.constellation.T if hasattr(env.constellation,'T') else '?'}, "
      f"alt={env.constellation.altitude if hasattr(env.constellation,'altitude') else '?'}")
print(f"_R_REQ={_R_REQ}, _ETA={_ETA}")

# step with all action (0,0)
actions = {k: (0, 0) for k in range(N)}
result = env.step(actions)
rewards = result[1] if isinstance(result, tuple) else result

print(f"\n--- After step ---")
print(f"sinr_db: {env.sinr_db}")
print(f"throughput: {env.throughput}")
print(f"satisfaction: {env.satisfaction}")
print(f"rewards: {rewards}")

# manual sigmoid check
if hasattr(env, 'throughput') and env.throughput is not None:
    t = np.array(env.throughput) if not isinstance(env.throughput, np.ndarray) else env.throughput
    print(f"\nthroughput stats: min={t.min():.2f}, max={t.max():.2f}, mean={t.mean():.2f}")
    print(f"_R_REQ = {_R_REQ}")
    sig = _sigmoid(t, _ETA, _R_REQ)
    print(f"sigmoid(throughput): min={sig.min():.6f}, max={sig.max():.6f}, mean={sig.mean():.6f}")
    print(f"  -> if throughput << R_REQ, sigmoid ≈ 0")
