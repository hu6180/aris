"""Run all E1-E12 experiments at full 500 epochs (local, no LLM)."""
import subprocess, sys, os
os.chdir(os.path.dirname(os.path.abspath(__file__)))
exps = ["E1","E2","E3","E4","E5","E6","E7","E8","E9","E10","E11","E12"]
for e in exps:
    print(f"\n{'='*60}\n=== RUNNING {e} (500 epochs) ===\n{'='*60}", flush=True)
    r = subprocess.run([sys.executable, "run.py", "--exp", e, "--seed", "0", "--epochs", "500"])
    print(f"=== {e} exit code {r.returncode} ===", flush=True)
print("\n=== ALL EXPERIMENTS DONE ===", flush=True)
