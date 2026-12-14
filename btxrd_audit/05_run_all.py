"""Run every training job, skipping the ones already finished (safe to restart).

    python 05_run_all.py                       # main grid: ResNet18, both tasks, three regimes, 5 folds = 30 runs
    python 05_run_all.py --archs resnet18 densenet121
    python 05_run_all.py --regimes c1 --tasks tumor     # just one block
"""
import argparse
import subprocess
import sys
import config as C

ap = argparse.ArgumentParser()
ap.add_argument("--tasks", nargs="*", default=["tumor", "malig"])
ap.add_argument("--regimes", nargs="*", default=["c1", "grouped", "random"])
ap.add_argument("--archs", nargs="*", default=["resnet18"])
ap.add_argument("--epochs", type=int, default=20)
ap.add_argument("--mc", type=int, default=30)
ap.add_argument("--extra", nargs=argparse.REMAINDER, default=[])
a = ap.parse_args()

jobs = [(t, r, ar, f) for ar in a.archs for r in a.regimes for t in a.tasks for f in range(C.N_FOLDS)]
for i, (t, r, ar, f) in enumerate(jobs, 1):
    print(f"\n=== job {i}/{len(jobs)}: {t} {r} {ar} fold {f}", flush=True)
    cmd = [sys.executable, "04_train.py", "--task", t, "--regime", r, "--arch", ar, "--fold", str(f),
           "--epochs", str(a.epochs), "--mc", str(a.mc)] + a.extra
    if subprocess.call(cmd) != 0:
        sys.exit(f"Job failed: {' '.join(cmd)}")
print("\nAll jobs done.")
