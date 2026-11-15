"""Same experiment as src/experiment.py, but worlds run in parallel processes."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
import pandas as pd
from joblib import Parallel, delayed
from src.experiment import SEEDS, HORIZONS, run_world, diebold_mariano

def main_job(seed):
    rows, losses, _, _ = run_world(seed)
    dm = []
    for h in HORIZONS:
        for base in ["G", "G+H"]:
            s, p = diebold_mariano(losses[(h, "PAF")], losses[(h, base)], h)
            dm.append(dict(seed=seed, h=h, vs=base, dm_stat=s, p_value=p))
    return rows, dm

def rob_job(seed, dr):
    rows, _, _, _ = run_world(seed, drop_rate=dr, horizons=[3], models=["G+H", "PAF"])
    return rows

if __name__ == "__main__":
    n = max(2, (os.cpu_count() or 8) // 2)
    jobs = [delayed(main_job)(s) for s in SEEDS]
    jobs += [delayed(rob_job)(s, dr) for dr in [0.0, 0.15, 0.30, 0.45, 0.60] for s in SEEDS]
    out = Parallel(n_jobs=n, verbose=5)(jobs)
    main = out[:len(SEEDS)]
    rob = [r for o in out[len(SEEDS):] for r in o]
    pd.DataFrame([r for m in main for r in m[0]]).to_csv("results/main_runs.csv", index=False)
    pd.DataFrame([r for m in main for r in m[1]]).to_csv("results/dm_tests.csv", index=False)
    pd.DataFrame(rob).to_csv("results/robustness.csv", index=False)
    res = pd.read_csv("results/main_runs.csv")
    print(res.groupby(["h", "model"])[["MAPE", "MAPE_event", "spike_F1"]].mean().round(2).to_string())
