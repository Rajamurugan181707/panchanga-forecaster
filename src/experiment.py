"""Main experiment: does knowing the panchanga improve perishable price forecasts?

Models (all HistGradientBoosting on the log return to the target date):
  SN    seasonal naive: price one week before the target
  G     lags + Gregorian calendar
  G+H   + Tamil Nadu public-holiday list (Prophet-style baseline)
  PAF   + panchanga + muhurtham block  (ours: Panchanga-Aware Forecaster)
Ablations of PAF drop one block at a time.
Repeated over several simulated markets (seeds) and horizons 1, 3, 7 days.
Train: targets 2015-2022, test: targets 2024-2025 (2023 is a gap/validation year).
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor

from src.features import BLOCKS, build_supervised
from src.simulate import simulate

TRAIN_END, TEST_START, TEST_END = "2022-12-31", "2024-01-01", "2025-12-31"
SEEDS = [0, 1, 2, 3, 4]
HORIZONS = [1, 3, 7]


def feature_sets(cols, lag_cols):
    g = BLOCKS["gregorian"](cols)
    hol = BLOCKS["holiday"](cols)
    pan = BLOCKS["panchanga"](cols)
    mu = BLOCKS["muhurtham"](cols)
    return {
        "G": lag_cols + g,
        "G+H": lag_cols + g + hol,
        "PAF": lag_cols + g + hol + pan + mu,
        "PAF - muhurtham": lag_cols + g + hol + pan,
        "PAF - lunar/tithi": lag_cols + g + hol + mu
        + [c for c in pan if c in ("p_solar_month", "p_aadi_friday")],
        "PAF - holiday list": lag_cols + g + pan + mu,
        "Muhurtham only (G+M)": lag_cols + g + mu,
    }


def fit_predict(train, test, cols, seed):
    model = HistGradientBoostingRegressor(
        max_iter=600, learning_rate=0.04, max_leaf_nodes=31, min_samples_leaf=8,
        l2_regularization=1.0, random_state=seed)
    model.fit(train[cols], train["y"])
    return model, model.predict(test[cols])


def metrics(actual_lp, pred_lp, origin_lp, event):
    a, p = np.exp(actual_lp), np.exp(pred_lp)
    ape = np.abs(p - a) / a
    ratio_a = np.exp(actual_lp - origin_lp)
    ratio_p = np.exp(pred_lp - origin_lp)
    spike = ratio_a > 1.25
    called = ratio_p > 1.125
    tp = (spike & called).sum()
    rec = tp / max(1, spike.sum())
    prec = tp / max(1, called.sum())
    return {
        "MAPE": 100 * ape.mean(),
        "RMSE": float(np.sqrt(np.mean((p - a) ** 2))),
        "MAPE_event": 100 * ape[event].mean(),
        "MAPE_normal": 100 * ape[~event].mean(),
        "spike_recall": 100 * rec,
        "spike_precision": 100 * prec,
        "spike_F1": 100 * (2 * prec * rec / max(1e-9, prec + rec)),
    }, (np.log(p) - np.log(a)) ** 2


def diebold_mariano(loss_a, loss_b, h):
    """DM test, HAC variance with h-1 lags. Negative stat = A better."""
    d = np.asarray(loss_a) - np.asarray(loss_b)
    n = len(d)
    dbar = d.mean()
    gamma = [np.sum((d[k:] - dbar) * (d[:n - k] - dbar)) / n for k in range(h)]
    var = (gamma[0] + 2 * sum(gamma[1:])) / n
    stat = dbar / np.sqrt(var)
    return float(stat), float(2 * (1 - stats.norm.cdf(abs(stat))))


def event_mask(sim, target_dates, sup):
    tw = sim["true_wedding_day"]
    wed = (tw.reindex(target_dates).fillna(0).to_numpy()
           + tw.reindex(target_dates + pd.Timedelta(days=1)).fillna(0).to_numpy()) > 0
    fest_cols = [c for c in sup.columns
                 if c.startswith("h_") or c.startswith(("p_varalakshmi", "p_karthigai"))]
    fest = sup[fest_cols].sum(axis=1).to_numpy() > 0
    return wed | fest


def run_world(seed, drop_rate=0.15, horizons=HORIZONS, models=None, keep=False):
    sim = simulate(seed=seed, drop_rate=drop_rate)
    rows, losses, kept = [], {}, {}
    for h in horizons:
        sup = build_supervised(sim["price"], h)
        tr = sup[sup["target_date"] <= TRAIN_END]
        te = sup[(sup["target_date"] >= TEST_START) & (sup["target_date"] <= TEST_END)]
        actual = te["origin_lp"] + te["y"]
        ev = event_mask(sim, pd.DatetimeIndex(te["target_date"]), te)
        sets = feature_sets(list(sup.columns), sup.attrs["lag_cols"])
        if models:
            sets = {k: v for k, v in sets.items() if k in models}
        # seasonal naive: last observed price on the same weekday before target
        lp = np.log(sim["price"])
        sn_src = pd.DatetimeIndex(te["target_date"]) - pd.Timedelta(days=7 * int(np.ceil(h / 7)))
        sn = lp.reindex(sn_src).to_numpy()
        m, l = metrics(actual.to_numpy(), sn, te["origin_lp"].to_numpy(), ev)
        rows.append(dict(seed=seed, h=h, model="SN", drop_rate=drop_rate, **m))
        losses[(h, "SN")] = l
        for name, cols in sets.items():
            model, pred = fit_predict(tr, te, cols, seed)
            pred_lp = te["origin_lp"].to_numpy() + pred
            m, l = metrics(actual.to_numpy(), pred_lp, te["origin_lp"].to_numpy(), ev)
            rows.append(dict(seed=seed, h=h, model=name, drop_rate=drop_rate, **m))
            losses[(h, name)] = l
            if keep:
                kept[(h, name)] = (model, te, pred_lp, cols)
    return rows, losses, kept, sim


def main():
    t0 = time.time()
    all_rows, dm_rows = [], []
    for seed in SEEDS:
        rows, losses, _, _ = run_world(seed)
        all_rows += rows
        for h in HORIZONS:
            for base in ["G", "G+H"]:
                s, pv = diebold_mariano(losses[(h, "PAF")], losses[(h, base)], h)
                dm_rows.append(dict(seed=seed, h=h, vs=base, dm_stat=s, p_value=pv))
        print(f"seed {seed} done  {time.time() - t0:.0f}s", flush=True)
    res = pd.DataFrame(all_rows)
    res.to_csv("results/main_runs.csv", index=False)
    pd.DataFrame(dm_rows).to_csv("results/dm_tests.csv", index=False)

    # robustness: how wrong can the textbook muhurtham rule be?
    rob = []
    for dr in [0.0, 0.15, 0.30, 0.45, 0.60]:
        for seed in SEEDS:
            rows, _, _, _ = run_world(seed, drop_rate=dr, horizons=[3], models=["G+H", "PAF"])
            rob += rows
        print(f"drop {dr} done  {time.time() - t0:.0f}s", flush=True)
    pd.DataFrame(rob).to_csv("results/robustness.csv", index=False)

    summary = (res.groupby(["h", "model"])[["MAPE", "MAPE_event", "MAPE_normal",
                                             "spike_F1", "RMSE"]]
               .agg(["mean", "std"]).round(2))
    summary.to_csv("results/summary.csv")
    print(summary.to_string())
    dm = pd.DataFrame(dm_rows)
    print(dm.groupby(["h", "vs"])[["dm_stat", "p_value"]].agg(["mean", "max"]).round(4))
    json.dump({"runtime_s": round(time.time() - t0)}, open("results/meta.json", "w"))


if __name__ == "__main__":
    main()
