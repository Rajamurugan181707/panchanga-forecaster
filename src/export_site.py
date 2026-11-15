"""Train the final models and write everything the static website needs.

Outputs
  models/paf_model.joblib   short-range PAF (3-day ahead) + long-range calendar model
  site/data.json            calendar, backtest, 2026-27 forecast, results tables
"""
from __future__ import annotations

import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from src.experiment import feature_sets, run_world
from src.features import BLOCKS, calendar_table
from src.panchanga import NAKSHATRAS, TAMIL_MONTHS, festivals, panchanga

LUNAR = ["Chaitra", "Vaishakha", "Jyeshtha", "Ashadha", "Shravana", "Bhadrapada",
         "Ashvin", "Kartika", "Margashirsha", "Pausha", "Magha", "Phalguna"]
FEST_NAMES = {
    "pongal": "Thai Pongal", "tamil_new_year": "Tamil New Year",
    "aadi_perukku": "Aadi Perukku", "vinayaka_chaturthi": "Vinayaka Chaturthi",
    "ayudha_pooja": "Ayudha Pooja", "deepavali": "Deepavali",
    "karthigai_deepam": "Karthigai Deepam", "thai_poosam": "Thai Poosam",
    "varalakshmi": "Varalakshmi Vratham", "pournami": "Pournami",
    "amavasai": "Amavasai", "pradosham": "Pradosham", "ekadasi": "Ekadasi",
}
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def long_range_models(sim, cal):
    """Calendar-only models: forecast any future date with no recent prices.
    Target = log price minus a linear trend fitted on history."""
    lp = np.log(sim["price"])
    t = (lp.index - lp.index[0]).days.to_numpy() / 365.25
    b, a = np.polyfit(t, lp.to_numpy(), 1)
    resid = lp - (a + b * t)
    X = cal.reindex(lp.index)
    cols = feature_sets(list(cal.columns), [])
    out = {}
    for name in ["G+H", "PAF"]:
        c = [x for x in cols[name] if x != "g_lockdown"] + ["g_lockdown"]
        qs = {}
        for q in [0.1, 0.5, 0.9]:
            m = HistGradientBoostingRegressor(loss="quantile", quantile=q, max_iter=500,
                                              learning_rate=0.04, min_samples_leaf=8,
                                              random_state=0)
            m.fit(X[c], resid)
            qs[q] = m
        out[name] = dict(cols=c, models=qs)
    return out, (a, b, lp.index[0])


LAST_YEAR = 2030   # last year shown in the date lookup and price-pressure calendar


def main():
    os.chdir(ROOT)
    os.makedirs("models", exist_ok=True)
    os.makedirs("site/downloads", exist_ok=True)

    # ---- short-range backtest (world 0, 3 days ahead) ----
    _, _, kept, sim = run_world(0, horizons=[3], models=["G", "G+H", "PAF"], keep=True)
    paf_model, te, pred_paf, paf_cols = kept[(3, "PAF")]
    _, _, pred_gh, _ = kept[(3, "G+H")]
    td = pd.DatetimeIndex(te["target_date"])
    backtest = {
        "dates": td.strftime("%Y-%m-%d").tolist(),
        "actual": np.round(np.exp(te["origin_lp"] + te["y"])).astype(int).tolist(),
        "paf": np.round(np.exp(pred_paf)).astype(int).tolist(),
        "gh": np.round(np.exp(pred_gh)).astype(int).tolist(),
        "wedding": sim["true_wedding_day"].reindex(td).fillna(0).astype(int).tolist(),
    }

    # ---- long-range calendar forecast for 2026-27 ----
    fut = pd.date_range("2015-01-01", f"{LAST_YEAR}-12-31")
    cal = calendar_table(fut).loc[:f"{LAST_YEAR}-12-31"]
    lr, (a, b, t0) = long_range_models(sim, cal)
    f_idx = pd.date_range("2026-01-01", "2027-12-31")
    tf = (f_idx - t0).days.to_numpy() / 365.25
    trend = a + b * tf
    forecast = {"dates": f_idx.strftime("%Y-%m-%d").tolist()}
    for name, key in [("PAF", "paf"), ("G+H", "gh")]:
        X = cal.reindex(f_idx)[lr[name]["cols"]]
        for q in [0.1, 0.5, 0.9]:
            forecast[f"{key}_q{int(q*100)}"] = np.round(
                np.exp(trend + lr[name]["models"][q].predict(X))).astype(int).tolist()

    joblib.dump({
        "about": "Panchanga-Aware Forecaster (PAF), trained on synthetic Chennai "
                 "jasmine prices 2015-2025. See predict.py for usage.",
        "short_range": {"horizon_days": 3, "model": paf_model, "features": paf_cols,
                        "target": "log(price[t+3]) - log(price[t])"},
        "long_range": {"trend": {"a": a, "b": b, "t0": str(t0.date())},
                       "PAF": lr["PAF"], "G+H": lr["G+H"],
                       "target": "log(price) - (a + b*years_since_t0)"},
    }, "models/paf_model.joblib", compress=3)

    # ---- calendar for the lookup tool (2024-LAST_YEAR) ----
    cidx = pd.date_range("2024-01-01", f"{LAST_YEAR}-12-31")
    p = panchanga(pd.date_range("2023-12-01", f"{LAST_YEAR + 1}-01-31"))
    fz = festivals(p)
    p, fz = p.loc[cidx], fz.loc[cidx]
    cc = cal.reindex(cidx)
    days = []
    for d in cidx:
        fest = [FEST_NAMES[c] for c in FEST_NAMES if fz.at[d, c] == 1]
        days.append([
            d.strftime("%Y-%m-%d"), int(p.at[d, "tithi"]),
            NAKSHATRAS[int(p.at[d, "nakshatra"]) - 1],
            TAMIL_MONTHS[int(p.at[d, "solar_month"])],
            LUNAR[int(p.at[d, "lunar_month"])] if p.at[d, "lunar_month"] >= 0 else "",
            int(cc.at[d, "m_flag"]), round(float(cc.at[d, "m_mpi"]), 2), fest,
        ])

    # ---- results tables ----
    res = pd.read_csv("results/main_runs.csv")
    summ = (res.groupby(["h", "model"])[["MAPE", "MAPE_event", "spike_F1"]]
            .agg(["mean", "std"]).round(2))
    summary = [{"h": int(h), "model": m,
                **{f"{k}_{s}": float(summ.loc[(h, m), (k, s)])
                   for k in ["MAPE", "MAPE_event", "spike_F1"] for s in ["mean", "std"]}}
               for h, m in summ.index]
    dm = pd.read_csv("results/dm_tests.csv")
    rob = pd.read_csv("results/robustness.csv")
    rg = rob.pivot_table(index=["drop_rate", "seed"], columns="model", values="MAPE")
    gain = (100 * (rg["G+H"] - rg["PAF"]) / rg["G+H"]).groupby(level=0).agg(["mean", "std"])
    val = pd.read_csv("data/calendar_validation.csv")

    data = {
        "backtest": backtest, "forecast": forecast,
        "calendar": {"cols": ["date", "tithi", "nakshatra", "tamil_month", "lunar_month",
                              "muhurtham", "mpi", "festivals"], "rows": days},
        "summary": summary,
        "dm": {"max_p_vs_GH": float(dm[dm.vs == "G+H"].p_value.max()),
               "mean_stat_vs_GH": float(dm[dm.vs == "G+H"].dm_stat.mean())},
        "robustness": [{"drop": float(i), "mean": float(r["mean"]), "std": float(r["std"])}
                       for i, r in gain.iterrows()],
        "validation": {"exact": float((val.error_days == 0).mean()),
                       "within1": float((val.error_days.abs() <= 1).mean()),
                       "n": int(len(val)),
                       "rows": val.astype(str).values.tolist()},
    }
    json.dump(data, open("site/data.json", "w"), separators=(",", ":"))
    print("site/data.json", os.path.getsize("site/data.json") // 1024, "KB;",
          "model", os.path.getsize("models/paf_model.joblib") // 1024, "KB")


if __name__ == "__main__":
    main()
