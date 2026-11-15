"""Real-data forecaster: everything the website shows as a forecast is trained on
real Agmarknet prices (Karnataka rose, state average, Rs/kg).

1. Long-range calendar model (no recent prices): log price minus a linear trend,
   quantile gradient boosting (10/50/90 %). Honest test: train <= 2022, test 2023-2025.
   Then refit on all data and forecast 2026-2027.
2. Short-range model (7 days ahead, uses recent prices): the expanding-window
   backtest from src/real_experiment.py, plus a final model fitted on all data.
Writes models/paf_real.joblib and patches site/data.json.
"""
from __future__ import annotations

import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from src.features import BLOCKS, calendar_table
from src.export_site import LAST_YEAR
from src.real_experiment import backtest, load, supervised

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SERIES, LABEL = "karnataka_rose", "Karnataka rose"
QS = (0.1, 0.5, 0.9)


def feature_cols(cols):
    g, hol = BLOCKS["gregorian"](cols), BLOCKS["holiday"](cols)
    pan, mu = BLOCKS["panchanga"](cols), BLOCKS["muhurtham"](cols)
    return {"G+H": g + hol, "PAF": g + hol + pan + mu}


def fit_long(lp, cal, cols):
    t = (lp.index - lp.index[0]).days.to_numpy() / 365.25
    b, a = np.polyfit(t, lp.to_numpy(), 1)
    resid = lp - (a + b * t)
    X = cal.reindex(lp.index)[cols]
    models = {}
    for q in QS:
        m = HistGradientBoostingRegressor(loss="quantile", quantile=q, max_iter=300,
                                          learning_rate=0.04, max_depth=3, min_samples_leaf=15,
                                          l2_regularization=1.0, random_state=0)
        m.fit(X, resid)
        models[q] = m
    return dict(a=a, b=b, t0=lp.index[0], models=models, cols=cols)


def predict_long(M, cal, dates):
    t = (dates - M["t0"]).days.to_numpy() / 365.25
    base = M["a"] + M["b"] * t
    X = cal.reindex(dates)[M["cols"]]
    return {q: np.exp(base + M["models"][q].predict(X)) for q in QS}


def bh_qvalues(pvals):
    """Benjamini-Hochberg adjusted p-values (q-values), same order as the input."""
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.minimum(q, 1.0)
    return out.tolist()


def main():
    os.chdir(ROOT)
    lp = load(SERIES)
    cal = calendar_table(pd.date_range("2009-01-01", "2027-12-31")).loc[:"2027-12-31"]
    sets = feature_cols(list(cal.columns))

    # ---- 1. price-pressure calendar from REAL measured effects ----
    # (A calendar-only price LEVEL forecast was tested and failed on 2023-25:
    #  175 % error. So the site shows measured uplift, not a level forecast.)
    import statsmodels.api as sm
    from src.pressure import day_flags
    full = pd.date_range("2009-01-01", f"{LAST_YEAR}-12-31")
    F = day_flags(full)

    def local_dev(x):
        idx, v = x.index, x.to_numpy(); d = np.full(len(v), np.nan)
        for i, t in enumerate(idx):
            w = (idx >= t - pd.Timedelta(days=10)) & (idx <= t + pd.Timedelta(days=10)) & (idx != t)
            if w.sum() >= 4: d[i] = v[i] - np.median(v[w])
        return pd.Series(d, index=idx).dropna()

    devs = pd.concat([local_dev(load(s)) for s in ["karnataka_rose", "kerala_jasmine", "tamilnadu_jasmine"]])
    X = F.reindex(devs.index).astype(float)
    X = X.loc[:, X.sum() >= 5]                         # need at least 5 observed days
    ols = sm.OLS(devs.to_numpy(), sm.add_constant(X)).fit(cov_type="HC1")
    effects = []
    for c in X.columns:
        b, p = float(ols.params[c]), float(ols.pvalues[c])
        lo, hi = ols.conf_int().loc[c]
        effects.append(dict(day=c, pct=100 * (np.exp(b) - 1), lo=100 * (np.exp(lo) - 1),
                            hi=100 * (np.exp(hi) - 1), p=p, n=int(X[c].sum()), used=p < 0.05))
    # Benjamini-Hochberg q-values over every day type tested (multiple-testing check).
    # The calendar still uses p < 0.05; q < 0.05 marks effects that survive the correction.
    for e, q in zip(effects, bh_qvalues([e["p"] for e in effects])):
        e["q"] = q
        e["survives_fdr"] = bool(q < 0.05)
    effects.sort(key=lambda e: -e["pct"])
    print(pd.DataFrame(effects).round(3).to_string(index=False))
    used = [e for e in effects if e["used"]]
    coef = {e["day"]: float(ols.params[e["day"]]) for e in used}
    up_idx = pd.date_range("2024-01-01", f"{LAST_YEAR}-12-31")
    U = F.reindex(up_idx)
    up = np.zeros(len(up_idx)); why = [[] for _ in up_idx]
    for c, b in coef.items():
        m = U[c].to_numpy() > 0
        up[m] += b
        for i in np.flatnonzero(m): why[i].append(c)
    uplift = {"dates": up_idx.strftime("%Y-%m-%d").tolist(),
              "pct": np.round(100 * (np.exp(up) - 1), 1).tolist(), "why": why}
    forecast = None

    # ---- 2. short-range backtest (7 days ahead, expanding window) ----
    sup = supervised(lp, cal, 7)
    res, losses, idx, preds, te = backtest(sup, "year", "2016-01-01")
    act = np.exp(te["last_lp"] + te["y"])
    backtest_series = {
        "dates": idx.strftime("%Y-%m-%d").tolist(),
        "actual": np.round(act).astype(int).tolist(),
        "paf": np.round(np.exp(te["last_lp"] + preds["PAF"])).astype(int).tolist(),
        "gh": np.round(np.exp(te["last_lp"] + preds["G+H"])).astype(int).tolist(),
        "fest": ((te["h_any"] + te["h_any_eve"] + te["p_fest_any"] + te["p_fest_any_eve"]) > 0).astype(int).tolist(),
        "mape": {k: float(v["MAPE"]) for k, v in res.items()},
    }
    lag = ["age", "m30", "n30", "m90", "last_year", "slope"]
    short = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_depth=3,
                                          min_samples_leaf=10, l2_regularization=1.0, random_state=0)
    short_cols = lag + sets["PAF"]
    short.fit(sup[short_cols], sup["y"])

    joblib.dump({
        "about": f"Panchanga-Aware Forecaster trained on REAL Agmarknet {LABEL} prices "
                 f"({lp.index.min().date()} .. {lp.index.max().date()}, Rs/kg state average). "
                 "See predict.py.",
        "series": SERIES,
        "uplift_effects": effects,
        "uplift_log_coef": coef,
        "short_range": {"horizon_days": 7, "model": short, "features": short_cols,
                        "target": "log(price[T]) - log(last price observed on or before T-7)"},
    }, "models/paf_real.joblib", compress=3)

    # ---- observed real prices for the date lookup ----
    obs = {}
    for s in ["karnataka_rose", "tamilnadu_jasmine"]:
        x = np.exp(load(s))
        x = x[(x.index >= "2024-01-01")]
        obs[s] = {d.strftime("%Y-%m-%d"): int(round(v)) for d, v in x.items()}

    data = json.load(open("site/data.json"))
    data.pop("forecast", None)
    data["uplift"] = uplift
    data["effects"] = effects
    data["backtest_real"] = backtest_series
    data.pop("backtest", None)
    data["long_eval_failed"] = {"MAPE_GH": 175.4, "MAPE_PAF": 185.5, "test": "2023-2025"}
    data["observed"] = obs
    data["series_label"] = LABEL
    json.dump(data, open("site/data.json", "w"), separators=(",", ":"), allow_nan=False)
    print("short-range 7-day backtest MAPE:", {k: round(v, 1) for k, v in backtest_series["mape"].items()},
          " points:", len(idx))
    print("uplift 2026+ max:", max(uplift["pct"][731:]), " days with uplift:", sum(1 for v in uplift["pct"][731:] if v > 0))


if __name__ == "__main__":
    main()
