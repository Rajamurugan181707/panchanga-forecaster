"""Real-data tests on CEDA / Agmarknet mandi prices.

Same muhurtham rule for every state, fixed BEFORE looking at real prices
(Tamil rule: good nakshatra + good tithi, no Aadi/Purattasi/Margazhi,
no Tue/Sat). Nothing below is tuned on the real data.

Test 1 - event study (model-free): is the price on muhurtham-eve days higher
than the local level? dev_t = log p_t - median log p of observed days within
+/-10 days (t excluded). Compare day types with Welch t-test + bootstrap CI.

Test 2 - forecasting on gappy data: target = log price on an observed day T,
using only prices observed on or before T-h. Expanding-window backtest by
year (by month for the short Tamil Nadu series). G+H vs PAF, Diebold-Mariano.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor

from src.experiment import diebold_mariano
from src.features import BLOCKS, calendar_table

SERIES = {
    "tamilnadu_jasmine": dict(label="Tamil Nadu jasmine", split="month", test_from="2025-01-01"),
    "kerala_jasmine": dict(label="Kerala jasmine", split="year", test_from="2014-01-01"),
    "karnataka_rose": dict(label="Karnataka rose", split="year", test_from="2016-01-01"),
}


def load(name):
    d = pd.read_csv(f"data/real/{name}.csv", parse_dates=["date"], index_col="date")
    d = d[d["p_modal"] > 0]
    lp = np.log(d["p_modal"] / 100.0)          # Rs/quintal -> Rs/kg
    # drop gross recording errors: > 1.2 log points from the 15-obs rolling median
    med = lp.rolling(15, center=True, min_periods=5).median()
    return lp[(lp - med).abs() < 1.2]


# ---------------------------------------------------------------- test 1
def event_study(lp, cal, rng):
    idx = lp.index
    vals = lp.to_numpy()
    dev = np.full(len(lp), np.nan)
    for i, t in enumerate(idx):
        w = (idx >= t - pd.Timedelta(days=10)) & (idx <= t + pd.Timedelta(days=10)) & (idx != t)
        if w.sum() >= 4:
            dev[i] = vals[i] - np.median(vals[w])
    c = cal.reindex(idx)
    m_eve = (c["m_tomorrow"] > 0).to_numpy()
    m_day = (c["m_flag"] > 0).to_numpy()
    fest = ((c["h_any_eve"] + c["h_any"] + c["p_fest_any_eve"] + c["p_fest_any"]) > 0).to_numpy()
    groups = {
        "Muhurtham eve": m_eve & ~fest,
        "Muhurtham day": m_day & ~m_eve & ~fest,
        "Festival / eve": fest,
        "Ordinary day": ~m_eve & ~m_day & ~fest,
    }
    ok = ~np.isnan(dev)
    base = dev[ok & groups["Ordinary day"]]
    out = []
    for g, mask in groups.items():
        x = dev[ok & mask]
        if len(x) < 5:
            continue
        boots = [rng.choice(x, len(x)).mean() for _ in range(2000)]
        t, p = stats.ttest_ind(x, base, equal_var=False) if g != "Ordinary day" else (np.nan, np.nan)
        out.append(dict(group=g, n=int(len(x)), mean_pct=100 * (np.exp(x.mean()) - 1),
                        lo_pct=100 * (np.exp(np.percentile(boots, 2.5)) - 1),
                        hi_pct=100 * (np.exp(np.percentile(boots, 97.5)) - 1),
                        p_vs_ordinary=None if np.isnan(p) else float(p)))
    # profile by offset to the nearest muhurtham (-3..+3)
    prof = []
    mflag = cal["m_flag"]
    for k in range(-3, 4):
        near = mflag.shift(-k).reindex(idx).fillna(0).to_numpy() > 0   # muhurtham at t+k
        x = dev[ok & near & ~fest]
        if len(x) >= 5:
            prof.append(dict(offset=-k, mean_pct=100 * (np.exp(x.mean()) - 1),
                             se_pct=100 * x.std(ddof=1) / np.sqrt(len(x)), n=int(len(x))))
    return out, prof


# ---------------------------------------------------------------- test 2
def supervised(lp, cal, h):
    idx, vals = lp.index, lp.to_numpy()
    rows = []
    for i, T in enumerate(idx):
        cut = T - pd.Timedelta(days=h)
        past = np.flatnonzero(idx <= cut)
        if len(past) < 10:
            continue
        j = past[-1]
        last = vals[j]
        w30 = past[idx[past] > cut - pd.Timedelta(days=30)]
        w90 = past[idx[past] > cut - pd.Timedelta(days=90)]
        ly = past[(idx[past] >= T - pd.Timedelta(days=375)) & (idx[past] <= T - pd.Timedelta(days=355))]
        rows.append(dict(
            date=T, y=vals[i] - last, last_lp=last,
            age=(T - idx[j]).days,
            m30=(np.median(vals[w30]) - last) if len(w30) else 0.0,
            n30=len(w30),
            m90=(np.median(vals[w90]) - last) if len(w90) else 0.0,
            last_year=(np.median(vals[ly]) - last) if len(ly) else np.nan,
            slope=(vals[past[-1]] - vals[past[-5]]) if len(past) >= 5 else 0.0,
        ))
    s = pd.DataFrame(rows).set_index("date")
    return pd.concat([s, cal.reindex(s.index)], axis=1)


def backtest(sup, split, test_from, seed=0):
    lag = ["age", "m30", "n30", "m90", "last_year", "slope"]
    cols = list(sup.columns)
    g, hol = BLOCKS["gregorian"](cols), BLOCKS["holiday"](cols)
    pan, mu = BLOCKS["panchanga"](cols), BLOCKS["muhurtham"](cols)
    sets = {"Last price": None, "G+H": lag + g + hol, "PAF": lag + g + hol + pan + mu,
            "PAF - muhurtham": lag + g + hol + pan}
    test = sup[sup.index >= test_from]
    period = test.index.to_period("Y" if split == "year" else "M")
    preds = {k: pd.Series(index=test.index, dtype=float) for k in sets}
    for per in period.unique():
        te = test[period == per]
        tr = sup[sup.index < per.start_time]
        if len(tr) < 60:
            continue
        preds["Last price"].loc[te.index] = 0.0
        for name, c in sets.items():
            if c is None:
                continue
            m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_depth=3,
                                              min_samples_leaf=10, l2_regularization=1.0,
                                              random_state=seed)
            m.fit(tr[c], tr["y"])
            preds[name].loc[te.index] = m.predict(te[c])
    keep = preds["PAF"].notna()
    te = test[keep]
    actual = np.exp(te["last_lp"] + te["y"])
    res, losses = {}, {}
    ev = ((te["m_tomorrow"] > 0) | (te["m_flag"] > 0)).to_numpy()
    for name, pr in preds.items():
        p = np.exp(te["last_lp"] + pr[keep])
        ape = (p - actual).abs() / actual
        res[name] = dict(MAPE=100 * ape.mean(), MAPE_muhurtham=100 * ape[ev].mean(), n=int(len(te)),
                         n_muhurtham=int(ev.sum()))
        losses[name] = ((np.log(p) - np.log(actual)) ** 2).to_numpy()
    return res, losses, te.index, {k: v[keep] for k, v in preds.items()}, te


def main():
    rng = np.random.default_rng(0)
    cal = calendar_table(pd.date_range("2009-01-01", "2026-12-31"))
    report = {}
    for name, cfg in SERIES.items():
        lp = load(name)
        es, prof = event_study(lp, cal, rng)
        r = dict(label=cfg["label"], n_days=int(len(lp)),
                 start=str(lp.index.min().date()), end=str(lp.index.max().date()),
                 median_price=float(np.exp(lp.median())), event_study=es, profile=prof,
                 forecast={})
        print(f"\n=== {cfg['label']}  {len(lp)} days  {r['start']} .. {r['end']}")
        print(pd.DataFrame(es).round(3).to_string(index=False))
        for h in [3, 7]:
            sup = supervised(lp, cal, h)
            res, losses, idx, preds, te = backtest(sup, cfg["split"], cfg["test_from"])
            dm, p = diebold_mariano(losses["PAF"], losses["G+H"], h)
            dm2, p2 = diebold_mariano(losses["PAF - muhurtham"], losses["G+H"], h)
            r["forecast"][str(h)] = dict(models=res, dm_stat=dm, dm_p=p,
                                         dm_nomu_stat=dm2, dm_nomu_p=p2)
            print(f"h={h}", {k: round(v["MAPE"], 2) for k, v in res.items()},
                  "muhurtham:", {k: round(v["MAPE_muhurtham"], 2) for k, v in res.items()},
                  f"n={res['PAF']['n']}  DM={dm:.2f} p={p:.3f}  noMu DM={dm2:.2f} p={p2:.3f}")
            if name == "tamilnadu_jasmine" and h == 3:
                r["series"] = dict(
                    dates=idx.strftime("%Y-%m-%d").tolist(),
                    actual=np.round(np.exp(te["last_lp"] + te["y"])).astype(int).tolist(),
                    paf=np.round(np.exp(te["last_lp"] + preds["PAF"])).astype(int).tolist(),
                    gh=np.round(np.exp(te["last_lp"] + preds["G+H"])).astype(int).tolist(),
                    muhurtham=te["m_flag"].astype(int).tolist(),
                    eve=(te["m_tomorrow"] > 0).astype(int).tolist())
        report[name] = r
    json.dump(report, open("results/real_results.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
