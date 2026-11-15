"""Which calendar days move real flower prices? One row per day-type flag."""
import json
import numpy as np, pandas as pd
from scipy import stats
from src.panchanga import panchanga, festivals
from src.real_experiment import load, SERIES

FLAGS = ["pongal", "tamil_new_year", "vinayaka_chaturthi", "ayudha_pooja", "deepavali",
         "thai_poosam", "varalakshmi", "karthigai_deepam", "aadi_perukku",
         "pournami", "amavasai", "pradosham", "ekadasi"]
HOLIDAY = {"pongal", "tamil_new_year", "vinayaka_chaturthi", "ayudha_pooja", "deepavali", "thai_poosam"}

def dev_series(lp):
    idx, v = lp.index, lp.to_numpy(); d = np.full(len(v), np.nan)
    for i, t in enumerate(idx):
        w = (idx >= t - pd.Timedelta(days=10)) & (idx <= t + pd.Timedelta(days=10)) & (idx != t)
        if w.sum() >= 4: d[i] = v[i] - np.median(v[w])
    return pd.Series(d, index=idx)

full = pd.date_range("2009-01-01", "2026-12-31")
p = panchanga(full); f = festivals(p)
aadi_fri = ((p.solar_month == 3) & (full.dayofweek == 4)).astype(int).rename("aadi_friday")
f = f.join(aadi_fri)
out = {}
for name, cfg in SERIES.items():
    dev = dev_series(load(name)).dropna()
    F = f.reindex(dev.index)
    Fe = f.shift(-1).reindex(dev.index)        # eve of the day
    rows = []
    for c in FLAGS + ["aadi_friday"]:
        for kind, M in [("day", F), ("eve", Fe)]:
            m = M[c].fillna(0).to_numpy() > 0
            x = dev[m]
            if len(x) < 3: continue
            t, pv = stats.ttest_ind(x, dev[~m], equal_var=False)
            rows.append(dict(flag=c, kind=kind, on_holiday_list=c in HOLIDAY, n=len(x),
                             pct=round(100 * (np.exp(x.mean()) - 1), 1), p=round(float(pv), 4)))
    t = pd.DataFrame(rows)
    out[name] = rows
    print("\n==", cfg["label"]); print(t[(t.p < 0.1) | (t.n >= 3)].sort_values("pct", ascending=False).head(14).to_string(index=False))
json.dump(out, open("results/real_breakdown.json", "w"), indent=1)
