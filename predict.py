"""Use the Panchanga-Aware Forecaster trained on REAL Agmarknet prices.

    python predict.py 2026-08-20
        panchangam for the date + expected price pressure (measured effects)

    python predict.py 2026-08-20 --history karnataka_rose
        7-day-ahead price forecast for that date, using the last prices in
        data/real/<series>.csv recorded on or before (date - 7 days)
"""
import argparse

import joblib
import numpy as np
import pandas as pd

from src.features import calendar_table
from src.panchanga import NAKSHATRAS, TAMIL_MONTHS, panchanga
from src.pressure import day_flags

bundle = joblib.load("models/paf_real.joblib")


def pressure(date):
    d = pd.DatetimeIndex([pd.Timestamp(date)])
    F = day_flags(d).iloc[0]
    coef = bundle["uplift_log_coef"]
    why = [k for k in coef if F.get(k, 0) > 0]
    return 100 * (np.exp(sum(coef[k] for k in why)) - 1), why


def short_range(date, series):
    sr = bundle["short_range"]
    s = pd.read_csv(f"data/real/{series}.csv", parse_dates=["date"], index_col="date")["p_modal"]
    lp = np.log(s[s > 0] / 100.0)
    T = pd.Timestamp(date)
    past = lp[lp.index <= T - pd.Timedelta(days=7)]
    if len(past) < 10:
        raise SystemExit("Not enough recorded prices before that date.")
    last, cut = past.iloc[-1], T - pd.Timedelta(days=7)
    w30 = past[past.index > cut - pd.Timedelta(days=30)]
    w90 = past[past.index > cut - pd.Timedelta(days=90)]
    ly = past[(past.index >= T - pd.Timedelta(days=375)) & (past.index <= T - pd.Timedelta(days=355))]
    row = dict(age=(T - past.index[-1]).days, m30=(w30.median() - last) if len(w30) else 0.0, n30=len(w30),
               m90=(w90.median() - last) if len(w90) else 0.0,
               last_year=(ly.median() - last) if len(ly) else np.nan,
               slope=past.iloc[-1] - past.iloc[-5])
    cal = calendar_table(pd.date_range(T - pd.Timedelta(days=60), T + pd.Timedelta(days=5))).loc[[T]]
    X = pd.concat([pd.DataFrame([row]), cal.reset_index(drop=True)], axis=1)[sr["features"]]
    return float(np.exp(last + sr["model"].predict(X)[0])), float(np.exp(last)), past.index[-1].date()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("date")
    ap.add_argument("--history", choices=["karnataka_rose", "kerala_jasmine", "tamilnadu_jasmine"])
    a = ap.parse_args()
    p = panchanga(pd.DatetimeIndex([pd.Timestamp(a.date)])).iloc[0]
    print(f"{a.date}: tithi {int(p.tithi)}, nakshatra {NAKSHATRAS[int(p.nakshatra) - 1]}, "
          f"Tamil month {TAMIL_MONTHS[int(p.solar_month)]}")
    up, why = pressure(a.date)
    print(f"expected price pressure: {up:+.1f}% vs normal" + (f"  ({' + '.join(why)})" if why else "  (no measured effect)"))
    if a.history:
        f, last, when = short_range(a.date, a.history)
        print(f"7-day forecast for {a.history}: Rs {f:,.0f}/kg  (last recorded Rs {last:,.0f}/kg on {when})")
