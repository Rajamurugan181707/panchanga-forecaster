"""Synthetic Chennai-style wholesale jasmine (malli) market, 2015-2025.

The hidden world is deliberately NOT identical to the features the model
sees, so a win is not automatic:
  * Real families use astrologers, not the textbook rule. The true wedding
    calendar drops `drop_rate` of rule muhurthams and adds `add_rate` extra
    days the rule does not know about.
  * Wedding size per muhurtham is random (lognormal) and peaks in Thai,
    Vaikasi, Avani and Aippasi.
  * Flowers are bought mostly the evening before (55 %), on the day (35 %) and
    two days before (10 %).
  * Supply has a seasonal crop cycle (peak Mar-Jul), random crop years and
    north-east monsoon rain shocks with persistence.
  * The 2020 lockdown and 6 %/yr inflation are included.
Price follows a log supply-demand balance with AR(1) market noise.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.panchanga import festivals, muhurtham_flag, panchanga

PEAK_WEDDING_MONTHS = {9: 1.35, 1: 1.3, 4: 1.25, 6: 1.2}   # Thai, Vaikasi, Avani, Aippasi


def simulate(start="2015-01-01", end="2025-12-31", seed=0,
             drop_rate=0.15, add_rate=0.08) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, end, freq="D")
    n = len(idx)
    p = panchanga(idx)
    fest = festivals(p)
    doy = idx.dayofyear.to_numpy()
    wd = idx.dayofweek.to_numpy()

    # ---- true wedding calendar (rule + astrologer disagreement) ----------
    rule = muhurtham_flag(p).to_numpy()
    true_w = rule.copy()
    true_w[(rule == 1) & (rng.random(n) < drop_rate)] = 0
    allowed = ~p["solar_month"].isin([3, 5, 8]).to_numpy()
    n_rule = rule.sum()
    extra_p = add_rate * n_rule / max(1, (allowed & (rule == 0)).sum())
    true_w[(rule == 0) & allowed & (rng.random(n) < extra_p)] = 1
    month_boost = p["solar_month"].map(PEAK_WEDDING_MONTHS).fillna(1.0).to_numpy()
    shukla = np.where(p["paksha"].to_numpy() == 0, 1.0, 0.7)
    size = true_w * month_boost * shukla * rng.lognormal(0, 0.35, n)

    # buying happens before the ceremony
    wedding_demand = (0.55 * np.r_[size[1:], 0] + 0.35 * size
                      + 0.10 * np.r_[size[2:], 0, 0])

    # ---- festivals and temple days -------------------------------------
    def eve_and_day(col, eve, day):
        s = fest[col].to_numpy()
        return eve * np.r_[s[1:], 0] + day * s

    fest_demand = (eve_and_day("varalakshmi", 1.6, 0.9)
                   + eve_and_day("vinayaka_chaturthi", 0.7, 0.4)
                   + eve_and_day("ayudha_pooja", 1.0, 0.6)
                   + eve_and_day("deepavali", 0.9, 0.5)
                   + eve_and_day("karthigai_deepam", 0.8, 0.5)
                   + eve_and_day("pongal", 0.6, 0.4)
                   + eve_and_day("thai_poosam", 0.4, 0.3)
                   + eve_and_day("tamil_new_year", 0.4, 0.3))
    aadi_friday = ((p["solar_month"].to_numpy() == 3) & (wd == 4)).astype(float)
    temple = (0.08 * (wd == 4) + 0.06 * fest["pournami"].to_numpy()
              + 0.04 * fest["pradosham"].to_numpy() + 0.18 * aadi_friday
              + 0.05 * fest["amavasai"].to_numpy())
    greg = (0.10 * ((idx.month == 1) & (idx.day == 1))
            + 0.06 * ((idx.month == 2) & (idx.day == 14))
            - 0.05 * (wd == 6))
    demand = 1.0 + 0.9 * wedding_demand + fest_demand + temple + greg
    lock = (idx >= "2020-03-25") & (idx <= "2020-05-31")
    demand = np.where(lock, demand * 0.35, demand)

    # ---- supply --------------------------------------------------------
    crop_year = pd.Series(rng.normal(0, 0.12, idx.year.nunique()),
                          index=sorted(set(idx.year))).loc[idx.year].to_numpy()
    seasonal = (0.85 * np.cos(2 * np.pi * (doy - 135) / 365.25)
                + 0.15 * np.cos(4 * np.pi * (doy - 135) / 365.25))
    monsoon = (idx.month.isin([10, 11, 12])).astype(float)
    rain_hit = (rng.random(n) < 0.06 * monsoon) * rng.uniform(0.2, 0.6, n)
    rain = np.zeros(n)
    for i in range(1, n):
        rain[i] = 0.75 * rain[i - 1] + rain_hit[i]
    log_supply = seasonal + crop_year - rain

    # ---- price ---------------------------------------------------------
    u = np.zeros(n)
    eps = rng.normal(0, 0.07, n)
    for i in range(1, n):
        u[i] = 0.7 * u[i - 1] + eps[i]
    years = (idx - idx[0]).days.to_numpy() / 365.25
    log_price = (np.log(550) + 0.06 * years + 1.05 * np.log(demand)
                 - 0.95 * log_supply + u)
    price = np.round(np.exp(log_price), 0)

    out = pd.DataFrame({"price": price}, index=idx)
    out.index.name = "date"
    # hidden truth, kept only for analysis (never used as a model feature)
    out["true_wedding_day"] = true_w
    out["rule_muhurtham"] = rule
    return out


if __name__ == "__main__":
    df = simulate()
    df.to_csv("data/jasmine_synthetic.csv")
    print(df["price"].describe().round(0))
    print(df.groupby(df.index.month)["price"].median().round(0).to_dict())
    print("rule muhurthams/yr", df.rule_muhurtham.groupby(df.index.year).sum().mean(),
          " true wedding days/yr", df.true_wedding_day.groupby(df.index.year).sum().mean())
