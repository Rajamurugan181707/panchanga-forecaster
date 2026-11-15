"""Feature blocks. Every calendar feature describes the TARGET date, which is
legitimate because the calendar (Gregorian or panchanga) is known in advance.
Price features use only information up to the forecast origin."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.panchanga import (festivals, muhurtham_flag, muhurtham_pressure_index,
                           muhurtham_strength, panchanga)

# Festivals that appear on the Tamil Nadu public-holiday list -- what a
# practitioner would feed Prophet / a holiday table. Baseline B gets these.
HOLIDAY_LIST = ["pongal", "tamil_new_year", "vinayaka_chaturthi", "ayudha_pooja",
                "deepavali", "thai_poosam"]


def calendar_table(idx: pd.DatetimeIndex) -> pd.DataFrame:
    """All calendar columns for every date (Gregorian + holiday + panchanga)."""
    # pad so leads near the end of the range are defined
    full = pd.date_range(idx[0], idx[-1] + pd.Timedelta(days=10))
    p = panchanga(full)
    f = festivals(p)
    c = pd.DataFrame(index=full)

    # --- Gregorian block ---
    c["g_dow"] = full.dayofweek
    c["g_month"] = full.month
    c["g_dom"] = full.day
    c["g_doy_sin"] = np.sin(2 * np.pi * full.dayofyear / 365.25)
    c["g_doy_cos"] = np.cos(2 * np.pi * full.dayofyear / 365.25)
    c["g_newyear"] = ((full.month == 1) & (full.day == 1)).astype(int)
    c["g_valentine"] = ((full.month == 2) & (full.day == 14)).astype(int)
    c["g_lockdown"] = ((full >= "2020-03-25") & (full <= "2020-05-31")).astype(int)

    # --- Holiday-list block (day-of and eve) ---
    for h in HOLIDAY_LIST:
        c[f"h_{h}"] = f[h]
        c[f"h_{h}_eve"] = f[h].shift(-1).fillna(0).astype(int)
    # pooled flags so a tree can learn "any festival" from 6+ events a year
    c["h_any"] = f[HOLIDAY_LIST].sum(axis=1).clip(0, 1)
    c["h_any_eve"] = c["h_any"].shift(-1).fillna(0)

    # --- Panchanga block ---
    c["p_tithi"] = p["tithi"]
    c["p_paksha"] = p["paksha"]
    c["p_phase_sin"] = p["moon_phase_sin"]
    c["p_phase_cos"] = p["moon_phase_cos"]
    c["p_nakshatra"] = p["nakshatra"]
    c["p_solar_month"] = p["solar_month"]
    c["p_lunar_month"] = p["lunar_month"]
    c["p_aadi_friday"] = ((p["solar_month"] == 3) & (full.dayofweek == 4)).astype(int)
    for col in ["pournami", "amavasai", "pradosham", "ekadasi"]:
        c[f"p_{col}"] = f[col]
    for col in ["varalakshmi", "karthigai_deepam", "aadi_perukku"]:
        c[f"p_{col}"] = f[col]
        c[f"p_{col}_eve"] = f[col].shift(-1).fillna(0).astype(int)
    pf = f[["varalakshmi", "karthigai_deepam", "aadi_perukku"]].sum(axis=1).clip(0, 1)
    c["p_fest_any"] = pf
    c["p_fest_any_eve"] = pf.shift(-1).fillna(0)

    # --- Muhurtham block (the paper's main contribution) ---
    strength = muhurtham_strength(p)
    c["m_flag"] = muhurtham_flag(p)
    c["m_strength"] = strength
    c["m_tomorrow"] = strength.shift(-1).fillna(0)
    c["m_in_2_days"] = strength.shift(-2).fillna(0)
    c["m_mpi"] = muhurtham_pressure_index(strength)
    c["m_density_30"] = c["m_flag"].rolling(30, min_periods=1).sum().shift(-15).bfill().ffill()
    return c


BLOCKS = {
    "gregorian": lambda cols: [x for x in cols if x.startswith("g_")],
    "holiday": lambda cols: [x for x in cols if x.startswith("h_")],
    "panchanga": lambda cols: [x for x in cols if x.startswith("p_")],
    "muhurtham": lambda cols: [x for x in cols if x.startswith("m_")],
}


def build_supervised(price: pd.Series, h: int) -> pd.DataFrame:
    """One row per forecast origin t, target = log price at t+h."""
    lp = np.log(price)
    cal = calendar_table(price.index)
    df = pd.DataFrame(index=price.index)
    df["target_date"] = price.index + pd.Timedelta(days=h)
    df["y"] = lp.shift(-h) - lp                      # log return to target
    df["origin_lp"] = lp
    for L in [0, 1, 2, 6, 13, 27]:
        df[f"lag_{L}"] = lp.shift(L) - lp
    df["roll7"] = lp.rolling(7).mean() - lp
    df["roll28"] = lp.rolling(28).mean() - lp
    df["vol14"] = lp.diff().rolling(14).std()
    # same target day last year (seasonal anchor)
    df["last_year"] = lp.shift(364 - h) - lp
    lag_cols = [c for c in df.columns if c.startswith(("lag_", "roll", "vol", "last_year"))]
    tcal = cal.reindex(df["target_date"]).set_axis(df.index)
    out = pd.concat([df, tcal], axis=1)
    out.attrs["lag_cols"] = lag_cols
    return out.dropna(subset=["y"] + lag_cols)
