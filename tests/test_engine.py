"""Tests for the panchanga engine, the multiple-testing helper and the site data.

Run from the project root:  python -m pytest -q
"""
import json
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from src.panchanga import festivals, lahiri_ayanamsa, panchanga
from src.real_forecast import bh_qvalues

ROOT = Path(__file__).resolve().parents[1]


def day(d):
    return panchanga(pd.date_range(pd.Timestamp(d) - pd.Timedelta(days=40),
                                   pd.Timestamp(d) + pd.Timedelta(days=40)))


def test_ayanamsa_at_j2000():
    # Lahiri ayanamsa on 2000-01-01 12:00 TT is about 23.85 degrees
    assert abs(lahiri_ayanamsa(np.array([2451545.0]))[0] - 23.853) < 0.01


@pytest.mark.parametrize("date,kind", [
    ("2024-01-11", "amavasai"),   # new moon 11 Jan 2024
    ("2024-01-25", "pournami"),   # full moon 25 Jan 2024
    ("2024-04-08", "amavasai"),   # new moon (solar eclipse) 8 Apr 2024
])
def test_new_and_full_moons(date, kind):
    f = festivals(day(date))
    assert f.at[pd.Timestamp(date), kind] == 1


def test_tithi_and_nakshatra_ranges():
    p = panchanga(pd.date_range("2024-01-01", "2030-12-31"))
    assert p["tithi"].between(1, 30).all()
    assert p["nakshatra"].between(1, 27).all()
    assert p["solar_month"].between(0, 11).all()
    # every tithi number appears, and tithis step forward by 0, 1 or 2 per day
    assert set(p["tithi"]) == set(range(1, 31))
    step = (p["tithi"].diff().dropna() % 30)
    assert step.isin([0, 1, 2]).all()


def test_pongal_is_thai_first():
    for d in ["2024-01-15", "2025-01-14"]:
        f = festivals(day(d))
        assert f.at[pd.Timestamp(d), "pongal"] == 1


def test_calendar_validation_not_worse():
    v = pd.read_csv(ROOT / "data" / "calendar_validation.csv")
    assert len(v) == 28
    assert (v.error_days.abs() <= 1).all()          # every published date within 1 day
    assert (v.error_days == 0).mean() >= 25 / 28     # at least 89% exact


def test_bh_qvalues_known_example():
    q = bh_qvalues([0.01, 0.04, 0.03, 0.2])
    assert np.allclose(q, [0.04, 0.04 * 4 / 3, 0.04 * 4 / 3, 0.2])
    assert bh_qvalues([0.9, 0.95]) == [0.95, 0.95]


def test_site_data_consistent():
    D = json.loads((ROOT / "site" / "data.json").read_text())
    rows = D["calendar"]["rows"]
    dates = pd.to_datetime([r[0] for r in rows])
    assert dates[0] == pd.Timestamp("2024-01-01") and dates[-1] == pd.Timestamp("2030-12-31")
    assert (dates.to_series().diff().dropna() == pd.Timedelta(days=1)).all()
    assert D["uplift"]["dates"] == [r[0] for r in rows]
    # every pressure value equals the sum of the measured effects it names
    coef = joblib.load(ROOT / "models" / "paf_real.joblib")["uplift_log_coef"]
    for pct, why in zip(D["uplift"]["pct"], D["uplift"]["why"]):
        expect = 100 * (math.exp(sum(coef[w] for w in why)) - 1)
        assert abs(pct - expect) < 0.06
    # the calendar uses only p < 0.05 effects, and each has a BH q-value
    for e in D["effects"]:
        assert e["used"] == (e["p"] < 0.05)
        assert e["q"] >= e["p"] - 1e-12
        assert e["survives_fdr"] == (e["q"] < 0.05)
    assert set(coef) == {e["day"] for e in D["effects"] if e["used"]}


def test_site_has_no_external_requests():
    html = (ROOT / "site" / "index.html").read_text()
    for bad in ["http://", "<script src", "<link ", "fonts.googleapis", "analytics"]:
        assert bad not in html, bad
