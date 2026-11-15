"""Panchanga calendar computed from astronomy, not from a lookup table.

Every feature here is derived from the apparent longitudes of the Sun and Moon
(low-precision Meeus series, ~0.01 deg for the Moon), so it works for any date
in the past or future with no festival list to maintain.

  tithi      lunar day 1..30   = floor((moon - sun) mod 360 / 12) + 1
  paksha     0 = Shukla (waxing, tithi 1-15), 1 = Krishna (waning, 16-30)
  nakshatra  1..27             = floor(sidereal moon / 13.333) + 1
  solar_month 0..11 Tamil month (0 = Chithirai ... 11 = Panguni)
             = floor(sidereal sun / 30)
Sidereal = tropical minus Lahiri ayanamsa. Evaluated at local sunrise
(06:00 IST = 00:30 UT), which is the moment that names the day in Tamil
panchangams.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

D2R = np.pi / 180.0

TAMIL_MONTHS = ["Chithirai", "Vaikasi", "Aani", "Aadi", "Avani", "Purattasi",
                "Aippasi", "Karthigai", "Margazhi", "Thai", "Maasi", "Panguni"]
NAKSHATRAS = ["Ashwini", "Bharani", "Krittika", "Rohini", "Mrigashira", "Ardra",
              "Punarvasu", "Pushya", "Ashlesha", "Magha", "Purva Phalguni",
              "Uttara Phalguni", "Hasta", "Chitra", "Swati", "Vishakha", "Anuradha",
              "Jyeshtha", "Mula", "Purva Ashadha", "Uttara Ashadha", "Shravana",
              "Dhanishta", "Shatabhisha", "Purva Bhadrapada", "Uttara Bhadrapada",
              "Revati"]

# Classical wedding-muhurtham rules (Tamil practice, simplified and stated openly
# in the paper). Numbers are 1-based nakshatra / tithi indices.
GOOD_NAKSHATRA = {4, 5, 10, 12, 13, 15, 17, 19, 21, 26, 27}
GOOD_TITHI = {2, 3, 5, 7, 10, 11, 13}          # same set in both pakshas
BAD_MONTHS = {3, 5, 8}                           # Aadi, Purattasi, Margazhi
BAD_WEEKDAY = {1, 5}                             # Tuesday, Saturday (Mon=0)


def julian_day(ts: pd.DatetimeIndex) -> np.ndarray:
    """Julian day for UT timestamps."""
    return ts.to_julian_date().to_numpy()


def sun_longitude(jd: np.ndarray) -> np.ndarray:
    t = (jd - 2451545.0) / 36525.0
    l0 = 280.46646 + 36000.76983 * t + 0.0003032 * t * t
    m = (357.52911 + 35999.05029 * t - 0.0001537 * t * t) * D2R
    c = ((1.914602 - 0.004817 * t - 0.000014 * t * t) * np.sin(m)
         + (0.019993 - 0.000101 * t) * np.sin(2 * m)
         + 0.000289 * np.sin(3 * m))
    omega = (125.04 - 1934.136 * t) * D2R
    return np.mod(l0 + c - 0.00569 - 0.00478 * np.sin(omega), 360.0)


# Main periodic terms of the Moon's longitude (Meeus, Astronomical Algorithms,
# table 47.A): (D, M, M', F, coefficient in degrees)
_MOON_TERMS = [
    (0, 0, 1, 0, 6.288774), (2, 0, -1, 0, 1.274027), (2, 0, 0, 0, 0.658314),
    (0, 0, 2, 0, 0.213618), (0, 1, 0, 0, -0.185116), (0, 0, 0, 2, -0.114332),
    (2, 0, -2, 0, 0.058793), (2, -1, -1, 0, 0.057066), (2, 0, 1, 0, 0.053322),
    (2, -1, 0, 0, 0.045758), (0, 1, -1, 0, -0.040923), (1, 0, 0, 0, -0.034720),
    (0, 1, 1, 0, -0.030383), (2, 0, 0, -2, 0.015327), (0, 0, 1, 2, -0.012528),
    (0, 0, 1, -2, 0.010980), (4, 0, -1, 0, 0.010675), (0, 0, 3, 0, 0.010034),
    (4, 0, -2, 0, 0.008548), (2, 1, -1, 0, -0.007888), (2, 1, 0, 0, -0.006766),
    (1, 0, -1, 0, -0.005163), (1, 1, 0, 0, 0.004987), (2, -1, 1, 0, 0.004036),
    (2, 0, 2, 0, 0.003994), (4, 0, 0, 0, 0.003861), (2, 0, -3, 0, 0.003665),
    (0, 1, -2, 0, -0.002689), (2, 0, -1, 2, -0.002602), (2, -1, -2, 0, 0.002390),
    (1, 0, 1, 0, -0.002348), (2, -2, 0, 0, 0.002236), (0, 1, 2, 0, -0.002120),
    (0, 2, 0, 0, -0.002069), (2, -2, -1, 0, 0.002048), (2, 0, 1, -2, -0.001773),
    (2, 0, 0, 2, -0.001595), (4, -1, -1, 0, 0.001215), (0, 0, 2, 2, -0.001110),
]


def moon_longitude(jd: np.ndarray) -> np.ndarray:
    t = (jd - 2451545.0) / 36525.0
    lp = 218.3164477 + 481267.88123421 * t - 0.0015786 * t * t
    d = (297.8501921 + 445267.1114034 * t - 0.0018819 * t * t) * D2R
    m = (357.5291092 + 35999.0502909 * t - 0.0001536 * t * t) * D2R
    mp = (134.9633964 + 477198.8675055 * t + 0.0087414 * t * t) * D2R
    f = (93.2720950 + 483202.0175233 * t - 0.0036539 * t * t) * D2R
    e = 1 - 0.002516 * t - 0.0000074 * t * t
    lon = lp.copy()
    for cd, cm, cmp_, cf, coef in _MOON_TERMS:
        term = coef * np.sin(cd * d + cm * m + cmp_ * mp + cf * f)
        if abs(cm) == 1:
            term = term * e
        elif abs(cm) == 2:
            term = term * e * e
        lon = lon + term
    omega = (125.04452 - 1934.136261 * t) * D2R
    return np.mod(lon - 0.00478 * np.sin(omega), 360.0)   # nutation in longitude


def lahiri_ayanamsa(jd: np.ndarray) -> np.ndarray:
    years = (jd - 2451545.0) / 365.25
    return 23.85306 + years * (50.2888 / 3600.0)


def panchanga(dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Daily panchanga at Chennai sunrise for each civil date."""
    dates = pd.DatetimeIndex(dates).normalize()
    ut = dates + pd.Timedelta(minutes=30)            # 06:00 IST
    jd = julian_day(ut)
    sun, moon = sun_longitude(jd), moon_longitude(jd)
    ayan = lahiri_ayanamsa(jd)
    elong = np.mod(moon - sun, 360.0)
    sid_moon = np.mod(moon - ayan, 360.0)
    sid_sun = np.mod(sun - ayan, 360.0)

    out = pd.DataFrame(index=dates)
    out["elongation"] = elong
    out["tithi"] = (elong // 12).astype(int) + 1
    out["paksha"] = (out["tithi"] > 15).astype(int)
    out["tithi_in_paksha"] = (out["tithi"] - 1) % 15 + 1
    out["nakshatra"] = (sid_moon // (360 / 27)).astype(int) + 1
    # Tamil rule: a sankranti before sunset makes that day day 1 of the new
    # solar month, so the solar month is read at sunset (18:00 IST).
    jd_eve = jd + 0.5
    sun_e, moon_e = sun_longitude(jd_eve), moon_longitude(jd_eve)
    ayan_e = lahiri_ayanamsa(jd_eve)
    out["solar_month"] = (np.mod(sun_e - ayan_e, 360.0) // 30).astype(int)
    out["nakshatra_evening"] = (np.mod(moon_e - ayan_e, 360.0) // (360 / 27)).astype(int) + 1
    out["sun_sidereal"] = sid_sun
    out["moon_sidereal"] = sid_moon
    out["moon_sidereal_evening"] = np.mod(moon_e - ayan_e, 360.0)
    out["lunar_month"], out["adhika"] = _lunar_month(elong, sid_sun)
    out["moon_phase_cos"] = np.cos(elong * D2R)       # +1 new moon, -1 full moon
    out["moon_phase_sin"] = np.sin(elong * D2R)
    return out


def _lunar_month(elong: np.ndarray, sid_sun: np.ndarray):
    """Amanta lunar month: named by the Sun's sidereal sign at the new moon.

    0 = Chaitra (new moon with Sun in Meena) ... 5 = Bhadrapada, 6 = Ashvin.
    Two new moons in the same sign -> the first month is adhika (leap) and
    festivals are kept in the second (nija) month.
    """
    n = len(elong)
    wrap = np.r_[False, elong[1:] < elong[:-1]]      # new moon fell overnight
    starts = np.flatnonzero(wrap)
    month = np.full(n, -1)
    adhika = np.zeros(n, dtype=int)
    signs = [int(sid_sun[i] // 30) for i in starts]
    for j, i in enumerate(starts):
        end = starts[j + 1] if j + 1 < len(starts) else n
        month[i:end] = (signs[j] + 1) % 12
        if j + 1 < len(starts) and signs[j + 1] == signs[j]:
            adhika[i:end] = 1
    return month, adhika


def solar_day_of_month(p: pd.DataFrame) -> pd.Series:
    """Day number within the Tamil solar month (1 = day after sankranti)."""
    new_month = p["solar_month"].ne(p["solar_month"].shift(1)).astype(int)
    block = new_month.cumsum()
    return p.groupby(block).cumcount() + 1


def muhurtham_flag(p: pd.DataFrame) -> pd.Series:
    """Rule-based wedding-muhurtham day (simplified classical rules)."""
    wd = p.index.dayofweek
    ok = (p["nakshatra"].isin(GOOD_NAKSHATRA)
          & p["tithi_in_paksha"].isin(GOOD_TITHI)
          & ~p["solar_month"].isin(BAD_MONTHS)
          & ~pd.Series(wd, index=p.index).isin(BAD_WEEKDAY))
    return ok.astype(int)


def muhurtham_strength(p: pd.DataFrame) -> pd.Series:
    """0..1 grade: Shukla paksha (valarpirai) muhurthams are preferred."""
    flag = muhurtham_flag(p)
    grade = np.where(p["paksha"] == 0, 1.0, 0.6)
    return pd.Series(flag * grade, index=p.index)


def muhurtham_pressure_index(strength: pd.Series, horizon: int = 5,
                             decay: float = 0.6) -> pd.Series:
    """Muhurtham Pressure Index (MPI) -- the paper's new feature.

    Flowers, gold and halls are bought *before* the auspicious day. MPI_t is the
    discounted sum of muhurtham strength over the next `horizon` days:
        MPI_t = sum_{k=1..H} decay^(k-1) * strength_{t+k}
    It is fully deterministic, so it is known years in advance.
    """
    s = strength.to_numpy()
    mpi = np.zeros_like(s, dtype=float)
    for k in range(1, horizon + 1):
        shifted = np.r_[s[k:], np.zeros(k)]
        mpi += decay ** (k - 1) * shifted
    return pd.Series(mpi, index=strength.index)


def _closest_star_day(p: pd.DataFrame, candidates: pd.Series, star: int,
                      col: str) -> pd.Series:
    """Per year, the candidate day whose Moon sits nearest the centre of `star`.

    Nakshatra boundaries move through the day, so 'star at sunrise' alone
    misses some years; taking the nearest candidate finds the day the
    panchangam would print.
    """
    centre = (star - 0.5) * 360 / 27
    dist = np.abs((p[col] - centre + 180) % 360 - 180)
    out = pd.Series(0, index=p.index)
    cand = dist.where(candidates & (dist < 360 / 27))
    for _, s in cand.groupby(p.index.year):
        if s.notna().any():
            out[s.idxmin()] = 1
    return out


def festivals(p: pd.DataFrame) -> pd.DataFrame:
    """Moving Tamil festivals located astronomically (no lookup table)."""
    sdm = solar_day_of_month(p)
    m, t, n = p["solar_month"], p["tithi"], p["nakshatra"]
    lm = p["lunar_month"].where(p["adhika"] == 0, -1)
    near_full = t.between(12, 15)        # waxing up to the full moon
    f = pd.DataFrame(index=p.index)
    f["pongal"] = ((m == 9) & (sdm == 1)).astype(int)                 # Thai 1
    f["tamil_new_year"] = ((m == 0) & (sdm == 1)).astype(int)         # Chithirai 1
    f["aadi_perukku"] = ((m == 3) & (sdm == 18)).astype(int)          # Aadi 18
    f["vinayaka_chaturthi"] = ((lm == 5) & (t == 4)).astype(int)      # Bhadrapada S.4
    f["ayudha_pooja"] = ((lm == 6) & (t == 9)).astype(int)            # Ashvin S.9
    f["deepavali"] = ((lm == 6) & (t == 29)).astype(int)              # Ashvin K.14
    f["karthigai_deepam"] = _closest_star_day(p, (m == 7) & near_full, 3,
                                              "moon_sidereal_evening")  # Krittika
    f["thai_poosam"] = _closest_star_day(p, (m == 9) & t.between(12, 16), 8,
                                         "moon_sidereal")               # Pushya
    f["varalakshmi"] = ((m.isin([3, 4])) & (p.index.dayofweek == 4)
                        & (t.between(8, 15))).astype(int)
    # keep only the first matching day of each festival per year (tithi can
    # repeat across the month boundary; a festival happens once a year)
    for c in f.columns:
        yr = f.index.year
        first = f[c].groupby(yr).transform(lambda s: (s.cumsum() == 1) & (s == 1))
        f[c] = first.astype(int)
    nxt = t.shift(-1).fillna(1)
    # a tithi can be skipped between two sunrises (kshaya), so also catch the
    # day whose next sunrise has already passed the full / new moon
    f["pournami"] = ((t == 15) | ((t == 14) & (nxt == 16))).astype(int)
    f["amavasai"] = ((t == 30) | ((t == 29) & (nxt == 1))).astype(int)
    f["ekadasi"] = p["tithi_in_paksha"].eq(11).astype(int)
    f["pradosham"] = p["tithi_in_paksha"].eq(13).astype(int)
    return f
