"""Day-type flags used for the measured price-pressure effects (shared by
src/real_forecast.py and predict.py so both use identical definitions)."""
import pandas as pd

from src.panchanga import festivals, panchanga

HOLIDAY = ["pongal", "tamil_new_year", "vinayaka_chaturthi", "ayudha_pooja", "deepavali", "thai_poosam"]


def day_flags(dates: pd.DatetimeIndex) -> pd.DataFrame:
    full = pd.date_range(dates.min() - pd.Timedelta(days=40), dates.max() + pd.Timedelta(days=40))
    pz = panchanga(full)
    fz = festivals(pz)
    F = pd.DataFrame(index=full)
    F["Public-holiday festival"] = fz[HOLIDAY].sum(axis=1).clip(0, 1)
    F["Public-holiday festival (eve)"] = F["Public-holiday festival"].shift(-1).fillna(0)
    for c, lab in [("varalakshmi", "Varalakshmi Vratham"), ("karthigai_deepam", "Karthigai Deepam"),
                   ("aadi_perukku", "Aadi Perukku")]:
        F[lab] = fz[c]
        F[lab + " (eve)"] = fz[c].shift(-1).fillna(0)
    F["Aadi Friday"] = ((pz["solar_month"] == 3) & (full.dayofweek == 4)).astype(int)
    for c, lab in [("amavasai", "Amavasai"), ("pournami", "Pournami"), ("pradosham", "Pradosham")]:
        F[lab] = fz[c]
        F[lab + " (eve)"] = fz[c].shift(-1).fillna(0)
    F["Ekadasi"] = fz["ekadasi"]
    return F.reindex(dates)
