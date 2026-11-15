"""Check computed festival dates against published Tamil Nadu calendar dates."""
import pandas as pd
from src.panchanga import panchanga, festivals

# Published dates (Tamil Nadu government holiday lists / Tamil panchangams).
PUBLISHED = {
    "pongal": ["2022-01-14", "2023-01-15", "2024-01-15", "2025-01-14"],
    "tamil_new_year": ["2022-04-14", "2023-04-14", "2024-04-14", "2025-04-14"],
    "vinayaka_chaturthi": ["2022-08-31", "2023-09-18", "2024-09-07", "2025-08-27"],
    "ayudha_pooja": ["2022-10-04", "2023-10-23", "2024-10-11", "2025-10-01"],
    "deepavali": ["2022-10-24", "2023-11-12", "2024-10-31", "2025-10-20"],
    "karthigai_deepam": ["2022-12-06", "2023-11-26", "2024-12-13", "2025-12-03"],
    "thai_poosam": ["2022-01-18", "2023-02-05", "2024-01-25", "2025-02-11"],
}

def main():
    f = festivals(panchanga(pd.date_range("2021-01-01", "2026-12-31")))
    rows = []
    for fest, dates in PUBLISHED.items():
        got = f.index[f[fest] == 1]
        for d in pd.to_datetime(dates):
            same = got[got.year == d.year]
            c = same[0] if len(same) else pd.NaT
            err = (c - d).days if len(same) else None
            rows.append(dict(festival=fest, published=d.date(),
                             computed=None if c is pd.NaT else c.date(), error_days=err))
    t = pd.DataFrame(rows)
    t.to_csv("data/calendar_validation.csv", index=False)
    exact = (t.error_days == 0).mean()
    within1 = (t.error_days.abs() <= 1).mean()
    print(t.to_string(index=False))
    print(f"\nexact {exact:.1%}  within 1 day {within1:.1%}  (n={len(t)})")

if __name__ == "__main__":
    main()
