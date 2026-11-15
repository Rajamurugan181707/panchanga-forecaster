"""Download real daily mandi prices from CEDA's Agmarknet mirror (Ashoka University).

API (public, used by https://agmarknet.ceda.ashoka.edu.in):
  POST /api/prices      {state_id, commodity_id, district_id, calculation_type:'d', start_date, end_date}
  POST /api/quantities  same body -> arrivals
State ids are Census-2011 codes (32 Kerala, 33 Tamil Nadu, 29 Karnataka).
Prices are Rs/quintal averaged over reporting markets in the state.
"""
import json
import sys
import time
import urllib.request

import pandas as pd

BASE = "https://agmarknet.ceda.ashoka.edu.in/api/"
SERIES = {
    "kerala_jasmine": (32, 229),
    "tamilnadu_jasmine": (33, 229),
    "karnataka_rose": (29, 228),
}


def post(ep, body):
    req = urllib.request.Request(BASE + ep, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json",
                                          "User-Agent": "panchanga-forecast research"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=90) as r:
                return json.load(r)["data"]
        except Exception as e:
            print("retry", ep, body["start_date"], e, file=sys.stderr)
            time.sleep(3 * (attempt + 1))
    raise RuntimeError("failed")


def fetch(name, state, cmdty, y0=2010, y1=2026):
    rows_p, rows_q = [], []
    for y in range(y0, y1 + 1):
        body = dict(state_id=state, commodity_id=cmdty, district_id=None,
                    calculation_type="d", start_date=f"{y}-01-01", end_date=f"{y}-12-31")
        rows_p += post("prices", body)
        rows_q += post("quantities", body)
    p = pd.DataFrame(rows_p)
    q = pd.DataFrame(rows_q)
    if p.empty:
        return p
    p = p.rename(columns={"t": "date"}).set_index("date")[["p_min", "p_max", "p_modal"]]
    if not q.empty:
        qcol = [c for c in q.columns if c not in ("t", "cmdty", "state_id", "state")]
        q = q.rename(columns={"t": "date"}).set_index("date")[qcol]
        p = p.join(q, how="left")
    p.index = pd.to_datetime(p.index)
    p = p.sort_index()
    p.to_csv(f"data/real/{name}.csv")
    return p


if __name__ == "__main__":
    for name, (s, c) in SERIES.items():
        df = fetch(name, s, c)
        print(name, len(df), df.index.min().date() if len(df) else "", df.index.max().date() if len(df) else "",
              list(df.columns), flush=True)
