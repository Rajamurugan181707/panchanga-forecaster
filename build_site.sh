#!/bin/zsh
# Rebuild everything the website serves.
# Needs results/ from src/run_parallel.py (simulation appendix) and data/real/ (src/fetch_real.py).
set -e
cd "$(dirname "$0")"
export OMP_NUM_THREADS=4
python3 -m src.simulate > /dev/null
python3 -m src.validate_calendar > /dev/null
python3 -m src.figures > /dev/null              # appendix figures
python3 -m src.export_site > /dev/null          # calendar, validation, simulation tables
python3 -m src.real_experiment > /dev/null      # real-data tests
python3 -m src.real_breakdown > /dev/null
python3 -m src.real_forecast                    # real model, pressure calendar, real backtest
mkdir -p site/img site/downloads/real
cp figures/dark/*.png site/img/
rm -f site/downloads/paf_model.joblib
cp models/paf_real.joblib data/jasmine_synthetic.csv site/downloads/
cp data/real/*.csv site/downloads/real/
python3 - <<'PY'
import json, math
def clean(o):
    if isinstance(o, float) and (math.isnan(o) or math.isinf(o)): return None
    if isinstance(o, dict): return {k: clean(v) for k, v in o.items()}
    if isinstance(o, list): return [clean(v) for v in o]
    return o
r = clean(json.load(open("results/real_results.json")))
json.dump({"real": r, "breakdown": json.load(open("results/real_breakdown.json"))},
          open("site/real.json", "w"), separators=(",", ":"), allow_nan=False)
PY
rm -f site/downloads/panchanga-forecast-src.zip
(cd .. && zip -qr panchanga-forecast/site/downloads/panchanga-forecast-src.zip \
   panchanga-forecast/src panchanga-forecast/tests panchanga-forecast/predict.py panchanga-forecast/README.md \
   panchanga-forecast/CHANGELOG.md panchanga-forecast/requirements.txt \
   panchanga-forecast/build_site.sh panchanga-forecast/models/paf_real.joblib panchanga-forecast/data \
   -x '*/__pycache__/*')
echo "site ready: $(du -sh site | cut -f1)"
