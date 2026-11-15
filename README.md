# Panchanga-Aware Forecaster (PAF)

**Live:** https://panchanga-forecaster.netlify.app

Flower prices in South India jump on festival and temple days that follow the Moon, so they fall on a different
Gregorian date every year. PAF computes the panchangam (tithi, nakshatra, Tamil solar month, amanta lunar month,
festivals) from Sun and Moon longitudes (Meeus series plus the Lahiri ayanamsa), for any date. It then measures and
forecasts the effect on **real** Agmarknet flower prices (via CEDA, Ashoka University): Karnataka rose 2011–25, Kerala
jasmine 2010–22 and Tamil Nadu jasmine 2024–25.

## Real-data results

- **Festivals:** prices on a festival day or its eve are 25–31% above the local level, in all 3 states.
- **Panchanga-only days:** Varalakshmi eve, Amavasai and Amavasai eve are significant and survive a
  Benjamini–Hochberg multiple-testing correction. Aadi Friday is significant at p < 0.05 but does **not** survive
  the correction (q = 0.10).
- **Muhurtham:** the textbook wedding-muhurtham rule shows **no** price effect.
- **7-day forecast** on Karnataka rose (1,547 test days, 2016–25): PAF has 44.9% MAPE vs 48.2% for Gregorian
  plus holidays (Diebold–Mariano p < 0.001).
- **Dropped:** a calendar-only price-*level* forecast failed (175% error) and is not used.
- **Calendar check:** 25 of 28 published Tamil Nadu festival dates match exactly, and all 28 are within 1 day.

## Website features

- the next 14 days from today
- a date lookup for 2024–2030, with a shareable `#date=YYYY-MM-DD` link
- a 2026–2030 price-pressure calendar, with a `.ics` export for Google, Apple or Outlook calendars
- the measured effects, with p- and q-values
- the real backtest
- a labelled simulation appendix

Everything runs in the browser, with no external scripts, fonts or analytics.

## Commands

| Step | Command |
|---|---|
| Install | `pip install -r requirements.txt` |
| Tests | `python -m pytest -q` |
| Download real prices | `python -m src.fetch_real` |
| Calendar check (28 published dates) | `python -m src.validate_calendar` |
| Real-data tests | `python -m src.real_experiment` and `python -m src.real_breakdown` |
| Real models + site data | `python -m src.real_forecast` |
| Rebuild everything the site serves (~2 min) | `./build_site.sh` |
| Use the model | `python predict.py 2026-11-07`, or `python predict.py 2025-10-20 --history karnataka_rose` |
| Simulation appendix (~7 min) | `python -m src.run_parallel`, then `./build_site.sh` |
| Preview the site | `python -m http.server 8612 --directory site` |

- **Model file:** `models/paf_real.joblib`.
- **Website:** `site/` (static, Netlify).
- **Last year shown:** `LAST_YEAR` in `src/export_site.py`.

## Limits

- **Coverage gaps:** Agmarknet state averages have gaps (Kerala reports about 90 days a year).
- **Tamil Nadu:** the series is only 16 months long, and no model beats the last observed price on it.
- **Festival dates:** 3 of the 28 checked dates are 1 day off. These are cases where a tithi or star starts in the
  afternoon and published calendars follow a local custom that one fixed rule does not capture.
- **Simulated prices:** the simulation appendix uses simulated prices and is not a real-world result.
