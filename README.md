# Panchanga-Aware Forecaster (PAF)

Website: https://panchanga-forecaster.netlify.app

Computes the panchangam (tithi, nakshatra, Tamil solar month, amanta lunar month, festivals) from
Sun/Moon longitudes (Meeus series + Lahiri ayanamsa), and measures and forecasts its effect on **real**
Agmarknet flower prices (via CEDA, Ashoka University): Karnataka rose 2011-25, Kerala jasmine
2010-22, Tamil Nadu jasmine 2024-25.

Real-data results: festival day/eve +25-31% in all 3 states; panchanga-only days (Varalakshmi eve,
Amavasai, Aadi Friday) significant; the textbook wedding-muhurtham rule shows no effect. 7-day forecast
on Karnataka rose (1,547 test days, 2016-25): PAF 44.9% MAPE vs 48.2% Gregorian + holidays
(Diebold-Mariano p < 0.001). A calendar-only price-level forecast failed (175% error) and is not used.

| step | command |
|---|---|
| download real prices | `python -m src.fetch_real` |
| calendar check (28 published dates) | `python -m src.validate_calendar` |
| real-data tests | `python -m src.real_experiment` and `python -m src.real_breakdown` |
| real models + site data | `python -m src.real_forecast` |
| use the model | `python predict.py 2026-11-07` / `python predict.py 2025-10-20 --history karnataka_rose` |
| simulation appendix (~7 min) | `python -m src.run_parallel` then `./build_site.sh` |

Model file: `models/paf_real.joblib`. Website: `site/` (static, Netlify).
