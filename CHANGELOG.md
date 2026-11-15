# Changelog

## 1.1 (2026-11-15)

- **Longer range.** The date lookup and the price-pressure calendar now run to 2030 (previously 2027). The rows,
  effects, backtest and `real.json` for 2024–27 are byte-identical to 1.0. Only the 2028–30 rows are new.
- **Next 14 days.** A new section shows the panchangam and price pressure for the two weeks from today. Clicking a
  date opens its full panchangam.
- **Shareable dates.** The lookup updates the address to `#date=YYYY-MM-DD`, and a "Copy link" button copies it.
- **Calendar export.** A `.ics` file of the special days for the selected year or month, made in the browser.
- **Multiple-testing check.** The effects table gains Benjamini–Hochberg q-values and a "survives correction"
  column. 5 of the 6 used effects survive; Aadi Friday (q = 0.10) does not, and the page says so.
- **Tests.** 10 pytest tests cover:
  - the ayanamsa
  - known new and full moons
  - tithi and nakshatra ranges
  - Pongal
  - the calendar-validation floor
  - the BH helper
  - site-data consistency, where each pressure value equals the sum of its named effects
  - no external requests
- **Repo.** `requirements.txt` with pinned versions, `.gitignore`, README and changelog.
- **Festival rules unchanged.** The 3 one-day misses were looked at. Fixing them would have meant fitting rules to
  the 28 test dates, so they are left alone and documented.
