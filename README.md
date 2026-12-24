# Treasury Spot & Futures Signals for Intraday CSI 300 Direction and High-Range Risk Alerts

Do lagged Chinese Treasury spot yields or Treasury futures add predictive
information for the CSI 300's intraday (open-to-close) direction, once equity
history and pre-opening official macroeconomic news are already known? And can
the same leakage-controlled framework warn about high-range days?

This repository contains the code, thesis manuscript (LaTeX), research notes,
and summary results for that study. The headline answer is deliberately
unexciting: **no robust incremental direction signal from Treasury spot or
futures was detected**, while a parsimonious equity-plus-opening-state logit
does provide useful high-range-day alerts. Negative results are reported with
the same prominence as positive ones.

> 中文说明见 [README.zh.md](README.zh.md)。

## Design

- **Target:** CSI 300 close strictly above the same day's open.
- **Information sets:** pre-opening baseline `A0` (14 equity-history/calendar
  features + 34 official-news features available before 09:00 Beijing time)
  and post-opening baseline `B0` (`A0` + 4 opening-state features = 52
  features). Treasury spot (15 features) and futures (15 features) blocks are
  added to these baselines; a matched-maturity price-only comparison (5Y/10Y,
  1-day and 5-day changes) is the pre-specified primary contrast.
- **Models:** logit, gradient-boosted trees, TabPFN-v2, and their equal-weight
  ensemble.
- **Evaluation:** 1,000-trading-day rolling window, refit every 21 days;
  609 out-of-sample days (Jul 2023–Dec 2025), with Jul 2024–Dec 2025
  (368 days) as the primary evaluation period and Jul 2023–Jun 2024
  (241 days) as an early benchmark / alert-threshold initialization window.
- **Inference:** paired Brier-score differences with 20-day circular/moving
  block bootstrap (5,000 draws) and 10-day Bartlett HAC intervals.
- **Risk extension:** high-range-day classification (22.3% base rate in the
  primary period) with rolling alert thresholds targeting 10% coverage.

The frozen protocol is in [`src/merged/protocol.json`](src/merged/protocol.json).

## Key results

All numbers below are taken from the archived manuscript and summary files
cited in parentheses; nothing is recomputed for this README.

### Direction forecasting: no confirmed Treasury increment

Post-opening TabPFN-v2, primary 368-day period
(`thesis/manuscript/abstracts.tex`, `thesis/manuscript/merged_values.tex`):

| Contrast (Brier loss difference) | Estimate | 95% interval |
|---|---:|---:|
| Full spot (15) vs no-Treasury baseline `B0` | −0.000607 | [−0.002867, +0.001270] |
| Full futures (15) vs `B0` | +0.000855 | [−0.001200, +0.003738] |
| Primary matched-price contrast, spot − futures | +0.000468 | [−0.000950, +0.001756] |

Every interval spans zero: neither spot yields nor futures deliver a
statistically supported independent direction increment over equity history,
official news, and the opening state. Minimum-detectable-effect calculations
in the manuscript indicate the 368-day sample rules out large gains, so this
is an informative null rather than pure under-powering for big effects.
Pre- vs post-opening increment differences are also near zero.

Diagnostics (same sources): removing five non-stationary spot yield *levels*
improves point estimates for all three models as 10Y yields fell to record
lows in 2024–2025 (covariate shift); futures volume/open-interest features
help TabPFN-v2 only jointly with short-end, volatility, and slope features —
an interaction logit and GBDT do not replicate.

### High-range risk alerts: opening state helps, Treasury does not add

From `results/merged/revision_upgrade/summary.json` and
`thesis/manuscript/tables/rev_high_range_alerts.tex`:

- The 52-feature no-Treasury logit baseline `B0` reaches AUC **0.7323** for
  high-range days. At a 10% target alert rate it flags 41 days, hits 29:
  **precision 70.7%, recall 35.4%** (base rate 22.3%). Adding Treasury
  features brings no statistically confirmed alert improvement.
- Feature ablation: adding 4 opening-state features to 14 equity/calendar
  features raises logit AUC from **0.7304 to 0.7466** and lowers Brier score
  from 0.142493 to 0.135863 (−4.65%); block-bootstrap and HAC 95% intervals
  for the Brier improvement exclude zero. Note this AUC gain is from the
  *opening state*, not from Treasury signals, and the 18-feature ablation
  model is distinct from the 52-feature alert baseline above.
- A simulated de-risking overlay improves 5% left-tail CVaR by about
  52.5 bp (manuscript abstract). This is a simulation without transaction
  costs or liquidity constraints, not a tradable backtest claim.

Run `python3 src/verify_metrics.py` to check the alert/ablation numbers
against the shipped summary JSON.

## Data sources (not redistributed)

No raw or per-day data are included in this repository. Sources used by the
original study, named here for provenance only:

- CSMAR: CSI 300 daily index OHLC (open/high/low/close), ChinaBond Treasury
  yield curve (1Y/3Y/5Y/7Y/10Y), Treasury futures daily records (TF/T/TS),
  and — in the fintech extension — investor-sentiment and index-weight tables.
- National Bureau of Statistics and People's Bank of China official releases
  (PMI, CPI, PPI, GDP, open-market operations, policy communications),
  timestamped to first publication and cut off at 09:00 Beijing time.
- Commercial-media archives were audited but excluded from the main news
  vector because of coverage/timestamp defects (see manuscript appendix).

Licensed exports, per-day panels, per-day predictions, model checkpoints
(including TabPFN-v2 weights), fonts, and reference-paper PDFs are all
excluded. Summary statistics derived from them are in `results/`.

## Reproducing

1. **Verify headline numbers** (no data needed):
   `python3 src/verify_metrics.py`
2. **Inspect summaries:** `results/` holds forecast metrics, paired
   contrasts, alert thresholds, and probe reports as CSV/JSON.
3. **Full rerun** requires your own licensed CSMAR access, a rebuilt official
   news archive with first-publication timestamps, and TabPFN-v2 weights
   under their own licence. Scripts are preserved close to their archived
   form and assume the original project layout; local paths were replaced
   with `<TREASURY_ROOT>` / `<DATA_ROOT>` placeholders that you must point at
   your data root. Original environment (from `docs/final_复现说明.md`):
   Python 3.12, NumPy 1.26.4, SciPy 1.15.3, scikit-learn 1.6.1,
   PyTorch 2.5.1, TabPFN 2.0.9; see `requirements.txt`.
4. **Thesis:** XeLaTeX on `thesis/manuscript/thesis.tex` (Chinese fonts such
   as Songti/Heiti and Times New Roman required, not bundled). The public
   copy omits the student ID and the university wordmark image; the compiled
   merged-thesis PDF is withheld because its cover carries the student ID,
   pending a redacted regeneration. The research-plan PDF in
   `thesis/research_plan/` is included.

## Repository layout

```
src/merged/              primary merged-thesis pipeline (panel, predictions, extensions)
src/news_panel/          official-news panel construction and model fitting
src/revision/            revision analytics (statistical tests, structural targets)
src/fintech_extension/   multi-source extension (futures, sentiment, monitoring figures)
src/probes/              structural baseline, cross-market and news-novelty probes
src/verify_metrics.py    headline-number check against shipped summaries
thesis/manuscript/       merged thesis LaTeX source, tables, figures
thesis/research_plan/    research plan source and PDF
results/                 summary CSV/JSON only (no per-day data)
figures/                 self-made figures (fintech extension, cross-market probe)
docs/                    research notes, reproduction notes, literature reviews (Chinese)
```

Earlier thesis drafts (`thesis_v1`, `thesis_final`, `thesis_revision`,
`thesis_fintech` manuscripts) were deduplicated against the merged
manuscript: their unique code, figures, and summary results are kept, their
superseded manuscript copies are not.

## Limitations

- Daily frequency only; the opening index value is used as the post-opening
  information timestamp without second-level publication evidence, and the
  yield curve is lagged to the latest strictly earlier record because
  historical per-day release times are unavailable.
- Historical rolling out-of-sample evaluation on previously inspected data
  (see `design_status` in the protocol), not a live or pre-registered trial.
- The 2024–2025 yield regime (record-low levels) induces covariate shift;
  level features in particular may not transport across regimes.
- Alert and CVaR numbers are in-sample-threshold simulations over 368 days
  with 82 events; precision/recall have wide sampling uncertainty and no
  trading frictions are modelled.
- TabPFN-v2-specific interactions were not replicated by logit/GBDT and
  should be treated as model-specific until independently reproduced.

## Licence

MIT — see [LICENSE](LICENSE). Proposed licence, pending final confirmation
by the author before public release. Data sources above remain under their
own licences and are not covered by this repository's licence.
