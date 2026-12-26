# Learning to Read Across Firms: Directional Information Transfer from Corporate Earnings Disclosures

End-to-end empirical financial economics & NLP research codebase studying **whether management explanations accompanying early-reporting peer financial surprises improve out-of-sample forecasts of competitors' subsequently disclosed quarterly revenue growth** (`H1`) and **whether shared-demand surprises carry a more positive transfer slope than competitive-gain surprises** (`H2`), built 100% on public point-in-time SEC EDGAR filings.

---

## Where things live

| File in `src/earnings_readthrough/` | What it does |
| --- | --- |
| `config.py` | Study settings from `configs/*.toml` |
| `clock.py` | SEC filing calendar, and what was known when |
| `edgar.py` | Downloads from the SEC, with checkpoints |
| `filings.py` | Filing HTML to text, tables and dates, and the 10-K business section |
| `revenue.py` | Revenue growth from press-release tables and XBRL |
| `universe.py` | Which companies are in the study each quarter |
| `peers.py` | Which companies sell similar products |
| `panel.py` | The forecast rows, and why any row was dropped |
| `masking.py` | Hides names, dates and numbers in the text |
| `evidence.py` | The reasons a release states, found with word rules |
| `text_models.py` | FinBERT, ChronoBERT and the large language model (graphics card) |
| `annotation.py` | Review sheets for people, and their scoring |
| `gates.py` | The four checks before the test years are opened |
| `models.py` | Forecasts after the first similar company reports |
| `all_peers_models.py` | Forecasts from every similar company that has reported |
| `evaluation.py` | Errors and significance tests |
| `hypothesis_tests.py` | Tests that could prove the first-peer result wrong |
| `all_peers_tests.py` | Tests that could prove the all-peers result wrong |
| `report.py` | Tables, figures, the interactive page and the results zip |
| `cli.py` | The commands below |

`tests/fake_sec.py` is a made-up SEC with a known answer. `tests/test_full_pipeline.py` runs the real commands on it.

---

## Protocol V2 Architecture (`configs/protocol_v2.toml`)

1. **Survivorship-Free Industrial Cohort & Attrition Conservation (`SIC 35–38`, `2011–2026`):**
   - Full 2-digit U.S. GAAP USD calendar-fiscal-year industrial groups (`35` Industrial Machinery, `36` Electronic & Electrical Equipment, `37` Transportation Equipment, `38` Instruments & Medical Products), corporate-family deduplication, and exact population-at-risk tracking (`CohortFlowLedger`).
2. **Vintage-Hardened Accounting & SEC EDGAR Business-Day Clock (`first_peer_plus_1bd`):**
   - First-filed (`argmin(filed)`) quarterly revenue and comparative prior-year base tracking, discontinued-operations recast denominator wedge detection (e.g., Terex Q3 2019 `9.84 pp` wedge), multi-exhibit/conference-call-notice screening, `EX-99` vs. `10-Q/10-K` reconciliation (`0.50%` / `0.25 pp`), `17:30 ET` EDGAR dissemination roll, and deterministic next-EDGAR-business-day forecast cutoffs ($\tau_{i,q}$) with zero ex-post primary peer substitution.
3. **18-Month Anonymized Unigram+Bigram `10-K Item 1` Peer Network:**
   - Strips issuer names and tickers before TF-IDF unigram+bigram cosine similarity, enforces an 18-month (`548`-day) 10-K freshness cap frozen at quarter close, locks top-5 within-`SIC2` rivals, and exports 60 blind development pairs for rivalry review.
4. **Scoped 3-Sentence Window Attribution Engine (`D, C, F`) & Pre-2022 Frozen Encoder Heads:**
   - Exact `[char_start, char_end]` 3-sentence segmentation (`prose[char_start:char_end] == verbatim_span`) excluding safe-harbor notices (`TXN`), share buybacks (`LUV`), and forward guidance / non-sales expenses (`DAL`); clause-localized offsetting-driver polarity (Caterpillar Q3 2019); CIK-disjoint `1,200 / 250 / 100` annotation workflow; and frozen pre-2022 `FinBERT` (`5b0dae1`) / `ChronoBERT-20201231` window heads with zero test-time teacher dependencies.
5. **Single-Stage Cumulative Revision Ladder (`Z -> P -> O -> N -> N_GBT -> A -> G`) & Signed QC Gates:**
   - Jointly refitted `5.0 pp` mean-loss ridge Huber regression on $r_{i,q} = g_{i,q} - b_{i,q}$ with training-fold p1/p99 pre-product winsorization, one common penalty $\lambda^* \in \{0.001, 0.01, 0.1, 1.0\}$ locked on `Model A` (`2020–2021` validation), depth-3 `N_GBT` nonlinear numerical challenger, matched-DOF `G_capacity` control, and Pre-Test QC Gates 1–4 (with automatic `drop C -> s * D only` contingency before unsealing `2022–2025`).
6. **Fixed-$b$ HAR, Panel EPA, Predetermined Challenges 01–03, Interactive HTML Inspector & Paper Package:**
   - 2-quarter and 4-quarter circular block bootstrap CIs, demeaning-unbiased Fixed-$b$ Bartlett Qu–Timmermann–Zhu (2024) Panel EPA test (invariant to firm fixed effects), Lazarus–Lewis–Stock–Watson (2018) Equal-Weighted Cosine (`EWC`) HAR, equal-quarter-weighted ($w_{i,q} = \frac{1}{Q N_q}$) 3-way `(Target, Source, Quarter)` clustered SEs, Challenge 01 within-`(SIC2, Quarter)` joint `A & G` source shuffle (`movable_source_fraction` & permutation-entropy audit, zero cross-industry merging), Challenge 02–03 sensitivities, distinct-source `H2a`/`H2b` counterfactual transfer slopes, standalone vector SVG/PNG plots, 2 detailed failure cases, `docs/ANNOTATION_GUIDE_V2.md`, `reproducibility_manifest.json`, and zero-server `interactive_readthrough_inspector.html`.

---

## Quickstart (Zero-Dependency Local MacBook & Google Colab)

```bash
# 1. Run every test. Without extra packages this takes seconds. With the data libraries (`pip install -e ".[core]"`)
#    it also runs both studies start to finish on a made-up SEC with a known answer, which takes about two minutes.
PYTHONPATH=src python3 -m unittest discover -s tests -v

# 2. Run live SEC EDGAR historical pilot audit (Caterpillar, Terex, Allison, Delta/United, SIC 35-38)
#    and generate results/pilot_v2/interactive_readthrough_inspector.html
PYTHONPATH=src python3 scripts/run_pilot_audit.py

# 3. Run full-panel Protocol V2 workflow on Google Colab + Google Drive (auto-uses default_start_year = 2011)
PYTHONPATH=src python3 -m earnings_readthrough.cli --config configs/protocol_v2.toml ingest-panel
PYTHONPATH=src python3 -m earnings_readthrough.cli --config configs/protocol_v2.toml fetch-filings
PYTHONPATH=src python3 -m earnings_readthrough.cli --config configs/protocol_v2.toml export-v2-annotations
# -> Complete human Gate 1-3 & blind window CSV sheets per docs/ANNOTATION_GUIDE_V2.md
PYTHONPATH=src python3 -m earnings_readthrough.cli --config configs/protocol_v2.toml train-v2-window-encoder
PYTHONPATH=src python3 -m earnings_readthrough.cli --config configs/protocol_v2.toml evaluate-v2-qc-gates
PYTHONPATH=src python3 -m earnings_readthrough.cli --config configs/protocol_v2.toml --permutations 500 run-v2-sealed-eval
PYTHONPATH=src python3 -m earnings_readthrough.cli --config configs/protocol_v2.toml archive-prospective-forecasts
```
