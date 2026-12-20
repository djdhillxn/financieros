# Learning to Read Across Firms: Cross-Company Earnings Intelligence

Point-in-time empirical research pipeline studying **directional information transfer and de-biased causal attribution across corporate earnings disclosures** (Project 01).

## Design Principles

1. **Asymmetric Four-Clock Point-in-Time Discipline:** Peer news is eligible only at or after its SEC EDGAR Form 8-K (`Item 2.02`) `acceptanceDateTime` (upper bound), while a target firm is forecastable only prior to the minimum of its 8-K acceptance, event `reportDate`, parsed Item 2.02 press-release issue date, Exhibit 99.1 dateline, any preliminary 8-K, and Form 10-Q/10-K acceptance minus a 1-day safety buffer.
2. **As-First-Reported XBRL + Exhibit 99.1 Financial Engine:** Avoids SEC `companyfacts` `"frame"` comparative restatement leakage via `argmin(filed)` selection, handles the 2018 ASC 606 revenue-concept break, derives standalone Q4 3-month revenue via `FY - Q3_9M_YTD`, and parses as-announced Form 8-K Exhibit 99.1 revenue tables so January Q4 announcements are usable weeks before February 10-K filings.
3. **Three-Layer LLM Look-Ahead Defense:** Combines entity/date/numeric neutering (Engelberg et al., 2026), span-grounded extraction from pre-cutoff frozen weights, annual vintage `manelalab/chrono-bert-v1-{Y-1}1231` student models (He et al., 2025), and a 7-quarter prospective post-cutoff holdout (`2025Q1–2026Q3`).
4. **Lightweight Local / Cluster-Scalable Split:** Core ingestion, clock verification, XBRL/HTML parsing, and leakage CI (`tests/test_pit_invariance.py`) run in zero-dependency Python 3.11+ (`< 50 MB` local footprint), while bulk panel assembly and GPU training (`ChronoBERT` + `vLLM`) install via `uv sync --extra core --extra gpu` on cluster/cloud GPUs.

## Quickstart (Local Phase 0 Verification & Audit)

```bash
# 1. Run automated point-in-time invariance & XBRL/clock unit tests
PYTHONPATH=src python3 -m unittest discover -s tests -v

# 2. Run the live 5-sector SEC EDGAR Phase 0 feasibility & timestamp audit (< 30 MB cache)
PYTHONPATH=src python3 scripts/run_phase0_audit.py
```

## Repository Layout

- `configs/protocol_v1.toml` — Pre-registered splits, universe filters, clock rules, XBRL waterfall, and DEACS schema.
- `src/earnings_readthrough/`
  - `config.py` — Typed frozen protocol loader.
  - `pit_clock.py` — Asymmetric Four-Clock validator and peer-to-target pair eligibility engine.
  - `xbrl_engine.py` — As-first-reported consolidated quarterly XBRL parser (`argmin(filed)` + Q4 `FY - 9M_YTD`).
  - `ex99_parser.py` — Exhibit 99.1 dateline, Item 2.02 issue date, headline/table revenue, organic wedge, guidance, and entity/number neutering parser.
  - `edgar_client.py` — Rate-limited, gzip-cached SEC EDGAR client with hard local disk-budget enforcement.
  - `deacs_schema.py` — 7-channel DEACS attribution data structures and span-faithfulness verifier.
  - `wrds_adapter.py` — Optional WRDS (`Compustat` / `I/B/E/S` / `CRSP`) integration interfaces.
- `scripts/run_phase0_audit.py` — Live 5-sector SEC EDGAR audit across 20+ bellwethers and followers (`2024Q2`, `2024Q4`, `2025Q2`, `2026Q2`).
- `tests/test_pit_invariance.py` — Time-travel mutation invariance and restatement-leakage unit tests.
- `data_manifests/` — Saved Phase 0 audit ledger, SHA-256 accession manifest, and sector coverage metrics.
