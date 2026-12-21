# Learning to Read Across Firms: Cross-Company Earnings Intelligence

End-to-end empirical research codebase studying **directional information transfer and de-biased causal attribution across corporate earnings disclosures** using 100% public SEC EDGAR filings and chronologically consistent language models (`manelalab/chrono-bert-v1-*`).

## Local MacBook $\leftrightarrow$ Google Colab + Google Drive Workflow

1. **Local MacBook (`< 10 MB` footprint, zero external dependencies required for unit tests):**
   ```bash
   # Run all 12 point-in-time invariance & end-to-end pipeline unit tests locally
   PYTHONPATH=src python3 -m unittest discover -s tests -v
   ```
2. **Package or Push to Google Colab:**
   - Either push this repo to GitHub and set `GIT_REPO_URL` in [notebooks/colab_pipeline.ipynb](file:///Users/dhillo/Garage/financieros/notebooks/colab_pipeline.ipynb), **or** zip the repo (excluding `data/`) into `MyDrive/earnings_readthrough/financieros.zip`:
     ```bash
     zip -r financieros.zip pyproject.toml README.md configs src scripts notebooks tests
     ```
3. **Run on Google Colab + Google Drive ([notebooks/colab_pipeline.ipynb](file:///Users/dhillo/Garage/financieros/notebooks/colab_pipeline.ipynb)):**
   - **Stage 1 (Cells 1–4, CPU or any runtime):** Streams SEC bulk `submissions.zip` + `companyfacts.zip`, downloads & parses `10-K Item 1` and `8-K EX-99.1` releases with automatic 500-filing Drive checkpoints, builds the 10-K competitor graph, fits `M0–M3`, and saves `run1_baseline_bundle.zip` (`< 2 MB`) to Drive.
   - **Stage 2 (Cells 5–7, `A100` or `L4` GPU):** Runs quote-verified `Qwen/Qwen2.5-32B-Instruct-AWQ` (`vLLM`, frozen Sept 2024), trains rolling annual `ChronoBERT-{Y-1}1231` extractors, runs `M4–M6` + 1,000× explanation-shuffle placebo tests, and exports `results_bundle.zip` (`< 15 MB`) to Drive to bring back here for analysis.

## Repository Structure

- `configs/protocol_v1.toml` — Frozen universe, split dates (`2016–2026Q3`), clock buffers, XBRL revenue waterfall, and Colab/GPU settings.
- `src/earnings_readthrough/`
  - `pit_clock.py` — US/Eastern date-safety engine (`Peer = MAX EDGAR acceptance`, `Target = MIN earliest wire/pre-announcement reveal - 1d buffer`).
  - `xbrl_engine.py` — First-reported (`argmin(filed)`) consolidated XBRL quarterly revenue parser + Q4 `FY - 9M_YTD` derivation.
  - `ex99_parser.py` — Form 8-K `EX-99.1` HTML 3-month revenue table, organic/FX bridge, forward guidance, dateline, and entity/number neutering parser.
  - `ingest/` — Bulk SEC zip streamer (`bulk_panel.py`), 10-K Item 1 extractor (`item1_parser.py`), checkpointed async fetcher (`async_filings.py`), and panel assembler (`panel_assembler.py`).
  - `graph/` — Point-in-time 10-K TF-IDF competitor network (`tnic_pit.py`) and `ChronoBERT` paragraph segment router (`segment_router.py`).
  - `nlp/` — Loughran–McDonald sentiment (`sentiment_lm.py`), `vLLM` quote-verified teacher (`teacher_vllm.py`), and rolling `ChronoBERT-{Y-1}1231` student (`student_chronobert.py`).
  - `models/` — IRLS Huber regressor (`linear_huber.py`), `M0–M3` numerical baselines (`baselines.py`), null-space projector (`nullspace.py`), and `M4–M6` transfer gates (`transfer.py`).
  - `eval/` — Quarter-block bootstrap & two-way clustered SEs (`metrics.py`), 5 stress/placebo tests (`stress_tests.py`), and `< 15 MB` bundle exporter (`bundle_exporter.py`).
- `scripts/colab_cli.py` & `notebooks/colab_pipeline.ipynb` — Turnkey Colab + Google Drive runners.
- `tests/` — Point-in-time mutation invariance (`test_pit_invariance.py`) and full synthetic market integration tests (`test_end_to_end_pipeline.py`).
