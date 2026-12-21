# Learning to Read Across Firms: Cross-Company Earnings Intelligence

End-to-end empirical research codebase studying **directional information transfer and de-biased causal attribution across corporate earnings disclosures** using 100% public SEC EDGAR filings and chronologically consistent language models (`manelalab/chrono-bert-v1-*` and frozen `Qwen/Qwen2.5-32B-Instruct-AWQ`).

## Local MacBook $\leftrightarrow$ Google Colab + Google Drive Workflow

1. **Local MacBook (`~10 MB` footprint, zero external dependencies required for unit tests):**
   ```bash
   # Run all point-in-time invariance, parser, graph, tuning, and falsification unit tests locally
   PYTHONPATH=src python3 -m unittest discover -s tests -v
   ```
2. **Package or Push to Google Colab:**
   - Either push this repo to GitHub and set `GIT_REPO_URL` in [notebooks/colab_pipeline.ipynb](file:///Users/dhillo/Garage/financieros/notebooks/colab_pipeline.ipynb), **or** zip the repo (excluding `data/`) into `MyDrive/earnings_readthrough/financieros.zip`:
     ```bash
     zip -r financieros.zip pyproject.toml README.md configs src scripts notebooks tests
     ```
3. **Run on Google Colab + Google Drive ([notebooks/colab_pipeline.ipynb](file:///Users/dhillo/Garage/financieros/notebooks/colab_pipeline.ipynb)):**
   - **Stage 1 (Cells 1–4, CPU or any runtime):** Streams SEC bulk `submissions.zip` + `companyfacts.zip`, downloads & parses `10-K Item 1` and `8-K EX-99.1` releases with automatic 500-filing Drive checkpoints (retrying transient HTTP blips automatically), builds monthly point-in-time 10-K competitor graphs across both canonical clocks (`pre_target_3d` and `first_peer_plus_1d`), tunes & fits `M0–M3`, and saves Zstd Parquet flat tables plus `run1_baseline_bundle.zip` (`< 2 MB`) to Drive.
   - **Stage 2 (Cells 5–8, `A100` or `L4` GPU):** Runs guided-JSON quote-verified `Qwen/Qwen2.5-32B-Instruct-AWQ` (`vLLM`, frozen Sept 2024), trains rolling annual `ChronoBERT-{Y-1}1231` extractors (`fp32` master weights + `bf16` autocast, per-channel class weights, length-sorted `2048`-token batches, compact `float16` `.npz` embeddings), evaluates the 9-model ladder (`M0..M4`, `M5_dict`, `M5_core`, `M5_full`, `M6`), runs `< 15s` vectorized 1,000× explanation shuffles + true out-of-sector re-fitted `LOSO` + `F6` pre- vs. post-cutoff look-ahead decomposition, and exports `results_bundle.zip` (`< 15 MB`, including `RESULTS_SUMMARY.md` and all 4 PNG figures) to Drive.

## Repository Structure

- `configs/protocol_v1.toml` — Frozen universe, split dates (`2016–2026Q3`), clock buffers, XBRL revenue waterfall, and Colab/GPU settings.
- `src/earnings_readthrough/`
  - `pit_clock.py` — US/Eastern asymmetric four-clock validator (`Peer = MAX EDGAR acceptance`, `Target = MIN earliest wire/pre-announcement reveal - 1d buffer`).
  - `xbrl_engine.py` — First-reported (`argmin(filed)`) consolidated XBRL quarterly revenue parser + Q4 `FY - 9M_YTD` derivation.
  - `entity_neuterer.py` — Deterministic brand, nickname, apostrophe, peer gazetteer (`[OTHER_FIRM]`), executive (`[EXEC]`), wire city (`[CITY]`), URL/email, date, and number masker.
  - `ex99_parser.py` — Form 8-K `EX-99.1` prose-vs-table separator, 3-month GAAP revenue table matcher (`60/60` live audit), organic/constant-currency bridge, and Q-ahead guidance extractor.
  - `ingest/` — Bulk SEC zip streamer (`bulk_panel.py`), 10-K Item 1 extractor (`item1_parser.py`), retry-safe checkpointed async fetcher (`async_filings.py`), and monthly-graph flat-table panel assembler (`panel_assembler.py`).
  - `graph/` — Point-in-time 10-K TF-IDF competitor network with `scipy.sparse` fast-path and `tnic_hhi` concentration (`tnic_pit.py`) + `ChronoBERT` paragraph segment router (`segment_router.py`).
  - `nlp/` — Loughran–McDonald sentiment (`sentiment_lm.py`), zero-LLM phrase-rule DEACS benchmark (`dictionary_deacs.py`), `vLLM` quote-verified teacher (`teacher_vllm.py`), and rolling `ChronoBERT-{Y-1}1231` student (`student_chronobert.py`).
  - `models/` — IRLS Huber regressor (`linear_huber.py`), validation-locked `M0–M3` baselines (`baselines.py`), null-space projector (`nullspace.py`), and validation-locked `M4 / M5_dict / M5_core / M5_full / M6` transfer gates (`transfer.py`).
  - `eval/` — Quarter-block bootstrap, two-way clustered SEs, directional revision hit rates & HHI splits (`metrics.py`), 6 stress/placebo/look-ahead tests (`stress_tests.py`), and 4-figure `< 15 MB` bundle exporter (`bundle_exporter.py`).
- `scripts/colab_cli.py` & `notebooks/colab_pipeline.ipynb` — Turnkey Colab + Google Drive runners.
- `tests/` — Point-in-time mutation invariance & parser tests (`test_pit_invariance.py`) and full synthetic market, graph, tuning, and falsification integration tests (`test_end_to_end_pipeline.py`).
