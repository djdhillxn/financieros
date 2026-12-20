# Phase 0 Empirical Feasibility & Point-in-Time Audit Report (Exit Gate 1: PASSED)

- **Protocol ID:** `earnings_readthrough_v1` ([configs/protocol_v1.toml](file:///Users/dhillo/Garage/financieros/configs/protocol_v1.toml))
- **Audit Script:** [scripts/run_phase0_audit.py](file:///Users/dhillo/Garage/financieros/scripts/run_phase0_audit.py)
- **Saved Manifests:**
  - [data_manifests/phase0_summary_metrics.json](file:///Users/dhillo/Garage/financieros/data_manifests/phase0_summary_metrics.json)
  - [data_manifests/phase0_firm_quarters.json](file:///Users/dhillo/Garage/financieros/data_manifests/phase0_firm_quarters.json)
  - [data_manifests/phase0_certified_pairs.json](file:///Users/dhillo/Garage/financieros/data_manifests/phase0_certified_pairs.json)

---

## 1. Headline Certification Metrics

| Metric | Target Hurdle (Exit Gate 1) | Realized Phase 0 Result | Status |
| :--- | :--- | :--- | :--- |
| **Firms $\times$ Seasons Audited** | $\ge 30$ firm-quarters | **60 firm-quarters** (20 firms $\times$ 3 quarters across 5 sectors) | **PASS** |
| **Form 8-K (`Item 2.02`) + `EX-99.1` Coverage** | $\ge 90\%$ | **60 / 60 (100.0%)** | **PASS** |
| **3-Month `EX-99.1` Table vs. First-Reported XBRL Dollar Revenue Reconciliation ($\le 0.5\%$)** | $\ge 98\%$ | **60 / 60 (100.0%)** *(max diff `0.0144%` on `LUV 2024Q4` due to \$1M YTD rounding)* | **PASS** |
| **3-Month `EX-99.1` Table vs. XBRL YoY Growth Reconciliation ($\le 0.25\text{ pp}$)** | $\ge 98\%$ | **60 / 60 (100.0%)** *(0 mismatches $> 0.25\text{ pp}$)* | **PASS** |
| **Certified Actionable `(Peer -> Target)` Pairs** | Balanced across sectors & post-cutoff | **72 certified pairs** (`25` in `2024Q2`, `25` in `2024Q4`, `22` in post-cutoff `2025Q2`) | **PASS** |
| **Local Disk Footprint** | $< 45.0\text{ MB}$ | **`7.15 MB`** (gzip-cached raw JSON + HTML filings) | **PASS** |
| **Automated Leakage CI (`test_pit_invariance.py`)** | 100% pass | **6 / 6 unit tests passing (`0.003s`)** | **PASS** |

---

## 2. Empirical Validation of Our Core Architectural Hypotheses

1. **Why the Dual `EX-99.1` Table + XBRL Engine Is Mandatory for Q4:**
   - Across `2024Q2` and `2025Q2`, the median lag from Form 8-K (`Item 2.02`) to Form 10-Q XBRL was **`1.0` day** (max **`13` days**).
   - Across `2024Q4`, the median lag from Form 8-K (`Item 2.02`) to Form 10-K XBRL jumped to **`8.0` days**, reaching **`37` days** (`UAL`: 8-K on `2025-01-21`, 10-K on `2025-02-27`; `DAL`: 8-K on `2025-01-10`, 10-K on `2025-02-11`).
   - Furthermore, **100% of Q4 10-K filings omitted standalone 3-month Q4 XBRL tags**, requiring our `FY - Q3_9M_YTD` derivation—which reconciled **20 / 20 (100%)** against the as-announced 3-month Q4 income statement tables in `EX-99.1`.
2. **Real-World Pre-Announcement Catch (`ISRG` at J.P. Morgan Healthcare Conference):**
   - On **January 15, 2025**, Intuitive Surgical (`ISRG`) filed a preliminary Q4 revenue pre-announcement `8-K Item 2.02` ahead of the J.P. Morgan Healthcare Conference, 8 days before its full Q4 earnings release on **January 23, 2025**.
   - When Abbott (`ABT`) reported on **January 22, 2025**, a naive filing-timestamp pipeline would have treated `ISRG` (reporting Jan 23) as an unannounced target. Our Asymmetric Four-Clock resolved `ISRG`'s `earliest_reveal_et = 2025-01-15T00:00:00-05:00` (`prelim_8k_date_00et`) and automatically **blocked** the leaked `ABT -> ISRG` pair.
3. **Four Real-World HTML Table Edge Cases Discovered & Hardened During Phase 0:**
   - *Outer `(In thousands)` Document Captions (`DDOG`, `HUBS`, `CMG`, `WEN`):* Scale headers placed in prose above `<table>` rather than inside `<th>` rows.
   - *Split-Cell Percentage Columns (`SYK`):* `['11.1', '%']` split across adjacent `<td>` tags.
   - *Combined Title Headers (`SYK`):* `"For the Three and Six Months Ended June 30"` appearing above `"Three Months | Six Months"` column headers.
   - *Sequential-Quarter Semiconductor Tables (`ON`) & Common-Size Restaurant Columns (`CMG`):* `['Q2 2024', 'Q1 2024', 'Q2 2023']` ordering and `100.0` (`% of revenue`) columns.

---

## 3. Sample Certified Spillover Pairs Across the Five Core Sectors

| Sector | Quarter (Split) | Early Peer ($t_j$ ET) | Peer YoY | Freeze $\tau$ | Target (Earliest Reveal) | Target YoY | Lead |
| :--- | :--- | :--- | :---: | :---: | :--- | :---: | :---: |
| **Airlines** | `2024Q2` (`hist_test`) | `DAL` (`2024-07-11 06:30`) | `+6.93%` | `2024-07-12` | `UAL` (`2024-07-17`) | `+5.70%` | `5.7d` |
| **Airlines** | `2024Q2` (`hist_test`) | `UAL` (`2024-07-17 16:00`) | `+5.70%` | `2024-07-18` | `AAL` (`2024-07-25`) | `+1.99%` | `7.3d` |
| **Semiconductors** | `2024Q2` (`hist_test`) | `TXN` (`2024-07-23 16:03`) | `-15.65%` | `2024-07-24` | `ON` (`2024-07-29`) | `-17.15%` | `5.3d` |
| **Semiconductors** | `2024Q2` (`hist_test`) | `TXN` (`2024-07-23 16:03`) | `-15.65%` | `2024-07-24` | `AMD` (`2024-07-30`) | `+8.88%` | `6.3d` |
| **Enterprise Software** | `2025Q2` (`post_cutoff`) | `NOW` (`2025-07-23 16:11`) | `+22.38%` | `2025-07-24` | `DDOG` (`2025-08-07`) | `+28.12%` | `14.3d` |
| **Retail / QSR** | `2024Q2` (`hist_test`) | `CMG` (`2024-07-24 16:11`) | `+18.22%` | `2024-07-25` | `MCD` (`2024-07-29`) | `-0.12%` | `4.3d` |
| **MedTech** | `2024Q2` (`hist_test`) | `ISRG` (`2024-07-18 16:03`) | `+14.47%` | `2024-07-19` | `BSX` (`2024-07-24`) | `+14.48%` | `5.3d` |
