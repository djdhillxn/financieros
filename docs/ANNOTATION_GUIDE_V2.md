# Protocol V2 Outcome-Blind Financial Attribution & Pre-Test QC Annotation Guide

This guide specifies the pre-registered human annotation and pre-test quality-control protocol for **Learning to Read Across Firms: Directional Information Transfer from Corporate Earnings Disclosures** (`configs/protocol_v2.toml`). All annotation and quality-control sheets are completed strictly **before** unsealing the `2022–2025` (`16`-quarter) historical evaluation split.

---

## 1. Blinding, Issuer Disjointness & Temporal Isolation

1. **Pre-2022 Corpus Restriction:** All NLP training (`1,200` windows, `2011–2016`), threshold-selection development (`250` windows, `2017`), and independent release-level audit (`100` complete releases + `20` dual-reader overlap subset, `2018–2019`) items are drawn strictly from pre-2020 SEC `Form 8-K` Exhibit 99 earnings disclosures.
2. **Strict CIK Disjointness:** An issuer (`CIK`) appearing in any one of `{train_windows, dev_windows, audit_releases}` is physically excluded from the other two splits so classification heads cannot memorize company boilerplate.
3. **Outcome-Blind & De-Identified Presentation:**
   - The reporting company's name, historical names, brand aliases, and ticker are replaced by `[ISSUER]`; universe peers are replaced by `[PEER_ENTITY]`; dates and standalone calendar years are masked.
   - Annotators are **never** shown subsequent peer revenue outcomes, stock returns, or model-relative revenue surprises ($s_{j,q} = g_{j,q} - b_{j,q}$).

---

## 2. Scope Eligibility Filter (Current-Quarter Top-Line Sales Only)

Each candidate window consists of a center sentence plus up to one preceding and one following sentence (`3`-sentence window) anchored by exact character offsets `[char_start, char_end]` into the cleaned Exhibit 99 narrative.

Mark a window as **in-scope (`in_scope_current_quarter_sales = 1`)** if and only if the center sentence discusses **realized current-quarter consolidated or major operating-segment revenue / net sales / customer volume performance**.

Exclude (`in_scope_current_quarter_sales = 0`) windows whose center sentence discusses:
- **Forward Guidance & Outlook:** Next-quarter or full-year expectations, targets, or management forecasts (e.g., *"For the third quarter we expect revenue of..."*).
- **Non-Sales Cost, Margin, Tax, or Capital-Return Lines:** Fuel expense, SG&A, R&D, restructuring charges, effective tax rates, EPS-only bridge items, dividends, or share repurchases / ASR programs.
- **Standalone Multi-Quarter YTD or Historical Prior-Year Recaps:** Nine-month / full-year totals when Q1–Q3 standalone figures exist, or flashbacks to events in prior fiscal years (note: standard year-over-year comparisons such as *"up 12% from the same period in 2018"* ARE valid current-quarter statements).
- **Boilerplate & Methodology Sections:** Safe-harbor forward-looking disclaimers, *"About [Company]"* descriptions, conference-call dial-in notices, and Non-GAAP reconciliation methodology definitions.

---

## 3. Multi-Label Attribution Taxonomy (`D`, `C`, `F`, `Other / Unclear`)

Multiple labels may coexist within the same window or release (`D_label`, `C_label`, `F_label` $\in \{0, 1\}$), because management frequently attributes revenue performance to several reinforcing or offsetting economic forces.

| Label | Economic Category | Qualifying Verbatim Evidence | Strict `"DO NOT INFER"` Boundary (Proposal Page 6) |
| :---: | :--- | :--- | :--- |
| **`D`** | **Shared End-Market Demand** | Explicit statements about broader customer, end-market, sector, or macro demand conditions (e.g., *"stronger construction activity across North America"*, *"broad-based semiconductor inventory correction across industrial customers"*, *"end-user demand increased"*). | **Do NOT** assign `D` merely because the issuer's own sales, bookings, or backlog rose/fell without an explicit statement tying that movement to customer or end-market demand. |
| **`C`** | **Competitive Developments** | Explicit statements about market-share gains or losses, customer switching, competitive wins/displacement, or competitor pricing pressure (e.g., *"gained market share across key accounts"*, *"customers switched from competing legacy platforms"*). | **Do NOT** assign `C` to generic praise of own products (*"new product launch drove strong growth"*, *"industry-leading portfolio"*) unless competitive share shift or customer displacement is stated explicitly. |
| **`F`** | **Firm-Specific Developments** | Idiosyncratic operational, capacity, timing, M&A/divestiture, or channel events specific to the issuer (e.g., *"temporary production disruption at our Michigan facility"*, *"dealers reduced their inventories"*, *"shipment timing shifted between quarters"*, *"acquisition/divestiture impact"*). | **Do NOT** assign `F` to industry-wide supply or demand shocks explicitly described as affecting the broader market. |
| **None (`0,0,0`)** | **Other / Unclear / Unattributed** | Pure numerical recitation without causal explanation, pure foreign-exchange translation without underlying operational cause, or ambiguous commentary. | Distinct from missing/corrupt documents (`document_missing_or_corrupt = 1`); valid unattributed releases remain in the panel with `(D, C, F) = (0, 0, 0)`. |

---

## 4. Clause-Targeted Directionality (`+1 / -1`) & Offsetting Secondary Drivers

For every active label $L \in \{D, C, F\}$ (`L_label = 1`), assign **clause-targeted polarity** `L_dir` $\in \{+1, -1\}$ reflecting whether that specific driver pushed the issuer's current-quarter revenue **up (`+1`)** or **down (`-1`)**:

- **Compound Offsetting Sentences (e.g., Caterpillar Q3 2019):**
  > *"Our volumes declined as dealers reduced their inventories, and end-user demand, while positive, was lower than our expectations."*
  - Clause 1 (*"volumes declined as dealers reduced their inventories"*): `F_label = 1`, `F_dir = -1`.
  - Clause 2 (*"end-user demand, while positive..."*): `D_label = 1`, `D_dir = +1`.
  - When aggregating to the release level against a negative headline revenue change, an expansionary secondary driver (`D_dir = +1` against declining headline sales) is recorded under `has_offsetting_driver = 1` (`offsetting_D_score > 0`) and **must not** amplify the negative headline surprise under `D_score`.

---

## 5. Pre-Test Quality-Control Audit Sheets (Gates 1, 2 & 3)

1. **Gate 1 (`filing_timing_audit_100_dev.csv`):** Verify on `100` random development events (plus recast/sign-divergent edge cases) against original SEC EDGAR filings that (a) current and year-ago GAAP revenues match first-filed figures (`>= 98%` accuracy) and (b) `source_available_et <= forecast_tau_et < target_earliest_reveal_et` (`0` timing violations).
2. **Gate 2 (`blind_peer_rivalry_60.csv`):** Review `60` blinded development `(target, primary_source)` pairs using their point-in-time `Form 10-K Item 1` summaries and mark `human_shared_market_valid_0_1 = 1` iff both firms compete in overlapping product or customer markets (`>= 45/60` required).
3. **Gate 3 (`audit_100_releases_blind.csv` & `audit_20_second_reader_blind.csv`):** Independently annotate `100` complete `2018–2019` releases (`20` dual-read for Cohen's $\kappa$). Each active conditional channel (`D`, `C`) requires `>= 20` true positives, precision `>= 0.75`, and `>= 50` positive estimation-period disclosures. If `C` fails while `D` passes, `C` is dropped from `Model G` (`s * D` only) and `H2` is withheld **before** opening `2022–2025`. If `D` fails, language claims halt and only extraction + numerical results are reported.
