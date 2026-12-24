# Protocol V2 Live SEC EDGAR Historical Pilot Audit Report

- **Protocol:** `earnings_readthrough_v2` (`SIC 35–38` + Named Proposal Worked Examples)
- **Records Audited:** `17` | **Live Actionable Next-BD Trigger Events:** `8`
- **Exact `[char_start:char_end]` Span Verification:** `100% (17/17)`
- **Safe-Harbor Boilerplate Leaks:** `0` | **Local Cache Footprint:** `8.3 MB / 45.0 MB`
- **Interactive HTML Inspector:** `results/pilot_v2/interactive_readthrough_inspector.html`

## Audited Historical Filings Summary

| Ticker | Quarter | 8-K Accession | Reported YoY (pp) | Baseline b (pp) | Surprise s (pp) | Recast Wedge (pp) | Recon Status | Windows (Elig/Tot) | D / C / F (Offset) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `CAT` | `2019Q3` | `0000018230-19-000266` | -5.57 | +3.00 | -8.57 | 0.00 | `ex99_reconciled_with_xbrl` | 36/137 | 0.00 / 0.00 / 0.00 (`True`) |
| `TEX` | `2019Q3` | `0000097216-19-000220` | -6.75 | +4.30 | -11.05 | 9.84 | `ex99_reconciled_with_xbrl` | 5/47 | 0.00 / 0.00 / 0.00 (`False`) |
| `ALSN` | `2019Q2` | `0001193125-19-208723` | +3.66 | +1.81 | +1.85 | 0.00 | `ex99_reconciled_with_xbrl` | 17/113 | 0.00 / 0.80 / 0.00 (`False`) |
| `DAL` | `2024Q2` | `0001683168-24-004743` | +6.93 | +7.75 | -0.82 | 0.00 | `ex99_reconciled_with_xbrl` | 22/240 | 0.80 / 0.00 / 0.00 (`False`) |
| `UAL` | `2024Q2` | `0000100517-24-000117` | +5.70 | +9.71 | -4.01 | 0.00 | `ex99_reconciled_with_xbrl` | 10/132 | 0.00 / 0.80 / 0.00 (`False`) |
| `LUV` | `2024Q2` | `0000092380-24-000108` | +4.50 | +10.92 | -6.41 | 0.00 | `ex99_reconciled_with_xbrl` | 22/182 | 0.00 / 0.00 / 0.00 (`True`) |
| `TXN` | `2024Q2` | `0000097476-24-000029` | -15.65 | -16.40 | +0.75 | 0.00 | `ex99_reconciled_with_xbrl` | 2/44 | 0.00 / 0.00 / 0.00 (`False`) |
| `AMD` | `2024Q2` | `0000002488-24-000121` | +8.88 | +2.24 | +6.64 | 0.00 | `ex99_reconciled_with_xbrl` | 12/78 | 0.00 / 0.00 / 0.00 (`False`) |
| `INTC` | `2024Q2` | `0000050863-24-000122` | -0.90 | +8.61 | -9.51 | 0.00 | `ex99_reconciled_with_xbrl` | 6/116 | 0.00 / 0.00 / 0.00 (`False`) |
| `ON` | `2024Q2` | `0001193125-24-186735` | -17.15 | -4.95 | -12.20 | 0.00 | `ex99_reconciled_with_xbrl` | 5/269 | 0.00 / 0.00 / 0.00 (`True`) |
| `TXN` | `2024Q4` | `0000097476-25-000003` | -1.72 | -8.41 | +6.69 | 0.00 | `ex99_reconciled_with_xbrl` | 2/45 | 0.00 / 0.00 / 0.00 (`False`) |
| `ABT` | `2024Q2` | `0001628280-24-032182` | +4.00 | +2.23 | +1.77 | 0.00 | `ex99_reconciled_with_xbrl` | 28/247 | 0.00 / 0.80 / 0.00 (`False`) |
| `ISRG` | `2024Q2` | `0001035267-24-000203` | +14.47 | +11.46 | +3.00 | 0.00 | `ex99_reconciled_with_xbrl` | 9/55 | 0.90 / 0.00 / 0.00 (`True`) |
| `BSX` | `2024Q2` | `0000885725-24-000060` | +14.48 | +13.78 | +0.70 | 0.00 | `ex99_reconciled_with_xbrl` | 9/63 | 0.00 / 0.00 / 0.00 (`False`) |
| `SYK` | `2024Q2` | `0000310764-24-000095` | +8.53 | +9.73 | -1.21 | 0.00 | `ex99_reconciled_with_xbrl` | 17/108 | 0.00 / 0.00 / 0.00 (`False`) |
| `ABT` | `2024Q4` | `0001628280-25-002092` | +7.16 | +4.85 | +2.31 | 0.00 | `ex99_reconciled_with_xbrl` | 38/238 | 0.00 / 0.80 / 0.00 (`False`) |
| `ISRG` | `2024Q4` | `0001035267-25-000008` | +25.16 | +16.88 | +8.28 | 0.00 | `ex99_reconciled_with_xbrl` | 10/73 | 0.90 / 0.00 / 0.00 (`True`) |
