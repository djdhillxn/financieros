# Protocol V2 Live SEC EDGAR Historical Pilot Audit Report

- **Protocol:** `earnings_readthrough_v2` (`SIC 35–38` + Named Proposal Worked Examples)
- **Records Audited:** `17` | **Live Actionable Next-BD Trigger Events:** `8`
- **Exact `[char_start:char_end]` Span Verification:** `100% (17/17)`
- **Live `Form 10-K Item 1` Extraction (`SIC 35–38`):** `12/12` (`0` ToC Jumps, `0` Brand Leaks, `0` Governance-Bio Term Leaks)
- **Safe-Harbor Boilerplate Leaks:** `0` | **Local Cache Footprint:** `10.94 MB / 45.0 MB`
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
| `ISRG` | `2024Q2` | `0001035267-24-000203` | +14.47 | +11.46 | +3.00 | 0.00 | `ex99_reconciled_with_xbrl` | 9/55 | 0.90 / 0.00 / 0.00 (`True`) |
| `BSX` | `2024Q2` | `0000885725-24-000060` | +14.48 | +13.78 | +0.70 | 0.00 | `ex99_reconciled_with_xbrl` | 9/63 | 0.00 / 0.00 / 0.00 (`False`) |
| `SYK` | `2024Q2` | `0000310764-24-000095` | +8.53 | +9.73 | -1.21 | 0.00 | `ex99_reconciled_with_xbrl` | 17/108 | 0.00 / 0.00 / 0.00 (`False`) |
| `ISRG` | `2024Q4` | `0001035267-25-000008` | +25.16 | +16.88 | +8.28 | 0.00 | `ex99_reconciled_with_xbrl` | 10/73 | 0.90 / 0.00 / 0.00 (`True`) |
| `ABT` | `2024Q2` | `0001628280-24-032182` | +4.00 | +2.23 | +1.77 | 0.00 | `ex99_reconciled_with_xbrl` | 28/247 | 0.00 / 0.80 / 0.00 (`False`) |
| `ABT` | `2024Q4` | `0001628280-25-002092` | +7.16 | +4.85 | +2.31 | 0.00 | `ex99_reconciled_with_xbrl` | 38/238 | 0.00 / 0.80 / 0.00 (`False`) |

## Live Form 10-K Item 1 & OpenTNIC-PIT Peer Network Audit (`SIC 35–38`)

| Freeze Date | Ticker | SIC | 10-K Accession | Method | Chars | ToC Leak | Self-Brand Leaks | Top `same_sic2` Peer | Cosine | Shared Top Product Terms |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `2019-06-30` | `CAT` | `3531` | `0000018230-19-000034` | `standard_item1` | `31,827` | `False` | `0` | `TEX` | `0.1409` | `industries, construction, products, equipment, systems` |
| `2019-06-30` | `TEX` | `3537` | `0000097216-19-000024` | `standard_item1` | `44,649` | `False` | `0` | `CAT` | `0.1409` | `industries, construction, products, equipment, systems` |
| `2019-06-30` | `ALSN` | `3714` | `0001411207-19-000050` | `standard_item1` | `32,946` | `False` | `0` | `PCAR` | `0.1183` | `vehicle, transmissions, trucks, class, market` |
| `2019-06-30` | `PCAR` | `3711` | `0001564590-19-003670` | `standard_item1` | `21,739` | `False` | `0` | `ALSN` | `0.1183` | `vehicle, transmissions, trucks, class, market` |
| `2024-06-30` | `TXN` | `3674` | `0000097476-24-000007` | `standard_item1` | `19,892` | `False` | `0` | `INTC` | `0.1190` | `capacity, manufacturing_capacity, processing, processors, semiconductor` |
| `2024-06-30` | `AMD` | `3674` | `0000002488-24-000012` | `standard_item1` | `64,613` | `False` | `0` | `INTC` | `0.1701` | `gpus, cpus, architecture, workloads, platforms` |
| `2024-06-30` | `INTC` | `3674` | `0000050863-24-000010` | `cross_reference_index_fallback` | `84,575` | `False` | `0` | `AMD` | `0.1701` | `gpus, cpus, architecture, workloads, platforms` |
| `2024-06-30` | `ON` | `3674` | `0001628280-24-003201` | `standard_item1` | `38,094` | `False` | `0` | `AMD` | `0.1290` | `automotive, discrete, semiconductor, products, automotive_industrial` |
| `2024-06-30` | `ISRG` | `3842` | `0001035267-24-000021` | `standard_item1` | `85,000` | `False` | `0` | `BSX` | `0.1438` | `fda, procedures, treat, patients, mdr` |
| `2024-06-30` | `BSX` | `3841` | `0000885725-24-000017` | `standard_item1` | `51,771` | `False` | `0` | `BDX` | `0.1571` | `catheters, fda, medical, medical_technology, agencies` |
| `2024-06-30` | `SYK` | `3841` | `0000310764-24-000024` | `standard_item1` | `19,226` | `False` | `0` | `BSX` | `0.1241` | `patients, fda, medical, procedures, patient` |
| `2024-06-30` | `BDX` | `3841` | `0000010795-23-000098` | `standard_item1` | `43,625` | `False` | `0` | `BSX` | `0.1571` | `catheters, fda, medical, medical_technology, agencies` |
