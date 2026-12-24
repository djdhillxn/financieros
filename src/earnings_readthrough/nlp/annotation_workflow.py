"""Disjoint-Issuer Outcome-Blind Annotation & Dual-Reader Audit Workflow (Track A Primary NLP).

Implements the exact pre-2022 annotation & blind-audit sampling design:
  - `train_1200`: 1,200 masked 3-sentence windows from `2013-2016` (50% random eligible sales
    windows, 50% enriched for rare `C` and `F` cues).
  - `dev_250`: 250 random eligible sales windows from `2017` for per-label F1 threshold selection.
  - `audit_100_releases`: 100 random complete releases from `2018-2019` (with a 20% dual-reader
    overlap sub-sheet) for release-level precision, recall, F1, missed-evidence checks, and
    Pre-Test Quality Control Gate 3.
  - **Strict Issuer Disjointness**: Zero CIK overlap across `(train_1200, dev_250, audit_100)`.
"""

from __future__ import annotations

import csv
from datetime import date
from pathlib import Path
import random
from typing import Any

from earnings_readthrough.entity_neuterer import build_universe_gazetteer
from earnings_readthrough.nlp.dictionary_attribution import C_COMPETITION_RE, F_FIRM_SPECIFIC_RE
from earnings_readthrough.nlp.window_segmenter import build_release_evidence_windows


def partition_disjoint_issuer_splits(
    releases_rows: list[dict[str, Any]],
    train_years: tuple[int, int] = (2013, 2016),
    dev_years: tuple[int, int] = (2017, 2017),
    audit_years: tuple[int, int] = (2018, 2019),
    seed: int = 20261221,
) -> dict[str, list[dict[str, Any]]]:
    """Assign CIKs deterministically into 3 non-overlapping issuer pools across the target year windows."""
    rng = random.Random(seed)
    by_cik: dict[str, list[dict[str, Any]]] = {}
    for r in releases_rows:
        if not r.get("clean_narrative"):
            continue
        cik = str(r.get("cik") or "")
        if not cik:
            continue
        by_cik.setdefault(cik, []).append(r)

    ciks = sorted(by_cik.keys())
    rng.shuffle(ciks)

    # Allocate issuers ~65% train, ~17% dev, ~18% audit so all 3 splits have disjoint CIKs
    n = len(ciks)
    n_audit = max(1, int(round(0.18 * n))) if n >= 3 else 0
    n_dev = max(1, int(round(0.17 * n))) if n >= 2 else 0
    audit_ciks = set(ciks[:n_audit])
    dev_ciks = set(ciks[n_audit : n_audit + n_dev])
    train_ciks = set(ciks[n_audit + n_dev :])

    assert not (train_ciks & dev_ciks)
    assert not (train_ciks & audit_ciks)
    assert not (dev_ciks & audit_ciks)

    def _in_years(row: dict[str, Any], yr_bounds: tuple[int, int]) -> bool:
        pe_s = str(row.get("matched_period_end") or row.get("filing_date") or "")[:10]
        if len(pe_s) < 4:
            return False
        yr = date.fromisoformat(pe_s).year
        return yr_bounds[0] <= yr <= yr_bounds[1]

    train_rels = [r for c in sorted(train_ciks) for r in by_cik[c] if _in_years(r, train_years)]
    dev_rels = [r for c in sorted(dev_ciks) for r in by_cik[c] if _in_years(r, dev_years)]
    audit_rels = [r for c in sorted(audit_ciks) for r in by_cik[c] if _in_years(r, audit_years)]

    return {
        "train_releases": train_rels,
        "dev_releases": dev_rels,
        "audit_releases": audit_rels,
    }


def build_outcome_blind_annotation_bundles(
    releases_rows: list[dict[str, Any]],
    *,
    train_window_budget: int = 1200,
    dev_window_budget: int = 250,
    audit_release_budget: int = 100,
    train_years: tuple[int, int] = (2013, 2016),
    dev_years: tuple[int, int] = (2017, 2017),
    audit_years: tuple[int, int] = (2018, 2019),
    seed: int = 20261221,
) -> dict[str, Any]:
    """Generate disjoint-issuer, outcome-blind `train_1200`, `dev_250`, and `audit_100` records."""
    rng = random.Random(seed)
    gaz = build_universe_gazetteer(
        (str(r.get("entity_name") or ""), str(r.get("ticker") or "")) for r in releases_rows
    )
    parts = partition_disjoint_issuer_splits(
        releases_rows,
        train_years=train_years,
        dev_years=dev_years,
        audit_years=audit_years,
        seed=seed,
    )

    def _collect_eligible_windows(rels: list[dict[str, Any]]) -> list[dict[str, Any]]:
        pool: list[dict[str, Any]] = []
        for r in rels:
            acc = str(r.get("accession_number") or "")
            cik = str(r.get("cik") or "")
            wins = build_release_evidence_windows(
                str(r.get("clean_narrative") or ""),
                accession_number=acc,
                entity_name=str(r.get("entity_name") or ""),
                ticker=str(r.get("ticker") or ""),
                peer_gazetteer=gaz,
                mask_numbers=True,
            )
            for w in wins:
                if not w.is_eligible_sales_window:
                    continue
                is_rare = bool(
                    C_COMPETITION_RE.search(w.center_sentence) or F_FIRM_SPECIFIC_RE.search(w.center_sentence)
                )
                pool.append(
                    {
                        "window_id": w.window_id,
                        "cik": cik,
                        "accession_number": acc,
                        "char_start": w.char_start,
                        "char_end": w.char_end,
                        "metric_scope": w.metric_scope,
                        "neutered_window_text": w.neutered_window_text,
                        "has_rare_c_or_f_cue": int(is_rare),
                    }
                )
        return pool

    train_pool = _collect_eligible_windows(parts["train_releases"])
    rng.shuffle(train_pool)
    half_budget = train_window_budget // 2
    rare_pool = [w for w in train_pool if w["has_rare_c_or_f_cue"] == 1]
    other_pool = [w for w in train_pool if w["has_rare_c_or_f_cue"] == 0]

    enriched_pick = rare_pool[: min(half_budget, len(rare_pool))]
    used_ids = {w["window_id"] for w in enriched_pick}
    rem_pool = [w for w in train_pool if w["window_id"] not in used_ids]
    random_pick = rem_pool[: max(0, min(train_window_budget - len(enriched_pick), len(rem_pool)))]
    for w in enriched_pick:
        w["sampling_stratum"] = "rare_cue_enriched"
    for w in random_pick:
        w["sampling_stratum"] = "uniform_random"
    train_windows = enriched_pick + random_pick
    rng.shuffle(train_windows)

    dev_pool = _collect_eligible_windows(parts["dev_releases"])
    rng.shuffle(dev_pool)
    dev_windows = dev_pool[: min(dev_window_budget, len(dev_pool))]
    for w in dev_windows:
        w["sampling_stratum"] = "uniform_random"

    audit_cands = list(parts["audit_releases"])
    rng.shuffle(audit_cands)
    picked_audit_rels = audit_cands[: min(audit_release_budget, len(audit_cands))]
    audit_releases_out: list[dict[str, Any]] = []
    for idx, r in enumerate(picked_audit_rels, start=1):
        neutered_full = build_release_evidence_windows(
            str(r.get("clean_narrative") or ""),
            accession_number=str(r.get("accession_number") or ""),
            entity_name=str(r.get("entity_name") or ""),
            ticker=str(r.get("ticker") or ""),
            peer_gazetteer=gaz,
            mask_numbers=True,
        )
        elig_text = "\n".join(
            f"[{w.window_id} | {w.char_start}:{w.char_end} | {w.metric_scope}] {w.neutered_window_text}"
            for w in neutered_full
            if w.is_eligible_sales_window
        )
        audit_releases_out.append(
            {
                "blind_release_id": f"AUDIT_REL_{idx:03d}",
                "cik": str(r.get("cik") or ""),
                "accession_number": str(r.get("accession_number") or ""),
                "assign_second_reader_20pct": int(idx <= max(1, int(round(0.20 * len(picked_audit_rels))))),
                "neutered_sales_windows_digest": elig_text,
            }
        )

    # Double-check strict CIK disjointness
    c_tr = {w["cik"] for w in train_windows}
    c_dv = {w["cik"] for w in dev_windows}
    c_au = {r["cik"] for r in audit_releases_out}
    assert not (c_tr & c_dv) and not (c_tr & c_au) and not (c_dv & c_au), "Issuer disjointness violated!"

    return {
        "train_windows": train_windows,
        "dev_windows": dev_windows,
        "audit_releases": audit_releases_out,
        "stats": {
            "train_windows_count": len(train_windows),
            "dev_windows_count": len(dev_windows),
            "audit_releases_count": len(audit_releases_out),
            "dual_reader_audit_count": sum(r["assign_second_reader_20pct"] for r in audit_releases_out),
            "disjoint_train_ciks": len(c_tr),
            "disjoint_dev_ciks": len(c_dv),
            "disjoint_audit_ciks": len(c_au),
            "unused_non_rare_train_pool": len(other_pool),
        },
    }


def export_annotation_csv_sheets(bundle: dict[str, Any], out_dir: str | Path) -> dict[str, Path]:
    """Write outcome-blind CSV sheets (hiding CIKs and financial outcomes from human readers)."""
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    win_cols = [
        "window_id",
        "sampling_stratum",
        "metric_scope",
        "neutered_window_text",
        "label_D_0_1",
        "label_D_dir_neg1_0_pos1",
        "label_C_0_1",
        "label_C_dir_neg1_0_pos1",
        "label_F_0_1",
        "label_F_dir_neg1_0_pos1",
        "notes",
    ]
    for split_key, fname in (("train_windows", "train_1200_windows_blind.csv"), ("dev_windows", "dev_250_windows_blind.csv")):
        fp = out_p / fname
        with fp.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=win_cols)
            writer.writeheader()
            for w in bundle.get(split_key, []):
                writer.writerow(
                    {
                        "window_id": w["window_id"],
                        "sampling_stratum": w["sampling_stratum"],
                        "metric_scope": w["metric_scope"],
                        "neutered_window_text": w["neutered_window_text"],
                        "label_D_0_1": "",
                        "label_D_dir_neg1_0_pos1": "",
                        "label_C_0_1": "",
                        "label_C_dir_neg1_0_pos1": "",
                        "label_F_0_1": "",
                        "label_F_dir_neg1_0_pos1": "",
                        "notes": "",
                    }
                )
        paths[split_key] = fp

    rel_cols = [
        "blind_release_id",
        "assign_second_reader_20pct",
        "neutered_sales_windows_digest",
        "release_D_0_1",
        "release_C_0_1",
        "release_F_0_1",
        "exact_supporting_window_id",
        "missed_evidence_notes",
    ]
    fp_rel = out_p / "audit_100_releases_blind.csv"
    with fp_rel.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rel_cols)
        writer.writeheader()
        for r in bundle.get("audit_releases", []):
            writer.writerow(
                {
                    "blind_release_id": r["blind_release_id"],
                    "assign_second_reader_20pct": r["assign_second_reader_20pct"],
                    "neutered_sales_windows_digest": r["neutered_sales_windows_digest"],
                    "release_D_0_1": "",
                    "release_C_0_1": "",
                    "release_F_0_1": "",
                    "exact_supporting_window_id": "",
                    "missed_evidence_notes": "",
                }
            )
    paths["audit_releases"] = fp_rel
    return paths
