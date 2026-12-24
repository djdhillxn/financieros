"""Disjoint-Issuer Outcome-Blind Annotation & Dual-Reader Audit Workflow (Track A Primary NLP).

Implements the exact pre-2022 annotation & blind-audit sampling and evaluation design (Proposal Page 6 & 9):
  - `train_1200`: 1,200 masked 3-sentence windows from `2013-2016` (50% random eligible sales
    windows, 50% enriched for rare `C` and `F` cues).
  - `dev_250`: 250 random eligible sales windows from `2017` for per-label F1 threshold selection.
  - `audit_100_releases`: 100 random complete releases from `2018-2019` (with full de-identified
    narrative text + indexed candidate sales windows so auditors can detect segmenter misses, plus
    a dedicated 20% independent second-reader sheet `audit_20_second_reader_blind.csv`) for
    release-level precision, recall, F1, exact-span checks, Cohen's kappa, and QC Gate 3.
  - **Era-Aware Strict Issuer Disjointness**: Zero CIK overlap across `(train_1200, dev_250, audit_100)`
    while assigning single-era CIKs directly to their active split so no issuers are wasted.
"""

from __future__ import annotations

import csv
from datetime import date
import json
from pathlib import Path
import random
from typing import Any

from earnings_readthrough.entity_neuterer import build_universe_gazetteer, neuter_release_text
from earnings_readthrough.eval.qc_gates import compute_cohens_kappa_binary
from earnings_readthrough.nlp.dictionary_attribution import C_COMPETITION_RE, F_FIRM_SPECIFIC_RE
from earnings_readthrough.nlp.sentiment_lm import strip_non_gaap_methodology_tail
from earnings_readthrough.nlp.window_segmenter import build_release_evidence_windows


def _extract_hist_names(row: dict[str, Any]) -> tuple[str, ...]:
    raw_h = row.get("all_historical_names_json")
    if raw_h and isinstance(raw_h, str):
        try:
            return tuple(str(x) for x in json.loads(raw_h) if x)
        except json.JSONDecodeError:
            return ()
    return ()


def _parse_period_end_opt(row: dict[str, Any]) -> date | None:
    pe_s = str(row.get("matched_period_end") or row.get("filing_date") or "")[:10]
    if len(pe_s) == 10:
        try:
            return date.fromisoformat(pe_s)
        except ValueError:
            return None
    return None


def partition_disjoint_issuer_splits(
    releases_rows: list[dict[str, Any]],
    train_years: tuple[int, int] = (2013, 2016),
    dev_years: tuple[int, int] = (2017, 2017),
    audit_years: tuple[int, int] = (2018, 2019),
    seed: int = 20261221,
) -> dict[str, list[dict[str, Any]]]:
    """Assign CIKs deterministically into 3 non-overlapping issuer pools aware of active year availability."""
    rng = random.Random(seed)
    by_cik: dict[str, list[dict[str, Any]]] = {}
    for r in releases_rows:
        if not r.get("clean_narrative"):
            continue
        cik = str(r.get("cik") or "")
        if not cik:
            continue
        by_cik.setdefault(cik, []).append(r)

    def _in_years(row: dict[str, Any], yr_bounds: tuple[int, int]) -> bool:
        pe_d = _parse_period_end_opt(row)
        if pe_d is None:
            return False
        return yr_bounds[0] <= pe_d.year <= yr_bounds[1]

    ciks = sorted(by_cik.keys())
    rng.shuffle(ciks)

    train_ciks: set[str] = set()
    dev_ciks: set[str] = set()
    audit_ciks: set[str] = set()
    multi_era_ciks: list[tuple[str, bool, bool, bool]] = []

    # 1. Assign single-era CIKs directly to their only active era so zero issuers are wasted on empty year intersections
    for cik in ciks:
        rows_c = by_cik[cik]
        has_tr = any(_in_years(r, train_years) for r in rows_c)
        has_dv = any(_in_years(r, dev_years) for r in rows_c)
        has_au = any(_in_years(r, audit_years) for r in rows_c)
        active_cnt = int(has_tr) + int(has_dv) + int(has_au)
        if active_cnt == 0:
            continue
        if active_cnt == 1:
            if has_au:
                audit_ciks.add(cik)
            elif has_dv:
                dev_ciks.add(cik)
            else:
                train_ciks.add(cik)
        else:
            multi_era_ciks.append((cik, has_tr, has_dv, has_au))

    # 2. Allocate multi-era CIKs toward target ~18% audit / ~17% dev / ~65% train shares while preserving 0 CIK overlap
    total_active = len(train_ciks) + len(dev_ciks) + len(audit_ciks) + len(multi_era_ciks)
    target_audit = max(1, int(round(0.18 * total_active))) if total_active >= 3 else 0
    target_dev = max(1, int(round(0.17 * total_active))) if total_active >= 2 else 0

    for cik, has_tr, has_dv, has_au in multi_era_ciks:
        if has_au and len(audit_ciks) < target_audit:
            audit_ciks.add(cik)
        elif has_dv and len(dev_ciks) < target_dev:
            dev_ciks.add(cik)
        elif has_tr:
            train_ciks.add(cik)
        elif has_dv:
            dev_ciks.add(cik)
        else:
            audit_ciks.add(cik)

    assert not (train_ciks & dev_ciks)
    assert not (train_ciks & audit_ciks)
    assert not (dev_ciks & audit_ciks)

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
    gaz_pairs: list[tuple[str, str]] = []
    for r in releases_rows:
        en = str(r.get("entity_name") or "")
        tk = str(r.get("ticker") or "")
        if en or tk:
            gaz_pairs.append((en, tk))
        for hn in _extract_hist_names(r):
            gaz_pairs.append((hn, ""))
    gaz = build_universe_gazetteer(gaz_pairs)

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
            hist_names = _extract_hist_names(r)
            pe_d = _parse_period_end_opt(r)
            wins = build_release_evidence_windows(
                str(r.get("clean_narrative") or ""),
                accession_number=acc,
                entity_name=str(r.get("entity_name") or ""),
                ticker=str(r.get("ticker") or ""),
                historical_names=hist_names,
                peer_gazetteer=gaz,
                mask_numbers=True,
                period_end=pe_d,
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
    blind_id_to_accession: dict[str, str] = {}

    for idx, r in enumerate(picked_audit_rels, start=1):
        raw_prose = str(r.get("clean_narrative") or "")
        acc = str(r.get("accession_number") or "")
        en = str(r.get("entity_name") or "")
        tk = str(r.get("ticker") or "")
        hist_names = _extract_hist_names(r)
        pe_d = _parse_period_end_opt(r)

        neutered_full_wins = build_release_evidence_windows(
            raw_prose,
            accession_number=acc,
            entity_name=en,
            ticker=tk,
            historical_names=hist_names,
            peer_gazetteer=gaz,
            mask_numbers=True,
            period_end=pe_d,
        )
        elig_text = "\n".join(
            f"[{w.window_id} | {w.char_start}:{w.char_end} | {w.metric_scope}] {w.neutered_window_text}"
            for w in neutered_full_wins
            if w.is_eligible_sales_window
        )
        neutered_full_doc = neuter_release_text(
            strip_non_gaap_methodology_tail(raw_prose),
            entity_name=en,
            ticker=tk,
            entity_aliases=hist_names,
            header_sample=raw_prose[:2000],
            peer_gazetteer=gaz,
            mask_numbers=True,
        )
        blind_id = f"AUDIT_REL_{idx:03d}"
        blind_id_to_accession[blind_id] = acc
        audit_releases_out.append(
            {
                "blind_release_id": blind_id,
                "cik": str(r.get("cik") or ""),
                "accession_number": acc,
                "assign_second_reader_20pct": int(idx <= max(1, int(round(0.20 * len(picked_audit_rels))))),
                "neutered_sales_windows_digest": elig_text,
                "neutered_full_release_text": neutered_full_doc,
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
        "blind_id_to_accession": blind_id_to_accession,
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
    for split_key, fname in (
        ("train_windows", "train_1200_windows_blind.csv"),
        ("dev_windows", "dev_250_windows_blind.csv"),
    ):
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
        "neutered_full_release_text",
        "release_D_0_1",
        "release_C_0_1",
        "release_F_0_1",
        "exact_supporting_window_id",
        "missed_evidence_in_full_release_0_1",
        "missed_evidence_notes",
    ]
    fp_rel = out_p / "audit_100_releases_blind.csv"
    fp_rel_r2 = out_p / "audit_20_second_reader_blind.csv"
    audit_rows = bundle.get("audit_releases", [])

    for target_fp, only_r2 in ((fp_rel, False), (fp_rel_r2, True)):
        with target_fp.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=rel_cols)
            writer.writeheader()
            for r in audit_rows:
                if only_r2 and int(r.get("assign_second_reader_20pct", 0)) != 1:
                    continue
                writer.writerow(
                    {
                        "blind_release_id": r["blind_release_id"],
                        "assign_second_reader_20pct": r["assign_second_reader_20pct"],
                        "neutered_sales_windows_digest": r["neutered_sales_windows_digest"],
                        "neutered_full_release_text": r.get("neutered_full_release_text", ""),
                        "release_D_0_1": "",
                        "release_C_0_1": "",
                        "release_F_0_1": "",
                        "exact_supporting_window_id": "",
                        "missed_evidence_in_full_release_0_1": "",
                        "missed_evidence_notes": "",
                    }
                )
    paths["audit_releases"] = fp_rel
    paths["audit_second_reader"] = fp_rel_r2

    key_map = bundle.get("blind_id_to_accession") or {
        r["blind_release_id"]: r["accession_number"] for r in audit_rows if r.get("accession_number")
    }
    fp_key = out_p / "blind_audit_key_private.json"
    fp_key.write_text(json.dumps(key_map, indent=2), encoding="utf-8")
    paths["blind_audit_key"] = fp_key
    return paths


def _parse_bin_cell(val: Any) -> int | None:
    s = str(val if val is not None else "").strip().lower()
    if s == "":
        return None
    if s in {"1", "true", "yes", "y", "+1"}:
        return 1
    if s in {"0", "false", "no", "n"}:
        return 0
    return 1 if int(float(s)) > 0 else 0


def _parse_dir_cell(val: Any, default_if_pos: int = 0) -> int:
    s = str(val if val is not None else "").strip()
    if s == "":
        return default_if_pos
    v = int(float(s))
    return 1 if v > 0 else (-1 if v < 0 else 0)


def load_annotated_window_sheet(path: str | Path) -> list[dict[str, Any]]:
    """Load human-completed window annotations from either `.csv` (`export_annotation_csv_sheets`) or `.json`."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Annotated window file not found: {p}")

    normalized: list[dict[str, Any]] = []
    if p.suffix.lower() == ".json":
        raw_items = json.loads(p.read_text(encoding="utf-8"))
        for it in raw_items:
            d_lbl = _parse_bin_cell(it.get("D_label", it.get("label_D_0_1")))
            c_lbl = _parse_bin_cell(it.get("C_label", it.get("label_C_0_1")))
            f_lbl = _parse_bin_cell(it.get("F_label", it.get("label_F_0_1")))
            if d_lbl is None and c_lbl is None and f_lbl is None:
                continue
            normalized.append(
                {
                    "window_id": str(it.get("window_id") or ""),
                    "neutered_window_text": str(it.get("neutered_window_text") or ""),
                    "D_label": int(d_lbl or 0),
                    "C_label": int(c_lbl or 0),
                    "F_label": int(f_lbl or 0),
                    "D_dir": _parse_dir_cell(it.get("D_dir", it.get("label_D_dir_neg1_0_pos1"))),
                    "C_dir": _parse_dir_cell(it.get("C_dir", it.get("label_C_dir_neg1_0_pos1"))),
                    "F_dir": _parse_dir_cell(it.get("F_dir", it.get("label_F_dir_neg1_0_pos1"))),
                }
            )
    else:
        with p.open("r", newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                d_lbl = _parse_bin_cell(row.get("label_D_0_1", row.get("D_label")))
                c_lbl = _parse_bin_cell(row.get("label_C_0_1", row.get("C_label")))
                f_lbl = _parse_bin_cell(row.get("label_F_0_1", row.get("F_label")))
                if d_lbl is None and c_lbl is None and f_lbl is None:
                    continue
                normalized.append(
                    {
                        "window_id": str(row.get("window_id") or ""),
                        "neutered_window_text": str(row.get("neutered_window_text") or ""),
                        "D_label": int(d_lbl or 0),
                        "C_label": int(c_lbl or 0),
                        "F_label": int(f_lbl or 0),
                        "D_dir": _parse_dir_cell(row.get("label_D_dir_neg1_0_pos1", row.get("D_dir"))),
                        "C_dir": _parse_dir_cell(row.get("label_C_dir_neg1_0_pos1", row.get("C_dir"))),
                        "F_dir": _parse_dir_cell(row.get("label_F_dir_neg1_0_pos1", row.get("F_dir"))),
                    }
                )

    if not normalized:
        raise ValueError(f"No labeled rows found in annotation sheet: {p}")
    return normalized


def _score_release_predictions_against_human(
    human_by_acc: dict[str, dict[str, Any]],
    preds_by_acc: dict[str, dict[str, Any]],
    *,
    score_prefix: str = "",
) -> dict[str, dict[str, Any]]:
    """Compute release-level TP, FP, FN, TN, Precision, Recall, and F1 per `(D, C, F)` label."""
    metrics: dict[str, dict[str, Any]] = {}
    for lbl in ("D", "C", "F"):
        tp = fp = fn = tn = 0
        for acc, h_row in human_by_acc.items():
            y_true = int(h_row[lbl])
            p_row = preds_by_acc.get(acc, {})
            raw_val = p_row.get(
                f"{score_prefix}{lbl}_raw_max",
                p_row.get(
                    f"{score_prefix}{lbl}_score",
                    p_row.get(f"enc_{lbl}_raw_max", p_row.get(f"enc_{lbl}_score", p_row.get(f"{lbl}_score", 0.0))),
                ),
            )
            y_pred = 1 if float(raw_val or 0.0) > 0.0 else 0
            if y_pred == 1 and y_true == 1:
                tp += 1
            elif y_pred == 1 and y_true == 0:
                fp += 1
            elif y_pred == 0 and y_true == 1:
                fn += 1
            else:
                tn += 1
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        metrics[lbl] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
        }
    return metrics


def evaluate_blind_100_release_audit(
    audit_csv_path: str | Path,
    model_predictions_by_accession: dict[str, dict[str, Any]],
    blind_id_to_accession: dict[str, str],
    *,
    dict_predictions_by_accession: dict[str, dict[str, Any]] | None = None,
    second_reader_csv_path: str | Path | None = None,
) -> dict[str, Any]:
    """Score completed `audit_100_releases_blind.csv` (and optional 20% 2nd reader) for Gate 3 (Proposal Page 6 & 9)."""
    human_r1_by_id: dict[str, dict[str, Any]] = {}
    human_r1_by_acc: dict[str, dict[str, Any]] = {}
    missed_evidence_count = 0
    supporting_window_cited_count = 0

    with Path(audit_csv_path).open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            bid = str(row.get("blind_release_id") or "").strip()
            d_v = _parse_bin_cell(row.get("release_D_0_1"))
            c_v = _parse_bin_cell(row.get("release_C_0_1"))
            f_v = _parse_bin_cell(row.get("release_F_0_1"))
            if not bid or (d_v is None and c_v is None and f_v is None):
                continue
            acc = blind_id_to_accession.get(bid, bid)
            win_ref = str(row.get("exact_supporting_window_id") or "").strip()
            miss_flag = _parse_bin_cell(row.get("missed_evidence_in_full_release_0_1"))
            miss_note = str(row.get("missed_evidence_notes") or "").strip()
            if win_ref:
                supporting_window_cited_count += 1
            if (miss_flag == 1) or (miss_flag is None and len(miss_note) >= 5):
                missed_evidence_count += 1
            parsed_h = {
                "D": int(d_v or 0),
                "C": int(c_v or 0),
                "F": int(f_v or 0),
                "supporting_window_id": win_ref,
            }
            human_r1_by_id[bid] = parsed_h
            human_r1_by_acc[acc] = parsed_h

    primary_metrics = _score_release_predictions_against_human(human_r1_by_acc, model_predictions_by_accession)
    dict_metrics = (
        _score_release_predictions_against_human(
            human_r1_by_acc, dict_predictions_by_accession, score_prefix="dict_"
        )
        if dict_predictions_by_accession is not None
        else None
    )

    dual_D_pairs: tuple[list[int], list[int]] | None = None
    dual_C_pairs: tuple[list[int], list[int]] | None = None
    dual_F_pairs: tuple[list[int], list[int]] | None = None
    kappa_summary: dict[str, float | None] = {"D": None, "C": None, "F": None}

    if second_reader_csv_path is not None and Path(second_reader_csv_path).exists():
        r1_d, r2_d = [], []
        r1_c, r2_c = [], []
        r1_f, r2_f = [], []
        with Path(second_reader_csv_path).open("r", newline="", encoding="utf-8") as f2:
            for row2 in csv.DictReader(f2):
                bid = str(row2.get("blind_release_id") or "").strip()
                if bid not in human_r1_by_id:
                    continue
                d2 = _parse_bin_cell(row2.get("release_D_0_1"))
                c2 = _parse_bin_cell(row2.get("release_C_0_1"))
                f2 = _parse_bin_cell(row2.get("release_F_0_1"))
                if d2 is None and c2 is None and f2 is None:
                    continue
                h1 = human_r1_by_id[bid]
                r1_d.append(h1["D"])
                r2_d.append(int(d2 or 0))
                r1_c.append(h1["C"])
                r2_c.append(int(c2 or 0))
                r1_f.append(h1["F"])
                r2_f.append(int(f2 or 0))
        if r1_d:
            dual_D_pairs = (r1_d, r2_d)
            dual_C_pairs = (r1_c, r2_c)
            dual_F_pairs = (r1_f, r2_f)
            kappa_summary = {
                "D": compute_cohens_kappa_binary(r1_d, r2_d),
                "C": compute_cohens_kappa_binary(r1_c, r2_c),
                "F": compute_cohens_kappa_binary(r1_f, r2_f),
            }

    n_audited = len(human_r1_by_acc)
    return {
        "releases_audited": n_audited,
        "supporting_window_cited_count": supporting_window_cited_count,
        "missed_evidence_releases_count": missed_evidence_count,
        "missed_evidence_rate": round(missed_evidence_count / n_audited, 4) if n_audited > 0 else 0.0,
        "primary_model_release_metrics": primary_metrics,
        "dictionary_baseline_release_metrics": dict_metrics,
        "dual_reader_cohens_kappa": kappa_summary,
        "gate3_ready_counts": {
            "blind_audit_D_tp": primary_metrics["D"]["tp"],
            "blind_audit_D_fp": primary_metrics["D"]["fp"],
            "blind_audit_C_tp": primary_metrics["C"]["tp"],
            "blind_audit_C_fp": primary_metrics["C"]["fp"],
            "dual_reader_D_pairs": dual_D_pairs,
            "dual_reader_C_pairs": dual_C_pairs,
        },
    }
