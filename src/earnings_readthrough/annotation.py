"""Sheets for people to fill in: export them blind, read them back, and score them.

Reasons  1,200 windows to train on (2013-2016, half random and half rich in rare causes), 250 to tune on
         (2017), and 100 whole releases for the final check (2018-2019), 20 of them read by a second person.
         No company appears in more than one set.
Filings  100 random records plus edge cases, to compare numbers and dates with the source document.
Peers    60 pairs, to judge whether the two companies really compete.
"""

import csv
from datetime import date, timedelta
import json
from pathlib import Path
import random

from earnings_readthrough.evidence import (
    C_COMPETITION_RE, F_FIRM_SPECIFIC_RE, build_release_evidence_windows, strip_non_gaap_methodology_tail,
)
from earnings_readthrough.masking import build_universe_gazetteer, neuter_release_text
from earnings_readthrough.peers import anonymize_item1_company_identifiers


# ------------------------------------------------------------------------------------------------------------
# Labels for training and checking the text model
# ------------------------------------------------------------------------------------------------------------


def _extract_hist_names(row):
    raw_h = row.get("all_historical_names_json")
    if raw_h and isinstance(raw_h, str):
        try:
            return tuple(str(x) for x in json.loads(raw_h) if x)
        except json.JSONDecodeError:
            return ()
    return ()


def _parse_period_end_opt(row):
    pe_s = str(row.get("matched_period_end") or row.get("filing_date") or "")[:10]
    if len(pe_s) == 10:
        try:
            return date.fromisoformat(pe_s)
        except ValueError:
            return None
    return None


def partition_disjoint_issuer_splits(
    releases_rows, train_years=(2013, 2016), dev_years=(2017, 2017), audit_years=(2018, 2019), seed=20261221
):
    """Assign CIKs deterministically into 3 non-overlapping issuer pools aware of active year availability."""
    rng = random.Random(seed)
    by_cik = {}
    for r in releases_rows:
        if not r.get("clean_narrative"):
            continue
        cik = str(r.get("cik") or "")
        if not cik:
            continue
        by_cik.setdefault(cik, []).append(r)

    def _in_years(row, yr_bounds):
        pe_d = _parse_period_end_opt(row)
        if pe_d is None:
            return False
        return yr_bounds[0] <= pe_d.year <= yr_bounds[1]

    ciks = sorted(by_cik.keys())
    rng.shuffle(ciks)

    train_ciks = set()
    dev_ciks = set()
    audit_ciks = set()
    multi_era_ciks = []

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
    releases_rows,
    *,
    train_window_budget=1200,
    dev_window_budget=250,
    audit_release_budget=100,
    train_years=(2013, 2016),
    dev_years=(2017, 2017),
    audit_years=(2018, 2019),
    seed=20261221,
):
    """Generate disjoint-issuer, outcome-blind `train_1200`, `dev_250`, and `audit_100` records."""
    rng = random.Random(seed)
    gaz_pairs = []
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

    def _collect_eligible_windows(rels):
        pool = []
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
    audit_releases_out = []
    blind_id_to_accession = {}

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


def export_annotation_csv_sheets(bundle, out_dir):
    """Write outcome-blind CSV sheets (hiding CIKs and financial outcomes from human readers)."""
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    paths = {}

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


def _parse_bin_cell(val):
    s = str(val if val is not None else "").strip().lower()
    if s == "":
        return None
    if s in {"1", "true", "yes", "y", "+1"}:
        return 1
    if s in {"0", "false", "no", "n"}:
        return 0
    return 1 if int(float(s)) > 0 else 0


def _parse_dir_cell(val, default_if_pos=0):
    s = str(val if val is not None else "").strip()
    if s == "":
        return default_if_pos
    v = int(float(s))
    return 1 if v > 0 else (-1 if v < 0 else 0)


def load_annotated_window_sheet(path):
    """Load human-completed window annotations from either `.csv` (`export_annotation_csv_sheets`) or `.json`."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Annotated window file not found: {p}")

    normalized = []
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


def _score_release_predictions_against_human(human_by_acc, preds_by_acc, *, score_prefix=""):
    """Compute release-level TP, FP, FN, TN, Precision, Recall, and F1 per `(D, C, F)` label."""
    metrics = {}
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
    audit_csv_path,
    model_predictions_by_accession,
    blind_id_to_accession,
    *,
    dict_predictions_by_accession=None,
    second_reader_csv_path=None,
):
    """Score completed `audit_100_releases_blind.csv` (and optional 20% 2nd reader) for Gate 3 (Proposal Page 6 & 9)."""
    human_r1_by_id = {}
    human_r1_by_acc = {}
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

    dual_D_pairs = None
    dual_C_pairs = None
    dual_F_pairs = None
    kappa_summary = {"D": None, "C": None, "F": None}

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


# ------------------------------------------------------------------------------------------------------------
# Were the numbers and dates read correctly?
# ------------------------------------------------------------------------------------------------------------


def compute_cohens_kappa_binary(reader1, reader2):
    """Compute inter-annotator Cohen's kappa on the 20% dual-reader blind audit overlap."""
    n = len(reader1)
    if n == 0 or len(reader2) != n:
        return None
    agree = sum(1 for a, b in zip(reader1, reader2) if int(a > 0) == int(b > 0))
    p_o = agree / n
    p1 = sum(1 for a in reader1 if a > 0) / n
    p2 = sum(1 for b in reader2 if b > 0) / n
    p_e = p1 * p2 + (1.0 - p1) * (1.0 - p2)
    if abs(1.0 - p_e) < 1e-9:
        return 1.0 if p_o >= 1.0 - 1e-9 else 0.0
    return round((p_o - p_e) / (1.0 - p_e), 4)


def export_gate1_filing_audit_sample(
    panel_rows, out_csv_path, *, random_sample_size=100, max_edge_cases=25, seed=20261221
):
    """Export Proposal Page 9 Gate-1 development filing & timing audit sheet (100 random + stratified edge cases)."""
    dev_pool = [
        r
        for r in panel_rows
        if str(r.get("split_name") or "") in {"train", "validation"}
        or (not r.get("split_name") and str(r.get("period_end") or "9999")[:4] < "2022")
    ]
    rng = random.Random(seed)
    shuffled = list(dev_pool)
    rng.shuffle(shuffled)

    picked_random = shuffled[: min(random_sample_size, len(shuffled))]
    picked_ids = {id(r) for r in picked_random}

    edge_candidates = []
    for r in shuffled:
        if id(r) in picked_ids:
            continue
        if int(r.get("is_recast_denominator") or 0) == 1 or int(r.get("primary_source_is_recast") or 0) == 1:
            edge_candidates.append(("edge_recast_denominator", r))
        elif int(r.get("primary_source_sign_mismatch") or 0) == 1:
            edge_candidates.append(("edge_growth_surprise_sign_mismatch", r))
        elif str(r.get("fiscal_quarter_hint") or "").upper().endswith("Q4"):
            edge_candidates.append(("edge_q4_standalone_3m", r))
        if len(edge_candidates) >= max_edge_cases:
            break

    out_p = Path(out_csv_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    cols = [
        "audit_record_id",
        "audit_stratum",
        "cik",
        "ticker",
        "calendar_quarter",
        "period_end",
        "fiscal_quarter_hint",
        "primary_source_ticker",
        "primary_source_8k_accession",
        "primary_source_available_et",
        "forecast_tau_et",
        "target_earliest_reveal_et",
        "b_target_pp",
        "y_target_pp",
        "primary_source_yoy_pp",
        "primary_source_surprise_pp",
        "is_recast_denominator",
        "human_tuple_correct_0_1",
        "human_timing_violation_0_1",
        "auditor_notes",
    ]
    tagged_rows = [("random_dev_100", r) for r in picked_random] + edge_candidates
    with out_p.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        for idx, (stratum, r) in enumerate(tagged_rows, start=1):
            writer.writerow(
                {
                    "audit_record_id": f"G1_AUD_{idx:03d}",
                    "audit_stratum": stratum,
                    "cik": r.get("cik", ""),
                    "ticker": r.get("ticker", ""),
                    "calendar_quarter": r.get("calendar_quarter", ""),
                    "period_end": r.get("period_end", ""),
                    "fiscal_quarter_hint": r.get("fiscal_quarter_hint", ""),
                    "primary_source_ticker": r.get("primary_source_ticker", ""),
                    "primary_source_8k_accession": r.get("primary_source_8k_accession", ""),
                    "primary_source_available_et": r.get("primary_source_available_et", ""),
                    "forecast_tau_et": r.get("forecast_tau_et", ""),
                    "target_earliest_reveal_et": r.get("target_earliest_reveal_et", ""),
                    "b_target_pp": r.get("b_target_pp", ""),
                    "y_target_pp": r.get("y_target_pp", ""),
                    "primary_source_yoy_pp": r.get("primary_source_yoy_pp", ""),
                    "primary_source_surprise_pp": r.get("primary_source_surprise_pp", ""),
                    "is_recast_denominator": r.get("is_recast_denominator", 0),
                    "human_tuple_correct_0_1": "",
                    "human_timing_violation_0_1": "",
                    "auditor_notes": "",
                }
            )
    return out_p


def score_reviewed_gate1_filing_audit_csv(csv_path, *, min_accuracy=0.98):
    """Score human-completed `filing_timing_audit_100_dev.csv` for Pre-Test QC Gate 1."""
    p = Path(csv_path)
    total_reviewed = 0
    total_correct = 0
    random_reviewed = 0
    random_correct = 0
    edge_reviewed = 0
    edge_correct = 0
    timing_violations = 0

    with p.open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            raw_ok = str(row.get("human_tuple_correct_0_1") or "").strip().lower()
            raw_tv = str(row.get("human_timing_violation_0_1") or "").strip().lower()
            if raw_ok == "" and raw_tv == "":
                continue
            is_ok = raw_ok in {"1", "true", "yes", "y"}
            is_tv = raw_tv in {"1", "true", "yes", "y"}
            if is_tv:
                timing_violations += 1
            if raw_ok != "":
                total_reviewed += 1
                if is_ok:
                    total_correct += 1
                stratum = str(row.get("audit_stratum") or "")
                if stratum == "random_dev_100":
                    random_reviewed += 1
                    if is_ok:
                        random_correct += 1
                else:
                    edge_reviewed += 1
                    if is_ok:
                        edge_correct += 1

    acc = (total_correct / total_reviewed) if total_reviewed > 0 else 0.0
    rand_acc = (random_correct / random_reviewed) if random_reviewed > 0 else acc
    passed = total_reviewed > 0 and acc >= min_accuracy - 1e-9 and rand_acc >= min_accuracy - 1e-9 and timing_violations == 0
    return {
        "passed": passed,
        "filing_audit_total": total_reviewed,
        "filing_audit_correct": total_correct,
        "known_timing_violations": timing_violations,
        "overall_accuracy": round(acc, 4),
        "random_stratum_reviewed": random_reviewed,
        "random_stratum_accuracy": round(rand_acc, 4),
        "edge_cases_reviewed": edge_reviewed,
        "edge_cases_correct": edge_correct,
    }


# ------------------------------------------------------------------------------------------------------------
# Are the matched companies really competitors?
# ------------------------------------------------------------------------------------------------------------


def _build_shared_term_focused_excerpt(anonymized_text, shared_terms, max_chars=1400):
    """Combine opening business overview with the paragraph richest in `shared_terms` for blind Gate-2 review."""
    compact_lines = [" ".join(ln.split()) for ln in anonymized_text.splitlines() if ln.strip()]
    if not compact_lines:
        return ""
    full_compact = " ".join(compact_lines)
    if len(full_compact) <= max_chars or not shared_terms:
        return full_compact[:max_chars]

    # Build ~60-word windows across lines to locate the segment/product paragraph matching shared_terms
    search_tokens = []
    for st in shared_terms:
        search_tokens.append(st.replace("_", " "))
        for part in st.split("_"):
            if len(part) >= 3 and part not in search_tokens:
                search_tokens.append(part)

    chunks = []
    cur = []
    cur_words = 0
    for ln in compact_lines:
        cur.append(ln)
        cur_words += len(ln.split())
        if cur_words >= 55:
            chunks.append(" ".join(cur))
            cur = []
            cur_words = 0
    if cur:
        chunks.append(" ".join(cur))

    opening = full_compact[:560].rstrip()
    best_chunk = ""
    best_score = 0
    for ch in chunks[1:] if len(chunks) > 1 else chunks:
        low = ch.lower()
        score = sum(2 if (" " in tok and tok in low) else (1 if tok in low else 0) for tok in search_tokens)
        if score > best_score:
            best_score = score
            best_chunk = ch

    if best_score > 0 and best_chunk and best_chunk[:80] not in opening:
        combined = f"{opening} ... {best_chunk[:800].strip()}"
        return combined[:max_chars]
    return full_compact[:max_chars]


def export_blind_peer_rivalry_sample(
    snapshot, item1_rows, sic_by_cik, out_csv_path, sample_size=60, seed=42, *, max_10k_age_days=548
):
    """Export an unordered-deduplicated, stratified, cross-firm anonymized 60-pair sample for QC Gate 2."""
    as_of_d = date.fromisoformat(snapshot.as_of_date[:10])
    min_iso = (
        (as_of_d - timedelta(days=max_10k_age_days)).isoformat()
        if max_10k_age_days is not None
        else "0000-01-01"
    )
    latest_item1 = {}
    for r in item1_rows:
        cik = str(r.get("cik") or "")
        fdt = str(r.get("filing_date") or "")
        if cik and min_iso <= fdt <= snapshot.as_of_date and r.get("item1_text"):
            prev = latest_item1.get(cik)
            if prev is None or fdt >= str(prev.get("filing_date") or ""):
                latest_item1[cik] = r

    # Build point-in-time cross-universe gazetteer so Firm A's excerpt never reveals Firm B's name
    gaz_entities = []
    hist_by_cik = {}
    for cik, r in latest_item1.items():
        en = str(r.get("entity_name") or "")
        tk = str(r.get("ticker") or "")
        if en or tk:
            gaz_entities.append((en, tk))
        h_names = ()
        raw_h = r.get("all_historical_names_json")
        if raw_h and isinstance(raw_h, str):
            try:
                h_names = tuple(str(x) for x in json.loads(raw_h) if x)
            except json.JSONDecodeError:
                h_names = ()
        hist_by_cik[cik] = h_names
        for hn in h_names:
            gaz_entities.append((hn, ""))
    pit_gaz = build_universe_gazetteer(gaz_entities)

    # Deduplicate unordered pairs (min(A,B), max(A,B)), retaining the edge with best peer rank / cosine
    best_unordered = {}
    for t_cik, edges in sorted(snapshot.peers_by_target.items()):
        sic2 = sic_by_cik.get(t_cik, 0) // 100
        for ed in edges:
            u_key = (t_cik, ed.peer_cik) if t_cik < ed.peer_cik else (ed.peer_cik, t_cik)
            prev_u = best_unordered.get(u_key)
            if prev_u is None or (ed.rank, -ed.raw_cosine, t_cik) < (prev_u[2].rank, -prev_u[2].raw_cosine, prev_u[1]):
                best_unordered[u_key] = (sic2, t_cik, ed)

    by_sic2 = {}
    for _, (sic2, t_cik, ed) in sorted(best_unordered.items()):
        by_sic2.setdefault(sic2, []).append((t_cik, ed))

    rng = random.Random(seed)
    for bucket in by_sic2.values():
        rng.shuffle(bucket)

    picked = []
    sic2_keys = sorted(by_sic2.keys())
    cursor = 0
    while len(picked) < sample_size and sic2_keys:
        progressed = False
        for s2 in sic2_keys:
            b = by_sic2[s2]
            if cursor < len(b) and len(picked) < sample_size:
                t_cik, ed = b[cursor]
                picked.append((s2, t_cik, ed))
                progressed = True
        if not progressed:
            break
        cursor += 1

    out_p = Path(out_csv_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "blind_pair_id",
        "as_of_date",
        "sic2_group",
        "peer_rank",
        "cosine_similarity",
        "shared_top_product_terms",
        "firm_a_anonymized_item1_excerpt",
        "firm_b_anonymized_item1_excerpt",
        "human_shared_product_or_customer_market_0_1",
        "supporting_passage",
        "reviewer_notes",
    ]
    with out_p.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for idx, (s2, t_cik, ed) in enumerate(picked, start=1):
            ra = latest_item1.get(t_cik, {})
            rb = latest_item1.get(ed.peer_cik, {})
            anon_a = anonymize_item1_company_identifiers(
                str(ra.get("item1_text") or ""),
                str(ra.get("entity_name") or ""),
                str(ra.get("ticker") or ""),
                historical_names=hist_by_cik.get(t_cik, ()),
                peer_gazetteer=pit_gaz,
            )
            anon_b = anonymize_item1_company_identifiers(
                str(rb.get("item1_text") or ""),
                str(rb.get("entity_name") or ""),
                str(rb.get("ticker") or ""),
                historical_names=hist_by_cik.get(ed.peer_cik, ()),
                peer_gazetteer=pit_gaz,
            )
            ex_a = _build_shared_term_focused_excerpt(anon_a, ed.shared_top_terms, max_chars=1400)
            ex_b = _build_shared_term_focused_excerpt(anon_b, ed.shared_top_terms, max_chars=1400)
            writer.writerow(
                {
                    "blind_pair_id": f"PAIR_{idx:03d}",
                    "as_of_date": snapshot.as_of_date,
                    "sic2_group": s2,
                    "peer_rank": ed.rank,
                    "cosine_similarity": ed.raw_cosine,
                    "shared_top_product_terms": ", ".join(ed.shared_top_terms),
                    "firm_a_anonymized_item1_excerpt": ex_a,
                    "firm_b_anonymized_item1_excerpt": ex_b,
                    "human_shared_product_or_customer_market_0_1": "",
                    "supporting_passage": "",
                    "reviewer_notes": "",
                }
            )
    return out_p


def score_reviewed_peer_rivalry_csv(
    csv_path, min_valid_pairs=45, expected_sample_size=60, require_supporting_passage_for_positive=True
):
    """Score a human-completed blind Gate-2 rivalry CSV (`>= 45 / 60` shared market + supporting passage)."""
    p = Path(csv_path)
    pairs_reviewed = 0
    valid_pairs = 0
    positive_missing_evidence = 0
    by_sic2 = {}

    with p.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            raw_lbl = str(row.get("human_shared_product_or_customer_market_0_1") or "").strip().lower()
            if raw_lbl == "":
                continue
            is_pos = raw_lbl in {"1", "true", "yes", "y"}
            passage = str(row.get("supporting_passage") or "").strip()
            s2 = str(row.get("sic2_group") or "unknown")
            bucket = by_sic2.setdefault(s2, {"reviewed": 0, "valid": 0})
            pairs_reviewed += 1
            bucket["reviewed"] += 1
            if is_pos:
                if require_supporting_passage_for_positive and len(passage) < 8:
                    positive_missing_evidence += 1
                else:
                    valid_pairs += 1
                    bucket["valid"] += 1

    req_ratio = min_valid_pairs / max(expected_sample_size, 1)
    frac = (valid_pairs / pairs_reviewed) if pairs_reviewed > 0 else 0.0
    passed = pairs_reviewed > 0 and frac >= req_ratio - 1e-9
    return {
        "passed": passed,
        "pairs_reviewed": pairs_reviewed,
        "valid_shared_market_pairs": valid_pairs,
        "positive_missing_supporting_passage": positive_missing_evidence,
        "valid_fraction": round(frac, 4),
        "required_fraction": round(req_ratio, 4),
        "by_sic2_group": by_sic2,
    }
