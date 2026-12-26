"""Pre-Test Quality Control Gates & Sealed-Test Decision Lock (Proposal Page 9 & Page 10).

Codifies the four mandatory pre-test operating rules BEFORE unsealing `2022-2025`:
  1. Filing & Timing Accuracy Gate (Gate 1): `>= 98%` accurate extraction tuples on 100 random
     development records + edge cases AND `0` known or mechanically detected point-in-time
     timing violations (`audit_panel_point_in_time_invariants`).
  2. Peer Validity Gate (Gate 2): `>= 45 / 60` (`>= 75%`) shared product/customer market pairs
     on blind development rivalry review (at most 1 pre-2022 tightening step).
  3. Evidence Quality & Automatic `C`-Contingency Gate (Gate 3):
     - Requires `>= 20` true positives and `>= 75%` precision for each `D` and `C` classifier
       on the blind 100-release audit (plus `>= 50` distinct positive source releases in the
       pre-test estimation set).
     - **If only `C` fails, automatically drops `C` and H2 before testing (`active_interactions = ("D",)`).**
     - **If `D` fails, halts language testing and reports extraction + numerical results only.**
  4. Forecast Coverage & Precision Gate (Gate 4):
     - Targets `>= 30` scored actionable targets and `>= 10` unique sources per quarter in `>= 75%`
       of validation quarters, plus `>= 50` distinct positive estimation sources per tested driver.
     - Compares rolling validation quarterly gain spread (both i.i.d. and lag-1 block-adjusted SE)
       against the `0.10 pp` practical hurdle, labeling `< 2` quarters or `SE_16Q > 0.10 pp` as
       `"exploratory_wide_uncertainty"` before scoring test.

Also enforces cryptographic SHA-256 tamper verification on `load_pre_test_qc_decision`, blocks
provisional placeholder audits from authorizing `2022-2025` unsealing (`assert_sealed_eval_authorized`),
and codifies Proposal Page 9's absent-effect scientific reporting taxonomy.
"""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
from typing import Any

from earnings_readthrough.config import QCGatesConfig
from earnings_readthrough.graph.tnic_pit import score_reviewed_peer_rivalry_csv
from earnings_readthrough.models.revision_ladder import parse_timestamp_or_date_et

__all__ = [
    "PreTestQCDecision",
    "assert_sealed_eval_authorized",
    "audit_panel_point_in_time_invariants",
    "classify_v2_empirical_outcome_taxonomy",
    "compute_cohens_kappa_binary",
    "evaluate_pre_test_qc_gates",
    "export_gate1_filing_audit_sample",
    "load_pre_test_qc_decision",
    "resolve_gate3_active_interactions",
    "save_pre_test_qc_decision",
    "score_reviewed_gate1_filing_audit_csv",
    "score_reviewed_peer_rivalry_csv",
]


@dataclass(frozen=True)
class PreTestQCDecision:
    protocol_id: str
    all_mandatory_gates_passed_for_language_test: bool
    active_interactions: tuple[str, ...]  # ("D", "C") | ("D",) | ()
    h2_competition_test_enabled: bool
    precision_regime_label: str  # "powered" | "exploratory_wide_uncertainty"
    gate1_filing_accuracy: dict[str, Any]
    gate2_peer_validity: dict[str, Any]
    gate3_evidence_quality: dict[str, Any]
    gate4_coverage_and_precision: dict[str, Any]
    decision_sha256: str
    is_provisional_placeholder_audit: bool = False
    sealed_test_authorized: bool = True


def _compute_decision_sha256(
    *,
    protocol_id: str,
    overall_ok: bool,
    active_interactions: tuple[str, ...],
    h2_enabled: bool,
    precision_regime: str,
    g1_rep: dict[str, Any],
    g2_rep: dict[str, Any],
    g3_rep: dict[str, Any],
    g4_rep: dict[str, Any],
    is_provisional_placeholder_audit: bool,
    sealed_test_authorized: bool,
) -> str:
    payload = json.dumps(
        {
            "protocol_id": protocol_id,
            "overall_ok": overall_ok,
            "active_interactions": list(active_interactions),
            "h2_enabled": h2_enabled,
            "precision_regime": precision_regime,
            "g1": g1_rep,
            "g2": g2_rep,
            "g3": g3_rep,
            "g4": g4_rep,
            "is_provisional_placeholder_audit": is_provisional_placeholder_audit,
            "sealed_test_authorized": sealed_test_authorized,
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def compute_cohens_kappa_binary(reader1: list[int], reader2: list[int]) -> float | None:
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


def audit_panel_point_in_time_invariants(panel_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Mechanically scan panel rows for any point-in-time clock, graph-freeze, or NaN outcome violations."""
    violations: list[dict[str, str]] = []
    for idx, r in enumerate(panel_rows):
        rid = str(r.get("row_id") or f"{r.get('cik', idx)}_{r.get('calendar_quarter', '')}")
        tau_raw = r.get("forecast_tau_et")
        rev_raw = r.get("target_earliest_reveal_et")
        src_raw = r.get("primary_source_available_et")

        if tau_raw and rev_raw:
            try:
                tau_et = parse_timestamp_or_date_et(tau_raw, default_end_of_day=True)
                rev_et = parse_timestamp_or_date_et(rev_raw, default_end_of_day=False)
                if rev_et <= tau_et:
                    violations.append(
                        {
                            "row_id": rid,
                            "violation": "target_revealed_on_or_before_forecast_tau",
                            "detail": f"reveal={rev_et.isoformat()} <= tau={tau_et.isoformat()}",
                        }
                    )
                if src_raw:
                    src_et = parse_timestamp_or_date_et(src_raw, default_end_of_day=False)
                    if src_et > tau_et:
                        violations.append(
                            {
                                "row_id": rid,
                                "violation": "primary_source_after_forecast_tau",
                                "detail": f"source={src_et.isoformat()} > tau={tau_et.isoformat()}",
                            }
                        )
            except ValueError as exc:
                violations.append({"row_id": rid, "violation": "malformed_timestamp", "detail": str(exc)})

        g_asof = str(r.get("graph_as_of_date") or "")[:10]
        tau_d = str(tau_raw or "")[:10]
        if len(g_asof) == 10 and len(tau_d) == 10 and g_asof > tau_d:
            violations.append(
                {
                    "row_id": rid,
                    "violation": "future_10k_graph_snapshot_after_tau",
                    "detail": f"graph_as_of={g_asof} > tau={tau_d}",
                }
            )

        for num_key in ("y_target_pp", "b_target_pp"):
            if num_key in r:
                try:
                    fv = float(r[num_key])
                    if math.isnan(fv) or math.isinf(fv):
                        violations.append({"row_id": rid, "violation": f"non_finite_{num_key}", "detail": str(r[num_key])})
                except (TypeError, ValueError):
                    violations.append({"row_id": rid, "violation": f"invalid_{num_key}", "detail": str(r[num_key])})

    return {
        "rows_checked": len(panel_rows),
        "timing_violations_found": len(violations),
        "violations": violations[:50],
    }


def export_gate1_filing_audit_sample(
    panel_rows: list[dict[str, Any]],
    out_csv_path: str | Path,
    *,
    random_sample_size: int = 100,
    max_edge_cases: int = 25,
    seed: int = 20261221,
) -> Path:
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

    edge_candidates: list[tuple[str, dict[str, Any]]] = []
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
    tagged_rows: list[tuple[str, dict[str, Any]]] = [("random_dev_100", r) for r in picked_random] + edge_candidates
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


def score_reviewed_gate1_filing_audit_csv(
    csv_path: str | Path,
    *,
    min_accuracy: float = 0.98,
) -> dict[str, Any]:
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


def resolve_gate3_active_interactions(
    *,
    qc_cfg: QCGatesConfig,
    dev_enriched_rows: list[dict[str, Any]],
    blind_audit_D_tp: int,
    blind_audit_D_fp: int,
    blind_audit_C_tp: int,
    blind_audit_C_fp: int,
) -> tuple[tuple[str, ...], bool, str, set[str], set[str]]:
    """Determine `(active_interactions, h2_enabled, contingency_action, pos_D_sources, pos_C_sources)` strictly before validation/test."""
    dev_only = [r for r in dev_enriched_rows if str(r.get("split_name")) in {"train", "validation"}]
    pos_D_sources = {
        str(r.get("primary_source_8k_accession"))
        for r in dev_only
        if float(r.get("source_D_score") or 0.0) > 0.0 and r.get("primary_source_8k_accession")
    }
    pos_C_sources = {
        str(r.get("primary_source_8k_accession"))
        for r in dev_only
        if float(r.get("source_C_score") or 0.0) > 0.0 and r.get("primary_source_8k_accession")
    }

    d_prec = blind_audit_D_tp / (blind_audit_D_tp + blind_audit_D_fp) if (blind_audit_D_tp + blind_audit_D_fp) > 0 else 0.0
    c_prec = blind_audit_C_tp / (blind_audit_C_tp + blind_audit_C_fp) if (blind_audit_C_tp + blind_audit_C_fp) > 0 else 0.0

    d_audit_ok = (
        blind_audit_D_tp >= qc_cfg.min_blind_audit_true_positives
        and d_prec >= qc_cfg.min_blind_audit_precision
        and len(pos_D_sources) >= qc_cfg.min_positive_estimation_sources_per_driver
    )
    c_audit_ok = (
        blind_audit_C_tp >= qc_cfg.min_blind_audit_true_positives
        and c_prec >= qc_cfg.min_blind_audit_precision
        and len(pos_C_sources) >= qc_cfg.min_positive_estimation_sources_per_driver
    )

    if d_audit_ok and c_audit_ok:
        return ("D", "C"), True, "full_D_and_C_enabled", pos_D_sources, pos_C_sources
    if d_audit_ok and not c_audit_ok:
        return ("D",), False, "dropped_C_and_withheld_H2_before_testing_use_s_x_D_only", pos_D_sources, pos_C_sources
    return (), False, "halted_language_claims_report_extraction_and_numerical_only", pos_D_sources, pos_C_sources


def _is_scored_actionable_validation_row(row: dict[str, Any]) -> bool:
    if bool(row.get("is_warmup_quarter", False)):
        return False
    if "num_announced_tnic_peers" in row and row["num_announced_tnic_peers"] is not None:
        return int(row["num_announced_tnic_peers"]) >= 1
    return bool(row.get("primary_source_cik") or row.get("primary_source_8k_accession"))


def _compute_lag1_block_adjusted_16q_se(q_gains: list[float]) -> float:
    """Compute 16-quarter standard error accounting for lag-1 Bartlett autocorrelation across adjacent quarters."""
    m = len(q_gains)
    if m < 2:
        return 0.0
    mean_g = statistics.mean(q_gains)
    centered = [x - mean_g for x in q_gains]
    gamma0 = sum(c * c for c in centered) / (m - 1)
    if gamma0 <= 1e-12:
        return 0.0
    if m >= 3:
        gamma1 = sum(centered[t] * centered[t - 1] for t in range(1, m)) / (m - 1)
        long_run_var = max(gamma0 + 2.0 * 0.5 * gamma1, gamma0)
    else:
        long_run_var = gamma0
    return math.sqrt(long_run_var / 16.0)


def evaluate_pre_test_qc_gates(
    *,
    protocol_id: str,
    qc_cfg: QCGatesConfig,
    dev_enriched_rows: list[dict[str, Any]],
    filing_audit_total: int,
    filing_audit_correct: int,
    known_timing_violations: int,
    peer_rivalry_reviewed: int,
    peer_rivalry_valid: int,
    blind_audit_D_tp: int,
    blind_audit_D_fp: int,
    blind_audit_C_tp: int,
    blind_audit_C_fp: int,
    dual_reader_D_pairs: tuple[list[int], list[int]] | None = None,
    dual_reader_C_pairs: tuple[list[int], list[int]] | None = None,
    validation_quarterly_gains_pp: list[float] | None = None,
    practical_threshold_pp: float = 0.10,
    peer_tightening_audit: dict[str, Any] | None = None,
    is_provisional_placeholder_audit: bool = False,
    run_automated_timing_check: bool = True,
) -> PreTestQCDecision:
    """Evaluate Gates 1-4 strictly on pre-test development/validation data and lock test specification."""
    dev_only = [r for r in dev_enriched_rows if str(r.get("split_name")) in {"train", "validation"}]
    pit_scan = (
        audit_panel_point_in_time_invariants(dev_only)
        if run_automated_timing_check
        else {"rows_checked": 0, "timing_violations_found": 0, "violations": []}
    )
    eff_timing_violations = int(known_timing_violations) + int(pit_scan["timing_violations_found"])

    # --- Gate 1: Filing & Timing Accuracy ---
    f_acc = (filing_audit_correct / filing_audit_total) if filing_audit_total > 0 else 0.0
    g1_pass = (
        filing_audit_total > 0
        and f_acc >= qc_cfg.min_filing_audit_accuracy - 1e-9
        and eff_timing_violations == 0
    )
    g1_rep = {
        "passed": g1_pass,
        "audited_records": filing_audit_total,
        "correct_records": filing_audit_correct,
        "accuracy": round(f_acc, 4),
        "known_timing_violations": eff_timing_violations,
        "human_reported_timing_violations": int(known_timing_violations),
        "automated_pit_timing_violations": int(pit_scan["timing_violations_found"]),
        "required_accuracy": qc_cfg.min_filing_audit_accuracy,
    }

    # --- Gate 2: Peer Validity ---
    req_peer_ratio = qc_cfg.min_valid_peer_rivalry_fraction
    p_ratio = (peer_rivalry_valid / peer_rivalry_reviewed) if peer_rivalry_reviewed > 0 else 0.0
    tightening_steps_ok = True
    if peer_tightening_audit is not None:
        tightening_steps_ok = int(peer_tightening_audit.get("tightening_steps_used", 0)) <= 1
    g2_pass = peer_rivalry_reviewed > 0 and p_ratio >= req_peer_ratio - 1e-9 and tightening_steps_ok
    g2_rep: dict[str, Any] = {
        "passed": g2_pass,
        "pairs_reviewed": peer_rivalry_reviewed,
        "valid_shared_market_pairs": peer_rivalry_valid,
        "valid_fraction": round(p_ratio, 4),
        "required_fraction": round(req_peer_ratio, 4),
    }
    if peer_tightening_audit is not None:
        g2_rep["single_step_tightening_audit"] = dict(peer_tightening_audit)

    # --- Gate 3: Evidence Quality & Automatic `C`-Contingency ---
    active_ints, h2_enabled, contingency_action, pos_D_sources, pos_C_sources = resolve_gate3_active_interactions(
        qc_cfg=qc_cfg,
        dev_enriched_rows=dev_only,
        blind_audit_D_tp=blind_audit_D_tp,
        blind_audit_D_fp=blind_audit_D_fp,
        blind_audit_C_tp=blind_audit_C_tp,
        blind_audit_C_fp=blind_audit_C_fp,
    )
    d_prec = blind_audit_D_tp / (blind_audit_D_tp + blind_audit_D_fp) if (blind_audit_D_tp + blind_audit_D_fp) > 0 else 0.0
    c_prec = blind_audit_C_tp / (blind_audit_C_tp + blind_audit_C_fp) if (blind_audit_C_tp + blind_audit_C_fp) > 0 else 0.0
    d_audit_ok = "D" in active_ints
    c_audit_ok = "C" in active_ints

    kappa_d = compute_cohens_kappa_binary(*dual_reader_D_pairs) if dual_reader_D_pairs else None
    kappa_c = compute_cohens_kappa_binary(*dual_reader_C_pairs) if dual_reader_C_pairs else None

    g3_rep = {
        "passed_for_primary_H1": d_audit_ok,
        "passed_for_competition_H2": (d_audit_ok and c_audit_ok),
        "contingency_action": contingency_action,
        "D_blind_tp": blind_audit_D_tp,
        "D_blind_precision": round(d_prec, 4),
        "D_distinct_positive_dev_sources": len(pos_D_sources),
        "D_dual_reader_kappa": kappa_d,
        "C_blind_tp": blind_audit_C_tp,
        "C_blind_precision": round(c_prec, 4),
        "C_distinct_positive_dev_sources": len(pos_C_sources),
        "C_dual_reader_kappa": kappa_c,
    }

    # --- Gate 4: Forecast Coverage (Scored Actionable Targets) & Development Error Precision ---
    val_rows = [
        r
        for r in dev_only
        if str(r.get("split_name")) == "validation" and _is_scored_actionable_validation_row(r)
    ]
    by_vq: dict[str, list[dict[str, Any]]] = {}
    for r in val_rows:
        by_vq.setdefault(str(r["calendar_quarter"]), []).append(r)

    qualifying_vqs = 0
    for q_rows in by_vq.values():
        n_t = len(q_rows)
        n_s = len({str(r.get("primary_source_cik") or "") for r in q_rows if r.get("primary_source_cik")})
        if n_t >= qc_cfg.min_targets_per_quarter and n_s >= qc_cfg.min_unique_sources_per_quarter:
            qualifying_vqs += 1
    vq_frac = (qualifying_vqs / len(by_vq)) if by_vq else 0.0

    tested_drivers_meet_50 = all(
        (len(pos_D_sources) >= qc_cfg.min_positive_estimation_sources_per_driver if drv == "D" else len(pos_C_sources) >= qc_cfg.min_positive_estimation_sources_per_driver)
        for drv in active_ints
    )
    g4_cov_pass = len(by_vq) > 0 and vq_frac >= qc_cfg.min_quarter_coverage_fraction - 1e-9 and tested_drivers_meet_50

    has_sufficient_val_gains = bool(validation_quarterly_gains_pp and len(validation_quarterly_gains_pp) >= 2)
    if has_sufficient_val_gains:
        assert validation_quarterly_gains_pp is not None
        val_q_sd = statistics.stdev(validation_quarterly_gains_pp)
        iid_16q_se = val_q_sd / 4.0
        block_16q_se = _compute_lag1_block_adjusted_16q_se(validation_quarterly_gains_pp)
        projected_16q_se = max(iid_16q_se, block_16q_se)
        ci95_halfwidth = 1.96 * projected_16q_se
        precision_regime = (
            "exploratory_wide_uncertainty"
            if projected_16q_se > practical_threshold_pp
            else "powered"
        )
    else:
        val_q_sd = 0.0
        iid_16q_se = 0.0
        projected_16q_se = 0.0
        ci95_halfwidth = 0.0
        # Never claim "powered" when < 2 validation quarters of paired error gains exist!
        precision_regime = "exploratory_wide_uncertainty"

    g4_rep = {
        "passed_coverage": g4_cov_pass,
        "validation_quarters_total": len(by_vq),
        "qualifying_validation_quarters": qualifying_vqs,
        "qualifying_quarter_fraction": round(vq_frac, 4),
        "tested_drivers_meet_positive_source_floor": tested_drivers_meet_50,
        "driver_positive_estimation_sources": {
            "D": len(pos_D_sources),
            "C": len(pos_C_sources),
            "required_per_tested_driver": qc_cfg.min_positive_estimation_sources_per_driver,
        },
        "validation_gain_quarters_observed": len(validation_quarterly_gains_pp or ()),
        "validation_quarterly_gain_sd_pp": round(val_q_sd, 4),
        "projected_16q_iid_se_pp": round(iid_16q_se, 4),
        "projected_16q_se_pp": round(projected_16q_se, 4),
        "projected_16q_95ci_halfwidth_pp": round(ci95_halfwidth, 4),
        "practical_threshold_pp": practical_threshold_pp,
        "precision_regime_label": precision_regime,
    }

    overall_ok = bool(g1_pass and g2_pass and d_audit_ok and g4_cov_pass and not is_provisional_placeholder_audit)
    # Sealed test can be opened (at least for numerical/extraction results if D failed) ONLY if Gates 1 & 2 passed on real audits!
    sealed_authorized = bool(g1_pass and g2_pass and not is_provisional_placeholder_audit)

    sha = _compute_decision_sha256(
        protocol_id=protocol_id,
        overall_ok=overall_ok,
        active_interactions=active_ints,
        h2_enabled=h2_enabled,
        precision_regime=precision_regime,
        g1_rep=g1_rep,
        g2_rep=g2_rep,
        g3_rep=g3_rep,
        g4_rep=g4_rep,
        is_provisional_placeholder_audit=is_provisional_placeholder_audit,
        sealed_test_authorized=sealed_authorized,
    )

    return PreTestQCDecision(
        protocol_id=protocol_id,
        all_mandatory_gates_passed_for_language_test=overall_ok,
        active_interactions=active_ints,
        h2_competition_test_enabled=h2_enabled,
        precision_regime_label=precision_regime,
        gate1_filing_accuracy=g1_rep,
        gate2_peer_validity=g2_rep,
        gate3_evidence_quality=g3_rep,
        gate4_coverage_and_precision=g4_rep,
        decision_sha256=sha,
        is_provisional_placeholder_audit=is_provisional_placeholder_audit,
        sealed_test_authorized=sealed_authorized,
    )


def save_pre_test_qc_decision(decision: PreTestQCDecision, path: str | Path) -> Path:
    out_p = Path(path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    raw = asdict(decision)
    raw["active_interactions"] = list(decision.active_interactions)
    out_p.write_text(json.dumps(raw, indent=2), encoding="utf-8")
    return out_p


def load_pre_test_qc_decision(path: str | Path, *, verify_sha256: bool = True) -> PreTestQCDecision:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    protocol_id = str(raw["protocol_id"])
    overall_ok = bool(raw["all_mandatory_gates_passed_for_language_test"])
    active_ints = tuple(str(x) for x in raw["active_interactions"])
    h2_enabled = bool(raw["h2_competition_test_enabled"])
    precision_regime = str(raw["precision_regime_label"])
    g1_rep = dict(raw["gate1_filing_accuracy"])
    g2_rep = dict(raw["gate2_peer_validity"])
    g3_rep = dict(raw["gate3_evidence_quality"])
    g4_rep = dict(raw["gate4_coverage_and_precision"])
    stored_sha = str(raw["decision_sha256"])
    is_prov = bool(raw.get("is_provisional_placeholder_audit", False))
    sealed_auth = bool(
        raw.get(
            "sealed_test_authorized",
            bool(g1_rep.get("passed", False) and g2_rep.get("passed", False) and not is_prov),
        )
    )

    if verify_sha256:
        expected_sha = _compute_decision_sha256(
            protocol_id=protocol_id,
            overall_ok=overall_ok,
            active_interactions=active_ints,
            h2_enabled=h2_enabled,
            precision_regime=precision_regime,
            g1_rep=g1_rep,
            g2_rep=g2_rep,
            g3_rep=g3_rep,
            g4_rep=g4_rep,
            is_provisional_placeholder_audit=is_prov,
            sealed_test_authorized=sealed_auth,
        )
        if expected_sha != stored_sha:
            raise ValueError(
                f"PreTestQCDecision SHA-256 mismatch (expected {expected_sha[:16]}..., got {stored_sha[:16]}...): "
                "decision file was modified or corrupted after signing."
            )

    return PreTestQCDecision(
        protocol_id=protocol_id,
        all_mandatory_gates_passed_for_language_test=overall_ok,
        active_interactions=active_ints,
        h2_competition_test_enabled=h2_enabled,
        precision_regime_label=precision_regime,
        gate1_filing_accuracy=g1_rep,
        gate2_peer_validity=g2_rep,
        gate3_evidence_quality=g3_rep,
        gate4_coverage_and_precision=g4_rep,
        decision_sha256=stored_sha,
        is_provisional_placeholder_audit=is_prov,
        sealed_test_authorized=sealed_auth,
    )


def assert_sealed_eval_authorized(decision: PreTestQCDecision) -> str:
    """Enforce Proposal Pages 9-10 sealed-test boundary before opening `2022-2025` historical_test.

    Raises `PermissionError` if provisional placeholder audit counts were used or if Gate 1
    (Filing & Timing Accuracy) or Gate 2 (Peer Validity) failed. Returns:
      - `"language_and_numerical_authorized"` if `active_interactions` is non-empty (`("D", "C")` or `("D",)`),
      - `"numerical_and_extraction_only"` if Gate 3 failed on `D` (`active_interactions == ()`).
    """
    if decision.is_provisional_placeholder_audit:
        raise PermissionError(
            "Sealed 2022-2025 historical_test is LOCKED: PreTestQCDecision was created with provisional "
            "placeholder audit counts. Complete human Gate 1-3 audits and rerun `evaluate-v2-qc-gates` first."
        )
    if not bool(decision.gate1_filing_accuracy.get("passed", False)):
        raise PermissionError(
            "Sealed 2022-2025 historical_test is LOCKED: Gate 1 (Filing & Timing Accuracy) failed "
            f"(accuracy={decision.gate1_filing_accuracy.get('accuracy')}, "
            f"timing_violations={decision.gate1_filing_accuracy.get('known_timing_violations')})."
        )
    if not bool(decision.gate2_peer_validity.get("passed", False)):
        raise PermissionError(
            "Sealed 2022-2025 historical_test is LOCKED: Gate 2 (Peer Rivalry Validity) failed "
            f"(valid_fraction={decision.gate2_peer_validity.get('valid_fraction')})."
        )
    if not decision.sealed_test_authorized:
        raise PermissionError("Sealed 2022-2025 historical_test is LOCKED by PreTestQCDecision.")
    if not decision.active_interactions:
        return "numerical_and_extraction_only"
    return "language_and_numerical_authorized"


_GATE3_MASKED_LANGUAGE_PRED_COLS: tuple[str, ...] = (
    "pred_a_dict_pp",
    "pred_a_pp",
    "pred_g_capacity_pp",
    "pred_g_dict_pp",
    "pred_g_pp",
    "pred_m4_pp",
    "pred_m5_dict_pp",
    "pred_m5_core_pp",
    "pred_m5_full_pp",
    "pred_m5_pp",
    "pred_m6_pp",
)


def mask_unsealed_language_outputs_for_gate3_halt(
    scored_rows: list[dict[str, Any]],
    model_diagnostics: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Strip unsealed language model forecasts & coefficients when Gate 3 halts language claims (Proposal Page 9).

    Preserves numerical ladder predictions (`pred_z_pp..pred_n_gbt_pp`) and extracted attribution diagnostics
    while guaranteeing zero unsealed `Model A` / `Model G` forecasts or weights leak into exported bundles.
    """
    masked_rows: list[dict[str, Any]] = []
    for r in scored_rows:
        rc = {k: v for k, v in r.items() if k not in _GATE3_MASKED_LANGUAGE_PRED_COLS}
        masked_rows.append(rc)

    masked_diag = dict(model_diagnostics)
    last_c = dict(masked_diag.get("last_fold_coefs") or {})
    for lk in ("a", "a_dict", "g_capacity", "g_dict", "g"):
        last_c.pop(lk, None)
    masked_diag["last_fold_coefs"] = last_c

    cleaned_hist: list[dict[str, Any]] = []
    for fh in masked_diag.get("fold_coef_history") or []:
        fhc = {k: v for k, v in fh.items() if k not in {"a_coefs", "g_coefs", "g_converged", "g_iters"}}
        cleaned_hist.append(fhc)
    masked_diag["fold_coef_history"] = cleaned_hist
    masked_diag["language_forecasts_masked_by_qc_gate3"] = True
    return masked_rows, masked_diag


def classify_v2_empirical_outcome_taxonomy(
    *,
    g_vs_a_gain_pp: float,
    g_vs_a_ci_low_pp: float,
    g_mae_pp: float,
    a_mae_pp: float,
    n_mae_pp: float,
    o_mae_pp: float,
    exceeds_shuffle_95pct: bool,
    h2_report: dict[str, Any] | None = None,
    practical_threshold_pp: float = 0.10,
) -> dict[str, Any]:
    """Codify Proposal Page 9's pre-committed scientific decision boundary and absent-effect reporting rules."""
    positive_headline = (
        g_vs_a_gain_pp >= practical_threshold_pp
        and g_vs_a_ci_low_pp > 0.0
        and g_mae_pp < n_mae_pp
        and exceeds_shuffle_95pct
    )
    if positive_headline:
        regime = "positive_conditional_transfer_headline"
        summary = (
            "Conditional explanation-weighted transfer (Model G) reduced forecast error over Additive language "
            "(Model A) and Numerical peers (Model N) by >= 0.10 pp with a positive block-bootstrap lower bound "
            "and exceeded the 95th percentile of within-(SIC2, quarter) source-shuffled explanations."
        )
    elif a_mae_pp < n_mae_pp - 1e-4:
        regime = "additive_text_only_conditional_unproven"
        summary = (
            "Broader additive text features (Model A) improved over Numerical peers (Model N), "
            "while conditional surprise-by-explanation slope adjustments (Model G vs. Model A) did not "
            "clear the pre-committed headline decision boundary."
        )
    elif n_mae_pp < o_mae_pp - 1e-4:
        regime = "numerical_peer_transfer_only_text_unproven"
        summary = (
            "Early-reporting peer numerical surprises (Model N) improved over own-company history (Model O), "
            "while conditional text attributions added no demonstrated out-of-sample gain."
        )
    else:
        regime = "inconclusive_wide_interval_or_null"
        summary = "Out-of-sample intervals remain wide or null across the peer transfer hierarchy; result is inconclusive."

    caveats: list[str] = []
    comp_regime = str((h2_report or {}).get("competitive_transfer_regime") or "")
    if comp_regime != "genuinely_negative_competitive_transfer":
        caveats.append("do_not_reframe_weak_competition_effect_as_customer_theft")

    return {
        "outcome_regime": regime,
        "positive_headline_criteria_met": positive_headline,
        "scientific_interpretation": summary,
        "mandatory_reporting_caveats": caveats,
    }
