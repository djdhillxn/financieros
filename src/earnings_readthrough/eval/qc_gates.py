"""Pre-Test Quality Control Gates & Sealed-Test Decision Lock (Proposal Page 9).

Codifies the four mandatory pre-test operating rules BEFORE unsealing `2022-2025`:
  1. Filing Accuracy Gate: `>= 98%` accurate extraction tuples on audited development records
     and `0` known timing violations.
  2. Peer Validity Gate: `>= 45 / 60` (`>= 75%`) shared product/customer market pairs on blind
     development rivalry review.
  3. Evidence Quality & Automatic `C`-Contingency Gate:
     - Requires `>= 20` true positives and `>= 75%` precision for each `D` and `C` classifier
       on the blind audit (plus `>= 50` distinct positive source releases in estimation).
     - **If only `C` fails, automatically drops `C` and H2 before testing (`active_interactions = ("D",)`).**
     - **If `D` fails, halts language testing and reports extraction + numerical results only.**
  4. Forecast Coverage & Precision Gate:
     - Targets `>= 30` scored targets and `>= 10` unique sources per quarter in `>= 75%` of
       validation quarters.
     - Compares rolling validation quarterly gain spread against the `0.10 pp` practical hurdle,
       labeling the experiment `"exploratory_wide_uncertainty"` before scoring test if uncertainty
       dwarfs `0.10 pp`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import statistics
from typing import Any

from earnings_readthrough.config import QCGatesConfig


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
) -> PreTestQCDecision:
    """Evaluate Gates 1-4 strictly on pre-test development/validation data and lock test specification."""
    # --- Gate 1: Filing & Timing Accuracy ---
    f_acc = (filing_audit_correct / filing_audit_total) if filing_audit_total > 0 else 0.0
    g1_pass = (
        filing_audit_total > 0
        and f_acc >= qc_cfg.min_filing_audit_accuracy
        and known_timing_violations == 0
    )
    g1_rep = {
        "passed": g1_pass,
        "audited_records": filing_audit_total,
        "correct_records": filing_audit_correct,
        "accuracy": round(f_acc, 4),
        "known_timing_violations": known_timing_violations,
        "required_accuracy": qc_cfg.min_filing_audit_accuracy,
    }

    # --- Gate 2: Peer Validity ---
    req_peer_ratio = qc_cfg.min_peer_rivalry_valid_pairs / max(qc_cfg.peer_rivalry_sample_size, 1)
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

    # --- Count distinct positive source releases in pre-test estimation/validation panel ---
    dev_only = [r for r in dev_enriched_rows if str(r.get("split_name")) in {"train", "validation"}]
    pos_D_sources = {
        str(r.get("primary_source_8k_accession"))
        for r in dev_only
        if float(r.get("source_D_score", 0.0)) > 0.0 and r.get("primary_source_8k_accession")
    }
    pos_C_sources = {
        str(r.get("primary_source_8k_accession"))
        for r in dev_only
        if float(r.get("source_C_score", 0.0)) > 0.0 and r.get("primary_source_8k_accession")
    }

    # --- Gate 3: Evidence Quality & Automatic `C`-Contingency ---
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
        active_ints: tuple[str, ...] = ("D", "C")
        h2_enabled = True
        contingency_action = "full_D_and_C_enabled"
    elif d_audit_ok and not c_audit_ok:
        active_ints = ("D",)
        h2_enabled = False
        contingency_action = "dropped_C_and_withheld_H2_before_testing_use_s_x_D_only"
    else:
        active_ints = ()
        h2_enabled = False
        contingency_action = "halted_language_claims_report_extraction_and_numerical_only"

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

    # --- Gate 4: Forecast Coverage & Development Error Precision ---
    val_rows = [r for r in dev_only if str(r.get("split_name")) == "validation"]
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
    g4_cov_pass = len(by_vq) > 0 and vq_frac >= qc_cfg.min_quarter_coverage_fraction - 1e-9

    val_q_sd = (
        statistics.stdev(validation_quarterly_gains_pp)
        if (validation_quarterly_gains_pp and len(validation_quarterly_gains_pp) >= 2)
        else 0.0
    )
    # Expected SE across 16 held-out quarters ~ val_q_sd / sqrt(16) = val_q_sd / 4
    projected_16q_se = val_q_sd / 4.0 if val_q_sd > 0 else 0.0
    precision_regime = (
        "exploratory_wide_uncertainty"
        if projected_16q_se > practical_threshold_pp * 1.5
        else "powered"
    )
    g4_rep = {
        "passed_coverage": g4_cov_pass,
        "validation_quarters_total": len(by_vq),
        "qualifying_validation_quarters": qualifying_vqs,
        "qualifying_quarter_fraction": round(vq_frac, 4),
        "validation_quarterly_gain_sd_pp": round(val_q_sd, 4),
        "projected_16q_se_pp": round(projected_16q_se, 4),
        "practical_threshold_pp": practical_threshold_pp,
        "precision_regime_label": precision_regime,
    }

    overall_ok = bool(g1_pass and g2_pass and d_audit_ok and g4_cov_pass)
    payload_for_hash = json.dumps(
        {
            "protocol_id": protocol_id,
            "overall_ok": overall_ok,
            "active_interactions": list(active_ints),
            "h2_enabled": h2_enabled,
            "precision_regime": precision_regime,
            "g1": g1_rep,
            "g2": g2_rep,
            "g3": g3_rep,
            "g4": g4_rep,
        },
        sort_keys=True,
    )
    sha = hashlib.sha256(payload_for_hash.encode("utf-8")).hexdigest()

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
    )


def save_pre_test_qc_decision(decision: PreTestQCDecision, path: str | Path) -> Path:
    out_p = Path(path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    raw = asdict(decision)
    raw["active_interactions"] = list(decision.active_interactions)
    out_p.write_text(json.dumps(raw, indent=2), encoding="utf-8")
    return out_p


def load_pre_test_qc_decision(path: str | Path) -> PreTestQCDecision:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return PreTestQCDecision(
        protocol_id=str(raw["protocol_id"]),
        all_mandatory_gates_passed_for_language_test=bool(raw["all_mandatory_gates_passed_for_language_test"]),
        active_interactions=tuple(str(x) for x in raw["active_interactions"]),
        h2_competition_test_enabled=bool(raw["h2_competition_test_enabled"]),
        precision_regime_label=str(raw["precision_regime_label"]),
        gate1_filing_accuracy=dict(raw["gate1_filing_accuracy"]),
        gate2_peer_validity=dict(raw["gate2_peer_validity"]),
        gate3_evidence_quality=dict(raw["gate3_evidence_quality"]),
        gate4_coverage_and_precision=dict(raw["gate4_coverage_and_precision"]),
        decision_sha256=str(raw["decision_sha256"]),
    )
