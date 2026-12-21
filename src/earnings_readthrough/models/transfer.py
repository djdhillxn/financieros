"""Text-Conditioned Cross-Company Transfer Models (`M4`, `M5`, `M6`).

Builds strictly on top of the frozen `M1` pre-season expectations and `M3` numerical peer set:
  - M4 (Financial Sentiment Control): Modulates peer surprises with Loughran-McDonald net
        sentiment, uncertainty, and ChronoBERT overall document tone.
  - M5 (De-Biased Structured Economic Attribution Gate — Primary Hypothesis Test):
        1. Adjusts peer surprises toward organic/constant-currency growth when disclosed.
        2. Separates positive peer beats `s_+` from negative peer misses `s_-` interacted with
           channel activation intensities `|z_c|` (addressing Kimbrough & Wang 2014 self-serving
           attribution bias without sign-inversion errors across quadrants).
        3. Includes multi-peer macro corroboration (`concordance`) when >=2 peers report
           consistent external demand/pricing shocks, plus direct signed pricing/share/forward
           impulses for in-line reporters (`s_j ~ 0`, e.g., Delta Q2 2024 TRASM warning).
  - M6 (Segment-Routed + Null-Space Projected Transfer Gate):
        Re-weights peers via Discourse-to-Item-1 paragraph similarity `w_{ij}(z_{j,t})` and
        augments M5 with AlphaSteer-inspired null-space orthogonalized ChronoBERT directions.
"""

from __future__ import annotations

import math
from typing import Any

from earnings_readthrough.deacs_schema import DEACS_CHANNELS
from earnings_readthrough.graph.segment_router import compute_segment_routed_weight
from earnings_readthrough.models.baselines import PEER_NUMERICAL_FEATURE_NAMES
from earnings_readthrough.models.linear_huber import RegularizedHuberModel
from earnings_readthrough.models.nullspace import NullSpaceProjector

M4_FEATURE_NAMES: tuple[str, ...] = PEER_NUMERICAL_FEATURE_NAMES + (
    "srs_x_lm_net_sent",
    "srs_x_lm_unc",
    "srs_x_student_tone",
    "direct_lm_net_sent",
    "direct_student_tone",
)

# 19 interpretable economic spillover parameters for M5
M5_FEATURE_NAMES: tuple[str, ...] = (
    "clean_srs_base",
    "organic_wedge_adjustment",
    "log1p_peer_count_scaled",
    "peer_srs_dispersion_scaled",
    # Positive-surprise (beat) channel transfer gates: s_+ * |z_c|
    "beat_x_c1_demand",
    "beat_x_c2_pricing",
    "beat_x_c3_comp_share",
    "beat_x_c4_supply_chain",
    "beat_x_c5_idiosyncratic",
    "beat_x_c6_inorganic",
    # Negative-surprise (miss) channel transfer gates: s_- * |z_c|
    "miss_x_c1_demand",
    "miss_x_c2_pricing",
    "miss_x_c3_comp_share",
    "miss_x_c4_supply_chain",
    "miss_x_c5_idiosyncratic",
    "miss_x_c6_inorganic",
    # Multi-peer external-shock corroboration & direct directional impulses (active even when s_j ~ 0)
    "multi_peer_concordance_x_srs",
    "direct_signed_demand_pricing_forward",
    "direct_signed_competitive_share",
)


def extract_embeddings_by_accession(
    nlp_by_accession: dict[str, dict[str, Any]],
) -> dict[str, list[float]]:
    """Extract compact unique-accession `release_embedding` lookup table (zero per-edge duplication)."""
    out: dict[str, list[float]] = {}
    for acc, sig in nlp_by_accession.items():
        emb = sig.get("release_embedding")
        if emb is not None:
            out[str(acc)] = emb
    return out


def attach_nlp_signals_to_panel(
    panel_rows: list[dict[str, Any]],
    nlp_by_accession: dict[str, dict[str, Any]],
    item1_para_embs_by_accession: dict[str, list[list[float]]] | None = None,
    include_embeddings_in_peer_dicts: bool = True,
) -> list[dict[str, Any]]:
    """Enrich each announced peer record inside panel_rows with sentiment, DEACS scores, and routed weights.

    Pass `include_embeddings_in_peer_dicts=False` alongside `embeddings_by_accession` in
    `run_expanding_window_transfer_models` when serializing large panels to avoid duplicating
    768-float embedding lists across peer edges.
    """
    enriched_rows: list[dict[str, Any]] = []
    for r in panel_rows:
        rc = dict(r)
        t_acc10 = str(rc.get("latest_10k_accession_pit") or "")
        target_paras = (
            item1_para_embs_by_accession.get(t_acc10, [])
            if item1_para_embs_by_accession is not None
            else []
        )

        new_peers: list[dict[str, Any]] = []
        for p in rc.get("announced_peers") or []:
            pc = dict(p)
            acc8 = str(pc.get("peer_8k_accession") or "")
            sig = nlp_by_accession.get(acc8, {})

            pc["lm_net_sentiment"] = float(sig.get("lm_net_sentiment", 0.0))
            pc["lm_unc_pct"] = float(sig.get("lm_unc_pct", 0.0))
            pc["student_tone"] = float(sig.get("student_tone", 0.0))
            ch_vec = [float(sig.get(f"stu_{c}_score", sig.get(f"{c}_score", 0.0))) for c in DEACS_CHANNELS]
            pc["deacs_scores"] = ch_vec
            if include_embeddings_in_peer_dicts and sig.get("release_embedding") is not None:
                pc["release_embedding"] = sig.get("release_embedding")
            else:
                pc.pop("release_embedding", None)

            span_emb = sig.get("driver_span_embedding")
            w_lex = float(pc["w_tnic"])
            pc["w_routed"] = (
                round(compute_segment_routed_weight(w_lex, target_paras, span_emb, alpha=0.55), 6)
                if w_lex > 0.0
                else 0.0
            )
            new_peers.append(pc)
        rc["announced_peers"] = new_peers
        enriched_rows.append(rc)
    return enriched_rows


def build_m4_feature_vector(row: dict[str, Any], half_life_days: float = 14.0) -> list[float]:
    sigma_i = float(row["sigma_i_pp"])
    decay_k = math.log(2.0) / max(half_life_days, 1.0)
    peers = [p for p in (row.get("announced_peers") or []) if float(p["w_tnic"]) > 0.0]
    if not peers:
        return [0.0] * len(M4_FEATURE_NAMES)

    weights = [float(p["w_tnic"]) * math.exp(-decay_k * float(p.get("age_at_tau_days", 0.0))) for p in peers]
    denom = max(sum(weights), 1.0)
    srs_list = [float(p["peer_srs"]) for p in peers]

    w_srs = sum(w * s for w, s in zip(weights, srs_list)) / denom
    mean_s = sum(srs_list) / len(srs_list)
    disp = math.sqrt(sum((s - mean_s) ** 2 for s in srs_list) / len(srs_list)) if len(srs_list) >= 2 else 0.0

    srs_lm = sum(w * s * float(p.get("lm_net_sentiment", 0.0)) for w, s, p in zip(weights, srs_list, peers)) / denom
    srs_unc = sum(w * s * float(p.get("lm_unc_pct", 0.0)) for w, s, p in zip(weights, srs_list, peers)) / denom
    srs_tone = sum(w * s * float(p.get("student_tone", 0.0)) for w, s, p in zip(weights, srs_list, peers)) / denom
    dir_lm = sum(w * float(p.get("lm_net_sentiment", 0.0)) for w, p in zip(weights, peers)) / denom
    dir_tone = sum(w * float(p.get("student_tone", 0.0)) for w, p in zip(weights, peers)) / denom

    return [
        sigma_i * w_srs,
        sigma_i * math.log1p(len(peers)),
        sigma_i * disp,
        sigma_i * srs_lm,
        sigma_i * srs_unc,
        sigma_i * srs_tone,
        sigma_i * dir_lm,
        sigma_i * dir_tone,
    ]


def build_m5_feature_vector(
    row: dict[str, Any],
    half_life_days: float = 14.0,
    use_routed_weights: bool = False,
) -> list[float]:
    """Construct the 19-feature sign-asymmetric economic attribution transfer vector."""
    sigma_i = float(row["sigma_i_pp"])
    decay_k = math.log(2.0) / max(half_life_days, 1.0)
    w_key = "w_routed" if use_routed_weights else "w_tnic"
    peers = [p for p in (row.get("announced_peers") or []) if float(p.get(w_key, p["w_tnic"])) > 0.0]
    if not peers:
        return [0.0] * len(M5_FEATURE_NAMES)

    weights = [
        float(p.get(w_key, p["w_tnic"])) * math.exp(-decay_k * float(p.get("age_at_tau_days", 0.0)))
        for p in peers
    ]
    denom = max(sum(weights), 1.0)

    # Pre-compute cross-peer external macro/pricing claim average for Kimbrough-Wang concordance
    ext_signs = [
        0.5 * (float(p["deacs_scores"][0]) + float(p["deacs_scores"][1]))
        if p.get("deacs_scores")
        else 0.0
        for p in peers
    ]

    clean_srs_acc = 0.0
    org_wedge_acc = 0.0
    beat_ch = [0.0] * 6  # c1..c6
    miss_ch = [0.0] * 6  # c1..c6
    conc_acc = 0.0
    dir_macro_acc = 0.0
    dir_comp_acc = 0.0
    srs_list: list[float] = []

    for idx, (w, p) in enumerate(zip(weights, peers)):
        srs = float(p["peer_srs"])
        srs_list.append(srs)
        sig_j = max(float(p.get("peer_sigma_pp", sigma_i)), 1.0)
        wedge_srs = float(p.get("organic_minus_gaap_wedge_pp", 0.0)) / sig_j
        # Clean surprise incorporates quantitative organic-minus-GAAP bridge
        s_clean = max(min(srs + wedge_srs, 6.0), -6.0)
        s_pos = max(s_clean, 0.0)
        s_neg = min(s_clean, 0.0)

        z = p.get("deacs_scores") or [0.0] * 7
        # Channel activation intensities a_c = |z_c| in [0, 1] prevent (-z)*(-s) > 0 sign flip!
        acts = [min(abs(float(z[c])), 1.0) for c in range(6)]

        clean_srs_acc += w * s_clean
        org_wedge_acc += w * wedge_srs
        for c in range(6):
            beat_ch[c] += w * s_pos * acts[c]
            miss_ch[c] += w * s_neg * acts[c]

        # Concordance: agreement between peer idx's external claim and OTHER announced peers' external claims
        if len(peers) >= 2:
            others_mean = (sum(ext_signs) - ext_signs[idx]) / (len(peers) - 1)
            concordance = ext_signs[idx] * others_mean  # >0 when corroborated, <0 when contradicted!
            conc_acc += w * concordance * s_clean

        # Direct signed directional impulses (informative even when s_clean ~ 0)
        dir_macro_acc += w * (0.45 * float(z[0]) + 0.35 * float(z[1]) + 0.20 * float(z[6]))
        dir_comp_acc += w * float(z[2])

    mean_s = sum(srs_list) / len(srs_list)
    disp = math.sqrt(sum((s - mean_s) ** 2 for s in srs_list) / len(srs_list)) if len(srs_list) >= 2 else 0.0

    raw_feats = [
        clean_srs_acc / denom,
        org_wedge_acc / denom,
        math.log1p(len(peers)),
        disp,
        *(v / denom for v in beat_ch),
        *(v / denom for v in miss_ch),
        conc_acc / denom,
        dir_macro_acc / denom,
        dir_comp_acc / denom,
    ]
    return [sigma_i * x for x in raw_feats]


def _build_peer_nuisance_row(peer: dict[str, Any], sector: str) -> list[float]:
    srs = float(peer.get("peer_srs", 0.0))
    return [
        1.0 if sector == "airlines_transport" else 0.0,
        1.0 if sector == "enterprise_software" else 0.0,
        1.0 if sector == "medtech_industrials" else 0.0,
        1.0 if sector == "retail_consumer" else 0.0,
        1.0 if sector == "semis_hardware" else 0.0,
        float(peer.get("lm_net_sentiment", 0.0)),
        float(peer.get("lm_unc_pct", 0.0)),
        float(peer.get("student_tone", 0.0)),
        1.0 if srs > 0 else (-1.0 if srs < 0 else 0.0),
    ]


def _resolve_peer_embedding(
    peer: dict[str, Any],
    embeddings_by_accession: dict[str, list[float]] | None,
) -> list[float] | None:
    if embeddings_by_accession is not None:
        acc = str(peer.get("peer_8k_accession") or "")
        if acc in embeddings_by_accession:
            return embeddings_by_accession[acc]
    return peer.get("release_embedding")


def build_m6_nullspace_extra_features(
    row: dict[str, Any],
    projector: NullSpaceProjector,
    half_life_days: float = 14.0,
    embeddings_by_accession: dict[str, list[float]] | None = None,
) -> list[float]:
    """Compute null-space projected ChronoBERT coordinates gated by peer surprise."""
    k_dim = projector.n_pls_directions
    sigma_i = float(row["sigma_i_pp"])
    decay_k = math.log(2.0) / max(half_life_days, 1.0)
    peers = [p for p in (row.get("announced_peers") or []) if float(p.get("w_routed", p["w_tnic"])) > 0.0]
    if not peers or not projector.pls_directions_:
        return [0.0] * k_dim

    weights = [
        float(p.get("w_routed", p["w_tnic"])) * math.exp(-decay_k * float(p.get("age_at_tau_days", 0.0)))
        for p in peers
    ]
    denom = max(sum(weights), 1.0)
    acc = [0.0] * k_dim
    for w, p in zip(weights, peers):
        srs = float(p["peer_srs"])
        coords = projector.extract_nullspace_pls_scores(_resolve_peer_embedding(p, embeddings_by_accession))
        for idx in range(k_dim):
            acc[idx] += w * srs * coords[idx]
    return [sigma_i * (v / denom) for v in acc]


def run_expanding_window_transfer_models(
    baseline_panel_rows: list[dict[str, Any]],
    l2_m4: float = 6.0,
    l2_m5: float = 8.0,
    l2_m6: float = 10.0,
    huber_delta: float = 1.5,
    half_life_days: float = 14.0,
    n_nullspace_dims: int = 4,
    min_train_rows: int = 12,
    embeddings_by_accession: dict[str, list[float]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Generate strictly out-of-sample expanding-window predictions for M4, M5, and M6."""
    by_q: dict[str, list[dict[str, Any]]] = {}
    for r in baseline_panel_rows:
        by_q.setdefault(str(r["calendar_quarter"]), []).append(r)
    ordered_qs = sorted(by_q.keys())

    output_rows: list[dict[str, Any]] = []
    history_pool: list[dict[str, Any]] = []

    last_m4_coefs: dict[str, float] = {}
    last_m5_coefs: dict[str, float] = {}
    last_m6_coefs: dict[str, float] = {}
    max_orth_err = 0.0

    m6_names = M5_FEATURE_NAMES + tuple(f"nullspace_pls_{k+1}_x_srs" for k in range(n_nullspace_dims))

    for cal_q in ordered_qs:
        cur_rows = by_q[cal_q]
        earliest_tau_in_q = min(str(r["forecast_tau_et"])[:10] for r in cur_rows)

        elig_tr = [
            hr
            for hr in history_pool
            if not hr.get("is_warmup_quarter", False)
            and int(hr.get("num_announced_tnic_peers", 0)) > 0
            and str(hr["target_earliest_reveal_et"])[:10] < earliest_tau_in_q
        ]

        if len(elig_tr) >= min_train_rows:
            # Fit NullSpaceProjector strictly on eligible historical peer embeddings
            tr_embs: list[list[float]] = []
            tr_nuis: list[list[float]] = []
            tr_spill_y: list[float] = []
            for hr in elig_tr:
                y_res_norm = (float(hr["y_target_pp"]) - float(hr["pred_m3_pp"])) / max(
                    float(hr["sigma_i_pp"]), 1.0
                )
                sec = str(hr.get("sector", ""))
                for p in hr.get("announced_peers") or []:
                    emb = _resolve_peer_embedding(p, embeddings_by_accession)
                    if emb and float(p.get("w_tnic", 0.0)) > 0.0 and abs(float(p.get("peer_srs", 0.0))) >= 0.25:
                        tr_embs.append(emb)
                        tr_nuis.append(_build_peer_nuisance_row(p, sec))
                        # Target ratio: residual target movement aligned with peer surprise sign
                        tr_spill_y.append(y_res_norm * (1.0 if float(p["peer_srs"]) >= 0 else -1.0))

            projector = NullSpaceProjector(n_pls_directions=n_nullspace_dims)
            if len(tr_embs) >= min_train_rows:
                projector.fit(tr_embs, tr_nuis, tr_spill_y)
                sample_proj = projector.project_one(tr_embs[0])
                max_orth_err = max(max_orth_err, projector.max_nuisance_inner_product(sample_proj))

            y_res_tr = [float(hr["y_target_pp"]) - float(hr["pred_m1_pp"]) for hr in elig_tr]
            x_m4_tr = [build_m4_feature_vector(hr, half_life_days) for hr in elig_tr]
            x_m5_tr = [build_m5_feature_vector(hr, half_life_days, use_routed_weights=False) for hr in elig_tr]
            x_m6_tr = [
                build_m5_feature_vector(hr, half_life_days, use_routed_weights=True)
                + build_m6_nullspace_extra_features(hr, projector, half_life_days, embeddings_by_accession)
                for hr in elig_tr
            ]

            mdl_m4 = RegularizedHuberModel(l2_penalty=l2_m4, huber_delta=huber_delta).fit(
                x_m4_tr, y_res_tr, M4_FEATURE_NAMES
            )
            mdl_m5 = RegularizedHuberModel(l2_penalty=l2_m5, huber_delta=huber_delta).fit(
                x_m5_tr, y_res_tr, M5_FEATURE_NAMES
            )
            mdl_m6 = RegularizedHuberModel(l2_penalty=l2_m6, huber_delta=huber_delta).fit(
                x_m6_tr, y_res_tr, m6_names
            )

            last_m4_coefs = mdl_m4.coef_dict()
            last_m5_coefs = mdl_m5.coef_dict()
            last_m6_coefs = mdl_m6.coef_dict()

            rev_m4 = mdl_m4.predict([build_m4_feature_vector(r, half_life_days) for r in cur_rows])
            rev_m5 = mdl_m5.predict(
                [build_m5_feature_vector(r, half_life_days, use_routed_weights=False) for r in cur_rows]
            )
            rev_m6 = mdl_m6.predict(
                [
                    build_m5_feature_vector(r, half_life_days, use_routed_weights=True)
                    + build_m6_nullspace_extra_features(r, projector, half_life_days, embeddings_by_accession)
                    for r in cur_rows
                ]
            )

            for idx, r in enumerate(cur_rows):
                rc = dict(r)
                has_p = int(r.get("num_announced_tnic_peers", 0)) > 0
                base_m1 = float(r["pred_m1_pp"])
                rc["pred_m4_pp"] = round(base_m1 + (rev_m4[idx] if has_p else 0.0), 4)
                rc["pred_m5_pp"] = round(base_m1 + (rev_m5[idx] if has_p else 0.0), 4)
                rc["pred_m6_pp"] = round(base_m1 + (rev_m6[idx] if has_p else 0.0), 4)
                output_rows.append(rc)
        else:
            for r in cur_rows:
                rc = dict(r)
                m3 = float(r["pred_m3_pp"])
                rc["pred_m4_pp"] = m3
                rc["pred_m5_pp"] = m3
                rc["pred_m6_pp"] = m3
                output_rows.append(rc)

        history_pool.extend(cur_rows)

    diagnostics = {
        "last_fold_m4_coefs": last_m4_coefs,
        "last_fold_m5_coefs": last_m5_coefs,
        "last_fold_m6_coefs": last_m6_coefs,
        "max_nullspace_orthogonality_error": max_orth_err,
    }
    return output_rows, diagnostics
