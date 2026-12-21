"""Text-Conditioned Cross-Company Transfer Models (`M4`, `M5_dict`, `M5_core`, `M5_full`, `M6`).

Builds strictly on top of frozen `M1` pre-season expectations and `M3` numerical peer sets across
an exact, nested scientific ladder on identical sample size `N`:
  - M4 (Financial Sentiment Control): Modulates peer surprises with Loughran-McDonald net
        sentiment, uncertainty, and ChronoBERT overall document tone.
  - M5_dict (Zero-LLM Phrase-Dictionary Attribution Benchmark): Feeds deterministic domain phrase
        and polarity rules (`dictionary_deacs.py`) into the 5-parameter economic attribution gate.
  - M5_core (Parsimonious 5-Parameter ChronoBERT Economic Gate):
        1. `core_clean_srs_base`: Organic/CC-adjusted peer surprise (+ baseline spillover),
        2. `core_shared_demand_pricing_gate`: Surprise x industry demand/pricing/forward intensity (+ amplifier),
        3. `core_competitive_idiosyncratic_gate`: Surprise x market-share/operational intensity (- dampener/reverser),
        4. `core_inorganic_fx_dampener`: Raw surprise x M&A/FX intensity minus organic bridge (- dampener),
        5. `core_multi_peer_macro_impulse`: Direct directional macro/pricing impulse + peer concordance (+).
  - M5_full (19-Parameter Sign-Asymmetric Economic Gate): Separates positive beats `s_+` from
        negative misses `s_-` across individual channels `c1..c6` plus concordance & direct impulses.
  - M5 (Primary Hypothesis Model): Defaults to the validation-selected winner (`m5_core` or `m5_full`).
  - M6 (Segment-Routed + Null-Space Projected Transfer Gate): Re-weights peers via Discourse-to-Item-1
        paragraph similarity `w_{ij}(z_{j,t})` and adds AlphaSteer-inspired null-space PLS directions.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

from earnings_readthrough.deacs_schema import DEACS_CHANNELS
from earnings_readthrough.eval.metrics import evaluate_model_ladder, filter_evaluation_slice
from earnings_readthrough.graph.segment_router import compute_segment_routed_weight
from earnings_readthrough.models.baselines import PEER_NUMERICAL_FEATURE_NAMES
from earnings_readthrough.models.linear_huber import RegularizedHuberModel
from earnings_readthrough.models.nullspace import NullSpaceProjector
from earnings_readthrough.nlp.dictionary_deacs import score_dictionary_deacs_channels

M4_FEATURE_NAMES: tuple[str, ...] = PEER_NUMERICAL_FEATURE_NAMES + (
    "srs_x_lm_net_sent",
    "srs_x_lm_unc",
    "srs_x_student_tone",
    "direct_lm_net_sent",
    "direct_student_tone",
)

# Parsimonious 5-parameter economically constrained transfer gate (shared by M5_dict and M5_core)
M5_CORE_FEATURE_NAMES: tuple[str, ...] = (
    "core_clean_srs_base",
    "core_shared_demand_pricing_gate",
    "core_competitive_idiosyncratic_gate",
    "core_inorganic_fx_dampener",
    "core_multi_peer_macro_impulse",
)

# 19 interpretable sign-asymmetric economic spillover parameters for M5_full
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


@dataclass(frozen=True)
class TransferHyperparams:
    l2_m4: float
    l2_m5_dict: float
    l2_m5_core: float
    l2_m5_full: float
    l2_m6: float
    n_nullspace_dims: int
    primary_m5_variant: str  # "m5_core" | "m5_full"
    validation_audit: dict[str, Any]


def _resolve_fold_month(row: dict[str, Any]) -> str:
    tm = row.get("tau_month")
    if tm:
        return str(tm)[:7]
    return str(row["forecast_tau_et"])[:7]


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
    """Enrich each announced peer record inside panel_rows with sentiment, dictionary & neural DEACS scores."""
    # Cache dictionary rule evaluations per unique 8-K accession so each release is regex-scored at most once
    dict_cache: dict[str, list[float]] = {}
    for acc, sig in nlp_by_accession.items():
        if "dict_deacs_scores" in sig and isinstance(sig["dict_deacs_scores"], list):
            dict_cache[str(acc)] = [float(x) for x in sig["dict_deacs_scores"]]
        elif f"dict_{DEACS_CHANNELS[0]}_score" in sig:
            dict_cache[str(acc)] = [float(sig.get(f"dict_{c}_score", 0.0)) for c in DEACS_CHANNELS]
        elif sig.get("clean_narrative") or sig.get("prose_narrative"):
            dict_cache[str(acc)] = score_dictionary_deacs_channels(
                str(sig.get("clean_narrative") or sig.get("prose_narrative"))
            )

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
            pc["dict_deacs_scores"] = dict_cache.get(acc8, [0.0] * len(DEACS_CHANNELS))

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


def build_m5_core_feature_vector(
    row: dict[str, Any],
    half_life_days: float = 14.0,
    use_routed_weights: bool = False,
    scores_key: str = "deacs_scores",
) -> list[float]:
    """Construct the parsimonious 5-parameter economically constrained attribution vector."""
    sigma_i = float(row["sigma_i_pp"])
    decay_k = math.log(2.0) / max(half_life_days, 1.0)
    w_key = "w_routed" if use_routed_weights else "w_tnic"
    peers = [p for p in (row.get("announced_peers") or []) if float(p.get(w_key, p["w_tnic"])) > 0.0]
    if not peers:
        return [0.0] * len(M5_CORE_FEATURE_NAMES)

    weights = [
        float(p.get(w_key, p["w_tnic"])) * math.exp(-decay_k * float(p.get("age_at_tau_days", 0.0)))
        for p in peers
    ]
    denom = max(sum(weights), 1.0)

    ext_signs = [
        0.5 * (float((p.get(scores_key) or [0.0] * 7)[0]) + float((p.get(scores_key) or [0.0] * 7)[1]))
        for p in peers
    ]

    clean_base_acc = 0.0
    shared_gate_acc = 0.0
    comp_idio_gate_acc = 0.0
    inorganic_damp_acc = 0.0
    macro_impulse_acc = 0.0

    for idx, (w, p) in enumerate(zip(weights, peers)):
        srs = float(p["peer_srs"])
        sig_j = max(float(p.get("peer_sigma_pp", sigma_i)), 1.0)
        wedge_srs = float(p.get("organic_minus_gaap_wedge_pp", 0.0)) / sig_j
        s_clean = max(min(srs + wedge_srs, 6.0), -6.0)

        z = p.get(scores_key) or [0.0] * 7
        acts = [min(abs(float(z[c])), 1.0) for c in range(7)]

        shared_intensity = max(acts[0], acts[1], acts[6])  # c1 demand, c2 pricing/capacity, c7 run-rate
        comp_idio_intensity = max(acts[2], acts[4])  # c3 competitive share, c5 firm-specific operational
        inorganic_intensity = acts[5]  # c6 M&A / FX / accounting wedge

        clean_base_acc += w * s_clean
        shared_gate_acc += w * s_clean * shared_intensity
        comp_idio_gate_acc += w * s_clean * comp_idio_intensity
        # Positive when GAAP beat was driven by inorganic/FX boost -> negative learned beta dampens GAAP beat
        inorganic_damp_acc += w * (srs * inorganic_intensity - wedge_srs)

        concord_term = 0.0
        if len(peers) >= 2:
            others_mean = (sum(ext_signs) - ext_signs[idx]) / (len(peers) - 1)
            concord_term = (ext_signs[idx] * others_mean) * s_clean
        direct_macro = 0.50 * float(z[0]) + 0.30 * float(z[1]) + 0.20 * float(z[6])
        macro_impulse_acc += w * (direct_macro + concord_term)

    return [
        sigma_i * (clean_base_acc / denom),
        sigma_i * (shared_gate_acc / denom),
        sigma_i * (comp_idio_gate_acc / denom),
        sigma_i * (inorganic_damp_acc / denom),
        sigma_i * (macro_impulse_acc / denom),
    ]


def build_m5_feature_vector(
    row: dict[str, Any],
    half_life_days: float = 14.0,
    use_routed_weights: bool = False,
    scores_key: str = "deacs_scores",
) -> list[float]:
    """Construct the 19-feature sign-asymmetric economic attribution transfer vector (`M5_full`)."""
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

    ext_signs = [
        0.5 * (float((p.get(scores_key) or [0.0] * 7)[0]) + float((p.get(scores_key) or [0.0] * 7)[1]))
        for p in peers
    ]

    clean_srs_acc = 0.0
    org_wedge_acc = 0.0
    beat_ch = [0.0] * 6
    miss_ch = [0.0] * 6
    conc_acc = 0.0
    dir_macro_acc = 0.0
    dir_comp_acc = 0.0
    srs_list: list[float] = []

    for idx, (w, p) in enumerate(zip(weights, peers)):
        srs = float(p["peer_srs"])
        srs_list.append(srs)
        sig_j = max(float(p.get("peer_sigma_pp", sigma_i)), 1.0)
        wedge_srs = float(p.get("organic_minus_gaap_wedge_pp", 0.0)) / sig_j
        s_clean = max(min(srs + wedge_srs, 6.0), -6.0)
        s_pos = max(s_clean, 0.0)
        s_neg = min(s_clean, 0.0)

        z = p.get(scores_key) or [0.0] * 7
        acts = [min(abs(float(z[c])), 1.0) for c in range(6)]

        clean_srs_acc += w * s_clean
        org_wedge_acc += w * wedge_srs
        for c in range(6):
            beat_ch[c] += w * s_pos * acts[c]
            miss_ch[c] += w * s_neg * acts[c]

        if len(peers) >= 2:
            others_mean = (sum(ext_signs) - ext_signs[idx]) / (len(peers) - 1)
            concordance = ext_signs[idx] * others_mean
            conc_acc += w * concordance * s_clean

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
    *,
    l2_m5_dict: float | None = None,
    l2_m5_core: float | None = None,
    l2_m5_full: float | None = None,
    primary_m5_variant: str = "m5_core",
    huber_delta: float = 1.5,
    half_life_days: float = 14.0,
    n_nullspace_dims: int = 4,
    min_train_rows: int = 12,
    embeddings_by_accession: dict[str, list[float]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Generate strictly out-of-sample monthly expanding-window predictions for M4, M5_dict, M5_core, M5_full, M5, and M6."""
    if primary_m5_variant not in {"m5_core", "m5_full"}:
        raise ValueError(f"primary_m5_variant must be 'm5_core' or 'm5_full'; got {primary_m5_variant}")

    eff_l2_dict = l2_m5_dict if l2_m5_dict is not None else l2_m5
    eff_l2_core = l2_m5_core if l2_m5_core is not None else max(l2_m5 * 0.5, 0.5)
    eff_l2_full = l2_m5_full if l2_m5_full is not None else l2_m5

    by_fold: dict[str, list[dict[str, Any]]] = {}
    for r in baseline_panel_rows:
        by_fold.setdefault(_resolve_fold_month(r), []).append(r)
    ordered_folds = sorted(by_fold.keys())

    output_rows: list[dict[str, Any]] = []
    history_pool: list[dict[str, Any]] = []

    last_m4_coefs: dict[str, float] = {}
    last_m5_dict_coefs: dict[str, float] = {}
    last_m5_core_coefs: dict[str, float] = {}
    last_m5_full_coefs: dict[str, float] = {}
    last_m6_coefs: dict[str, float] = {}
    fold_coef_history: list[dict[str, Any]] = []
    max_orth_err = 0.0

    m6_base_names = M5_CORE_FEATURE_NAMES if primary_m5_variant == "m5_core" else M5_FEATURE_NAMES
    m6_names = m6_base_names + tuple(f"nullspace_pls_{k+1}_x_srs" for k in range(n_nullspace_dims))

    for fold_key in ordered_folds:
        cur_rows = by_fold[fold_key]
        earliest_tau_in_fold = min(str(r["forecast_tau_et"])[:10] for r in cur_rows)

        elig_tr = [
            hr
            for hr in history_pool
            if not hr.get("is_warmup_quarter", False)
            and int(hr.get("num_announced_tnic_peers", 0)) > 0
            and str(hr["target_earliest_reveal_et"])[:10] < earliest_tau_in_fold
        ]

        if len(elig_tr) >= min_train_rows:
            projector = NullSpaceProjector(n_pls_directions=n_nullspace_dims)
            if n_nullspace_dims > 0:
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
                            tr_spill_y.append(y_res_norm * (1.0 if float(p["peer_srs"]) >= 0 else -1.0))

                if len(tr_embs) >= min_train_rows:
                    projector.fit(tr_embs, tr_nuis, tr_spill_y)
                    sample_proj = projector.project_one(tr_embs[0])
                    max_orth_err = max(max_orth_err, projector.max_nuisance_inner_product(sample_proj))

            y_res_tr = [float(hr["y_target_pp"]) - float(hr["pred_m1_pp"]) for hr in elig_tr]
            x_m4_tr = [build_m4_feature_vector(hr, half_life_days) for hr in elig_tr]
            x_dict_tr = [
                build_m5_core_feature_vector(hr, half_life_days, False, scores_key="dict_deacs_scores")
                for hr in elig_tr
            ]
            x_core_tr = [
                build_m5_core_feature_vector(hr, half_life_days, False, scores_key="deacs_scores")
                for hr in elig_tr
            ]
            x_full_tr = [
                build_m5_feature_vector(hr, half_life_days, False, scores_key="deacs_scores")
                for hr in elig_tr
            ]

            if primary_m5_variant == "m5_core":
                x_m6_tr = [
                    build_m5_core_feature_vector(hr, half_life_days, True, scores_key="deacs_scores")
                    + build_m6_nullspace_extra_features(hr, projector, half_life_days, embeddings_by_accession)
                    for hr in elig_tr
                ]
            else:
                x_m6_tr = [
                    build_m5_feature_vector(hr, half_life_days, True, scores_key="deacs_scores")
                    + build_m6_nullspace_extra_features(hr, projector, half_life_days, embeddings_by_accession)
                    for hr in elig_tr
                ]

            mdl_m4 = RegularizedHuberModel(l2_penalty=l2_m4, huber_delta=huber_delta).fit(
                x_m4_tr, y_res_tr, M4_FEATURE_NAMES
            )
            mdl_dict = RegularizedHuberModel(l2_penalty=eff_l2_dict, huber_delta=huber_delta).fit(
                x_dict_tr, y_res_tr, M5_CORE_FEATURE_NAMES
            )
            mdl_core = RegularizedHuberModel(l2_penalty=eff_l2_core, huber_delta=huber_delta).fit(
                x_core_tr, y_res_tr, M5_CORE_FEATURE_NAMES
            )
            mdl_full = RegularizedHuberModel(l2_penalty=eff_l2_full, huber_delta=huber_delta).fit(
                x_full_tr, y_res_tr, M5_FEATURE_NAMES
            )
            mdl_m6 = RegularizedHuberModel(l2_penalty=l2_m6, huber_delta=huber_delta).fit(
                x_m6_tr, y_res_tr, m6_names
            )

            last_m4_coefs = mdl_m4.coef_dict()
            last_m5_dict_coefs = mdl_dict.coef_dict()
            last_m5_core_coefs = mdl_core.coef_dict()
            last_m5_full_coefs = mdl_full.coef_dict()
            last_m6_coefs = mdl_m6.coef_dict()

            fold_coef_history.append(
                {
                    "fold": fold_key,
                    "n_train": len(elig_tr),
                    "m5_core_coefs": last_m5_core_coefs,
                    "m5_full_coefs": last_m5_full_coefs,
                }
            )

            rev_m4 = mdl_m4.predict([build_m4_feature_vector(r, half_life_days) for r in cur_rows])
            rev_dict = mdl_dict.predict(
                [
                    build_m5_core_feature_vector(r, half_life_days, False, scores_key="dict_deacs_scores")
                    for r in cur_rows
                ]
            )
            rev_core = mdl_core.predict(
                [
                    build_m5_core_feature_vector(r, half_life_days, False, scores_key="deacs_scores")
                    for r in cur_rows
                ]
            )
            rev_full = mdl_full.predict(
                [build_m5_feature_vector(r, half_life_days, False, scores_key="deacs_scores") for r in cur_rows]
            )

            if primary_m5_variant == "m5_core":
                rev_m6 = mdl_m6.predict(
                    [
                        build_m5_core_feature_vector(r, half_life_days, True, scores_key="deacs_scores")
                        + build_m6_nullspace_extra_features(r, projector, half_life_days, embeddings_by_accession)
                        for r in cur_rows
                    ]
                )
            else:
                rev_m6 = mdl_m6.predict(
                    [
                        build_m5_feature_vector(r, half_life_days, True, scores_key="deacs_scores")
                        + build_m6_nullspace_extra_features(r, projector, half_life_days, embeddings_by_accession)
                        for r in cur_rows
                    ]
                )

            for idx, r in enumerate(cur_rows):
                rc = dict(r)
                has_p = int(r.get("num_announced_tnic_peers", 0)) > 0
                base_m1 = float(r["pred_m1_pp"])
                rc["pred_m4_pp"] = round(base_m1 + (rev_m4[idx] if has_p else 0.0), 4)
                rc["pred_m5_dict_pp"] = round(base_m1 + (rev_dict[idx] if has_p else 0.0), 4)
                rc["pred_m5_core_pp"] = round(base_m1 + (rev_core[idx] if has_p else 0.0), 4)
                rc["pred_m5_full_pp"] = round(base_m1 + (rev_full[idx] if has_p else 0.0), 4)
                rc["pred_m5_pp"] = (
                    rc["pred_m5_core_pp"] if primary_m5_variant == "m5_core" else rc["pred_m5_full_pp"]
                )
                rc["pred_m6_pp"] = round(base_m1 + (rev_m6[idx] if has_p else 0.0), 4)
                output_rows.append(rc)
        else:
            for r in cur_rows:
                rc = dict(r)
                m3 = float(r["pred_m3_pp"])
                rc["pred_m4_pp"] = m3
                rc["pred_m5_dict_pp"] = m3
                rc["pred_m5_core_pp"] = m3
                rc["pred_m5_full_pp"] = m3
                rc["pred_m5_pp"] = m3
                rc["pred_m6_pp"] = m3
                output_rows.append(rc)

        history_pool.extend(cur_rows)

    diagnostics = {
        "primary_m5_variant": primary_m5_variant,
        "monthly_folds_processed": len(ordered_folds),
        "hyperparams_used": {
            "l2_m4": l2_m4,
            "l2_m5_dict": eff_l2_dict,
            "l2_m5_core": eff_l2_core,
            "l2_m5_full": eff_l2_full,
            "l2_m6": l2_m6,
            "n_nullspace_dims": n_nullspace_dims,
            "half_life_days": half_life_days,
        },
        "last_fold_m4_coefs": last_m4_coefs,
        "last_fold_m5_dict_coefs": last_m5_dict_coefs,
        "last_fold_m5_core_coefs": last_m5_core_coefs,
        "last_fold_m5_full_coefs": last_m5_full_coefs,
        "last_fold_m5_coefs": (
            last_m5_core_coefs if primary_m5_variant == "m5_core" else last_m5_full_coefs
        ),
        "last_fold_m6_coefs": last_m6_coefs,
        "fold_coef_history": fold_coef_history,
        "max_nullspace_orthogonality_error": max_orth_err,
    }
    return output_rows, diagnostics


def tune_transfer_hyperparameters_on_validation(
    enriched_panel_rows: list[dict[str, Any]],
    half_life_days: float = 14.0,
    huber_delta: float = 1.5,
    min_train_rows: int = 12,
    l2_grid: tuple[float, ...] = (0.5, 2.0, 8.0, 25.0, 60.0),
    nullspace_dims_grid: tuple[int, ...] = (2, 4),
    embeddings_by_accession: dict[str, list[float]] | None = None,
) -> TransferHyperparams:
    """Tune L2 penalties, null-space rank, and `m5_core` vs `m5_full` strictly on `train` + `validation`.

    Physically excludes all `historical_test` (`2024`) and `prospective_post_cutoff_holdout` (`2025-2026`)
    rows before running any candidate configuration so test/holdout splits are evaluated strictly once.
    """
    dev_rows = [r for r in enriched_panel_rows if str(r.get("split_name")) in {"train", "validation"}]
    assert all(str(r.get("split_name")) in {"train", "validation"} for r in dev_rows)

    val_act_check = filter_evaluation_slice(dev_rows, ("validation",), require_announced_peer=True)
    if len(val_act_check) < 4:
        return TransferHyperparams(
            l2_m4=6.0,
            l2_m5_dict=6.0,
            l2_m5_core=4.0,
            l2_m5_full=10.0,
            l2_m6=10.0,
            n_nullspace_dims=4,
            primary_m5_variant="m5_core",
            validation_audit={"status": "insufficient_validation_rows_used_defaults", "n_val": len(val_act_check)},
        )

    best_l2 = {"m4": 6.0, "m5_dict": 6.0, "m5_core": 4.0, "m5_full": 10.0}
    best_mae = {"m4": float("inf"), "m5_dict": float("inf"), "m5_core": float("inf"), "m5_full": float("inf")}
    grid_records: list[dict[str, Any]] = []

    # Sweep L2 grid once in parallel across M4, M5_dict, M5_core, M5_full (with n_nullspace_dims=0 for speed)
    for cand_l2 in sorted(l2_grid, reverse=True):
        scored_dev, _ = run_expanding_window_transfer_models(
            dev_rows,
            l2_m4=cand_l2,
            l2_m5_dict=cand_l2,
            l2_m5_core=cand_l2,
            l2_m5_full=cand_l2,
            l2_m6=cand_l2,
            primary_m5_variant="m5_core",
            huber_delta=huber_delta,
            half_life_days=half_life_days,
            n_nullspace_dims=0,
            min_train_rows=min_train_rows,
            embeddings_by_accession=embeddings_by_accession,
        )
        val_sl = filter_evaluation_slice(scored_dev, ("validation",), require_announced_peer=True)
        rep = evaluate_model_ladder(
            val_sl, model_keys=("m3", "m4", "m5_dict", "m5_core", "m5_full"), benchmark_key="m3", n_boot=0
        )
        rec = {"l2": cand_l2}
        for mk in ("m4", "m5_dict", "m5_core", "m5_full"):
            mae_v = float(rep["models"][mk]["quarter_equal_mae_pp"])
            rec[f"val_{mk}_mae_pp"] = mae_v
            if mae_v < best_mae[mk] - 1e-6:
                best_mae[mk] = mae_v
                best_l2[mk] = cand_l2
        grid_records.append(rec)

    # Parsimony rule: prefer 5-param m5_core unless 19-param m5_full improves Validation MAE by >= 0.01 pp
    primary_variant = "m5_full" if (best_mae["m5_full"] < best_mae["m5_core"] - 0.01) else "m5_core"

    # Sweep (l2_m6, n_nullspace_dims) given selected primary_m5_variant
    best_l2_m6 = 10.0
    best_k_pls = 2
    best_m6_mae = float("inf")
    m6_grid_records: list[dict[str, Any]] = []

    for cand_k in sorted(nullspace_dims_grid):
        for cand_l2_m6 in sorted(l2_grid, reverse=True):
            scored_m6, _ = run_expanding_window_transfer_models(
                dev_rows,
                l2_m4=best_l2["m4"],
                l2_m5_dict=best_l2["m5_dict"],
                l2_m5_core=best_l2["m5_core"],
                l2_m5_full=best_l2["m5_full"],
                l2_m6=cand_l2_m6,
                primary_m5_variant=primary_variant,
                huber_delta=huber_delta,
                half_life_days=half_life_days,
                n_nullspace_dims=cand_k,
                min_train_rows=min_train_rows,
                embeddings_by_accession=embeddings_by_accession,
            )
            val_sl = filter_evaluation_slice(scored_m6, ("validation",), require_announced_peer=True)
            rep_m6 = evaluate_model_ladder(val_sl, model_keys=("m3", "m6"), benchmark_key="m3", n_boot=0)
            m6_mae = float(rep_m6["models"]["m6"]["quarter_equal_mae_pp"])
            m6_grid_records.append({"n_nullspace_dims": cand_k, "l2_m6": cand_l2_m6, "val_m6_mae_pp": m6_mae})
            if m6_mae < best_m6_mae - 1e-6:
                best_m6_mae = m6_mae
                best_l2_m6 = cand_l2_m6
                best_k_pls = cand_k

    return TransferHyperparams(
        l2_m4=best_l2["m4"],
        l2_m5_dict=best_l2["m5_dict"],
        l2_m5_core=best_l2["m5_core"],
        l2_m5_full=best_l2["m5_full"],
        l2_m6=best_l2_m6,
        n_nullspace_dims=best_k_pls,
        primary_m5_variant=primary_variant,
        validation_audit={
            "status": "tuned_strictly_on_validation_2022_2023",
            "dev_rows_used": len(dev_rows),
            "val_actionable_rows": len(val_act_check),
            "selected_primary_m5_variant": primary_variant,
            "best_val_maes_pp": {**{k: round(v, 4) for k, v in best_mae.items()}, "m6": round(best_m6_mae, 4)},
            "l2_grid_results": grid_records,
            "m6_grid_results": m6_grid_records,
        },
    )
