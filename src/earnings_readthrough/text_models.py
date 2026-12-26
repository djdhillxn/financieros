"""Neural models that read the text. Everything here needs the `gpu` extras.

  - Frozen FinBERT (commit `5b0dae1`, September 2021) turns each masked window into a vector. Small logistic
    heads, trained on the hand labels, score demand, competition and firm-specific causes. Encoders from after
    2021 are refused, so the model cannot have read about the 2022-2025 test years.
  - A large language model (Qwen2.5-32B, September 2024) labels the seven causes of the all-peers study. A
    cause without a word-for-word quote of at least 15 characters from the release is thrown out.
  - ChronoBERT learns from those labels, one model per year. The one that reads year Y was built and trained
    only on text up to the end of year Y-1 (2024 at the latest).
  - 10-K paragraphs are masked and encoded the same way, to match an explanation to a line of business.
"""

from contextlib import nullcontext
import csv
from dataclasses import dataclass
from datetime import date
import json
import math
from pathlib import Path
import random
import re

from earnings_readthrough.evidence import (
    DEACS_CHANNELS, O_CHANNEL_INVENTORY_RE, O_FX_INORGANIC_RE, O_SUPPLY_CONSTRAINT_RE, ChannelAttribution,
    ReleaseAttributionBundle, WindowAttributionScore, aggregate_windows_to_release_v2,
    build_release_evidence_windows, resolve_clause_targeted_polarity,
)
from earnings_readthrough.filings import split_item1_into_paragraphs
from earnings_readthrough.masking import build_universe_gazetteer, neuter_release_text
from earnings_readthrough.models import _solve_dense_linear_system

try:
    import numpy as _np
except ImportError:
    _np = None


# ------------------------------------------------------------------------------------------------------------
# Frozen FinBERT with small trained heads
# ------------------------------------------------------------------------------------------------------------

ALLOWED_FINBERT_2021_COMMIT_PREFIXES = (
    "5b0dae1",  # Sept 15, 2021 ("Update config.json" - last 2021 commit of yiyanghkust/finbert-pretrain)
    "9d1d55c",  # Sept 11, 2021
    "4835db7",  # Aug 23, 2021
    "fa7dbdf",  # Aug 23, 2021
)

POST_2021_DISALLOWED_TOKENS = (
    "qwen",
    "llama",
    "mistral",
    "gemma",
    "deepseek",
    "modernbert",
    "gpt-4",
    "deberta-v3",
)


def validate_track_a_encoder_vintage(repo_id, revision="5b0dae1", *, enforce_pre_2022=True):
    """Reject unpinned or post-2021 language-model checkpoints in Track A (Proposal Pages 2, 6, 10)."""
    if not enforce_pre_2022:
        return
    low_repo = (repo_id or "").strip().lower()
    if not low_repo:
        raise ValueError("Track A encoder repo_id cannot be empty.")

    for banned in POST_2021_DISALLOWED_TOKENS:
        if banned in low_repo:
            raise ValueError(f"Post-2021 model family '{banned}' is prohibited in Track A: {repo_id}")

    m_chrono = re.search(r"chrono-bert-v\d+-(20\d{2})\d{4}", low_repo)
    if m_chrono:
        yr = int(m_chrono.group(1))
        if yr >= 2022:
            raise ValueError(
                f"Track A requires a pre-2022 ChronoBERT checkpoint (<= 20211231), got year {yr}: {repo_id}"
            )
        return

    if "finbert" in low_repo:
        rev = (revision or "").strip().lower()
        if not rev or rev in {"main", "master", "latest", "head"}:
            raise ValueError(
                f"Track A FinBERT ({repo_id}) must be pinned to a 2021 commit hash (e.g. '5b0dae1'), got revision={revision!r}."
            )
        if not any(rev.startswith(pref) for pref in ALLOWED_FINBERT_2021_COMMIT_PREFIXES):
            raise ValueError(
                f"Unverified FinBERT revision {revision!r} for Track A; expected 2021 commit in {ALLOWED_FINBERT_2021_COMMIT_PREFIXES}."
            )
        return

    m_any_yr = re.search(r"\b(202[2-9])\b", low_repo)
    if m_any_yr:
        raise ValueError(f"Track A encoder appears dated {m_any_yr.group(1)} (>= 2022): {repo_id}")


def _sigmoid_scalar(z):
    if z >= 35.0:
        return 1.0
    if z <= -35.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-z))


@dataclass
class BinaryLogisticHead:
    """L2-regularized binary logistic regression head trained via damped IRLS (Newton-Raphson)."""

    l2_penalty: float = 1.0
    max_iter: int = 25
    tol: float = 1e-6
    pos_weight: float = 1.0
    intercept_: float = 0.0
    coef_: tuple = ()

    def fit(self, x_rows, y_bin):
        n = len(y_bin)
        if n == 0:
            raise ValueError("Cannot fit BinaryLogisticHead on empty dataset.")
        p = len(x_rows[0]) if x_rows else 0
        pos_cnt = sum(1 for y in y_bin if y > 0)
        if pos_cnt == 0:
            self.intercept_ = -8.0
            self.coef_ = tuple(0.0 for _ in range(p))
            return self
        if pos_cnt == n:
            self.intercept_ = 8.0
            self.coef_ = tuple(0.0 for _ in range(p))
            return self

        p0 = min(max(pos_cnt / n, 1e-4), 1.0 - 1e-4)
        init_b0 = math.log(p0 / (1.0 - p0))

        if _np is not None:
            x = _np.asarray(x_rows, dtype=_np.float64)
            y = _np.asarray(y_bin, dtype=_np.float64)
            design = _np.column_stack([_np.ones(n), x])
            sample_w = _np.where(y > 0.5, self.pos_weight, 1.0)
            beta = _np.zeros(p + 1, dtype=_np.float64)
            beta[0] = init_b0
            pen = _np.diag([0.0] + [self.l2_penalty] * p)

            for _ in range(self.max_iter):
                logits = _np.clip(design @ beta, -30.0, 30.0)
                probs = 1.0 / (1.0 + _np.exp(-logits))
                w = sample_w * _np.maximum(probs * (1.0 - probs), 1e-6)
                grad = (design.T @ (sample_w * (probs - y))) / n + pen @ beta
                hess = ((design.T * w) @ design) / n + pen + 1e-8 * _np.eye(p + 1)
                step = _np.linalg.solve(hess, grad)
                beta_new = beta - step
                if float(_np.max(_np.abs(step))) < self.tol:
                    beta = beta_new
                    break
                beta = beta_new

            self.intercept_ = float(beta[0])
            self.coef_ = tuple(float(v) for v in beta[1:])
            return self

        # Pure-Python fallback
        design_py = [[1.0] + list(row) for row in x_rows]
        sw_py = [self.pos_weight if y > 0 else 1.0 for y in y_bin]
        beta_py = [init_b0] + [0.0] * p
        for _ in range(self.max_iter):
            probs_py = [
                _sigmoid_scalar(sum(b * v for b, v in zip(beta_py, drow))) for drow in design_py
            ]
            w_py = [sw * max(pr * (1.0 - pr), 1e-6) for sw, pr in zip(sw_py, probs_py)]
            grad_py = [0.0] * (p + 1)
            hess_py = [[0.0] * (p + 1) for _ in range(p + 1)]
            for i in range(n):
                err = sw_py[i] * (probs_py[i] - y_bin[i]) / n
                wi = w_py[i] / n
                di = design_py[i]
                for a in range(p + 1):
                    grad_py[a] += err * di[a]
                    for b in range(a, p + 1):
                        hess_py[a][b] += wi * di[a] * di[b]
            for a in range(p + 1):
                for b in range(a):
                    hess_py[a][b] = hess_py[b][a]
                if a > 0:
                    grad_py[a] += self.l2_penalty * beta_py[a]
                    hess_py[a][a] += self.l2_penalty
                hess_py[a][a] += 1e-8
            step_py = _solve_dense_linear_system(hess_py, grad_py)
            beta_py = [b - s for b, s in zip(beta_py, step_py)]
            if max(abs(s) for s in step_py) < self.tol:
                break

        self.intercept_ = beta_py[0]
        self.coef_ = tuple(beta_py[1:])
        return self

    def predict_proba(self, x_rows):
        if not x_rows:
            return []
        if _np is not None:
            x = _np.asarray(x_rows, dtype=_np.float64)
            c = _np.asarray(self.coef_, dtype=_np.float64)
            logits = _np.clip(self.intercept_ + x @ c, -35.0, 35.0)
            return (1.0 / (1.0 + _np.exp(-logits))).tolist()
        return [
            _sigmoid_scalar(self.intercept_ + sum(c * v for c, v in zip(self.coef_, row)))
            for row in x_rows
        ]


def compute_binary_f1_precision_recall(probs, y_true, threshold):
    """Return `(f1, precision, recall, tp_count)` at `threshold`."""
    tp = fp = fn = 0
    for pr, yt in zip(probs, y_true):
        pred = 1 if pr >= threshold else 0
        if pred == 1 and yt == 1:
            tp += 1
        elif pred == 1 and yt == 0:
            fp += 1
        elif pred == 0 and yt == 1:
            fn += 1
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return round(f1, 5), round(prec, 5), round(rec, 5), tp


def select_optimal_f1_threshold(
    dev_probs, dev_y_true, grid=(0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75)
):
    """Choose threshold maximizing F1 on development windows (tie-breaking toward higher precision)."""
    best_tau = 0.50
    best_f1 = -1.0
    best_prec = -1.0
    best_rec = 0.0
    for cand in grid:
        f1, prec, rec, _ = compute_binary_f1_precision_recall(dev_probs, dev_y_true, cand)
        if f1 > best_f1 + 1e-6 or (abs(f1 - best_f1) <= 1e-6 and prec > best_prec):
            best_f1 = f1
            best_prec = prec
            best_rec = rec
            best_tau = cand
    return best_tau, {"f1": best_f1, "precision": best_prec, "recall": best_rec, "threshold": best_tau}


@dataclass
class MultiLabelDCFWindowHeads:
    """Frozen-encoder multi-label classification & polarity heads for `(D, C, F)` with F1 thresholds."""

    l2_penalty: float = 0.25
    head_D: BinaryLogisticHead | None = None
    head_C: BinaryLogisticHead | None = None
    head_F: BinaryLogisticHead | None = None
    dir_head_D: BinaryLogisticHead | None = None
    dir_head_C: BinaryLogisticHead | None = None
    dir_head_F: BinaryLogisticHead | None = None
    thresholds_: tuple = (0.50, 0.50, 0.50)
    dev_metrics_: dict | None = None

    def fit_and_calibrate(
        self, train_embs, train_labels_dcf, dev_embs=None, dev_labels_dcf=None, *, train_dirs_dcf=None
    ):
        n_tr = max(len(train_labels_dcf), 1)
        heads = []
        dir_heads = [None, None, None]

        for col_idx in range(3):
            y_col = [int(lbl[col_idx]) for lbl in train_labels_dcf]
            pos = max(sum(y_col), 1)
            pw = min(max(math.sqrt((n_tr - pos) / pos), 1.0), 5.0)
            h = BinaryLogisticHead(l2_penalty=self.l2_penalty, pos_weight=pw).fit(train_embs, y_col)
            heads.append(h)

            if train_dirs_dcf is not None and len(train_dirs_dcf) == len(train_embs):
                signed_x = []
                signed_y = []
                for emb_row, lbl_t, dir_t in zip(train_embs, train_labels_dcf, train_dirs_dcf):
                    if int(lbl_t[col_idx]) > 0 and int(dir_t[col_idx]) in {-1, 1}:
                        signed_x.append(emb_row)
                        signed_y.append(1 if int(dir_t[col_idx]) > 0 else 0)
                if len(signed_y) >= 4 and (0 < sum(signed_y) < len(signed_y)):
                    dir_heads[col_idx] = BinaryLogisticHead(l2_penalty=self.l2_penalty).fit(signed_x, signed_y)

        self.head_D, self.head_C, self.head_F = heads[0], heads[1], heads[2]
        self.dir_head_D, self.dir_head_C, self.dir_head_F = dir_heads[0], dir_heads[1], dir_heads[2]

        if dev_embs and dev_labels_dcf:
            taus = []
            metrics_map = {}
            for name, head, col_idx in (("D", self.head_D, 0), ("C", self.head_C, 1), ("F", self.head_F, 2)):
                d_probs = head.predict_proba(dev_embs)
                d_true = [int(lbl[col_idx]) for lbl in dev_labels_dcf]
                tau, m_info = select_optimal_f1_threshold(d_probs, d_true)
                taus.append(tau)
                metrics_map[name] = m_info
            self.thresholds_ = (taus[0], taus[1], taus[2])
            self.dev_metrics_ = metrics_map
        return self

    def predict_window_probs(self, window_embs):
        if not window_embs or not (self.head_D and self.head_C and self.head_F):
            return [(0.0, 0.0, 0.0) for _ in window_embs]
        pd = self.head_D.predict_proba(window_embs)
        pc = self.head_C.predict_proba(window_embs)
        pf = self.head_F.predict_proba(window_embs)
        return list(zip(pd, pc, pf))

    def _resolve_dir_with_optional_head(self, sentence, label, dir_head, window_emb):
        clause_dir, intra_off = resolve_clause_targeted_polarity(sentence, label)
        if clause_dir != 0:
            return clause_dir, intra_off
        if dir_head is not None:
            p_pos = dir_head.predict_proba([window_emb])[0]
            return (1 if p_pos >= 0.5 else -1), intra_off
        return (-1 if label == "F" else 0), intra_off

    def score_release_from_window_embeddings(
        self, *, cik, accession_number, all_windows, elig_window_embs, headline_yoy_growth_pp=None
    ):
        elig_windows = [w for w in all_windows if w.is_eligible_sales_window]
        probs_dcf = self.predict_window_probs(elig_window_embs)
        scored = []
        for w, w_emb, (pd, pc, pf) in zip(elig_windows, elig_window_embs, probs_dcf):
            s = w.center_sentence
            d_dir, d_intra = self._resolve_dir_with_optional_head(s, "D", self.dir_head_D, w_emb)
            c_dir, c_intra = self._resolve_dir_with_optional_head(s, "C", self.dir_head_C, w_emb)
            f_dir, f_intra = self._resolve_dir_with_optional_head(s, "F", self.dir_head_F, w_emb)
            scored.append(
                WindowAttributionScore(
                    window_id=w.window_id,
                    char_start=w.char_start,
                    char_end=w.char_end,
                    verbatim_span=s,
                    metric_scope=w.metric_scope,
                    D_prob=round(float(pd), 5),
                    C_prob=round(float(pc), 5),
                    F_prob=round(float(pf), 5),
                    D_dir=d_dir,
                    C_dir=c_dir,
                    F_dir=f_dir,
                    has_channel_inventory=bool(O_CHANNEL_INVENTORY_RE.search(s)),
                    has_fx_or_inorganic=bool(O_FX_INORGANIC_RE.search(s)),
                    has_supply_constraint=bool(O_SUPPLY_CONSTRAINT_RE.search(s)),
                    has_intra_sentence_D_offset=d_intra,
                    has_intra_sentence_C_offset=c_intra,
                    has_intra_sentence_F_offset=f_intra,
                )
            )
        return aggregate_windows_to_release_v2(
            cik=cik,
            accession_number=accession_number,
            all_windows=all_windows,
            scored_windows=scored,
            thresholds=self.thresholds_,
            headline_yoy_growth_pp=headline_yoy_growth_pp,
            document_missing=(len(all_windows) == 0),
        )


def mean_pool_content_tokens_exclude_special(last_hidden_state, attention_mask, special_tokens_mask=None):
    """Mean-pool content tokens strictly excluding `[CLS]`, `[SEP]`, and `[PAD]` (Proposal Page 6)."""
    import torch
    import torch.nn.functional as F

    attn = attention_mask.to(torch.long)
    if special_tokens_mask is not None:
        spec = special_tokens_mask.to(torch.long)
        content_bits = attn * (1 - spec)
        row_counts = content_bits.sum(dim=1, keepdim=True)
        eff_bits = torch.where(row_counts > 0, content_bits, attn)
    else:
        eff_bits = attn

    mask = eff_bits.unsqueeze(-1).to(last_hidden_state.dtype)
    pooled = (last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
    return F.normalize(pooled.float(), p=2, dim=-1)


def encode_windows_with_frozen_finbert_colab(
    texts,
    repo_id="yiyanghkust/finbert-pretrain",
    revision="5b0dae1",
    batch_size=64,
    max_length=192,
    device=None,
    *,
    enforce_pre_2022_track_a=True,
):
    """Mean-pool content tokens using a strictly frozen pre-2022 encoder (`FinBERT-5b0dae1` or `ChronoBERT-20201231`)."""
    validate_track_a_encoder_vintage(repo_id, revision, enforce_pre_2022=enforce_pre_2022_track_a)
    if not texts:
        return []
    import torch
    from transformers import AutoModel, AutoTokenizer

    eff_dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    kw = {}
    if revision:
        kw["revision"] = revision
    tok = AutoTokenizer.from_pretrained(repo_id, **kw)
    mdl = AutoModel.from_pretrained(repo_id, **kw).to(eff_dev)
    mdl.eval()
    for param in mdl.parameters():
        param.requires_grad_(False)

    all_vecs = []
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            chunk = texts[start : start + batch_size]
            enc = tok(
                chunk,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_special_tokens_mask=True,
                return_tensors="pt",
            )
            spec_mask = enc.pop("special_tokens_mask", None)
            enc_dev = {k: v.to(eff_dev) for k, v in enc.items()}
            if spec_mask is not None:
                spec_mask = spec_mask.to(eff_dev)
            out = mdl(**enc_dev)
            normed = mean_pool_content_tokens_exclude_special(
                out.last_hidden_state,
                enc_dev["attention_mask"],
                spec_mask,
            )
            all_vecs.extend(normed.cpu().tolist())

    return all_vecs


def score_corpus_with_frozen_window_heads_colab(
    releases_rows,
    heads,
    *,
    repo_id="yiyanghkust/finbert-pretrain",
    revision="5b0dae1",
    peer_gazetteer=None,
    enforce_pre_2022_track_a=True,
):
    """Segment every release into eligible sales windows, batch-encode with frozen pre-2022 FinBERT,
    and aggregate to release-level `ReleaseAttributionV2` records with exact span offsets.
    """
    validate_track_a_encoder_vintage(repo_id, revision, enforce_pre_2022=enforce_pre_2022_track_a)
    windows_by_rel = []
    flat_elig_texts = []
    elig_slices = []

    for r in releases_rows:
        hist_names = ()
        raw_hist = r.get("all_historical_names_json")
        if raw_hist and isinstance(raw_hist, str):
            try:
                hist_names = tuple(str(x) for x in json.loads(raw_hist) if x)
            except json.JSONDecodeError:
                hist_names = ()
        pe_raw = str(r.get("matched_period_end") or "")[:10]
        pe_d = None
        if len(pe_raw) == 10:
            try:
                pe_d = date.fromisoformat(pe_raw)
            except ValueError:
                pe_d = None

        wins = build_release_evidence_windows(
            str(r.get("clean_narrative") or ""),
            accession_number=str(r.get("accession_number") or ""),
            entity_name=str(r.get("entity_name") or ""),
            ticker=str(r.get("ticker") or ""),
            historical_names=hist_names,
            peer_gazetteer=peer_gazetteer,
            mask_numbers=True,
            period_end=pe_d,
        )
        windows_by_rel.append(wins)
        s_idx = len(flat_elig_texts)
        for w in wins:
            if w.is_eligible_sales_window:
                flat_elig_texts.append(w.neutered_window_text)
        elig_slices.append((s_idx, len(flat_elig_texts)))

    flat_embs = encode_windows_with_frozen_finbert_colab(
        flat_elig_texts,
        repo_id=repo_id,
        revision=revision,
        enforce_pre_2022_track_a=enforce_pre_2022_track_a,
    )

    results = []
    for r, wins, (s_i, e_i) in zip(releases_rows, windows_by_rel, elig_slices):
        raw_yoy = r.get("ex99_table_yoy_pp")
        yoy_val = (
            float(raw_yoy)
            if (raw_yoy is not None and not (isinstance(raw_yoy, float) and math.isnan(raw_yoy)))
            else None
        )
        rel_attr = heads.score_release_from_window_embeddings(
            cik=str(r.get("cik") or ""),
            accession_number=str(r.get("accession_number") or ""),
            all_windows=wins,
            elig_window_embs=flat_embs[s_i:e_i],
            headline_yoy_growth_pp=yoy_val,
        )
        # The filing number stays unprefixed: it is the key `_load_v2_nlp_map` joins these scores on.
        results.append(
            {"accession_number": rel_attr.accession_number, **rel_attr.to_flat_dict(prefix="enc_")}
        )
    return results


# ------------------------------------------------------------------------------------------------------------
# Language-model labels
# ------------------------------------------------------------------------------------------------------------


def build_deacs_guided_json_schema():
    """Strict JSON Schema for vLLM guided decoding (guarantees 100% valid JSON structure)."""
    ch_obj = {
        "type": "object",
        "properties": {
            "direction": {"type": "integer", "enum": [-1, 0, 1]},
            "prominence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
            "evidence_quote": {"type": "string"},
        },
        "required": ["direction", "prominence", "evidence_quote"],
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {
            "channels": {
                "type": "object",
                "properties": {c: ch_obj for c in DEACS_CHANNELS},
                "required": list(DEACS_CHANNELS),
                "additionalProperties": False,
            }
        },
        "required": ["channels"],
        "additionalProperties": False,
    }


TEACHER_SYSTEM_PROMPT = """You are a precise financial economics annotation engine.
Read the de-identified quarterly earnings press release excerpt below and extract ONLY explicit,
evidence-backed explanations management gives for its revenue/sales performance across 7 economic channels.

Rules:
1. Do NOT guess company identity or rely on external knowledge. Judge strictly from the text.
2. For each channel, assign:
   - "direction": +1 (positive tailwind / gain / acceleration), -1 (negative headwind / loss / slowdown), or 0 (not explicitly cited or immaterial).
   - "prominence": float in [0.0, 1.0] measuring how central this explanation is to overall sales performance (0.0 if direction is 0).
   - "evidence_quote": an EXACT verbatim substring (15 to 220 characters) copied directly from the text supporting any non-zero direction (empty string "" if direction is 0).
3. Distinguish carefully:
   - c1_shared_end_market_demand: broad customer spending, industry traffic/bookings, macro demand cycle.
   - c2_industry_pricing_capacity: unit pricing (ASP/TRASM), promotional discounting, industry capacity/inventory glut.
   - c3_competitive_share_shift: EXPLICIT market-share gains/losses or customer switching against rivals (do NOT label generic "great execution" praise as c3!).
   - c4_supply_chain_input_shock: component/material shortages, logistics bottlenecks, tariff/input disruptions.
   - c5_idiosyncratic_operational: firm-specific outage, plant fire, strike, product recall, FDA action, single contract event.
   - c6_inorganic_accounting_wedge: M&A acquisition, divestiture, foreign-exchange translation, 53rd week, non-core subsidiary (direction +1 if it boosted GAAP sales, -1 if it dragged GAAP sales).
   - c7_forward_run_rate_inflection: explicit intra-quarter exit-rate acceleration/deceleration or next-quarter revenue outlook shift.

Return ONLY valid JSON matching the schema:
{
  "channels": {
    "c1_shared_end_market_demand": {"direction": 0, "prominence": 0.0, "evidence_quote": ""},
    "c2_industry_pricing_capacity": {"direction": 0, "prominence": 0.0, "evidence_quote": ""},
    "c3_competitive_share_shift": {"direction": 0, "prominence": 0.0, "evidence_quote": ""},
    "c4_supply_chain_input_shock": {"direction": 0, "prominence": 0.0, "evidence_quote": ""},
    "c5_idiosyncratic_operational": {"direction": 0, "prominence": 0.0, "evidence_quote": ""},
    "c6_inorganic_accounting_wedge": {"direction": 0, "prominence": 0.0, "evidence_quote": ""},
    "c7_forward_run_rate_inflection": {"direction": 0, "prominence": 0.0, "evidence_quote": ""}
  }
}"""


def prepare_teacher_input_text(
    clean_narrative,
    entity_name="",
    ticker="",
    neuter_entities=True,
    max_chars=14000,
    peer_gazetteer=None,
    historical_names=(),
):
    """Prepare narrative excerpt for the Teacher (de-identifying company/peers/execs/cities/dates while preserving directional prose)."""
    clipped = (clean_narrative or "")[:max_chars]
    # Trim boilerplate Forward-Looking Statements / Safe Harbor tail if it starts early
    m_safe = re.search(
        r"\n\s*(?:Forward[- ]Looking\s+Statements|Safe\s+Harbor\s+Statement|Cautionary\s+Note)\b",
        clipped,
        re.IGNORECASE,
    )
    if m_safe and m_safe.start() > 1200:
        clipped = clipped[: m_safe.start()]

    if not neuter_entities:
        return clipped
    # Mask company identifiers, peers, execs, wire cities & calendar dates so Teacher cannot recall
    # historical firm outcomes; retain directional prose & numbers so verbatim quotes match cleanly!
    return neuter_release_text(
        clipped,
        entity_name=entity_name,
        ticker=ticker,
        entity_aliases=historical_names,
        header_sample=clipped[:2000],
        peer_gazetteer=peer_gazetteer,
        mask_numbers=False,
    )


def parse_and_verify_teacher_json(raw_output, source_text, cik, accession):
    """Parse LLM JSON response and enforce verbatim span verification on every channel."""
    parsed_channels = {c: ChannelAttribution(c, 0, 0.0, None) for c in DEACS_CHANNELS}
    json_ok = False

    # Extract outermost {...} JSON block cleanly even if wrapped in markdown code fences
    start_b = raw_output.find("{")
    end_b = raw_output.rfind("}")
    if 0 <= start_b < end_b:
        try:
            obj = json.loads(raw_output[start_b : end_b + 1])
            ch_map = obj.get("channels", obj)
            if isinstance(ch_map, dict):
                json_ok = True
                for cname in DEACS_CHANNELS:
                    item = ch_map.get(cname)
                    if not isinstance(item, dict):
                        continue
                    d_raw = int(item.get("direction", 0))
                    d_clamped = 1 if d_raw > 0 else (-1 if d_raw < 0 else 0)
                    p_raw = float(item.get("prominence", 0.0))
                    p_clamped = min(max(p_raw, 0.0), 1.0) if d_clamped != 0 else 0.0
                    quote = str(item.get("evidence_quote") or "").strip()
                    parsed_channels[cname] = ChannelAttribution(
                        cname, d_clamped, p_clamped, quote if quote else None
                    )
        except (ValueError, TypeError, json.JSONDecodeError):
            json_ok = False

    raw_non_zero = sum(1 for a in parsed_channels.values() if a.direction != 0)
    verified_bundle = ReleaseAttributionBundle(
        cik=cik,
        accession=accession,
        channels=parsed_channels,
    ).validate_span_faithfulness(source_text)
    verified_non_zero = sum(1 for a in verified_bundle.channels.values() if a.direction != 0)

    flat = {
        "cik": cik,
        "accession_number": accession,
        "teacher_json_valid": json_ok,
        "raw_nonzero_channels": raw_non_zero,
        "verified_nonzero_channels": verified_non_zero,
        "rejected_unfaithful_spans": raw_non_zero - verified_non_zero,
    }
    quotes_dict = {}
    for cname in DEACS_CHANNELS:
        attr = verified_bundle.channels[cname]
        flat[f"{cname}_dir"] = attr.direction
        flat[f"{cname}_prom"] = round(attr.prominence, 4)
        flat[f"{cname}_score"] = round(attr.signed_score, 4)
        if attr.evidence_quote:
            quotes_dict[cname] = attr.evidence_quote
    flat["verified_quotes_json"] = json.dumps(quotes_dict)
    return flat


def export_blind_human_audit_csv(releases_rows, out_csv_path, sample_size=250, seed=42):
    """Export a stratified, de-identified press-release audit sheet (zero company names or future outcomes)."""
    import random

    rng = random.Random(seed)
    eligible = [r for r in releases_rows if r.get("clean_narrative") and len(str(r["clean_narrative"])) > 600]
    rng.shuffle(eligible)
    picked = eligible[: min(sample_size, len(eligible))]

    out_p = Path(out_csv_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "blind_audit_id",
        "accession_sha12",
        "neutered_excerpt",
        *[f"human_{c}_dir" for c in DEACS_CHANNELS],
        "human_evidence_quote",
        "notes",
    ]
    with out_p.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for idx, r in enumerate(picked, start=1):
            hist_names = ()
            raw_hist = r.get("all_historical_names_json")
            if raw_hist and isinstance(raw_hist, str):
                try:
                    hist_names = tuple(str(x) for x in json.loads(raw_hist) if x)
                except json.JSONDecodeError:
                    hist_names = ()
            txt = prepare_teacher_input_text(
                str(r["clean_narrative"]),
                entity_name=str(r.get("entity_name") or ""),
                ticker=str(r.get("ticker") or ""),
                neuter_entities=True,
                max_chars=4500,
                historical_names=hist_names,
            )
            writer.writerow(
                {
                    "blind_audit_id": f"BLIND_{idx:04d}",
                    "accession_sha12": str(r.get("ex99_sha256") or r["accession_number"])[:12],
                    "neutered_excerpt": txt,
                    **{f"human_{c}_dir": "" for c in DEACS_CHANNELS},
                    "human_evidence_quote": "",
                    "notes": "",
                }
            )
    return out_p


def run_teacher_annotation_colab(
    releases_parquet,
    drive_dir,
    model_name="Qwen/Qwen2.5-32B-Instruct-AWQ",
    max_model_len=8192,
    gpu_memory_utilization=0.88,
    batch_size=250,
    neuter_entities=True,
    output_tag="neutered",
):
    """Run batched vLLM (or HF Transformers fallback) teacher extraction on Colab GPU with Drive checkpointing."""
    import pandas as pd

    drive = Path(drive_dir)
    shard_dir = drive / "checkpoints" / f"teacher_{output_tag}_shards"
    out_path = drive / "nlp" / f"teacher_annotations_{output_tag}.parquet"
    shard_dir.mkdir(parents=True, exist_ok=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    df_rel = pd.read_parquet(releases_parquet)
    if "fetch_status" in df_rel.columns:
        df_rel = df_rel[df_rel["fetch_status"] != "http_transient_error"]
    df_rel = df_rel[df_rel["clean_narrative"].notna()].copy()
    peer_gazetteer = (
        build_universe_gazetteer(
            (str(r.get("entity_name") or ""), str(r.get("ticker") or ""))
            for r in df_rel[["entity_name", "ticker"]].drop_duplicates().to_dict("records")
        )
        if neuter_entities
        else None
    )

    done_accns = set()
    existing_shards = sorted(shard_dir.glob("shard_*.parquet"))
    for sp in existing_shards:
        done_accns.update(pd.read_parquet(sp, columns=["accession_number"])["accession_number"].astype(str))
    shard_idx = len(existing_shards)

    pending = [r for r in df_rel.to_dict("records") if str(r["accession_number"]) not in done_accns]
    print(f"[teacher:{output_tag}] Done: {len(done_accns):,} | Remaining: {len(pending):,}")

    if not pending and out_path.exists():
        return out_path

    if pending:
        try:
            from vllm import LLM, SamplingParams

            llm = LLM(
                model=model_name,
                max_model_len=max_model_len,
                gpu_memory_utilization=gpu_memory_utilization,
                trust_remote_code=False,
            )
            tokenizer = llm.get_tokenizer()
            try:
                from vllm.sampling_params import GuidedDecodingParams

                guided = GuidedDecodingParams(json=build_deacs_guided_json_schema())
                sampling_params = SamplingParams(temperature=0.0, max_tokens=650, guided_decoding=guided)
            except Exception:
                sampling_params = SamplingParams(temperature=0.0, max_tokens=650)
            use_vllm = True
        except ImportError:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            print("[teacher] vLLM not installed; falling back to HuggingFace Transformers batched generation.")
            tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="left")
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
            hf_model = AutoModelForCausalLM.from_pretrained(
                model_name,
                device_map="auto",
                torch_dtype=torch.bfloat16,
            )
            hf_model.eval()
            use_vllm = False

        for start in range(0, len(pending), batch_size):
            chunk = pending[start : start + batch_size]
            prep_texts = []
            prompts = []

            for r in chunk:
                hist_names = ()
                raw_hist = r.get("all_historical_names_json")
                if raw_hist and isinstance(raw_hist, str):
                    try:
                        hist_names = tuple(str(x) for x in json.loads(raw_hist) if x)
                    except json.JSONDecodeError:
                        hist_names = ()
                src_txt = prepare_teacher_input_text(
                    str(r["clean_narrative"]),
                    entity_name=str(r.get("entity_name") or ""),
                    ticker=str(r.get("ticker") or ""),
                    neuter_entities=neuter_entities,
                    peer_gazetteer=peer_gazetteer,
                    historical_names=hist_names,
                )
                prep_texts.append(src_txt)
                msgs = [
                    {"role": "system", "content": TEACHER_SYSTEM_PROMPT},
                    {"role": "user", "content": f"EARNINGS RELEASE EXCERPT:\n{src_txt}"},
                ]
                prompts.append(
                    tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                )

            if use_vllm:
                outputs = llm.generate(prompts, sampling_params)
                raw_generations = [o.outputs[0].text for o in outputs]
            else:
                import torch

                raw_generations = []
                mini_bs = 8
                for m_start in range(0, len(prompts), mini_bs):
                    sub_p = prompts[m_start : m_start + mini_bs]
                    enc = tokenizer(
                        sub_p, return_tensors="pt", padding=True, truncation=True, max_length=max_model_len - 700
                    ).to(hf_model.device)
                    with torch.no_grad():
                        gen_ids = hf_model.generate(
                            **enc, max_new_tokens=650, do_sample=False, pad_token_id=tokenizer.pad_token_id
                        )
                    in_len = enc["input_ids"].shape[1]
                    for g in gen_ids:
                        raw_generations.append(tokenizer.decode(g[in_len:], skip_special_tokens=True))

            verified_rows = [
                parse_and_verify_teacher_json(
                    raw_out,
                    src_txt,
                    cik=str(r["cik"]),
                    accession=str(r["accession_number"]),
                )
                for r, src_txt, raw_out in zip(chunk, prep_texts, raw_generations)
            ]
            shard_file = shard_dir / f"shard_{shard_idx:05d}.parquet"
            pd.DataFrame(verified_rows).to_parquet(shard_file, compression="zstd", index=False)
            shard_idx += 1
            print(f"[teacher:{output_tag}] Saved shard {shard_idx} ({start + len(chunk):,}/{len(pending):,})")

    all_shards = sorted(shard_dir.glob("shard_*.parquet"))
    full_df = pd.concat([pd.read_parquet(s) for s in all_shards], ignore_index=True).drop_duplicates(
        subset=["accession_number"], keep="last"
    )
    full_df.to_parquet(out_path, compression="zstd", index=False)
    print(f"[teacher:{output_tag}] Consolidated {len(full_df):,} verified teacher rows -> {out_path}")
    return out_path


# ------------------------------------------------------------------------------------------------------------
# A small model per year, trained on the language-model labels
# ------------------------------------------------------------------------------------------------------------


def compute_per_channel_class_weights(
    dir_labels_012, num_channels=7, smoothing=5.0, power=0.5, max_weight=4.0
):
    """Compute smoothed square-root inverse-frequency 3-class weights `[w_-1, w_0, w_+1]` per channel.

    Normalized so the mean class weight within each channel equals `1.0` and bounded by `max_weight`
    to prevent rare-class gradient explosions while eliminating majority-zero collapse.
    """
    n_docs = len(dir_labels_012)
    if n_docs == 0:
        return [[1.0, 1.0, 1.0] for _ in range(num_channels)]

    weights_by_channel = []
    for c_idx in range(num_channels):
        counts = [0, 0, 0]
        for row_dirs in dir_labels_012:
            lbl = int(row_dirs[c_idx])
            if 0 <= lbl <= 2:
                counts[lbl] += 1
        raw_w = [
            min(
                math.pow((n_docs + 3.0 * smoothing) / (3.0 * (cnt + smoothing)), power),
                max_weight,
            )
            for cnt in counts
        ]
        mean_w = sum(raw_w) / 3.0
        norm_w = [round(w / max(mean_w, 1e-8), 5) for w in raw_w]
        weights_by_channel.append(norm_w)
    return weights_by_channel


def build_length_sorted_batch_indices(char_lengths, batch_size, shuffle=True, seed=42, mega_bucket_mult=4):
    """Group similarly sized documents into mini-batches to minimize padding tokens.

    - `shuffle=False` (validation/inference): strictly descending length order (fastest, deterministic).
    - `shuffle=True` (training): sorts descending, caps mega-bucket width to <= ~20% of corpus so early
      small-N training folds keep tight length bands, shuffles locally inside mega-buckets, slices into
      `batch_size` mini-batches, and shuffles batch order every epoch.
    """
    n = len(char_lengths)
    if n == 0:
        return []
    eff_bs = max(batch_size, 1)
    sorted_idx = sorted(range(n), key=lambda i: char_lengths[i], reverse=True)

    if not shuffle:
        return [sorted_idx[start : start + eff_bs] for start in range(0, n, eff_bs)]

    rng = random.Random(seed)
    adaptive_mult = min(max(mega_bucket_mult, 2), max(2, n // max(eff_bs * 6, 1)))
    mega_size = eff_bs * adaptive_mult
    bucket_shuffled = []
    for start in range(0, n, mega_size):
        chunk = sorted_idx[start : start + mega_size]
        rng.shuffle(chunk)
        bucket_shuffled.extend(chunk)

    batches = [bucket_shuffled[start : start + eff_bs] for start in range(0, n, eff_bs)]
    rng.shuffle(batches)
    return batches


def build_chronobert_student_module(repo_id, num_channels=7):
    """Construct PyTorch multi-head ModernBERT student module with fp32 master weights."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from transformers import AutoModel

    class ChronoBertDeacsStudent(nn.Module):

        def __init__(self):
            super().__init__()
            # Load master weights in float32 so 2e-5 AdamW updates never underflow;
            # tensor-core bfloat16 speed comes from torch.amp.autocast in the training/eval loop.
            self.encoder = AutoModel.from_pretrained(
                repo_id,
                torch_dtype=torch.float32,
                attn_implementation="sdpa",
            )
            hidden = int(self.encoder.config.hidden_size)
            self.dropout = nn.Dropout(0.15)
            self.dir_head = nn.Linear(hidden, num_channels * 3)
            self.prom_head = nn.Linear(hidden, num_channels)
            self.tone_head = nn.Linear(hidden, 1)

        def forward(self, input_ids, attention_mask):
            out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
            last_h = out.last_hidden_state
            mask = attention_mask.unsqueeze(-1).to(last_h.dtype)
            pooled = (last_h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
            pooled_f32 = pooled.float()
            h_drop = self.dropout(pooled_f32)

            dir_logits = self.dir_head(h_drop).view(-1, num_channels, 3)
            prom_pred = torch.sigmoid(self.prom_head(h_drop))
            tone_pred = torch.tanh(self.tone_head(h_drop)).squeeze(-1)
            emb_norm = F.normalize(pooled_f32, p=2, dim=-1)
            return {
                "dir_logits": dir_logits,
                "prom_pred": prom_pred,
                "tone_pred": tone_pred,
                "embedding": emb_norm,
            }

    return ChronoBertDeacsStudent()


def compute_calibrated_channel_scores(dir_probs, prom_vals, abstain_threshold=0.35):
    """Convert 3-class probabilities `[P(-1), P(0), P(+1)]` and prominence into signed scores in `[-1, +1]`."""
    scores = []
    for probs, prom in zip(dir_probs, prom_vals):
        p_neg, p_zero, p_pos = probs[0], probs[1], probs[2]
        active_conf = 1.0 - p_zero
        if active_conf < abstain_threshold:
            scores.append(0.0)
        else:
            expected_dir = p_pos - p_neg
            scores.append(round(expected_dir * min(max(prom, 0.0), 1.0), 5))
    return scores


def load_student_predictions_and_embeddings(drive_dir, output_tag="masked"):
    """Load scalar student scores from Parquet and 768-d vectors from compact `.npz` archive."""
    import numpy as np
    import pandas as pd

    drive = Path(drive_dir)
    pq_path = drive / "nlp" / f"student_predictions_{output_tag}.parquet"
    npz_path = drive / "nlp" / f"student_embeddings_{output_tag}.npz"

    rows = pd.read_parquet(pq_path).to_dict("records")
    rel_embs = {}
    span_embs = {}

    if npz_path.exists():
        with np.load(npz_path, allow_pickle=False) as arc:
            accns = arc["accessions"].tolist()
            r_mat = arc["release_embeddings"].astype(np.float32)
            has_sp = arc["has_driver_span"].tolist()
            s_mat = arc["driver_span_embeddings"].astype(np.float32)
            for idx, acc in enumerate(accns):
                acc_s = str(acc)
                rel_embs[acc_s] = r_mat[idx].tolist()
                if bool(has_sp[idx]):
                    span_embs[acc_s] = s_mat[idx].tolist()
    else:
        # Legacy fallback if embeddings were stored inline in Parquet
        for r in rows:
            acc_s = str(r["accession_number"])
            if r.get("release_embedding") is not None:
                rel_embs[acc_s] = list(r["release_embedding"])
            if r.get("driver_span_embedding") is not None:
                span_embs[acc_s] = list(r["driver_span_embedding"])

    return rows, rel_embs, span_embs


def train_and_infer_rolling_chronobert_colab(
    releases_parquet,
    teacher_parquet,
    drive_dir,
    chronobert_template="manelalab/chrono-bert-v1-{prev_year}1231",
    eval_start_year=2018,
    max_length=2048,
    batch_size=8,
    grad_accum_steps=4,
    epochs=2,
    lr=2e-5,
    abstain_threshold=0.35,
    use_neutered_input=True,
    output_tag="masked",
):
    """Rolling annual ChronoBERT training (strictly <= Y-1) & out-of-sample inference for year Y."""
    import numpy as np
    import pandas as pd
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer

    drive = Path(drive_dir)
    ckpt_dir = drive / "checkpoints" / f"chronobert_{output_tag}_yearly"
    out_path = drive / "nlp" / f"student_predictions_{output_tag}.parquet"
    out_npz = drive / "nlp" / f"student_embeddings_{output_tag}.npz"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    df_rel = pd.read_parquet(releases_parquet)
    if "fetch_status" in df_rel.columns:
        df_rel = df_rel[df_rel["fetch_status"] != "http_transient_error"]
    df_tch = pd.read_parquet(teacher_parquet)
    df = df_rel.merge(df_tch, on=["cik", "accession_number"], how="inner")
    text_col = "neutered_narrative" if use_neutered_input else "clean_narrative"
    df = df[df[text_col].notna()].copy()
    df["filing_year"] = df["filing_date"].str.slice(0, 4).astype(int)
    peer_gazetteer = (
        build_universe_gazetteer(
            (str(r.get("entity_name") or ""), str(r.get("ticker") or ""))
            for r in df[["entity_name", "ticker"]].drop_duplicates().to_dict("records")
        )
        if (use_neutered_input and {"entity_name", "ticker"}.issubset(set(df.columns)))
        else None
    )

    num_channels = len(DEACS_CHANNELS)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_bf16_amp = device == "cuda" and torch.cuda.is_bf16_supported()

    def _amp_ctx():
        if use_bf16_amp:
            return torch.amp.autocast("cuda", dtype=torch.bfloat16)
        return nullcontext()

    def _prepare_items(records, include_labels=True):
        items = []
        for r in records:
            txt = str(r[text_col])
            hist_names = ()
            raw_hist = r.get("all_historical_names_json")
            if raw_hist and isinstance(raw_hist, str):
                try:
                    hist_names = tuple(str(x) for x in json.loads(raw_hist) if x)
                except json.JSONDecodeError:
                    hist_names = ()
            pe_raw = str(r.get("matched_period_end") or "")[:10]
            pe_d = None
            if len(pe_raw) == 10:
                try:
                    pe_d = date.fromisoformat(pe_raw)
                except ValueError:
                    pe_d = None

            # Extract self-contained eligible sales windows directly from the document's own prose
            # (ZERO reliance on `verified_quotes_json` from the 32B teacher at inference time!)
            wins = build_release_evidence_windows(
                str(r.get("clean_narrative") or txt),
                accession_number=str(r["accession_number"]),
                entity_name=str(r.get("entity_name") or "") if use_neutered_input else "",
                ticker=str(r.get("ticker") or "") if use_neutered_input else "",
                historical_names=hist_names if use_neutered_input else (),
                peer_gazetteer=peer_gazetteer if use_neutered_input else None,
                mask_numbers=use_neutered_input,
                period_end=pe_d,
            )
            elig_spans = [
                (w.neutered_window_text if use_neutered_input and w.neutered_window_text else w.center_sentence)
                for w in wins
                if w.is_eligible_sales_window
            ]
            self_span_txt = " ".join(elig_spans[:3]).strip()

            if include_labels:
                dirs = [int(r[f"{c}_dir"]) + 1 for c in DEACS_CHANNELS]
                proms = [float(r[f"{c}_prom"]) for c in DEACS_CHANNELS]
                net_tone = max(min(sum(int(r[f"{c}_dir"]) for c in DEACS_CHANNELS) / 3.0, 1.0), -1.0)
            else:
                dirs = [1] * len(DEACS_CHANNELS)
                proms = [0.0] * len(DEACS_CHANNELS)
                net_tone = 0.0
            items.append(
                {
                    "accession_number": str(r["accession_number"]),
                    "cik": str(r["cik"]),
                    "text": txt,
                    "char_len": min(len(txt), max_length * 5),
                    "self_span_text": self_span_txt,
                    "dirs": dirs,
                    "proms": proms,
                    "tone": net_tone,
                }
            )
        return items

    distinct_eval_years = sorted(y for y in df["filing_year"].unique() if int(y) >= eval_start_year)

    year_groups = []
    post_2025 = [int(y) for y in distinct_eval_years if int(y) >= 2025]
    for y in distinct_eval_years:
        if int(y) < 2025:
            year_groups.append((int(y) - 1, [int(y)]))
    if post_2025:
        year_groups.append((2024, post_2025))

    for cutoff_yr, target_years in year_groups:
        yr_tag = f"cutoff{cutoff_yr}_eval{'_'.join(map(str, target_years))}"
        shard_out = ckpt_dir / f"preds_{yr_tag}.parquet"
        shard_npz = ckpt_dir / f"embs_{yr_tag}.npz"
        if shard_out.exists() and shard_npz.exists():
            print(f"[student] Skipping already-completed fold {yr_tag}")
            continue

        train_df = df[df["filing_year"] <= cutoff_yr]
        infer_df = df[df["filing_year"].isin(target_years)]
        if train_df.empty or infer_df.empty:
            continue

        repo_id = chronobert_template.format(prev_year=min(max(cutoff_yr, 1999), 2024))
        print(
            f"[student] Fold {yr_tag}: training {repo_id} (max_len={max_length}, bf16_amp={use_bf16_amp}) "
            f"on {len(train_df):,} pre-{cutoff_yr+1} releases -> inferring on {len(infer_df):,} releases ..."
        )
        tokenizer = AutoTokenizer.from_pretrained(repo_id)
        model = build_chronobert_student_module(repo_id, num_channels=num_channels).to(device)

        def _collate_slice(batch):
            enc = tokenizer(
                [b["text"] for b in batch],
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            return {
                "accession_numbers": [b["accession_number"] for b in batch],
                "ciks": [b["cik"] for b in batch],
                "self_span_texts": [b["self_span_text"] for b in batch],
                "input_ids": enc["input_ids"],
                "attention_mask": enc["attention_mask"],
                "dirs": torch.tensor([b["dirs"] for b in batch], dtype=torch.long),
                "proms": torch.tensor([b["proms"] for b in batch], dtype=torch.float32),
                "tone": torch.tensor([b["tone"] for b in batch], dtype=torch.float32),
            }

        train_rows = train_df.sort_values("filing_date").to_dict("records")
        # Enforce CIK-disjoint calibration holdout so firm boilerplate never overlaps fit vs calibration!
        distinct_tr_ciks = sorted({str(r["cik"]) for r in train_rows})
        n_cal_ciks = max(1, int(round(0.15 * len(distinct_tr_ciks)))) if len(distinct_tr_ciks) >= 6 else 0
        cal_cik_set = set(distinct_tr_ciks[-n_cal_ciks:]) if n_cal_ciks > 0 else set()
        if cal_cik_set:
            fit_raw = [r for r in train_rows if str(r["cik"]) not in cal_cik_set]
            cal_raw = [r for r in train_rows if str(r["cik"]) in cal_cik_set]
        else:
            n_cal = max(min(int(0.12 * len(train_rows)), 600), 1)
            fit_raw = train_rows[:-n_cal] if len(train_rows) > 20 else train_rows
            cal_raw = train_rows[-n_cal:]
        fit_items = _prepare_items(fit_raw, include_labels=True)
        cal_items = _prepare_items(cal_raw, include_labels=True)
        infer_items = _prepare_items(infer_df.to_dict("records"), include_labels=False)

        # Per-channel smoothed inverse-frequency class weights computed strictly on fit_items
        ch_weights_py = compute_per_channel_class_weights(
            [it["dirs"] for it in fit_items], num_channels=num_channels
        )
        ch_weight_tensors = [
            torch.tensor(w_vec, dtype=torch.float32, device=device) for w_vec in ch_weights_py
        ]

        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

        model.train()
        for ep in range(epochs):
            batch_idx_list = build_length_sorted_batch_indices(
                [it["char_len"] for it in fit_items],
                batch_size=batch_size,
                shuffle=True,
                seed=1000 * cutoff_yr + ep,
            )
            optimizer.zero_grad()
            total_loss = 0.0
            for step, b_indices in enumerate(batch_idx_list, start=1):
                batch = _collate_slice([fit_items[i] for i in b_indices])
                ids = batch["input_ids"].to(device)
                mask = batch["attention_mask"].to(device)
                y_dir = batch["dirs"].to(device)
                y_prom = batch["proms"].to(device)
                y_tone = batch["tone"].to(device)

                with _amp_ctx():
                    out = model(ids, mask)
                    logits_f32 = out["dir_logits"].float()
                    loss_dir = sum(
                        F.cross_entropy(logits_f32[:, c_i, :], y_dir[:, c_i], weight=ch_weight_tensors[c_i])
                        for c_i in range(num_channels)
                    ) / float(num_channels)

                    # Weight active-channel prominence 1.0 vs inactive 0.20 to prevent prominence collapse
                    prom_w = torch.where(y_dir != 1, 1.0, 0.20)
                    loss_prom = (prom_w * (out["prom_pred"].float() - y_prom) ** 2).mean()
                    loss_tone = F.mse_loss(out["tone_pred"].float(), y_tone)
                    loss = (loss_dir + 0.5 * loss_prom + 0.25 * loss_tone) / grad_accum_steps

                loss.backward()
                total_loss += float(loss.item()) * grad_accum_steps

                if step % grad_accum_steps == 0 or step == len(batch_idx_list):
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    optimizer.zero_grad()
            print(
                f"  [student:{yr_tag}] epoch {ep+1}/{epochs} avg_loss={total_loss / max(len(batch_idx_list), 1):.4f}"
            )

        # Per-channel temperature calibration on chronological pre-cutoff validation tail
        model.eval()
        ch_temps = [1.0] * num_channels
        if len(cal_items) >= 10:
            cal_batches = build_length_sorted_batch_indices(
                [it["char_len"] for it in cal_items], batch_size=batch_size * 2, shuffle=False
            )
            cal_logits_list, cal_targets_list = [], []
            with torch.no_grad():
                for b_indices in cal_batches:
                    cb = _collate_slice([cal_items[i] for i in b_indices])
                    with _amp_ctx():
                        co = model(cb["input_ids"].to(device), cb["attention_mask"].to(device))
                    cal_logits_list.append(co["dir_logits"].float().cpu())
                    cal_targets_list.append(cb["dirs"])
            all_l = torch.cat(cal_logits_list, dim=0)  # (N_cal, C, 3)
            all_t = torch.cat(cal_targets_list, dim=0)  # (N_cal, C)
            for c_i in range(num_channels):
                w_cpu = ch_weight_tensors[c_i].cpu()
                best_t, best_nll = 1.0, float("inf")
                for cand_t in (0.7, 0.85, 1.0, 1.15, 1.35, 1.6, 2.0):
                    nll = float(F.cross_entropy(all_l[:, c_i, :] / cand_t, all_t[:, c_i], weight=w_cpu).item())
                    if nll < best_nll:
                        best_nll, best_t = nll, cand_t
                ch_temps[c_i] = best_t

        temp_tensor = torch.tensor(ch_temps, dtype=torch.float32, device=device).view(1, num_channels, 1)

        # Out-of-sample length-sorted inference on target_years
        infer_batches = build_length_sorted_batch_indices(
            [it["char_len"] for it in infer_items], batch_size=batch_size * 2, shuffle=False
        )
        pred_records = []
        fold_accns = []
        fold_rel_embs = []
        fold_has_span = []
        fold_span_embs = []

        with torch.no_grad():
            for b_indices in infer_batches:
                ib = _collate_slice([infer_items[i] for i in b_indices])
                with _amp_ctx():
                    io = model(ib["input_ids"].to(device), ib["attention_mask"].to(device))
                    probs = torch.softmax(io["dir_logits"].float() / temp_tensor, dim=-1).cpu().numpy()
                    proms = io["prom_pred"].float().cpu().numpy()
                    tones = io["tone_pred"].float().cpu().numpy()
                    embs = io["embedding"].float().cpu().numpy()

                    quote_texts = []
                    has_q_flags = []
                    for sp_txt in ib["self_span_texts"]:
                        clean_sp = str(sp_txt or "").strip()
                        has_q_flags.append(bool(clean_sp))
                        quote_texts.append(clean_sp if clean_sp else "no driver cited")
                    q_enc = tokenizer(
                        quote_texts, padding=True, truncation=True, max_length=384, return_tensors="pt"
                    ).to(device)
                    q_out = model.encoder(**q_enc)
                    q_mask = q_enc["attention_mask"].unsqueeze(-1).to(q_out.last_hidden_state.dtype)
                    q_pool = (q_out.last_hidden_state * q_mask).sum(dim=1) / q_mask.sum(dim=1).clamp(min=1e-6)
                    q_embs = F.normalize(q_pool.float(), p=2, dim=-1).cpu().numpy()

                for k, accn in enumerate(ib["accession_numbers"]):
                    ch_scores = compute_calibrated_channel_scores(
                        probs[k].tolist(), proms[k].tolist(), abstain_threshold=abstain_threshold
                    )
                    rec = {
                        "accession_number": accn,
                        "cik": ib["ciks"][k],
                        "chronobert_repo": repo_id,
                        "temperature_mean": round(sum(ch_temps) / len(ch_temps), 4),
                        "student_tone": round(float(tones[k]), 5),
                        "has_driver_span_embedding": bool(has_q_flags[k]),
                    }
                    for c_idx, cname in enumerate(DEACS_CHANNELS):
                        rec[f"stu_{cname}_score"] = ch_scores[c_idx]
                        rec[f"stu_{cname}_p_active"] = round(float(1.0 - probs[k][c_idx][1]), 5)
                    pred_records.append(rec)

                    fold_accns.append(accn)
                    fold_rel_embs.append(embs[k].astype(np.float16))
                    fold_has_span.append(bool(has_q_flags[k]))
                    fold_span_embs.append(
                        q_embs[k].astype(np.float16) if has_q_flags[k] else np.zeros_like(embs[k], dtype=np.float16)
                    )

        pd.DataFrame(pred_records).to_parquet(shard_out, compression="zstd", index=False)
        np.savez_compressed(
            shard_npz,
            accessions=np.asarray(fold_accns, dtype="U32"),
            release_embeddings=np.stack(fold_rel_embs, axis=0),
            has_driver_span=np.asarray(fold_has_span, dtype=bool),
            driver_span_embeddings=np.stack(fold_span_embs, axis=0),
        )
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    shards = sorted(ckpt_dir.glob("preds_*.parquet"))
    npz_shards = sorted(ckpt_dir.glob("embs_*.npz"))
    if shards:
        full_preds = pd.concat([pd.read_parquet(s) for s in shards], ignore_index=True).drop_duplicates(
            subset=["accession_number"], keep="last"
        )
        full_preds.to_parquet(out_path, compression="zstd", index=False)

        if npz_shards:
            all_acc = []
            all_rel = []
            all_has = []
            all_sp = []
            seen_a = set()
            # Iterate reverse so 'keep=last' matches Parquet deduplication
            for ns in reversed(npz_shards):
                with np.load(ns, allow_pickle=False) as arc:
                    accs = arc["accessions"].tolist()
                    rmat = arc["release_embeddings"]
                    hvec = arc["has_driver_span"].tolist()
                    smat = arc["driver_span_embeddings"]
                    for idx, a in enumerate(accs):
                        a_s = str(a)
                        if a_s not in seen_a:
                            seen_a.add(a_s)
                            all_acc.append(a_s)
                            all_rel.append(rmat[idx])
                            all_has.append(bool(hvec[idx]))
                            all_sp.append(smat[idx])
            if all_acc:
                np.savez_compressed(
                    out_npz,
                    accessions=np.asarray(all_acc, dtype="U32"),
                    release_embeddings=np.stack(all_rel, axis=0),
                    has_driver_span=np.asarray(all_has, dtype=bool),
                    driver_span_embeddings=np.stack(all_sp, axis=0),
                )

        print(
            f"[student] Consolidated {len(full_preds):,} out-of-sample ChronoBERT predictions -> {out_path} "
            f"(compact embeddings -> {out_npz})"
        )
    return out_path


# ------------------------------------------------------------------------------------------------------------
# 10-K paragraph vectors
# ------------------------------------------------------------------------------------------------------------


def mean_pool_and_l2_normalize(last_hidden_state, attention_mask):
    """Attention-masked mean pooling followed by L2 normalization (PyTorch tensor)."""
    import torch
    import torch.nn.functional as F

    mask = attention_mask.unsqueeze(-1).to(last_hidden_state.dtype)
    summed = (last_hidden_state * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1e-6)
    pooled = summed / counts
    return F.normalize(pooled, p=2, dim=-1)


def deidentify_item1_paragraphs_for_router(
    paragraphs, *, entity_name="", ticker="", historical_names=(), peer_gazetteer=None, mask_numbers=True
):
    """Neuter 10-K Item 1 paragraphs so they match the de-identified token space of 8-K driver spans."""
    if not paragraphs:
        return []
    header_hint = paragraphs[0][:2000]
    return [
        neuter_release_text(
            p,
            entity_name=entity_name,
            ticker=ticker,
            entity_aliases=historical_names,
            header_sample=header_hint,
            peer_gazetteer=peer_gazetteer,
            mask_numbers=mask_numbers,
        )
        for p in paragraphs
    ]


def cache_item1_paragraph_embeddings_colab(
    item1_parquet,
    out_cache_parquet,
    chronobert_template="manelalab/chrono-bert-v1-{prev_year}1231",
    batch_size=32,
    device="cuda",
    *,
    max_allowed_model_year=2021,
    deidentify_paragraphs=True,
    mask_numbers=True,
):
    """Encode de-identified 10-K Item 1 paragraphs using strictly pre-filing (and <= Track A cutoff) ChronoBERT."""
    import pandas as pd
    import torch
    from transformers import AutoModel, AutoTokenizer

    out_p = Path(out_cache_parquet)
    if out_p.exists():
        print(f"[text_models] Using existing paragraph embedding cache: {out_p}")
        return out_p

    df = pd.read_parquet(item1_parquet)
    df = df[df["item1_text"].notna() & (df["item1_char_len"] > 400)].copy()
    cap_year = min(max(int(max_allowed_model_year), 1999), 2024)
    # Group by filing year so each 10-K filed in year Y uses ChronoBERT-min(Y-1, cap_year)1231
    df["model_year"] = df["filing_date"].str.slice(0, 4).astype(int).subtract(1).clip(1999, cap_year)

    gazetteer = None
    if deidentify_paragraphs:
        gaz_entities = []
        for r_g in df.to_dict("records"):
            en = str(r_g.get("entity_name") or "")
            tk = str(r_g.get("ticker") or "")
            if en or tk:
                gaz_entities.append((en, tk))
        gazetteer = build_universe_gazetteer(gaz_entities)

    records = []
    for m_yr, grp in df.groupby("model_year"):
        repo_id = chronobert_template.format(prev_year=int(m_yr))
        print(f"[text_models] Encoding {len(grp):,} 10-Ks with {repo_id} (cap_year={cap_year}) ...")
        tok = AutoTokenizer.from_pretrained(repo_id)
        mdl = AutoModel.from_pretrained(
            repo_id,
            torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
            attn_implementation="sdpa",
        ).to(device)
        mdl.eval()

        for row in grp.to_dict("records"):
            raw_paras = split_item1_into_paragraphs(str(row["item1_text"]), min_words=25, max_paragraphs=32)
            if not raw_paras:
                continue
            hist_names = ()
            raw_hist = row.get("all_historical_names_json")
            if raw_hist and isinstance(raw_hist, str):
                try:
                    hist_names = tuple(str(x) for x in json.loads(raw_hist) if x)
                except json.JSONDecodeError:
                    hist_names = ()
            paras = (
                deidentify_item1_paragraphs_for_router(
                    raw_paras,
                    entity_name=str(row.get("entity_name") or ""),
                    ticker=str(row.get("ticker") or ""),
                    historical_names=hist_names,
                    peer_gazetteer=gazetteer,
                    mask_numbers=mask_numbers,
                )
                if deidentify_paragraphs
                else raw_paras
            )
            para_vecs = []
            with torch.no_grad():
                for start in range(0, len(paras), batch_size):
                    chunk = paras[start : start + batch_size]
                    enc = tok(
                        chunk,
                        padding=True,
                        truncation=True,
                        max_length=512,
                        return_tensors="pt",
                    ).to(device)
                    out = mdl(**enc)
                    normed = mean_pool_and_l2_normalize(out.last_hidden_state, enc["attention_mask"])
                    para_vecs.extend(normed.float().cpu().tolist())
            records.append(
                {
                    "accession_number": str(row["accession_number"]),
                    "cik": str(row["cik"]),
                    "filing_date": str(row["filing_date"]),
                    "model_year": int(m_yr),
                    "deidentified_paragraphs": bool(deidentify_paragraphs),
                    "num_paragraphs": len(para_vecs),
                    "paragraph_embeddings": para_vecs,
                }
            )
        del mdl
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    out_p.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_parquet(out_p, compression="zstd", index=False)
    print(f"[text_models] Saved {len(records):,} 10-K paragraph embedding bundles -> {out_p}")
    return out_p
