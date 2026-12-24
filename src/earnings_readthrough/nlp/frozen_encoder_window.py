"""Track A Frozen Dated Window Encoder (`FinBERT-5b0dae1` / `ChronoBERT-20201231`) + Logistic Heads.

Follows the exact pre-2022 temporal-integrity design (Engelberg et al., 2026; Proposal Page 6):
  1. Enforces pre-2022 checkpoint provenance (`validate_track_a_encoder_vintage`), freezing Yang et al.'s
     Sept 15, 2021 FinBERT encoder pinned to commit `5b0dae1` (or `manelalab/chrono-bert-v1-<=20211231`),
     and mean-pooling **content tokens only** (excluding `[CLS]`, `[SEP]`, and `[PAD]` via
     `special_tokens_mask`) on masked 3-sentence windows.
  2. Fits L2-regularized multi-label logistic classification heads for `D`, `C`, and `F` (plus optional
     learned window-polarity heads `dir_head_D/C/F`) via Newton-Raphson IRLS in pure Python or NumPy.
  3. Selects per-label probability thresholds `(tau_D, tau_C, tau_F)` maximizing development F1
     on disjoint-issuer 2017 windows.
  4. Resolves window-level driver polarity per label via clause-targeted polarity (`resolve_clause_targeted_polarity`
     + optional learned polarity heads) rather than `clauses[0]`, preventing polarity inversion on
     offsetting releases such as Caterpillar Q3 2019, and aggregates to `ReleaseAttributionV2` with
     ZERO test-time LLM dependency.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import json
import math
import re
from typing import Any

from earnings_readthrough.attribution_schema import (
    EvidenceWindow,
    ReleaseAttributionV2,
    WindowAttributionScore,
    aggregate_windows_to_release_v2,
)
from earnings_readthrough.entity_neuterer import UniverseEntityGazetteer
from earnings_readthrough.models.linear_huber import _solve_dense_linear_system
from earnings_readthrough.nlp.dictionary_attribution import (
    O_CHANNEL_INVENTORY_RE,
    O_FX_INORGANIC_RE,
    O_SUPPLY_CONSTRAINT_RE,
    resolve_clause_targeted_polarity,
)
from earnings_readthrough.nlp.window_segmenter import build_release_evidence_windows

try:
    import numpy as _np  # type: ignore[import-not-found]
except ImportError:
    _np = None

ALLOWED_FINBERT_2021_COMMIT_PREFIXES: tuple[str, ...] = (
    "5b0dae1",  # Sept 15, 2021 ("Update config.json" - last 2021 commit of yiyanghkust/finbert-pretrain)
    "9d1d55c",  # Sept 11, 2021
    "4835db7",  # Aug 23, 2021
    "fa7dbdf",  # Aug 23, 2021
)

POST_2021_DISALLOWED_TOKENS: tuple[str, ...] = (
    "qwen",
    "llama",
    "mistral",
    "gemma",
    "deepseek",
    "modernbert",
    "gpt-4",
    "deberta-v3",
)


def validate_track_a_encoder_vintage(
    repo_id: str,
    revision: str | None = "5b0dae1",
    *,
    enforce_pre_2022: bool = True,
) -> None:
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


def _sigmoid_scalar(z: float) -> float:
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
    coef_: tuple[float, ...] = ()

    def fit(self, x_rows: list[list[float]], y_bin: list[int]) -> BinaryLogisticHead:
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

    def predict_proba(self, x_rows: list[list[float]]) -> list[float]:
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


def compute_binary_f1_precision_recall(
    probs: list[float],
    y_true: list[int],
    threshold: float,
) -> tuple[float, float, float, int]:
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
    dev_probs: list[float],
    dev_y_true: list[int],
    grid: tuple[float, ...] = (0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75),
) -> tuple[float, dict[str, float]]:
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
    thresholds_: tuple[float, float, float] = (0.50, 0.50, 0.50)
    dev_metrics_: dict[str, dict[str, float]] | None = None

    def fit_and_calibrate(
        self,
        train_embs: list[list[float]],
        train_labels_dcf: list[tuple[int, int, int]],
        dev_embs: list[list[float]] | None = None,
        dev_labels_dcf: list[tuple[int, int, int]] | None = None,
        *,
        train_dirs_dcf: list[tuple[int, int, int]] | None = None,
    ) -> MultiLabelDCFWindowHeads:
        n_tr = max(len(train_labels_dcf), 1)
        heads: list[BinaryLogisticHead] = []
        dir_heads: list[BinaryLogisticHead | None] = [None, None, None]

        for col_idx in range(3):
            y_col = [int(lbl[col_idx]) for lbl in train_labels_dcf]
            pos = max(sum(y_col), 1)
            pw = min(max(math.sqrt((n_tr - pos) / pos), 1.0), 5.0)
            h = BinaryLogisticHead(l2_penalty=self.l2_penalty, pos_weight=pw).fit(train_embs, y_col)
            heads.append(h)

            if train_dirs_dcf is not None and len(train_dirs_dcf) == len(train_embs):
                signed_x: list[list[float]] = []
                signed_y: list[int] = []
                for emb_row, lbl_t, dir_t in zip(train_embs, train_labels_dcf, train_dirs_dcf):
                    if int(lbl_t[col_idx]) > 0 and int(dir_t[col_idx]) in {-1, 1}:
                        signed_x.append(emb_row)
                        signed_y.append(1 if int(dir_t[col_idx]) > 0 else 0)
                if len(signed_y) >= 4 and (0 < sum(signed_y) < len(signed_y)):
                    dir_heads[col_idx] = BinaryLogisticHead(l2_penalty=self.l2_penalty).fit(signed_x, signed_y)

        self.head_D, self.head_C, self.head_F = heads[0], heads[1], heads[2]
        self.dir_head_D, self.dir_head_C, self.dir_head_F = dir_heads[0], dir_heads[1], dir_heads[2]

        if dev_embs and dev_labels_dcf:
            taus: list[float] = []
            metrics_map: dict[str, dict[str, float]] = {}
            for name, head, col_idx in (("D", self.head_D, 0), ("C", self.head_C, 1), ("F", self.head_F, 2)):
                d_probs = head.predict_proba(dev_embs)
                d_true = [int(lbl[col_idx]) for lbl in dev_labels_dcf]
                tau, m_info = select_optimal_f1_threshold(d_probs, d_true)
                taus.append(tau)
                metrics_map[name] = m_info
            self.thresholds_ = (taus[0], taus[1], taus[2])
            self.dev_metrics_ = metrics_map
        return self

    def predict_window_probs(self, window_embs: list[list[float]]) -> list[tuple[float, float, float]]:
        if not window_embs or not (self.head_D and self.head_C and self.head_F):
            return [(0.0, 0.0, 0.0) for _ in window_embs]
        pd = self.head_D.predict_proba(window_embs)
        pc = self.head_C.predict_proba(window_embs)
        pf = self.head_F.predict_proba(window_embs)
        return list(zip(pd, pc, pf))

    def _resolve_dir_with_optional_head(
        self,
        sentence: str,
        label: str,
        dir_head: BinaryLogisticHead | None,
        window_emb: list[float],
    ) -> tuple[int, bool]:
        clause_dir, intra_off = resolve_clause_targeted_polarity(sentence, label)
        if clause_dir != 0:
            return clause_dir, intra_off
        if dir_head is not None:
            p_pos = dir_head.predict_proba([window_emb])[0]
            return (1 if p_pos >= 0.5 else -1), intra_off
        return (-1 if label == "F" else 0), intra_off

    def score_release_from_window_embeddings(
        self,
        *,
        cik: str,
        accession_number: str,
        all_windows: list[EvidenceWindow],
        elig_window_embs: list[list[float]],
        headline_yoy_growth_pp: float | None = None,
    ) -> ReleaseAttributionV2:
        elig_windows = [w for w in all_windows if w.is_eligible_sales_window]
        probs_dcf = self.predict_window_probs(elig_window_embs)
        scored: list[WindowAttributionScore] = []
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


def mean_pool_content_tokens_exclude_special(
    last_hidden_state: Any,
    attention_mask: Any,
    special_tokens_mask: Any | None = None,
) -> Any:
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
    texts: list[str],
    repo_id: str = "yiyanghkust/finbert-pretrain",
    revision: str | None = "5b0dae1",
    batch_size: int = 64,
    max_length: int = 192,
    device: str | None = None,
    *,
    enforce_pre_2022_track_a: bool = True,
) -> list[list[float]]:
    """Mean-pool content tokens using a strictly frozen pre-2022 encoder (`FinBERT-5b0dae1` or `ChronoBERT-20201231`)."""
    validate_track_a_encoder_vintage(repo_id, revision, enforce_pre_2022=enforce_pre_2022_track_a)
    if not texts:
        return []
    import torch
    from transformers import AutoModel, AutoTokenizer

    eff_dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    kw: dict[str, Any] = {}
    if revision:
        kw["revision"] = revision
    tok = AutoTokenizer.from_pretrained(repo_id, **kw)
    mdl = AutoModel.from_pretrained(repo_id, **kw).to(eff_dev)
    mdl.eval()
    for param in mdl.parameters():
        param.requires_grad_(False)

    all_vecs: list[list[float]] = []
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
    releases_rows: list[dict[str, Any]],
    heads: MultiLabelDCFWindowHeads,
    *,
    repo_id: str = "yiyanghkust/finbert-pretrain",
    revision: str | None = "5b0dae1",
    peer_gazetteer: UniverseEntityGazetteer | None = None,
    enforce_pre_2022_track_a: bool = True,
) -> list[dict[str, Any]]:
    """Segment every release into eligible sales windows, batch-encode with frozen pre-2022 FinBERT,
    and aggregate to release-level `ReleaseAttributionV2` records with exact span offsets.
    """
    validate_track_a_encoder_vintage(repo_id, revision, enforce_pre_2022=enforce_pre_2022_track_a)
    windows_by_rel: list[list[EvidenceWindow]] = []
    flat_elig_texts: list[str] = []
    elig_slices: list[tuple[int, int]] = []

    for r in releases_rows:
        hist_names: tuple[str, ...] = ()
        raw_hist = r.get("all_historical_names_json")
        if raw_hist and isinstance(raw_hist, str):
            try:
                hist_names = tuple(str(x) for x in json.loads(raw_hist) if x)
            except json.JSONDecodeError:
                hist_names = ()
        pe_raw = str(r.get("matched_period_end") or "")[:10]
        pe_d: date | None = None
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

    results: list[dict[str, Any]] = []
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
        results.append(rel_attr.to_flat_dict(prefix="enc_"))
    return results
