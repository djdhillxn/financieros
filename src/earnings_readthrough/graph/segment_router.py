"""Discourse-to-Item-1 Segment Router (`M6`) using Vintage `ChronoBERT-{Y-1}1231`.

Routes a peer's specific sales-driver explanation span to target firms based on the maximum
cosine alignment between the explanation span embedding and each target firm's de-identified
10-K Item 1 product/segment paragraphs (cached once per 10-K accession on Google Drive).

Methodological hygiene (Round 2 `S2-10`):
  1. De-identifies/neuters 10-K Item 1 paragraphs (`[FIRM]`, `[OTHER_FIRM]`, `[AMT]`, `[PCT]`,
     `[YEAR]`) before encoding so 10-K paragraphs occupy the exact same anonymized token space
     as neutered 8-K attribution windows.
  2. Caps `model_year <= max_allowed_model_year` (default `2021` for Track A sealed `2022-2025`
     integrity; `2024` opt-in for Track B post-cutoff runs).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from earnings_readthrough.entity_neuterer import (
    UniverseEntityGazetteer,
    build_universe_gazetteer,
    neuter_release_text,
)
from earnings_readthrough.ingest.item1_parser import split_item1_into_paragraphs


def mean_pool_and_l2_normalize(last_hidden_state: Any, attention_mask: Any) -> Any:
    """Attention-masked mean pooling followed by L2 normalization (PyTorch tensor)."""
    import torch
    import torch.nn.functional as F

    mask = attention_mask.unsqueeze(-1).to(last_hidden_state.dtype)
    summed = (last_hidden_state * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1e-6)
    pooled = summed / counts
    return F.normalize(pooled, p=2, dim=-1)


def deidentify_item1_paragraphs_for_router(
    paragraphs: list[str],
    *,
    entity_name: str = "",
    ticker: str = "",
    historical_names: tuple[str, ...] = (),
    peer_gazetteer: UniverseEntityGazetteer | None = None,
    mask_numbers: bool = True,
) -> list[str]:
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


def compute_segment_routed_weight(
    lexical_weight: float,
    target_item1_para_embs: list[list[float]],
    peer_driver_span_emb: list[float] | None,
    alpha: float = 0.55,
) -> float:
    """Blend lexical 10-K similarity with paragraph-level explanation alignment:
    w_routed = alpha * w_lex + (1 - alpha) * max_m max(0, cos(e_{i,m}^{Item1}, e_{j,t}^{span})).
    """
    if not target_item1_para_embs or not peer_driver_span_emb:
        return lexical_weight
    best_cos = 0.0
    for p_emb in target_item1_para_embs:
        dot = sum(a * b for a, b in zip(p_emb, peer_driver_span_emb))
        if dot > best_cos:
            best_cos = dot
    return alpha * lexical_weight + (1.0 - alpha) * best_cos


def cache_item1_paragraph_embeddings_colab(
    item1_parquet: str | Path,
    out_cache_parquet: str | Path,
    chronobert_template: str = "manelalab/chrono-bert-v1-{prev_year}1231",
    batch_size: int = 32,
    device: str = "cuda",
    *,
    max_allowed_model_year: int = 2021,
    deidentify_paragraphs: bool = True,
    mask_numbers: bool = True,
) -> Path:
    """Encode de-identified 10-K Item 1 paragraphs using strictly pre-filing (and <= Track A cutoff) ChronoBERT."""
    import pandas as pd
    import torch
    from transformers import AutoModel, AutoTokenizer

    out_p = Path(out_cache_parquet)
    if out_p.exists():
        print(f"[segment_router] Using existing paragraph embedding cache: {out_p}")
        return out_p

    df = pd.read_parquet(item1_parquet)
    df = df[df["item1_text"].notna() & (df["item1_char_len"] > 400)].copy()
    cap_year = min(max(int(max_allowed_model_year), 1999), 2024)
    # Group by filing year so each 10-K filed in year Y uses ChronoBERT-min(Y-1, cap_year)1231
    df["model_year"] = df["filing_date"].str.slice(0, 4).astype(int).subtract(1).clip(1999, cap_year)

    gazetteer: UniverseEntityGazetteer | None = None
    if deidentify_paragraphs:
        gaz_entities: list[tuple[str, str]] = []
        for r_g in df.to_dict("records"):
            en = str(r_g.get("entity_name") or "")
            tk = str(r_g.get("ticker") or "")
            if en or tk:
                gaz_entities.append((en, tk))
        gazetteer = build_universe_gazetteer(gaz_entities)

    records: list[dict[str, Any]] = []
    for m_yr, grp in df.groupby("model_year"):
        repo_id = chronobert_template.format(prev_year=int(m_yr))
        print(f"[segment_router] Encoding {len(grp):,} 10-Ks with {repo_id} (cap_year={cap_year}) ...")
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
            hist_names: tuple[str, ...] = ()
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
            para_vecs: list[list[float]] = []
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
    print(f"[segment_router] Saved {len(records):,} 10-K paragraph embedding bundles -> {out_p}")
    return out_p
