"""Point-in-Time 10-K Item 1 Product-Market Competitor Graph (`OpenTNIC-PIT` V1 & V2).

Implements Hoberg & Phillips (2010, 2016) directly on SEC CIKs with strict temporal isolation:
  1. Uses ONLY each firm's most recent Form 10-K filed on or before `as_of_date`, enforcing an
     explicit maximum freshness age (`max_10k_age_days = 548` / 18 months in V2).
  2. Optionally strips corporate brand names and tickers alongside English stopwords, SEC filing
     boilerplate, calendar terms, and geographic terms before fitting word unigram and bigram
     (`ngram_max = 2`) TF-IDF strictly on the active `as_of_date` cross-section.
  3. Supports both:
     - `"same_sic2"` (V2 Primary): locks up to `top_k` (`5`) positive-cosine peers within the
       same two-digit SIC group, excluding corporate-family duplicates and breaking ties by CIK.
     - `"unconstrained_tnic"` (V1 / Generalization): calibrates `tau_sim(as_of_date)` to match
       3-digit SIC co-membership pair density across all active firms.
  4. Saves peer rank, shared top product unigrams/bigrams, and provides a blind 60-pair rivalry
     audit exporter (`export_blind_peer_rivalry_sample`) for Pre-Test Quality Control Gate 2.
"""

from __future__ import annotations

from collections import Counter
import csv
from dataclasses import dataclass, field
from datetime import date, timedelta
import json
import math
from pathlib import Path
import random
import re
from typing import Any

from earnings_readthrough.entity_neuterer import _strip_legal_suffixes, extract_self_aliases_and_patterns

SENTENCE_SPLIT_FOR_BIGRAMS_RE = re.compile(r"[\.\!\?\n;:\(\)\[\]]+")
TOKEN_RE = re.compile(r"\b[a-z][a-z\-]{2,24}\b")

STOPWORDS_AND_SEC_BOILERPLATE = frozenset(
    {
        "the", "and", "for", "that", "with", "this", "from", "are", "our", "have", "has", "was",
        "were", "will", "would", "could", "should", "their", "they", "which", "other", "such",
        "into", "more", "than", "also", "these", "those", "some", "may", "can", "any", "all",
        "its", "not", "but", "been", "being", "over", "under", "between", "through", "during",
        "including", "include", "includes", "related", "certain", "various", "primarily",
        "substantially", "approximately", "significant", "material", "general", "generally",
        # SEC / financial filing boilerplate
        "company", "corporation", "inc", "corp", "llc", "ltd", "group", "holdings", "registrant",
        "item", "part", "form", "sec", "commission", "exchange", "act", "securities", "annual",
        "report", "quarterly", "fiscal", "year", "years", "quarter", "quarters", "month", "months",
        "ended", "ending", "period", "periods", "million", "millions", "billion", "billions",
        "thousand", "thousands", "dollar", "dollars", "percent", "percentage", "table", "note",
        "notes", "consolidated", "financial", "statements", "operations", "operating", "business",
        "results", "management", "board", "directors", "stock", "shares", "common", "preferred",
        "january", "february", "march", "april", "june", "july", "august", "september", "october",
        "november", "december", "contents", "index", "page", "see", "refer", "herein", "thereof",
        # Geographic terms (excluded per Hoberg & Phillips Note 2)
        "united", "states", "america", "american", "north", "south", "east", "west", "central",
        "international", "global", "foreign", "domestic", "california", "texas", "york", "florida",
        "illinois", "massachusetts", "washington", "georgia", "ohio", "pennsylvania", "michigan",
        "delaware", "virginia", "new", "city", "state", "county", "europe", "asia", "china",
        "canada", "mexico", "japan", "germany", "kingdom", "london",
    }
)


@dataclass(frozen=True)
class PeerEdge:
    peer_cik: str
    raw_cosine: float
    excess_similarity: float
    normalized_weight: float
    rank: int = 1
    shared_top_terms: tuple[str, ...] = ()


@dataclass(frozen=True)
class TargetGraphStats:
    """Point-in-time product-market structure statistics for a target firm."""

    total_rivals: int
    tnic_hhi: float
    top_k_excess_sim_sum: float


@dataclass(frozen=True)
class PointInTimeGraphSnapshot:
    as_of_date: str
    active_firms: int
    sic3_pair_density: float
    similarity_threshold: float
    peers_by_target: dict[str, tuple[PeerEdge, ...]]
    stats_by_target: dict[str, TargetGraphStats] = field(default_factory=dict)
    backend_used: str = "python_inverted_index"


def anonymize_item1_company_identifiers(
    text: str,
    entity_name: str = "",
    ticker: str = "",
    historical_names: tuple[str, ...] = (),
) -> str:
    """Strip the registrant's own current and historical brand names and ticker symbol from 10-K Item 1 text."""
    if not text or not (entity_name or ticker or historical_names):
        return text
    out = text
    names_to_strip = [n for n in (entity_name, *historical_names) if n]
    if not names_to_strip and ticker:
        names_to_strip = [""]
    seen_names: set[str] = set()
    for idx, nm in enumerate(names_to_strip):
        key = nm.strip().lower()
        if idx > 0 and key in seen_names:
            continue
        seen_names.add(key)
        pats, _ = extract_self_aliases_and_patterns(
            entity_name=nm,
            ticker=ticker if idx == 0 else "",
            header_sample=text[:2000] if idx == 0 else "",
            include_ambiguous_self_root=False,
        )
        for pat in pats:
            out = pat.sub(" ", out)
    return out


def tokenize_item1_product_words(text: str, ngram_max: int = 1) -> Counter[str]:
    """Extract filtered product unigrams and optional within-clause bigrams (`ngram_max = 2`)."""
    counts: Counter[str] = Counter()
    if ngram_max <= 1:
        for m in TOKEN_RE.finditer(text.lower()):
            tok = m.group(0).strip("-")
            if len(tok) >= 3 and tok not in STOPWORDS_AND_SEC_BOILERPLATE:
                counts[tok] += 1
        return counts

    lower_txt = text.lower()
    for clause in SENTENCE_SPLIT_FOR_BIGRAMS_RE.split(lower_txt):
        if not clause:
            continue
        clause_toks: list[str] = []
        for m in TOKEN_RE.finditer(clause):
            tok = m.group(0).strip("-")
            if len(tok) >= 3 and tok not in STOPWORDS_AND_SEC_BOILERPLATE:
                counts[tok] += 1
                clause_toks.append(tok)
        if len(clause_toks) >= 2:
            for k in range(len(clause_toks) - 1):
                counts[f"{clause_toks[k]}_{clause_toks[k + 1]}"] += 1
    return counts


def compute_sic3_pair_density(sics: list[int]) -> float:
    """Fraction of unordered firm pairs sharing the same 3-digit SIC code."""
    n = len(sics)
    if n < 2:
        return 0.0205
    buckets: Counter[int] = Counter(s // 10 for s in sics if s > 0)
    same_pairs = sum(c * (c - 1) // 2 for c in buckets.values())
    total_pairs = n * (n - 1) // 2
    density = same_pairs / total_pairs if total_pairs > 0 else 0.0205
    return min(max(density, 0.01), 0.25)


def extract_active_10k_fingerprint(
    item1_rows: list[dict[str, Any]],
    as_of_date: date,
    max_10k_age_days: int | None = None,
) -> tuple[tuple[str, str], ...]:
    """Return sorted `(cik, latest_filing_date)` fingerprint of active 10-Ks as of `as_of_date`."""
    latest_fdate: dict[str, str] = {}
    cutoff_iso = as_of_date.isoformat()
    min_iso = (
        (as_of_date - timedelta(days=max_10k_age_days)).isoformat()
        if max_10k_age_days is not None
        else "0000-01-01"
    )
    for row in item1_rows:
        fdate = str(row.get("filing_date") or "")
        txt = row.get("item1_text")
        cik = str(row.get("cik") or "")
        if not (cik and fdate and txt) or fdate > cutoff_iso or fdate < min_iso or len(txt) < 500:
            continue
        prev = latest_fdate.get(cik)
        if prev is None or fdate >= prev:
            latest_fdate[cik] = fdate
    return tuple(sorted(latest_fdate.items()))


def _compute_pair_sims_python_inverted(
    vectors: list[dict[int, float]],
) -> dict[tuple[int, int], float]:
    """Exact pure-Python sparse inverted-index upper-triangle cosine similarities."""
    inverted: dict[int, list[tuple[int, float]]] = {}
    for doc_idx, vec in enumerate(vectors):
        for term_id, weight in vec.items():
            inverted.setdefault(term_id, []).append((doc_idx, weight))

    pair_sims: dict[tuple[int, int], float] = {}
    for postings in inverted.values():
        m = len(postings)
        for a in range(m):
            i_idx, w_i = postings[a]
            for b in range(a + 1, m):
                j_idx, w_j = postings[b]
                key = (i_idx, j_idx) if i_idx < j_idx else (j_idx, i_idx)
                pair_sims[key] = pair_sims.get(key, 0.0) + w_i * w_j
    return pair_sims


def _compute_pair_sims_scipy_sparse(
    vectors: list[dict[int, float]],
    n_vocab: int,
) -> dict[tuple[int, int], float] | None:
    """Fast C++/BLAS `scipy.sparse.csr_matrix` `X @ X.T` cosine similarities when SciPy is installed."""
    try:
        import numpy as np  # type: ignore[import-not-found]
        from scipy.sparse import csr_matrix, triu  # type: ignore[import-not-found]
    except ImportError:
        return None

    n_firms = len(vectors)
    if n_vocab == 0:
        return {}

    data: list[float] = []
    indices: list[int] = []
    indptr: list[int] = [0]
    for vec in vectors:
        for term_id, weight in sorted(vec.items()):
            indices.append(term_id)
            data.append(weight)
        indptr.append(len(data))

    mat = csr_matrix(
        (np.asarray(data, dtype=np.float64), np.asarray(indices, dtype=np.int32), np.asarray(indptr, dtype=np.int32)),
        shape=(n_firms, n_vocab),
    )
    upper = triu(mat @ mat.T, k=1, format="coo")
    rows_arr = upper.row.tolist()
    cols_arr = upper.col.tolist()
    vals_arr = upper.data.tolist()
    return {
        (int(r_i), int(c_j)): float(v)
        for r_i, c_j, v in zip(rows_arr, cols_arr, vals_arr)
        if v > 0.0
    }


def compute_tnic_similarity_hhi(above_threshold_cosines: list[float]) -> float:
    """Similarity-weighted Hoberg-Phillips TNIC Herfindahl concentration proxy in `(0, 1]`."""
    if not above_threshold_cosines:
        return 1.0
    members = [1.0, *(c for c in above_threshold_cosines if c > 0.0)]
    total = sum(members)
    if total <= 0.0:
        return 1.0
    return sum((m / total) ** 2 for m in members)


def _corporate_family_root(entity_name: str) -> str:
    if not entity_name:
        return ""
    toks = _strip_legal_suffixes(entity_name).lower().split()
    return " ".join(toks[:2]) if len(toks) >= 2 else (toks[0] if toks else "")


def _top_shared_terms(
    vec_i: dict[int, float],
    vec_j: dict[int, float],
    id_to_term: list[str],
    limit: int = 5,
) -> tuple[str, ...]:
    if len(vec_i) > len(vec_j):
        vec_i, vec_j = vec_j, vec_i
    contribs: list[tuple[float, str]] = []
    for t_id, w_i in vec_i.items():
        w_j = vec_j.get(t_id)
        if w_j is not None:
            contribs.append((w_i * w_j, id_to_term[t_id]))
    contribs.sort(key=lambda x: x[0], reverse=True)
    return tuple(t for _, t in contribs[:limit])


def build_pit_competitor_graph(
    item1_rows: list[dict[str, Any]],
    sic_by_cik: dict[str, int],
    as_of_date: date,
    top_k: int = 5,
    min_doc_freq: int = 2,
    max_doc_freq_ratio: float = 0.50,
    weight_shrinkage_c0: float = 0.05,
    use_scipy_if_available: bool = True,
    *,
    max_10k_age_days: int | None = None,
    ngram_max: int = 1,
    peer_sic_scope: str = "unconstrained_tnic",  # "same_sic2" | "unconstrained_tnic"
    anonymize_names: bool = False,
) -> PointInTimeGraphSnapshot:
    """Construct the OpenTNIC-PIT competitor network strictly from 10-Ks filed <= as_of_date."""
    latest_by_cik: dict[str, tuple[str, str, str, str, tuple[str, ...]]] = {}
    cutoff_iso = as_of_date.isoformat()
    min_iso = (
        (as_of_date - timedelta(days=max_10k_age_days)).isoformat()
        if max_10k_age_days is not None
        else "0000-01-01"
    )
    for row in item1_rows:
        fdate = str(row.get("filing_date") or "")
        txt = row.get("item1_text")
        cik = str(row.get("cik") or "")
        if not (cik and fdate and txt) or fdate > cutoff_iso or fdate < min_iso:
            continue
        if len(txt) < 500:
            continue
        prev = latest_by_cik.get(cik)
        if prev is None or fdate >= prev[0]:
            hist_names: tuple[str, ...] = ()
            raw_hist = row.get("all_historical_names_json")
            if raw_hist and isinstance(raw_hist, str):
                try:
                    hist_names = tuple(str(x) for x in json.loads(raw_hist) if x)
                except json.JSONDecodeError:
                    hist_names = ()
            latest_by_cik[cik] = (
                fdate,
                str(txt),
                str(row.get("entity_name") or ""),
                str(row.get("ticker") or ""),
                hist_names,
            )

    ciks = sorted(latest_by_cik.keys())
    n_firms = len(ciks)
    if n_firms < 2 or (peer_sic_scope != "same_sic2" and n_firms < 3):
        return PointInTimeGraphSnapshot(cutoff_iso, n_firms, 0.0, 0.0, {}, {}, "empty")

    family_roots: list[str] = [_corporate_family_root(latest_by_cik[c][2]) for c in ciks]
    raw_counters: list[Counter[str]] = []
    for c in ciks:
        _, raw_txt, ename, tkr, h_names = latest_by_cik[c]
        clean_txt = (
            anonymize_item1_company_identifiers(raw_txt, ename, tkr, historical_names=h_names)
            if anonymize_names
            else raw_txt
        )
        raw_counters.append(tokenize_item1_product_words(clean_txt, ngram_max=ngram_max))

    doc_freq: Counter[str] = Counter()
    for cnt in raw_counters:
        for term in cnt:
            doc_freq[term] += 1

    eff_min_df = 1 if n_firms < 10 else min_doc_freq
    if n_firms < 20:
        max_df = n_firms
    elif n_firms < 500:
        max_df = max(2, int(max(max_doc_freq_ratio, 0.80) * n_firms))
    else:
        max_df = max(2, int(max_doc_freq_ratio * n_firms))
    kept_terms = sorted(term for term, df in doc_freq.items() if eff_min_df <= df <= max_df)
    term_to_id: dict[str, int] = {t: idx for idx, t in enumerate(kept_terms)}
    idf_by_id: dict[int, float] = {
        term_to_id[t]: math.log((1.0 + n_firms) / (1.0 + doc_freq[t])) + 1.0 for t in kept_terms
    }

    vectors: list[dict[int, float]] = []
    for cnt in raw_counters:
        vec: dict[int, float] = {}
        norm_sq = 0.0
        for term, tf in cnt.items():
            t_id = term_to_id.get(term)
            if t_id is None:
                continue
            val = (1.0 + math.log(tf)) * idf_by_id[t_id]
            vec[t_id] = val
            norm_sq += val * val
        if norm_sq > 0.0:
            inv_norm = 1.0 / math.sqrt(norm_sq)
            for t_id in list(vec.keys()):
                vec[t_id] *= inv_norm
        vectors.append(vec)

    pair_sims: dict[tuple[int, int], float] | None = None
    backend_used = "python_inverted_index"
    if use_scipy_if_available and n_firms >= 25:
        pair_sims = _compute_pair_sims_scipy_sparse(vectors, len(kept_terms))
        if pair_sims is not None:
            backend_used = "scipy_sparse_csr"
    if pair_sims is None:
        pair_sims = _compute_pair_sims_python_inverted(vectors)

    sics = [sic_by_cik.get(c, 0) for c in ciks]
    sic2s = [s // 100 for s in sics]
    target_density = compute_sic3_pair_density(sics)

    if peer_sic_scope == "same_sic2":
        # V2 Primary rule: positive cosine similarity strictly within the same 2-digit SIC group,
        # excluding corporate-family duplicates, breaking ties deterministically by lower CIK!
        tau_sim = 0.0
        adj: list[list[tuple[int, float, float]]] = [[] for _ in range(n_firms)]
        for (i_idx, j_idx), sim in pair_sims.items():
            if sim <= 0.0:
                continue
            if sic2s[i_idx] <= 0 or sic2s[i_idx] != sic2s[j_idx]:
                continue
            if family_roots[i_idx] and family_roots[i_idx] == family_roots[j_idx]:
                continue
            adj[i_idx].append((j_idx, sim, sim))
            adj[j_idx].append((i_idx, sim, sim))
    else:
        total_unordered = n_firms * (n_firms - 1) // 2
        keep_pairs_target = max(1, int(round(target_density * total_unordered)))
        all_scores_desc = sorted(pair_sims.values(), reverse=True)
        if len(all_scores_desc) >= keep_pairs_target:
            tau_sim = all_scores_desc[keep_pairs_target - 1] * 0.9999
        elif all_scores_desc:
            tau_sim = all_scores_desc[-1] * 0.5
        else:
            tau_sim = 0.0

        adj = [[] for _ in range(n_firms)]
        for (i_idx, j_idx), sim in pair_sims.items():
            if sim > tau_sim:
                if family_roots[i_idx] and family_roots[i_idx] == family_roots[j_idx]:
                    continue
                exc = sim - tau_sim
                adj[i_idx].append((j_idx, sim, exc))
                adj[j_idx].append((i_idx, sim, exc))

    peers_by_target: dict[str, tuple[PeerEdge, ...]] = {}
    stats_by_target: dict[str, TargetGraphStats] = {}

    for i_idx, cik_i in enumerate(ciks):
        if peer_sic_scope == "same_sic2":
            # Highest cosine first; break ties by lower CIK!
            all_rivals = sorted(adj[i_idx], key=lambda x: (-round(x[1], 12), ciks[x[0]]))
        else:
            all_rivals = sorted(adj[i_idx], key=lambda x: (x[2], ciks[x[0]]), reverse=True)
        hhi_val = compute_tnic_similarity_hhi([x[1] for x in all_rivals])
        nbrs = all_rivals[:top_k]
        top_k_exc_sum = sum(x[2] for x in nbrs)

        stats_by_target[cik_i] = TargetGraphStats(
            total_rivals=len(all_rivals),
            tnic_hhi=round(hhi_val, 6),
            top_k_excess_sim_sum=round(top_k_exc_sum, 6),
        )

        if not nbrs:
            peers_by_target[cik_i] = ()
            continue
        denom = top_k_exc_sum + weight_shrinkage_c0
        edges = tuple(
            PeerEdge(
                peer_cik=ciks[j_idx],
                raw_cosine=round(sim, 6),
                excess_similarity=round(exc, 6),
                normalized_weight=round(exc / denom, 6),
                rank=rk,
                shared_top_terms=_top_shared_terms(vectors[i_idx], vectors[j_idx], kept_terms, limit=5),
            )
            for rk, (j_idx, sim, exc) in enumerate(nbrs, start=1)
        )
        peers_by_target[cik_i] = edges

    return PointInTimeGraphSnapshot(
        as_of_date=cutoff_iso,
        active_firms=n_firms,
        sic3_pair_density=round(target_density, 6),
        similarity_threshold=round(tau_sim, 6),
        peers_by_target=peers_by_target,
        stats_by_target=stats_by_target,
        backend_used=backend_used,
    )


def export_blind_peer_rivalry_sample(
    snapshot: PointInTimeGraphSnapshot,
    item1_rows: list[dict[str, Any]],
    sic_by_cik: dict[str, int],
    out_csv_path: str | Path,
    sample_size: int = 60,
    seed: int = 42,
) -> Path:
    """Export a stratified, anonymized 60-pair development sample for Pre-Test QC Gate 2."""
    latest_item1: dict[str, dict[str, Any]] = {}
    for r in item1_rows:
        cik = str(r.get("cik") or "")
        fdt = str(r.get("filing_date") or "")
        if cik and fdt <= snapshot.as_of_date and r.get("item1_text"):
            prev = latest_item1.get(cik)
            if prev is None or fdt >= str(prev.get("filing_date") or ""):
                latest_item1[cik] = r

    by_sic2: dict[int, list[tuple[str, PeerEdge]]] = {}
    for t_cik, edges in sorted(snapshot.peers_by_target.items()):
        sic2 = sic_by_cik.get(t_cik, 0) // 100
        for ed in edges:
            by_sic2.setdefault(sic2, []).append((t_cik, ed))

    rng = random.Random(seed)
    for bucket in by_sic2.values():
        rng.shuffle(bucket)

    picked: list[tuple[int, str, PeerEdge]] = []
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
            ex_a = anonymize_item1_company_identifiers(
                str(ra.get("item1_text") or "")[:1400],
                str(ra.get("entity_name") or ""),
                str(ra.get("ticker") or ""),
            )
            ex_b = anonymize_item1_company_identifiers(
                str(rb.get("item1_text") or "")[:1400],
                str(rb.get("entity_name") or ""),
                str(rb.get("ticker") or ""),
            )
            writer.writerow(
                {
                    "blind_pair_id": f"PAIR_{idx:03d}",
                    "as_of_date": snapshot.as_of_date,
                    "sic2_group": s2,
                    "peer_rank": ed.rank,
                    "cosine_similarity": ed.raw_cosine,
                    "shared_top_product_terms": ", ".join(ed.shared_top_terms),
                    "firm_a_anonymized_item1_excerpt": " ".join(ex_a.split()),
                    "firm_b_anonymized_item1_excerpt": " ".join(ex_b.split()),
                    "human_shared_product_or_customer_market_0_1": "",
                    "supporting_passage": "",
                    "reviewer_notes": "",
                }
            )
    return out_p
