"""Which companies sell similar products, from the words in their latest 10-K.

The method follows Hoberg and Phillips (2010, 2016). A network for a date uses only 10-Ks filed by then, no
older than the age limit, from companies still listed, with one entry per corporate family. Company names,
stop words, legal boilerplate and places are removed. Single words and word pairs are then weighted by TF-IDF
within that date's companies only.

  same_sic2           the closest matches in the same two-digit industry (five in the first-peer study)
  unconstrained_tnic  any industry, with a cut-off that links as many pairs as three-digit codes would

Ties go to the lower CIK.
"""

from collections import Counter
from dataclasses import dataclass, field
from datetime import date, timedelta
import json
import math
import re
import statistics

from earnings_readthrough.masking import (
    EMAIL_RE, PROTECTED_PHRASES, URL_RE, _strip_legal_suffixes, build_universe_gazetteer,
    extract_self_aliases_and_patterns,
)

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
        "registrants", "item", "part", "form", "sec", "commission", "exchange", "act", "securities",
        "annual", "report", "reports", "quarterly", "fiscal", "year", "years", "quarter", "quarters",
        "month", "months", "ended", "ending", "period", "periods", "million", "millions", "billion",
        "billions", "thousand", "thousands", "dollar", "dollars", "percent", "percentage", "table",
        "note", "notes", "consolidated", "financial", "statements", "operations", "operating",
        "business", "results", "management", "board", "directors", "director", "stock", "shares",
        "common", "preferred", "january", "february", "march", "april", "june", "july", "august",
        "september", "october", "november", "december", "contents", "index", "page", "see", "refer",
        "herein", "thereof", "proxy", "proxies", "amendment", "amendments", "incorporation",
        "incorporated", "bylaws", "headquarters", "principal",
        # Reg S-K Item 401(b) executive officer / governance / website / HR boilerplate
        "president", "vice", "senior", "chief", "officer", "officers", "executive", "executives",
        "chairman", "chair", "chairperson", "committee", "committees", "audit", "compensation",
        "nominating", "governance", "charter", "charters", "stockholder", "stockholders",
        "shareholder", "shareholders", "website", "websites", "internet", "electronically", "http",
        "https", "www", "gov", "com", "employees", "employee", "headcount", "workforce", "talent",
        "diversity", "inclusion", "equity", "code", "ethics",
        # Generic SEC risk/legal boilerplate tokens ("material adverse effect", etc.)
        "adverse", "adversely", "effect", "effects", "affect", "affected", "risk", "risks",
        "uncertainties", "regulations", "regulatory", "compliance", "laws", "legal", "litigation",
        "tax", "taxes", "accounting",
        # Geographic terms (excluded per Hoberg & Phillips Note 2)
        "united", "states", "america", "american", "north", "south", "east", "west", "central",
        "international", "global", "foreign", "domestic", "california", "texas", "york", "florida",
        "illinois", "massachusetts", "washington", "georgia", "ohio", "pennsylvania", "michigan",
        "delaware", "virginia", "new", "city", "state", "county", "europe", "asia", "china",
        "canada", "mexico", "japan", "germany", "kingdom", "london",
    }
)

GENERIC_CORPORATE_FIRST_TOKENS = frozenset(
    {
        "american", "general", "united", "national", "international", "applied", "advanced",
        "western", "eastern", "northern", "southern", "pacific", "atlantic", "standard",
        "universal", "precision", "global", "first", "us", "usa", "texas", "california",
        "continental", "industrial", "electronic", "electronics", "medical", "scientific",
        "digital", "integrated", "micro", "power", "clean", "green", "smart", "new",
        "north", "south", "east", "west", "central", "allied", "consolidated", "premier",
        "summit", "apex", "pioneer", "liberty", "heritage",
    }
)


@dataclass(frozen=True)
class PeerEdge:
    peer_cik: str
    raw_cosine: float
    excess_similarity: float
    normalized_weight: float
    rank: int = 1
    shared_top_terms: tuple = ()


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
    peers_by_target: dict
    stats_by_target: dict = field(default_factory=dict)
    backend_used: str = "python_inverted_index"


def anonymize_item1_company_identifiers(
    text, entity_name="", ticker="", historical_names=(), peer_gazetteer=None
):
    """Strip the registrant's own current/historical brands, tickers, URLs/emails, and peer names from Item 1."""
    if not text:
        return text
    if not (entity_name or ticker or historical_names or peer_gazetteer is not None):
        return text

    out = EMAIL_RE.sub(" ", text)
    out = URL_RE.sub(" ", out)

    # Shield standard geographic/macro phrases ('United States', 'North America', etc.) before self-root stripping
    placeholders = []
    for idx, phrase in enumerate(PROTECTED_PHRASES):
        if re.search(rf"\b{re.escape(phrase)}\b", out, re.IGNORECASE):
            ph = f"__GEO_KEEP_{idx}__"
            out = re.sub(rf"\b{re.escape(phrase)}\b", ph, out, flags=re.IGNORECASE)
            placeholders.append((ph, phrase))

    names_to_strip = [n for n in (entity_name, *historical_names) if n]
    if not names_to_strip and ticker:
        names_to_strip = [""]
    seen_names = set()
    for idx, nm in enumerate(names_to_strip):
        key = nm.strip().lower()
        if idx > 0 and key in seen_names:
            continue
        seen_names.add(key)
        pats, _ = extract_self_aliases_and_patterns(
            entity_name=nm,
            ticker=ticker if idx == 0 else "",
            header_sample=text[:2000] if idx == 0 else "",
            include_ambiguous_self_root=True,
        )
        for pat in pats:
            out = pat.sub(" ", out)

    if peer_gazetteer is not None and peer_gazetteer.pattern is not None:
        out = peer_gazetteer.pattern.sub(" ", out)

    for ph, phrase in placeholders:
        out = out.replace(ph, phrase)

    return out


def tokenize_item1_product_words(text, ngram_max=1):
    """Extract filtered product unigrams and optional within-clause bigrams (`ngram_max = 2`)."""
    counts = Counter()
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
        clause_toks = []
        for m in TOKEN_RE.finditer(clause):
            tok = m.group(0).strip("-")
            if len(tok) >= 3 and tok not in STOPWORDS_AND_SEC_BOILERPLATE:
                counts[tok] += 1
                clause_toks.append(tok)
        if len(clause_toks) >= 2:
            for k in range(len(clause_toks) - 1):
                counts[f"{clause_toks[k]}_{clause_toks[k + 1]}"] += 1
    return counts


def compute_sic3_pair_density(sics):
    """Fraction of unordered firm pairs sharing the same 3-digit SIC code."""
    n = len(sics)
    if n < 2:
        return 0.0205
    buckets = Counter(s // 10 for s in sics if s > 0)
    same_pairs = sum(c * (c - 1) // 2 for c in buckets.values())
    total_pairs = n * (n - 1) // 2
    density = same_pairs / total_pairs if total_pairs > 0 else 0.0205
    return min(max(density, 0.01), 0.25)


def extract_active_10k_fingerprint(
    item1_rows, as_of_date, max_10k_age_days=None, *, eligible_ciks=None, excluded_ciks=None
):
    """Return sorted `(cik, latest_filing_date)` fingerprint of active eligible 10-Ks as of `as_of_date`."""
    latest_fdate = {}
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
        if eligible_ciks is not None and cik not in eligible_ciks:
            continue
        if excluded_ciks is not None and cik in excluded_ciks:
            continue
        prev = latest_fdate.get(cik)
        if prev is None or fdate >= prev:
            latest_fdate[cik] = fdate
    return tuple(sorted(latest_fdate.items()))


def _compute_pair_sims_python_inverted(vectors):
    """Exact pure-Python sparse inverted-index upper-triangle cosine similarities."""
    inverted = {}
    for doc_idx, vec in enumerate(vectors):
        for term_id, weight in vec.items():
            inverted.setdefault(term_id, []).append((doc_idx, weight))

    pair_sims = {}
    for postings in inverted.values():
        m = len(postings)
        for a in range(m):
            i_idx, w_i = postings[a]
            for b in range(a + 1, m):
                j_idx, w_j = postings[b]
                key = (i_idx, j_idx) if i_idx < j_idx else (j_idx, i_idx)
                pair_sims[key] = pair_sims.get(key, 0.0) + w_i * w_j
    return pair_sims


def _compute_pair_sims_scipy_sparse(vectors, n_vocab):
    """Fast C++/BLAS `scipy.sparse.csr_matrix` `X @ X.T` cosine similarities when SciPy is installed."""
    try:
        import numpy as np
        from scipy.sparse import csr_matrix, triu
    except ImportError:
        return None

    n_firms = len(vectors)
    if n_vocab == 0:
        return {}

    data = []
    indices = []
    indptr = [0]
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


def compute_tnic_similarity_hhi(above_threshold_cosines):
    """Similarity-weighted Hoberg-Phillips TNIC Herfindahl concentration proxy in `(0, 1]`."""
    if not above_threshold_cosines:
        return 1.0
    members = [1.0, *(c for c in above_threshold_cosines if c > 0.0)]
    total = sum(members)
    if total <= 0.0:
        return 1.0
    return sum((m / total) ** 2 for m in members)


def _corporate_family_tokens(entity_name):
    if not entity_name:
        return ()
    raw_toks = _strip_legal_suffixes(entity_name).lower().split()
    cleaned = [re.sub(r"[^a-z0-9]", "", t) for t in raw_toks]
    return tuple(t for t in cleaned if t)


def _corporate_family_root(entity_name):
    toks = _corporate_family_tokens(entity_name)
    if not toks:
        return ""
    if toks[0] in GENERIC_CORPORATE_FIRST_TOKENS:
        return " ".join(toks[:2]) if len(toks) >= 2 else ""
    return toks[0]


def _are_same_corporate_family(cik_i, toks_i, cik_j, toks_j, family_ciks_by_cik=None):
    """Detect parent/subsidiary/financing-arm CIK pairs without colliding generic adjectives ('Applied')."""
    if cik_i == cik_j:
        return True
    if family_ciks_by_cik is not None:
        if cik_j in family_ciks_by_cik.get(cik_i, ()) or cik_i in family_ciks_by_cik.get(cik_j, ()):
            return True
    if not toks_i or not toks_j:
        return False
    if len(toks_i) >= 2 and len(toks_j) >= 2 and toks_i[:2] == toks_j[:2]:
        return True
    if toks_i[0] == toks_j[0] and len(toks_i[0]) >= 4 and toks_i[0] not in GENERIC_CORPORATE_FIRST_TOKENS:
        return True
    return False


def _top_shared_terms(vec_i, vec_j, id_to_term, limit=5):
    if len(vec_i) > len(vec_j):
        vec_i, vec_j = vec_j, vec_i
    contribs = []
    for t_id, w_i in vec_i.items():
        w_j = vec_j.get(t_id)
        if w_j is not None:
            contribs.append((w_i * w_j, id_to_term[t_id]))
    contribs.sort(key=lambda x: (-x[0], x[1]))
    return tuple(t for _, t in contribs[:limit])


def _count_shared_terms(vec_i, vec_j):
    if len(vec_i) > len(vec_j):
        vec_i, vec_j = vec_j, vec_i
    return sum(1 for t_id in vec_i if t_id in vec_j)


def build_pit_competitor_graph(
    item1_rows,
    sic_by_cik,
    as_of_date,
    top_k=5,
    min_doc_freq=2,
    max_doc_freq_ratio=0.50,
    weight_shrinkage_c0=0.05,
    use_scipy_if_available=True,
    *,
    max_10k_age_days=None,
    ngram_max=1,
    peer_sic_scope="unconstrained_tnic",  # "same_sic2" | "unconstrained_tnic"
    anonymize_names=False,
    eligible_ciks=None,
    excluded_ciks=None,
    family_ciks_by_cik=None,
    min_raw_cosine=0.0,
    min_shared_terms=0,
):
    """Construct the OpenTNIC-PIT competitor network strictly from eligible 10-Ks filed <= as_of_date."""
    # Tuple: (fdate, item1_text, entity_name, ticker, hist_names, row_sic_hint)
    latest_by_cik = {}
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
        if eligible_ciks is not None and cik not in eligible_ciks:
            continue
        if excluded_ciks is not None and cik in excluded_ciks:
            continue
        prev = latest_by_cik.get(cik)
        if prev is None or fdate >= prev[0]:
            hist_names = ()
            raw_hist = row.get("all_historical_names_json")
            if raw_hist and isinstance(raw_hist, str):
                try:
                    hist_names = tuple(str(x) for x in json.loads(raw_hist) if x)
                except json.JSONDecodeError:
                    hist_names = ()
            raw_sic_hint = row.get("cover_page_sic") or row.get("sic") or 0
            try:
                sic_hint = int(raw_sic_hint) if raw_sic_hint else 0
            except (TypeError, ValueError):
                sic_hint = 0
            latest_by_cik[cik] = (
                fdate,
                str(txt),
                str(row.get("entity_name") or ""),
                str(row.get("ticker") or ""),
                hist_names,
                sic_hint,
            )

    ciks = sorted(latest_by_cik.keys())
    n_firms = len(ciks)
    if n_firms < 2 or (peer_sic_scope != "same_sic2" and n_firms < 3):
        return PointInTimeGraphSnapshot(cutoff_iso, n_firms, 0.0, 0.0, {}, {}, "empty")

    pit_gazetteer = None
    if anonymize_names:
        gaz_entities = []
        for c in ciks:
            _, _, ename, tkr, h_names, _ = latest_by_cik[c]
            if ename or tkr:
                gaz_entities.append((ename, tkr))
            for hn in h_names:
                if hn:
                    gaz_entities.append((hn, ""))
        pit_gazetteer = build_universe_gazetteer(gaz_entities)

    family_toks = [_corporate_family_tokens(latest_by_cik[c][2]) for c in ciks]
    raw_counters = []
    for c in ciks:
        _, raw_txt, ename, tkr, h_names, _ = latest_by_cik[c]
        clean_txt = (
            anonymize_item1_company_identifiers(
                raw_txt,
                ename,
                tkr,
                historical_names=h_names,
                peer_gazetteer=pit_gazetteer,
            )
            if anonymize_names
            else raw_txt
        )
        raw_counters.append(tokenize_item1_product_words(clean_txt, ngram_max=ngram_max))

    doc_freq = Counter()
    for cnt in raw_counters:
        for term in cnt:
            doc_freq[term] += 1

    eff_min_df = 1 if n_firms < 10 else min_doc_freq
    if n_firms < 20:
        max_df = n_firms
    else:
        max_df = max(2, int(math.ceil(max_doc_freq_ratio * n_firms)))
    kept_terms = sorted(term for term, df in doc_freq.items() if eff_min_df <= df <= max_df)
    if not kept_terms and doc_freq:
        kept_terms = sorted(term for term, df in doc_freq.items() if df >= eff_min_df)

    term_to_id = {t: idx for idx, t in enumerate(kept_terms)}
    idf_by_id = {term_to_id[t]: math.log((1.0 + n_firms) / (1.0 + doc_freq[t])) + 1.0 for t in kept_terms}

    vectors = []
    for cnt in raw_counters:
        vec = {}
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

    pair_sims = None
    backend_used = "python_inverted_index"
    if use_scipy_if_available and n_firms >= 25:
        pair_sims = _compute_pair_sims_scipy_sparse(vectors, len(kept_terms))
        if pair_sims is not None:
            backend_used = "scipy_sparse_csr"
    if pair_sims is None:
        pair_sims = _compute_pair_sims_python_inverted(vectors)

    sics = [sic_by_cik.get(c, 0) or latest_by_cik[c][5] for c in ciks]
    sic2s = [s // 100 for s in sics]
    target_density = compute_sic3_pair_density(sics)
    eff_floor = max(0.0, float(min_raw_cosine))

    if peer_sic_scope == "same_sic2":
        # V2 Primary rule: cosine > eff_floor strictly within the same 2-digit SIC group,
        # excluding corporate-family duplicates, breaking ties deterministically by lower CIK!
        tau_sim = eff_floor
        adj = [[] for _ in range(n_firms)]
        for (i_idx, j_idx), sim in pair_sims.items():
            if sim <= eff_floor:
                continue
            if sic2s[i_idx] <= 0 or sic2s[i_idx] != sic2s[j_idx]:
                continue
            if _are_same_corporate_family(
                ciks[i_idx], family_toks[i_idx], ciks[j_idx], family_toks[j_idx], family_ciks_by_cik
            ):
                continue
            if min_shared_terms > 0 and _count_shared_terms(vectors[i_idx], vectors[j_idx]) < min_shared_terms:
                continue
            exc = sim - eff_floor if eff_floor > 0.0 else sim
            adj[i_idx].append((j_idx, sim, exc))
            adj[j_idx].append((i_idx, sim, exc))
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
        tau_sim = max(tau_sim, eff_floor)

        adj = [[] for _ in range(n_firms)]
        for (i_idx, j_idx), sim in pair_sims.items():
            if sim > tau_sim:
                if _are_same_corporate_family(
                    ciks[i_idx], family_toks[i_idx], ciks[j_idx], family_toks[j_idx], family_ciks_by_cik
                ):
                    continue
                if min_shared_terms > 0 and _count_shared_terms(vectors[i_idx], vectors[j_idx]) < min_shared_terms:
                    continue
                exc = sim - tau_sim
                adj[i_idx].append((j_idx, sim, exc))
                adj[j_idx].append((i_idx, sim, exc))

    peers_by_target = {}
    stats_by_target = {}

    for i_idx, cik_i in enumerate(ciks):
        if peer_sic_scope == "same_sic2":
            all_rivals = sorted(adj[i_idx], key=lambda x: (-round(x[1], 12), ciks[x[0]]))
        else:
            # Always break ties deterministically by lower CIK across all modes (Proposal Page 4)
            all_rivals = sorted(adj[i_idx], key=lambda x: (-round(x[2], 12), ciks[x[0]]))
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


def apply_single_step_peer_tightening(
    item1_rows,
    sic_by_cik,
    as_of_date,
    initial_gate2_score,
    *,
    tightened_min_raw_cosine=0.08,
    tightened_min_shared_terms=2,
    top_k=5,
    max_10k_age_days=548,
    ngram_max=2,
    peer_sic_scope="same_sic2",
    anonymize_names=True,
    eligible_ciks=None,
    excluded_ciks=None,
    family_ciks_by_cik=None,
):
    """Enforce Proposal Page 9's pre-committed single-step development peer tightening rule (< 2022 only)."""
    if as_of_date >= date(2022, 1, 1):
        raise ValueError("Gate-2 peer tightening MUST be evaluated strictly on pre-2022 development data.")

    if bool(initial_gate2_score.get("passed", False)):
        snap = build_pit_competitor_graph(
            item1_rows=item1_rows,
            sic_by_cik=sic_by_cik,
            as_of_date=as_of_date,
            top_k=top_k,
            max_10k_age_days=max_10k_age_days,
            ngram_max=ngram_max,
            peer_sic_scope=peer_sic_scope,
            anonymize_names=anonymize_names,
            eligible_ciks=eligible_ciks,
            excluded_ciks=excluded_ciks,
            family_ciks_by_cik=family_ciks_by_cik,
            min_raw_cosine=0.0,
            min_shared_terms=0,
        )
        return snap, {
            "tightening_applied": False,
            "tightening_steps_used": 0,
            "max_allowed_tightening_steps": 1,
            "locked_min_raw_cosine": 0.0,
            "locked_min_shared_terms": 0,
            "initial_valid_fraction": initial_gate2_score.get("valid_fraction", 0.0),
        }

    tightened_snap = build_pit_competitor_graph(
        item1_rows=item1_rows,
        sic_by_cik=sic_by_cik,
        as_of_date=as_of_date,
        top_k=top_k,
        max_10k_age_days=max_10k_age_days,
        ngram_max=ngram_max,
        peer_sic_scope=peer_sic_scope,
        anonymize_names=anonymize_names,
        eligible_ciks=eligible_ciks,
        excluded_ciks=excluded_ciks,
        family_ciks_by_cik=family_ciks_by_cik,
        min_raw_cosine=tightened_min_raw_cosine,
        min_shared_terms=tightened_min_shared_terms,
    )
    return tightened_snap, {
        "tightening_applied": True,
        "tightening_steps_used": 1,
        "max_allowed_tightening_steps": 1,
        "locked_min_raw_cosine": tightened_min_raw_cosine,
        "locked_min_shared_terms": tightened_min_shared_terms,
        "initial_valid_fraction": initial_gate2_score.get("valid_fraction", 0.0),
    }


def compute_external_tnic_overlap_diagnostic(snapshot, external_tnic_edges, id_to_cik=None, top_k=5):
    """Compare an OpenTNIC-PIT snapshot (<= 2023) against published Hoberg-Phillips TNIC links (Proposal Page 3)."""
    active_ciks = set(snapshot.peers_by_target.keys())
    ext_by_target = {}

    def _resolve_cik(raw_id):
        s = str(raw_id or "").strip()
        if not s:
            return ""
        if id_to_cik is not None and s in id_to_cik:
            return str(id_to_cik[s])
        if s.isdigit() and len(s) <= 10:
            z = s.zfill(10)
            if z in active_ciks:
                return z
        return s

    for row in external_tnic_edges:
        c1 = _resolve_cik(row.get("cik1") or row.get("gvkey1") or row.get("firm1"))
        c2 = _resolve_cik(row.get("cik2") or row.get("gvkey2") or row.get("firm2"))
        if not c1 or not c2 or c1 == c2:
            continue
        if c1 not in active_ciks or c2 not in active_ciks:
            continue
        try:
            sc = float(row.get("score") if row.get("score") is not None else row.get("similarity", 0.0))
        except (TypeError, ValueError):
            sc = 0.0
        if sc <= 0.0:
            continue
        ext_by_target.setdefault(c1, []).append((sc, c2))
        ext_by_target.setdefault(c2, []).append((sc, c1))

    recalls = []
    jaccards = []
    rank1_matches = 0
    compared = 0
    paired_scores = []

    for cik_i, raw_ext in sorted(ext_by_target.items()):
        dedup_ext = {}
        for sc, cj in raw_ext:
            if cj not in dedup_ext or sc > dedup_ext[cj]:
                dedup_ext[cj] = sc
        ranked_ext = sorted(dedup_ext.items(), key=lambda x: (-round(x[1], 12), x[0]))[:top_k]
        if not ranked_ext:
            continue
        our_edges = snapshot.peers_by_target.get(cik_i, ())[:top_k]
        if not our_edges:
            continue
        compared += 1
        ext_set = {cj for cj, _ in ranked_ext}
        our_set = {e.peer_cik for e in our_edges}
        inter = ext_set & our_set
        union = ext_set | our_set
        recalls.append(len(inter) / len(ext_set))
        jaccards.append(len(inter) / len(union) if union else 0.0)
        if our_edges[0].peer_cik == ranked_ext[0][0]:
            rank1_matches += 1
        for e in our_edges:
            if e.peer_cik in dedup_ext:
                paired_scores.append((e.raw_cosine, dedup_ext[e.peer_cik]))

    corr = 0.0
    if len(paired_scores) >= 3:
        xs = [a for a, _ in paired_scores]
        ys = [b for _, b in paired_scores]
        mx = statistics.mean(xs)
        my = statistics.mean(ys)
        num = sum((a - mx) * (b - my) for a, b in zip(xs, ys))
        den = math.sqrt(sum((a - mx) ** 2 for a in xs) * sum((b - my) ** 2 for b in ys))
        if den > 1e-12:
            corr = num / den

    return {
        "as_of_date": snapshot.as_of_date,
        "targets_compared": compared,
        "mean_top_k_recall": round(statistics.mean(recalls), 4) if recalls else 0.0,
        "mean_jaccard_overlap": round(statistics.mean(jaccards), 4) if jaccards else 0.0,
        "rank1_agreement_rate": round(rank1_matches / compared, 4) if compared > 0 else 0.0,
        "shared_edge_cosine_correlation": round(corr, 4),
    }
