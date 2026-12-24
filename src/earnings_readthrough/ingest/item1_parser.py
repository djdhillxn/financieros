"""Form 10-K Item 1 (Business) Section Extractor & Boilerplate Cleaner.

Hardened against empirical SEC Form 10-K layout traps discovered on live `SIC 35-38` filings:
  1. **Zero-Skip ToC Rejection:** Pairs each `Item 1` heading with the *immediate* next
     `Item 1A / 1B / 1C / 1D / 2` heading (no `+200` char skip that previously jumped over
     compact Table-of-Contents entries onto body `Item 1A`), and prefers the post-ToC body
     start whenever two `Item 1` markers precede the same body `Item 1A`.
  2. **SEC Rule 12b-23 Integrated / Cross-Reference Index 10-Ks (e.g., Intel `INTC`):**
     Recovers the body business & products section (`"Introduction to Our Business"` /
     `"Fundamentals of Our Business"` -> `"Consolidated Results of Operations"` / `"Risk Factors"`)
     when `"Item 1. Business"` appears only in a back-of-book `"Form 10-K Cross-Reference Index"`.
  3. **Accounting-Grid, Running-Header & Reg S-K Governance Tail Removal:** Strips multi-row
     numeric accounting grids (without triggering 8-K safe-harbor truncation), removes running
     `"16\\nTable of Contents"` page breaks, and excises trailing `"Information about our
     Executive Officers"` and `"Available Information"` (`www.sec.gov`) subsections.
  4. **Bullet-Preserving Paragraph Chunking:** Retains short bulleted product lists (`<= 10`
     words) and attaches section subheadings instead of discarding them.
"""

from __future__ import annotations

import re

from earnings_readthrough.ex99_parser import _StructuredHTMLParser, parse_html_document

ITEM1_START_RE = re.compile(
    r"(?:^|\n)\s*(?:PART\s+I\b[\.\s]*\n\s*)?ITEM\s+1\b\.?\s*(?:[—–\-:]\s*)?(?:BUSINESS\b[^\n]{0,40}|\n)",
    re.IGNORECASE,
)

ITEM1_END_RE = re.compile(
    r"(?:^|\n)\s*ITEM\s+(?:1A|1B|1C|1D|2)\b"
    r"(?:\s*[\.\:—–\-]|\s+(?:RISK|UNRESOLVED|CYBERSECURITY|INFORMATION|PROPERTIES|NOT\s+APPLICABLE)|\s*(?=\n|$))",
    re.IGNORECASE,
)

COVER_PAGE_SIC_RE = re.compile(
    r"Standard\s+Industrial\s+Classification[^\d\n]{0,120}?\[?\s*(\d{4})\s*\]?",
    re.IGNORECASE,
)

CROSS_REF_INDEX_MARKER_RE = re.compile(
    r"\b(?:Form\s+10-K\s+Cross[- ]Reference\s+Index|10-K\s+Cross[- ]Reference)\b",
    re.IGNORECASE,
)

CROSS_REF_BIZ_START_RE = re.compile(
    r"(?:^|\n)\s*(?:Introduction\s+to\s+Our\s+Business|Fundamentals\s+of\s+Our\s+Business|"
    r"Description\s+of\s+(?:Our\s+)?Business|Business\s+Overview|Our\s+Business)\s*(?=\n|$)",
    re.IGNORECASE,
)

CROSS_REF_BIZ_END_RE = re.compile(
    r"(?:^|\n)\s*(?:Consolidated\s+Results\s+of\s+Operations|Liquidity\s+and\s+Capital\s+Resources|"
    r"Risk\s+Factors(?:\s+and\s+Other\s+Key\s+Information)?\s*\n\s*Risk\s+Factors|"
    r"Risk\s+Factors\s*\n\s*The\s+following)\b",
    re.IGNORECASE,
)

TOC_INTERIOR_MARKER_RE = re.compile(
    r"(?:\bPART\s+II\b|\bITEM\s+[578]\b\.?\s*(?:MARKET|MANAGEMENT|FINANCIAL))",
    re.IGNORECASE,
)

TAIL_NON_PRODUCT_HEADING_RE = re.compile(
    r"^(?:Item\s+1D\.?\s*[—–\-:]?\s*)?"
    r"(?:Information\s+About\s+Our\s+Executive\s+Officers|"
    r"Information\s+Regarding\s+(?:Our\s+)?Executive\s+Officers|"
    r"Executive\s+Officers\s+of\s+the\s+Registrant|"
    r"Executive\s+Officers|"
    r"Available\s+Information|"
    r"Website\s+Access(?:\s+to\s+Company\s+Reports)?|"
    r"Where\s+You\s+Can\s+Find\s+More\s+Information|"
    r"Internet\s+Availability\s+of\s+Information|"
    r"Company\s+Website(?:\s+and\s+Available\s+Information)?)\s*\.?$",
    re.IGNORECASE,
)

PRODUCT_SECTION_HEADING_RE = re.compile(
    r"^(?:Our\s+)?(?:Products?(?:\s+and\s+Services)?|Business\s+Segments?|Operating\s+Segments?|"
    r"Markets?(?:\s+and\s+Customers)?|Competition|Competitive\s+Strengths|Customers|"
    r"Manufacturing(?:\s+and\s+Supply)?|Research\s+and\s+Development|Principal\s+Products)\b",
    re.IGNORECASE,
)

BULLET_LINE_RE = re.compile(r"^(?:[•▪◦‣\-\*\u2022]|\(\d{1,2}\)|\d{1,2}[\.\)])\s*\S")


def parse_10k_html_prose_without_grids(raw_html: str) -> str:
    """Parse Form 10-K HTML while dropping multi-row numeric accounting grids (no safe-harbor truncation)."""
    parser = _StructuredHTMLParser()
    parser.feed(raw_html)
    parser.close()
    grid_free = parser._normalize_chunks(parser._prose_chunks)
    full_txt = parser.get_clean_text()
    # Fallback only if an unusual legacy 10-K nested its entire document inside one giant grid table
    if len(grid_free) < 2500 and len(full_txt) > 5000:
        return full_txt
    return grid_free


def extract_10k_cover_page_sic_from_text(clean_text: str) -> int | None:
    """Extract the 4-digit Standard Industrial Classification (SIC) code from a Form 10-K cover page."""
    head = clean_text[:20000]
    m = COVER_PAGE_SIC_RE.search(head)
    if m:
        return int(m.group(1))
    return None


def extract_10k_cover_page_sic(raw_html: str) -> int | None:
    """Extract 4-digit historical SIC code directly from raw Form 10-K cover-page HTML."""
    if not raw_html:
        return None
    clean_head, _ = parse_html_document(raw_html[:80000])
    return extract_10k_cover_page_sic_from_text(clean_head)


def has_leading_toc_leak(item1_text: str, window_chars: int = 3500) -> bool:
    """Return True if extracted Item 1 begins with an unstripped Table-of-Contents index block."""
    head = (item1_text or "")[:window_chars]
    has_1a_line = bool(
        re.search(r"(?:^|\n)\s*Item\s+1A\b[^\n]{0,65}Risk\s+Factors", head, re.IGNORECASE)
    )
    has_part2_line = bool(
        re.search(r"(?:^|\n)\s*(?:PART\s+II\b|Item\s+[78]\b\.?\s*(?:Management|Financial))", head, re.IGNORECASE)
    )
    return has_1a_line and has_part2_line


def clean_item1_boilerplate_and_headers(raw_item1: str) -> str:
    """Strip running page numbers / 'Table of Contents' headers and trailing executive-bio / website sections."""
    if not raw_item1:
        return ""

    raw_lines = raw_item1.splitlines()
    cleaned_lines: list[str] = []
    # 1. Drop leading residual Table-of-Contents lines if any slipped before body prose
    idx = 0
    n_lines = len(raw_lines)
    while idx < min(n_lines, 45):
        s = raw_lines[idx].strip()
        if re.match(r"^Item\s+(?:1A|1B|1C|2|3|4|5|6|7|7A|8|9)\b", s, re.IGNORECASE):
            idx += 1
            if idx < n_lines and re.fullmatch(r"\d{1,3}", raw_lines[idx].strip()):
                idx += 1
            continue
        break

    # 2. Strip running page numbers and "Table of Contents" links throughout Item 1
    for j in range(idx, n_lines):
        s = raw_lines[j].strip()
        if not s:
            continue
        if re.fullmatch(r"(?:Page\s+)?\d{1,3}", s, re.IGNORECASE):
            continue
        if re.fullmatch(r"Table\s+of\s+Contents", s, re.IGNORECASE):
            continue
        cleaned_lines.append(s)

    if not cleaned_lines:
        return ""

    # 3. Excise trailing Reg S-K Item 401(b) Executive Officer bios & Available Information / SEC website blocks
    total_chars = sum(len(x) + 1 for x in cleaned_lines)
    running_chars = 0
    kept_out: list[str] = []
    skipping_non_product = False

    for line in cleaned_lines:
        running_chars += len(line) + 1
        if len(line) <= 95 and running_chars >= max(800, int(0.30 * total_chars)):
            if TAIL_NON_PRODUCT_HEADING_RE.match(line):
                skipping_non_product = True
                continue
            if skipping_non_product and len(line.split()) <= 8 and PRODUCT_SECTION_HEADING_RE.match(line):
                skipping_non_product = False
        if not skipping_non_product:
            kept_out.append(line)

    result = "\n".join(kept_out).strip()
    return result if len(result) >= 400 else "\n".join(cleaned_lines).strip()


def _extract_cross_reference_10k_business_fallback(
    clean_text: str,
    min_chars: int = 1200,
    max_chars: int = 85000,
) -> str | None:
    """Fallback for SEC Rule 12b-23 Integrated 10-Ks containing a 'Form 10-K Cross-Reference Index' (e.g. INTC)."""
    if not CROSS_REF_INDEX_MARKER_RE.search(clean_text):
        return None

    start_candidates: list[int] = []
    for m in CROSS_REF_BIZ_START_RE.finditer(clean_text):
        pos = m.start()
        # Reject hits sitting inside the opening Table of Contents (where >=3 bare page-number lines follow)
        lookahead = clean_text[m.end() : m.end() + 650]
        short_num_lines = sum(
            1 for ln in lookahead.splitlines()[:18] if re.fullmatch(r"\d{1,3}", ln.strip())
        )
        if short_num_lines >= 3:
            continue
        start_candidates.append(pos)

    if not start_candidates:
        return None

    s_idx = start_candidates[0]
    end_matches = [m.start() for m in CROSS_REF_BIZ_END_RE.finditer(clean_text) if m.start() > s_idx + min_chars]
    if not end_matches:
        return None
    e_idx = end_matches[0]
    if e_idx - s_idx < min_chars:
        return None
    raw_span = clean_text[s_idx : min(e_idx, s_idx + max_chars)].strip()
    cleaned = clean_item1_boilerplate_and_headers(raw_span)
    return cleaned[:max_chars].strip() if len(cleaned) >= min_chars else None


def extract_10k_item1_with_meta_from_text(
    clean_text: str,
    min_chars: int = 1200,
    max_chars: int = 85000,
) -> tuple[str | None, str]:
    """Extract body Item 1 (Business) prose and return `(cleaned_item1_text, extraction_method)`."""
    start_matches = list(ITEM1_START_RE.finditer(clean_text))
    ends = [m.start() for m in ITEM1_END_RE.finditer(clean_text)]

    if start_matches and ends:
        starts_by_end: dict[int, list[int]] = {}
        for m_s in start_matches:
            s_idx = m_s.start()
            s_end = m_s.end()
            # Pair immediately with the first Item 1A/1B/1C/1D/2 marker after the Item 1 header (no +200 ToC skip!)
            next_e = next((e_idx for e_idx in ends if e_idx >= s_end), None)
            if next_e is None:
                continue
            span_len = next_e - s_idx
            if min_chars <= span_len <= 450_000:
                starts_by_end.setdefault(next_e, []).append(s_idx)

        best_pair: tuple[int, int] | None = None
        best_len = 0
        for e_idx, s_list in starts_by_end.items():
            s_list.sort()
            chosen_s = s_list[0]
            # If an earlier match wrapped the Table of Contents (PART II / Item 7 / Item 8) before body Item 1,
            # advance strictly to the post-ToC body Item 1 start!
            for later_s in s_list[1:]:
                if e_idx - later_s >= min_chars and TOC_INTERIOR_MARKER_RE.search(clean_text[chosen_s:later_s]):
                    chosen_s = later_s
            eff_len = e_idx - chosen_s
            if eff_len > best_len:
                best_len = eff_len
                best_pair = (chosen_s, e_idx)

        if best_pair is not None:
            s_best, e_best = best_pair
            # Clean running headers/exec tails BEFORE applying max_chars so boilerplate doesn't crowd out prose
            raw_section = clean_text[s_best : min(e_best, s_best + max_chars + 35000)].strip()
            cleaned = clean_item1_boilerplate_and_headers(raw_section)
            if len(cleaned) >= min(min_chars, 600):
                return cleaned[:max_chars].strip(), "standard_item1"

    xref_span = _extract_cross_reference_10k_business_fallback(
        clean_text, min_chars=min_chars, max_chars=max_chars
    )
    if xref_span is not None:
        return xref_span, "cross_reference_index_fallback"

    return None, "none"


def extract_10k_item1_from_text(clean_text: str, min_chars: int = 1200, max_chars: int = 85000) -> str | None:
    """Extract the body Item 1 (Business) text from already-cleaned 10-K plain text."""
    txt, _ = extract_10k_item1_with_meta_from_text(clean_text, min_chars=min_chars, max_chars=max_chars)
    return txt


def extract_10k_item1_with_meta_from_html(
    raw_html: str,
    min_chars: int = 1200,
    max_chars: int = 85000,
) -> tuple[str | None, str]:
    """Parse 10-K HTML (dropping multi-row numeric accounting grids) and extract Item 1 + method tag."""
    if not raw_html:
        return None, "none"
    grid_free_text = parse_10k_html_prose_without_grids(raw_html)
    txt, method = extract_10k_item1_with_meta_from_text(grid_free_text, min_chars=min_chars, max_chars=max_chars)
    if txt is not None:
        return txt, method
    full_text, _ = parse_html_document(raw_html)
    return extract_10k_item1_with_meta_from_text(full_text, min_chars=min_chars, max_chars=max_chars)


def extract_10k_item1_from_html(raw_html: str, min_chars: int = 1200, max_chars: int = 85000) -> str | None:
    """Parse 10-K HTML and extract clean Item 1 (Business) prose."""
    txt, _ = extract_10k_item1_with_meta_from_html(raw_html, min_chars=min_chars, max_chars=max_chars)
    return txt


def split_item1_into_paragraphs(item1_text: str, min_words: int = 25, max_paragraphs: int = 64) -> list[str]:
    """Chunk Item 1 Business text into substantive paragraphs while preserving bulleted product lists."""
    cleaned_text = clean_item1_boilerplate_and_headers(item1_text)
    source_text = cleaned_text if cleaned_text else item1_text
    paragraphs: list[str] = []
    buffer: list[str] = []

    for line in source_text.splitlines():
        s = line.strip()
        if not s:
            continue
        words = s.split()
        is_bullet = bool(BULLET_LINE_RE.match(s))
        is_heading = (
            not is_bullet
            and len(words) <= 9
            and not s.endswith((".", "!", "?", ";"))
            and not (s[0].islower())
        )
        if is_heading:
            if buffer:
                joined = " ".join(buffer)
                if len(joined.split()) >= min_words:
                    paragraphs.append(joined)
                    buffer = []
                    if len(paragraphs) >= max_paragraphs:
                        break
            heading_lbl = s.rstrip(":")
            buffer.append(f"{heading_lbl}:")
            continue

        buffer.append(s)
        if len(" ".join(buffer).split()) >= 140:
            paragraphs.append(" ".join(buffer))
            buffer = []
            if len(paragraphs) >= max_paragraphs:
                break

    if buffer and len(paragraphs) < max_paragraphs:
        joined = " ".join(buffer)
        if len(joined.split()) >= min_words:
            paragraphs.append(joined)
        elif paragraphs and len(joined.split()) >= 6:
            # Attach trailing short product bullet list onto final paragraph rather than dropping it
            paragraphs[-1] = f"{paragraphs[-1]} {joined}"

    return paragraphs[:max_paragraphs]
