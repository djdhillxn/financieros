"""Form 10-K Item 1 (Business) Section Extractor.

Avoids the classic Table-of-Contents trap (where 'Item 1. Business' and 'Item 1A. Risk Factors'
appear two lines apart near page 2) by scoring all candidate Item 1 -> Item 1A/1B/2 intervals
and selecting the longest substantive body section.
"""

from __future__ import annotations

import re

from earnings_readthrough.ex99_parser import parse_html_document

ITEM1_START_RE = re.compile(
    r"(?:^|\n)\s*(?:PART\s+I\s*\n\s*)?ITEM\s+1\.?\s*(?:[—–\-:]\s*)?(?:BUSINESS\b|\n)",
    re.IGNORECASE,
)

ITEM1_END_RE = re.compile(
    r"(?:^|\n)\s*ITEM\s+(?:1A|1B|2)\.?\s*(?:[—–\-:]\s*)?(?:RISK\s+FACTORS|UNRESOLVED\s+STAFF|PROPERTIES|\n)",
    re.IGNORECASE,
)

COVER_PAGE_SIC_RE = re.compile(
    r"Standard\s+Industrial\s+Classification[^\d\n]{0,120}?\[?\s*(\d{4})\s*\]?",
    re.IGNORECASE,
)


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


def extract_10k_item1_from_text(clean_text: str, min_chars: int = 1200, max_chars: int = 85000) -> str | None:
    """Extract the body Item 1 (Business) text from already-cleaned 10-K plain text."""
    starts = [m.start() for m in ITEM1_START_RE.finditer(clean_text)]
    if not starts:
        return None
    ends = [m.start() for m in ITEM1_END_RE.finditer(clean_text)]
    if not ends:
        return None

    best_span: str | None = None
    best_len = 0

    for s_idx in starts:
        # Find the first Item 1A / 1B / 2 marker occurring strictly after s_idx + 200 chars
        valid_ends = [e_idx for e_idx in ends if e_idx > s_idx + 200]
        if not valid_ends:
            continue
        e_idx = valid_ends[0]
        span_len = e_idx - s_idx
        # Skip short Table-of-Contents entries (< min_chars) and cross-reference glitches (> 350k chars)
        if span_len < min_chars or span_len > 350_000:
            continue
        if span_len > best_len:
            best_len = span_len
            best_span = clean_text[s_idx : min(e_idx, s_idx + max_chars)].strip()

    return best_span


def extract_10k_item1_from_html(raw_html: str, min_chars: int = 1200, max_chars: int = 85000) -> str | None:
    """Parse 10-K HTML and extract clean Item 1 (Business) prose."""
    clean_text, _ = parse_html_document(raw_html)
    return extract_10k_item1_from_text(clean_text, min_chars=min_chars, max_chars=max_chars)


def split_item1_into_paragraphs(item1_text: str, min_words: int = 25, max_paragraphs: int = 64) -> list[str]:
    """Chunk Item 1 Business text into substantive paragraphs for segment-level routing (M6)."""
    paragraphs: list[str] = []
    buffer: list[str] = []

    for line in item1_text.splitlines():
        s = line.strip()
        if not s:
            continue
        words = s.split()
        # Treat short Title-Case lines as headings and flush accumulated paragraph
        if len(words) <= 10 and not s.endswith("."):
            if buffer:
                joined = " ".join(buffer)
                if len(joined.split()) >= min_words:
                    paragraphs.append(joined)
                buffer = []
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

    return paragraphs[:max_paragraphs]
