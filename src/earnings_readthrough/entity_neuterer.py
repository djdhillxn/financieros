"""Deterministic Entity, Peer, Executive, City, Date, and Numeric Neutering.

Implements de-identification safeguards following Engelberg, He, Lv, Manela et al. (2026)
so neither the frozen teacher LLM nor ChronoBERT can identify the announcing firm or
memorize historical firm-quarter outcomes from corporate brand names, tickers, URLs,
dateline cities, or executive quotes.

Key engineering safeguards tested against live SEC EDGAR filings:
  1. Strips SEC legal suffixes with or without punctuation (`INC`, `CORP`, `CO`, `HOLDINGS`,
     `GROUP`, `PLC`, `LTD`, `LLC`, etc.) and industry tail descriptors (`AIR LINES`,
     `AIRLINES`, `LABORATORIES`, `MEXICAN GRILL`, `BRANDS`, etc.) to extract colloquial
     brand names (`Delta`, `Chipotle`, `Abbott`, `Stryker`, `HubSpot`, `Microsoft`).
  2. Protects geographic and generic English single-word roots (`Texas`, `Boston`,
     `Advanced`, `Western`, `General`, `United States`, `North American`) so ordinary
     prose is never corrupted.
  3. Matches stock tickers case-sensitively (and restricts common English-word tickers
     like `ON`, `NOW`, `ALL`, `CAT`, `LOW`, `NET` to exchange contexts `(Nasdaq: ON)`).
  4. Handles SEC apostrophe-stripped names (`MCDONALDS CORP` -> `McDonald's` / `McDonald’s`)
     and discovers header nicknames (`Texas Instruments Incorporated (TI)`, `onsemi (Nasdaq: ON)`).
  5. Masks corporate emails/URLs (`[EMAIL]`, `[URL]`), opening wire datelines (`[CITY]`),
     quoted C-suite executives (`[EXEC]`), and universe peer mentions (`[OTHER_FIRM]`).
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Iterable

MONTH_NAMES_RE = (
    r"(?:January|February|March|April|May|June|July|August|September|October|November|December|"
    r"Jan\.?|Feb\.?|Mar\.?|Apr\.?|Jun\.?|Jul\.?|Aug\.?|Sept\.?|Sep\.?|Oct\.?|Nov\.?|Dec\.?)"
)

DATE_MDY_RE = re.compile(
    rf"\b({MONTH_NAMES_RE})\s+([0-3]?\d)\s*,\s*(20[12]\d)\b",
    re.IGNORECASE,
)
NUMERIC_SLASH_DATE_RE = re.compile(r"\b(?:0?[1-9]|1[0-2])/(?:0?[1-9]|[12]\d|3[01])/20[12]\d\b")

EMAIL_RE = re.compile(r"\b[\w\.\-+]+@[\w\.\-]+\.[A-Za-z]{2,}\b")
URL_RE = re.compile(
    r"\b(?:https?://[\w\.\-/~\?\=&%#]+|www\.[\w\.\-/~\?\=&%#]+|ir\.[\w\.\-]+\.[A-Za-z]{2,}(?:/[\w\.\-/]*)?|"
    r"investor[s]?\.[\w\.\-]+\.[A-Za-z]{2,}(?:/[\w\.\-/]*)?)\b",
    re.IGNORECASE,
)

# Corporate legal suffixes stripped iteratively from the end of SEC entity_name
LEGAL_SUFFIX_TOKENS = frozenset(
    {
        "inc",
        "incorporated",
        "corp",
        "corporation",
        "co",
        "company",
        "cos",
        "companies",
        "ltd",
        "limited",
        "plc",
        "llc",
        "lp",
        "llp",
        "nv",
        "sa",
        "ag",
        "se",
        "holdings",
        "holding",
        "group",
        "bancorp",
        "trust",
        "de",
        "del",
        "new",
    }
)

# Industry descriptors that follow a distinctive brand root (e.g., "Delta Air Lines" -> "Delta", "Allison Transmission" -> "Allison")
INDUSTRY_TAIL_PHRASES: tuple[str, ...] = (
    "air lines",
    "airlines",
    "airways",
    "mexican grill",
    "medical devices",
    "medical systems",
    "industrial technologies",
    "motion technologies",
    "power solutions",
    "micro devices",
    "restaurants",
    "restaurant",
    "brands",
    "laboratories",
    "laboratory",
    "labs",
    "pharmaceuticals",
    "pharma",
    "biosciences",
    "biotechnology",
    "biotech",
    "therapeutics",
    "surgical",
    "scientific",
    "diagnostics",
    "healthcare",
    "medical",
    "orthopaedics",
    "orthopedics",
    "vascular",
    "dental",
    "oncology",
    "semiconductors",
    "semiconductor",
    "transmissions",
    "transmission",
    "machinery",
    "equipment",
    "manufacturing",
    "automation",
    "robotics",
    "aerospace",
    "aviation",
    "defense",
    "automotive",
    "vehicles",
    "controls",
    "sensors",
    "optics",
    "photonics",
    "lasers",
    "instruments",
    "technologies",
    "technology",
    "microsystems",
    "systems",
    "solutions",
    "software",
    "networks",
    "communications",
    "electronics",
    "electrical",
    "electric",
    "power",
    "computers",
    "computer",
    "computing",
    "storage",
    "memory",
    "displays",
    "display",
    "analytical",
    "measurement",
    "enterprises",
    "international",
    "worldwide",
    "industries",
    "industrial",
    "motors",
    "foods",
    "stores",
    "retail",
    "energy",
    "resources",
)

# Single-word roots that are U.S. states, major cities, or common English adjectives/nouns:
# NEVER mask these as bare 1-word aliases (keep their 2+ word phrase like "Texas Instruments" or "Boston Scientific")
GENERIC_OR_GEO_SINGLE_WORDS = frozenset(
    {
        "texas",
        "boston",
        "chicago",
        "atlanta",
        "dallas",
        "alaska",
        "hawaiian",
        "hawaii",
        "california",
        "florida",
        "georgia",
        "virginia",
        "carolina",
        "ohio",
        "michigan",
        "pacifica",
        "pacific",
        "atlantic",
        "western",
        "eastern",
        "northern",
        "southern",
        "central",
        "national",
        "general",
        "first",
        "second",
        "third",
        "fourth",
        "standard",
        "advanced",
        "applied",
        "analog",
        "digital",
        "silicon",
        "carbon",
        "lithium",
        "copper",
        "steel",
        "titanium",
        "optical",
        "thermal",
        "precision",
        "commercial",
        "industrial",
        "scientific",
        "medical",
        "surgical",
        "clinical",
        "diagnostic",
        "electronic",
        "global",
        "universal",
        "consolidated",
        "continental",
        "enterprise",
        "premier",
        "select",
        "summit",
        "pioneer",
        "republic",
        "citizens",
        "regions",
        "popular",
        "modern",
        "direct",
        "express",
        "prime",
        "total",
        "core",
        "next",
        "open",
        "pure",
        "real",
        "true",
        "fast",
        "best",
        "on",
        "now",
    }
)

# Ambiguous 1-word airline/corporate names allowed for SELF-masking (with geo phrase protection)
# but excluded from cross-firm [OTHER_FIRM] gazetteer to avoid false positives in unrelated prose.
SELF_ONLY_AMBIGUOUS_BRANDS = frozenset(
    {
        "united",
        "american",
        "southwest",
        "delta",
        "intuitive",
        "progressive",
        "target",
        "discover",
        "booking",
        "match",
        "block",
        "square",
        "gap",
        "coach",
        "crown",
        "ball",
        "waters",
        "keys",
        "flex",
    }
)

# Tickers that are also common English words (uppercase in headlines) -> only mask in (NYSE: X) / (Nasdaq: X) contexts
AMBIGUOUS_UPPERCASE_TICKERS = frozenset(
    {
        "A",
        "AI",
        "ALL",
        "AM",
        "AN",
        "ANY",
        "ARE",
        "ARM",
        "AS",
        "AT",
        "BE",
        "BIG",
        "BOX",
        "BY",
        "CAN",
        "CAR",
        "CAT",
        "CEO",
        "CFO",
        "COO",
        "COST",
        "DAY",
        "DO",
        "DOC",
        "EAT",
        "EPS",
        "EST",
        "ET",
        "FAST",
        "FIVE",
        "FIX",
        "FLEX",
        "FOR",
        "FORD",
        "FOUR",
        "FREE",
        "FUN",
        "GAAP",
        "GAP",
        "GO",
        "GOLD",
        "GOOD",
        "HAS",
        "HE",
        "HIGH",
        "ICE",
        "IF",
        "IN",
        "ir",
        "IR",
        "IS",
        "IT",
        "JOB",
        "KEY",
        "KEYS",
        "LAW",
        "LEG",
        "LIFE",
        "LINE",
        "LIVE",
        "LOW",
        "LOVE",
        "MAN",
        "MAP",
        "MAX",
        "MAY",
        "ME",
        "MET",
        "MID",
        "MIX",
        "NET",
        "NEW",
        "NEXT",
        "NICE",
        "NINE",
        "NO",
        "NOT",
        "NOW",
        "ODD",
        "OF",
        "OIL",
        "OLD",
        "ON",
        "ONE",
        "OPEN",
        "OR",
        "OUT",
        "PAY",
        "PATH",
        "PLAY",
        "PLUS",
        "POOL",
        "POST",
        "PRO",
        "PURE",
        "q1",
        "Q1",
        "Q2",
        "Q3",
        "Q4",
        "RACE",
        "RARE",
        "RAW",
        "RAY",
        "REAL",
        "RED",
        "RIDE",
        "RING",
        "RISE",
        "ROAD",
        "ROCK",
        "ROLL",
        "RUN",
        "SAFE",
        "SAIL",
        "SAVE",
        "SEE",
        "SELF",
        "SHIP",
        "SHOP",
        "SITE",
        "SIX",
        "SKY",
        "SNAP",
        "SNOW",
        "SO",
        "SON",
        "SPOT",
        "STAR",
        "STEP",
        "SUN",
        "TALK",
        "TAP",
        "TAX",
        "TEAM",
        "TECH",
        "TEN",
        "TERM",
        "TEST",
        "TEXT",
        "THE",
        "TIME",
        "TO",
        "TOP",
        "TOWN",
        "TOY",
        "TREE",
        "TRIP",
        "TRUE",
        "TURN",
        "TWO",
        "UNIT",
        "UP",
        "US",
        "USA",
        "USD",
        "USE",
        "VIEW",
        "WASH",
        "WAVE",
        "WAY",
        "WE",
        "WELL",
        "WEST",
        "WIN",
        "WING",
        "WIRE",
        "WISH",
        "WOLF",
        "WOOD",
        "WORK",
        "WRAP",
        "YEAR",
        "YOY",
        "ZERO",
        "ZONE",
    }
)

# Protected geographic / financial multi-word phrases that must never have "United" or "American" clobbered
PROTECTED_PHRASES: tuple[str, ...] = (
    "United States",
    "United Kingdom",
    "United Arab Emirates",
    "United Nations",
    "North America",
    "North American",
    "Latin America",
    "Latin American",
    "South America",
    "South American",
    "Central America",
    "Central American",
    "American Depositary",
    "Delta variant",
)

# Wire dateline city+state patterns in the top 1,500 chars of a press release
US_STATE_TOKENS = (
    r"(?:Ala\.|Ariz\.|Ark\.|Calif\.|Colo\.|Conn\.|Del\.|Fla\.|Ga\.|Ill\.|Ind\.|Kan\.|Ky\.|La\.|"
    r"Mass\.|Md\.|Mich\.|Minn\.|Miss\.|Mo\.|Mont\.|Neb\.|Nev\.|N\.C\.|N\.J\.|N\.M\.|N\.Y\.|Okla\.|"
    r"Ore\.|Pa\.|R\.I\.|S\.C\.|Tenn\.|Tex\.|Va\.|Vt\.|Wash\.|Wis\.|Wyo\.|"
    r"Alabama|Arizona|Arkansas|California|Colorado|Connecticut|Delaware|Florida|Georgia|Idaho|"
    r"Illinois|Indiana|Iowa|Kansas|Kentucky|Louisiana|Maine|Maryland|Massachusetts|Michigan|"
    r"Minnesota|Mississippi|Missouri|Montana|Nebraska|Nevada|New\s+Hampshire|New\s+Jersey|"
    r"New\s+Mexico|New\s+York|North\s+Carolina|Ohio|Oklahoma|Oregon|Pennsylvania|Rhode\s+Island|"
    r"South\s+Carolina|Tennessee|Texas|Utah|Vermont|Virginia|Washington|Wisconsin|"
    r"AL|AZ|AR|CA|CO|CT|DE|FL|GA|ID|IL|IN|IA|KS|KY|LA|ME|MD|MA|MI|MN|MS|MO|MT|NE|NV|NH|NJ|NM|NY|NC|ND|OH|OK|OR|PA|RI|SC|SD|TN|TX|UT|VT|VA|WA|WV|WI|WY|D\.C\.)"
)

WIRE_DATELINE_CITY_STATE_RE = re.compile(
    rf"\b([A-Z][A-Za-z\.\-']+(?:\s+[A-Z][A-Za-z\.\-']+){{0,2}}\s*,\s*{US_STATE_TOKENS})"
    rf"(?=\s*(?:,\s*)?(?:--|—|–|-|\(|/|{MONTH_NAMES_RE}))"
)

WIRE_DATELINE_ALLCAPS_CITY_RE = re.compile(
    rf"\b([A-Z]{{4,15}}(?:\s+[A-Z]{{3,15}})?)"
    rf"(?=\s*(?:\({MONTH_NAMES_RE}|,\s*{MONTH_NAMES_RE}|\s+--|\s+—|\s+–|\s+/PRNewswire|\s+\(BUSINESS\s+WIRE\)))"
)

# C-suite executive quote attribution patterns
EXEC_TITLE_CORE = (
    r"(?i:Chief\s+(?:Executive|Financial|Operating|Technology|Commercial|Revenue|Medical|Legal)\s+Officer|"
    r"CEO|CFO|COO|CTO|Chair(?:man|woman|person)?(?:\s+and\s+CEO)?|President(?:\s+and\s+CEO)?|"
    r"Executive\s+Vice\s+President|EVP|Senior\s+Vice\s+President|SVP)"
)
EXEC_SPEECH_VERBS = (
    r"(?i:said|commented|stated|added|noted|remarked|concluded|continued|shared|"
    r"made\s+the\s+following\s+comments)"
)
PERSON_NAME_PAT = (
    r"((?:(?:Dr|Mr|Ms|Mrs)\.?\s+)?[A-Z][a-z]{1,15}(?:\s+[A-Z]\.)?(?:\s+[A-Z][a-zA-Z\-']{1,18}){1,2})"
)

PRODUCT_TRADEMARK_TOKEN_RE = re.compile(
    r"\b[A-Z0-9][A-Za-z0-9\-']*(?:\s+[A-Z0-9][A-Za-z0-9\-']*){0,2}\s*(?:[™®℠]|\((?:TM|R|SM)\))"
)
SIGNATURE_FLAGSHIP_PRODUCTS_RE = re.compile(
    r"\b(?:da\s+Vinci(?:\s+(?:5|Xi|Si|SP|X|S))?|FreeStyle\s+Libre(?:\s+[23])?)\b",
    re.IGNORECASE,
)

EXEC_PATTERNS: tuple[re.Pattern[str], ...] = (
    # "said Kevin A. Lobo, Chair and CEO"
    re.compile(
        rf"\b({EXEC_SPEECH_VERBS})\s+{PERSON_NAME_PAT}"
        rf"(\s*,\s*[^\.!\?\n]{{0,65}}?\b{EXEC_TITLE_CORE}\b)"
    ),
    # "said ServiceNow CFO Gina Mastantuono" / "said AMD Chair and CEO Dr. Lisa Su"
    re.compile(
        rf"\b({EXEC_SPEECH_VERBS})\s+([^\.!\?\n]{{0,65}}?\b{EXEC_TITLE_CORE}(?:\s+(?i:and\s+[A-Za-z]+))?)\s+"
        rf"{PERSON_NAME_PAT}"
    ),
    # "David Gibbs, CEO, said" / "Haviv Ilan, [FIRM]'s president and CEO, made the following comments"
    re.compile(
        rf"{PERSON_NAME_PAT}(\s*,\s*[^\.!\?\n]{{0,65}}?\b{EXEC_TITLE_CORE}\b[^\.!\?\n]{{0,45}}?\b{EXEC_SPEECH_VERBS})"
    ),
)


def _strip_legal_suffixes(raw_name: str) -> str:
    """Iteratively remove legal corporate suffixes from an SEC registrant name."""
    s = raw_name.strip()
    # Remove trailing state/jurisdiction markers like "/DE/" or "(DE)"
    s = re.sub(r"\s*(?:/[A-Z]{2,3}/|\([A-Z]{2,3}\))\s*$", "", s)
    # Remove leading "The "
    s = re.sub(r"^the\s+", "", s, flags=re.IGNORECASE).strip()

    changed = True
    while changed and s:
        changed = False
        s_clean = s.rstrip(" ,.;")
        if s_clean != s:
            s = s_clean
            changed = True
        parts = s.split()
        if len(parts) >= 2:
            last_norm = re.sub(r"[^a-z]", "", parts[-1].lower())
            if last_norm in LEGAL_SUFFIX_TOKENS:
                s = " ".join(parts[:-1]).rstrip(" ,.;")
                # Also strip trailing '&' or 'and' from '& CO' / 'AND COMPANY' (e.g. 'BECTON DICKINSON & CO', 'DEERE & CO')
                sub_parts = s.split()
                if len(sub_parts) >= 2 and sub_parts[-1].lower() in {"&", "and"}:
                    s = " ".join(sub_parts[:-1]).rstrip(" ,.;")
                changed = True
    return s.strip()


def _strip_industry_tails(core_name: str) -> str:
    """Strip trailing industry descriptors ('Delta Air Lines' -> 'Delta', 'Allison Transmission' -> 'Allison')."""
    s = core_name.strip()
    for _ in range(2):
        lower = s.lower()
        changed = False
        for tail in INDUSTRY_TAIL_PHRASES:
            if lower.endswith(" " + tail):
                cand = s[: -(len(tail) + 1)].rstrip(" ,.;-&")
                if cand:
                    s = cand
                    changed = True
                    break
        if not changed:
            break
    return s


def _apostrophe_regex_for_alias(alias: str) -> str:
    """Build regex matching straight/curly/omitted apostrophes and attached trademark markers (e.g. onsemiTM, ®)."""
    norm = alias.replace("’", "'")
    tokens = norm.split()
    pat_tokens: list[str] = []
    for tok in tokens:
        if "'" in tok:
            pieces = [re.escape(p) for p in tok.split("'")]
            pat_tokens.append(r"['’]?".join(pieces))
        elif (
            len(tok) >= 6
            and tok.isalpha()
            and tok[-1].lower() == "s"
            and not tok.lower().endswith(("ss", "is", "us", "os", "ics", "ems", "ces", "tes", "nes", "les", "res", "lines", "brands", "labs", "foods", "stores", "systems", "devices", "instruments", "airlines", "transmissions"))
        ):
            # SEC strips apostrophes in possessive brand names like MCDONALDS, LOWES, MACYS, DOMINOS, KOHLS
            stem = re.escape(tok[:-1])
            pat_tokens.append(rf"{stem}['’]?s")
        else:
            pat_tokens.append(re.escape(tok))
    joined = r"(?:,\s*|\s+)".join(pat_tokens)
    tm_suffix = r"(?:[™®℠]|\((?:R|TM|SM)\)|(?-i:TM|SM))?"
    left_b = r"\b" if norm[0].isalnum() else ""
    right_b = rf"{tm_suffix}\b" if norm[-1].isalnum() else ""
    return rf"{left_b}{joined}{right_b}"


def extract_self_aliases_and_patterns(
    entity_name: str,
    ticker: str = "",
    header_sample: str = "",
    include_ambiguous_self_root: bool = True,
) -> tuple[list[re.Pattern[str]], list[str]]:
    """Construct compiled regexes and human-readable alias list for an issuer."""
    case_insensitive_aliases: set[str] = set()
    case_sensitive_tokens: set[str] = set()

    ename = " ".join((entity_name or "").split())
    tkr = (ticker or "").strip().upper()

    if ename and len(ename) >= 2:
        case_insensitive_aliases.add(ename)
        no_comma = ename.split(",")[0].strip()
        if len(no_comma) >= 2:
            case_insensitive_aliases.add(no_comma)

        core = _strip_legal_suffixes(ename)
        if len(core) >= 2:
            # Guard 1-word core names against generic/geographic words
            core_words = core.split()
            if len(core_words) >= 2 or core.lower() not in GENERIC_OR_GEO_SINGLE_WORDS:
                if len(core_words) >= 2 or include_ambiguous_self_root or core.lower() not in SELF_ONLY_AMBIGUOUS_BRANDS:
                    case_insensitive_aliases.add(core)
                    if re.search(r"(?:&|\band\b)\s*co(?:mpany|\.?)\b", ename, re.IGNORECASE):
                        case_insensitive_aliases.add(f"{core} and Company")
                        case_insensitive_aliases.add(f"{core} & Company")

            # If opening prose writes comma-separated founder surnames ("Becton, Dickinson"), also mask the first surname
            if (
                include_ambiguous_self_root
                and len(core_words) == 2
                and header_sample
                and re.search(
                    rf"\b{re.escape(core_words[0])}\s*,\s*{re.escape(core_words[1])}\b",
                    header_sample[:2500],
                    re.IGNORECASE,
                )
            ):
                w0_low = core_words[0].lower()
                if len(w0_low) >= 4 and w0_low not in GENERIC_OR_GEO_SINGLE_WORDS and w0_low not in SELF_ONLY_AMBIGUOUS_BRANDS:
                    case_insensitive_aliases.add(core_words[0])

            # Collapsed brand variant (e.g. "ON SEMICONDUCTOR" -> "onsemi", "Service Now" -> "ServiceNow")
            if len(core_words) == 2 and core_words[1].lower().startswith("semiconductor"):
                case_insensitive_aliases.add(f"{core_words[0].lower()}semi")

            brand_root = _strip_industry_tails(core)
            if brand_root and brand_root != core and len(brand_root) >= 3:
                root_words = brand_root.split()
                root_low = brand_root.lower()
                if len(root_words) >= 2 or root_low not in GENERIC_OR_GEO_SINGLE_WORDS:
                    if len(root_words) >= 2 or include_ambiguous_self_root or root_low not in SELF_ONLY_AMBIGUOUS_BRANDS:
                        case_insensitive_aliases.add(brand_root)
                        if root_low == "yum":
                            case_insensitive_aliases.add("Yum!")

    # Discover explicit brand/acronym nicknames introduced in the opening header
    if header_sample:
        head = header_sample[:2500]
        for m_def in re.finditer(
            r"(?:referred\s+to\s+(?:herein\s+)?as|hereinafter\s+referred\s+to\s+as)\s+[“\"']([A-Z][A-Za-z0-9&\-\.]{1,15})[”\"']",
            head,
            re.IGNORECASE,
        ):
            defined_nick = m_def.group(1).strip()
            if defined_nick.isupper() and len(defined_nick) >= 2:
                if defined_nick not in AMBIGUOUS_UPPERCASE_TICKERS:
                    case_sensitive_tokens.add(defined_nick)
            elif len(defined_nick) >= 3 and defined_nick.lower() not in GENERIC_OR_GEO_SINGLE_WORDS:
                if include_ambiguous_self_root or defined_nick.lower() not in SELF_ONLY_AMBIGUOUS_BRANDS:
                    case_insensitive_aliases.add(defined_nick)

    if header_sample and tkr:
        head = header_sample[:2000]
        # e.g., "Texas Instruments Incorporated (TI) (Nasdaq: TXN)" or "onsemi (the “Company”) (Nasdaq: ON)"
        m_acr = re.search(
            rf"\(([A-Z]{{2,6}})\)\s*\((?:NYSE|Nasdaq|NASDAQ)\s*:\s*{re.escape(tkr)}\)",
            head,
        )
        if m_acr:
            acr = m_acr.group(1)
            if acr not in AMBIGUOUS_UPPERCASE_TICKERS:
                case_sensitive_tokens.add(acr)

        m_nick = re.search(
            rf"(?:--|—|–|-|\))\s+([A-Za-z][A-Za-z0-9!\-’']{{2,22}})\s+"
            rf"(?:\(\s*the\s+[“\"']Company[”\"']\s*\)\s*)?\((?:NYSE|Nasdaq|NASDAQ)\s*:\s*{re.escape(tkr)}\)",
            head,
        )
        if m_nick:
            nick = m_nick.group(1).strip()
            if nick.lower() not in GENERIC_OR_GEO_SINGLE_WORDS and len(nick) >= 3:
                if include_ambiguous_self_root or nick.lower() not in SELF_ONLY_AMBIGUOUS_BRANDS:
                    case_insensitive_aliases.add(nick)

    compiled: list[re.Pattern[str]] = []
    # Sort longest aliases first so "Delta Air Lines, Inc." masks as a single [FIRM] token before "Delta"
    sorted_ci = sorted(
        (a for a in case_insensitive_aliases if len(a) >= 3 or (len(a) == 2 and not a.isalpha())),
        key=len,
        reverse=True,
    )
    for alias in sorted_ci:
        compiled.append(re.compile(_apostrophe_regex_for_alias(alias), re.IGNORECASE))

    # Handle ticker symbol carefully (NEVER case-insensitive!)
    if tkr and len(tkr) >= 2 and not tkr.startswith("CIK"):
        # Always mask "(NYSE: TKR)" / "(Nasdaq: TKR)" / "trading symbol 'TKR'" exchange contexts for ALL tickers
        compiled.append(
            re.compile(rf"\(\s*(?:NYSE|Nasdaq|NASDAQ)\s*:\s*{re.escape(tkr)}\s*\)")
        )
        compiled.append(
            re.compile(
                rf"\b(?:(?:ticker|trading)\s+symbol(?:\s+is)?)\s*[“\"']?{re.escape(tkr)}[”\"']?(?=\W|$)",
                re.IGNORECASE,
            )
        )
        if tkr not in AMBIGUOUS_UPPERCASE_TICKERS:
            case_sensitive_tokens.add(tkr)

    for cs_tok in sorted(case_sensitive_tokens, key=len, reverse=True):
        compiled.append(re.compile(rf"\b{re.escape(cs_tok)}\b"))

    readable = sorted_ci + sorted(case_sensitive_tokens)
    return compiled, readable


@dataclass(frozen=True)
class UniverseEntityGazetteer:
    """Compiled cross-universe peer/competitor name masker producing `[OTHER_FIRM]`."""

    pattern: re.Pattern[str] | None
    alias_count: int


DEFAULT_NOTABLE_EXTERNAL_COMPANIES: tuple[str, ...] = (
    "CrowdStrike",
    "Amazon Web Services",
    "Google Cloud",
    "Salesforce",
    "Oracle",
    "Workday",
    "Snowflake",
    "Nvidia",
    "Taiwan Semiconductor",
    "TSMC",
    "Boeing",
    "Airbus",
)


def build_universe_gazetteer(
    entities: Iterable[tuple[str, str]],
    extra_brand_names: Iterable[str] = DEFAULT_NOTABLE_EXTERNAL_COMPANIES,
) -> UniverseEntityGazetteer:
    """Build a single fast alternation regex for universe peers (`entities` = `(entity_name, ticker)`).

    Excludes ambiguous single-word roots (`United`, `American`, `Southwest`, `Delta`, `Intuitive`)
    from global cross-firm replacement so unrelated English words are never masked; their multi-word
    forms (`United Airlines`, `American Airlines`, `Southwest Airlines`, `Delta Air Lines`,
    `Intuitive Surgical`) remain included.
    """
    peer_aliases: set[str] = set()
    for ename, tkr in entities:
        _, readable = extract_self_aliases_and_patterns(
            entity_name=ename,
            ticker="",
            include_ambiguous_self_root=False,
        )
        for a in readable:
            words = a.split()
            if len(words) >= 2 or (len(a) >= 5 and a.lower() not in SELF_ONLY_AMBIGUOUS_BRANDS and a.lower() not in GENERIC_OR_GEO_SINGLE_WORDS):
                peer_aliases.add(a)
        t_clean = (tkr or "").strip().upper()
        if len(t_clean) >= 3 and not t_clean.startswith("CIK") and t_clean not in AMBIGUOUS_UPPERCASE_TICKERS:
            # Keep unambiguous uppercase tickers >= 3 chars available via exchange context
            pass

    for ext in extra_brand_names:
        if ext and len(ext) >= 4:
            peer_aliases.add(ext)

    if not peer_aliases:
        return UniverseEntityGazetteer(pattern=None, alias_count=0)

    ordered = sorted(peer_aliases, key=len, reverse=True)
    regex_parts = [_apostrophe_regex_for_alias(a) for a in ordered]
    combined = re.compile("|".join(regex_parts), re.IGNORECASE)
    return UniverseEntityGazetteer(pattern=combined, alias_count=len(ordered))


def mask_opening_dateline_cities(text: str, window_chars: int = 1600) -> str:
    """Mask wire dateline city/state headers in the opening section of an earnings release."""
    if not text:
        return text
    head = text[:window_chars]
    tail = text[window_chars:]
    head = WIRE_DATELINE_CITY_STATE_RE.sub("[CITY]", head)
    head = WIRE_DATELINE_ALLCAPS_CITY_RE.sub("[CITY]", head)
    return head + tail


def mask_executive_names(text: str) -> str:
    """Mask executive proper names quoted alongside C-suite titles."""
    out = text
    out = EXEC_PATTERNS[0].sub(r"\1 [EXEC]\3", out)
    out = EXEC_PATTERNS[1].sub(r"\1 \2 [EXEC]", out)
    out = EXEC_PATTERNS[2].sub(r"[EXEC]\2", out)
    return out


def neuter_release_text(
    text: str,
    *,
    entity_name: str = "",
    ticker: str = "",
    entity_aliases: tuple[str, ...] = (),
    header_sample: str = "",
    peer_gazetteer: UniverseEntityGazetteer | None = None,
    mask_numbers: bool = True,
    mask_product_trademarks: bool = True,
) -> str:
    """Comprehensive deterministic entity, peer, executive, city, date, and number neutering."""
    if not text:
        return text

    out = text
    src_header = header_sample or text[:2000]

    # 1. Mask corporate emails & IR URLs first so '@delta.com' / 'ir.hubspot.com' never leak brands
    out = EMAIL_RE.sub("[EMAIL]", out)
    out = URL_RE.sub("[URL]", out)

    # 2. Mask wire dateline cities in opening header before brand masking (protects 'DALLAS, TEXAS', etc.)
    out = mask_opening_dateline_cities(out)

    # 3. Temporarily shield geographic/standard phrases ('United States', 'North American', etc.)
    placeholders: list[tuple[str, str]] = []
    for idx, phrase in enumerate(PROTECTED_PHRASES):
        ph = f"__GEO_KEEP_{idx}__"
        if re.search(re.escape(phrase), out, re.IGNORECASE):
            # Capture original casing of first match or canonical phrase
            out = re.sub(rf"\b{re.escape(phrase)}\b", ph, out, flags=re.IGNORECASE)
            placeholders.append((ph, phrase))

    # 4. Mask announcing firm's own legal names, brands, nicknames, and exchange ticker tags -> [FIRM]
    if entity_name or ticker:
        pats, _ = extract_self_aliases_and_patterns(
            entity_name=entity_name,
            ticker=ticker,
            header_sample=src_header,
            include_ambiguous_self_root=True,
        )
        for pat in pats:
            out = pat.sub("[FIRM]", out)

    if entity_aliases:
        for alias in sorted(set(a for a in entity_aliases if len(a) >= 2), key=len, reverse=True):
            if alias.isupper() and alias in AMBIGUOUS_UPPERCASE_TICKERS:
                continue
            alias_pats, _ = extract_self_aliases_and_patterns(
                entity_name=alias,
                ticker="",
                header_sample="",
                include_ambiguous_self_root=False,
            )
            for pat in alias_pats:
                out = pat.sub("[FIRM]", out)
            out = re.sub(_apostrophe_regex_for_alias(alias), "[FIRM]", out, flags=re.IGNORECASE)

    # Collapse adjacent "[FIRM] [FIRM]" or "[FIRM], [FIRM]" artifacts from "Company ([FIRM])"
    out = re.sub(r"\[FIRM\](?:\s*\(\[FIRM\]\))+", "[FIRM]", out)

    # 5. Mask quoted C-suite executive names -> [EXEC]
    out = mask_executive_names(out)

    # 6. Mask cross-universe peer/competitor mentions -> [OTHER_FIRM] and explicit [™®℠] product trademarks -> [PRODUCT]
    if peer_gazetteer is not None and peer_gazetteer.pattern is not None:
        out = peer_gazetteer.pattern.sub("[OTHER_FIRM]", out)
    if mask_product_trademarks:
        out = PRODUCT_TRADEMARK_TOKEN_RE.sub("[PRODUCT]", out)
        out = SIGNATURE_FLAGSHIP_PRODUCTS_RE.sub("[PRODUCT]", out)

    # Restore protected geographic phrases
    for ph, phrase in placeholders:
        out = out.replace(ph, phrase)

    # 7. Mask explicit dates and 4-digit calendar/fiscal years (preserving surrounding spaces for clean WordPiece tokens!)
    out = DATE_MDY_RE.sub("[DATE]", out)
    out = NUMERIC_SLASH_DATE_RE.sub("[DATE]", out)
    out = re.sub(r"\b(?:(?:FY|CY|[1-4]Q|Q[1-4])\s*)?20[12]\d\b", "[YEAR]", out)
    out = re.sub(r"\b(?:[1-4]Q|Q[1-4])['’]?[12]\d\b", "[QUARTER]", out, flags=re.IGNORECASE)

    # 8. Optional numeric masking for ChronoBERT/FinBERT (kept False for Teacher verbatim quote check)
    if mask_numbers:
        out = re.sub(
            r"\$\s*\d[\d,]*(?:\.\d+)?(?:\s*(?:billion|million|thousand|[BMK]\b))?",
            "[AMT]",
            out,
            flags=re.IGNORECASE,
        )
        out = re.sub(
            r"\b\d+(?:\.\d+)?\s*(?:%|percent|percentage\s+points|pts|bps|basis\s+points)",
            "[PCT]",
            out,
            flags=re.IGNORECASE,
        )
        out = re.sub(r"\b\d[\d,]*(?:\.\d+)?\b", "[NUM]", out)

    return out
