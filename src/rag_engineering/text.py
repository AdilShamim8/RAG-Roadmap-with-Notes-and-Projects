"""Text normalization and token analysis.

The ingestion side of retrieval: garbage in, garbage retrieved. Normalization
runs before chunking and indexing so that "Café", "cafe" and "café\u200b"
compare equal where they should, and Unicode from any language survives intact.
"""

from __future__ import annotations

import re
import unicodedata

# Boilerplate often found in copy-pasted web/PDF content.
BOILERPLATE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^\s*(cookie|privacy)\s*(policy|preferences?)\s*$", re.IGNORECASE),
    re.compile(r"^\s*(accept|reject|manage|got it|close)\s+(all\s+)?cookies?\s*$", re.IGNORECASE),
    re.compile(r"^\s*(share|tweet|like|follow)\s+(on\s+)?(twitter|x|facebook|linkedin)\s*$", re.IGNORECASE),
    re.compile(r"^\s*(skip to|jump to)\s+(main|primary)\s+content\s*$", re.IGNORECASE),
    re.compile(r"^\s*(advertisement|ad|sponsored)\s*$", re.IGNORECASE),
    re.compile(r"^\s*(subscribe|sign up|log in|newsletter)\s*$", re.IGNORECASE),
    re.compile(r"^\s*page\s+\d+(\s*(of|/)\s*\d+)?\s*$", re.IGNORECASE),
)

# Minimal English stop-word list for overlap scoring and IR baselines.
# Deliberately small: aggressive stop-word removal hurts queries like "to be or not to be".
STOPWORDS = frozenset(
    """a an and are as at be by for from has have he her his i in is it its of on or she
    that the their them then there these they this to was were what which who will with you your""".split()
)

# Word characters: Latin letters/digits, plus Bengali and common other scripts.
_WORD_RE = re.compile(r"[0-9A-Za-z\u00c0-\u024f\u0370-\u03ff\u0400-\u04ff\u0590-\u05ff\u0600-\u06ff\u0900-\u097f\u0980-\u09ff\u0e00-\u0e7f\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]+", re.UNICODE)


def normalize_unicode(text: str, form: str = "NFC") -> str:
    """Canonical Unicode form. NFC composes characters (e + ́ -> é)."""
    return unicodedata.normalize(form, text)


def strip_boilerplate(text: str) -> str:
    """Remove common web/navigation boilerplate lines."""
    lines = text.splitlines()
    kept = [ln for ln in lines if not any(p.match(ln) for p in BOILERPLATE_PATTERNS)]
    return "\n".join(kept)


def collapse_whitespace(text: str) -> str:
    """Collapse runs of spaces/tabs to one space; trim each line; drop >2 blank lines."""
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in text.splitlines()]
    out: list[str] = []
    blanks = 0
    for ln in lines:
        if ln:
            out.append(ln)
            blanks = 0
        else:
            blanks += 1
            if blanks <= 1:  # at most one blank line between paragraphs
                out.append("")
    return "\n".join(out).strip()


def normalize_text(text: str) -> str:
    """Full ingestion normalization: Unicode -> boilerplate removal -> whitespace."""
    text = normalize_unicode(text)
    text = strip_boilerplate(text)
    return collapse_whitespace(text)


def tokenize(text: str) -> list[str]:
    """Simple word tokenizer for lexical retrieval (lowercased)."""
    return [t.lower() for t in _WORD_RE.findall(text)]


def basic_token_count(text: str, chars_per_token: float = 4.0) -> int:
    """Cheap token estimate (chars/4) for budget checks without a tokenizer.

    This is an approximation used for context budgeting in learning examples;
    production systems must use the model's real tokenizer.
    """
    return max(1, round(len(text) / chars_per_token))


def detect_language_hint(text: str) -> str | None:
    """Return a Bengali ('bn') or English ('en') hint from script ranges, else None.

    Deliberately script-based (not statistical): honest about what it can know.
    """
    bengali = sum(1 for ch in text if "\u0980" <= ch <= "\u09ff")
    latin = sum(1 for ch in text if "a" <= ch.lower() <= "z")
    total = bengali + latin
    if total == 0:
        return None
    if bengali / total >= 0.2:
        return "bn"
    if latin / total >= 0.5:
        return "en"
    return None
