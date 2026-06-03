"""
Text cleaning pipeline.
Implements all 10 preprocessing rules from Section 7 of the Master Technical Spec.

Single public function: clean_text(text: str) -> str
All other functions are internal helpers.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Optional


# ── Nigerian financial abbreviations to preserve (never lowercase/split) ─────
_PRESERVE_TOKENS = {
    "OTP", "USSD", "BVN", "ATM", "POS", "KYC", "NIN", "NUBAN",
    "NIBSS", "CBN", "EFCC", "CAC", "PIN", "CVV", "SMS", "API",
    "GTB", "GTBank", "UBA", "FCMB", "LAPO", "ALAT",
}

# Pattern to detect preserved tokens in text (case-insensitive match)
_PRESERVE_PATTERN = re.compile(
    r'\b(' + '|'.join(re.escape(t) for t in _PRESERVE_TOKENS) + r')\b',
    re.IGNORECASE,
)

# ── Nigerian Pidgin signal words (never delete) ───────────────────────────────
# These are sentiment signals — do not treat as noise
_PIDGIN_WORDS = {
    "dey", "wahala", "abi", "sha", "na", "nah", "dem", "wetin", "oya",
    "chei", "kai", "abeg", "una", "e don", "no dey", "nor dey",
}

# ── Compiled regex patterns ───────────────────────────────────────────────────
_URL_RE = re.compile(r'https?://\S+|www\.\S+', re.IGNORECASE)
_HTML_TAG_RE = re.compile(r'<[^>]+>')
_HTML_ENTITY_RE = re.compile(r'&[a-z]+;|&#\d+;', re.IGNORECASE)
_MULTI_SPACE_RE = re.compile(r'[ \t]+')
_MULTI_NEWLINE_RE = re.compile(r'\n+')
_REPEATED_CHAR_RE = re.compile(r'(.)\1{3,}')   # 4+ repeated chars e.g. "noooooo" → "noo"
_EMOJI_RE = re.compile(
    "["
    u"\U0001F600-\U0001F64F"
    u"\U0001F300-\U0001F5FF"
    u"\U0001F680-\U0001F6FF"
    u"\U0001F1E0-\U0001F1FF"
    u"\U00002702-\U000027B0"
    u"\U000024C2-\U0001F251"
    "]+",
    flags=re.UNICODE,
)

MIN_LENGTH = 10


def _preserve_protected_tokens(text: str) -> tuple[str, dict]:
    """
    Replace protected tokens (OTP, BVN, etc.) with lowercase-safe placeholders
    before lowercasing, then restore them afterwards.
    Returns (modified_text, placeholder_map).
    """
    placeholder_map = {}
    matches = list(_PRESERVE_PATTERN.finditer(text))

    # Process in reverse to keep string indices stable
    for i, match in enumerate(reversed(matches)):
        token = match.group()
        # Placeholder must survive .lower() — use only lowercase characters
        placeholder = f"xprotx{i}xprotx"
        placeholder_map[placeholder] = token.upper()
        text = text[: match.start()] + placeholder + text[match.end():]

    return text, placeholder_map


def _restore_protected_tokens(text: str, placeholder_map: dict) -> str:
    """Swap lowercase-safe placeholders back to their original uppercase tokens."""
    for placeholder, token in placeholder_map.items():
        text = text.replace(placeholder, token)
    return text


def clean_text(text: str) -> Optional[str]:
    """
    Full preprocessing pipeline. Returns cleaned string or None if the
    review is too short or empty after cleaning (caller should drop it).

    Rules applied (Section 7 of spec):
    1.  Remove URLs
    2.  Remove HTML tags and entities
    3.  Remove emojis
    4.  Normalise unicode (NFKC)
    5.  Preserve protected abbreviations (OTP, BVN, etc.)
    6.  Lowercase (except protected tokens and Pidgin words)
    7.  Collapse repeated characters (noooo → noo)
    8.  Normalise whitespace (collapse spaces/newlines)
    9.  Strip leading/trailing whitespace
    10. Return None if length < MIN_LENGTH (caller drops the row)
    """
    if not isinstance(text, str):
        return None

    # Rule 1: Remove URLs
    text = _URL_RE.sub(" ", text)

    # Rule 2: Remove HTML tags and entities
    text = _HTML_TAG_RE.sub(" ", text)
    text = _HTML_ENTITY_RE.sub(" ", text)

    # Rule 3: Remove emojis
    text = _EMOJI_RE.sub(" ", text)

    # Rule 4: Normalise unicode
    text = unicodedata.normalize("NFKC", text)

    # Rule 5 & 6: Protect abbreviations, lowercase everything else, restore
    text, placeholder_map = _preserve_protected_tokens(text)
    text = text.lower()
    text = _restore_protected_tokens(text, placeholder_map)

    # Rule 7: Collapse repeated characters (keep max 2)
    text = _REPEATED_CHAR_RE.sub(r'\1\1', text)

    # Rule 8 & 9: Normalise whitespace
    text = _MULTI_NEWLINE_RE.sub(" ", text)
    text = _MULTI_SPACE_RE.sub(" ", text)
    text = text.strip()

    # Rule 10: Minimum length gate
    if len(text) < MIN_LENGTH:
        return None

    return text


def is_duplicate(text: str, seen: set[str]) -> bool:
    """
    Returns True if clean_text is already in the seen set.
    Used during batch processing to drop exact duplicate reviews.
    """
    return text in seen


# ── Batch cleaning helper ────────────────────────────────────────────────────

def clean_batch(
    records: list[dict],
    text_field: str = "raw_text",
) -> tuple[list[dict], int, int]:
    """
    Clean a list of record dicts in place.
    Adds 'clean_text' key to each dict.
    Drops records where clean_text is None or duplicate.

    Returns (cleaned_records, n_dropped_short, n_dropped_duplicate).
    """
    seen: set[str] = set()
    cleaned = []
    n_short = 0
    n_dup = 0

    for record in records:
        raw = record.get(text_field, "")
        clean = clean_text(raw)

        if clean is None:
            n_short += 1
            continue

        if is_duplicate(clean, seen):
            n_dup += 1
            continue

        seen.add(clean)
        record["clean_text"] = clean
        cleaned.append(record)

    return cleaned, n_short, n_dup
