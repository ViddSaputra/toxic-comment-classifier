"""Text preprocessing and slang normalization utilities for Indonesian tweets/comments."""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

DEFAULT_KAMUS_PATH = Path(__file__).resolve().parent.parent / "data" / "new_kamusalay.csv"

_ESCAPE_HEX_RE = re.compile(r"\\x[0-9a-fA-F]{2}")
_ESCAPE_CTRL_RE = re.compile(r"\\[nrt]")
_REAL_CTRL_RE = re.compile(r"[\r\n\t]+")
_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_URL_TOKEN_RE = re.compile(r"\bURL\b", re.IGNORECASE)
_MENTION_RE = re.compile(r"@\w+")
_RT_TOKEN_RE = re.compile(r"\bRT\b", re.IGNORECASE)
_USER_TOKEN_RE = re.compile(r"\bUSER\b", re.IGNORECASE)
_NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]")
_DIGITS_RE = re.compile(r"\d+")
_MULTI_SPACE_RE = re.compile(r"\s+")


def load_slang_dict(kamus_path: str | Path = DEFAULT_KAMUS_PATH) -> dict[str, str]:
    """Load the Indonesian slang normalization dictionary (new_kamusalay.csv)."""
    path = Path(kamus_path)
    kamus_df = pd.read_csv(path, header=None, encoding="latin-1")
    keys = kamus_df[0].astype(str).str.strip().str.lower()
    vals = kamus_df[1].astype(str).str.strip().str.lower()
    return dict(zip(keys, vals))


def remove_escape_sequences(text: str) -> str:
    """Remove literal escape artifacts (e.g., '\\n', '\\xf0') and control whitespace."""
    text = _ESCAPE_HEX_RE.sub(" ", text)
    text = _ESCAPE_CTRL_RE.sub(" ", text)
    text = _REAL_CTRL_RE.sub(" ", text)
    return text


def remove_url(text: str) -> str:
    """Remove URLs and dataset 'URL' placeholder tokens."""
    text = _URL_RE.sub(" ", text)
    text = _URL_TOKEN_RE.sub(" ", text)
    return text


def remove_mention_rt(text: str) -> str:
    """Remove Twitter @mentions, 'RT' markers, and dataset 'USER' placeholders."""
    text = _MENTION_RE.sub(" ", text)
    text = _RT_TOKEN_RE.sub(" ", text)
    text = _USER_TOKEN_RE.sub(" ", text)
    return text


def lowercase(text: str) -> str:
    """Convert text to lowercase."""
    return text.lower()


def remove_non_alnum(text: str) -> str:
    """Replace characters outside [a-z0-9\\s] with spaces to avoid gluing words."""
    return _NON_ALNUM_RE.sub(" ", text)


def normalize_slang(text: str, slang_dict: dict[str, str]) -> str:
    """Normalize Indonesian slang/typos token-by-token using slang_dict."""
    if not slang_dict:
        return text
    words = text.split()
    normalized = [slang_dict.get(word, word) for word in words]
    return " ".join(normalized)


def remove_digits(text: str) -> str:
    """Remove leftover digits after digit-aware slang normalization."""
    return _DIGITS_RE.sub("", text)


def remove_extra_space(text: str) -> str:
    """Collapse repeated whitespace and strip leading/trailing spaces."""
    return _MULTI_SPACE_RE.sub(" ", text).strip()


def preprocess_text(text: str, slang_dict: dict[str, str] | None = None) -> str:
    """Run the full text cleaning and slang normalization pipeline on a single string."""
    if not isinstance(text, str):
        return ""

    text = remove_escape_sequences(text)
    text = remove_url(text)
    text = remove_mention_rt(text)
    text = lowercase(text)
    text = remove_non_alnum(text)
    if slang_dict:
        text = normalize_slang(text, slang_dict)
    text = remove_digits(text)
    text = remove_extra_space(text)
    return text
