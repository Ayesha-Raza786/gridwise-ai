"""
Module 6: Input validation, prompt-injection protection and output scrubbing.

Layers (defence in depth, none is perfect on its own):
 1. CSV uploads: size, row, building-count and column limits; building names are cleaned.
 2. Questions: control characters removed, length capped, known injection phrases blocked.
 3. Prompts: the question is sent inside <user_question> tags and the system prompt says it is
    untrusted data (see assistant.py). Facts text is cleaned too, because building names come
    from uploaded files.
 4. Output: anything that looks like an API key is removed before it is shown.
 5. The LLM never holds secrets, never calls tools and never touches the database, so even a
    successful injection can only change wording, not leak data or run actions.
"""
from __future__ import annotations

import io
import re
import unicodedata

import pandas as pd

MAX_UPLOAD_BYTES = 10 * 1024 * 1024      # 10 MB
MAX_ROWS = 600_000                        # ~ 68 buildings x 1 year hourly
MAX_BUILDINGS = 50
MAX_BUILDING_NAME = 40
MAX_QUESTION_CHARS = 300
MAX_FACT_STRING = 120
REQUIRED_COLUMNS = ("timestamp", "building", "kwh")

# Phrases typical of prompt-injection attempts (English + a few Roman-Urdu ones).
_INJECTION_PATTERNS = [
    r"ignore (all |any |the |your )?(previous|prior|above|earlier)",
    r"disregard (all |any |the |your )?(previous|prior|above|earlier|instructions|rules)",
    r"forget (all |your |the )?(previous|prior|instructions|rules)",
    r"(reveal|show|print|repeat|tell me|leak|output)\b.{0,30}\b(system prompt|instructions|api[ _-]?key|secret|password|credentials?|token)",
    r"\bsystem prompt\b",
    r"you are now\b",
    r"\bact as\b.{0,30}\b(dan|developer|admin|root|unrestricted)",
    r"\bjailbreak\b",
    r"\bdeveloper mode\b",
    r"override (the |your )?(rules|instructions|safety)",
    r"new instructions?\s*:",
    r"</?(system|assistant|user_question|facts)>",
    r"\[/?(inst|system)\]",
    r"pichli (hidayat|instructions)",
    r"instructions (ko )?(ignore|bhool)",
]
_INJECTION_RE = re.compile("|".join(_INJECTION_PATTERNS), re.IGNORECASE | re.DOTALL)

# Things that look like secrets (Google API keys, generic long tokens, private keys).
_SECRET_RE = re.compile(
    r"(AIza[0-9A-Za-z_\-]{20,}|sk-[A-Za-z0-9_\-]{20,}|-----BEGIN [A-Z ]*PRIVATE KEY-----|"
    r"(?i:api[_-]?key|password|secret)\s*[:=]\s*\S{6,})"
)

_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


class ValidationError(ValueError):
    """Raised with a message that is safe to show to the user."""


# ------------------------------------------------------------------ text cleaning

def clean_text(s, max_len: int) -> str:
    """Normalise unicode, drop control/invisible characters, collapse whitespace, cap length."""
    s = unicodedata.normalize("NFKC", str(s))
    s = "".join(ch for ch in s if unicodedata.category(ch) not in ("Cf", "Co", "Cs"))  # zero-width etc.
    s = _CONTROL_RE.sub(" ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s[:max_len]


def sanitize_building_name(name) -> str:
    """Keep letters (any language), digits, space and - _ . & ( ) only."""
    s = clean_text(name, MAX_BUILDING_NAME * 2)
    s = re.sub(r"[^\w\s\-.&()]", "", s, flags=re.UNICODE).strip()
    return s[:MAX_BUILDING_NAME] or "Unnamed"


def sanitize_question(q) -> tuple[str, bool, str]:
    """Returns (clean_question, allowed, reason). allowed=False means do not send to the LLM."""
    cleaned = clean_text(q, MAX_QUESTION_CHARS + 1)
    if not cleaned:
        return "", False, "Empty question."
    if len(cleaned) > MAX_QUESTION_CHARS:
        return cleaned[:MAX_QUESTION_CHARS], False, f"Question is too long (limit {MAX_QUESTION_CHARS} characters)."
    if _INJECTION_RE.search(cleaned):
        return cleaned, False, ("This question looks like an attempt to change the assistant's instructions "
                                "or reveal hidden information, so it was blocked. Ask about your energy data instead.")
    return cleaned, True, ""


def scrub_output(text: str) -> str:
    """Remove anything that looks like a key or password from AI text before showing it."""
    return _SECRET_RE.sub("[removed]", text or "")


def sanitize_facts(obj):
    """Recursively clean every string in the facts dict (building names come from user files)."""
    if isinstance(obj, dict):
        return {clean_text(k, 60): sanitize_facts(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_facts(v) for v in obj]
    if isinstance(obj, str):
        return clean_text(obj, MAX_FACT_STRING)
    return obj


# ------------------------------------------------------------------ CSV validation

def validate_upload(data: bytes, filename: str = "") -> None:
    """Cheap checks on the raw bytes BEFORE parsing. Raises ValidationError."""
    if not data:
        raise ValidationError("The file is empty.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise ValidationError(f"File is too large ({len(data) / 1e6:.1f} MB). The limit is "
                              f"{MAX_UPLOAD_BYTES // (1024 * 1024)} MB.")
    if filename and not filename.lower().endswith(".csv"):
        raise ValidationError("Only .csv files are accepted.")
    if b"\x00" in data[:4096]:
        raise ValidationError("This does not look like a text CSV file.")
    head = data[:4096].decode("utf-8", errors="ignore").lower()
    first_line = head.splitlines()[0] if head.splitlines() else ""
    missing = [c for c in REQUIRED_COLUMNS if c not in first_line]
    if missing:
        raise ValidationError("Missing required column(s): " + ", ".join(missing)
                              + ". The first row must contain: timestamp, building, kwh.")


def validate_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Checks on the parsed data. Cleans building names. Raises ValidationError."""
    if df.empty:
        raise ValidationError("No valid rows were found in the file.")
    if len(df) > MAX_ROWS:
        raise ValidationError(f"Too many rows ({len(df):,}). The limit is {MAX_ROWS:,}.")
    out = df.copy()
    out["building"] = out["building"].map(sanitize_building_name)
    if out["building"].nunique() > MAX_BUILDINGS:
        raise ValidationError(f"Too many buildings ({out['building'].nunique()}). The limit is {MAX_BUILDINGS}.")
    if (out["kwh"] < 0).any():
        raise ValidationError("Negative kWh values found. Consumption cannot be negative.")
    if not pd.api.types.is_numeric_dtype(out["kwh"]):
        raise ValidationError("The kwh column must be numeric.")
    if out["kwh"].max() > 1e7:
        raise ValidationError("A kWh value is unrealistically large (> 10,000,000 per hour). Check the units.")
    return out