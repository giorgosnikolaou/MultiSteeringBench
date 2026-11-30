"""Deterministic serialization and hashing helpers."""

from __future__ import annotations

import hashlib
import json
import unicodedata


def canonical_json(value: object) -> str:
    """Serialize a JSON-compatible value deterministically."""

    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_text(value: str) -> str:
    """Return the lowercase SHA-256 digest for UTF-8 text."""

    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def normalize_prompt(prompt: str) -> str:
    """Apply the conservative normalization used by candidate and runtime identities."""
    normalized_lines = prompt.replace("\r\n", "\n").replace("\r", "\n")
    return unicodedata.normalize("NFC", normalized_lines).strip()


def compute_content_hash(prompt: str) -> str:
    """Derive an internal prompt ID using the existing persisted identity format."""
    return f"sha256:{sha256_text(normalize_prompt(prompt))}"


__all__ = ["canonical_json", "sha256_text", "normalize_prompt", "compute_content_hash"]
