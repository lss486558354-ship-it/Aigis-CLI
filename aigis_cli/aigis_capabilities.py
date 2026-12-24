"""Locale helpers for the Aigis CLI Agent."""

from __future__ import annotations


def parse_ui_locale(value: object | None) -> str | None:
    """Map a locale tag to one of the two supported languages."""
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized.startswith("zh"):
            return "zh-CN"
        if normalized.startswith("en"):
            return "en-US"
    return None


def normalize_ui_locale(value: object | None) -> str:
    """Return a supported UI locale, defaulting to Simplified Chinese."""
    return parse_ui_locale(value) or "zh-CN"
