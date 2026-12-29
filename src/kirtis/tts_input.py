"""Accent-preserving model inputs for Lithuanian pronunciation records."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

_ACCENT_TOKENS = {"acute": "<acute>", "circumflex": "<circumflex>", "short": "<short>"}
_SYLLABLE = "<syllable>"
_WHITESPACE = re.compile(r"\s+")
_PIPER_TOKENS = {"<acute>": "\ue100", "<circumflex>": "\ue101", "<short>": "\ue102", _SYLLABLE: "\ue103"}


def phone_tokens(record: Mapping[str, Any]) -> tuple[str, ...]:
    """Turn a pronunciation record into IPA symbols and explicit accent tokens.

    An accent token replaces the IPA primary-stress mark immediately before
    its syllable. Syllable boundaries and sentence periods stay distinct.
    Numbers and other tokens without IPA must be expanded upstream.
    """
    text: str = record["normalized_text"]
    result: list[str] = []
    end = 0
    for word in record["tokens"]:
        start, stop, ipa = word["start"], word["end"], word["ipa"]
        if not (end <= start < stop <= len(text) and text[start:stop] == word["text"]):
            raise ValueError(f"Invalid pronunciation offsets at {start}")
        result.extend(_WHITESPACE.sub(" ", text[end:start]))
        end = stop
        if not ipa:
            raise ValueError(f"Missing IPA at {start}: {word['text']}")
        accent = word["accent"]
        if (accent is not None and accent not in _ACCENT_TOKENS) or ipa.count("ˈ") != int(
            accent is not None
        ):
            raise ValueError(f"Inconsistent IPA stress at {start}: {word['text']}")
        for char in ipa:
            if char == "ˈ":
                result.append(_ACCENT_TOKENS[accent])
            else:
                result.append(_SYLLABLE if char == "." else char)
    result.extend(_WHITESPACE.sub(" ", text[end:]))
    return tuple(result)


def piper_phonemes(record: Mapping[str, Any]) -> str:
    """Encode the special tokens as four Private Use Area codepoints for Piper."""
    return "".join(_PIPER_TOKENS.get(symbol, symbol) for symbol in phone_tokens(record))
