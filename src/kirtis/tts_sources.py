"""Resolve pronunciation from attested corpus and lexicon candidates."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from typing import Any

from .engine import LEXICAL_HOMOGRAPHS_PATH, load_lexical_homographs
from .morphology import HOMOGRAPH_PARADIGMS
from .phonology import WORD_OR_NUM_RE, apply_stress, stress_of, strip_kirtis, word_key
from .tts import pronunciation_record

Stress = tuple[int, str]


class SourcePronunciations:
    """Collect relevant candidates only, with sentence evidence before bare-word evidence."""

    def __init__(self, texts: Iterable[str]) -> None:
        self.contexts = {
            strip_kirtis(text).casefold() for text in texts
        }
        self.vocab = {word_key(word) for text in self.contexts for word in WORD_OR_NUM_RE.findall(text)}
        # A bare-word source cannot tell the readings of these apart
        self.homographs = HOMOGRAPH_PARADIGMS.keys() | load_lexical_homographs(LEXICAL_HOMOGRAPHS_PATH).keys()
        self.by_context: dict[tuple[str, int], dict[Stress, set[str]]] = defaultdict(dict)
        self.by_word: dict[str, dict[Stress, set[str]]] = defaultdict(dict)

    def add(self, record: dict[str, Any], *, contextual: bool) -> None:
        context = record["normalized_text"].casefold()
        for index, token in enumerate(record["tokens"]):
            key = word_key(token["text"])
            if key not in self.vocab:
                continue
            stress = stress_of(token["accented"])
            if stress is None or token.get("stress_status", "marked") != "marked":
                continue
            source = token["provenance"]
            self.by_word[key].setdefault(stress, set()).add(source)
            if contextual and context in self.contexts:
                self.by_context[context, index].setdefault(stress, set()).add(source)

    def resolve(self, text: str, *, utterance_id: str | None = None) -> dict[str, Any]:
        plain = strip_kirtis(text)
        context = plain.casefold()
        pieces = []
        sources = []
        offset = 0
        for index, match in enumerate(WORD_OR_NUM_RE.finditer(plain)):
            word = match.group()
            key = word_key(word)
            context_votes = self.by_context.get((context, index), {})
            word_votes = self.by_word.get(key, {}) if key not in self.homographs else {}
            votes = context_votes or word_votes
            if len(votes) == 1:
                stress, observed = next(iter(votes.items()))
                form = apply_stress(word, *stress)
                origin = "source_context:" if context_votes else "source_word_candidate:"
                source = origin + ",".join(sorted(observed))
            else:
                form, source = word, "source_unknown"
            pieces.extend([plain[offset:match.start()], form])
            sources.append(source)
            offset = match.end()
        pieces.append(plain[offset:])
        record = pronunciation_record(
            plain, "".join(pieces), source="source_unknown", original_text=text,
            utterance_id=utterance_id,
        )
        for token, source in zip(record["tokens"], sources, strict=True):
            token["provenance"] = source
        return record
