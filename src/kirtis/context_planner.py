"""Resolve a contextual accent before converting Kirtis output to phones."""

from __future__ import annotations

import re
from dataclasses import dataclass

from .phonology import match_case, normalize_kirtis, strip_kirtis


@dataclass(frozen=True)
class Decision:
    index: int
    original: str
    marked: str
    reason: str
    pos: str
    features: str


def _features(raw):
    return dict(item.split("=", 1) for item in raw.split("|") if "=" in item)


def plan_sentence(text, marked, tags, lexicon, *, locked=()):
    """Accept aligned Stanza triples and one predicted marked form per word.

    Caller-supplied stress overrides must be locked by zero-based word index.
    Preserve the predictor when evidence is insufficient or conflicting.
    """
    matches = list(re.finditer(r"\w+", text))
    words = [m.group().lower() for m in matches]
    if not len(words) == len(marked) == len(tags):
        raise ValueError("Unaligned sentence, predictions or morphology")
    decisions = []
    for i, (w, old, (surface, pos, attrs)) in enumerate(zip(words, marked, tags, strict=True)):
        if surface.lower() != w or strip_kirtis(old).lower() != w:
            raise ValueError(f"Unaligned token {i}")
        default = Decision(i, old, old, "preserved", pos, attrs)
        decisions.append(default)
        if i in locked:
            continue
        variants = (lexicon.lookup(w) or {}).get("variants", [])
        if not variants:
            continue
        feats = _features(attrs)
        before = words[:i]
        after = words[i + 1 :]
        gap = text[matches[i].end() : matches[i + 1].start()] if after else ""
        following = tags[i + 1] if after and not gap.strip() else None
        wanted = {pos}
        reason = "agreement"
        keys = ("Case", "Number", "Gender")
        if (
            w in {"aukštą", "aukštas"}
            and (not following or following[1] not in {"NOUN", "PROPN"})
            and (
                before
                and (
                    re.fullmatch(
                        r"(pirm|antr|treči|ketvirt|penkt|šešt|septint|aštunt|devint|dešimt)(ą|as)",
                        before[-1],
                    )
                    or before[-2:] == ["paskutinis", "jo"]
                )
            )
        ):
            wanted = {"NOUN"}
            feats = {"Case": "Acc" if w == "aukštą" else "Nom", "Number": "Sing", "Gender": "Masc"}
            reason = "ordinal floor"
        elif w == "kitos" and before[-2:] == ["viena", "po"]:
            wanted = {"PRON"}
            feats = {"Case": "Gen", "Number": "Sing", "Gender": "Fem"}
            reason = "reciprocal genitive"
        elif (
            w == "girdi"
            and before
            and before[-1] == "ar"
            and text.endswith("?")
            and (
                "tu" in before
                or (
                    len(before) > 1
                    and before[-2].endswith("e")
                    and "," in text[matches[i - 2].end() : matches[i - 1].start()]
                )
            )
        ):
            wanted = {"VERB"}
            feats = {"Person": "2", "VerbForm": "Fin"}
            keys = ("Person", "VerbForm")
            reason = "direct address"
        elif (
            pos in {"DET", "PRON", "ADJ", "NUM"}
            and following
            and following[1] in {"NOUN", "PROPN", "ADJ", "PUNCT"}
        ):
            if pos in {"DET", "PRON"}:
                wanted = {"PRON", "DET"}
            if pos == "NUM" and feats.get("NumType") == "Ord":
                wanted = {"ADJ", "NUM"}
            other = _features(following[2])
            if following[1] == "NOUN":
                head = lexicon.lookup(following[0]) or {}
                signatures = [(u, a) for v in head.get("variants", []) for u, a, _ in v["sigs"]]
                if signatures and not any(u == "NOUN" for u, _ in signatures):
                    continue
                for k in keys:
                    vals = {a[k] for u, a in signatures if u == "NOUN" and k in a}
                    if len(vals) == 1 and k in other and other[k] not in vals:
                        if k == "Case" and vals == {"Gen"} and before[-1:] == ["nėra"]:
                            other["Case"] = feats["Case"] = "Gen"
                            if {a.get("Number") for u, a in signatures if u == "NOUN"} == {"Sing"}:
                                other["Number"] = feats["Number"] = "Sing"
                        else:
                            other[k] = "conflict"
            if any(k in other and k in feats and other[k] != feats[k] for k in keys):
                continue
            if following[1] == "PUNCT" and not following[0].endswith(("ė", "a")):
                continue
        elif pos == "NOUN" and feats.get("Case") == "Nom" and feats.get("Number") == "Plur":
            if i and "Polarity=Neg" in tags[i - 1][2]:
                continue
            has_verb = any(p == "VERB" and "VerbForm=Fin" in f for _, p, f in tags)
            for prior in before[-2:]:
                sigs = {
                    u
                    for v in (lexicon.lookup(prior) or {}).get("variants", [])
                    for u, _, _ in v["sigs"]
                }
                has_verb |= sigs == {"VERB"}
            if not has_verb:
                continue
            reason = "plural subject"
        elif len(variants) == 1 and (pos == "PROPN" or (pos == "NOUN" and before[-1:] == ["iš"])):
            wanted = {"PROPN"}
            reason = "proper noun"
        elif len(variants) == 1 and pos == "VERB" and feats.get("VerbForm") == "Fin":
            keys = ("Tense", "Person", "VerbForm")
            reason = "finite verb"
        else:
            continue
        options = {}
        for variant in variants:
            for upos, sig, _ in variant["sigs"]:
                if upos not in wanted or any(
                    k in feats and k in sig and feats[k] != sig[k] for k in keys
                ):
                    continue
                if sum(k in feats and k in sig for k in keys) < 2:
                    continue
                options[normalize_kirtis(variant["form"].lower())] = (variant, upos)
        if len(options) != 1:
            continue
        form, (variant, upos) = next(iter(options.items()))
        if variant["count"] < 3 or form == normalize_kirtis(old.lower()) or strip_kirtis(form) != w:
            continue
        decisions[-1] = Decision(
            i,
            old,
            match_case(old, form),
            reason,
            upos,
            "|".join(f"{k}={v}" for k, v in feats.items()),
        )
    return decisions


def planned_record(text, marked, tags, lexicon, *, locked=()):
    """Build the standard TTS record and retain an auditable decision per word."""
    from .tts import pronunciation_record

    decisions = plan_sentence(text, marked, tags, lexicon, locked=locked)
    sequence = iter(decisions)
    annotated = re.sub(r"\w+", lambda m: match_case(m.group(), next(sequence).marked.lower()), text)
    return pronunciation_record(text, annotated, source="kirtis"), decisions
