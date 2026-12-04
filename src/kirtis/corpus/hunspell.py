"""Expand a Hunspell dictionary into word forms with their lemma and morphological tags.

Written for the Lithuanian DML6 Hunspell dictionary (CLARIN-LT, handle 20.500.11821/36), whose affix
rules carry a morphological description of every form they generate. Supported subset of Hunspell:
`FLAG num` and single-character flags, `AF` flag aliases, `AM` morphology aliases, `SFX`/`PFX` rules
with conditions, twofold suffixes (a suffix whose continuation class adds a second suffix),
`NEEDAFFIX`, `CIRCUMFIX` and `FULLSTRIP`. Compounding is not supported.

Pure Python, no third-party dependencies.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple


class WordForm(NamedTuple):
    """One generated form. `tags` are the `is:` values of the stem and of each affix, in order."""

    form: str
    lemma: str
    pos: str
    tags: tuple[str, ...]


@dataclass(frozen=True)
class AffixRule:
    strip: str
    add: str
    cont: frozenset[str]
    cond: re.Pattern[str] | None  # None: applies to every word
    morph: tuple[str, ...]


@dataclass(frozen=True)
class DictEntry:
    word: str
    flags: frozenset[str]
    morph: tuple[str, ...]


def _field(morph: Iterable[str], key: str) -> tuple[str, ...]:
    prefix = key + ":"
    return tuple(m[len(prefix) :] for m in morph if m.startswith(prefix))


class HunspellDictionary:
    """A parsed `.aff` file plus the entries of a `.dic` file."""

    def __init__(self, aff_text: str, dic_text: str = "") -> None:
        self.flag_mode = "char"
        self.needaffix: str | None = None
        self.circumfix: str | None = None
        self.fullstrip = False
        self.flag_aliases: list[frozenset[str]] = []
        self.morph_aliases: list[tuple[str, ...]] = []
        self.suffixes: dict[str, list[AffixRule]] = {}
        self.prefixes: dict[str, list[AffixRule]] = {}
        self.unsupported_depth = 0
        self._parse_aff(aff_text)
        self.entries: list[DictEntry] = list(self._parse_dic(dic_text)) if dic_text else []

    @classmethod
    def load(cls, aff_path: Path, dic_path: Path) -> HunspellDictionary:
        return cls(aff_path.read_text(encoding="utf-8"), dic_path.read_text(encoding="utf-8"))

    # ------------------------------------------------------------------ parsing

    def _flags(self, raw: str) -> frozenset[str]:
        if not raw:
            return frozenset()
        if self.flag_mode == "num":
            return frozenset(f for f in raw.split(",") if f)
        return frozenset(raw)

    def _flag_field(self, raw: str) -> frozenset[str]:
        """Flags after a `/`: an `AF` alias index when aliases are defined, else literal flags."""
        if self.flag_aliases and raw.isdigit():
            idx = int(raw)
            return self.flag_aliases[idx - 1] if 1 <= idx <= len(self.flag_aliases) else frozenset()
        return self._flags(raw)

    def _morph_field(self, parts: list[str]) -> tuple[str, ...]:
        if len(parts) == 1 and parts[0].isdigit() and self.morph_aliases:
            idx = int(parts[0])
            return self.morph_aliases[idx - 1] if 1 <= idx <= len(self.morph_aliases) else ()
        return tuple(parts)

    def _parse_aff(self, text: str) -> None:
        af_seen = am_seen = False
        for raw in text.splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            head = parts[0]
            if head == "FLAG" and len(parts) > 1:
                self.flag_mode = "num" if parts[1] == "num" else "char"
            elif head == "NEEDAFFIX" and len(parts) > 1:
                self.needaffix = parts[1]
            elif head == "CIRCUMFIX" and len(parts) > 1:
                self.circumfix = parts[1]
            elif head == "FULLSTRIP":
                self.fullstrip = True
            elif head == "AF" and len(parts) > 1:
                if not af_seen:
                    af_seen = True  # first line is the count
                else:
                    self.flag_aliases.append(self._flags(parts[1]))
            elif head == "AM" and len(parts) > 1:
                if not am_seen:
                    am_seen = True
                else:
                    self.morph_aliases.append(tuple(p for p in parts[1:] if not p.startswith("#")))
            elif head in ("SFX", "PFX") and len(parts) >= 4:
                if len(parts) == 4 and parts[2] in ("Y", "N") and parts[3].isdigit():
                    continue  # rule-group header
                self._add_rule(head, parts)

    def _add_rule(self, kind: str, parts: list[str]) -> None:
        flag = parts[1]
        strip = "" if parts[2] == "0" else parts[2]
        add_raw, _, cont_raw = parts[3].partition("/")
        add = "" if add_raw == "0" else add_raw
        cond_raw = parts[4] if len(parts) > 4 else "."
        morph = self._morph_field(parts[5:]) if len(parts) > 5 else ()
        cond: re.Pattern[str] | None
        if cond_raw == ".":
            cond = None
        elif kind == "SFX":
            cond = re.compile(f"(?:{cond_raw})$")
        else:
            cond = re.compile(f"^(?:{cond_raw})")
        rule = AffixRule(strip=strip, add=add, cont=self._flag_field(cont_raw), cond=cond, morph=morph)
        (self.suffixes if kind == "SFX" else self.prefixes).setdefault(flag, []).append(rule)

    def _parse_dic(self, text: str) -> Iterator[DictEntry]:
        lines = text.splitlines()
        if lines and lines[0].strip().isdigit():
            lines = lines[1:]
        for raw in lines:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            word, _, flag_raw = parts[0].partition("/")
            if not word:
                continue
            yield DictEntry(word=word, flags=self._flag_field(flag_raw), morph=self._morph_field(parts[1:]))

    # --------------------------------------------------------------- generation

    def _suffixed(self, word: str, rule: AffixRule) -> str | None:
        if rule.strip and not word.endswith(rule.strip):
            return None
        if rule.cond is not None and not rule.cond.search(word):
            return None
        stem = word[: len(word) - len(rule.strip)] if rule.strip else word
        if not stem and not self.fullstrip:
            return None
        return stem + rule.add

    def _prefixed(self, word: str, rule: AffixRule) -> str | None:
        if rule.strip and not word.startswith(rule.strip):
            return None
        if rule.cond is not None and not rule.cond.search(word):
            return None
        return rule.add + word[len(rule.strip) :]

    def expand_entry(self, entry: DictEntry) -> Iterator[WordForm]:
        """Every form of one dictionary entry, each `(form, tags)` pair once."""
        pos = (_field(entry.morph, "po") or ("",))[0]
        stem_tags = _field(entry.morph, "is")
        seen: set[tuple[str, tuple[str, ...]]] = set()

        def emit(form: str, tags: tuple[str, ...]) -> Iterator[WordForm]:
            key = (form, tags)
            if key not in seen:
                seen.add(key)
                yield WordForm(form, entry.word, pos, tags)

        if self.needaffix is None or self.needaffix not in entry.flags:
            yield from emit(entry.word, stem_tags)

        stem_prefixes = [r for f in entry.flags for r in self.prefixes.get(f, ())]
        for prule in stem_prefixes:
            pform = self._prefixed(entry.word, prule)
            if pform is not None and (self.needaffix is None or self.needaffix not in entry.flags):
                yield from emit(pform, stem_tags + _field(prule.morph, "is"))

        for flag in entry.flags:
            for rule in self.suffixes.get(flag, ()):
                form1 = self._suffixed(entry.word, rule)
                if form1 is None:
                    continue
                tags1 = stem_tags + _field(rule.morph, "is")
                cont = rule.cont
                if self.circumfix is not None and self.circumfix in cont:
                    # Valid only together with a circumfix prefix from the continuation class.
                    for pflag in cont:
                        for prule in self.prefixes.get(pflag, ()):
                            if self.circumfix in prule.cont:
                                pform = self._prefixed(form1, prule)
                                if pform is not None:
                                    yield from emit(pform, tags1 + _field(prule.morph, "is"))
                    continue
                if self.needaffix is None or self.needaffix not in cont:
                    yield from emit(form1, tags1)
                    for prule in stem_prefixes:
                        pform = self._prefixed(form1, prule)
                        if pform is not None:
                            yield from emit(pform, tags1 + _field(prule.morph, "is"))
                for flag2 in cont:
                    for rule2 in self.suffixes.get(flag2, ()):
                        form2 = self._suffixed(form1, rule2)
                        if form2 is None:
                            continue
                        if self.needaffix is not None and self.needaffix in rule2.cont:
                            self.unsupported_depth += 1  # a third suffix level is not generated
                            continue
                        yield from emit(form2, tags1 + _field(rule2.morph, "is"))

    def expand(self) -> Iterator[WordForm]:
        for entry in self.entries:
            yield from self.expand_entry(entry)
