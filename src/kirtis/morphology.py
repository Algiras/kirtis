"""Lithuanian morphological paradigm disambiguation and 328k SQLite lexicon reader."""

from __future__ import annotations

import heapq
import json
import math
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

try:
    import sqlite3
except ImportError:  # pragma: no cover - Pyodide / minimal WebAssembly Python
    sqlite3 = None  # type: ignore[assignment]

from .phonology import (
    ACUTE,
    GRAVE,
    match_case,
    stress_of,
    valid_stress_cell,
    word_key,
)


def default_cache_dir() -> Path:
    """Default cache root (`$KIRTIS_HOME` or `~/.cache/kirtis`)."""
    env = (os.getenv("KIRTIS_HOME") or "").strip()
    if env:
        return Path(env).expanduser()
    return Path.home() / ".cache" / "kirtis"


def resolve_lexicon_db(path: str | Path | None = None) -> Path:
    """Resolve SQLite morphological lexicon path from explicit arg, `$KIRTIS_LEXICON_DB`, or cache."""
    if path is not None:
        return Path(path).expanduser()
    env = (os.getenv("KIRTIS_LEXICON_DB") or "").strip()
    if env:
        return Path(env).expanduser()
    return default_cache_dir() / "lt_morph_lexicon.sqlite"


def parse_pos_label(label: str) -> tuple[str, dict[str, str]]:
    """Parse LitLat-BERT morphological tag string `UPOS|Key=Val|...`."""
    parts = str(label or "X").split("|")
    upos = parts[0] or "X"
    feats: dict[str, str] = {}
    for item in parts[1:]:
        if "=" in item:
            k, v = item.split("=", 1)
            if k and v:
                feats[k] = v
    return upos, feats


@dataclass(frozen=True)
class ParadigmCandidate:
    """Stressed candidate form restricted to a grammatical paradigm role."""

    form: str
    upos: tuple[str, ...]
    feats: dict[str, tuple[str, ...]]
    meaning: str


HOMOGRAPH_PARADIGMS: dict[str, list[ParadigmCandidate]] = {
    "kalbos": [
        ParadigmCandidate("kalbõs", ("NOUN",), {"Case": ("Gen",), "Number": ("Sing",)}, "vns. kilm. (ko? kalbos)"),
        ParadigmCandidate("kal̃bos", ("NOUN",), {"Case": ("Nom", "Voc"), "Number": ("Plur",)}, "dgs. vard. (kas? kalbos)"),
    ],
    "namo": [
        ParadigmCandidate("nãmo", ("NOUN",), {"Case": ("Gen",)}, "daikt. vns. kilm. (namas)"),
        ParadigmCandidate("namõ", ("ADV",), {}, "prieveiksmis (link namų)"),
    ],
    "mano": [
        ParadigmCandidate("màno", ("PRON", "DET"), {}, "įvardis (mano)"),
        ParadigmCandidate("mãno", ("VERB",), {}, "veiksm. (manyti)"),
    ],
    "sūnus": [
        ParadigmCandidate("sūnùs", ("NOUN",), {"Case": ("Nom",), "Number": ("Sing",)}, "vns. vard. (kas? sūnus)"),
        ParadigmCandidate("sū́nus", ("NOUN",), {"Case": ("Acc",), "Number": ("Plur",)}, "dgs. gal. (ką? sūnus)"),
    ],
    "kasa": [
        ParadigmCandidate("kasà", ("NOUN",), {}, "daikt. (kasa)"),
        ParadigmCandidate("kãsa", ("VERB",), {}, "veiksm. (kasti)"),
    ],
    "žiemos": [
        ParadigmCandidate("žiemõs", ("NOUN",), {"Case": ("Gen",), "Number": ("Sing",)}, "vns. kilm."),
        ParadigmCandidate("žiẽmos", ("NOUN",), {"Case": ("Nom", "Voc"), "Number": ("Plur",)}, "dgs. vard."),
    ],
    "galvos": [
        ParadigmCandidate("galvõs", ("NOUN",), {"Case": ("Gen",), "Number": ("Sing",)}, "vns. kilm."),
        ParadigmCandidate("gálvos", ("NOUN",), {"Case": ("Nom", "Voc"), "Number": ("Plur",)}, "dgs. vard."),
    ],
    "gėlė": [
        ParadigmCandidate("gėlė̃", ("NOUN",), {}, "daikt. (gėlė)"),
        ParadigmCandidate("gė́lė", ("VERB",), {}, "veiksm. (gelti)"),
    ],
    "keli": [
        ParadigmCandidate("kelì", ("DET", "PRON", "NUM"), {}, "įvardis / skaitv."),
        ParadigmCandidate("kẽli", ("VERB",), {}, "veiksm. (kelti)"),
    ],
    "mama": [
        ParadigmCandidate("mamà", ("NOUN",), {"Case": ("Nom",)}, "vns. vard."),
        ParadigmCandidate("mãma", ("NOUN",), {"Case": ("Voc",)}, "šauksm."),
    ],
    "tėti": [
        ParadigmCandidate("tėti", ("NOUN",), {"Case": ("Voc",)}, "šauksm."),
    ],
    "šakos": [
        ParadigmCandidate("šakõs", ("NOUN",), {"Case": ("Gen",), "Number": ("Sing",)}, "vns. kilm."),
        ParadigmCandidate("šãkos", ("NOUN",), {"Case": ("Nom", "Voc"), "Number": ("Plur",)}, "dgs. vard."),
    ],
    "rankos": [
        ParadigmCandidate("rañkos", ("NOUN",), {"Case": ("Nom", "Voc"), "Number": ("Plur",)}, "dgs. vard."),
        ParadigmCandidate("rañkos", ("NOUN",), {"Case": ("Gen",), "Number": ("Sing",)}, "vns. kilm."),
    ],
    "dienos": [
        ParadigmCandidate("dienõs", ("NOUN",), {"Case": ("Gen",), "Number": ("Sing",)}, "vns. kilm."),
        ParadigmCandidate("diẽnos", ("NOUN",), {"Case": ("Nom", "Voc"), "Number": ("Plur",)}, "dgs. vard."),
    ],
    "naktys": [
        ParadigmCandidate("nãktys", ("NOUN",), {"Number": ("Plur",)}, "dgs. vard."),
    ],
    "vaikai": [
        ParadigmCandidate("vaikaĩ", ("NOUN",), {"Case": ("Nom", "Voc"), "Number": ("Plur",)}, "dgs. vard."),
    ],
    "vaišių": [
        ParadigmCandidate("váišių", ("NOUN",), {"Case": ("Gen",), "Number": ("Plur",)}, "dgs. kilm."),
    ],
    "šventinių": [
        ParadigmCandidate("šveñtinių", ("ADJ",), {"Case": ("Gen",), "Number": ("Plur",)}, "dgs. kilm."),
    ],
    "yra": [
        ParadigmCandidate("yrà", ("AUX", "VERB"), {}, "būti (3 asm.)"),
    ],
    "aukštas": [
        ParadigmCandidate("áukštas", ("ADJ",), {}, "būdv. (aukštas kalnas)"),
        ParadigmCandidate("aũkštas", ("NOUN",), {}, "daikt. (namo aukštas)"),
    ],
    "visos": [
        ParadigmCandidate("visõs", ("PRON", "DET"), {"Case": ("Gen",), "Number": ("Sing",)}, "vns. kilm."),
        ParadigmCandidate("vìsos", ("PRON", "DET"), {"Case": ("Nom", "Voc"), "Number": ("Plur",)}, "dgs. vard."),
    ],
    "kitos": [
        ParadigmCandidate("kitõs", ("PRON", "DET", "ADJ"), {"Case": ("Gen",), "Number": ("Sing",)}, "vns. kilm."),
        ParadigmCandidate("kìtos", ("PRON", "DET", "ADJ"), {"Case": ("Nom", "Voc"), "Number": ("Plur",)}, "dgs. vard."),
    ],
    "tokios": [
        ParadigmCandidate("tokiõs", ("PRON", "DET"), {"Case": ("Gen",), "Number": ("Sing",)}, "vns. kilm."),
        ParadigmCandidate("tókios", ("PRON", "DET"), {"Case": ("Nom", "Voc"), "Number": ("Plur",)}, "dgs. vard."),
    ],
    "naujos": [
        ParadigmCandidate("naujõs", ("ADJ",), {"Case": ("Gen",), "Number": ("Sing",)}, "vns. kilm."),
        ParadigmCandidate("naũjos", ("ADJ",), {"Case": ("Nom", "Voc"), "Number": ("Plur",)}, "dgs. vard."),
    ],
    "senos": [
        ParadigmCandidate("senõs", ("ADJ",), {"Case": ("Gen",), "Number": ("Sing",)}, "vns. kilm."),
        ParadigmCandidate("sẽnos", ("ADJ",), {"Case": ("Nom", "Voc"), "Number": ("Plur",)}, "dgs. vard."),
    ],
    # Readings the compiled lexicon lacks or the models lose in context; forms from Wiktionary's
    # tables, headwords and accent classes from LKŽ
    "vienos": [
        ParadigmCandidate("vienõs", ("ADJ", "NUM", "PRON", "DET"), {"Case": ("Gen",), "Number": ("Sing",)}, "vns. kilm."),
        ParadigmCandidate("víenos", ("ADJ", "NUM", "PRON", "DET"), {"Case": ("Nom", "Voc"), "Number": ("Plur",)}, "dgs. vard."),
        # Víena (1), the city: https://lt.wikipedia.org/wiki/Viena (cites PVŽ)
        ParadigmCandidate("víenos", ("PROPN",), {"Case": ("Gen",)}, "Viena (miestas), kilm."),
    ],
    "slogos": [
        ParadigmCandidate("slogõs", ("NOUN",), {"Case": ("Gen",), "Number": ("Sing",)}, "vns. kilm."),
        ParadigmCandidate("slõgos", ("NOUN",), {"Case": ("Nom", "Voc"), "Number": ("Plur",)}, "dgs. vard."),
    ],
    "aukštuma": [
        ParadigmCandidate("aukštumà", ("NOUN",), {"Case": ("Nom",), "Number": ("Sing",)}, "vns. vard."),
        ParadigmCandidate("áukštuma", ("NOUN",), {"Case": ("Ins", "Voc"), "Number": ("Sing",)}, "vns. įnag."),
    ],
    "valdžios": [
        ParadigmCandidate("valdžiõs", ("NOUN",), {"Case": ("Gen",), "Number": ("Sing",)}, "vns. kilm."),
        ParadigmCandidate("val̃džios", ("NOUN",), {"Case": ("Nom", "Voc"), "Number": ("Plur",)}, "dgs. vard."),
    ],
    "naudos": [
        ParadigmCandidate("naudõs", ("NOUN",), {"Case": ("Gen",), "Number": ("Sing",)}, "daikt. vns. kilm."),
        ParadigmCandidate("náudos", ("NOUN",), {"Case": ("Nom", "Voc"), "Number": ("Plur",)}, "daikt. dgs. vard."),
        ParadigmCandidate("naudõs", ("VERB",), {}, "veiksm. (naudoti, būs. l.)"),
    ],
    "tikras": [
        ParadigmCandidate("tìkras", ("ADJ",), {"Case": ("Nom", "Voc"), "Number": ("Sing",)}, "vyr. g. vns. vard."),
        ParadigmCandidate("tikràs", ("ADJ",), {"Case": ("Acc",), "Number": ("Plur",)}, "mot. g. dgs. gal."),
    ],
    # báltai "Balts" (LKŽ: sm. pl. (1) DŽ) against the adjective báltas, -à (3).
    # Known limit: "white" used as a noun (chess: `baltų pranašumas`) is tagged NOUN and gets báltų.
    "baltų": [
        ParadigmCandidate("báltų", ("NOUN", "PROPN"), {"Case": ("Gen",), "Number": ("Plur",)}, "daikt. (baltai) dgs. kilm."),
        ParadigmCandidate("baltų̃", ("ADJ",), {"Case": ("Gen",), "Number": ("Plur",)}, "būdv. dgs. kilm."),
    ],
}

HIGH_IMPACT_FEATS = frozenset({"VerbForm", "Voice", "Case", "Number"})
OTHER_STRESS_FEATS = frozenset({"Gender", "Tense", "Mood", "Person", "Degree", "Reflex", "Definite"})
COMPAT_UPOS_GROUPS = (
    frozenset({"VERB", "AUX"}),
    frozenset({"PRON", "DET"}),
    frozenset({"NOUN", "PROPN"}),
)
REFLEXIVE_VERB_PREFIXES = ("apsi", "pasi", "nusi", "atsi", "susi", "prisi", "užsi", "išsi")


def _upos_compatible(u1: str, u2: str) -> bool:
    return u1 == u2 or any(u1 in grp and u2 in grp for grp in COMPAT_UPOS_GROUPS)


def reading_in_lexicon(variants: list[dict[str, Any]], upos: str, feats: dict[str, Any]) -> bool:
    """Whether nothing in the lexicon entry contradicts the tagged reading.

    Compares the part of speech and, for verbs, `VerbForm`: an entry seen only as the infinitive
    *supràsti* says nothing about the participle *suprastì*, and neither does a verb entry without
    `VerbForm`. Entries without a known part of speech (mostly names and rare words) always match.
    """
    known = [s for v in variants for s in v.get("sigs") or [] if s[0] not in ("X", "", None)]
    if not known:
        return True
    for sig_upos, sig_feats, *_ in [s for s in known if s[1]] or known:
        if not _upos_compatible(upos, str(sig_upos)):
            continue
        form = (sig_feats or {}).get("VerbForm")
        if form == feats.get("VerbForm") and (form or upos not in ("VERB", "AUX")):
            return True
    return False


def _softmax_floats(vals: list[float]) -> list[float]:
    if not vals:
        return []
    m = max(vals)
    exps = [math.exp(v - m) for v in vals]
    s = sum(exps) or 1.0
    return [e / s for e in exps]


def _dominant_morph_signature(sigs: list[Any]) -> tuple[str, tuple[tuple[str, str], ...]]:
    if not sigs:
        return ("X", ())
    top = max(sigs, key=lambda s: int(s[2]))
    upos = str(top[0])
    feats = dict(top[1])
    core = tuple(
        sorted(
            (k, str(feats[k]))
            for k in ("Case", "Number", "Gender", "VerbForm", "Voice", "Tense")
            if k in feats
        )
    )
    return (upos, core)


def has_distinguishable_morph(variants: list[dict[str, Any]]) -> bool:
    """True iff at least two attested stress variants differ in dominant UPOS/morphological features."""
    if len(variants) < 2:
        return False
    doms = {_dominant_morph_signature(v.get("sigs") or []) for v in variants[:4]}
    return len(doms) >= 2


def describe_pos_lt(upos: str, feats: dict[str, str]) -> str:
    """Short human-readable Lithuanian grammatical summary."""
    upos_lt = {
        "NOUN": "daiktavardis",
        "ADJ": "būdvardis",
        "VERB": "veiksmažodis",
        "ADV": "prieveiksmis",
        "PRON": "įvardis",
        "DET": "įvardis",
        "NUM": "skaitvardis",
        "ADP": "prielinksnis",
        "CCONJ": "jungtukas",
        "SCONJ": "jungtukas",
        "PART": "dalelytė",
        "INTJ": "jaustukas",
        "PROPN": "tikrinis dkt.",
    }.get(upos, upos)
    case_lt = {
        "Nom": "vard.",
        "Gen": "kilm.",
        "Dat": "naud.",
        "Acc": "gal.",
        "Ins": "įnag.",
        "Loc": "viet.",
        "Voc": "šauksm.",
    }.get(feats.get("Case", ""), "")
    num_lt = {"Sing": "vns.", "Plur": "dgs."}.get(feats.get("Number", ""), "")
    parts = [p for p in (upos_lt, num_lt, case_lt) if p]
    return " ".join(parts)


def score_morph_variants(
    word: str,
    variants: list[dict[str, Any]],
    parsed_labels: list[tuple[str, dict[str, str]]],
    pos_probs: list[float] | Any,
    *,
    top_k: int = 12,
) -> tuple[dict[tuple[int, str], float], list[dict[str, Any]], float, str | None]:
    """Soft UPOS + morphological feature scorer over attested SQLite paradigm variants.

    Pure-Python implementation supporting either list or array-like `pos_probs`.
    Returns `(cell_probs, ui_variants, top_prob, best_lemma)`.
    """
    if not variants:
        return {}, [], 0.0, None

    probs_seq = [float(x) for x in pos_probs]
    if not probs_seq or sum(probs_seq) <= 1e-6:
        return {}, [], 0.0, None

    k = min(top_k, len(parsed_labels), len(probs_seq))
    top_idx_vals = heapq.nlargest(k, enumerate(probs_seq), key=lambda item: item[1])
    top_sum = sum(p for _, p in top_idx_vals) or 1.0
    top_tags = [(parsed_labels[idx][0], parsed_labels[idx][1], p / top_sum) for idx, p in top_idx_vals]

    best_tag = top_tags[0] if top_tags else None
    if (
        best_tag is not None
        and best_tag[0] == "VERB"
        and best_tag[1].get("VerbForm") == "Part"
        and best_tag[1].get("Voice") == "Pass"
        and best_tag[1].get("Gender") == "Neut"
        and best_tag[2] >= 0.70
    ):
        has_neut_sig = any(
            isinstance(sig[1], dict) and sig[1].get("Gender") == "Neut"
            for var in variants
            for sig in (var.get("sigs") or [])
        )
        if not has_neut_sig:
            return {}, [], 0.0, None

    raw_scores: list[float] = []
    for var in variants:
        sigs = var.get("sigs") or []
        v_cnt = max(1, int(var.get("count") or 1))
        if not sigs:
            raw_scores.append(0.15 * math.log(1.0 + v_cnt))
            continue
        sig_total = max(1, sum(int(s[2]) for s in sigs))
        tag_weighted_score = 0.0
        for l_upos, l_feats, l_prob in top_tags:
            best_sig_sc = -6.0
            for sig in sigs:
                c_upos = str(sig[0])
                c_feats = sig[1] if isinstance(sig[1], dict) else {}
                scnt = max(1, int(sig[2]))
                if l_upos == c_upos:
                    sc = 3.0
                elif _upos_compatible(l_upos, c_upos):
                    sc = 1.5
                else:
                    sc = -3.0
                for fk in set(c_feats) & set(l_feats):
                    cv, lv = str(c_feats[fk]), str(l_feats[fk])
                    if fk in HIGH_IMPACT_FEATS:
                        sc += 2.5 if cv == lv else -3.5
                    elif fk in OTHER_STRESS_FEATS:
                        sc += 2.0 if cv == lv else -3.0
                if "VerbForm" in c_feats and "VerbForm" not in l_feats and l_upos in ("VERB", "AUX"):
                    sc -= 1.5
                sc += 0.15 * math.log(scnt / sig_total)
                if sc > best_sig_sc:
                    best_sig_sc = sc
            tag_weighted_score += l_prob * best_sig_sc
        raw_scores.append(tag_weighted_score + 0.15 * math.log(1.0 + v_cnt))

    norm_probs = _softmax_floats(raw_scores)
    ranked_vars = sorted(zip(variants, norm_probs, strict=False), key=lambda x: -x[1])

    cell_probs: dict[tuple[int, str], float] = {}
    ui_variants: list[dict[str, Any]] = []
    for var, prob in ranked_vars:
        st = stress_of(str(var["form"]))
        if st and valid_stress_cell(word, st[0], st[1]):
            cell_probs[st] = max(cell_probs.get(st, 0.0), prob)
        top_sig = max(var.get("sigs") or [["X", {}, 1]], key=lambda s: int(s[2]))
        meaning = describe_pos_lt(str(top_sig[0]), dict(top_sig[1])) or str(top_sig[0])
        ui_variants.append(
            {
                "kirtis": match_case(word, str(var["form"])),
                "meaning": meaning,
                "prob": round(prob, 4),
            }
        )

    best_lemma = str(ranked_vars[0][0].get("lemma") or word)
    return cell_probs, ui_variants, ranked_vars[0][1], best_lemma


def oov_morph_prior(word: str, upos: str, feats: dict[str, str], pos_conf: float) -> tuple[int, str] | None:
    """Productive Lithuanian 3rd/4th-paradigm passive participle ending rule (`-tì`, `-tà`, and prefix retraction)."""
    if pos_conf < 0.80 or upos != "VERB":
        return None
    if feats.get("VerbForm") != "Part" or feats.get("Voice") != "Pass":
        return None
    w = word_key(word)
    if len(w) < 5:
        return None
    stem = w[:-2]
    if stem.endswith(("y", "o", "uo", "au", "ė", "in")):
        return None
    # Masc Nom Pl passive participle: -tì (e.g. nuslėptì, iškeltì, suprastì)
    if w.endswith("ti") and feats.get("Case") == "Nom" and feats.get("Number") == "Plur":
        cell = (len(w) - 1, GRAVE)
        if valid_stress_cell(w, cell[0], cell[1]):
            return cell
    # Fem Nom Sg passive participle: -tà (e.g. pateiktà, paliktà)
    if (
        w.endswith("ta")
        and feats.get("Case") == "Nom"
        and feats.get("Gender") == "Fem"
        and feats.get("Number") == "Sing"
    ):
        cell = (len(w) - 1, GRAVE)
        if valid_stress_cell(w, cell[0], cell[1]):
            return cell
    # Neut prefixed non-reflexive passive participle: prefix-retracted stress (ìškelta, pàmiršta, pérkelta)
    # Reflexive stems (apsi-, pasi-, nusi-...) keep stress near/on the root (`apsisprę́sta`), not on `ap-`.
    if w.endswith("ta") and feats.get("Gender") == "Neut" and len(w) >= 6:
        if w.startswith(REFLEXIVE_VERB_PREFIXES):
            return None
        if any(v in stem[-3:] for v in ("ą", "ę", "į", "ų", "ū")):
            return None
        if w.startswith("per"):
            cell = (1, ACUTE)
            if valid_stress_cell(w, cell[0], cell[1]):
                return cell
        else:
            pref_vowel = {"iš": 0, "pa": 1, "nu": 1, "su": 1, "at": 0, "ap": 0, "pri": 2, "už": 0}
            for pref, vpos in pref_vowel.items():
                if w.startswith(pref):
                    cell = (vpos, GRAVE)
                    if valid_stress_cell(w, cell[0], cell[1]):
                        return cell
    return None


def resolve_homograph_by_morph(
    word: str,
    parsed_labels: list[tuple[str, dict[str, str]]],
    pos_probs: list[float] | Any,
) -> tuple[dict[tuple[int, str], float], list[dict[str, Any]], float]:
    """Score `HOMOGRAPH_PARADIGMS` candidates using LitLat's full 804-label probability distribution."""
    candidates = HOMOGRAPH_PARADIGMS.get(word_key(word))
    if not candidates:
        return {}, [], 0.0

    cand_masses: list[float] = []
    for cand in candidates:
        mass = 0.0
        has_feat_filter = bool(cand.feats)
        for idx, (upos, feats) in enumerate(parsed_labels):
            if cand.upos and upos not in cand.upos:
                continue
            if has_feat_filter:
                if any(feats.get(fk) not in allowed for fk, allowed in cand.feats.items()):
                    continue
            mass += float(pos_probs[idx])
        cand_masses.append(mass)

    total = sum(cand_masses)
    if total <= 1e-4:
        return {}, [], 0.0

    norm_masses = [m / total for m in cand_masses]
    cell_probs: dict[tuple[int, str], float] = {}
    variants: list[dict[str, Any]] = []
    for cand, prob in sorted(zip(candidates, norm_masses, strict=False), key=lambda x: -x[1]):
        st = stress_of(cand.form)
        if st:
            cell_probs[st] = max(cell_probs.get(st, 0.0), prob)
        variants.append(
            {
                "kirtis": match_case(word, cand.form),
                "meaning": cand.meaning,
                "prob": round(prob, 4),
            }
        )
    return cell_probs, variants, max(norm_masses)


_CACHE_MISS = object()


class MorphLexicon:
    """Fast read-only SQLite store of full-language Lithuanian word paradigms & homographs."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        self.db_path = resolve_lexicon_db(db_path)
        self._local = threading.local()
        self._lock = threading.Lock()
        self._conns: list[sqlite3.Connection] = []
        self._cache: dict[str, dict[str, Any] | None] = {}
        self._has_ending_rules: bool | None = None

    @property
    def available(self) -> bool:
        return sqlite3 is not None and self.db_path.is_file()

    def _ensure_conn(self) -> sqlite3.Connection | None:
        conn: sqlite3.Connection | None = getattr(self._local, "conn", None)
        if conn is not None:
            return conn
        if sqlite3 is None or not self.db_path.is_file():
            return None
        uri = f"{self.db_path.resolve().as_uri()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True)
        conn.row_factory = sqlite3.Row
        with self._lock:
            self._local.conn = conn
            self._conns.append(conn)
        return conn

    def close(self) -> None:
        with self._lock:
            for conn in self._conns:
                try:
                    conn.close()
                except Exception:
                    pass
            self._conns.clear()
            self._local = threading.local()

    def __enter__(self) -> MorphLexicon:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def lookup(self, word: str) -> dict[str, Any] | None:
        """Return `{is_homograph, default_form, variants, lemmas}` for `word`, or None."""
        key = word_key(word)
        if not key:
            return None
        with self._lock:
            cached = self._cache.get(key, _CACHE_MISS)
        if cached is not _CACHE_MISS:
            return cast("dict[str, Any] | None", cached)
        conn = self._ensure_conn()
        if conn is None:
            return None
        row = conn.execute(
            "SELECT is_homograph, total_count, default_form, default_lemma, variants_json FROM words WHERE word = ?",
            (key,),
        ).fetchone()
        if row is None:
            with self._lock:
                if len(self._cache) < 50_000:
                    self._cache[key] = None
            return None
        res = {
            "is_homograph": bool(row["is_homograph"]),
            "total_count": int(row["total_count"]),
            "default_form": str(row["default_form"]),
            "default_lemma": str(row["default_lemma"]),
            "variants": json.loads(row["variants_json"]),
        }
        with self._lock:
            if len(self._cache) < 50_000:
                self._cache[key] = res
        return res

    def ending_stress(self, word: str) -> tuple[tuple[int, str], float] | None:
        """Stress of an unknown word by its longest known ending that is legal for it, with the share
        of lexicon words that agree. None when the lexicon has no `ending_rules` table."""
        key = word_key(word)
        conn = self._ensure_conn()
        if not key or conn is None:
            return None
        if self._has_ending_rules is None:
            self._has_ending_rules = (
                conn.execute("SELECT 1 FROM sqlite_master WHERE name = 'ending_rules'").fetchone() is not None
            )
        if not self._has_ending_rules:
            return None
        endings = [key[i:] for i in range(len(key) + 1)][-32:]
        rows = conn.execute(
            "SELECT from_end, mark, share FROM ending_rules "
            f"WHERE ending IN ({','.join('?' * len(endings))}) ORDER BY length(ending) DESC",
            endings,
        )
        for from_end, mark, share in rows:
            pos = len(key) - int(from_end)
            if pos >= 0 and valid_stress_cell(key, pos, mark):
                return (pos, str(mark)), float(share)
        return None

    def homographs(self, *, limit: int = 50) -> list[dict[str, Any]]:
        """List sample attested stress-homographs stored in the SQLite lexicon."""
        conn = self._ensure_conn()
        if conn is None:
            return []
        rows = conn.execute(
            "SELECT word, total_count, default_form, default_lemma, variants_json "
            "FROM words WHERE is_homograph = 1 LIMIT ?",
            (int(limit),),
        ).fetchall()
        return [
            {
                "word": str(r["word"]),
                "total_count": int(r["total_count"]),
                "default_form": str(r["default_form"]),
                "default_lemma": str(r["default_lemma"]),
                "variants": json.loads(r["variants_json"]),
            }
            for r in rows
        ]

    def paradigm(self, lemma: str, *, limit: int = 100) -> dict[str, Any] | None:
        """Return VLKK accent class (kirčiuotė) and inflected stressed paradigm forms for `lemma`."""
        conn = self._ensure_conn()
        if conn is None:
            return None
        lem_key = word_key(lemma)
        if not lem_key:
            return None

        lemma_entries: list[dict[str, str]] = []
        has_lemmas = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='lemmas'"
        ).fetchone()
        if has_lemmas:
            lrows = conn.execute(
                "SELECT upos, accent_class, canonical_form FROM lemmas WHERE lemma = ?",
                (lem_key,),
            ).fetchall()
            lemma_entries = [
                {
                    "upos": str(r["upos"]),
                    "accent_class": str(r["accent_class"]),
                    "canonical_form": str(r["canonical_form"]),
                }
                for r in lrows
            ]

        wrows = conn.execute(
            "SELECT word, is_homograph, total_count, default_form, variants_json "
            "FROM words WHERE default_lemma = ? ORDER BY total_count DESC LIMIT ?",
            (lem_key, int(limit)),
        ).fetchall()
        if not wrows and not lemma_entries:
            return None

        forms: list[dict[str, Any]] = []
        for r in wrows:
            variants = json.loads(r["variants_json"])
            forms.append(
                {
                    "word": str(r["word"]),
                    "default_form": str(r["default_form"]),
                    "is_homograph": bool(r["is_homograph"]),
                    "total_count": int(r["total_count"]),
                    "variants": variants,
                }
            )
        return {
            "lemma": lem_key,
            "accent_classes": lemma_entries,
            "forms": forms,
        }

    def stats(self) -> dict[str, Any]:
        """Return metadata and row counts from the compiled SQLite database."""
        conn = self._ensure_conn()
        if conn is None:
            return {"available": False, "db_path": str(self.db_path)}
        meta: dict[str, str] = {}
        has_meta = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='meta'"
        ).fetchone()
        if has_meta:
            meta_rows = conn.execute("SELECT key, value FROM meta").fetchall()
            meta = {str(r["key"]): str(r["value"]) for r in meta_rows}
        total = conn.execute("SELECT COUNT(*) FROM words").fetchone()[0]
        homs = conn.execute("SELECT COUNT(*) FROM words WHERE is_homograph = 1").fetchone()[0]
        lemma_classes = 0
        has_lemmas = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='lemmas'"
        ).fetchone()
        if has_lemmas:
            lemma_classes = conn.execute("SELECT COUNT(*) FROM lemmas").fetchone()[0]
        return {
            "available": True,
            "db_path": str(self.db_path),
            "unique_words": int(total),
            "homographs": int(homs),
            "lemmas_with_accent_class": int(lemma_classes),
            "meta": meta,
        }


# Backwards-compatible alias
MorphLexiconStore = MorphLexicon
