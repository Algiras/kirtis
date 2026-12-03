"""Pure-Python Lithuanian phonology, stress placement, validation, syllabification, and IPA."""

from __future__ import annotations

import re
import unicodedata

from ._types import ValidationIssue

GRAVE = "\u0300"
ACUTE = "\u0301"
TILDE = "\u0303"
MARKS: tuple[str, str, str] = (GRAVE, ACUTE, TILDE)
ACC_NAMES: tuple[str, str, str] = ("short", "acute", "tilde")
ACC_TO_MARK: dict[str, str] = {"short": GRAVE, "acute": ACUTE, "tilde": TILDE}
MARK_TO_ACC: dict[str, str] = {GRAVE: "short", ACUTE: "acute", TILDE: "tilde"}
STRESS_SET: frozenset[str] = frozenset(MARKS)

VOW = frozenset("aeiouyąęėįųū")
LONG_VOW = frozenset("yąęėįūų")
SHORT_VOW = frozenset("aeiu")
SON = frozenset("lmnr")
SON_GLIDE = frozenset("jlmnr")
DIPH = frozenset({"ai", "au", "ei", "ui", "ie", "uo", "oi", "ou", "eu"})
GLIDE_VOW = frozenset("aąoųuū")
LT_ALPHA = frozenset("aąbcčdeęėfghiįyjklmnoprsštuųūvzž")
FRONT_VOW = frozenset("iyįeęė")
FOREIGN_CONSONANT_ACUTES = frozenset("ćĆśŚźŹ")
LT_DIACRITIC_CHARS = frozenset("ąčęėįšųūžĄČĘĖĮŠŲŪŽ")
KNOWN_ACRONYMS = frozenset(
    {
        "LR",
        "ES",
        "UAB",
        "AB",
        "VĮ",
        "MB",
        "EUR",
        "USD",
        "GBP",
        "NATO",
        "UNESCO",
        "COVID",
        "LRT",
        "BBC",
        "CNN",
        "TTS",
        "API",
        "JSON",
        "HTTP",
        "HTML",
        "CSS",
        "SQL",
        "PDF",
        "AI",
        "ML",
        "II",
        "III",
        "IV",
        "VI",
        "VII",
        "VIII",
        "IX",
        "XI",
        "XII",
    }
)

VOICED_OBSTRUENTS = frozenset("bdgzž")
VOICELESS_OBSTRUENTS = frozenset("ptksšcčf")
VOICING_PAIRS_TO_VOICED = {
    "p": "b",
    "t": "d",
    "k": "g",
    "s": "z",
    "š": "ž",
}
VOICING_PAIRS_TO_VOICELESS = {
    "b": "p",
    "d": "t",
    "g": "k",
    "z": "s",
    "ž": "š",
}

LEGAL_LT_ONSETS_2 = frozenset(
    {
        "pl",
        "pr",
        "bl",
        "br",
        "tr",
        "tv",
        "dr",
        "dv",
        "kl",
        "kr",
        "kn",
        "kv",
        "gl",
        "gr",
        "gn",
        "gv",
        "fl",
        "fr",
        "chv",
        "sp",
        "st",
        "sk",
        "sm",
        "sn",
        "sl",
        "sr",
        "sv",
        "zv",
        "zl",
        "zn",
        "zm",
        "šv",
        "šn",
        "šl",
        "šr",
        "žv",
        "žn",
        "žl",
        "žr",
        "pj",
        "bj",
        "tj",
        "dj",
        "kj",
        "gj",
        "mj",
        "nj",
        "rj",
        "lj",
        "vj",
        "sj",
        "zj",
        "šj",
        "žj",
    }
)
LEGAL_LT_ONSETS_3 = frozenset({"spr", "str", "skr", "spl", "skl", "spj", "stj", "skv"})

WORD_OR_NUM_RE = re.compile(r"[^\W\d_]+(?:[\u0300-\u036f]+[^\W\d_]*)*|[0-9]+", re.UNICODE)
TOKEN_RE = re.compile(
    r"[^\W\d_]+(?:[\u0300-\u036f]+[^\W\d_]*)*|[0-9]+|[^\s\w]",
    re.UNICODE,
)
WORD_TOKEN_RE = re.compile(r"[^\W\d_]+", re.UNICODE)
SENT_SPLIT_RE = re.compile(r"(?<=[.!?…])\s+")
_SENT_BOUNDARY_RE = re.compile(r"([.!?…]+)(\s+)")
# Lithuanian abbreviations whose trailing period does not end a sentence (casefolded, no dot).
LT_ABBREVIATIONS = frozenset(
    {
        "akad", "al", "amž", "angl", "apyl", "apskr", "aut", "dir", "doc", "dr", "egz", "el",
        "gerb", "gyd", "gr", "inž", "jaun", "kab", "kt", "kun", "leid", "lenk", "liet", "lot",
        "mėn", "min", "mln", "mlrd", "mob", "mokyt", "mstl", "nr", "pan", "pavad", "pirm", "pl",
        "plg", "pr", "pranc", "proc", "prof", "psl", "pvz", "raj", "red", "rus", "sav", "sek",
        "st", "str", "stud", "sud", "šnek", "šv", "tarm", "tel", "tūkst", "vad", "val", "vert",
        "vnt", "vok", "vyr", "vyresn", "vysk", "žr",
    }
)  # fmt: skip
URL_OR_EMAIL_RE = re.compile(
    r"(?:https?://|www\.)\S+|\b[\w.+-]+@[\w-]+\.[\w.-]+\b",
    re.IGNORECASE,
)


def split_sentence_spans(text: str) -> list[tuple[int, int]]:
    """Return `(start, end)` spans of the sentences in `text`, without the whitespace between them.

    A period does not end a sentence after a single-letter initial (`A. Kubilius`), after a known
    abbreviation (`pvz.`, `ir kt.`, `2004 m.`), or when the next word starts in lower case, so the
    context models see the whole sentence instead of a fragment cut at an abbreviation.
    """
    spans: list[tuple[int, int]] = []
    start = 0
    for m in _SENT_BOUNDARY_RE.finditer(text):
        if m.group(1) == ".":
            dot = m.start(1)
            w0 = dot
            while w0 > 0 and text[w0 - 1].isalpha():
                w0 -= 1
            prev = text[w0:dot]
            nxt = text[m.end() : m.end() + 1]
            if len(prev) == 1 or prev.casefold() in LT_ABBREVIATIONS or nxt.islower():
                continue
        if m.end(1) > start:
            spans.append((start, m.end(1)))
        start = m.end()
    if start < len(text):
        spans.append((start, len(text)))
    return spans


def split_sentences(text: str) -> list[str]:
    """Split `text` into sentences, keeping initials and abbreviations inside their sentence."""
    stripped = text.strip()
    return [stripped[a:b] for a, b in split_sentence_spans(stripped)]


def normalize_kirtis(text: str) -> str:
    """Strip stray combining dot U+0307 above dotted i/I and NFC-normalize."""
    if not text:
        return ""
    nfd = unicodedata.normalize("NFD", text)
    out: list[str] = []
    for ch in nfd:
        if ch == "\u0307" and out and out[-1] in ("i", "I"):
            continue
        out.append(ch)
    return unicodedata.normalize("NFC", "".join(out))


# Alias matching legacy name
normalize_lt_kirtis = normalize_kirtis


def strip_kirtis(text: str) -> str:
    """Remove Lithuanian stress marks (grave/acute/tilde) while preserving ąčęėįšųūž and foreign consonant acutes."""
    norm = normalize_kirtis(text)
    if not norm:
        return ""
    out: list[str] = []
    for ch in norm:
        if ch in FOREIGN_CONSONANT_ACUTES:
            out.append(ch)
        else:
            out.extend(c for c in unicodedata.normalize("NFD", ch) if c not in STRESS_SET)
    return unicodedata.normalize("NFC", "".join(out))


def word_key(text: str) -> str:
    """Casefolded unaccented lookup key for a word."""
    return strip_kirtis(text).casefold()


def stress_of(accented: str) -> tuple[int, str] | None:
    """Return 0-based NFC base-letter index and combining stress mark, or None."""
    norm = normalize_kirtis(accented)
    pos: int | None = None
    mark: str | None = None
    cluster = -1
    for ch in unicodedata.normalize("NFD", norm):
        if not unicodedata.combining(ch):
            cluster += 1
        elif ch in STRESS_SET:
            pos, mark = cluster, ch
    if pos is None or mark is None or pos < 0:
        return None
    return pos, mark


def _all_stresses(accented: str) -> list[tuple[int, str]]:
    """Return every `(base_index, mark)` pair present in `accented`."""
    norm = normalize_kirtis(accented)
    found: list[tuple[int, str]] = []
    cluster = -1
    for ch in norm:
        if unicodedata.combining(ch) == 0:
            cluster += 1
            if ch in FOREIGN_CONSONANT_ACUTES:
                continue
            for sub in unicodedata.normalize("NFD", ch):
                if sub in STRESS_SET and cluster >= 0:
                    found.append((cluster, sub))
        elif ch in STRESS_SET and cluster >= 0:
            found.append((cluster, ch))
    return found


def apply_stress(word: str, pos: int, mark: str) -> str:
    """Apply `mark` to 0-based character `pos` of plain NFC `word`."""
    clean = strip_kirtis(word)
    if not (0 <= pos < len(clean)) or mark not in STRESS_SET:
        return clean
    return normalize_kirtis(clean[: pos + 1] + mark + clean[pos + 1 :])


def nucleus_groups(word: str) -> list[list[int]]:
    """Lithuanian stress-bearing syllable-nucleus segmentation (matching Banano-kirtis-v2)."""
    w = strip_kirtis(word).lower()
    groups: list[list[int]] = []
    cur: list[int] = []
    for i, c in enumerate(w):
        nxt = w[i + 1] if i + 1 < len(w) else ""
        if c in VOW:
            if not cur:
                cur = [i]
                continue
            prev = w[cur[-1]]
            glide = (
                len(cur) == 1
                and prev == "i"
                and cur[0] > 0
                and w[cur[0] - 1] not in VOW
                and c in GLIDE_VOW
            )
            if prev + c in DIPH or glide:
                cur.append(i)
            else:
                groups.append(cur)
                cur = [i]
        elif cur and c in SON_GLIDE and nxt not in VOW and w[cur[-1]] in SHORT_VOW:
            cur.append(i)
            groups.append(cur)
            cur = []
        else:
            if cur:
                groups.append(cur)
            cur = []
    if cur:
        groups.append(cur)
    return groups


def mark_word(word: str, syl: int, acc: str) -> str:
    """Place Lithuanian accent `(syl, acc)` onto `word` cleanly in NFC."""
    clean = strip_kirtis(word)
    groups = nucleus_groups(clean)
    if not groups or syl < 0 or syl >= len(groups):
        return clean
    g = groups[syl]
    w = clean.lower()
    vowels = [i for i in g if w[i] in VOW]
    if (
        len(vowels) >= 2
        and w[vowels[0]] == "i"
        and w[vowels[1]] in GLIDE_VOW
        and (vowels[0] == 0 or w[vowels[0] - 1] not in VOW)
    ):
        vowels = vowels[1:]
    if acc == "tilde" and len(g) > 1:
        if w[g[-1]] in SON_GLIDE:
            after = w[g[-1] + 1] if g[-1] + 1 < len(w) else ""
            if (
                len(vowels) >= 2
                and w[vowels[0]] + w[vowels[1]] in ("ie", "uo")
                and not (w[vowels[0]] == "i" and after == "t")
            ):
                pos = vowels[1]
            else:
                pos = g[-1]
        else:
            pos = vowels[1] if len(vowels) >= 2 else g[-1]
    elif acc == "short" and len(vowels) >= 2:
        pos = vowels[1]
    else:
        pos = vowels[0] if vowels else g[0]
    return apply_stress(clean, pos, ACC_TO_MARK[acc])


def valid_stress_cell(word: str, pos: int, mark: str) -> bool:
    """True iff `(pos, mark)` is phonologically legal in Lithuanian orthography."""
    w = word_key(word)
    if not (0 <= pos < len(w)) or mark not in STRESS_SET:
        return False
    ch = w[pos]
    prev = w[pos - 1] if pos > 0 else ""
    nxt = w[pos + 1] if pos + 1 < len(w) else ""
    nxt_nxt = w[pos + 2] if pos + 2 < len(w) else ""

    if ch in SON:
        return mark == TILDE and prev in SHORT_VOW and nxt not in VOW
    if ch not in VOW:
        return False
    # Palatalization glide `i` before a/ą/o/ų/u/ū after a consonant cannot take stress itself
    if ch == "i" and pos > 0 and prev not in VOW and nxt in GLIDE_VOW:
        return False
    if ch in LONG_VOW:
        return mark != GRAVE
    if ch in "iu" and prev not in VOW and nxt not in VOW:
        if nxt in SON and nxt_nxt not in VOW:
            return mark == GRAVE
        return mark == GRAVE
    return True


def valid_stress_cells(word: str) -> set[tuple[int, str]]:
    """Set of all valid `(char_idx, mark)` placements for `word`."""
    w = word_key(word)
    return {
        (pos, mark)
        for pos in range(len(w))
        for mark in MARKS
        if valid_stress_cell(w, pos, mark)
    }


_OUTER_PUNCT = ".,!?;:„“\"'()[]{}«»—–"


def validate_kirtis(accented_word: str) -> list[ValidationIssue]:
    """Validate Lithuanian accent placement per word/component and return issues (empty iff legal)."""
    norm = normalize_kirtis(accented_word.strip())
    if not norm:
        return []
    if any(ch.isspace() for ch in norm):
        issues: list[ValidationIssue] = []
        for m in re.finditer(r"[^\s]+", norm):
            tok = m.group(0).strip(_OUTER_PUNCT)
            if tok:
                issues.extend(validate_kirtis(tok))
        return issues
    if "-" in norm:
        issues = []
        for part in norm.split("-"):
            if part:
                issues.extend(validate_kirtis(part))
        return issues
    stresses = _all_stresses(norm)
    if not stresses:
        return []
    issues = []
    if len(stresses) > 1:
        issues.append(
            ValidationIssue(
                word=norm,
                code="multiple_marks",
                message=f"Word has {len(stresses)} stress marks; standard Lithuanian allows at most one.",
            )
        )
    clean = strip_kirtis(norm)
    w = clean.casefold()
    for pos, mark in stresses:
        if valid_stress_cell(clean, pos, mark):
            continue
        ch = w[pos] if 0 <= pos < len(w) else "?"
        acc = MARK_TO_ACC.get(mark, mark)
        if ch in SON:
            msg = f"Sonorant '{ch}' can only bear tilde after a short vowel closed by a consonant/end."
        elif ch not in VOW:
            msg = f"Consonant '{ch}' at index {pos} cannot carry a Lithuanian stress mark."
        elif ch in LONG_VOW and mark == GRAVE:
            msg = f"Long vowel '{ch}' cannot bear grave (short) accent; use acute or tilde."
        elif ch == "i" and mark != GRAVE:
            msg = f"Monophthong short 'i' cannot carry '{acc}' accent."
        else:
            msg = f"Illegal {acc} accent on '{ch}' at index {pos} of '{clean}'."
        issues.append(ValidationIssue(word=norm, code="illegal_stress_cell", message=msg))
    return issues


def should_skip_stress(token: str, *, allow_all_caps: bool = False) -> bool:
    """True for tokens that should stay unaccented (digits, acronyms, bare consonants, non-LT words)."""
    clean = strip_kirtis(token).strip()
    if not clean:
        return True
    if not any(ch.isalpha() for ch in clean):
        return True
    if any(ch.isdigit() for ch in clean):
        return True
    if not allow_all_caps and len(clean) >= 2 and clean.isupper():
        return True
    if len(clean) >= 2 and any(ch.isupper() for ch in clean[1:]) and not clean.isupper():
        return True
    low = clean.casefold()
    if len(low) == 1 and low not in VOW:
        return True
    if any(ch not in LT_ALPHA for ch in low):
        return True
    if any(pat in low for pat in ("ph", "th", "sh", "oo", "ee")):
        return True
    return False


def match_case(source_word: str, stressed_lower: str) -> str:
    """Copy capitalization pattern from `source_word` onto `stressed_lower`."""
    if not source_word or not stressed_lower:
        return stressed_lower
    if source_word[:1].isupper() and source_word[1:].islower():
        return stressed_lower[:1].upper() + stressed_lower[1:]
    if source_word.isupper() and len(source_word) > 1:
        return stressed_lower.upper()
    if source_word[:1].isupper():
        return stressed_lower[:1].upper() + stressed_lower[1:]
    return stressed_lower


def _split_nfc_clusters(word: str) -> list[str]:
    """Split an NFC word into per-letter clusters keeping combining diacritics with their base letter."""
    norm = normalize_kirtis(word)
    clusters: list[str] = []
    for ch in unicodedata.normalize("NFD", norm):
        if unicodedata.combining(ch):
            if clusters:
                clusters[-1] += ch
        else:
            clusters.append(ch)
    return [unicodedata.normalize("NFC", c) for c in clusters]


def _vowel_syllable_spans(clean_lower: str) -> list[tuple[int, int]]:
    """Return `(start, end_exclusive)` index spans of pure vowel nuclei (diphthongs + palatal glide)."""
    spans: list[tuple[int, int]] = []
    cur_start: int | None = None
    cur_last: int = -1
    for i, c in enumerate(clean_lower):
        if c in VOW:
            if cur_start is None:
                cur_start = i
                cur_last = i
                continue
            prev = clean_lower[cur_last]
            glide = (
                cur_last == cur_start
                and prev == "i"
                and cur_start > 0
                and clean_lower[cur_start - 1] not in VOW
                and c in GLIDE_VOW
            )
            if prev + c in DIPH or glide:
                cur_last = i
            else:
                spans.append((cur_start, cur_last + 1))
                cur_start = i
                cur_last = i
        else:
            if cur_start is not None:
                spans.append((cur_start, cur_last + 1))
                cur_start = None
    if cur_start is not None:
        spans.append((cur_start, cur_last + 1))
    return spans


def _consonant_units(cluster: str, base_start: int) -> list[tuple[int, str]]:
    """Segment a consonant interval into atomic phonological onset units (`ch`, `dz`, `dž`, or singletons)."""
    units: list[tuple[int, str]] = []
    i = 0
    n = len(cluster)
    while i < n:
        two = cluster[i : i + 2]
        if two in ("ch", "dz", "dž"):
            units.append((base_start + i, two))
            i += 2
        else:
            units.append((base_start + i, cluster[i]))
            i += 1
    return units


def _prefix_hiatus_cut(clean_lower: str) -> int | None:
    """Detect unambiguous Lithuanian morphological prefix-hiatus syllable boundaries."""
    w = clean_lower
    if len(w) < 5:
        return None
    if w.startswith("pa") and w[2:].startswith(("im", "į", "iešk", "ei", "uo", "ūm", "au")):
        # Avoid false split on standalone roots like `paukšt...` (`pa` + `au`, not `aukšt`)
        if not w.startswith("paukšt"):
            return 2
    if w.startswith("nu") and w[2:].startswith(("im", "į", "ei", "au", "ū")):
        return 2
    for pref in ("iš", "už", "at", "ap"):
        if w.startswith(pref) and len(w) > len(pref) + 2 and w[len(pref)] in VOW:
            return len(pref)
    if w.startswith("per") and len(w) > 5 and w[3] in VOW:
        return 3
    return None


def _syllabify_clusters(clusters: list[str], low: str, st: tuple[int, str] | None) -> list[str]:
    vspans = _vowel_syllable_spans(low)
    if len(vspans) <= 1:
        return ["".join(clusters)] if clusters else []

    stress_pos = st[0] if st is not None else -1
    split_points: list[int] = [0]
    for k in range(1, len(vspans)):
        c_start = vspans[k - 1][1]
        c_end = vspans[k][0]
        if c_start == c_end:
            split_points.append(c_end)
            continue
        cons = low[c_start:c_end]
        units = _consonant_units(cons, c_start)
        min_split = stress_pos + 1 if c_start <= stress_pos < c_end else c_start

        chosen = units[-1][0]
        if len(units) >= 3:
            last3 = units[-3][1] + units[-2][1] + units[-1][1]
            if last3 in LEGAL_LT_ONSETS_3 and units[-3][0] >= min_split:
                chosen = units[-3][0]
                split_points.append(chosen)
                continue
        if len(units) >= 2:
            last2 = units[-2][1] + units[-1][1]
            if last2 in LEGAL_LT_ONSETS_2 and units[-2][0] >= min_split:
                chosen = units[-2][0]
        if chosen < min_split:
            chosen = min_split
        split_points.append(chosen)
    split_points.append(len(clusters))
    return ["".join(clusters[split_points[i] : split_points[i + 1]]) for i in range(len(vspans)) if split_points[i] < split_points[i + 1]]


def syllabify(word: str) -> list[str]:
    """Syllabify a Lithuanian word while preserving diacritics and stress marks.

    Follows Lithuanian onset maximization with prefix-boundary hiatus (`pa-im-ti`, `iš-ei-ti`),
    indivisible affricates/digraphs (`ch`, `dz`, `dž`), preserved diphthongs and `i`+back-vowel
    palatalized nuclei (`žã-lias`), and closed mixed-diphthong codas (`rañ-kos`, `pir̃-kio-je`).
    """
    norm = normalize_kirtis(word.strip())
    if not norm:
        return []
    if "-" in norm:
        parts: list[str] = []
        for part in norm.split("-"):
            if part:
                parts.extend(syllabify(part))
        return parts
    clusters = _split_nfc_clusters(norm)
    clean = strip_kirtis(norm)
    low = clean.lower()
    if len(clusters) != len(clean):
        return [norm]

    st = stress_of(norm)
    pref_cut = _prefix_hiatus_cut(low)
    if pref_cut is not None and 0 < pref_cut < len(clusters):
        st_left = st if (st is not None and st[0] < pref_cut) else None
        st_right = (st[0] - pref_cut, st[1]) if (st is not None and st[0] >= pref_cut) else None
        left = _syllabify_clusters(clusters[:pref_cut], low[:pref_cut], st_left)
        right = _syllabify_clusters(clusters[pref_cut:], low[pref_cut:], st_right)
        return [s for s in left + right if s]

    return [s for s in _syllabify_clusters(clusters, low, st) if s]


def kirtis_to_tts_hint(accented: str) -> str:
    """Convert accented word (`Kaũkas`, `Mòlės`) into plain-letter TTS vowel doubling (`Kauukas`, `Moolės`)."""
    norm = normalize_kirtis(accented)
    if "-" in norm:
        return "-".join(kirtis_to_tts_hint(part) if part else "" for part in norm.split("-"))
    units: list[tuple[str, bool]] = []
    for ch in norm:
        nfd = unicodedata.normalize("NFD", ch)
        has_stress = any(c in STRESS_SET for c in nfd)
        base = unicodedata.normalize("NFC", "".join(c for c in nfd if c not in STRESS_SET))
        if not base:
            if units and has_stress:
                prev_ch, _ = units[-1]
                units[-1] = (prev_ch, True)
            continue
        units.append((base, has_stress))
    idx = next((i for i, (_ch, st) in enumerate(units) if st), -1)
    if idx < 0:
        return strip_kirtis(norm)
    target = idx
    if units[target][0].casefold() not in VOW and target > 0 and units[target - 1][0].casefold() in VOW:
        target -= 1
    is_upper = strip_kirtis(norm).isupper()
    out = [
        (ch + (ch.upper() if is_upper else ch.casefold())) if i == target else ch
        for i, (ch, _st) in enumerate(units)
    ]
    return unicodedata.normalize("NFC", "".join(out))


def syllable_caps_cue(accented: str) -> str:
    """Render an accented word with its stressed syllable in CAPITALS separated by hyphens."""
    norm = normalize_kirtis(accented)
    if "-" in norm:
        return "-".join(syllable_caps_cue(part) if part else "" for part in norm.split("-"))
    clean = strip_kirtis(norm)
    st = stress_of(norm)
    syls = syllabify(norm)
    if st is None or not syls:
        return clean
    s_idx = 0
    for idx, syl in enumerate(syls):
        if stress_of(syl) is not None:
            s_idx = idx
            break
    parts = [strip_kirtis(s).upper() if idx == s_idx else strip_kirtis(s).lower() for idx, s in enumerate(syls)]
    return "-".join(p for p in parts if p)


_BASE_CONSONANT_IPA: dict[str, str] = {
    "b": "b",
    "c": "t͡s",
    "č": "t͡ʃ",
    "d": "d",
    "f": "f",
    "g": "ɡ",
    "h": "ɦ",
    "j": "j",
    "k": "k",
    "l": "l",
    "m": "m",
    "n": "n",
    "p": "p",
    "r": "r",
    "s": "s",
    "š": "ʃ",
    "t": "t",
    "v": "ʋ",
    "z": "z",
    "ž": "ʒ",
}


def _apply_regressive_voicing(word_low: str) -> str:
    """Apply Lithuanian regressive voicing assimilation across contiguous obstruent clusters."""
    chars = list(word_low)
    i = len(chars) - 2
    while i >= 0:
        cur = chars[i]
        nxt = chars[i + 1]
        if nxt == "v":
            # `v` stays transparent for obstruent voicing in Standard Lithuanian (`kv`, `tv`, `sv`)
            i -= 1
            continue
        if nxt in VOICELESS_OBSTRUENTS and cur in VOICING_PAIRS_TO_VOICELESS:
            chars[i] = VOICING_PAIRS_TO_VOICELESS[cur]
        elif nxt in VOICED_OBSTRUENTS and cur in ("p", "t", "k", "s", "š"):
            chars[i] = VOICING_PAIRS_TO_VOICED[cur]
        i -= 1
    return "".join(chars)


def _phonemize_syllable(
    syl: str,
    *,
    is_stressed: bool,
    stress_mark: str | None,
    narrow: bool,
) -> str:
    """Convert one Lithuanian syllable (with regressive onset palatalization) to IPA."""
    low = strip_kirtis(syl).casefold()
    if not low:
        return ""
    assim = _apply_regressive_voicing(low)
    st = stress_of(syl) if is_stressed else None
    acc_name = MARK_TO_ACC.get(stress_mark or "", "")

    # Precompute which consonant positions trigger regressive palatalization spread
    # (every consonant in the contiguous cluster immediately preceding a front vowel or `i`+back vowel)
    n = len(assim)
    pal_mask = [False] * n
    for pos in range(n):
        if assim[pos] in VOW:
            triggers_pal = assim[pos] in FRONT_VOW
            if (
                not triggers_pal
                and pos > 0
                and assim[pos - 1] == "i"
                and assim[pos] in GLIDE_VOW
            ):
                triggers_pal = True
            if triggers_pal:
                back = pos - 1
                while back >= 0 and assim[back] not in VOW:
                    if assim[back] != "j":
                        pal_mask[back] = True
                    back -= 1
            break

    out: list[str] = []
    i = 0
    while i < n:
        ch = assim[i]
        nxt = assim[i + 1] if i + 1 < n else ""
        # Diphthongs first
        if i + 1 < n and ch + nxt in DIPH:
            pair = ch + nxt
            if pair == "ie":
                v_ipa = "iə"
            elif pair == "uo":
                v_ipa = "uə"
            elif pair == "ai":
                v_ipa = "aɪ" if not narrow else "ɐɪ"
            elif pair == "au":
                v_ipa = "aʊ" if not narrow else "ɐʊ"
            elif pair == "ei":
                v_ipa = "ɛɪ"
            elif pair == "ui":
                v_ipa = "ʊɪ"
            elif pair == "oi":
                v_ipa = "ɔɪ"
            elif pair == "ou":
                v_ipa = "oʊ"
            else:
                v_ipa = "ɛʊ"
            if narrow and is_stressed and acc_name in ("acute", "tilde"):
                v_ipa += "˥˩" if acc_name == "acute" else "˩˥"
            out.append(v_ipa)
            i += 2
            continue

        # Palatalization glide `i` after a consonant before back vowel (ia, ią, io, iu, ių, iū)
        if ch == "i" and i > 0 and assim[i - 1] not in VOW and nxt in GLIDE_VOW:
            # Already expressed as `ʲ` on the preceding consonant cluster
            i += 1
            continue

        # Single vowel
        if ch in VOW:
            stressed_here = is_stressed and (
                st is None or st[0] == i or (i + 1 < n and assim[i + 1] in SON)
            )
            mixed_tilde = i + 1 < n and assim[i + 1] in SON and acc_name == "tilde"
            lengthen_short = stressed_here and acc_name != "short" and not mixed_tilde
            if ch == "a":
                v = ("ɑː" if lengthen_short else "ɐ") if narrow else ("aː" if lengthen_short else "a")
            elif ch == "ą":
                v = "ɑː" if narrow else "aː"
            elif ch == "e":
                v = ("æː" if lengthen_short else "ɛ") if narrow else ("ɛː" if lengthen_short else "ɛ")
            elif ch in ("ę",):
                v = "æː" if narrow else "ɛː"
            elif ch == "ė":
                v = "eː"
            elif ch == "i":
                v = "ɪ"
            elif ch in ("y", "į"):
                v = "iː"
            elif ch == "o":
                v = "ɔ" if (stressed_here and acc_name == "short") else "oː"
            elif ch == "u":
                v = "ʊ"
            else:  # ų, ū
                v = "uː"
            if narrow and stressed_here and v.endswith("ː") and acc_name in ("acute", "tilde"):
                v += "˥˩" if acc_name == "acute" else "˩˥"
            out.append(v)
            i += 1
            continue

        # Digraph consonants
        if i + 1 < n and ch + nxt in ("ch", "dz", "dž"):
            pair = ch + nxt
            base = {"ch": "x", "dz": "d͡z", "dž": "d͡ʒ"}[pair]
            if pal_mask[i] or pal_mask[i + 1]:
                base += "ʲ"
            out.append(base)
            i += 2
            continue

        # Velar nasal `n` before `k`/`g`
        if ch == "n" and nxt in ("k", "g"):
            c_ipa = "ŋ"
        else:
            c_ipa = _BASE_CONSONANT_IPA.get(ch, ch)

        if pal_mask[i]:
            c_ipa += "ʲ"
        out.append(c_ipa)
        i += 1
    return "".join(out)


def word_to_ipa(word: str, *, narrow: bool = False) -> str:
    """Transcribe a Lithuanian word (accented or unaccented) into IPA with syllable dots and `ˈ` stress."""
    norm = normalize_kirtis(word.strip())
    clean = strip_kirtis(norm)
    if not clean:
        return ""
    if "-" in norm:
        parts = [word_to_ipa(part, narrow=narrow) for part in norm.split("-") if part]
        return "-".join(parts)
    if any(ch not in LT_ALPHA for ch in clean.casefold()):
        return clean

    # Apply regressive voicing assimilation across the full word before syllabifying
    # so cross-boundary clusters (`bė́g.ti` -> `k`, `at.gal` -> `d`) assimilate naturally.
    st = stress_of(norm)
    if st is None and (
        (len(clean) >= 2 and any(ch.isupper() for ch in clean[1:]) and not clean.isupper())
        or clean in KNOWN_ACRONYMS
        or any(pat in clean.casefold() for pat in ("ph", "th", "sh", "oo", "ee"))
    ):
        return clean
    assim_low = _apply_regressive_voicing(clean.casefold())
    if st is not None:
        assim_word = apply_stress(assim_low, st[0], st[1])
    else:
        assim_word = assim_low
    syls = syllabify(assim_word)
    if not syls:
        return clean

    stressed_idx: int | None = None
    stress_mark: str | None = st[1] if st else None
    if st is not None:
        for idx, s in enumerate(syls):
            if stress_of(s) is not None:
                stressed_idx = idx
                break

    ipa_parts: list[str] = []
    for idx, s in enumerate(syls):
        is_st = stressed_idx is not None and idx == stressed_idx
        ph = _phonemize_syllable(s, is_stressed=is_st, stress_mark=stress_mark, narrow=narrow)
        if is_st and stressed_idx is not None:
            ph = "ˈ" + ph
        ipa_parts.append(ph)

    # Final obstruent devoicing in narrow phonetic mode
    if narrow and ipa_parts:
        last = ipa_parts[-1]
        for voiced, voiceless in (("b", "p"), ("d", "t"), ("ɡ", "k"), ("z", "s"), ("ʒ", "ʃ")):
            if last.endswith(voiced):
                ipa_parts[-1] = last[: -len(voiced)] + voiceless
                break

    return ".".join(ipa_parts)


def text_to_ipa(text: str, *, narrow: bool = False) -> str:
    """Transcribe Lithuanian text (words + punctuation) to slash-free IPA string."""
    if not text:
        return ""
    protected_spans = [sp.span() for sp in URL_OR_EMAIL_RE.finditer(text)]
    out: list[str] = []
    pos = 0
    for m in WORD_OR_NUM_RE.finditer(text):
        out.append(text[pos : m.start()])
        tok = m.group(0)
        if any(c.isdigit() for c in tok) or any(ps <= m.start() and m.end() <= pe for ps, pe in protected_spans):
            out.append(tok)
        else:
            out.append(word_to_ipa(tok, narrow=narrow))
        pos = m.end()
    out.append(text[pos:])
    return "".join(out)
