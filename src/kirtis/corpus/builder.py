"""Compile a 328k-word Lithuanian morphological paradigm & homograph SQLite lexicon.

Sources:
1. `meldynamics/lt-stressed-corpus` rows `0..99,999` (strictly holding out rows >= 100,000 for eval)
2. Kaikki / Wiktextract Lithuanian JSONL (inflected paradigms + grammatical feats)
3. `svogunas/g2p-lt-lexicon` (233k LIEPA-3 + VDU EMO pronunciation lexicon)
"""

from __future__ import annotations

import json
import re
import sqlite3
import time
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any

from ..morphology import default_cache_dir, resolve_lexicon_db
from ..phonology import (
    mark_word,
    normalize_kirtis,
    should_skip_stress,
    stress_of,
    strip_kirtis,
    validate_kirtis,
    word_key,
)
from .endings import store_ending_rules

KAIKKI_URL = "https://kaikki.org/dictionary/Lithuanian/kaikki.org-dictionary-Lithuanian.jsonl"
TRAIN_ROW_LIMIT = 100_000
STRESS_FEAT_KEYS = (
    "Case",
    "Number",
    "Gender",
    "VerbForm",
    "Voice",
    "Tense",
    "Mood",
    "Person",
    "Degree",
    "Reflex",
    "Definite",
)

KAIKKI_POS_TO_UPOS = {
    "noun": "NOUN",
    "name": "PROPN",
    "adj": "ADJ",
    "verb": "VERB",
    "adv": "ADV",
    "pron": "PRON",
    "num": "NUM",
    "prep": "ADP",
    "conj": "CCONJ",
    "particle": "PART",
    "intj": "INTJ",
    "det": "DET",
}

KAIKKI_SKIP_TAGS = frozenset(
    {
        "table-tags",
        "inflection-template",
        "romanization",
        "class",
        "archaic",
        "obsolete",
        "dialectal",
        "misspelling",
        "rare",
        "colloquial",
        "dated",
        "nonstandard",
    }
)

KAIKKI_TAG_TO_FEATS: dict[str, tuple[str, str]] = {
    "nominative": ("Case", "Nom"),
    "genitive": ("Case", "Gen"),
    "dative": ("Case", "Dat"),
    "accusative": ("Case", "Acc"),
    "instrumental": ("Case", "Ins"),
    "locative": ("Case", "Loc"),
    "vocative": ("Case", "Voc"),
    "singular": ("Number", "Sing"),
    "plural": ("Number", "Plur"),
    "masculine": ("Gender", "Masc"),
    "feminine": ("Gender", "Fem"),
    "neuter": ("Gender", "Neut"),
    "infinitive": ("VerbForm", "Inf"),
    "participle": ("VerbForm", "Part"),
    "active": ("Voice", "Act"),
    "passive": ("Voice", "Pass"),
    "present": ("Tense", "Pres"),
    "past": ("Tense", "Past"),
    "future": ("Tense", "Fut"),
    "imperative": ("Mood", "Imp"),
    "first-person": ("Person", "1"),
    "second-person": ("Person", "2"),
    "third-person": ("Person", "3"),
    "comparative": ("Degree", "Cmp"),
    "superlative": ("Degree", "Sup"),
    "definite": ("Definite", "Def"),
    "indefinite": ("Definite", "Ind"),
    "reflexive": ("Reflex", "Yes"),
}

LIEPA3_UNSTRESSED_VOWELS = {"a", "aa", "e", "ee", "ea", "i", "ii", "o", "oo", "u", "uu", "ie", "uo"}
LIEPA3_ACUTE_VOWELS = {"Aa", "Ee", "Ea", "Ii", "Oo", "Uu", "Ie", "Uo"}
LIEPA3_TILDE_VOWELS = {"aA", "eE", "eA", "iI", "oO", "uU", "iE", "uO"}
LIEPA3_SHORT_STRESSED_VOWELS = {"A", "E", "I", "O", "U"}
LIEPA3_TILDE_CODAS = {"J", "W", "L", "L'", "M", "M'", "N", "N'", "R", "R'"}
LIEPA3_UNSTRESSED_CODAS = {"j", "w", "l", "l'", "m", "m'", "n", "n'", "r", "r'"}
LIEPA3_ALL_VOWELS = (
    LIEPA3_UNSTRESSED_VOWELS
    | LIEPA3_ACUTE_VOWELS
    | LIEPA3_TILDE_VOWELS
    | LIEPA3_SHORT_STRESSED_VOWELS
)


def parse_feats(raw_feats: Any) -> tuple[tuple[str, str], ...]:
    """Parse JSON or dict Universal Dependencies feature map into canonical sorted tuple."""
    if not raw_feats:
        return ()
    if isinstance(raw_feats, str):
        try:
            obj = json.loads(raw_feats)
        except json.JSONDecodeError:
            return ()
    elif isinstance(raw_feats, dict):
        obj = raw_feats
    else:
        return ()
    if not isinstance(obj, dict):
        return ()
    return tuple(
        (k, str(obj[k]))
        for k in STRESS_FEAT_KEYS
        if k in obj and obj[k] is not None and str(obj[k]) != "_"
    )


def _kaikki_tags_to_feats(tags: list[str], default_gender: str = "") -> tuple[tuple[str, str], ...]:
    feat_map: dict[str, str] = {}
    if default_gender:
        feat_map["Gender"] = default_gender
    for t in tags:
        kv = KAIKKI_TAG_TO_FEATS.get(str(t or "").strip().lower())
        if kv:
            feat_map[kv[0]] = kv[1]
    return tuple((k, feat_map[k]) for k in STRESS_FEAT_KEYS if k in feat_map)


_STRESS_PATTERN_TAG_RE = re.compile(r"^stress-pattern-([1-4][ab]?)$")
_STRESS_PATTERN_EXP_RE = re.compile(r"stress pattern ([1-4][ab]?)\b", re.IGNORECASE)


def _extract_kaikki_lemma_accent_meta(entry: dict[str, Any]) -> tuple[str, str, str, str] | None:
    """Extract `(lemma, upos, accent_class, canonical_form)` from a Kaikki entry if tagged."""
    upos = KAIKKI_POS_TO_UPOS.get(str(entry.get("pos") or "").strip().lower())
    if not upos:
        return None
    head_word = strip_kirtis(str(entry.get("word") or "")).strip()
    if not head_word or " " in head_word or "-" in head_word or not head_word[0].isalpha():
        return None
    lemma = head_word.casefold()
    forms = entry.get("forms")
    if not isinstance(forms, list):
        return None

    accent_class = ""
    canonical_form = ""
    for f in forms:
        if not isinstance(f, dict):
            continue
        tags = [str(t).strip().lower() for t in (f.get("tags") or [])]
        if "canonical" in tags:
            cand = normalize_kirtis(str(f.get("form") or "").strip()).casefold()
            if cand and word_key(cand) == lemma and not validate_kirtis(cand):
                canonical_form = cand
            for t in tags:
                m = _STRESS_PATTERN_TAG_RE.match(t)
                if m:
                    accent_class = m.group(1)
                    break
            if accent_class:
                break

    if not accent_class:
        for ht in entry.get("head_templates") or []:
            if not isinstance(ht, dict):
                continue
            m = _STRESS_PATTERN_EXP_RE.search(str(ht.get("expansion") or ""))
            if m:
                accent_class = m.group(1).lower()
                break
            args = ht.get("args") or {}
            if not canonical_form and isinstance(args, dict) and args.get("head"):
                cand = normalize_kirtis(str(args.get("head")).strip()).casefold()
                if cand and word_key(cand) == lemma and not validate_kirtis(cand):
                    canonical_form = cand

    if not accent_class and not canonical_form:
        return None
    return (lemma, upos, accent_class, canonical_form or lemma)


def parse_kaikki_entry(
    entry: dict[str, Any],
) -> list[tuple[str, str, str, str, tuple[tuple[str, str], ...]]]:
    """Extract validated `(word_key, stressed_lower, lemma, upos, feats)` rows from one Kaikki entry."""
    upos = KAIKKI_POS_TO_UPOS.get(str(entry.get("pos") or "").strip().lower())
    if not upos:
        return []
    head_word = strip_kirtis(str(entry.get("word") or "")).strip()
    if not head_word or " " in head_word or "-" in head_word:
        return []
    lemma = head_word.casefold()
    forms = entry.get("forms")
    if not isinstance(forms, list):
        return []

    default_gender = ""
    for f in forms:
        if isinstance(f, dict):
            ftags = {str(t).lower() for t in (f.get("tags") or [])}
            if "canonical" in ftags:
                if "masculine" in ftags:
                    default_gender = "Masc"
                elif "feminine" in ftags:
                    default_gender = "Fem"
                elif "neuter" in ftags:
                    default_gender = "Neut"
                break

    out: list[tuple[str, str, str, str, tuple[tuple[str, str], ...]]] = []
    seen: set[tuple[str, str, str, tuple[tuple[str, str], ...]]] = set()
    for f in forms:
        if not isinstance(f, dict):
            continue
        raw_form = str(f.get("form") or "").strip()
        if not raw_form or " " in raw_form or "-" in raw_form or not raw_form[0].isalpha():
            continue
        tags = [str(t).lower() for t in (f.get("tags") or [])]
        if any(t in KAIKKI_SKIP_TAGS for t in tags):
            continue
        st_norm = normalize_kirtis(raw_form).casefold()
        w = word_key(st_norm)
        if not w or not w.isalpha() or len(w) > 30 or should_skip_stress(w):
            continue
        if stress_of(st_norm) is None or validate_kirtis(st_norm):
            continue
        feats = _kaikki_tags_to_feats(tags, default_gender=default_gender if upos in ("NOUN", "PROPN") else "")
        sig = (w, st_norm, upos, feats)
        if sig in seen:
            continue
        seen.add(sig)
        out.append((w, st_norm, lemma, upos, feats))
    return out


def ensure_kaikki_jsonl(cache_path: Path | None = None, *, allow_download: bool = False) -> Path | None:
    """Return local path to `kaikki-lt.jsonl`, optionally downloading it."""
    target = cache_path or (default_cache_dir() / "sources" / "kaikki-lt.jsonl")
    if target.exists() and target.stat().st_size > 1_000_000:
        return target
    if not allow_download:
        return None
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".jsonl.tmp")
    urllib.request.urlretrieve(KAIKKI_URL, str(tmp))
    tmp.replace(target)
    return target


def ingest_kaikki(
    agg: dict[str, dict[str, dict[str, Any]]],
    jsonl_path: Path,
    *,
    lemma_meta: dict[tuple[str, str], dict[str, str]] | None = None,
) -> dict[str, int]:
    """Merge Kaikki Lithuanian inflectional paradigms and optional accent classes into `agg`."""
    entries_read = 0
    oov_forms_added = 0
    enriched_existing = 0
    new_morph_variants = 0
    core_keys = ("Case", "Number", "Gender", "VerbForm", "Voice", "Tense", "Mood", "Person")

    def _core(u: str, ft: Any) -> tuple[str, tuple[tuple[str, str], ...]]:
        fm = dict(ft)
        return (u, tuple((ck, str(fm[ck])) for ck in core_keys if ck in fm))

    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            entries_read += 1
            if lemma_meta is not None:
                linfo = _extract_kaikki_lemma_accent_meta(entry)
                if linfo is not None:
                    lem, upos, acc_cls, can_form = linfo
                    cur = lemma_meta.get((lem, upos))
                    if cur is None or (acc_cls and not cur.get("accent_class")):
                        lemma_meta[(lem, upos)] = {
                            "accent_class": acc_cls,
                            "canonical_form": can_form,
                        }
            for w, st_norm, lemma, upos, feats in parse_kaikki_entry(entry):
                if w not in agg:
                    slot = agg[w][st_norm]
                    slot["count"] += 1
                    slot["lemmas"][lemma or w] += 1
                    slot["sigs"][(upos, feats)] += 1
                    oov_forms_added += 1
                else:
                    existing_map = agg[w]
                    if st_norm in existing_map:
                        slot = existing_map[st_norm]
                        slot["sigs"][(upos, feats)] += 1
                        enriched_existing += 1
                    else:
                        dom_upos = {sig[0] for info in existing_map.values() for sig in info["sigs"].keys()}
                        existing_cores = {
                            _core(sig[0], sig[1])
                            for info in existing_map.values()
                            for sig in info["sigs"].keys()
                        }
                        cand_core = _core(upos, feats)
                        if (feats or (upos != "X" and upos not in dom_upos)) and cand_core not in existing_cores:
                            slot = existing_map[st_norm]
                            slot["count"] += 1
                            slot["lemmas"][lemma or w] += 1
                            slot["sigs"][(upos, feats)] += 1
                            new_morph_variants += 1

    return {
        "kaikki_entries": entries_read,
        "kaikki_oov_forms_added": oov_forms_added,
        "kaikki_existing_sigs_enriched": enriched_existing,
        "kaikki_new_morph_variants": new_morph_variants,
        "kaikki_lemma_classes": len(lemma_meta) if lemma_meta is not None else 0,
    }


def decode_liepa3_stress(word: str, phonemes: str) -> str | None:
    """Decode one LIEPA-3 pronunciation string into accented Lithuanian spelling, or None."""
    from ..phonology import nucleus_groups

    w = word_key(word)
    if not w or not w.isalpha() or len(w) > 30 or should_skip_stress(w):
        return None
    ortho_groups = nucleus_groups(w)
    if not ortho_groups:
        return None
    toks = [t for t in str(phonemes or "").strip().split() if t]
    if not toks:
        return None

    phon_nuclei: list[tuple[str, str | None]] = []
    i = 0
    n = len(toks)
    while i < n:
        tok = toks[i]
        if tok in LIEPA3_ALL_VOWELS:
            if tok in LIEPA3_ACUTE_VOWELS:
                stress_kind: str | None = "acute"
            elif tok in LIEPA3_TILDE_VOWELS:
                stress_kind = "tilde"
            elif tok in LIEPA3_SHORT_STRESSED_VOWELS:
                stress_kind = "short_or_mixed"
            else:
                stress_kind = None

            if i + 1 < n and toks[i + 1] not in LIEPA3_ALL_VOWELS:
                nxt = toks[i + 1]
                after_nxt = toks[i + 2] if i + 2 < n else ""
                if after_nxt not in LIEPA3_ALL_VOWELS:
                    if nxt in LIEPA3_TILDE_CODAS:
                        if stress_kind is None or stress_kind == "short_or_mixed":
                            stress_kind = "tilde"
                        i += 1
                    elif nxt in LIEPA3_UNSTRESSED_CODAS:
                        i += 1
            phon_nuclei.append((tok, stress_kind))
        i += 1

    if len(phon_nuclei) != len(ortho_groups):
        return None
    stressed = [(idx, kind) for idx, (_tok, kind) in enumerate(phon_nuclei) if kind is not None]
    if len(stressed) != 1:
        return None

    syl_idx, kind = stressed[0]
    acc = "short" if kind == "short_or_mixed" else kind
    cand = mark_word(w, syl_idx, acc).casefold()
    if stress_of(cand) is None or validate_kirtis(cand):
        return None
    return cand


def ingest_g2p_lexicon(
    agg: dict[str, dict[str, dict[str, Any]]],
    *,
    tsv_path: Path | None = None,
    allow_download: bool = False,
) -> dict[str, Any]:
    """Decode `svogunas/g2p-lt-lexicon` and add validated OOV words to `agg`."""
    resolved_tsv = tsv_path
    if resolved_tsv is None:
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as exc:
            return {"g2p_skipped": f"Install corpus extras (`pip install 'kirtis[corpus]'`): {exc}"}
        try:
            resolved_tsv = Path(
                hf_hub_download(
                    "svogunas/g2p-lt-lexicon",
                    "lexicon.tsv",
                    repo_type="dataset",
                    local_files_only=not allow_download,
                )
            )
        except Exception as exc:
            return {"g2p_skipped": str(exc)}

    rows_read = 0
    decoded_ok = 0
    overlap_checked = 0
    overlap_exact = 0
    overlap_pos = 0
    oov_added = 0

    with resolved_tsv.open("r", encoding="utf-8") as fh:
        for idx, line in enumerate(fh):
            if idx == 0 and line.lower().startswith("word\t"):
                continue
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) != 2:
                continue
            raw_w, phonemes = parts
            rows_read += 1
            cand = decode_liepa3_stress(raw_w, phonemes)
            if not cand:
                continue
            decoded_ok += 1
            w = word_key(cand)

            if w in agg:
                if len(agg[w]) == 1:
                    gold_form = next(iter(agg[w].keys()))
                    overlap_checked += 1
                    if cand == gold_form:
                        overlap_exact += 1
                        overlap_pos += 1
                    else:
                        s_c, s_g = stress_of(cand), stress_of(gold_form)
                        if s_c and s_g and s_c[0] == s_g[0]:
                            overlap_pos += 1
                continue

            slot = agg[w][cand]
            slot["count"] += 1
            slot["lemmas"][w] += 1
            slot["sigs"][("X", ())] += 1
            oov_added += 1

    return {
        "g2p_rows_read": rows_read,
        "g2p_decoded_ok": decoded_ok,
        "g2p_oov_added": oov_added,
        "g2p_overlap_checked": overlap_checked,
        "g2p_overlap_exact_acc": round(overlap_exact / max(1, overlap_checked), 4),
        "g2p_overlap_pos_acc": round(overlap_pos / max(1, overlap_checked), 4),
    }


def build_lexicon(
    out_db: Path | None = None,
    *,
    sources_dir: Path | None = None,
    max_rows: int = TRAIN_ROW_LIMIT,
    use_kaikki: bool = True,
    use_g2p: bool = True,
    download_sources: bool = False,
) -> dict[str, Any]:
    """Compile the full Lithuanian morphological & stress SQLite database."""
    try:
        import pyarrow.parquet as pq
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise ImportError(
            "build_lexicon requires optional `[corpus]` dependencies. "
            "Install with: pip install 'kirtis[corpus]'"
        ) from exc

    t0 = time.perf_counter()
    target_db = resolve_lexicon_db(out_db)
    src_root = sources_dir or (default_cache_dir() / "sources")

    parquet_path = hf_hub_download(
        "meldynamics/lt-stressed-corpus",
        "data/default/train.parquet",
        repo_type="dataset",
        local_files_only=not download_sources,
    )
    pf = pq.ParquetFile(parquet_path)

    agg: dict[str, dict[str, dict[str, Any]]] = defaultdict(
        lambda: defaultdict(lambda: {"lemmas": defaultdict(int), "sigs": defaultdict(int), "count": 0})
    )

    rows_seen = 0
    tokens_kept = 0
    for batch in pf.iter_batches(batch_size=4096, columns=["tokens"]):
        col = batch.column("tokens").to_pylist()
        for sent_tokens in col:
            if rows_seen >= max_rows:
                break
            rows_seen += 1
            for tok in sent_tokens or []:
                if not tok.get("is_word_token", True):
                    continue
                if tok.get("contains_digit") or tok.get("is_roman_numeral") or tok.get("is_gap_token"):
                    continue
                if tok.get("stress_source") == "phonology_engine":
                    continue
                form = str(tok.get("form") or "")
                stressed_raw = str(tok.get("stressed_form") or "")
                if not form or not stressed_raw or not form[0].isalpha():
                    continue
                w = word_key(form)
                if not w.isalpha() or len(w) > 30 or should_skip_stress(form):
                    continue
                st_norm = normalize_kirtis(stressed_raw).casefold()
                if word_key(st_norm) != w:
                    continue
                if stress_of(st_norm) is None or validate_kirtis(st_norm):
                    continue

                lemma_raw = strip_kirtis(str(tok.get("lemma") or w)).casefold()
                upos = str(tok.get("upos") or "X")
                feats = parse_feats(tok.get("feats"))

                slot = agg[w][st_norm]
                slot["count"] += 1
                slot["lemmas"][lemma_raw or w] += 1
                slot["sigs"][(upos, feats)] += 1
                tokens_kept += 1
        if rows_seen >= max_rows:
            break

    lemma_meta: dict[tuple[str, str], dict[str, str]] = {}
    kaikki_stats: dict[str, Any] = {}
    if use_kaikki:
        kpath = ensure_kaikki_jsonl(src_root / "kaikki-lt.jsonl", allow_download=download_sources)
        if kpath is not None:
            kaikki_stats = ingest_kaikki(agg, kpath, lemma_meta=lemma_meta)
        else:
            kaikki_stats = {"kaikki_skipped": f"not cached at {src_root / 'kaikki-lt.jsonl'}"}

    g2p_stats: dict[str, Any] = {}
    if use_g2p:
        g2p_stats = ingest_g2p_lexicon(agg, allow_download=download_sources)

    target_db.parent.mkdir(parents=True, exist_ok=True)
    tmp_db = target_db.with_suffix(".sqlite.tmp")
    tmp_db.unlink(missing_ok=True)

    conn = sqlite3.connect(str(tmp_db))
    conn.execute("PRAGMA journal_mode = OFF")
    conn.execute("PRAGMA synchronous = OFF")
    conn.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
    conn.execute(
        """
        CREATE TABLE words (
            word TEXT PRIMARY KEY,
            is_homograph INTEGER NOT NULL,
            total_count INTEGER NOT NULL,
            default_form TEXT NOT NULL,
            default_lemma TEXT NOT NULL,
            variants_json TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE lemmas (
            lemma TEXT NOT NULL,
            upos TEXT NOT NULL,
            accent_class TEXT NOT NULL,
            canonical_form TEXT NOT NULL,
            PRIMARY KEY (lemma, upos)
        )
        """
    )

    batch_rows = []
    homograph_count = 0
    for w, st_map in agg.items():
        raw_total = sum(v["count"] for v in st_map.values())
        kept = []
        for st_form, info in st_map.items():
            cnt = info["count"]
            if len(st_map) > 1 and raw_total >= 50 and cnt == 1 and (cnt / raw_total) < 0.02:
                continue
            top_lemma = max(info["lemmas"].items(), key=lambda x: x[1])[0]
            sigs_sorted = sorted(info["sigs"].items(), key=lambda x: -x[1])[:12]
            sigs_out = [[upos, dict(feats), scnt] for (upos, feats), scnt in sigs_sorted]
            kept.append({"form": st_form, "lemma": top_lemma, "count": cnt, "sigs": sigs_out})
        if not kept:
            continue
        kept.sort(key=lambda x: -x["count"])
        total_cnt = sum(x["count"] for x in kept)
        is_hom = 1 if len(kept) > 1 else 0
        if is_hom:
            homograph_count += 1
        batch_rows.append(
            (
                w,
                is_hom,
                total_cnt,
                kept[0]["form"],
                kept[0]["lemma"],
                json.dumps(kept, ensure_ascii=False, separators=(",", ":")),
            )
        )

    conn.executemany(
        "INSERT INTO words (word, is_homograph, total_count, default_form, default_lemma, variants_json) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        batch_rows,
    )
    conn.execute("CREATE INDEX idx_words_lemma ON words(default_lemma)")
    lemma_rows = [
        (lem, upos, info["accent_class"], info["canonical_form"])
        for (lem, upos), info in lemma_meta.items()
        if info.get("accent_class")
    ]
    conn.executemany(
        "INSERT INTO lemmas (lemma, upos, accent_class, canonical_form) VALUES (?, ?, ?, ?)",
        lemma_rows,
    )
    meta_pairs = [
        ("train_row_limit", str(max_rows)),
        ("unique_words", str(len(batch_rows))),
        ("homographs", str(homograph_count)),
        ("lemmas_with_accent_class", str(len(lemma_rows))),
        ("built_at_utc", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())),
    ]
    conn.executemany("INSERT INTO meta (key, value) VALUES (?, ?)", meta_pairs)
    conn.commit()
    ending_stats = store_ending_rules(conn)
    conn.execute("VACUUM")
    conn.close()
    tmp_db.replace(target_db)

    elapsed = round(time.perf_counter() - t0, 2)
    return {
        "rows_scanned": rows_seen,
        "tokens_kept": tokens_kept,
        "unique_words": len(batch_rows),
        "multi_stress_homographs": homograph_count,
        "lemmas_with_accent_class": len(lemma_rows),
        "db_path": str(target_db),
        "db_mb": round(target_db.stat().st_size / (1024 * 1024), 2),
        "elapsed_s": elapsed,
        "ending_rules": ending_stats["ending_rules"],
        **kaikki_stats,
        **g2p_stats,
    }
