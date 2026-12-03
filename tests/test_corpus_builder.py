from collections import defaultdict
from pathlib import Path
from typing import Any

from kirtis.corpus.builder import (
    decode_liepa3_stress,
    ingest_g2p_lexicon,
    ingest_kaikki,
    parse_kaikki_entry,
)


def test_parse_kaikki_and_duplicate_guard():
    entry = {
        "word": "šilas",
        "pos": "noun",
        "forms": [
            {"form": "ši\u0300las", "tags": ["nominative", "singular", "masculine"]},
            {"form": "ši\u0300lo", "tags": ["genitive", "singular", "masculine"]},
            {"form": "bogus", "tags": ["dialectal"]},
        ],
    }
    rows = parse_kaikki_entry(entry)
    assert any(r[0] == "šilo" and r[1] == "šìlo" and r[3] == "NOUN" for r in rows)
    assert all(r[1] != "bogus" for r in rows)


def test_ingest_kaikki_skips_duplicate_morph_signature(tmp_path: Path):
    import json

    agg: dict[str, dict[str, dict[str, Any]]] = defaultdict(
        lambda: defaultdict(lambda: {"lemmas": defaultdict(int), "sigs": defaultdict(int), "count": 0})
    )
    # Pre-seed pagálbiniai with Masc Nom Plur in corpus
    agg["pagalbiniai"]["pagálbiniai"]["count"] = 10
    agg["pagalbiniai"]["pagálbiniai"]["lemmas"]["pagalbinis"] = 10
    agg["pagalbiniai"]["pagálbiniai"]["sigs"][("ADJ", (("Case", "Nom"), ("Gender", "Masc"), ("Number", "Plur")))] = 10

    kaikki_file = tmp_path / "kaikki.jsonl"
    kaikki_file.write_text(
        json.dumps(
            {
                "word": "pagalbinis",
                "pos": "adj",
                "forms": [
                    {"form": "pagalbìniai", "tags": ["nominative", "plural", "masculine"]},
                    {"form": "pagálbinių", "tags": ["genitive", "plural", "masculine"]},
                ],
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    stats = ingest_kaikki(agg, kaikki_file)
    assert stats["kaikki_new_morph_variants"] == 0
    assert stats["kaikki_oov_forms_added"] == 1
    assert "pagalbìniai" not in agg["pagalbiniai"]
    assert "pagálbinių" in agg["pagalbinių"]


def test_liepa3_decoder_bare_short_vowels_never_over_acute(tmp_path: Path):
    # Bare `E` must decode to short grave `alèrgiški`, never `alérgiški`
    decoded = decode_liepa3_stress("alergiški", "a l E r g' i sh k' i")
    assert decoded == "alèrgiški"

    tsv = tmp_path / "g2p.tsv"
    tsv.write_text("word\tphon\nžodis\tzh oO d' i s\n", encoding="utf-8")
    agg: dict[str, dict[str, dict[str, Any]]] = defaultdict(
        lambda: defaultdict(lambda: {"lemmas": defaultdict(int), "sigs": defaultdict(int), "count": 0})
    )
    st = ingest_g2p_lexicon(agg, tsv_path=tsv)
    assert st["g2p_oov_added"] == 1
    assert "žõdis" in agg["žodis"]
