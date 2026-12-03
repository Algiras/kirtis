"""Full-language Lithuanian morphological & stress SQLite corpus compiler."""

from .builder import (
    KAIKKI_URL,
    TRAIN_ROW_LIMIT,
    build_lexicon,
    decode_liepa3_stress,
    ensure_kaikki_jsonl,
    ingest_g2p_lexicon,
    ingest_kaikki,
    parse_feats,
    parse_kaikki_entry,
)

__all__ = [
    "KAIKKI_URL",
    "TRAIN_ROW_LIMIT",
    "build_lexicon",
    "decode_liepa3_stress",
    "ensure_kaikki_jsonl",
    "ingest_g2p_lexicon",
    "ingest_kaikki",
    "parse_feats",
    "parse_kaikki_entry",
]
