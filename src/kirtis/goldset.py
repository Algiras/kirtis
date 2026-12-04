"""Hand-stressed ("gold") evaluation text: fetch, extract and parse it without ever shipping it.

The only public hand-stressed Lithuanian running text found so far is a copyrighted teaching
book, so nothing in this module contains its text. `load_gold_sentences()` either reads a file
the user supplies (the book's PDF, or any hand-accented text as `.jsonl` / `.txt`) or downloads
the PDF from the Internet Archive into the local cache at run time. PDF extraction needs the
optional `pdfminer.six` package; everything else is zero-dependency.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
import urllib.request
from pathlib import Path
from typing import Any

from .morphology import default_cache_dir
from .phonology import STRESS_SET, TOKEN_RE, normalize_kirtis, strip_kirtis, word_key

GOLD_SOURCE: dict[str, Any] = {
    "id": "chrestomatija-2014",
    "title": "Kirčiuotų tekstų chrestomatija. Lietuvių poezija ir proza",
    "editor": "Vidas Kavaliauskas",
    "publisher": "Lietuvos edukologijos universitetas, Vilnius",
    "year": 2014,
    "isbn": "978-609-417-088-1",
    "genre": "literary: 50 Lithuanian authors, poetry (pp. 11-92) and prose (pp. 93-199)",
    "stress_norm": "hand-stressed by the editor after Dabartinės lietuvių kalbos žodynas (7th ed., 2012) and VLKK recommendations",
    "licence": "All rights reserved (© Vidas Kavaliauskas, Lietuvos edukologijos universitetas, 2014). "
    "Not redistributed here: fetched at run time for local evaluation only.",
    "url": "http://web.archive.org/web/20220120104613id_/http://www.esparama.lt/documents/10157/490675/"
    "2014_Kirciuotu_tekstu_chrestomatija_mok_knyga.pdf",
    "sha256": "ca9cfefedf69e7b7f81f1f510369f1d13579302c15e5bd4b9be3af2f5c4d7b09",
}

# Printed page numbers equal PDF page numbers in this book.
FIRST_TEXT_PAGE = 11
FIRST_PROSE_PAGE = 93
LAST_TEXT_PAGE = 199
# Unpunctuated verse can run for a whole page; longer segments are cut at verse-line ends.
MAX_SEGMENT_WORDS = 60
EXTRACTION_VERSION = 1

_SENT_END_RE = re.compile(r"[.!?…]+[\"'“”’)\]]*")
_OPENERS = "„\"'(–—-"
_LINE_BREAK = "\n"
_PHANTOM_SPACE_PT = 0.5


def stress_mark_count(text: str) -> int:
    """Number of Lithuanian stress marks (grave, acute, tilde) in `text`."""
    return sum(1 for ch in unicodedata.normalize("NFD", normalize_kirtis(text)) if ch in STRESS_SET)


def normalize_gold_text(text: str) -> str:
    """NFC text without soft hyphens or the typesetter's explicit dot on `i`, `į`, `j`.

    The book's font keeps the dot of `i`/`į` under a stress mark by writing U+0307. That is
    typography, not an accent: the dotted and undotted spellings are the same word.
    `normalize_kirtis` drops the dot only when it directly follows `i`, so `į` is handled here.
    """
    out: list[str] = []
    base = ""
    for ch in unicodedata.normalize("NFD", text.replace("\u00ad", "").replace("\u00a0", " ")):
        if not unicodedata.combining(ch):
            base = ch
        elif ch == "\u0307" and base in "iIjJ":
            continue
        out.append(ch)
    return unicodedata.normalize("NFC", "".join(out))


def _normalize_line(line: str) -> str:
    return re.sub(r"[ \t]+", " ", normalize_gold_text(line)).strip()


def _join_hyphenated(lines: list[str]) -> list[str]:
    """Undo end-of-line hyphenation: `nesu-` + `sodintų` -> `nesusodintų`."""
    out: list[str] = []
    for line in lines:
        if out and len(out[-1]) >= 2 and out[-1].endswith("-") and not out[-1][-2].isspace() and line[:1].islower():
            prev_last_alpha = unicodedata.category(out[-1][-2])[0] in ("L", "M")
            if prev_last_alpha:
                out[-1] = out[-1][:-1] + line
                continue
        out.append(line)
    return out


def clean_page_lines(page_text: str) -> list[str]:
    """Text lines of one extracted page that carry at least one stress mark.

    Running heads, page numbers, author and title lines, and source citations are all unmarked
    in the book, so "has a stress mark" is the whole noise filter.
    """
    lines = [ln for ln in (_normalize_line(raw) for raw in page_text.splitlines()) if ln]
    return [ln for ln in _join_hyphenated(lines) if stress_mark_count(ln) > 0]


def _word_count(text: str) -> int:
    return sum(1 for t in TOKEN_RE.findall(text) if t[0].isalpha())


def split_gold_sentences(lines: list[str], max_words: int = MAX_SEGMENT_WORDS) -> list[str]:
    """Split kept lines into sentences at `.!?…` followed by a capital, an opening quote or a dash.

    A segment longer than `max_words` words (unpunctuated verse) is cut at line ends.
    """
    text = _LINE_BREAK.join(lines)
    pieces: list[str] = []
    start = 0
    for m in _SENT_END_RE.finditer(text):
        rest = text[m.end() :]
        stripped = rest.lstrip()
        if not stripped or rest == stripped:
            continue
        nxt = stripped[0]
        if nxt.isupper() or nxt in _OPENERS:
            pieces.append(text[start : m.end()])
            start = m.end()
    pieces.append(text[start:])

    out: list[str] = []
    for piece in pieces:
        chunk: list[str] = []
        chunk_words = 0
        for line in (ln.strip() for ln in piece.split(_LINE_BREAK)):
            if not line:
                continue
            n = _word_count(line)
            if chunk and chunk_words + n > max_words:
                out.append(" ".join(chunk))
                chunk, chunk_words = [], 0
            chunk.append(line)
            chunk_words += n
        if chunk:
            out.append(" ".join(chunk))
    return out


def gold_words(sentence: str) -> tuple[list[str], list[str]]:
    """`(plain_words, accented_words)` of one hand-accented sentence, aligned one to one."""
    gold = [normalize_kirtis(t) for t in TOKEN_RE.findall(normalize_kirtis(sentence)) if t[0].isalpha()]
    plain = [t for t in TOKEN_RE.findall(strip_kirtis(sentence)) if t[0].isalpha()]
    if len(plain) != len(gold) or any(word_key(p) != word_key(g) for p, g in zip(plain, gold, strict=False)):
        return [], []
    return plain, gold


def sentences_from_pages(
    page_texts: list[str],
    *,
    first_page: int = FIRST_TEXT_PAGE,
    last_page: int = LAST_TEXT_PAGE,
    prose_from: int = FIRST_PROSE_PAGE,
    min_words: int = 3,
) -> list[dict[str, Any]]:
    """Gold sentences `{text, page, part}` from per-page extracted text (`page_texts[0]` is page 1)."""
    rows: list[dict[str, Any]] = []
    for page_no, page_text in enumerate(page_texts, start=1):
        if page_no < first_page or page_no > last_page:
            continue
        part = "prose" if page_no >= prose_from else "poetry"
        for sent in split_gold_sentences(clean_page_lines(page_text)):
            if _word_count(sent) >= min_words and stress_mark_count(sent) > 0:
                rows.append({"text": sent, "page": page_no, "part": part})
    return rows


def pdf_page_texts(pdf_path: Path) -> list[str]:
    """Text of every page of a PDF (needs `pdfminer.six`)."""
    try:
        from pdfminer.high_level import extract_pages
        from pdfminer.layout import LTChar, LTTextContainer, LTTextLine
    except ImportError as exc:  # pragma: no cover - exercised only without the optional extra
        raise RuntimeError('PDF extraction needs pdfminer.six: pip install "kirtis[gold]"') from exc

    def line_text(line: Any) -> str:
        chars = list(line)
        out: list[str] = []
        for i, ch in enumerate(chars):
            text = ch.get_text()
            if isinstance(ch, LTChar) and text == " ":
                nxt = next((c for c in chars[i + 1 :] if isinstance(c, LTChar)), None)
                # The book's invisible discretionary hyphens decode as a "space" that does not
                # move the pen (measured advance <= 0.03 pt); the tightest real space in the
                # book advances 1.16 pt.
                if nxt is not None and nxt.x0 - ch.x0 < _PHANTOM_SPACE_PT:
                    continue
            out.append(text)
        return "".join(out)

    pages: list[str] = []
    for layout in extract_pages(str(pdf_path)):
        lines: list[str] = []
        for box in layout:
            if isinstance(box, LTTextContainer):
                lines.extend(line_text(ln).rstrip("\n") for ln in box if isinstance(ln, LTTextLine))
        pages.append("\n".join(lines))
    return pages


def gold_cache_dir() -> Path:
    return default_cache_dir() / "gold"


def fetch_gold_pdf(dest: Path | None = None, *, timeout: float = 120.0) -> Path:
    """Download the source PDF into the local cache (checksum-verified) and return its path."""
    target = dest or gold_cache_dir() / f"{GOLD_SOURCE['id']}.pdf"
    if not target.is_file():
        req = urllib.request.Request(str(GOLD_SOURCE["url"]), headers={"User-Agent": "kirtis-benchmark/0.1"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = resp.read()
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    if digest != GOLD_SOURCE["sha256"]:
        raise RuntimeError(f"{target.name}: unexpected SHA-256 {digest}; delete the file to download it again.")
    return target


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            obj = json.loads(line)
            rows.append(
                {
                    "text": _normalize_line(str(obj.get("text") or "")),
                    "page": int(obj.get("page") or 0),
                    "part": str(obj.get("part") or "unknown"),
                }
            )
    return [r for r in rows if r["text"]]


def _read_txt(path: Path) -> list[dict[str, Any]]:
    """One hand-accented sentence per line; `# part: <name>` lines set the genre of what follows."""
    rows: list[dict[str, Any]] = []
    part = "unknown"
    for line in path.read_text(encoding="utf-8").splitlines():
        text = _normalize_line(line)
        if text.startswith("#"):
            m = re.match(r"#\s*part\s*:\s*(\S+)", text)
            if m:
                part = m.group(1)
            continue
        if text:
            rows.append({"text": text, "page": 0, "part": part})
    return rows


def load_gold_sentences(path: Path | None = None, *, download: bool = True) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Return `(sentences, source)` for the gold set.

    `path` may be the book's PDF, a `.jsonl` file of `{"text", "page"?, "part"?}` rows, or a
    `.txt` file with one hand-accented sentence per line. With no path, the extraction cached
    under `~/.cache/kirtis/gold` is used, downloading and extracting the PDF first if needed.
    """
    if path is not None:
        path = Path(path).expanduser()
        if path.suffix.lower() == ".pdf":
            return sentences_from_pages(pdf_page_texts(path)), {**GOLD_SOURCE, "supplied_by_user": True}
        rows = _read_jsonl(path) if path.suffix.lower() in (".jsonl", ".json") else _read_txt(path)
        return rows, {"id": path.stem, "supplied_by_user": True, "licence": "user-supplied file"}

    cached = gold_cache_dir() / f"{GOLD_SOURCE['id']}-v{EXTRACTION_VERSION}.jsonl"
    if cached.is_file():
        return _read_jsonl(cached), dict(GOLD_SOURCE)
    pdf = gold_cache_dir() / f"{GOLD_SOURCE['id']}.pdf"
    if not pdf.is_file() and not download:
        raise FileNotFoundError(f"No cached gold set under {gold_cache_dir()} and downloading is disabled.")
    rows = sentences_from_pages(pdf_page_texts(fetch_gold_pdf(pdf)))
    cached.parent.mkdir(parents=True, exist_ok=True)
    cached.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return rows, dict(GOLD_SOURCE)
