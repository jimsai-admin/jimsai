"""fetch_corpus.py — real text for M-DB (the database-as-model experiment).

Sources (open licences, provenance recorded in data/manifest.json):
  en   WikiText-103 raw (Wikipedia Good/Featured articles), CC-BY-SA-3.0, via Hugging Face
  yo   Yoruba Wikipedia dump (dumps.wikimedia.org), CC-BY-SA
  pcm  Nigerian Pidgin Wikipedia dump (dumps.wikimedia.org), CC-BY-SA

Output: data/<lang>.txt — one sentence per line, light markup cleanup only. The text is
prose people wrote, not generated to pass a test; held-out evaluation sentences are
drawn from it by the experiment with a fixed split.

Run: .venv/Scripts/python.exe experiments/dbmodel/fetch_corpus.py [en] [yo] [pcm]
"""

from __future__ import annotations

import bz2
import json
import re
import sys
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

DATA = Path(__file__).parent / "data"
UA = "JimsAI-MDB-research/0.1 (jimstechinnovations@gmail.com)"

SOURCES = {
    "en": {
        "urls": [
            "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-103-raw-v1/train-00000-of-00002.parquet",
            "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-103-raw-v1/train-00001-of-00002.parquet",
        ],
        "license": "CC-BY-SA-3.0 (WikiText-103 / Wikipedia)",
        "kind": "wikitext_parquet",
    },
    "yo": {
        "urls": ["https://dumps.wikimedia.org/yowiki/latest/yowiki-latest-pages-articles.xml.bz2"],
        "license": "CC-BY-SA-4.0 (Wikipedia)",
        "kind": "mediawiki_dump",
    },
    "pcm": {
        "urls": ["https://dumps.wikimedia.org/pcmwiki/latest/pcmwiki-latest-pages-articles.xml.bz2"],
        "license": "CC-BY-SA-4.0 (Wikipedia)",
        "kind": "mediawiki_dump",
    },
}

_SENT_END = re.compile(r"(?<=[.!?])\s+(?=[\"'(\[]?[A-ZÀ-ÖØ-ÞỌẸṢ0-9])")


def _download(url: str) -> Path:
    DATA.mkdir(parents=True, exist_ok=True)
    dest = DATA / "raw" / url.rsplit("/", 1)[-1]
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(req, timeout=120) as r, tmp.open("wb") as fh:
        while chunk := r.read(1 << 20):
            fh.write(chunk)
    tmp.replace(dest)
    return dest


def _sentences(paragraph: str):
    paragraph = re.sub(r"\s+", " ", paragraph).strip()
    for s in _SENT_END.split(paragraph):
        s = s.strip()
        # Prose sentences only: enough words, mostly letters (drops tables/lists/refs).
        words = s.split()
        if 4 <= len(words) <= 60 and sum(c.isalpha() for c in s) > 0.6 * len(s):
            yield s


def _wikitext_lines(path: Path):
    import pyarrow.parquet as pq

    for batch in pq.ParquetFile(path).iter_batches(columns=["text"], batch_size=4096):
        for line in batch.column(0).to_pylist():
            line = (line or "").strip()
            if not line or line.startswith("="):  # blank / " = Heading = "
                continue
            # Undo WikiText's tokenisation markers: " @-@ " -> "-", " @,@ " -> ",", " @.@ " -> "."
            line = re.sub(r" @(.)@ ", r"\1", line)
            line = re.sub(r" ([.,;:!?)\]'])", r"\1", line)
            line = re.sub(r"([(\[]) ", r"\1", line)
            yield line


_TEMPLATE = re.compile(r"\{\{[^{}]*\}\}")
_TABLE = re.compile(r"\{\|.*?\|\}", re.S)
_REF = re.compile(r"<ref[^>]*/>|<ref[^>]*>.*?</ref>", re.S | re.I)
_TAG = re.compile(r"<[^>]+>")
_LINK = re.compile(r"\[\[(?:[^|\]]*\|)?([^\]]*)\]\]")
_EXTLINK = re.compile(r"\[https?://\S+\s*([^\]]*)\]")


def _clean_wikitext(text: str) -> str:
    for _ in range(4):  # nested templates collapse from the inside out
        text = _TEMPLATE.sub(" ", text)
    text = _TABLE.sub(" ", text)
    text = _REF.sub(" ", text)
    text = re.sub(r"\[\[(?:File|Image|Fáìlì|Àwòrán|Category|Ẹ̀ka)[^\]]*\]\]", " ", text, flags=re.I)
    text = _LINK.sub(r"\1", text)
    text = _EXTLINK.sub(r"\1", text)
    text = _TAG.sub(" ", text)
    text = re.sub(r"'{2,}", "", text)
    return text


def _dump_paragraphs(path: Path):
    with bz2.open(path, "rb") as fh:
        ns = ""
        for _, el in ET.iterparse(fh, events=("end",)):
            tag = el.tag.rsplit("}", 1)[-1]
            if tag == "page":
                ns_el = next((c for c in el if c.tag.endswith("ns")), None)
                text_el = el.find(".//{*}text")
                if ns_el is not None and ns_el.text == "0" and text_el is not None and text_el.text:
                    body = text_el.text
                    if not body.lstrip().lower().startswith("#redirect"):
                        for para in _clean_wikitext(body).split("\n"):
                            para = para.strip()
                            if para and not para.startswith(("=", "*", "#", "|", "!", ":", ";")):
                                yield para
                el.clear()


def fetch(lang: str) -> dict:
    src = SOURCES[lang]
    out = DATA / f"{lang}.txt"
    n_sent = n_tok = 0
    with out.open("w", encoding="utf-8") as fh:
        for url in src["urls"]:
            path = _download(url)
            paras = _wikitext_lines(path) if src["kind"] == "wikitext_parquet" else _dump_paragraphs(path)
            for para in paras:
                for s in _sentences(para):
                    fh.write(s + "\n")
                    n_sent += 1
                    n_tok += len(s.split())
    return {"lang": lang, "sentences": n_sent, "tokens": n_tok, "urls": src["urls"],
            "license": src["license"], "retrieved_at": datetime.now(timezone.utc).isoformat()}


def main(argv: list[str]) -> int:
    langs = argv or ["en", "yo", "pcm"]
    manifest_path = DATA / "manifest.json"
    DATA.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    for lang in langs:
        info = fetch(lang)
        manifest[lang] = info
        print(f"  {lang}: {info['sentences']:,} sentences, {info['tokens']:,} tokens")
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
