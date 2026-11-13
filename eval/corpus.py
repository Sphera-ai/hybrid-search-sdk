from __future__ import annotations

import base64
import binascii
import hashlib
import json
import logging
from dataclasses import dataclass
from pathlib import Path

import requests as req

from tests.demo_docs import DEMO_DOCS

"""Demo corpus loader: downloads each demo document once, caches the raw
bytes locally and rebuilds byte-identical ``data:`` URI documents for
ingest. Serving cached bytes makes every run see the same extraction
pipeline output, hence the same chunks and (for tree collections) the
same deterministic chunk ids.
"""

logger = logging.getLogger(__name__)

DEFAULT_CORPUS = [
    "test_hockey",
    "test_basket",
    "test_videogames",
    "test_tennis",
    "test_file_dolci",
]

CACHE_DIR = Path(__file__).resolve().parent / "data" / "cache"

DOWNLOAD_TIMEOUT_SECONDS = 30
MIN_CORPUS_SIZE = 3

_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_10_1) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/39.0.2171.95 Safari/537.36"
    )
}


@dataclass
class CorpusDoc:
    file_id: str
    url: str
    mime: str
    data_uri: str
    cache_hit: bool
    nbytes: int
    sha1: str


def mime_for_url(url: str) -> str:
    """Mime type for the data: URI matching the reader the service would
    pick when fetching the URL directly (pdf reader, plain text for md,
    html for the wiki-style pages)."""
    lowered = url.lower().split("?")[0]
    if lowered.endswith(".pdf"):
        return "application/pdf"
    if lowered.endswith((".md", ".txt", ".markdown", ".rst")):
        return "text/plain"
    return "text/html"


def _cache_paths(file_id: str) -> tuple[Path, Path]:
    return CACHE_DIR / f"{file_id}.bin", CACHE_DIR / f"{file_id}.meta.json"


def _load_cached(file_id: str) -> CorpusDoc | None:
    bytes_path, meta_path = _cache_paths(file_id)
    if not bytes_path.exists() or not meta_path.exists():
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        data = bytes_path.read_bytes()
    except (OSError, ValueError) as exc:
        logger.warning("Corrupted cache entry for %s: %s", file_id, exc)
        return None
    return _doc_from_bytes(file_id, meta["url"], meta["mime"], data, cache_hit=True)


def _doc_from_bytes(
    file_id: str, url: str, mime: str, data: bytes, *, cache_hit: bool
) -> CorpusDoc:
    encoded = base64.b64encode(data).decode("ascii")
    return CorpusDoc(
        file_id=file_id,
        url=url,
        mime=mime,
        data_uri=f"data:{mime};base64,{encoded}",
        cache_hit=cache_hit,
        nbytes=len(data),
        sha1=hashlib.sha1(data).hexdigest(),
    )


def _download(url: str) -> bytes:
    response = req.get(url, headers=_HEADERS, timeout=DOWNLOAD_TIMEOUT_SECONDS)
    response.raise_for_status()
    return response.content


def load_corpus(file_ids: list[str]) -> tuple[list[CorpusDoc], list[str]]:
    """Return (docs, failed_file_ids); a download failure only warns as
    long as enough documents remain for a meaningful comparison."""
    unknown = [fid for fid in file_ids if fid not in DEMO_DOCS]
    if unknown:
        raise ValueError(
            f"unknown corpus file_ids (not in tests/demo_docs.DEMO_DOCS): {unknown}"
        )

    docs: list[CorpusDoc] = []
    failed: list[str] = []
    for file_id in file_ids:
        url = DEMO_DOCS[file_id]
        doc = _load_cached(file_id)
        if doc is None:
            try:
                data = _download(url)
            except (req.RequestException, binascii.Error) as exc:
                logger.warning("download failed for %s (%s): %s", file_id, url, exc)
                failed.append(file_id)
                continue
            mime = mime_for_url(url)
            doc = _doc_from_bytes(file_id, url, mime, data, cache_hit=False)
            bytes_path, meta_path = _cache_paths(file_id)
            bytes_path.parent.mkdir(parents=True, exist_ok=True)
            bytes_path.write_bytes(data)
            meta_path.write_text(
                json.dumps({"url": url, "mime": mime}), encoding="utf-8"
            )
        docs.append(doc)

    # a small explicitly-requested corpus is fine; only download failures
    # must not shrink the corpus below a meaningful size
    if failed and len(docs) < MIN_CORPUS_SIZE:
        raise RuntimeError(
            f"only {len(docs)} corpus documents available (need {MIN_CORPUS_SIZE}); "
            f"failed: {failed}"
        )
    if failed:
        logger.warning("continuing with %d of %d documents", len(docs), len(file_ids))
    return docs, failed


def canonical_key(file_id: str, text: str) -> str:
    """Collection-independent identity of a chunk: flat chunks have
    random Typesense ids while tree children are deterministic, so the
    comparison across collections goes through (file_id, sha1(text))."""
    return f"{file_id}:{hashlib.sha1(text.encode('utf-8')).hexdigest()}"
