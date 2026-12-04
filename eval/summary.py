from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import random
import time

import requests
from pydantic import BaseModel

from eval.corpus import CorpusDoc

"""LLM-generated document summary entries, indexed client-side like AVA
production does (ava/services/hybrid_search/core.py): one summary per
document, cached on disk, indexed as a plain searchable entry in the same
collection. Pattern and style copied from hybrid-search/search/contextual.py:
the eval package cannot import from the service, so the small helpers are
duplicated by design."""

logger = logging.getLogger(__name__)

_OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_APIKEY = os.getenv("OPENROUTER_APIKEY")
# env-driven config, read once per process (tests monkeypatch the attributes).
# The model env is shared with the contextual annotation: --with-summary is
# independent of --contextual, but reusing one cheap-model configuration keeps
# the experimental arms comparable (documented deviation: AVA routes the
# summary through the per-user cheap LLM engine instead).
LLM_MODEL = os.getenv("CONTEXTUAL_LLM_MODEL", "openai/gpt-4o-mini")
CACHE_DIR = os.getenv("SUMMARY_CACHE_DIR", "/tmp/ava_eval_summary_cache")
# output budget of the single per-document summary call, like AVA (_summarize)
LLM_MAX_TOKENS = 4096
# higher than the contextual timeout: a summary completion can be long
HTTP_TIMEOUT = float(os.getenv("SUMMARY_LLM_TIMEOUT", "120"))

# transient answers worth replaying (same policy as contextual.py)
_RETRYABLE_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})
_MAX_HTTP_RETRIES = 5
_RETRY_BASE_DELAY = 1.0
_RETRY_MAX_DELAY = 15.0
# LLM calls allowed for malformed output before giving up
_MAX_PARSE_ATTEMPTS = 3

_SEPARATOR = "\n--------------------\n"

_PROMPT_TEMPLATE = (
    "Summarize the following document.\n"
    "Preserve all the important information and detail. Keep dates, names, "
    "numbers, lists and tables in full and unaltered.\n"
    "Write it in markdown format if possible. Be organized. Try to be as "
    "concise as possible but do not compromise on important info.\n"
    "The summary should be in the same language as the document:\n\n"
    "Contents:\n{separator}{doc_contents}{separator}\n\n"
    "Answer in a JSON format with the following json schema:\n"
    "{schema}\n\n"
)


class SummaryGenerationError(RuntimeError):
    """Raised when the LLM summary fails or stays malformed after retries.

    Callers must not swallow this: indexing a document without its summary
    entry would silently unbalance the experimental arms.
    """


class SummaryRes(BaseModel):
    # same answer schema as AVA's SummaryRes (core.py)
    title: str
    summary: str


def _build_messages(doc_contents: str) -> list[dict[str, str]]:
    """Build the single user message, exactly like AVA: no system prompt,
    the AVA prompt template with the document contents and the answer
    schema."""
    prompt = _PROMPT_TEMPLATE.format(
        separator=_SEPARATOR,
        doc_contents=doc_contents,
        schema=json.dumps(SummaryRes.model_json_schema()),
    )
    return [{"role": "user", "content": prompt}]


def _error_message(response: requests.Response) -> str:
    """Extract a compact, human-readable message from an error response."""
    try:
        payload = response.json()
    except ValueError:
        payload = None
    if isinstance(payload, dict):
        error = payload.get("error")
        if isinstance(error, dict) and error.get("message"):
            return str(error["message"])
        if isinstance(error, str) and error:
            return error
    body = " ".join(response.text.split())
    return body[:300] if body else str(response.reason)


def _chat(messages: list[dict[str, str]]) -> str:
    """POST the chat request to OpenRouter, retrying transient failures
    (408/429/5xx, timeouts) with jittered exponential backoff; a definitive
    failure raises SummaryGenerationError."""
    if not OPENROUTER_APIKEY:
        raise SummaryGenerationError("OPENROUTER_APIKEY is not set")
    headers = {
        "Authorization": f"Bearer {OPENROUTER_APIKEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": LLM_MODEL,
        "messages": messages,
        # temperature 0 instead of AVA's LLM_LOW_TEMPERATURE (0.2): a
        # deterministic summary keeps the canonical key identical in both
        # collections (child_key_mismatches stays 0)
        "temperature": 0,
        "max_tokens": LLM_MAX_TOKENS,
        "response_format": {"type": "json_object"},
    }
    last_error = ""
    for attempt in range(_MAX_HTTP_RETRIES + 1):
        try:
            response = requests.post(
                _OPENROUTER_URL,
                headers=headers,
                data=json.dumps(payload),
                timeout=HTTP_TIMEOUT,
            )
        except requests.exceptions.RequestException as e:
            last_error = f"request failed: {e}"
        else:
            if response.ok:
                try:
                    result = response.json()
                    return result["choices"][0]["message"]["content"]
                except (ValueError, KeyError, IndexError, TypeError) as e:
                    last_error = f"malformed chat response: {e}"
            else:
                last_error = f"HTTP {response.status_code}: {_error_message(response)}"
                if response.status_code not in _RETRYABLE_STATUS_CODES:
                    raise SummaryGenerationError(
                        f"LLM request failed with {last_error}"
                    )
        if attempt == _MAX_HTTP_RETRIES:
            break
        delay = min(
            _RETRY_MAX_DELAY, _RETRY_BASE_DELAY * (2**attempt)
        ) * random.uniform(0.5, 1.5)
        logger.warning(
            f"summary generation: {last_error}; retrying in {delay:.1f}s "
            f"(attempt {attempt + 1}/{_MAX_HTTP_RETRIES})"
        )
        time.sleep(delay)
    raise SummaryGenerationError(
        f"LLM request failed after {_MAX_HTTP_RETRIES + 1} attempts: {last_error}"
    )


def _extract_json_object(raw: str) -> dict | None:
    """Parse the first JSON object of the answer (tolerating fences or
    stray text around it); None when nothing parseable is found."""
    text = (raw or "").strip()
    start = text.find("{")
    end = text.rfind("}")
    candidates = [text, text[start : end + 1] if 0 <= start < end else ""]
    for candidate in candidates:
        if not candidate:
            continue
        try:
            parsed = json.loads(candidate)
        except ValueError:
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


def _parse_summary(raw: str) -> tuple[str, str] | None:
    """Parse an LLM answer into (title, summary); None when the answer is
    malformed or the summary is missing/empty (like AVA's
    tool_result.get("summary", ""), but empty means malformed here: retry
    instead of indexing an empty entry)."""
    payload = _extract_json_object(raw)
    if payload is None:
        return None
    title = payload.get("title")
    summary = payload.get("summary")
    if not isinstance(title, str) or not isinstance(summary, str):
        return None
    if not summary.strip():
        return None
    return title, summary


def _cache_path(file: str) -> str:
    """Cache file for one document: sha1 of document.file (the data URI is
    byte-identical across runs and between the flat and tree ingests of the
    same document, so both reuse one LLM call)."""
    digest = hashlib.sha1(file.encode("utf-8")).hexdigest()
    return os.path.join(CACHE_DIR, f"{digest}.json")


def _read_cache(cache_path: str) -> tuple[str, str] | None:
    """Return the cached (title, summary); None on unreadable/corrupt
    files or when the cached summary is empty."""
    try:
        with open(cache_path, encoding="utf-8") as fh:
            payload = json.load(fh)
    except (OSError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None
    title = payload.get("title")
    summary = payload.get("summary")
    # "model" is metadata only: a different value does not invalidate
    if not isinstance(title, str) or not isinstance(summary, str) or not summary:
        return None
    return title, summary


def _write_cache(cache_path: str, model: str, title: str, summary: str) -> None:
    """Write the cache file atomically (tmp + rename): the same document is
    ingested into two collections and may be summarized concurrently."""
    os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
    payload = {"model": model, "title": title, "summary": summary}
    tmp_path = f"{cache_path}.{os.getpid()}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh)
    os.replace(tmp_path, cache_path)


def generate_summary(chunk_texts: list[str], file_id: str, file: str) -> str:
    """Return the summary of one document.

    Cache lookup is keyed by sha1(document.file); on a miss ONE LLM call
    generates the summary (retried up to _MAX_PARSE_ATTEMPTS times when
    the answer is malformed). Args:
        chunk_texts (list[str]): texts joined as the document contents
            (the runner passes the single raw document text).
        file_id (str): identifier used in log lines only.
        file (str): document.file (URL or data URI), used as cache key.
    Raises:
        SummaryGenerationError: on exhausted LLM failures or when the
            answer never parses to a non-empty summary.
    """
    doc_contents = "\n".join(chunk_texts)
    cache_path = _cache_path(file)
    cached = _read_cache(cache_path)
    if cached is not None:
        return cached[1]
    messages = _build_messages(doc_contents)
    last_error = ""
    for attempt in range(_MAX_PARSE_ATTEMPTS):
        raw = _chat(messages)
        parsed = _parse_summary(raw)
        if parsed is not None:
            _write_cache(cache_path, LLM_MODEL, parsed[0], parsed[1])
            # the title stays in the cache file only: like AVA, only the
            # summary is indexed
            return parsed[1]
        last_error = f"malformed summary answer (head: {raw[:200]!r})"
        logger.warning(
            "summary generation for %s: %s (attempt %d/%d)",
            file_id,
            last_error,
            attempt + 1,
            _MAX_PARSE_ATTEMPTS,
        )
    raise SummaryGenerationError(
        f"LLM returned an invalid summary after {_MAX_PARSE_ATTEMPTS} "
        f"attempts: {last_error}"
    )


def document_text(doc: CorpusDoc) -> str:
    """Raw document text decoded from the data URI (the exact bytes the
    service chunks); only text/plain corpora are supported by
    --with-summary (demo pdf/html docs fail closed)."""
    if doc.mime != "text/plain":
        raise SummaryGenerationError(
            f"unsupported mime {doc.mime!r} for {doc.file_id}: "
            "--with-summary supports text/plain corpora only"
        )
    encoded = doc.data_uri.split(",", 1)[1]
    return base64.b64decode(encoded).decode("utf-8")


def summary_entry_fields(file_id: str, summary: str) -> dict:
    """Fields of the summary entry, AVA-exact minus "context" (the eval
    default schema has no context field; a constant inert field for
    retrieval anyway). Requires a collection created with
    prev_next_chunks=True (like AVA production)."""
    return {
        "text": summary,
        "start_page": 0,
        "end_page": 0,
        "prev_chunk": "",
        "next_chunk": "",
        "start_sentence": 0,
        "end_sentence": 0,
        "file_id": file_id,
    }
