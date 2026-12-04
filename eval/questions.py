from __future__ import annotations

import hashlib
import json
import logging
import os
import random
import time
from pathlib import Path

import requests
from pydantic import BaseModel

"""LLM-generated synthetic-questions entries (inverse-HyDE), indexed
client-side like the summary entries: a few questions each document truly
answers, one entry per document, cached on disk, indexed as a plain
searchable entry in the same collection. Clone of eval/summary.py (same
OpenRouter pattern, temperature 0, retries, sha1 cache): the eval package
cannot import from the service, so the small helpers are duplicated by
design."""

logger = logging.getLogger(__name__)

_OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_APIKEY = os.getenv("OPENROUTER_APIKEY")
# env-driven config, read once per process (tests monkeypatch the attributes).
# The model env is shared with the contextual annotation and --with-summary:
# --with-questions is independent of both, but reusing one cheap-model
# configuration keeps the experimental arms comparable.
LLM_MODEL = os.getenv("CONTEXTUAL_LLM_MODEL", "openai/gpt-4o-mini")
# dedicated, disk-persistent cache (survives reboots, unlike /tmp) and
# gitignored; never reuse the summary cache dir (same sha1 key scheme,
# different payload)
CACHE_DIR = os.getenv(
    "QUESTIONS_CACHE_DIR",
    str(Path(__file__).resolve().parent / "data" / "cache" / "questions"),
)
# output budget of the single per-document questions call (like the summary)
LLM_MAX_TOKENS = 4096
# higher than the contextual timeout: a questions completion can be long
HTTP_TIMEOUT = float(os.getenv("QUESTIONS_LLM_TIMEOUT", "120"))

# transient answers worth replaying (same policy as contextual.py)
_RETRYABLE_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})
_MAX_HTTP_RETRIES = 5
_RETRY_BASE_DELAY = 1.0
_RETRY_MAX_DELAY = 15.0
# LLM calls allowed for malformed output before giving up
_MAX_PARSE_ATTEMPTS = 3

_SEPARATOR = "\n--------------------\n"
# 3-5 questions per document, like the plan's anti-allucination budget
MAX_QUESTIONS = 5

_PROMPT_TEMPLATE = (
    "Generate 3 to 5 questions that the following text truly answers.\n"
    "Every question must be covered by the text contents: do not invent "
    "questions the text does not really answer.\n"
    "Every question must contain the specific detail (product name, error "
    "message, code, or setting) that distinguishes this text from other "
    "texts: do not generate generic questions that many other texts could "
    "also answer.\n"
    "Write each question the way a naive end user would ask it (symptom or "
    "goal, acronyms expanded, no internal terminology), one distinct "
    "information need per question, no redundant questions.\n"
    "The questions must be in the same language as the text:\n\n"
    "Contents:\n{separator}{doc_contents}{separator}\n\n"
    "Answer in a JSON format with the following json schema:\n"
    "{schema}\n\n"
)

# applicability-anchored variant: 1-4 self-contained questions carrying the
# product/version/platform metadata declared in the document, no logistics
# or boilerplate questions, empty list on boilerplate-only chunks
_PROMPT_HYPE_RULES_TEMPLATE = (
    "Generate between 1 and 4 questions that the following text truly "
    "answers. Every question must target a distinct technical fact, error, "
    "requirement or configuration step present in the text: never generate "
    "paraphrases or syntactic variations of the same question, and never "
    "pad with redundant or overlapping questions. Include fewer questions "
    "when the text is thin.\n"
    "Every question must be completely self-contained and anchored to the "
    "applicability metadata declared anywhere in the text: explicitly name "
    "the product, component, major version and OS/platform (for example "
    '"WebSphere 7.0 on Linux", "Netcool/Impact 7.1.0"). If the text '
    "lists many minor patches or sub-versions (for example 7.0.0.1 through "
    '7.0.0.9), normalize to the major version (for example "7.0" or '
    '"7.0.x"). Most questions must carry the full version and platform '
    "details, while at least one must be anchored only to the product name, "
    "so generic user queries still match.\n"
    "Focus strictly on technical problems, symptoms, error codes and "
    "messages, system requirements, configuration parameters and "
    "troubleshooting procedures. NEVER generate questions about how or "
    "where to download software or fixpacks, ordering DVDs or physical "
    "media, external documentation links, related publications, support "
    "portal navigation, or legal disclaimers and trademarks. If the text "
    "contains exclusively download instructions, publication lists or "
    "legal boilerplate with no actionable technical content, answer with "
    "an empty questions list.\n"
    "Write each question the way a naive end user would ask it (symptom or "
    "goal, acronyms expanded, no internal terminology), one distinct "
    "information need per question, no redundant questions.\n"
    "The questions must be in the same language as the text:\n\n"
    "Contents:\n{separator}{doc_contents}{separator}\n\n"
    "Answer in a JSON format with the following json schema:\n"
    "{schema}\n\n"
)

# env-driven prompt variant: "classic" is the original inverse-HyDE prompt
# (3-5 questions per document); "hype-rules" is the applicability-anchored
# variant (1-4 self-contained questions with applicability metadata, no
# logistics questions, empty list on boilerplate-only chunks)
QUESTIONS_PROMPT_VARIANT = os.getenv("QUESTIONS_PROMPT_VARIANT", "classic")
_PROMPT_TEMPLATES = {
    "classic": _PROMPT_TEMPLATE,
    "hype-rules": _PROMPT_HYPE_RULES_TEMPLATE,
}


def _prompt_template() -> str:
    """Prompt template of the configured variant (read at call time so
    tests and experiments can switch the variant without a reload)."""
    return _PROMPT_TEMPLATES.get(QUESTIONS_PROMPT_VARIANT, _PROMPT_TEMPLATE)


class QuestionsGenerationError(RuntimeError):
    """Raised when the LLM questions fail or stay malformed after retries.

    Callers must not swallow this: indexing a document without its
    questions entry would silently unbalance the experimental arms.
    """


class QuestionsRes(BaseModel):
    questions: list[str]


def _build_messages(doc_contents: str) -> list[dict[str, str]]:
    """Build the single user message: no system prompt, the prompt
    template of the configured variant with the document contents and the
    answer schema."""
    prompt = _prompt_template().format(
        separator=_SEPARATOR,
        doc_contents=doc_contents,
        schema=json.dumps(QuestionsRes.model_json_schema()),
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
    failure raises QuestionsGenerationError."""
    if not OPENROUTER_APIKEY:
        raise QuestionsGenerationError("OPENROUTER_APIKEY is not set")
    headers = {
        "Authorization": f"Bearer {OPENROUTER_APIKEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": LLM_MODEL,
        "messages": messages,
        # temperature 0 instead of AVA's LLM_LOW_TEMPERATURE (0.2): a
        # deterministic answer keeps the canonical key identical in both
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
                    raise QuestionsGenerationError(
                        f"LLM request failed with {last_error}"
                    )
        if attempt == _MAX_HTTP_RETRIES:
            break
        delay = min(
            _RETRY_MAX_DELAY, _RETRY_BASE_DELAY * (2**attempt)
        ) * random.uniform(0.5, 1.5)
        logger.warning(
            f"questions generation: {last_error}; retrying in {delay:.1f}s "
            f"(attempt {attempt + 1}/{_MAX_HTTP_RETRIES})"
        )
        time.sleep(delay)
    raise QuestionsGenerationError(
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


def _parse_questions(raw: str, allow_empty: bool = False) -> list[str] | None:
    """Parse an LLM answer into a list of questions; None when the answer
    is malformed or no valid question survives validation. With
    allow_empty an empty list is a valid answer (the hype-rules variant
    marks boilerplate-only chunks this way) instead of malformed. Each
    element must be a non-empty string after strip; duplicates are
    dropped on a normalized key (whitespace collapsed + casefold) keeping
    the first original occurrence; the list is capped at MAX_QUESTIONS."""
    payload = _extract_json_object(raw)
    if payload is None:
        return None
    questions = payload.get("questions")
    if not isinstance(questions, list):
        return None
    cleaned: list[str] = []
    seen: set[str] = set()
    for question in questions:
        if not isinstance(question, str):
            continue
        text = question.strip()
        if not text:
            continue
        key = " ".join(text.split()).casefold()
        if key in seen:
            continue
        seen.add(key)
        cleaned.append(text)
        if len(cleaned) == MAX_QUESTIONS:
            break
    if not cleaned:
        return [] if allow_empty else None
    return cleaned


def _cache_path(file: str) -> str:
    """Cache file for one document: sha1 of document.file (the data URI is
    byte-identical across runs and between the flat and tree ingests of
    the same document, so both reuse one LLM call). A non-default prompt
    variant gets its own namespace, so experiments never hit questions
    written with a different prompt style."""
    digest = hashlib.sha1(file.encode("utf-8")).hexdigest()
    suffix = (
        "" if QUESTIONS_PROMPT_VARIANT == "classic" else f"-{QUESTIONS_PROMPT_VARIANT}"
    )
    return os.path.join(CACHE_DIR, f"{digest}{suffix}.json")


def _read_cache(cache_path: str, allow_empty: bool = False) -> list[str] | None:
    """Return the cached question list; None on unreadable/corrupt files,
    when the cached list holds non-string entries, or when the cached list
    is empty and empty is not a valid answer for the configured variant."""
    try:
        with open(cache_path, encoding="utf-8") as fh:
            payload = json.load(fh)
    except (OSError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None
    questions = payload.get("questions")
    # "model" is metadata only: a different value does not invalidate
    if not isinstance(questions, list):
        return None
    if not questions and not allow_empty:
        return None
    if not all(isinstance(question, str) and question for question in questions):
        return None
    return questions


def _write_cache(cache_path: str, model: str, questions: list[str]) -> None:
    """Write the cache file atomically (tmp + rename): the same document is
    ingested into two collections and may be processed concurrently."""
    os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
    payload = {"model": model, "questions": questions}
    tmp_path = f"{cache_path}.{os.getpid()}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh)
    os.replace(tmp_path, cache_path)


def generate_questions(document_text: str, file_id: str, file: str) -> list[str]:
    """Return the synthetic questions of one document.

    Cache lookup is keyed by sha1(document.file); on a miss ONE LLM call
    generates the questions (retried up to _MAX_PARSE_ATTEMPTS times when
    the answer is malformed). With the "hype-rules" variant an empty list
    is a valid answer for boilerplate-only chunks and is cached as such.
    Args:
        document_text (str): decoded document text (the runner passes
            document_text(doc), the exact bytes the service chunks).
        file_id (str): identifier used in log lines only.
        file (str): document.file (URL or data URI), used as cache key.
    Raises:
        QuestionsGenerationError: on exhausted LLM failures or when the
            answer never parses to a non-empty question list.
    """
    empty_ok = QUESTIONS_PROMPT_VARIANT == "hype-rules"
    cache_path = _cache_path(file)
    cached = _read_cache(cache_path, allow_empty=empty_ok)
    if cached is not None:
        return cached
    messages = _build_messages(document_text)
    last_error = ""
    for attempt in range(_MAX_PARSE_ATTEMPTS):
        raw = _chat(messages)
        parsed = _parse_questions(raw, allow_empty=empty_ok)
        if parsed is not None:
            _write_cache(cache_path, LLM_MODEL, parsed)
            return parsed
        last_error = f"malformed questions answer (head: {raw[:200]!r})"
        logger.warning(
            "questions generation for %s: %s (attempt %d/%d)",
            file_id,
            last_error,
            attempt + 1,
            _MAX_PARSE_ATTEMPTS,
        )
    raise QuestionsGenerationError(
        f"LLM returned an invalid question list after {_MAX_PARSE_ATTEMPTS} "
        f"attempts: {last_error}"
    )


def questions_entry_text(questions: list[str]) -> str:
    """Text of the questions entry: the bare questions, one per line (no
    "Q:" prefix, no answers indexed)."""
    return "\n".join(questions)
