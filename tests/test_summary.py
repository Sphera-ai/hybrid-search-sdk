from __future__ import annotations

import base64
import hashlib
import json

import pytest

import eval.summary as summary_module
from eval.cli import build_parser
from eval.corpus import CorpusDoc
from eval.summary import (
    SummaryGenerationError,
    SummaryRes,
    _build_messages,
    _chat,
    _parse_summary,
    document_text,
    generate_summary,
    summary_entry_fields,
)

# all tests run on synthetic fixtures: the pytest suite never touches the
# network nor a live service (LLM calls are faked or rejected on the API key)


def _doc(mime: str = "text/plain", text: str = "document body") -> CorpusDoc:
    encoded = base64.b64encode(text.encode("utf-8")).decode("ascii")
    return CorpusDoc(
        file_id="f1",
        url="file://f1",
        mime=mime,
        data_uri=f"data:{mime};base64,{encoded}",
        cache_hit=False,
        nbytes=len(text),
        sha1="sha",
    )


class _FakeResponse:
    def __init__(self, status_code: int = 200, payload=None, text: str = ""):
        self.status_code = status_code
        self._payload = payload
        self.ok = status_code == 200
        self.text = text
        self.reason = "fake"

    def json(self):
        if self._payload is None:
            raise ValueError("no payload")
        return self._payload


def _chat_response(content: str) -> _FakeResponse:
    return _FakeResponse(payload={"choices": [{"message": {"content": content}}]})


# -- parsing -----------------------------------------------------------------


def test_parse_summary_accepts_plain_object():
    assert _parse_summary(json.dumps({"title": "T", "summary": "S"})) == ("T", "S")


def test_parse_summary_tolerates_fences():
    raw = f"Here is the answer:\n```json\n{json.dumps({'title': 'T', 'summary': 'S'})}\n```\n"
    assert _parse_summary(raw) == ("T", "S")


@pytest.mark.parametrize(
    "raw",
    [
        "not json at all",
        "",
        json.dumps(["not", "an", "object"]),
        json.dumps({"title": "T"}),
        json.dumps({"summary": "S"}),
        json.dumps({"title": 3, "summary": "S"}),
        json.dumps({"title": "T", "summary": ""}),
        json.dumps({"title": "T", "summary": "   "}),
    ],
)
def test_parse_summary_rejects_malformed(raw):
    assert _parse_summary(raw) is None


def test_build_messages_single_user_message_with_ava_prompt():
    messages = _build_messages("DOC CONTENTS")
    assert len(messages) == 1
    assert messages[0]["role"] == "user"
    content = messages[0]["content"]
    assert content.startswith("Summarize the following document.")
    # the AVA separator wraps the document contents exactly twice
    assert content.count("\n--------------------\n") == 2
    assert "Contents:" in content
    assert "DOC CONTENTS" in content
    assert json.dumps(SummaryRes.model_json_schema()) in content


# -- generate_summary + cache -------------------------------------------------


def test_generate_summary_cache_round_trip(monkeypatch, tmp_path):
    monkeypatch.setattr(summary_module, "CACHE_DIR", str(tmp_path))
    calls: list[list[dict[str, str]]] = []

    def fake_chat(messages):
        calls.append(messages)
        return json.dumps({"title": "kept in cache", "summary": "the summary"})

    monkeypatch.setattr(summary_module, "_chat", fake_chat)
    first = generate_summary(["raw doc"], "f1", "data:text/plain;base64,QQ==")
    assert first == "the summary"
    assert len(calls) == 1

    # title is not discarded from the cache file, only from the return value
    payload = json.loads(next(tmp_path.glob("*.json")).read_text(encoding="utf-8"))
    assert payload == {
        "model": summary_module.LLM_MODEL,
        "title": "kept in cache",
        "summary": "the summary",
    }

    # second call is a cache hit: no LLM call
    def failing_chat(messages):
        calls.append(messages)
        raise AssertionError("cache hit must not call the LLM")

    monkeypatch.setattr(summary_module, "_chat", failing_chat)
    assert (
        generate_summary(["raw doc"], "f1", "data:text/plain;base64,QQ==")
        == "the summary"
    )
    assert len(calls) == 1


def test_generate_summary_corrupt_cache_regenerates(monkeypatch, tmp_path):
    monkeypatch.setattr(summary_module, "CACHE_DIR", str(tmp_path))
    digest = hashlib.sha1(b"file").hexdigest()
    (tmp_path / f"{digest}.json").write_text("{corrupt", encoding="utf-8")
    monkeypatch.setattr(
        summary_module, "_chat", lambda m: json.dumps({"title": "t", "summary": "s2"})
    )
    assert generate_summary(["raw doc"], "f1", "file") == "s2"


def test_generate_summary_empty_cached_summary_is_a_miss(monkeypatch, tmp_path):
    monkeypatch.setattr(summary_module, "CACHE_DIR", str(tmp_path))
    digest = hashlib.sha1(b"file").hexdigest()
    (tmp_path / f"{digest}.json").write_text(
        json.dumps({"model": "m", "title": "t", "summary": ""}), encoding="utf-8"
    )
    calls: list[str] = []
    monkeypatch.setattr(
        summary_module,
        "_chat",
        lambda m: calls.append("x") or json.dumps({"title": "t", "summary": "fresh"}),
    )
    assert generate_summary(["raw doc"], "f1", "file") == "fresh"
    assert len(calls) == 1


def test_generate_summary_retries_malformed_then_raises(monkeypatch, tmp_path):
    monkeypatch.setattr(summary_module, "CACHE_DIR", str(tmp_path))
    attempts: list[int] = []

    def garbage_chat(messages):
        attempts.append(1)
        return "no json here"

    monkeypatch.setattr(summary_module, "_chat", garbage_chat)
    with pytest.raises(SummaryGenerationError):
        generate_summary(["raw doc"], "f1", "file")
    assert len(attempts) == summary_module._MAX_PARSE_ATTEMPTS
    # nothing gets cached
    assert not list(tmp_path.glob("*.json"))


# -- _chat HTTP retries --------------------------------------------------------


def test_chat_retries_transient_statuses_then_succeeds(monkeypatch):
    monkeypatch.setattr(summary_module, "OPENROUTER_APIKEY", "test-key")
    sleeps: list[float] = []
    monkeypatch.setattr(
        summary_module.time, "sleep", lambda delay: sleeps.append(delay)
    )
    content = json.dumps({"title": "t", "summary": "s"})
    responses = [
        _FakeResponse(status_code=429, text="rate limited"),
        _FakeResponse(status_code=503, text="unavailable"),
        _chat_response(content),
    ]
    posts: list[str] = []

    def fake_post(url, **kwargs):
        posts.append(url)
        return responses.pop(0)

    monkeypatch.setattr(summary_module.requests, "post", fake_post)
    assert _chat([{"role": "user", "content": "x"}]) == content
    assert len(posts) == 3
    assert posts[0] == summary_module._OPENROUTER_URL
    assert len(sleeps) == 2


def test_chat_payload_shape(monkeypatch):
    monkeypatch.setattr(summary_module, "OPENROUTER_APIKEY", "test-key")
    captured: dict = {}

    def fake_post(url, headers=None, data=None, timeout=None):
        captured["url"] = url
        captured["headers"] = headers
        captured["payload"] = json.loads(data)
        captured["timeout"] = timeout
        return _chat_response(json.dumps({"title": "t", "summary": "s"}))

    monkeypatch.setattr(summary_module.requests, "post", fake_post)
    _chat([{"role": "user", "content": "x"}])
    assert captured["payload"]["model"] == summary_module.LLM_MODEL
    assert captured["payload"]["temperature"] == 0
    assert captured["payload"]["max_tokens"] == summary_module.LLM_MAX_TOKENS
    assert captured["payload"]["response_format"] == {"type": "json_object"}
    assert captured["headers"]["Authorization"] == "Bearer test-key"
    assert captured["timeout"] == summary_module.HTTP_TIMEOUT


def test_chat_request_exception_is_retryable(monkeypatch):
    monkeypatch.setattr(summary_module, "OPENROUTER_APIKEY", "test-key")
    monkeypatch.setattr(summary_module.time, "sleep", lambda delay: None)
    content = json.dumps({"title": "t", "summary": "s"})
    state = {"first": True}

    def fake_post(url, **kwargs):
        if state["first"]:
            state["first"] = False
            raise summary_module.requests.exceptions.RequestException("boom")
        return _chat_response(content)

    monkeypatch.setattr(summary_module.requests, "post", fake_post)
    assert _chat([{"role": "user", "content": "x"}]) == content


def test_chat_retries_exhausted(monkeypatch):
    monkeypatch.setattr(summary_module, "OPENROUTER_APIKEY", "test-key")
    monkeypatch.setattr(summary_module.time, "sleep", lambda delay: None)
    posts: list[str] = []

    def fake_post(url, **kwargs):
        posts.append(url)
        return _FakeResponse(status_code=502, text="bad gateway")

    monkeypatch.setattr(summary_module.requests, "post", fake_post)
    with pytest.raises(SummaryGenerationError, match="after 6 attempts"):
        _chat([{"role": "user", "content": "x"}])
    assert len(posts) == summary_module._MAX_HTTP_RETRIES + 1


def test_chat_non_retryable_status_fails_immediately(monkeypatch):
    monkeypatch.setattr(summary_module, "OPENROUTER_APIKEY", "test-key")
    posts: list[str] = []

    def fake_post(url, **kwargs):
        posts.append(url)
        return _FakeResponse(status_code=401, text="bad key")

    monkeypatch.setattr(summary_module.requests, "post", fake_post)
    with pytest.raises(SummaryGenerationError, match="401"):
        _chat([{"role": "user", "content": "x"}])
    assert len(posts) == 1


def test_chat_requires_apikey(monkeypatch):
    monkeypatch.setattr(summary_module, "OPENROUTER_APIKEY", None)
    with pytest.raises(SummaryGenerationError, match="OPENROUTER_APIKEY"):
        _chat([{"role": "user", "content": "x"}])


# -- entry fields --------------------------------------------------------------


def test_summary_entry_fields_exact_ava_minus_context():
    fields = summary_entry_fields("f1", "the summary")
    assert fields == {
        "text": "the summary",
        "start_page": 0,
        "end_page": 0,
        "prev_chunk": "",
        "next_chunk": "",
        "start_sentence": 0,
        "end_sentence": 0,
        "file_id": "f1",
    }
    # no context (absent from the eval schema), no chunk_level, no custom id
    assert "context" not in fields
    assert "chunk_level" not in fields
    assert "id" not in fields


# -- document_text --------------------------------------------------------------


def test_document_text_decodes_plain_text_data_uri():
    text = "hello à document"
    assert document_text(_doc("text/plain", text)) == text


@pytest.mark.parametrize("mime", ["application/pdf", "text/html"])
def test_document_text_fails_closed_on_other_mimes(mime):
    with pytest.raises(SummaryGenerationError, match="text/plain"):
        document_text(_doc(mime, "whatever"))


# -- CLI flag -------------------------------------------------------------------


def test_cli_with_summary_default_off():
    assert build_parser().parse_args([]).with_summary is False


def test_cli_with_summary_flag_enables():
    assert build_parser().parse_args(["--with-summary"]).with_summary is True
