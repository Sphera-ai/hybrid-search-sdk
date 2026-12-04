from __future__ import annotations

import hashlib
import json

import pytest

import eval.questions as questions_module
from eval.cli import build_parser
from eval.questions import (
    MAX_QUESTIONS,
    QuestionsGenerationError,
    QuestionsRes,
    _build_messages,
    _chat,
    _parse_questions,
    generate_questions,
    questions_entry_text,
)

# all tests run on synthetic fixtures: the pytest suite never touches the
# network nor a live service (LLM calls are faked or rejected on the API key)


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


def test_parse_questions_accepts_plain_object():
    assert _parse_questions(json.dumps({"questions": ["Q1", "Q2"]})) == ["Q1", "Q2"]


def test_parse_questions_tolerates_fences():
    raw = f"Here is the answer:\n```json\n{json.dumps({'questions': ['Q1']})}\n```\n"
    assert _parse_questions(raw) == ["Q1"]


@pytest.mark.parametrize(
    "raw",
    [
        "not json at all",
        "",
        json.dumps(["not", "an", "object"]),
        json.dumps({"questions": "not a list"}),
        json.dumps({}),
        json.dumps({"questions": [1, 2]}),
        json.dumps({"questions": ["", "   "]}),
    ],
)
def test_parse_questions_rejects_malformed(raw):
    assert _parse_questions(raw) is None


def test_parse_questions_dedup_normalizing_keeps_first():
    raw = json.dumps(
        {
            "questions": [
                "How do I reset the password?",
                "  How  do I reset the PASSWORD?  ",
                "How do I reset the password? ",
            ]
        }
    )
    assert _parse_questions(raw) == ["How do I reset the password?"]


def test_parse_questions_caps_at_max_questions():
    questions = [f"question number {index}" for index in range(10)]
    parsed = _parse_questions(json.dumps({"questions": questions}))
    assert parsed == questions[:MAX_QUESTIONS]
    assert MAX_QUESTIONS == 5


def test_build_messages_single_user_message_with_schema():
    messages = _build_messages("DOC CONTENTS")
    assert len(messages) == 1
    assert messages[0]["role"] == "user"
    content = messages[0]["content"]
    assert content.startswith("Generate 3 to 5 questions")
    # the separator wraps the document contents exactly twice
    assert content.count("\n--------------------\n") == 2
    assert "Contents:" in content
    assert "DOC CONTENTS" in content
    assert json.dumps(QuestionsRes.model_json_schema()) in content


# -- generate_questions + cache ------------------------------------------------


def test_generate_questions_cache_round_trip(monkeypatch, tmp_path):
    monkeypatch.setattr(questions_module, "CACHE_DIR", str(tmp_path))
    calls: list[list[dict[str, str]]] = []

    def fake_chat(messages):
        calls.append(messages)
        return json.dumps({"questions": ["Q1", "Q2"]})

    monkeypatch.setattr(questions_module, "_chat", fake_chat)
    first = generate_questions("raw doc", "f1", "data:text/plain;base64,QQ==")
    assert first == ["Q1", "Q2"]
    assert len(calls) == 1

    payload = json.loads(next(tmp_path.glob("*.json")).read_text(encoding="utf-8"))
    assert payload == {
        "model": questions_module.LLM_MODEL,
        "questions": ["Q1", "Q2"],
    }

    # second call is a cache hit: no LLM call
    def failing_chat(messages):
        calls.append(messages)
        raise AssertionError("cache hit must not call the LLM")

    monkeypatch.setattr(questions_module, "_chat", failing_chat)
    assert generate_questions("raw doc", "f1", "data:text/plain;base64,QQ==") == [
        "Q1",
        "Q2",
    ]
    assert len(calls) == 1


def test_generate_questions_corrupt_cache_regenerates(monkeypatch, tmp_path):
    monkeypatch.setattr(questions_module, "CACHE_DIR", str(tmp_path))
    digest = hashlib.sha1(b"file").hexdigest()
    (tmp_path / f"{digest}.json").write_text("{corrupt", encoding="utf-8")
    monkeypatch.setattr(
        questions_module, "_chat", lambda m: json.dumps({"questions": ["fresh"]})
    )
    assert generate_questions("raw doc", "f1", "file") == ["fresh"]


def test_generate_questions_empty_cached_list_is_a_miss(monkeypatch, tmp_path):
    monkeypatch.setattr(questions_module, "CACHE_DIR", str(tmp_path))
    digest = hashlib.sha1(b"file").hexdigest()
    (tmp_path / f"{digest}.json").write_text(
        json.dumps({"model": "m", "questions": []}), encoding="utf-8"
    )
    calls: list[str] = []
    monkeypatch.setattr(
        questions_module,
        "_chat",
        lambda m: calls.append("x") or json.dumps({"questions": ["fresh"]}),
    )
    assert generate_questions("raw doc", "f1", "file") == ["fresh"]
    assert len(calls) == 1


def test_generate_questions_non_string_cached_entry_is_a_miss(monkeypatch, tmp_path):
    monkeypatch.setattr(questions_module, "CACHE_DIR", str(tmp_path))
    digest = hashlib.sha1(b"file").hexdigest()
    (tmp_path / f"{digest}.json").write_text(
        json.dumps({"model": "m", "questions": ["ok", 3]}), encoding="utf-8"
    )
    calls: list[str] = []
    monkeypatch.setattr(
        questions_module,
        "_chat",
        lambda m: calls.append("x") or json.dumps({"questions": ["fresh"]}),
    )
    assert generate_questions("raw doc", "f1", "file") == ["fresh"]
    assert len(calls) == 1


def test_generate_questions_retries_malformed_then_raises(monkeypatch, tmp_path):
    monkeypatch.setattr(questions_module, "CACHE_DIR", str(tmp_path))
    attempts: list[int] = []

    def garbage_chat(messages):
        attempts.append(1)
        return "no json here"

    monkeypatch.setattr(questions_module, "_chat", garbage_chat)
    with pytest.raises(QuestionsGenerationError):
        generate_questions("raw doc", "f1", "file")
    assert len(attempts) == questions_module._MAX_PARSE_ATTEMPTS
    # nothing gets cached
    assert not list(tmp_path.glob("*.json"))


# -- _chat HTTP retries --------------------------------------------------------


def test_chat_retries_transient_statuses_then_succeeds(monkeypatch):
    monkeypatch.setattr(questions_module, "OPENROUTER_APIKEY", "test-key")
    sleeps: list[float] = []
    monkeypatch.setattr(
        questions_module.time, "sleep", lambda delay: sleeps.append(delay)
    )
    content = json.dumps({"questions": ["q"]})
    responses = [
        _FakeResponse(status_code=429, text="rate limited"),
        _FakeResponse(status_code=503, text="unavailable"),
        _chat_response(content),
    ]
    posts: list[str] = []

    def fake_post(url, **kwargs):
        posts.append(url)
        return responses.pop(0)

    monkeypatch.setattr(questions_module.requests, "post", fake_post)
    assert _chat([{"role": "user", "content": "x"}]) == content
    assert len(posts) == 3
    assert posts[0] == questions_module._OPENROUTER_URL
    assert len(sleeps) == 2


def test_chat_payload_shape(monkeypatch):
    monkeypatch.setattr(questions_module, "OPENROUTER_APIKEY", "test-key")
    captured: dict = {}

    def fake_post(url, headers=None, data=None, timeout=None):
        captured["url"] = url
        captured["headers"] = headers
        captured["payload"] = json.loads(data)
        captured["timeout"] = timeout
        return _chat_response(json.dumps({"questions": ["q"]}))

    monkeypatch.setattr(questions_module.requests, "post", fake_post)
    _chat([{"role": "user", "content": "x"}])
    assert captured["payload"]["model"] == questions_module.LLM_MODEL
    assert captured["payload"]["temperature"] == 0
    assert captured["payload"]["max_tokens"] == questions_module.LLM_MAX_TOKENS
    assert captured["payload"]["response_format"] == {"type": "json_object"}
    assert captured["headers"]["Authorization"] == "Bearer test-key"
    assert captured["timeout"] == questions_module.HTTP_TIMEOUT


def test_chat_request_exception_is_retryable(monkeypatch):
    monkeypatch.setattr(questions_module, "OPENROUTER_APIKEY", "test-key")
    monkeypatch.setattr(questions_module.time, "sleep", lambda delay: None)
    content = json.dumps({"questions": ["q"]})
    state = {"first": True}

    def fake_post(url, **kwargs):
        if state["first"]:
            state["first"] = False
            raise questions_module.requests.exceptions.RequestException("boom")
        return _chat_response(content)

    monkeypatch.setattr(questions_module.requests, "post", fake_post)
    assert _chat([{"role": "user", "content": "x"}]) == content


def test_chat_retries_exhausted(monkeypatch):
    monkeypatch.setattr(questions_module, "OPENROUTER_APIKEY", "test-key")
    monkeypatch.setattr(questions_module.time, "sleep", lambda delay: None)
    posts: list[str] = []

    def fake_post(url, **kwargs):
        posts.append(url)
        return _FakeResponse(status_code=502, text="bad gateway")

    monkeypatch.setattr(questions_module.requests, "post", fake_post)
    with pytest.raises(QuestionsGenerationError, match="after 6 attempts"):
        _chat([{"role": "user", "content": "x"}])
    assert len(posts) == questions_module._MAX_HTTP_RETRIES + 1


def test_chat_non_retryable_status_fails_immediately(monkeypatch):
    monkeypatch.setattr(questions_module, "OPENROUTER_APIKEY", "test-key")
    posts: list[str] = []

    def fake_post(url, **kwargs):
        posts.append(url)
        return _FakeResponse(status_code=401, text="bad key")

    monkeypatch.setattr(questions_module.requests, "post", fake_post)
    with pytest.raises(QuestionsGenerationError, match="401"):
        _chat([{"role": "user", "content": "x"}])
    assert len(posts) == 1


def test_chat_requires_apikey(monkeypatch):
    monkeypatch.setattr(questions_module, "OPENROUTER_APIKEY", None)
    with pytest.raises(QuestionsGenerationError, match="OPENROUTER_APIKEY"):
        _chat([{"role": "user", "content": "x"}])


# -- entry text ----------------------------------------------------------------


def test_questions_entry_text_one_question_per_line():
    assert questions_entry_text(["Q1", "Q2", "Q3"]) == "Q1\nQ2\nQ3"


# -- CLI flag -------------------------------------------------------------------


def test_cli_with_questions_default_off():
    assert build_parser().parse_args([]).with_questions is False


def test_cli_with_questions_flag_enables():
    assert build_parser().parse_args(["--with-questions"]).with_questions is True


# -- prompt variants (classic vs hype-rules) ------------------------------------


def test_build_messages_classic_variant_unchanged():
    messages = _build_messages("DOC CONTENTS")
    assert messages[0]["content"].startswith("Generate 3 to 5 questions")
    assert "empty questions list" not in messages[0]["content"]


def test_build_messages_hype_rules_variant_carries_the_rules(monkeypatch):
    monkeypatch.setattr(questions_module, "QUESTIONS_PROMPT_VARIANT", "hype-rules")
    messages = _build_messages("DOC CONTENTS")
    content = messages[0]["content"]
    assert content.startswith("Generate between 1 and 4 questions")
    # rule 1: applicability metadata anchored, major-version normalization
    assert "major version and OS/platform" in content
    assert "normalize to the major version" in content
    assert "anchored only to the product name" in content
    # rule 3: technical substance only, empty list on boilerplate-only chunks
    assert "download software or fixpacks" in content
    assert "empty questions list" in content


def test_cache_path_variant_gets_own_namespace(monkeypatch):
    default = questions_module._cache_path("data:text/plain;base64,QQ==")
    monkeypatch.setattr(questions_module, "QUESTIONS_PROMPT_VARIANT", "hype-rules")
    variant = questions_module._cache_path("data:text/plain;base64,QQ==")
    assert variant.endswith("-hype-rules.json")
    assert variant != default


def test_hype_rules_variant_accepts_empty_questions(monkeypatch, tmp_path):
    monkeypatch.setattr(questions_module, "CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(questions_module, "QUESTIONS_PROMPT_VARIANT", "hype-rules")

    def fake_chat(messages):
        return json.dumps({"questions": []})

    monkeypatch.setattr(questions_module, "_chat", fake_chat)
    assert generate_questions("raw doc", "f1", "data:text/plain;base64,QQ==") == []
    payload = json.loads(next(tmp_path.glob("*.json")).read_text(encoding="utf-8"))
    assert payload["questions"] == []


def test_hype_rules_variant_empty_cached_list_is_a_hit(monkeypatch, tmp_path):
    monkeypatch.setattr(questions_module, "CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(questions_module, "QUESTIONS_PROMPT_VARIANT", "hype-rules")
    cache_path = questions_module._cache_path("data:text/plain;base64,QQ==")
    with open(cache_path, "w", encoding="utf-8") as fh:
        json.dump({"model": "m", "questions": []}, fh)

    def failing_chat(messages):
        raise AssertionError("empty cache must be a hit for hype-rules")

    monkeypatch.setattr(questions_module, "_chat", failing_chat)
    assert generate_questions("raw doc", "f1", "data:text/plain;base64,QQ==") == []


def test_classic_variant_still_rejects_empty_llm_output(monkeypatch, tmp_path):
    monkeypatch.setattr(questions_module, "CACHE_DIR", str(tmp_path))
    calls: list[list[dict[str, str]]] = []

    def fake_chat(messages):
        calls.append(messages)
        return json.dumps({"questions": []})

    monkeypatch.setattr(questions_module, "_chat", fake_chat)
    with pytest.raises(QuestionsGenerationError, match="invalid question list"):
        generate_questions("raw doc", "f1", "data:text/plain;base64,QQ==")
    assert len(calls) == 3
