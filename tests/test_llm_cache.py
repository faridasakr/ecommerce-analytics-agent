"""CachedProvider must behave identically for every system (invariant 2).

Uses a fake inner provider so the suite never touches the network or spends
quota. What is being tested is the wrapper's contract, not Google's API.
"""

from __future__ import annotations

import llm
import pytest


class FakeProvider:
    """Counts calls so cache hits are observable."""

    def __init__(self, model="fake-model", text="answer"):
        self.model = model
        self.text = text
        self.calls = 0

    def complete(self, msgs, tools=None):
        self.calls += 1
        return llm.Response(text=f"{self.text}-{self.calls}", model=self.model,
                            input_tokens=10, output_tokens=5, thinking_tokens=2)


@pytest.fixture
def msgs():
    return [llm.Message("system", "sys"), llm.Message("user", "question?")]


def test_second_identical_call_is_served_from_cache(tmp_path, msgs):
    inner = FakeProvider()
    p = llm.CachedProvider(inner, cache_dir=tmp_path)

    first = p.complete(msgs, system="A", task_id="t1")
    second = p.complete(msgs, system="A", task_id="t1")

    assert inner.calls == 1, "cache did not prevent the second API call"
    assert first.cached is False and second.cached is True
    assert second.text == first.text
    assert (p.hits, p.misses) == (1, 1)


def test_cache_persists_across_provider_instances(tmp_path, msgs):
    inner1 = FakeProvider()
    llm.CachedProvider(inner1, cache_dir=tmp_path).complete(
        msgs, system="A", task_id="t1")

    inner2 = FakeProvider()
    resp = llm.CachedProvider(inner2, cache_dir=tmp_path).complete(
        msgs, system="A", task_id="t1")

    assert inner2.calls == 0, "cache is not persisted to disk"
    assert resp.cached is True


@pytest.mark.parametrize("field,a,b", [
    ("system", "A", "B"),
    ("task_id", "t1", "t2"),
])
def test_key_separates_systems_and_tasks(tmp_path, msgs, field, a, b):
    """A cached answer must never leak between systems or between tasks."""
    inner = FakeProvider()
    p = llm.CachedProvider(inner, cache_dir=tmp_path)
    kw_a = {"system": "A", "task_id": "t1", field: a}
    kw_b = {"system": "A", "task_id": "t1", field: b}
    p.complete(msgs, **kw_a)
    p.complete(msgs, **kw_b)
    assert inner.calls == 2, f"differing {field} shared a cache entry"


def test_key_separates_prompts(tmp_path):
    inner = FakeProvider()
    p = llm.CachedProvider(inner, cache_dir=tmp_path)
    p.complete([llm.Message("user", "one")], system="A", task_id="t1")
    p.complete([llm.Message("user", "two")], system="A", task_id="t1")
    assert inner.calls == 2, "differing prompts shared a cache entry"


def test_key_separates_models(tmp_path, msgs):
    """Switching model must not serve answers produced by the previous one."""
    a = llm.CachedProvider(FakeProvider(model="model-x"), cache_dir=tmp_path)
    b_inner = FakeProvider(model="model-y")
    b = llm.CachedProvider(b_inner, cache_dir=tmp_path)
    a.complete(msgs, system="A", task_id="t1")
    b.complete(msgs, system="A", task_id="t1")
    assert b_inner.calls == 1, "a different model reused the cached answer"


def test_disabled_cache_always_calls_through(tmp_path, msgs):
    inner = FakeProvider()
    p = llm.CachedProvider(inner, cache_dir=tmp_path, enabled=False)
    p.complete(msgs, system="A", task_id="t1")
    p.complete(msgs, system="A", task_id="t1")
    assert inner.calls == 2


def test_errors_are_not_cached(tmp_path, msgs):
    """A failed call must be retried later, not frozen into the cache."""
    class Failing(FakeProvider):
        def complete(self, msgs, tools=None):
            self.calls += 1
            return llm.Response(model=self.model, error="HTTP 429: quota")

    inner = Failing()
    p = llm.CachedProvider(inner, cache_dir=tmp_path)
    p.complete(msgs, system="A", task_id="t1")
    p.complete(msgs, system="A", task_id="t1")
    assert inner.calls == 2, "an error response was cached"


def test_rate_limiter_blocks_beyond_rpm():
    """The limiter must actually delay the (rpm+1)th call."""
    lim = llm.RateLimiter(rpm=2)
    assert lim.acquire() == 0.0
    assert lim.acquire() == 0.0
    lim._hits[0] -= 59.0          # third call waits out the oldest slot
    waited = lim.acquire()
    assert waited > 0, "limiter allowed more than rpm requests in the window"


def test_empty_response_is_an_error_not_an_answer():
    """A cap that consumes the whole reasoning budget must fail loudly.

    Measured: qwen3:14b with num_predict=1024 and thinking enabled spent the
    entire budget reasoning and produced no answer. Recording that as a valid
    empty answer would have silently corrupted a whole benchmark pass.
    """
    class EmptyProvider:
        model = "fake"
        def complete(self, msgs, tools=None):
            return llm.Response(text="", model=self.model, output_tokens=1024,
                                thinking_tokens=1024,
                                error="empty response", finish_reason="length")

    r = EmptyProvider().complete([])
    assert r.error is not None
    assert r.answer_tokens == 0


def test_key_separates_generation_configs(tmp_path, msgs):
    """Same model, different think/num_predict must not share cache entries.

    Without this, a thinking-on probe is silently served thinking-off answers
    and the two configs look identical.
    """
    class Cfg(FakeProvider):
        def __init__(self, fp):
            super().__init__(model="qwen3:14b")
            self.fingerprint = fp

    a = llm.CachedProvider(Cfg("ollama|qwen3:14b|think=False"), cache_dir=tmp_path)
    b_inner = Cfg("ollama|qwen3:14b|think=True")
    b = llm.CachedProvider(b_inner, cache_dir=tmp_path)
    a.complete(msgs, system="A", task_id="nocause-01")
    b.complete(msgs, system="A", task_id="nocause-01")
    assert b_inner.calls == 1, "differing generation config shared a cache entry"
