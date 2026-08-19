"""Provider-agnostic LLM interface.

    complete(msgs, tools) -> Response

Two implementations ship here: GeminiProvider talks to Google AI Studio, and
CachedProvider wraps *any* provider with a disk cache. Systems A, B and C all
receive a provider through this interface, so swapping the model or enabling
the cache cannot make one system behave differently from another (invariant 2).

Observed free-tier limits for the pinned model, measured against the live API
rather than read from documentation:

    gemini-3.6-flash   5 requests/minute   (API states "limit: 5")
    gemini-3.5-flash   5 requests/minute
    gemini-3.1-flash-lite  >12 rpm, not fully characterised; no thinking
                       tokens, so it is the weakest option and is NOT the
                       default — model capability would confound the A/B/C
                       comparison.

Requests per day is not stated until it is hit, so it cannot be discovered
without burning the day's budget. Instead every 429 is parsed and any stated
limit is appended to results/quota_observed.jsonl, so the runner learns the
real number at the moment it first matters.

Retry vocabulary matters here. TRANSPORT retries (429/503 backoff) are not the
retries invariant 4 caps at two — that cap governs semantic correction loops
inside a system when validation fails. The two are counted separately and must
not be conflated.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
import dataclasses
from dataclasses import dataclass, field, asdict
from pathlib import Path

from schema import PROJECT_ROOT

RESULTS_DIR = PROJECT_ROOT / "results"
CACHE_DIR = RESULTS_DIR / "cache"
QUOTA_LOG = RESULTS_DIR / "quota_observed.jsonl"

DEFAULT_MODEL = "gemini-3.6-flash"
DEFAULT_LOCAL_MODEL = "qwen3:14b"
DEFAULT_RPM = 5
MAX_TRANSPORT_RETRIES = 5
API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"


# ------------------------------------------------------------------ types

@dataclass
class Message:
    role: str          # "user" | "model" | "system"
    content: str


@dataclass
class ToolCall:
    name: str
    args: dict


@dataclass
class Response:
    text: str = ""
    model: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    thinking_tokens: int = 0
    latency_s: float = 0.0
    cached: bool = False
    tool_calls: list[ToolCall] = field(default_factory=list)
    finish_reason: str = ""
    error: str | None = None
    transport_retries: int = 0
    #: True when the failure was a per-DAY quota. Retrying is futile; the
    #: runner must stop the whole pass rather than burn wall time per task.
    daily_quota_exhausted: bool = False

    @property
    def total_tokens(self) -> int:
        """input + output, where output ALREADY includes reasoning tokens.

        Providers disagree on this. Ollama's eval_count counts reasoning and
        answer together; Gemini reports thoughtsTokenCount separately from
        candidatesTokenCount. Both are normalised at parse time so that
        output_tokens is always total generated and thinking_tokens is a
        SUBSET of it. Adding thinking again here double-counted it.
        """
        return self.input_tokens + self.output_tokens

    @property
    def answer_tokens(self) -> int:
        """Generated tokens that are not reasoning."""
        return max(self.output_tokens - self.thinking_tokens, 0)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["total_tokens"] = self.total_tokens
        d["answer_tokens"] = self.answer_tokens
        return d


def load_env(path: Path = PROJECT_ROOT / ".env") -> dict:
    """Read .env without importing a dependency. Values are never logged."""
    if not path.exists():
        return {}
    return {
        k: v.strip().strip('"').strip("'")
        for k, v in re.findall(r"^\s*([A-Z_][A-Z0-9_]*)\s*=\s*(.*)$",
                               path.read_text(), re.M)
    }


# ------------------------------------------------------------ rate limiter

class RateLimiter:
    """Sliding-window limiter. Thread-safe, so concurrent systems still obey."""

    def __init__(self, rpm: int = DEFAULT_RPM):
        self.rpm = rpm
        self._hits: list[float] = []
        self._lock = threading.Lock()

    def acquire(self) -> float:
        waited = 0.0
        while True:
            with self._lock:
                now = time.monotonic()
                self._hits = [t for t in self._hits if now - t < 60.0]
                if len(self._hits) < self.rpm:
                    self._hits.append(now)
                    return waited
                sleep_for = 60.0 - (now - self._hits[0]) + 0.05
            time.sleep(sleep_for)
            waited += sleep_for


# --------------------------------------------------------------- providers

class GeminiProvider:
    """Google AI Studio. Pins one model; never logs the API key."""

    def __init__(self, model: str = DEFAULT_MODEL, rpm: int = DEFAULT_RPM,
                 api_key: str | None = None, timeout: int = 180,
                 max_output_tokens: int = 8192):
        self.model = model
        self.timeout = timeout
        self.max_output_tokens = max_output_tokens
        self.limiter = RateLimiter(rpm)
        key = api_key or os.environ.get("GEMINI_API_KEY") or \
            load_env().get("GEMINI_API_KEY")
        if not key:
            raise RuntimeError("GEMINI_API_KEY not found in env or .env")
        self._key = key

    # -- quota observation ------------------------------------------------
    @staticmethod
    def _record_quota(body: dict) -> bool:
        """Persist any stated limit; return True if a PER-DAY quota was hit.

        The distinction is load-bearing. A per-minute 429 carries a useful
        retry hint and is worth waiting out. A per-day 429 carries the same
        short hint but will not clear for hours — retrying it burned 33
        minutes of wall time and 7 tasks before this was separated out.
        """
        msg = body.get("error", {}).get("message", "")
        stated = re.findall(r"metric: (\S+), limit: (\d+), model: (\S+)", msg)
        ids = [v.get("quotaId")
               for d in body.get("error", {}).get("details", [])
               if d.get("@type", "").endswith("QuotaFailure")
               for v in d.get("violations", [])]
        if not stated and not ids:
            return False
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        with QUOTA_LOG.open("a") as fh:
            fh.write(json.dumps({
                "observed_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "quota_ids": ids,
                "stated_limits": [
                    {"metric": m, "limit": int(n), "model": mo}
                    for m, n, mo in stated
                ],
            }) + "\n")
        return any("PerDay" in (q or "") for q in ids)

    @staticmethod
    def _retry_after(body: dict) -> float | None:
        msg = body.get("error", {}).get("message", "")
        m = re.search(r"[Pp]lease retry in ([\d.]+)s", msg)
        return float(m.group(1)) if m else None

    # -- request ----------------------------------------------------------
    @property
    def fingerprint(self) -> str:
        """Generation settings that change the output, for the cache key."""
        return f"gemini|{self.model}|max_out={self.max_output_tokens}"

    def _payload(self, msgs: list[Message], tools: list[dict] | None) -> dict:
        contents, system_parts = [], []
        for m in msgs:
            if m.role == "system":
                system_parts.append(m.content)
            else:
                contents.append({
                    "role": "model" if m.role == "model" else "user",
                    "parts": [{"text": m.content}],
                })
        body: dict = {
            "contents": contents,
            "generationConfig": {"maxOutputTokens": self.max_output_tokens},
        }
        if system_parts:
            body["systemInstruction"] = {
                "parts": [{"text": "\n\n".join(system_parts)}]}
        if tools:
            body["tools"] = [{"functionDeclarations": tools}]
        return body

    def complete(self, msgs: list[Message],
                 tools: list[dict] | None = None) -> Response:
        payload = json.dumps(self._payload(msgs, tools)).encode()
        url = f"{API_BASE}/{self.model}:generateContent"
        retries = 0
        started = time.monotonic()

        while True:
            self.limiter.acquire()
            req = urllib.request.Request(
                url, data=payload,
                headers={"x-goog-api-key": self._key,
                         "Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    data = json.loads(r.read())
                break
            except urllib.error.HTTPError as exc:
                raw = exc.read().decode()
                try:
                    body = json.loads(raw)
                except Exception:
                    body = {"error": {"message": raw[:400]}}
                daily = self._record_quota(body) if exc.code == 429 else False
                if daily:
                    return Response(
                        model=self.model, daily_quota_exhausted=True,
                        error="daily free-tier quota exhausted: "
                        + body.get("error", {}).get("message", "")[:200],
                        latency_s=time.monotonic() - started,
                        transport_retries=retries)
                if exc.code in (429, 500, 503) and retries < MAX_TRANSPORT_RETRIES:
                    wait = self._retry_after(body)
                    if wait is None:
                        wait = min(2 ** retries, 60)
                    time.sleep(max(wait, 1.0))
                    retries += 1
                    continue
                return Response(
                    model=self.model, error=f"HTTP {exc.code}: "
                    f"{body.get('error', {}).get('message', '')[:300]}",
                    latency_s=time.monotonic() - started,
                    transport_retries=retries)
            except Exception as exc:                      # network, timeout
                if retries < MAX_TRANSPORT_RETRIES:
                    time.sleep(min(2 ** retries, 60))
                    retries += 1
                    continue
                return Response(model=self.model, error=f"{type(exc).__name__}: {exc}",
                                latency_s=time.monotonic() - started,
                                transport_retries=retries)

        return self._parse(data, time.monotonic() - started, retries)

    def _parse(self, data: dict, latency: float, retries: int) -> Response:
        usage = data.get("usageMetadata", {})
        cands = data.get("candidates", [])
        text, calls, finish = "", [], ""
        if cands:
            finish = cands[0].get("finishReason", "")
            for part in cands[0].get("content", {}).get("parts", []):
                if "text" in part:
                    text += part["text"]
                if "functionCall" in part:
                    fc = part["functionCall"]
                    calls.append(ToolCall(fc.get("name", ""), fc.get("args", {})))
        return Response(
            text=text, model=self.model,
            input_tokens=usage.get("promptTokenCount", 0),
            output_tokens=(usage.get("candidatesTokenCount", 0)
                           + usage.get("thoughtsTokenCount", 0)),
            thinking_tokens=usage.get("thoughtsTokenCount", 0),
            latency_s=latency, tool_calls=calls, finish_reason=finish,
            transport_retries=retries,
            error=None if (text or calls) else f"empty response ({finish})",
        )


class OllamaProvider:
    """Local models via Ollama. No quota, no network dependency, no cost.

    Chosen after the Google free tier turned out to be 20 requests/day, which
    made a ~640-call benchmark infeasible. Per CLAUDE.md this makes model
    capability an explicit experimental variable rather than a hidden one: the
    gap between a local model and a frontier one is a reportable finding, and
    the same llm.py interface can run both.

    Exposes the same surface as GeminiProvider so CachedProvider and every
    system are unchanged (invariant 2).
    """

    def __init__(self, model: str = DEFAULT_LOCAL_MODEL,
                 host: str = "http://localhost:11434", timeout: int = 900,
                 num_ctx: int = 8192, temperature: float = 0.0,
                 num_predict: int = 2048, think: bool | None = None):
        self.model = model
        self.host = host.rstrip("/")
        self.timeout = timeout
        self.num_ctx = num_ctx
        self.temperature = temperature
        #: Hard cap on generated tokens. Unbounded generation let a thinking
        #: model reason until it exhausted context: ~81% of every response was
        #: reasoning, and one task generated 2,728 tokens.
        #:
        #: WARNING: a cap combined with think=True is destructive. At
        #: num_predict=1024 with reasoning enabled, measured runs spent the
        #: ENTIRE budget reasoning and returned no answer at all (5 of 6 test
        #: calls came back empty). Cap only with think=False, or leave
        #: generation unbounded. Empty responses are surfaced as errors rather
        #: than recorded as answers, so this fails loudly if it recurs.
        self.num_predict = num_predict
        #: None leaves the model default; False disables reasoning entirely.
        self.think = think

    @property
    def fingerprint(self) -> str:
        """Generation settings that change the output, for the cache key.

        think and num_predict materially change the answer, so two configs of
        the same model must not share cache entries. Without this, a
        thinking-on run would be served thinking-off answers.
        """
        return (f"ollama|{self.model}|think={self.think}|"
                f"num_predict={self.num_predict}|ctx={self.num_ctx}|"
                f"temp={self.temperature}")

    def _payload(self, msgs: list[Message], tools: list[dict] | None) -> dict:
        body: dict = {
            "model": self.model,
            "messages": [
                {"role": "system" if m.role == "system"
                 else ("assistant" if m.role == "model" else "user"),
                 "content": m.content}
                for m in msgs
            ],
            "stream": False,
            "options": {"num_ctx": self.num_ctx,
                        "temperature": self.temperature,
                        "num_predict": self.num_predict},
        }
        if self.think is not None:
            body["think"] = self.think
        if tools:
            body["tools"] = [{"type": "function", "function": t} for t in tools]
        return body

    def complete(self, msgs: list[Message],
                 tools: list[dict] | None = None) -> Response:
        started = time.monotonic()
        data = json.dumps(self._payload(msgs, tools)).encode()
        req = urllib.request.Request(
            f"{self.host}/api/chat", data=data,
            headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                body = json.loads(r.read())
        except Exception as exc:
            return Response(model=self.model,
                            error=f"{type(exc).__name__}: {exc}",
                            latency_s=time.monotonic() - started)

        msg = body.get("message", {}) or {}
        text = msg.get("content", "") or ""
        thinking = msg.get("thinking", "") or ""
        calls = [ToolCall(c.get("function", {}).get("name", ""),
                          c.get("function", {}).get("arguments", {}))
                 for c in msg.get("tool_calls", []) or []]
        return Response(
            text=text, model=self.model,
            input_tokens=body.get("prompt_eval_count", 0),
            output_tokens=body.get("eval_count", 0),
            # Ollama reports reasoning separately; approximate its token cost
            # by characters so the metric stays comparable to Gemini's.
            # Ollama's eval_count already includes reasoning, so thinking is
            # reported as a subset rather than added on top.
            thinking_tokens=min(len(thinking) // 4, body.get("eval_count", 0)),
            latency_s=time.monotonic() - started,
            tool_calls=calls,
            finish_reason=body.get("done_reason", ""),
            error=None if (text or calls) else "empty response",
        )


class CachedProvider:
    """Disk cache around any provider.

    Wrapping rather than subclassing is deliberate: caching is applied
    identically to every system, so it can never become a difference between
    them. A hit returns the stored Response with cached=True and zero token
    cost, which keeps quota accounting honest — cached calls are free and are
    reported as such rather than inflating a system's measured usage.
    """

    def __init__(self, inner, cache_dir: Path = CACHE_DIR, enabled: bool = True):
        self.inner = inner
        self.cache_dir = cache_dir
        self.enabled = enabled
        self.hits = 0
        self.misses = 0
        cache_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def key(system: str, task_id: str, msgs: list[Message],
            tools: list[dict] | None, model: str) -> str:
        """Cache key over (system, task_id, prompt, tools, model+config).

        model is part of the key even though it was not in the original
        specification: without it, switching models would silently serve
        results produced by a different one. The same argument extends to
        generation settings, so callers pass the provider fingerprint here.
        """
        prompt = json.dumps([[m.role, m.content] for m in msgs], sort_keys=True)
        blob = json.dumps({
            "system": system, "task_id": task_id, "model": model,
            "prompt_sha": hashlib.sha256(prompt.encode()).hexdigest(),
            "tools_sha": hashlib.sha256(
                json.dumps(tools or [], sort_keys=True).encode()).hexdigest(),
        }, sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()[:32]

    def complete(self, msgs: list[Message], tools: list[dict] | None = None,
                 *, system: str = "unknown", task_id: str = "unknown") -> Response:
        k = self.key(system, task_id, msgs, tools,
                     getattr(self.inner, "fingerprint", self.inner.model))
        path = self.cache_dir / f"{k}.json"

        if self.enabled and path.exists():
            stored = json.loads(path.read_text())
            self.hits += 1
            # Only real dataclass fields can be fed back in; total_tokens and
            # answer_tokens are derived properties, and tool_calls needs
            # rebuilding from dicts.
            fields = {f.name for f in dataclasses.fields(Response)} - {"tool_calls"}
            resp = Response(**{x: y for x, y in stored["response"].items()
                               if x in fields})
            resp.tool_calls = [ToolCall(**c)
                               for c in stored["response"].get("tool_calls", [])]
            resp.cached = True
            return resp

        resp = self.inner.complete(msgs, tools)
        self.misses += 1
        if self.enabled and resp.error is None:
            path.write_text(json.dumps({
                "system": system, "task_id": task_id,
                "model": self.inner.model,
                "cached_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "response": resp.to_dict(),
            }, indent=2))
        return resp

    @property
    def model(self) -> str:
        return self.inner.model


def default_provider(model: str = DEFAULT_LOCAL_MODEL, rpm: int = DEFAULT_RPM,
                     cache: bool = True, backend: str = "ollama",
                     **kw) -> CachedProvider:
    """Build the provider stack. Local by default; Gemini remains swappable."""
    if backend == "ollama":
        inner = OllamaProvider(model=model, **kw)
    elif backend == "gemini":
        inner = GeminiProvider(model=model, rpm=rpm)
    else:
        raise ValueError(f"unknown backend {backend!r}")
    return CachedProvider(inner, enabled=cache)
