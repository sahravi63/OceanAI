"""LLM client: Ollama, any OpenAI-compatible endpoint, or an offline stub.

Every call is tagged with a `task` so usage (tokens, latency) can be attributed
per factory stage, and so a run-level budget can be enforced.

Robustness contract for structured calls (`chat_json`):
  1. ask for JSON (native JSON mode where the backend supports it)
  2. tolerant extraction + repair
  3. one re-ask that shows the model its own broken output
  4. deterministic `fallback()` supplied by the caller - logged as a fallback,
     so the report can say how often the small model failed us.
The `stub` backend skips 1-3 and always uses the fallback: it makes the whole
pipeline runnable offline (CI, smoke tests) without pretending to be a model.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import requests

from .jsonutil import JSONExtractionError, extract_json


class BudgetExceeded(RuntimeError):
    pass


@dataclass
class Usage:
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0
    json_failures: int = 0
    fallbacks: int = 0
    cache_hits: int = 0
    by_task: dict = field(default_factory=dict)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def add(self, task: str, pt: int, ct: int, secs: float):
        self.calls += 1
        self.prompt_tokens += pt
        self.completion_tokens += ct
        self.seconds += secs
        t = self.by_task.setdefault(task, {"calls": 0, "tokens": 0, "seconds": 0.0})
        t["calls"] += 1
        t["tokens"] += pt + ct
        t["seconds"] = round(t["seconds"] + secs, 2)

    def snapshot(self) -> dict:
        return {
            "calls": self.calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "seconds": round(self.seconds, 1),
            "json_failures": self.json_failures,
            "fallbacks": self.fallbacks,
            "cache_hits": self.cache_hits,
            "by_task": self.by_task,
        }


def _est_tokens(text: str) -> int:
    return max(1, len(text) // 4)


class LLMClient:
    def __init__(
        self,
        backend: str = "ollama",
        model: str = "qwen2.5:3b",
        base_url: str | None = None,
        api_key: str | None = None,
        temperature: float = 0.2,
        timeout: int = 180,
        cache_dir: str | Path | None = None,
        max_tokens_budget: int | None = None,
        usage: Usage | None = None,
        num_ctx: int = 8192,
    ):
        self.backend = backend
        self.model = model
        self.temperature = temperature
        self.timeout = timeout
        self.num_ctx = num_ctx
        self.api_key = api_key
        if base_url:
            self.base_url = base_url.rstrip("/")
        elif backend == "ollama":
            self.base_url = "http://localhost:11434"
        else:
            self.base_url = "https://api.openai.com/v1"
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.max_tokens_budget = max_tokens_budget
        self.usage = usage or Usage()

    # ------------------------------------------------------------------ factory
    @classmethod
    def from_env(cls, role: str = "main", **overrides) -> "LLMClient":
        """role='judge' reads FORGE_JUDGE_* first (use a different model to reduce self-preference)."""
        def env(name, default=None):
            if role == "judge":
                v = os.getenv(f"FORGE_JUDGE_{name}")
                if v:
                    return v
            return os.getenv(f"FORGE_{name}", default)

        kw = dict(
            backend=env("BACKEND", "ollama"),
            model=env("MODEL", "qwen2.5:3b"),
            base_url=env("BASE_URL"),
            api_key=env("API_KEY") or os.getenv("OPENAI_API_KEY") or os.getenv("GROQ_API_KEY"),
            temperature=float(env("TEMPERATURE", "0.2")),
        )
        kw.update({k: v for k, v in overrides.items() if v is not None})
        return cls(**kw)

    @property
    def is_stub(self) -> bool:
        return self.backend == "stub"

    def describe(self) -> str:
        return f"{self.backend}:{self.model}"

    # ------------------------------------------------------------------ budget
    def _check_budget(self):
        if self.max_tokens_budget and self.usage.total_tokens >= self.max_tokens_budget:
            raise BudgetExceeded(
                f"token budget exhausted ({self.usage.total_tokens}/{self.max_tokens_budget})"
            )

    def remaining_budget(self) -> int | None:
        if not self.max_tokens_budget:
            return None
        return max(0, self.max_tokens_budget - self.usage.total_tokens)

    # ------------------------------------------------------------------ core
    def chat(
        self,
        messages: list[dict],
        *,
        task: str = "misc",
        json_mode: bool = False,
        temperature: float | None = None,
        max_tokens: int = 1024,
    ) -> str:
        if self.is_stub:
            raise RuntimeError("stub backend has no free-text generation; caller must use a fallback")
        self._check_budget()
        temp = self.temperature if temperature is None else temperature
        key = None
        if self.cache_dir:
            key = hashlib.sha256(
                json.dumps([self.backend, self.model, messages, temp, json_mode], sort_keys=True).encode()
            ).hexdigest()[:24]
            f = self.cache_dir / f"{key}.json"
            if f.exists():
                self.usage.cache_hits += 1
                return json.loads(f.read_text(encoding="utf-8"))["content"]
        t0 = time.time()
        if self.backend == "ollama":
            content, pt, ct = self._ollama(messages, json_mode, temp, max_tokens)
        elif self.backend in ("openai", "groq", "openai_compatible"):
            content, pt, ct = self._openai(messages, json_mode, temp, max_tokens)
        else:
            raise ValueError(f"unknown backend {self.backend}")
        self.usage.add(task, pt, ct, time.time() - t0)
        if key:
            (self.cache_dir / f"{key}.json").write_text(json.dumps({"content": content}), encoding="utf-8")
        return content

    def _ollama(self, messages, json_mode, temp, max_tokens):
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": temp, "num_predict": max_tokens, "num_ctx": self.num_ctx},
        }
        if json_mode:
            payload["format"] = "json"
        r = requests.post(f"{self.base_url}/api/chat", json=payload, timeout=self.timeout)
        r.raise_for_status()
        d = r.json()
        content = d.get("message", {}).get("content", "")
        pt = d.get("prompt_eval_count") or _est_tokens(json.dumps(messages))
        ct = d.get("eval_count") or _est_tokens(content)
        return content, pt, ct

    def _openai(self, messages, json_mode, temp, max_tokens):
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = {"model": self.model, "messages": messages, "temperature": temp, "max_tokens": max_tokens}
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        for attempt in range(4):
            r = requests.post(f"{self.base_url}/chat/completions", json=payload, headers=headers, timeout=self.timeout)
            if r.status_code == 429 and attempt < 3:  # free tiers rate-limit: back off
                time.sleep(float(r.headers.get("retry-after", 2 ** (attempt + 1))))
                continue
            if r.status_code == 400 and json_mode and "response_format" in payload:
                payload.pop("response_format")  # some servers don't support it
                continue
            r.raise_for_status()
            break
        d = r.json()
        content = d["choices"][0]["message"].get("content") or ""
        u = d.get("usage") or {}
        pt = u.get("prompt_tokens") or _est_tokens(json.dumps(messages))
        ct = u.get("completion_tokens") or _est_tokens(content)
        return content, pt, ct

    # ------------------------------------------------------------------ structured
    def chat_json(
        self,
        messages: list[dict],
        *,
        task: str,
        fallback: Callable[[], Any],
        expect: type = dict,
        validate: Callable[[Any], bool] | None = None,
        temperature: float | None = None,
        max_tokens: int = 1500,
    ) -> tuple[Any, bool]:
        """Returns (value, used_fallback)."""
        if self.is_stub:
            self.usage.fallbacks += 1
            return fallback(), True
        last = ""
        msgs = list(messages)
        for attempt in range(2):
            try:
                last = self.chat(msgs, task=task, json_mode=True, temperature=temperature, max_tokens=max_tokens)
                val = extract_json(last, expect=expect)
                if validate is None or validate(val):
                    return val, False
                raise JSONExtractionError("validation failed")
            except BudgetExceeded:
                raise
            except (JSONExtractionError, requests.RequestException, KeyError, ValueError) as e:
                self.usage.json_failures += 1
                msgs = list(messages) + [
                    {"role": "assistant", "content": (last or "")[:1500]},
                    {
                        "role": "user",
                        "content": f"That was not valid for the required format ({str(e)[:120]}). "
                        "Reply again with ONLY the JSON, no prose, no code fences.",
                    },
                ]
        self.usage.fallbacks += 1
        return fallback(), True

    def health_check(self) -> tuple[bool, str]:
        if self.is_stub:
            return True, "stub backend (offline, deterministic fallbacks only)"
        try:
            out = self.chat([{"role": "user", "content": 'Reply with JSON {"ok": true}'}], task="health", json_mode=True, max_tokens=20)
            extract_json(out)
            return True, f"{self.describe()} responded"
        except Exception as e:  # pragma: no cover - network dependent
            return False, f"{self.describe()} unreachable: {e}"
