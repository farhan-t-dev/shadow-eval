"""Judge interfaces.

``NullJudge`` is the default and never invents a semantic verdict: free-text
differences become ``unjudged`` and do not count as matches. ``LLMJudge`` is
optional and talks to an OpenAI-compatible chat-completions endpoint using
standard-library HTTP. ``DemoJudge`` is a deterministic, offline heuristic used
only by the synthetic demo; it is not a general-purpose judge.
"""

from __future__ import annotations

import http.client
import json
import math
import os
import random
import re
import time
import urllib.error
import urllib.request
import warnings
from typing import Protocol, runtime_checkable

from shadow_eval.exceptions import JudgeError

_DEFAULT_TIMEOUT = 30.0
_DEFAULT_RETRIES = 2
_DEFAULT_REQUEST_CAP = 200
_MAX_RETRIES = 8

_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "been",
    "by",
    "for",
    "from",
    "has",
    "have",
    "i",
    "in",
    "is",
    "it",
    "its",
    "of",
    "on",
    "or",
    "that",
    "the",
    "this",
    "to",
    "was",
    "we",
    "were",
    "will",
    "with",
    "your",
}


@runtime_checkable
class Judge(Protocol):
    name: str
    model_name: str | None

    def same_meaning(self, field: str, left: str, right: str) -> bool | None:
        """Return True/False, or None when the judge cannot decide."""


class NullJudge:
    name = "null"
    model_name = None

    def same_meaning(self, field: str, left: str, right: str) -> bool | None:
        return None


def _tokens(text: str) -> set[str]:
    return {
        token
        for token in re.findall(r"[a-z0-9]+", text.lower())
        if token not in _STOPWORDS
    }


class DemoJudge:
    """Deterministic token-overlap judge for the synthetic helpdesk demo only.

    It exists so the demo can exercise the ``equivalent`` label offline. Do not
    use it to make decisions about real agent output.
    """

    name = "demo-heuristic-v1"
    model_name = "demo-heuristic-v1"

    def __init__(self, threshold: float = 0.6) -> None:
        self.threshold = threshold
        self._cache: dict[tuple[str, str, str], bool] = {}

    def same_meaning(self, field: str, left: str, right: str) -> bool | None:
        key = (field, left, right)
        if key in self._cache:
            return self._cache[key]
        left_tokens = _tokens(left)
        right_tokens = _tokens(right)
        if not left_tokens or not right_tokens:
            result = False
        else:
            overlap = len(left_tokens & right_tokens) / len(left_tokens | right_tokens)
            result = overlap >= self.threshold
        self._cache[key] = result
        return result


class LLMJudge:
    """OpenAI-compatible judge configured from environment variables.

    Reads ``SHADOW_EVAL_JUDGE_BASE_URL`` (fallback ``OPENAI_BASE_URL``),
    ``SHADOW_EVAL_JUDGE_API_KEY`` (fallback ``OPENAI_API_KEY``) and
    ``SHADOW_EVAL_JUDGE_MODEL`` (fallback ``OPENAI_MODEL``).
    """

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        timeout: float = _DEFAULT_TIMEOUT,
        max_retries: int = _DEFAULT_RETRIES,
        max_requests: int = _DEFAULT_REQUEST_CAP,
    ) -> None:
        if not math.isfinite(timeout) or timeout <= 0:
            raise JudgeError("SHADOW_EVAL_JUDGE_TIMEOUT must be a positive, finite number")
        if not 0 <= max_retries <= _MAX_RETRIES:
            raise JudgeError(f"SHADOW_EVAL_JUDGE_MAX_RETRIES must be between 0 and {_MAX_RETRIES}")
        if max_requests <= 0:
            raise JudgeError("SHADOW_EVAL_JUDGE_MAX_REQUESTS must be a positive integer")
        self.base_url = base_url.rstrip("/")
        self._api_key = api_key
        self.model_name = model
        self.name = f"llm:{model}"
        self.timeout = timeout
        self.max_retries = max_retries
        self.max_requests = max_requests
        self._cache: dict[tuple[str, str, str], bool] = {}
        self.start_run()

    def start_run(self) -> None:
        """Reset usage for a new evaluation while retaining cached verdicts."""
        self._requests = self._retries = self._cache_hits = self._cache_misses = 0

    @property
    def statistics(self) -> dict[str, int]:
        return {
            "requests": self._requests,
            "retries": self._retries,
            "cache_hits": self._cache_hits,
            "cache_misses": self._cache_misses,
        }

    @classmethod
    def from_env(cls) -> LLMJudge:
        base_url = os.environ.get("SHADOW_EVAL_JUDGE_BASE_URL") or os.environ.get(
            "OPENAI_BASE_URL"
        )
        api_key = os.environ.get("SHADOW_EVAL_JUDGE_API_KEY") or os.environ.get(
            "OPENAI_API_KEY"
        )
        model = os.environ.get("SHADOW_EVAL_JUDGE_MODEL") or os.environ.get("OPENAI_MODEL")
        missing = [
            name
            for name, value in (
                ("SHADOW_EVAL_JUDGE_BASE_URL/OPENAI_BASE_URL", base_url),
                ("SHADOW_EVAL_JUDGE_API_KEY/OPENAI_API_KEY", api_key),
                ("SHADOW_EVAL_JUDGE_MODEL/OPENAI_MODEL", model),
            )
            if not value
        ]
        if missing:
            raise JudgeError("LLM judge is missing environment variable(s): " + ", ".join(missing))
        options = {}
        for option, name, default, parser in (
            ("timeout", "SHADOW_EVAL_JUDGE_TIMEOUT", _DEFAULT_TIMEOUT, float),
            ("max_retries", "SHADOW_EVAL_JUDGE_MAX_RETRIES", _DEFAULT_RETRIES, int),
            ("max_requests", "SHADOW_EVAL_JUDGE_MAX_REQUESTS", _DEFAULT_REQUEST_CAP, int),
        ):
            try:
                options[option] = parser(os.environ.get(name, str(default)))
            except ValueError as exc:
                raise JudgeError(f"{name} must be a {parser.__name__}") from exc
        return cls(base_url=base_url, api_key=api_key, model=model, **options)

    def _endpoint(self) -> str:
        if self.base_url.endswith("/chat/completions"):
            return self.base_url
        return f"{self.base_url}/chat/completions"

    def _send(self, request: urllib.request.Request) -> bytes:
        for attempt in range(self.max_retries + 1):
            if self._requests >= self.max_requests:
                raise JudgeError(f"LLM judge request cap reached ({self.max_requests} attempts)")
            if attempt:
                ceiling = min(4.0, 0.5 * 2 ** (attempt - 1))
                time.sleep(random.uniform(0, ceiling))
                self._retries += 1
            self._requests += 1
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    return response.read()
            except urllib.error.HTTPError as exc:
                status = exc.code
                exc.close()
                if (status != 429 and not 500 <= status <= 599) or attempt == self.max_retries:
                    raise JudgeError(f"judge request failed with HTTP {status}") from exc
            except urllib.error.URLError as exc:
                if not isinstance(exc.reason, TimeoutError):
                    raise JudgeError("judge network request failed") from exc
                if attempt == self.max_retries:
                    raise JudgeError("judge request timed out") from exc
            except TimeoutError as exc:
                if attempt == self.max_retries:
                    raise JudgeError("judge request timed out") from exc
            except (OSError, http.client.HTTPException, ValueError) as exc:
                raise JudgeError("judge network request failed") from exc
        raise AssertionError("unreachable after bounded judge attempts")

    def _request(self, field: str, left: str, right: str) -> bool:
        prompt = (
            "You compare two values from the same field of two actions performed on "
            "the same case. Decide whether they have the same operational meaning. "
            "Ignore tone and phrasing. Return JSON only: {\"same_meaning\": true|false}.\n\n"
            f"Field: {field}\nValue A: {left}\nValue B: {right}"
        )
        payload = {
            "model": self.model_name,
            "temperature": 0,
            "messages": [
                {
                    "role": "system",
                    "content": "You are a strict evaluator. Reply with JSON only.",
                },
                {"role": "user", "content": prompt},
            ],
        }
        try:
            request = urllib.request.Request(
                self._endpoint(),
                data=json.dumps(payload).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self._api_key}",
                },
                method="POST",
            )
        except ValueError as exc:
            raise JudgeError("invalid LLM judge endpoint") from exc
        try:
            body = json.loads(self._send(request).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise JudgeError("judge response was not valid JSON") from exc

        try:
            content = body["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise JudgeError("judge response did not contain choices[0].message.content") from exc
        text = str(content).strip()
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            raise JudgeError("judge did not return a valid JSON verdict") from exc
        if isinstance(parsed, bool):
            return parsed
        if not isinstance(parsed, dict) or not isinstance(parsed.get("same_meaning"), bool):
            raise JudgeError("judge JSON must contain a boolean same_meaning")
        return parsed["same_meaning"]

    def same_meaning(self, field: str, left: str, right: str) -> bool | None:
        key = (field, left, right)
        if key in self._cache:
            self._cache_hits += 1
            return self._cache[key]
        self._cache_misses += 1
        verdict = self._request(field, left, right)
        self._cache[key] = verdict
        return verdict


def judge_warnings(judge: Judge, agent_model: str | None) -> list[str]:
    """Loud warnings required when judge/agent model identity is risky."""

    if isinstance(judge, NullJudge):
        return []
    messages: list[str] = []
    if not agent_model:
        messages.append(
            "JUDGE MODEL RISK: the agent model is unknown, so shadow-eval cannot "
            "verify that the judge differs from the agent model."
        )
    elif judge.model_name and judge.model_name == agent_model:
        messages.append(
            f"JUDGE MODEL RISK: judge model {judge.model_name!r} is the same as the "
            "agent model; self-judging inflates agreement."
        )
    for message in messages:
        warnings.warn(message, UserWarning, stacklevel=2)
    return messages
