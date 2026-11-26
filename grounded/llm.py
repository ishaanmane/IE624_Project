"""LLM providers with structured (JSON-schema) output.

- ollama: local models (Qwen3-4B writer/planner/verifier, Qwen3-8B judge). Uses the
  `format` field with the pydantic JSON schema, so small models return valid JSON.
- gemini: Gemini API (judge). Key in GEMINI_API_KEY. Retries on 429/503.
- mock:   deterministic rule-based stand-in (grounded/mock.py) for tests and dry runs.

Every call is logged with role, latency and token counts.
"""
from __future__ import annotations

import json
import os
import re
import time
from collections import defaultdict

import requests
from pydantic import BaseModel, ValidationError


class LLMError(RuntimeError):
    pass


class _Retryable(Exception):
    """Timeout or truncated output: worth one more try with a different seed."""


# Hard output caps per role (tokens). A small model under JSON-constrained decoding can get
# stuck repeating text inside a string field and never close it. The cap turns that into an
# invalid answer, which is retried once with a different seed and a slightly higher temperature.
MAX_TOKENS = {
    "planner": 600, "surface.check": 300, "writer.claims": 2500, "verifier": 300, "reviser": 700,
    "writer.script": 2500, "writer.fix": 2500, "writer.posts": 1800,
    "judge.extract": 3000, "judge.label": 4000, "judge.cite": 2500, "judge.cover": 800, "annotate": 1500,
}


def _clean(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.S)
    if m:
        text = m.group(1).strip()
    if not text.startswith(("{", "[")):
        i = min([i for i in (text.find("{"), text.find("[")) if i >= 0], default=-1)
        if i >= 0:
            text = text[i:]
    return text


def inline_refs(schema: dict) -> dict:
    """Resolve local $ref/$defs so every backend gets a flat schema."""
    defs = schema.get("$defs", {})

    def walk(x):
        if isinstance(x, dict):
            if "$ref" in x and x["$ref"].startswith("#/$defs/"):
                return walk(defs[x["$ref"].split("/")[-1]])
            return {k: walk(v) for k, v in x.items() if k != "$defs"}
        if isinstance(x, list):
            return [walk(v) for v in x]
        return x

    return walk(schema)


def _strip_schema(s):
    """Gemini's responseJsonSchema rejects some keys; keep it plain."""
    if isinstance(s, dict):
        return {k: _strip_schema(v) for k, v in s.items() if k not in ("title", "default")}
    if isinstance(s, list):
        return [_strip_schema(x) for x in s]
    return s


class LLM:
    def __init__(self, cfg: dict, log=None, name: str | None = None):
        self.cfg = cfg
        self.provider = cfg["provider"]
        self.model = cfg.get("model", "mock")
        self.name = name or f"{self.provider}:{self.model}"
        self.log = log
        self.stats = defaultdict(lambda: {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0,
                                          "seconds": 0.0, "schema_failures": 0})
        self._think_ok = True

    # ------------------------------------------------------------------ public
    def json(self, role: str, system: str, user: str, model_cls: type[BaseModel], ctx: dict | None = None,
             temperature: float | None = None) -> BaseModel:
        schema = inline_refs(model_cls.model_json_schema())
        last_err = None
        msg_user = user
        max_tok = int(self.cfg.get("max_tokens", {}).get(role, MAX_TOKENS.get(role, 2048)))
        for attempt in range(2):
            t0 = time.time()
            temp = temperature if temperature is not None else self.cfg.get("temperature", 0.2)
            if attempt:
                temp = min(1.0, (temp or 0.0) + 0.3)
            try:
                if self.provider == "mock":
                    from .mock import mock_response
                    raw, ptok, ctok = json.dumps(mock_response(role, ctx or {}, model_cls)), 0, 0
                elif self.provider == "ollama":
                    raw, ptok, ctok = self._ollama(system, msg_user, schema, temp, max_tok, attempt)
                elif self.provider == "gemini":
                    raw, ptok, ctok = self._gemini(system, msg_user, schema, temp)
                else:
                    raise LLMError(f"unknown provider {self.provider}")
            except _Retryable as e:
                dt = time.time() - t0
                st = self.stats[role]
                st["calls"] += 1
                st["seconds"] += dt
                st["schema_failures"] += 1
                last_err = e
                if self.log:
                    self.log.event("llm_retry", role=role, model=self.name, attempt=attempt, seconds=round(dt, 2),
                                   error=str(e)[:300])
                continue
            dt = time.time() - t0
            st = self.stats[role]
            st["calls"] += 1
            st["prompt_tokens"] += ptok
            st["completion_tokens"] += ctok
            st["seconds"] += dt
            try:
                obj = model_cls.model_validate_json(_clean(raw))
                if self.log:
                    self.log.event("llm", role=role, model=self.name, attempt=attempt, seconds=round(dt, 2),
                                   prompt_tokens=ptok, completion_tokens=ctok, output=obj.model_dump())
                return obj
            except (ValidationError, ValueError) as e:
                st["schema_failures"] += 1
                last_err = e
                if self.log:
                    self.log.event("llm_schema_error", role=role, model=self.name, attempt=attempt,
                                   error=str(e)[:800], raw=raw[:2000])
                msg_user = (user + "\n\nYour previous answer was not valid for the required JSON schema. "
                            f"Error: {str(e)[:400]}\nReturn ONLY valid JSON for the schema.")
        raise LLMError(f"{role}: no valid output after 2 attempts: {last_err}")

    def totals(self) -> dict:
        tot = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "seconds": 0.0, "schema_failures": 0}
        for st in self.stats.values():
            for k in tot:
                tot[k] += st[k]
        tot["seconds"] = round(tot["seconds"], 2)
        return {"total": tot, "by_role": {k: dict(v) for k, v in self.stats.items()}}

    # ------------------------------------------------------------------ providers
    def _ollama(self, system: str, user: str, schema: dict, temperature: float | None,
                max_tokens: int = 2048, attempt: int = 0):
        c = self.cfg
        body = {
            "model": c["model"],
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "stream": False,
            "format": schema,
            "keep_alive": c.get("keep_alive", "15m"),
            "options": {
                "temperature": c.get("temperature", 0.2) if temperature is None else temperature,
                "top_p": c.get("top_p", 0.9),
                "seed": c.get("seed", 7) + attempt,
                "num_ctx": c.get("num_ctx", 32768),
                "num_predict": max_tokens,
                "repeat_penalty": c.get("repeat_penalty", 1.05),
            },
        }
        if self._think_ok and "think" in c:
            body["think"] = bool(c["think"])
        url = f"{c.get('host', 'http://localhost:11434')}/api/chat"
        for attempt in range(3):
            try:
                r = requests.post(url, json=body, timeout=(10, c.get("timeout_s", 240)))
            except requests.Timeout as e:
                raise _Retryable(f"timeout after {c.get('timeout_s', 240)} s ({e})")
            except requests.ConnectionError as e:
                raise LLMError(f"cannot reach Ollama at {url}. Is `ollama serve` running? ({e})")
            if r.status_code == 400 and "think" in r.text and "think" in body:
                self._think_ok = False
                body.pop("think")
                continue
            if r.status_code == 404:
                raise LLMError(f"Ollama model '{c['model']}' not found. Run: ollama pull {c['model']}")
            if r.status_code >= 500 and attempt < 2:
                time.sleep(5)
                continue
            r.raise_for_status()
            d = r.json()
            if d.get("done_reason") == "length":
                raise _Retryable(f"output hit the {max_tokens}-token cap (probably a repetition loop)")
            return d["message"]["content"], d.get("prompt_eval_count", 0), d.get("eval_count", 0)
        raise LLMError(f"Ollama failed: {r.status_code} {r.text[:300]}")

    def _gemini(self, system: str, user: str, schema: dict, temperature: float | None):
        key = os.environ.get("GEMINI_API_KEY")
        if not key:
            raise LLMError("GEMINI_API_KEY is not set (put it in .env)")
        c = self.cfg
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{c['model']}:generateContent"
        gen = {"temperature": c.get("temperature", 0.0) if temperature is None else temperature,
               "responseMimeType": "application/json",
               "responseJsonSchema": _strip_schema(schema)}
        body = {"systemInstruction": {"parts": [{"text": system}]},
                "contents": [{"role": "user", "parts": [{"text": user}]}],
                "generationConfig": gen}
        waits = [20, 60, 120]
        for attempt in range(4):
            try:
                r = requests.post(url, headers={"x-goog-api-key": key}, json=body,
                                  timeout=(10, c.get("timeout_s", 150)))
            except (requests.Timeout, requests.ConnectionError) as e:
                if attempt < 3:
                    time.sleep(waits[min(attempt, 2)])
                    continue
                raise _Retryable(f"Gemini unreachable or too slow: {e}")
            if r.status_code == 400 and "responseJsonSchema" in body["generationConfig"]:
                # older API surface: fall back to schema-in-prompt
                body["generationConfig"].pop("responseJsonSchema")
                body["contents"][0]["parts"][0]["text"] = user + "\n\nJSON schema:\n" + json.dumps(schema)
                continue
            if r.status_code in (429, 500, 503) and attempt < 3:
                time.sleep(waits[min(attempt, 2)])
                continue
            if r.status_code != 200:
                raise LLMError(f"Gemini {r.status_code}: {r.text[:400]}")
            d = r.json()
            try:
                text = "".join(p.get("text", "") for p in d["candidates"][0]["content"]["parts"])
            except (KeyError, IndexError):
                raise LLMError(f"Gemini returned no text: {json.dumps(d)[:400]}")
            u = d.get("usageMetadata", {})
            return text, u.get("promptTokenCount", 0), u.get("candidatesTokenCount", 0)
        raise LLMError("Gemini: retries exhausted")
