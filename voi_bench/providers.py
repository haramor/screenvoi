"""Optional SDK adapters with tools always enabled and replayable provider history."""
from __future__ import annotations

import json
import threading
import time

from .agent import Reply
from .resources import conservative_count


def error_info(exc):
    code = getattr(exc, "status_code", None)
    name = type(exc).__name__
    lower = name.lower()
    # Classify from structured error codes; never persist raw error bodies/headers.
    body = getattr(exc, "body", None)
    error = body.get("error", body) if isinstance(body, dict) else {}
    tag = str(error.get("code", "") if isinstance(error, dict) else "").lower()
    message = str(error.get("message", "") if isinstance(error, dict) else "").lower()
    context_error = tag in {"context_length_exceeded", "prompt_too_long"} or (
        code == 400 and any(t in message for t in ("prompt is too long", "maximum context length", "context window exceeded")))
    category = ("context_overflow" if context_error else
                "authentication" if code in {401, 403} else "rate_limit" if code == 429 else
                "server_error" if code and code >= 500 else "timeout" if "timeout" in lower else
                "connection" if "connection" in lower else "invalid_request" if code == 400 else "api_error")
    result = {"type": name, "category": category, "status_code": code,
              "retryable": category in {"rate_limit", "server_error", "timeout", "connection"}}
    headers = getattr(getattr(exc, "response", None), "headers", {}) or {}
    try:
        result["retry_after"] = min(60.0, max(0, float(headers.get("retry-after", 0))))
    except (ValueError, TypeError):
        result["retry_after"] = 0
    return result


class RateLimiter:
    def __init__(self, requests_per_minute=None):
        self.interval = 60 / requests_per_minute if requests_per_minute else 0
        self.next_slot = 0.0
        self.lock = threading.Lock()

    def acquire(self, timeout):
        with self.lock:
            now = time.monotonic()
            wait = max(0, self.next_slot - now)
            if wait >= timeout:
                raise TimeoutError("request rate wait exceeds request deadline")
            self.next_slot = now + wait + self.interval
        if wait:
            time.sleep(wait)
        return max(.001, timeout - wait)


def anthropic_messages(messages):
    result = []
    for m in messages:
        if m["role"] == "assistant":
            # Preserve thinking/redacted-thinking/signatures in their original order.
            content = m.get("provider_content")
            if content is None:
                content = ([{"type": "text", "text": m["content"]}] if m["content"] else [])
                content += [{"type": "tool_use", "id": c["id"], "name": c["name"],
                             "input": c["arguments"]} for c in m.get("tool_calls", [])]
            result.append({"role": "assistant", "content": content or [{"type": "text", "text": "[Empty response]"}]})
        elif m["role"] == "tool":
            block = {"type": "tool_result", "tool_use_id": m["tool_call_id"],
                     "content": m["content"], "is_error": m["is_error"]}
            if result and result[-1]["role"] == "user" and isinstance(result[-1]["content"], list):
                result[-1]["content"].append(block)
            else:
                result.append({"role": "user", "content": [block]})
        else:
            result.append({"role": "user", "content": m["content"]})
    return result


def openai_messages(messages, system, system_role="developer"):
    # Open-weight chat templates (vLLM, SGLang, ...) only know "system" and may silently drop a
    # "developer" message, so OpenAI-compatible servers need --system-role system.
    result = [{"role": system_role, "content": system}]
    for m in messages:
        item = {"role": m["role"], "content": m["content"]}
        if m["role"] == "assistant" and m.get("tool_calls"):
            item["tool_calls"] = [{"id": c["id"], "type": "function", "function": {
                "name": c["name"], "arguments": c.get("raw_arguments", json.dumps(c["arguments"]))}}
                for c in m["tool_calls"]]
        if m["role"] == "tool":
            item["tool_call_id"] = m["tool_call_id"]
        result.append(item)
    return result


class AnthropicBackend:
    def __init__(self, model, *, max_tokens=16384, temperature=None, timeout=120, client=None,
                 thinking=None, thinking_budget=None, effort=None, rate_limiter=None):
        if thinking not in {None, "enabled", "adaptive"}:
            raise ValueError("thinking must be enabled or adaptive")
        if thinking == "enabled" and (thinking_budget is None or not 1024 <= thinking_budget < max_tokens):
            raise ValueError("manual thinking needs 1024 <= thinking_budget < max_tokens")
        if thinking != "enabled" and thinking_budget is not None:
            raise ValueError("thinking_budget requires manual thinking")
        if effort is not None and thinking != "adaptive":
            raise ValueError("Anthropic effort requires adaptive thinking")
        if thinking and temperature is not None:
            raise ValueError("omit temperature when configuring Anthropic thinking")
        if client is None:
            from anthropic import Anthropic
            client = Anthropic(timeout=timeout, max_retries=0)
        self.client, self.model = client, model
        self.max_tokens = max_tokens
        self.rate_limiter = rate_limiter or RateLimiter()
        self.options = {}
        if temperature is not None:
            self.options["temperature"] = temperature
        if thinking:
            self.options["thinking"] = {"type": thinking}
            if thinking == "enabled":
                self.options["thinking"]["budget_tokens"] = thinking_budget
                self.options["extra_headers"] = {"anthropic-beta": "interleaved-thinking-2025-05-14"}
        if effort is not None:
            self.options["output_config"] = {"effort": effort}

    def payload(self, messages, tools, system):
        return {"model": self.model, "system": system, "messages": anthropic_messages(messages),
                "tools": tools, "tool_choice": {"type": "auto"}, **self.options}

    def count_tokens(self, messages, tools, system, *, timeout, mode="estimate"):
        payload = self.payload(messages, tools, system)
        if mode == "provider":
            permitted = {k: v for k, v in payload.items() if k in {"model", "system", "messages", "tools", "thinking"}}
            timeout = self.rate_limiter.acquire(timeout)
            response = self.client.messages.count_tokens(**permitted, timeout=timeout)
            return {"tokens": response.input_tokens, "method": "anthropic_count_tokens", "exact": False}
        return conservative_count(payload)

    def complete(self, messages, tools, system, *, timeout, max_tokens=None):
        timeout = self.rate_limiter.acquire(timeout)
        response = self.client.messages.create(**self.payload(messages, tools, system),
                                              max_tokens=max_tokens or self.max_tokens, timeout=timeout)
        content = [b.model_dump(exclude_none=True) if hasattr(b, "model_dump") else vars(b) for b in response.content]
        return Reply(text="\n".join(b.text for b in response.content if b.type == "text"),
                     calls=[{"id": b.id, "name": b.name, "arguments": b.input}
                            for b in response.content if b.type == "tool_use"],
                     usage=response.usage.model_dump(), response_id=response.id,
                     provider_content=content, resolved_model=getattr(response, "model", self.model),
                     finish_reason=getattr(response, "stop_reason", None),
                     refusal=any(b.type == "refusal" for b in response.content))


class OpenAIBackend:
    def __init__(self, model, *, max_tokens=16384, temperature=None, timeout=120, client=None,
                 reasoning_effort=None, rate_limiter=None, system_role="developer"):
        if system_role not in {"developer", "system"}:
            raise ValueError("system_role must be developer or system")
        if client is None:
            from openai import OpenAI
            client = OpenAI(timeout=timeout, max_retries=0)
        self.system_role = system_role
        self.client, self.model, self.max_tokens = client, model, max_tokens
        self.rate_limiter = rate_limiter or RateLimiter()
        self.options = {}
        if temperature is not None:
            self.options["temperature"] = temperature
        if reasoning_effort is not None:
            self.options["reasoning_effort"] = reasoning_effort

    def payload(self, messages, tools, system):
        return {"model": self.model, "messages": openai_messages(messages, system, self.system_role),
                "tools": [{"type": "function", "function": {"name": t["name"], "description": t["description"],
                           "parameters": t["input_schema"]}} for t in tools], "tool_choice": "auto", **self.options}

    def count_tokens(self, messages, tools, system, *, timeout, mode="estimate"):
        if mode != "estimate":
            raise ValueError("OpenAI Chat Completions supports the conservative estimate counter here")
        return conservative_count(self.payload(messages, tools, system))

    def complete(self, messages, tools, system, *, timeout, max_tokens=None):
        timeout = self.rate_limiter.acquire(timeout)
        response = self.client.chat.completions.create(**self.payload(messages, tools, system),
                         max_completion_tokens=max_tokens or self.max_tokens, timeout=timeout)
        message = response.choices[0].message
        calls = []
        for c in message.tool_calls or []:
            try:
                args = json.loads(c.function.arguments)
            except (ValueError, TypeError):
                args = c.function.arguments
            calls.append({"id": c.id, "name": c.function.name, "arguments": args,
                          "raw_arguments": c.function.arguments})
        return Reply(text=message.content or "", calls=calls,
                     usage=response.usage.model_dump() if response.usage else {}, response_id=response.id,
                     resolved_model=getattr(response, "model", self.model),
                     finish_reason=getattr(response.choices[0], "finish_reason", None),
                     refusal=bool(getattr(message, "refusal", None)))
