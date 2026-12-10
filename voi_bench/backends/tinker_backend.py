"""Tinker sampling backend for the VOI harness (Thinking Machines Inkling models via tml-renderers).

The harness (voi_bench.agent.run_episode) keeps an Anthropic-shaped transcript: user / assistant /
tool messages. This backend renders that transcript to TML tokens, samples with Tinker, parses the
sampled tokens back into text, thinking and tool calls, and returns a voi_bench.agent.Reply.

Exact tokens. Every assistant message carries the exact sampled token ids (and their sampler
logprobs) in `provider_content["tinker"]`. The prompt for the next turn is never re-rendered from
parsed text: `episode_tokens` rebuilds the token stream as
    prompt(system, tools, first user message)
    + sampled_1 + observation_1 + sampled_2 + observation_2 + ...
with tml-renderers' `bridge_to_next_turn`, which keeps the sampled prefix byte-identical and renders
only the new tool results / user messages. The same function gives the training sequence and its
loss mask (1 on sampled assistant tokens, including tool calls; 0 on the prompt, tool results and
other environment messages), so sampling and training see the same tokens.

The system prompt is a parameter, so the same transcript can be scored under a different system
prompt (the skill-conditioned teacher): only the first segment changes; the sampled and
observation segments are identical (checked in tests).

Optional dependencies: tinker, tml-renderers (needs torch). Imported lazily.
"""
from __future__ import annotations

import hashlib
import json
import math
import threading
from dataclasses import dataclass, field

from ..agent import Reply

DEFAULT_CONTEXT_WINDOW = 65536


class ModelOutputError(Exception):
    """The model's sampled tokens could not be parsed into messages (malformed TML). A model
    failure, not an infrastructure failure: the harness records it as status api_error with
    error_type ModelOutputError, and analyses count it as a format/tool error."""
    status_code = None


class ContextWindowError(Exception):
    """Prompt + output reserve exceed the model's context window (classified as context_overflow)."""
    status_code = 400

    def __init__(self, message):
        super().__init__(message)
        self.body = {"error": {"code": "context_length_exceeded", "message": message}}


def make_renderer(effort):
    from tml_renderers import renderers
    return renderers.Inkling(effort=effort)


def _tokens(spans):
    out = []
    for s in spans:
        inner = s.span
        if not hasattr(inner, "tokens"):
            raise TypeError(f"non-text span {type(inner).__name__} in a text-only episode")
        out.extend(int(t) for t in inner.tokens)
    return out


def _tail_after_model(messages):
    """Messages after the last model-authored message (tool results, user nudges)."""
    from tml_renderers import chat
    idx = max((i for i, m in enumerate(messages) if m.author.kind == chat.AuthorKind.Model), default=-1)
    return list(messages)[idx + 1:]


def _harness_tail_to_anthropic(tail):
    """Harness messages after an assistant turn -> Anthropic message dicts (same grouping as
    voi_bench.providers.anthropic_messages: consecutive tool results share one user message)."""
    result = []
    for m in tail:
        if m["role"] == "tool":
            block = {"type": "tool_result", "tool_use_id": m["tool_call_id"], "content": m["content"],
                     "is_error": bool(m.get("is_error"))}
            if result and result[-1]["role"] == "user" and isinstance(result[-1]["content"], list):
                result[-1]["content"].append(block)
            else:
                result.append({"role": "user", "content": [block]})
        elif m["role"] == "user":
            result.append({"role": "user", "content": m["content"]})
        else:
            raise ValueError(f"unexpected role in tail: {m['role']}")
    return result


@dataclass
class EpisodeTokens:
    """Token stream of an episode so far. segments: list of (kind, tokens) with kind in
    {"prompt", "sampled", "observation"}; `prompt_tokens` is what the next sample conditions on."""
    segments: list = field(default_factory=list)
    prompt_tokens: list = field(default_factory=list)
    parser: object = None
    spans: list = field(default_factory=list)
    history: list = field(default_factory=list)

    def flat(self):
        return [t for _, toks in self.segments for t in toks]

    def mask(self):
        return [1 if kind == "sampled" else 0 for kind, toks in self.segments for _ in toks]


def episode_tokens(renderer, system, tools, messages, *, include_trailing=True):
    """Rebuild the exact token stream of a harness transcript.

    `messages` is the harness transcript (first message: the task prompt as a user message).
    Assistant messages must carry provider_content["tinker"]["tokens"]. If the transcript ends with
    environment messages (tool results / user nudge) and include_trailing is True, they are bridged
    and the returned prompt ends ready for the next sample."""
    from tml_renderers import chat
    if not messages or messages[0]["role"] != "user":
        raise ValueError("transcript must start with the user task prompt")
    initial = chat.MessageList.from_anthropic_messages([{"role": "user", "content": messages[0]["content"]}],
                                                       system=system, tools=tools)
    spans, parser = renderer.render_for_completion(initial)
    history = list(initial)
    segments = [("prompt", _tokens(spans))]
    i = 1
    while i < len(messages):
        m = messages[i]
        if m["role"] != "assistant":
            raise ValueError(f"expected an assistant message at {i}, got {m['role']}")
        sampled = list(m["provider_content"]["tinker"]["tokens"])
        segments.append(("sampled", sampled))
        spans = list(spans) + [chat.TokenSpan(chat.EncodedTextTokenSpan(sampled))]
        j = i + 1
        while j < len(messages) and messages[j]["role"] != "assistant":
            j += 1
        tail = messages[i + 1:j]
        if tail and (j < len(messages) or include_trailing):
            # Parse only turns that are followed by a bridge (a final truncated turn need not parse).
            history = history + list(parser.parse_tokens(sampled).messages)
            anth = chat.MessageList(history).to_anthropic_messages()["messages"] + _harness_tail_to_anthropic(tail)
            full = list(chat.MessageList.from_anthropic_messages(anth, system=system, tools=tools))
            nxt = _tail_after_model(full)
            if not nxt:
                raise ValueError("tool results did not convert to TML messages")
            spans, suffix, parser = renderer.bridge_to_next_turn(spans, history, nxt)
            history = history + nxt
            segments.append(("observation", _tokens(suffix)))
        i = j
    ep = EpisodeTokens(segments=segments, parser=parser, spans=spans, history=history)
    ep.prompt_tokens = ep.flat()
    if _tokens(spans) != ep.prompt_tokens:
        raise AssertionError("bridged spans diverged from the segment concatenation")
    return ep


def parse_sample(parser, tokens):
    """Sampled tokens -> (text, thinking, calls). Raises ModelOutputError on malformed output."""
    from tml_renderers import chat
    try:
        messages = parser.parse_tokens(tokens).messages
    except ValueError as exc:  # tml_renderers.parse_errors.ParseError subclasses ValueError
        raise ModelOutputError(f"{type(exc).__name__}: {str(exc)[:200]}") from None
    text, thinking, calls = [], [], []
    for msg in messages:
        c = msg.content
        if isinstance(c, chat.Text):
            text.append(c.text)
        elif isinstance(c, chat.Thinking):
            thinking.append(c.text)
        elif isinstance(c, chat.InvokeTool):
            args = {}
            for a in c.args:
                try:
                    args[a.name] = json.loads(a.value)
                except (ValueError, TypeError):
                    args[a.name] = a.value
            calls.append({"id": c.tool_call_id or f"call_{len(calls)}", "name": c.name, "arguments": args})
    return "\n".join(text), "\n".join(thinking), calls


@dataclass
class TinkerSettings:
    model: str                     # base model name, e.g. thinkingmachines/Inkling-Small
    model_path: str | None = None  # tinker://... sampler weights; None = base model
    effort: float | None = 0.5     # Inkling thinking effort in [0, 1]
    temperature: float = 1.0
    top_p: float = 1.0
    seed: int = 0
    context_window: int = DEFAULT_CONTEXT_WINDOW


class TinkerBackend:
    """voi_bench backend: complete(messages, tools, system, timeout, max_tokens) -> Reply."""

    def __init__(self, settings: TinkerSettings, sampling_client, *, renderer_factory=make_renderer):
        self.settings = settings
        self.client = sampling_client
        self.renderer_factory = renderer_factory
        self._local = threading.local()

    def renderer(self):
        r = getattr(self._local, "renderer", None)
        if r is None:
            r = self._local.renderer = self.renderer_factory(self.settings.effort)
        return r

    def count_tokens(self, messages, tools, system, *, timeout, mode="estimate"):
        ep = episode_tokens(self.renderer(), system, tools, messages)
        return {"tokens": len(ep.prompt_tokens), "method": "tml_renderers_exact", "exact": True}

    def _seed(self, messages):
        turn = sum(1 for m in messages if m["role"] == "assistant")
        key = f"{self.settings.seed}:{messages[0]['content']}:{turn}".encode()
        return int(hashlib.sha256(key).hexdigest()[:8], 16) & 0x7FFFFFFF

    def complete(self, messages, tools, system, *, timeout, max_tokens=None):
        import tinker
        from tml_renderers.tinker import token_spans_to_tinker_model_input
        renderer = self.renderer()
        ep = episode_tokens(renderer, system, tools, messages)
        max_tokens = int(max_tokens or 16384)
        if len(ep.prompt_tokens) + max_tokens > self.settings.context_window:
            raise ContextWindowError(f"prompt {len(ep.prompt_tokens)} + output {max_tokens} tokens exceed "
                                     f"the {self.settings.context_window}-token window")
        params = tinker.SamplingParams(max_tokens=max_tokens, temperature=self.settings.temperature,
                                       top_p=self.settings.top_p, stop=renderer.stop(), seed=self._seed(messages))
        future = self.client.sample(prompt=token_spans_to_tinker_model_input(ep.spans), num_samples=1,
                                    sampling_params=params)
        seq = future.result(timeout=timeout).sequences[0]
        tokens = [int(t) for t in seq.tokens]
        logprobs = [float(x) if x is not None and math.isfinite(x) else -1e4 for x in (seq.logprobs or [])]
        stop = str(getattr(seq.stop_reason, "value", seq.stop_reason))
        finish = "length" if stop == "length" else "stop"
        provider = {"tinker": {"tokens": tokens, "logprobs": logprobs, "prompt_tokens": len(ep.prompt_tokens),
                               "stop_reason": stop, "model_path": self.settings.model_path}}
        usage = {"prompt_tokens": len(ep.prompt_tokens), "completion_tokens": len(tokens)}
        if finish == "length":
            # Truncated mid-message: the harness ends the episode (output_truncated); keep the tokens.
            return Reply(text="", calls=[], usage=usage, provider_content=provider, finish_reason="length",
                         resolved_model=self.settings.model_path or self.settings.model)
        try:
            text, thinking, calls = parse_sample(ep.parser, tokens)
        except ModelOutputError as exc:
            exc.provider_content = provider
            exc.usage = usage
            raise
        provider["tinker"]["thinking_chars"] = len(thinking)
        provider["tinker"]["thinking"] = thinking
        return Reply(text=text, calls=calls, usage=usage, provider_content=provider, finish_reason=finish,
                     resolved_model=self.settings.model_path or self.settings.model)
