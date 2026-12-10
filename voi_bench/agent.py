"""Shared tool-calling episodes bounded by a selected time or context budget."""
from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass, field

from .env import MeasurementEnv
from .python_tool import PythonSession
from .resources import (BudgetExceeded, Ledger, conservative_count, effective_framing,
                        positive, skills_text, tools_for, usage_tokens, validate_call)

PROMPTS = {
    "zero_shot": "Solve the task using the supplied tools. End by calling choose.",
    "reasoning": "Work through the decision carefully before acting. End by calling choose.",
    "voi_hint": "Before measuring, consider whether its result could change your final choice, "
                "and whether the expected improvement justifies its cost. You may choose immediately. "
                "End by calling choose.",
}
_RENDER_LOCK = threading.Lock()  # The existing renderer temporarily uses a module-global probability format.


@dataclass
class Reply:
    text: str = ""
    calls: list[dict] = field(default_factory=list)
    usage: dict = field(default_factory=dict)
    response_id: str | None = None
    provider_content: list | None = None
    resolved_model: str | None = None
    finish_reason: str | None = None
    refusal: bool = False


def system_prompt(prompt_variant, instructions="", time_limit=None, context_limit=None,
                  *, skills=(), max_episode_tokens=None, max_tokens=16384, max_turns=None):
    text = PROMPTS[prompt_variant] + ("\n\n" + instructions if instructions else "")
    if skills:
        text += "\n\nExplicitly supplied skills (loaded in order):\n" + skills_text(skills)
    if time_limit is not None:
        text += f"\n\nYou have {time_limit:g} seconds for this episode, including model calls and calculations."
    else:
        text += (f"\n\nYour context limit is {context_limit} tokens, including instructions, skills, tools "
                 f"and conversation. Each request reserves {max_tokens} tokens for output. "
                 "The episode stops before a request would exceed the context limit. Counts may be conservative estimates.")
    if max_episode_tokens is not None:
        text += f" Your cumulative input-plus-output token budget is {max_episode_tokens}."
    if max_turns is not None:
        text += f" You have at most {max_turns} replies in this episode."
    return text + (" Call choose before your budget runs out. measure, choose and python are always available. "
                   "Python is a scratchpad: print results. Variables persist within this episode and reset between episodes. Python uses no measurement budget; a timeout or worker crash resets its state explicitly.")


def bounded(function, timeout):
    """Bound local wait; late replies cannot execute tools. Remote cancellation is best effort."""
    results = queue.Queue(maxsize=1)
    def request():
        try:
            results.put((function(), None))
        except Exception as exc:
            results.put((None, exc))
    threading.Thread(target=request, daemon=True).start()
    try:
        reply, error = results.get(timeout=timeout)
    except queue.Empty:
        raise TimeoutError("request deadline exceeded") from None
    if error is not None:
        raise error
    return reply


def run_episode(task, backend, *, agent, model, prompt_variant="zero_shot", framing=None,
                seed=0, instructions="", skills=(), time_limit=None, context_limit=None,
                model_context_window=None, max_episode_tokens=None, max_tokens=16384, max_turns=None,
                request_timeout=120, python_timeout=10, token_counter="estimate",
                retries=0, retry_backoff=1, ledger=None, prices=None, run_id=None):
    from .providers import error_info
    if prompt_variant not in PROMPTS:
        raise ValueError(f"unknown prompt variant: {prompt_variant}")
    if time_limit is not None and context_limit is not None:
        raise ValueError("choose time_limit OR context_limit")
    if time_limit is None and context_limit is None:
        time_limit = 120
    for key, value in {"time_limit": time_limit, "context_limit": context_limit,
                       "model_context_window": model_context_window, "max_episode_tokens": max_episode_tokens,
                       "max_tokens": max_tokens, "request_timeout": request_timeout,
                       "python_timeout": python_timeout, "retry_backoff": retry_backoff,
                       "max_turns": max_turns}.items():
        positive(value, key)
    if isinstance(retries, bool) or not isinstance(retries, int) or retries < 0:
        raise ValueError("retries must be a nonnegative integer")
    if token_counter not in {"estimate", "provider"}:
        raise ValueError("token_counter must be estimate or provider")
    effective = effective_framing(task, framing)
    with _RENDER_LOCK:
        env = MeasurementEnv(task, framing=effective, agent=agent, seed=seed)
        prompt = env.reset()
    system = system_prompt(prompt_variant, instructions, time_limit, context_limit, skills=skills,
                           max_episode_tokens=max_episode_tokens, max_tokens=max_tokens, max_turns=max_turns)
    tools = tools_for(task, effective)
    messages = [{"role": "user", "content": prompt}]
    log = env.log
    scratchpad = PythonSession()
    log.update(model=model, prompt_variant=prompt_variant, seed=seed, run_id=run_id, usage={},
               token_usage={"input": 0, "output": 0, "cached_input": 0, "cache_write": 0},
               transcript=messages, system_prompt=system, skills=list(skills),
               time_limit=time_limit, context_limit=context_limit, max_episode_tokens=max_episode_tokens,
               max_turns=max_turns,
               requested_framing=framing, framing=effective, framing_override=framing is not None,
               tools_enabled=True, python_enabled=True, python_mode="persistent",
               python_libraries=scratchpad.libraries, python_calls=[], status="running", completed=False,
               attempts=[], errors=[], turns=0, resource_tokens=0, estimated_cost_usd=0,
               prices=prices, model_context_window=model_context_window)
    started = time.monotonic()
    deadline = started + time_limit if time_limit is not None else float("inf")
    ledger = ledger or Ledger()
    window = min(v for v in (context_limit, model_context_window) if v is not None) if any(
        v is not None for v in (context_limit, model_context_window)) else None

    def remaining():
        return min(request_timeout, deadline - time.monotonic())

    def notice():
        if time_limit is not None:
            result = f"Time remaining: {max(0, deadline - time.monotonic()):.1f} seconds."
        else:
            estimate = conservative_count({"system": system, "messages": messages, "tools": tools})["tokens"]
            result = (f"Context limit: {context_limit} tokens. Conservative context headroom before output reserve: "
                      f"{max(0, context_limit - estimate)} tokens. Output reserve: {max_tokens}.")
        if max_episode_tokens is not None:
            result += f" Cumulative token budget remaining: {max(0, max_episode_tokens - log['resource_tokens'])}."
        return result

    try:
        while not env.done:
            if remaining() <= 0:
                log["status"] = "time_limit"
                break
            if max_turns is not None and log["turns"] >= max_turns:
                log["status"] = "turn_limit"
                break
            reply = None
            for attempt_number in range(retries + 1):
                reservation = None
                attempt = {"turn": log["turns"] + 1, "attempt": attempt_number + 1}
                try:
                    timeout = remaining()
                    if timeout <= 0:
                        log["status"] = "time_limit"
                        break
                    if hasattr(backend, "count_tokens"):
                        count = bounded(lambda: backend.count_tokens(messages, tools, system,
                                        timeout=timeout, mode=token_counter), timeout)
                    else:
                        count = conservative_count({"system": system, "messages": messages, "tools": tools})
                    attempt["context_count"] = count
                    log["last_context_count"] = count
                    if window is not None and count["tokens"] + max_tokens > window:
                        log["status"] = "context_limit"
                        break
                    if max_episode_tokens is not None and log["resource_tokens"] + count["tokens"] + max_tokens > max_episode_tokens:
                        log["status"] = "token_budget"
                        break
                    reservation = ledger.reserve(count["tokens"], max_tokens, prices)
                    attempt["reserved"] = {"tokens": reservation.tokens, "estimated_usd": reservation.usd}
                    log["attempts"].append(attempt)
                    timeout = remaining()
                    if timeout <= 0:
                        # No generation request was dispatched; release the reservation.
                        charge = ledger.settle(reservation, {"input_tokens": 0, "output_tokens": 0}, prices)
                        attempt["charge"] = charge
                        log["status"] = "time_limit"
                        break
                    reply = bounded(lambda: backend.complete(messages, tools, system, timeout=timeout,
                                                              max_tokens=max_tokens), timeout)
                    charge = ledger.settle(reservation, reply.usage, prices)
                    attempt.update(charge=charge, response_id=reply.response_id,
                                   finish_reason=reply.finish_reason, resolved_model=reply.resolved_model)
                    log["resource_tokens"] += charge["tokens"]
                    log["estimated_cost_usd"] += charge["estimated_usd"]
                    break
                except BudgetExceeded as exc:
                    log["status"] = str(exc)
                    break
                except Exception as exc:
                    error = error_info(exc)
                    attempt["error"] = error
                    if attempt not in log["attempts"]:
                        log["attempts"].append(attempt)
                    if reservation is not None:
                        # A timed-out/failed request may still have been billed. Keep its full reservation.
                        charge = ledger.settle(reservation, None, prices)
                        attempt["charge"] = charge
                        log["resource_tokens"] += charge["tokens"]
                        log["estimated_cost_usd"] += charge["estimated_usd"]
                    log["errors"].append(error)
                    if remaining() <= 0:
                        log["status"] = "time_limit"
                        break
                    if not error["retryable"] or attempt_number == retries:
                        log.update(status="context_overflow" if error["category"] == "context_overflow" else "api_error",
                                   error_type=error["type"], error_category=error["category"])
                        break
                    wait = max(error.get("retry_after", 0), min(60, retry_backoff * 2**attempt_number))
                    if wait >= remaining():
                        log["status"] = "time_limit" if time_limit is not None else "api_error"
                        log.update(error_type=error["type"], error_category=error["category"])
                        break
                    time.sleep(wait)
            if reply is None:
                break
            log["turns"] += 1
            for key, value in reply.usage.items():
                if isinstance(value, (int, float)):
                    log["usage"][key] = log["usage"].get(key, 0) + value
            for key, value in usage_tokens(reply.usage).items():
                log["token_usage"][key] += value
            messages.append({"role": "assistant", "content": reply.text, "tool_calls": reply.calls,
                             "response_id": reply.response_id, "usage": reply.usage,
                             "provider_content": reply.provider_content, "resolved_model": reply.resolved_model,
                             "finish_reason": reply.finish_reason, "refusal": reply.refusal})
            if remaining() <= 0:
                log["status"] = "time_limit"
                break
            if reply.refusal or reply.finish_reason in {"content_filter", "refusal"}:
                log["status"] = "refusal"
                break
            if reply.finish_reason in {"length", "max_tokens"}:
                log["status"] = "output_truncated"
                break
            if reply.finish_reason == "model_context_window_exceeded":
                log["status"] = "context_overflow"
                break
            for call in reply.calls:
                if remaining() <= 0:
                    log["status"] = "time_limit"
                    break
                error = False
                if env.done:
                    result, error = "The episode is over.", True
                else:
                    try:
                        args = validate_call(task, call.get("name"), call.get("arguments"))
                    except ValueError as exc:
                        log["invalid_actions"] += 1
                        result, error = str(exc), True
                        log["errors"].append({"category": "tool_validation", "tool": call.get("name")})
                    else:
                        if call["name"] == "python":
                            calculation = scratchpad.execute(args["code"], timeout=min(python_timeout, remaining()))
                            result, error = calculation.output, calculation.error
                            log["python_calls"].append({
                                "call_id": call["id"], "turn": log["turns"],
                                "elapsed_seconds": calculation.elapsed_seconds,
                                "execution_seconds": calculation.execution_seconds,
                                "cpu_seconds": calculation.cpu_seconds, "error": error,
                                "error_type": calculation.error_type, "state_reset": calculation.state_reset,
                                "session_generation": calculation.session_generation})
                            if error:
                                log["errors"].append({"category": "python_error", "tool": "python"})
                        else:
                            result, _, info = env.step({"type": call["name"], **args})
                            error = "error" in info
                            if error:
                                log["errors"].append({"category": "environment_error", "code": info["error"]})
                            if env.done:
                                result = "Recommendation recorded. The episode is over."
                messages.append({"role": "tool", "tool_call_id": call["id"], "content": result,
                                 "is_error": error})
                messages[-1]["content"] += "\n" + notice()
            if env.done:
                log.update(status="completed", completed=True)
                break
            if not reply.calls:
                messages.append({"role": "user", "content": "Use the available tools. End with choose. " + notice()})
    finally:
        scratchpad.close()
    if log["status"] == "running":
        log["status"] = "time_limit" if remaining() <= 0 else "api_error"
    log["elapsed_seconds"] = time.monotonic() - started
    log["ledger_snapshot"] = ledger.snapshot()
    return log
