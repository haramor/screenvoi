"""Budgets, provenance, controlled comparisons and experiment orchestration without API calls."""
import copy
import json
from pathlib import Path
import threading
import time
from types import SimpleNamespace as NS

import pytest

from voi_bench.agent import Reply, run_episode
from voi_bench.baselines import run_policy
from voi_bench.evaluate import evaluate, read_logs
from voi_bench.experiment import expand, run_experiment
from voi_bench.generate import golden_tasks
from voi_bench.providers import AnthropicBackend, OpenAIBackend, anthropic_messages, error_info, RateLimiter
from voi_bench.resources import (BudgetExceeded, Ledger, canonical_pressure, cost_usd, effective_framing,
                                load_skills, tools_for, usage_tokens, validate_call)
from voi_bench.run import execute_condition, prepare, run_batch
from voi_bench.schema import Candidate, Task


class Backend:
    def __init__(self, replies, counts=None):
        self.replies = iter(replies)
        self.counts = iter(counts or [100] * 100)
        self.requests = []

    def count_tokens(self, *args, **kwargs):
        return {"tokens": next(self.counts), "method": "test", "exact": True}

    def complete(self, messages, tools, system, **kwargs):
        self.requests.append(copy.deepcopy((messages, tools, system, kwargs)))
        reply = next(self.replies)
        if isinstance(reply, Exception):
            raise reply
        return reply


def choose():
    return Reply(calls=[{"id": "c", "name": "choose", "arguments": {"candidate": "A"}}],
                 usage={"input_tokens": 80, "output_tokens": 20})


def run(backend, **kwargs):
    return run_episode(golden_tasks()[0], backend, agent="test", model="fake", **kwargs)


def pressure_task():
    return Task("p", "test", [Candidate("A", "M1", [1, 3], [.5, .5], obs={"150 mbar": [1, 3], "1 bar": [2, 4]})],
                conditions=["150 mbar", "1 bar"], target_condition="150 mbar", framing="isotherm_table",
                true_values={"A": 3}, true_hypothesis={"A": 1})


def test_context_mode_stops_before_dispatch_includes_output_reserve():
    backend = Backend([Reply(text="calculating")], counts=[100, 900])
    log = run(backend, context_limit=1000, max_tokens=200)
    assert log["status"] == "context_limit" and len(backend.requests) == 1
    assert log["time_limit"] is None
    assert "context limit is 1000" in log["system_prompt"]
    assert "Context limit:" in log["transcript"][-1]["content"]
    assert log["last_context_count"]["tokens"] == 900
    assert {t["name"] for t in backend.requests[0][1]} == {"measure", "choose", "python"}
    with pytest.raises(ValueError, match="OR"):
        run(backend, time_limit=2, context_limit=1000)


def test_initial_context_overflow_no_requests_and_no_silent_truncation():
    backend = Backend([], counts=[900])
    log = run(backend, context_limit=1000, max_tokens=200, instructions="keep me")
    assert log["status"] == "context_limit" and not backend.requests
    assert "keep me" in log["system_prompt"] and len(log["transcript"]) == 1


def test_cumulative_token_budget_accounts_input_repeated_each_turn():
    backend = Backend([Reply(text="working", usage={"input_tokens": 80, "output_tokens": 20})])
    log = run(backend, max_episode_tokens=350, max_tokens=200)
    assert log["status"] == "token_budget" and len(backend.requests) == 1
    assert log["resource_tokens"] == 100
    assert log["token_usage"]["input"] == 80


def test_skills_order_content_hash_and_context_inclusion(tmp_path):
    a, b = tmp_path / "a.md", tmp_path / "b.md"
    a.write_text("GOAL_ALPHA")
    b.write_text("GOAL_BETA")
    skills = load_skills([b, a])
    backend = Backend([choose()])
    log = run(backend, skills=skills)
    system = backend.requests[0][2]
    assert system.index("GOAL_BETA") < system.index("GOAL_ALPHA")
    assert log["skills"][0]["sha256"] == skills[0]["sha256"]
    old = skills[0]["sha256"]
    b.write_text("changed")
    assert load_skills([b])[0]["sha256"] != old


@pytest.mark.parametrize("value", ["150 MBAR", "150mbar", "0.15 bar", "15000 Pa", "15 kPa"])
def test_equivalent_pressures(value):
    assert canonical_pressure(pressure_task(), value) == "150 mbar"


@pytest.mark.parametrize("value", [None, "", "2 bar", "bar", 150, [], {}])
def test_invalid_pressures(value):
    with pytest.raises(ValueError):
        canonical_pressure(pressure_task(), value)


def test_framing_and_strict_tools():
    task = pressure_task()
    assert effective_framing(task) == "isotherm_table"
    with pytest.raises(ValueError, match="incompatible"):
        effective_framing(task, "scientific")
    with pytest.raises(ValueError, match="incompatible"):
        effective_framing(golden_tasks()[0], "isotherm_table")
    tools = tools_for(task)
    assert all(t["input_schema"]["additionalProperties"] is False for t in tools)
    assert tools[0]["input_schema"]["properties"]["candidate"]["enum"] == ["M1"]
    assert tools_for(task, "abstract")[0]["input_schema"]["properties"]["candidate"]["enum"] == ["A"]
    assert validate_call(task, "measure", {"candidate": " m1 ", "condition": "0.15 bar"}) == {
        "candidate": "A", "condition": "150 mbar"}
    for args in ({"candidate": 1}, {"candidate": "A", "condition": None},
                 {"candidate": "A", "condition": "150 mbar", "extra": 1}):
        with pytest.raises(ValueError):
            validate_call(task, "measure", args)


def test_repeated_measurements_budget_exhaustion_and_extra_args():
    task = golden_tasks()[0]
    calls = [{"id": str(i), "name": "measure", "arguments": {"candidate": "A"}} for i in range(2)]
    calls += [{"id": "bad", "name": "choose", "arguments": {"candidate": "A", "extra": 1}},
              {"id": "done", "name": "choose", "arguments": {"candidate": "A"}}]
    log = run(Backend([Reply(calls=calls)]))
    assert log["completed"] and log["invalid_actions"] == 2
    assert [a["type"] for a in log["actions"]] == ["measure", "choose"]


def test_normalized_usage_and_prices_do_not_double_count():
    assert usage_tokens({"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150,
                         "prompt_tokens_details": {"cached_tokens": 20},
                         "completion_tokens_details": {"reasoning_tokens": 30}}) == {
        "input": 100, "output": 50, "cached_input": 20, "cache_write": 0}
    counts = usage_tokens({"input_tokens": 40, "cache_read_input_tokens": 20,
                           "cache_creation_input_tokens": 10, "output_tokens": 30})
    assert counts["input"] == 70
    assert cost_usd(counts, {"input": 1, "output": 4, "cached_input": .1, "cache_write": 2}) == pytest.approx(.000182)
    assert usage_tokens({"input_tokens": 2, "cache_read_input_tokens": None})["input"] == 2


def test_atomic_budget_reservations_and_unknown_usage():
    ledger = Ledger(max_tokens=150)
    results = []
    def reserve():
        try:
            results.append(ledger.reserve(100, 20, None))
        except BudgetExceeded:
            results.append(None)
    threads = [threading.Thread(target=reserve) for _ in range(4)]
    for t in threads: t.start()
    for t in threads: t.join()
    assert sum(r is not None for r in results) == 1
    r = next(r for r in results if r)
    charge = ledger.settle(r, None, None)
    assert charge["tokens"] == 120 and not charge["usage_known"]
    assert ledger.snapshot()["tokens"] == 120


def test_cost_budget_prevents_dispatch():
    backend = Backend([choose()])
    log = run(backend, ledger=Ledger(max_usd=.0001), prices={"input": 10, "output": 20})
    assert log["status"] == "cost_budget" and not backend.requests


def test_transient_retry_preserves_attempts_and_charges_unknown_usage():
    class RateError(Exception):
        status_code = 429
    backend = Backend([RateError("DO_NOT_LOG_SECRET"), choose()])
    log = run(backend, retries=1, retry_backoff=.001, max_tokens=200)
    assert log["completed"] and len(log["attempts"]) == 2
    assert log["attempts"][0]["error"]["category"] == "rate_limit"
    assert log["resource_tokens"] == 400  # unknown 100+200, then known 80+20
    assert "DO_NOT_LOG_SECRET" not in json.dumps(log)
    assert not log["attempts"][0]["charge"]["usage_known"]


def test_refusal_and_truncation_never_execute_partial_calls():
    for reply, status in ((Reply(refusal=True), "refusal"),
                           (Reply(calls=choose().calls, finish_reason="max_tokens"), "output_truncated")):
        log = run(Backend([reply]))
        assert log["status"] == status and not log["actions"]


def test_native_thinking_blocks_preserved_and_settings_validated():
    content = [{"type": "thinking", "thinking": "visible summary", "signature": "signature-token"},
               {"type": "tool_use", "id": "c", "name": "choose", "input": {"candidate": "A"}}]
    messages = [{"role": "assistant", "content": "", "provider_content": content, "tool_calls": []}]
    assert anthropic_messages(messages)[0]["content"] == content
    client = NS()
    backend = AnthropicBackend("test", client=client, max_tokens=4096, thinking="enabled", thinking_budget=1024)
    assert backend.options["thinking"]["budget_tokens"] == 1024
    backend = AnthropicBackend("test", client=client, thinking="adaptive", effort="high")
    assert backend.options["output_config"] == {"effort": "high"}
    with pytest.raises(ValueError):
        AnthropicBackend("test", client=client, max_tokens=2048, thinking="enabled", thinking_budget=3000)
    backend = OpenAIBackend("test", client=client, reasoning_effort="high")
    assert backend.options["reasoning_effort"] == "high"


def test_provider_count_uses_whole_request():
    seen = []
    def count_tokens(**kwargs):
        seen.append(kwargs)
        return NS(input_tokens=123)
    backend = AnthropicBackend("test", client=NS(messages=NS(count_tokens=count_tokens)))
    result = backend.count_tokens([{"role": "user", "content": "task"}], tools_for(golden_tasks()[0]), "goal+skills", timeout=3, mode="provider")
    assert result["tokens"] == 123 and seen[0]["system"] == "goal+skills"
    assert len(seen[0]["tools"]) == 3


def test_strict_coverage_and_paired_group_comparisons():
    tasks = golden_tasks()
    a = [run_policy(t, "oracle") for t in tasks]
    b = [run_policy(t, "no_measure") for t in tasks]
    for log in b: log["agent"] = "other"
    with pytest.raises(ValueError, match="coverage"):
        evaluate(tasks, a + b[:1], n_boot=10)
    report = evaluate(tasks, a + b, n_boot=30, expected_task_ids=[t.task_id for t in tasks])
    assert report["coverage_matched"] and report["coverage_complete"]
    comparison = report["comparisons"][0]
    assert comparison["n_matched_tasks"] == len(tasks)
    assert comparison["norm_regret_a_minus_b"] is not None
    report = evaluate(tasks, a + b[:1], n_boot=10, allow_unmatched=True)
    assert not report["coverage_matched"] and report["comparisons"][0]["n_matched_tasks"] == 1
    with pytest.raises(ValueError, match="coverage"):
        evaluate(tasks, a[:1], n_boot=10, expected_task_ids=[t.task_id for t in tasks])


def test_bounded_concurrent_batch_writes_valid_distinct_logs(tmp_path):
    lock = threading.Lock()
    active, high = 0, 0
    def execute(task):
        nonlocal active, high
        with lock:
            active += 1
            high = max(high, active)
        time.sleep(.02)
        log = run_policy(task, "oracle")
        with lock: active -= 1
        return log
    tasks = golden_tasks()
    path = tmp_path / "parallel.jsonl"
    assert run_batch(tasks, path, {}, execute, max_workers=2) == len(tasks)
    assert high == 2 and len(list(read_logs(path))) == len(tasks)
    assert run_batch(tasks, path, {}, execute, max_workers=2, resume=True) == 0


def config_file(tmp_path):
    config = {"version": 1, "defaults": {"provider": "baseline", "policy": "oracle",
              "tasks": str(Path("data/golden.jsonl").resolve())}, "output_dir": "runs",
              "max_workers": 2, "conditions": [{"name": "oracle", "seeds": [0, 1]},
              {"name": "no-measure", "policy": "no_measure"}]}
    path = tmp_path / "experiment.json"
    path.write_text(json.dumps(config))
    return path, config


def test_matrix_expansion_offline_execution_and_resume(tmp_path):
    path, _ = config_file(tmp_path)
    _, items, out = expand(path)
    assert len(items) == 3
    assert len({i[1]["agent"] for i in items}) == 3
    run_experiment(path)
    assert len(list(read_logs(out / "oracle-seed0.jsonl"))) == 7
    run_experiment(path, resume=True)
    assert len(list(read_logs(out / "oracle-seed0.jsonl"))) == 7
    assert (out / "experiment.manifest.json").exists()


def test_matrix_rejects_different_rosters_and_unknown_settings(tmp_path):
    path, config = config_file(tmp_path)
    config["conditions"][1]["limit"] = 1
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="same task roster"):
        expand(path)
    with pytest.raises(ValueError, match="unknown settings"):
        prepare({"provider": "baseline", "out": "unused", "no_python": True})


def test_matrix_axes_switch_alternative_budget_and_preserve_skills(tmp_path):
    path, config = config_file(tmp_path)
    skill = tmp_path / "skill.md"
    skill.write_text("A skill")
    config["defaults"].update(provider="openai", model="fake", time_limit=120)
    config["conditions"] = [{"name": "pilot", "skills": ["skill.md"], "context_limit": 20000,
                              "matrix": {"prompt_variant": ["zero_shot", "voi_hint"]}, "seeds": [0, 1]}]
    path.write_text(json.dumps(config))
    _, items, out = expand(path)
    assert len(items) == 4
    assert all(i[1]["time_limit"] is None for i in items)
    assert all(i[2]["skills"][0]["content"] == "A skill" for i in items)
    run_experiment(path, dry_run=True)
    assert not out.exists()


def test_empty_declared_condition_is_not_silently_lost():
    tasks = golden_tasks()
    logs = [run_policy(t, "oracle") for t in tasks]
    with pytest.raises(ValueError, match="coverage"):
        evaluate(tasks, logs, n_boot=5, expected_task_ids=[t.task_id for t in tasks],
                 expected_agents=["oracle", "missing"])
    report = evaluate(tasks, logs, n_boot=5, expected_task_ids=[t.task_id for t in tasks],
                      expected_agents=["oracle", "missing"], allow_unmatched=True)
    assert report["coverage"]["missing"]["attempted"] == 0
    assert report["comparisons"][0]["n_matched_tasks"] == 0
    assert report["expected_task_ids"] == sorted(t.task_id for t in tasks)


def test_preserved_anthropic_thinking_with_real_sdk_mock_http():
    sdk = pytest.importorskip("anthropic")
    namespace = sdk.Anthropic.__init__.__globals__
    http = namespace.get("httpx2") or namespace["httpx"]
    requests = []
    def handler(request):
        body = json.loads(request.content)
        requests.append(body)
        if len(requests) == 1:
            content = [{"type": "thinking", "thinking": "summary", "signature": "test-signature"},
                       {"type": "tool_use", "id": "py", "name": "python", "input": {"code": "print(1+1)"}}]
        else:
            assert body["messages"][-2]["content"][0]["signature"] == "test-signature"
            content = [{"type": "tool_use", "id": "c", "name": "choose", "input": {"candidate": "A"}}]
        return http.Response(200, json={"id": "m", "type": "message", "role": "assistant", "model": "test",
                  "content": content, "stop_reason": "tool_use", "stop_sequence": None,
                  "usage": {"input_tokens": 100, "output_tokens": 30}})
    with http.Client(transport=http.MockTransport(handler)) as client:
        sdk_client = sdk.Anthropic(api_key="test-only", http_client=client, max_retries=0)
        backend = AnthropicBackend("test", client=sdk_client, max_tokens=4096, thinking="enabled", thinking_budget=1024)
        log = run(backend, max_tokens=4096)
    assert log["completed"] and len(requests) == 2
    assert requests[0]["thinking"] == {"type": "enabled", "budget_tokens": 1024}
    assert all(r["tool_choice"] == {"type": "auto"} for r in requests)


def test_shared_rate_limiter_respects_request_timeout():
    limiter = RateLimiter(1)
    assert limiter.acquire(1) > 0
    with pytest.raises(TimeoutError):
        limiter.acquire(.01)


def test_config_rejects_tools_off_budget_ambiguity_and_wrong_skills():
    base = {"provider": "baseline", "tasks": "data/golden.jsonl", "out": "unused"}
    for overrides in ({"time_limit": 1, "context_limit": 10000}, {"max_turns": 0},
                      {"system_role": "system"},
                      {"skills": "a.md"}, {"max_tokens": float('inf')}, {"max_workers": True},
                      {"thinking_budget": 1024}, {"no_python": True}):
        with pytest.raises(ValueError):
            prepare({**base, **overrides})


def test_resume_restores_shared_spending_under_output_lock(tmp_path, monkeypatch):
    # Test the execution wrapper without any real provider client.
    import voi_bench.providers as providers
    class Fake(Backend):
        def __init__(self, *args, **kwargs):
            super().__init__([choose()])
    monkeypatch.setattr(providers, "OpenAIBackend", Fake)
    settings = {"provider": "openai", "model": "test", "tasks": "data/golden.jsonl",
                "out": str(tmp_path / "runs.jsonl"), "limit": 1, "max_total_tokens": 10000, "max_tokens": 2048}
    execute_condition(settings)
    row = next(read_logs(settings["out"]))
    assert row["resource_tokens"] == 100
    assert row["ledger_snapshot"]["tokens"] == 100
    assert execute_condition(settings, resume=True) == 0


def test_context_diagnostics_do_not_persist_raw_error_bodies():
    class Error(Exception):
        status_code = 400
        body = {"error": {"message": "prompt is too long: SECRET", "type": "invalid_request_error"}}
    assert error_info(Error())["category"] == "context_overflow"
    log = run(Backend([Error("SECRET")]))
    assert log["status"] == "context_overflow"
    assert "SECRET" not in json.dumps(log)
    reply = choose()
    reply.finish_reason = "model_context_window_exceeded"
    assert run(Backend([reply]))["status"] == "context_overflow"


def test_repeated_measurements_allowed_with_remaining_budget():
    task = golden_tasks()[0]
    task.budget = 2
    reply = Reply(calls=[{"id": str(i), "name": "measure", "arguments": {"candidate": "A"}}
                         for i in range(2)] + choose().calls)
    log = run_episode(task, Backend([reply]), agent="test", model="fake")
    assert log["completed"] and log["invalid_actions"] == 0
    assert [a["type"] for a in log["actions"]] == ["measure", "measure", "choose"]


def test_paired_difference_has_expected_direction_and_group_interval():
    tasks = golden_tasks()
    logs = []
    for agent, policy in (("a", "oracle"), ("b", "no_measure")):
        for task in tasks:
            log = run_policy(task, policy)
            log["agent"] = agent
            logs.append(log)
    comparison = evaluate(tasks, logs, n_boot=30)["comparisons"][0]
    assert comparison["norm_regret_a_minus_b"] == pytest.approx(-1)
    assert comparison["ci95"] == pytest.approx([-1, -1])
