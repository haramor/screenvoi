"""Offline integration tests; no credentials or live requests."""
import copy
import json
import time
from types import SimpleNamespace as NS

import pytest

from voi_bench.agent import Reply, run_episode
from voi_bench.baselines import run_policy
from voi_bench.evaluate import evaluate, read_logs
from voi_bench.generate import golden_tasks
from voi_bench.providers import AnthropicBackend, OpenAIBackend, anthropic_messages, openai_messages
from voi_bench.python_tool import calculate
from voi_bench.run import fingerprint, run_batch, select_tasks
from voi_bench.schema import Candidate, Task


class Scripted:
    def __init__(self, replies):
        self.replies = iter(replies)
        self.requests = []

    def complete(self, messages, tools, system, *, timeout, max_tokens=None):
        self.requests.append(copy.deepcopy((messages, tools, system, timeout)))
        reply = next(self.replies)
        if isinstance(reply, Exception):
            raise reply
        return reply


def call(name, **args):
    return {"id": f"call-{name}", "name": name, "arguments": args}


def episode(backend, task=None, **kwargs):
    return run_episode(task or golden_tasks()[0], backend, agent="test", model="fake", **kwargs)


def test_python_measure_choose_and_no_hidden_state():
    task = golden_tasks()[0]
    task.meta["secret"] = "HIDDEN_SENTINEL"
    backend = Scripted([
        Reply(calls=[call("python", code="import math\nprint(math.sqrt(16))")], usage={"input_tokens": 12}),
        Reply(calls=[call("measure", candidate="A")]),
        Reply(calls=[call("choose", candidate="B")], usage={"input_tokens": 8}),
    ])
    log = episode(backend, task, instructions="Maximize expected uptake.", time_limit=30)
    assert log["completed"] and log["status"] == "completed"
    assert [a["type"] for a in log["actions"]] == ["measure", "choose"]
    assert log["usage"]["input_tokens"] == 20
    assert "4.0" in backend.requests[1][0][-1]["content"]
    assert "Time remaining:" in backend.requests[1][0][-1]["content"]
    assert "30 seconds" in log["system_prompt"]
    assert "Maximize expected uptake." in log["system_prompt"]
    assert "HIDDEN_SENTINEL" not in json.dumps(backend.requests)
    assert "true value" not in log["transcript"][-1]["content"]


def test_invalid_actions_and_batched_calls():
    backend = Scripted([Reply(calls=[call("python", code=None),
        call("measure", candidate="bad"), call("choose", candidate="A"),
        call("measure", candidate="A")])])
    log = episode(backend)
    assert log["completed"] and log["invalid_actions"] == 2
    assert len(log["actions"]) == 1
    assert len([m for m in log["transcript"] if m["role"] == "tool"]) == 4


def test_truncation_and_api_failure_keep_partial_logs():
    log = episode(Scripted([Reply(text="I recommend A.", finish_reason="length")]))
    assert log["status"] == "output_truncated" and not log["completed"]
    log = episode(Scripted([Reply(calls=[call("measure", candidate="A")]),
                            RuntimeError("SECRET_API_KEY")]))
    assert log["status"] == "api_error" and len(log["actions"]) == 1
    assert "SECRET_API_KEY" not in json.dumps(log)


def test_time_limit_discards_late_calls():
    class Slow:
        def complete(self, *args, **kwargs):
            time.sleep(.2)
            return Reply(calls=[call("choose", candidate="A")])
    start = time.monotonic()
    log = episode(Slow(), time_limit=.03)
    assert time.monotonic() - start < .15
    assert log["status"] == "time_limit" and not log["actions"]


def test_python_timeout_does_not_use_measurement_budget():
    backend = Scripted([Reply(calls=[call("python", code="while True: pass")]),
                        Reply(calls=[call("measure", candidate="A"), call("choose", candidate="A")])])
    log = episode(backend, python_timeout=.05)
    assert log["completed"] and len(log["actions"]) == 2
    assert "time limit" in backend.requests[1][0][-1]["content"]


def test_pressure_required_and_recoverable():
    task = Task("pressure", "test", [Candidate("A", "M1", [1, 3], [.5, .5],
                obs={"150 mbar": [1, 3]})], conditions=["150 mbar"],
                target_condition="150 mbar", framing="isotherm_table", true_values={"A": 3}, true_hypothesis={"A": 1})
    backend = Scripted([Reply(calls=[call("measure", candidate="A")]),
                        Reply(calls=[call("measure", candidate="A", condition="150 mbar")]),
                        Reply(calls=[call("choose", candidate="A")])])
    log = episode(backend, task)
    assert log["completed"] and log["invalid_actions"] == 1
    assert log["actions"][0]["condition"] == "150 mbar"


def test_computational_python_limits_and_isolation():
    assert calculate("from fractions import Fraction\nprint(Fraction(1, 3) + Fraction(2, 3))") == ("1\n", False)
    for code in ("import os", "open('/tmp/secret')", "print((1).__class__)",
                 "import math as _private", "from random import _os"):
        assert calculate(code)[1]
    assert calculate("import fractions\nprint(fractions.sys.modules['os'].environ)")[1]
    assert calculate("from statistics import sys\nprint(sys.modules['os'].environ)")[1]
    assert calculate("import statistics\nprint('{0.__globals__}'.format(statistics.mean))")[1]
    assert calculate("for _ in range(3):\n    pass\na, _ = 1, 2\nprint(a)") == ("1\n", False)
    assert "'_x'" in calculate("_x = 1")[0]
    assert calculate("x = 3")[1] is False
    assert calculate("print(x)")[1]
    output, error = calculate("print('a' * 20000)")
    assert error and len(output) < 18000


def test_anthropic_adapter_tool_result_grouping_and_request():
    class Usage:
        def model_dump(self):
            return {"input_tokens": 5, "output_tokens": 2}
    requests = []
    def create(**kwargs):
        requests.append(kwargs)
        return NS(id="resp", usage=Usage(), content=[NS(type="text", text="calculate"),
            NS(type="tool_use", id="one", name="choose", input={"candidate": "A"})])
    backend = AnthropicBackend("test", client=NS(messages=NS(create=create)))
    reply = backend.complete([{"role": "user", "content": "prompt"}], [], "goal", timeout=7)
    assert reply.calls[0]["arguments"] == {"candidate": "A"}
    assert requests[0]["timeout"] == 7 and requests[0]["system"] == "goal"
    messages = [{"role": "assistant", "content": "", "tool_calls": [
        {"id": "1", "name": "measure", "arguments": {"candidate": "A"}},
        {"id": "2", "name": "choose", "arguments": {"candidate": "B"}}]},
        {"role": "tool", "tool_call_id": "1", "content": "3", "is_error": False},
        {"role": "tool", "tool_call_id": "2", "content": "done", "is_error": False}]
    converted = anthropic_messages(messages)
    assert len(converted) == 2 and len(converted[-1]["content"]) == 2
    assert converted[-1]["content"][1]["tool_use_id"] == "2"


def test_openai_adapter_malformed_json_and_schema():
    requests = []
    def create(**kwargs):
        requests.append(kwargs)
        return NS(id="resp", usage=None, choices=[NS(message=NS(content=None, tool_calls=[
            NS(id="c", function=NS(name="choose", arguments="not json"))]))])
    backend = OpenAIBackend("test", client=NS(chat=NS(completions=NS(create=create))))
    from voi_bench.env import tool_specs
    tools = tool_specs(golden_tasks()[0])
    reply = backend.complete([{"role": "user", "content": "prompt"}], tools, "goal", timeout=7)
    assert reply.calls[0]["arguments"] == "not json"
    request = requests[0]
    assert request["tools"][0]["function"]["parameters"] == tools[0]["input_schema"]
    assert request["messages"][0] == {"role": "developer", "content": "goal"}
    messages = [{"role": "assistant", "content": "", "tool_calls": [call("choose", candidate="A")]},
                {"role": "tool", "tool_call_id": "call-choose", "content": "done", "is_error": False}]
    converted = openai_messages(messages, "goal")
    assert json.loads(converted[1]["tool_calls"][0]["function"]["arguments"]) == {"candidate": "A"}
    assert converted[2]["tool_call_id"] == "call-choose"


def test_resumption_and_manifest_guards(tmp_path):
    tasks = golden_tasks()[:2]
    path = tmp_path / "runs.jsonl"
    config = {"dataset": fingerprint(tasks)}
    calls = []
    def execute(t):
        calls.append(t.task_id)
        return run_policy(t, "oracle")
    assert run_batch(tasks, path, config, execute) == 2
    assert run_batch(tasks, path, config, execute, resume=True) == 0
    assert len(calls) == 2
    with pytest.raises(ValueError, match="already contains"):
        run_batch(tasks, path, config, execute)
    with pytest.raises(ValueError, match="changed"):
        run_batch(tasks, path, {"other": 1}, execute, resume=True)
    # A partial final record (hard kill mid-write) is dropped and its task rerun, not a dead end.
    complete = path.read_text()
    path.write_text(complete + '{"task_id":')
    assert run_batch(tasks, path, config, execute, resume=True) == 0
    assert path.read_text() == complete


def test_resume_without_final_newline(tmp_path):
    tasks = golden_tasks()[:2]
    path = tmp_path / "runs.jsonl"
    def interrupted(t):
        if t == tasks[1]:
            raise KeyboardInterrupt()
        return run_policy(t, "oracle")
    with pytest.raises(KeyboardInterrupt):
        run_batch(tasks, path, {}, interrupted)
    path.write_text(path.read_text().rstrip())
    assert run_batch(tasks, path, {}, lambda t: run_policy(t, "oracle"), resume=True) == 1
    assert len(list(read_logs(path))) == 2


def test_evaluation_golden_and_failures():
    tasks = golden_tasks()
    logs = [run_policy(t, "oracle") for t in tasks]
    report = evaluate(tasks, logs, n_boot=30)
    assert report["overall"][0]["norm_regret"] == pytest.approx(0)
    assert report["overall"][0]["tasks_missing"] == 0
    assert report["overall"][0]["norm_regret_ci95"] == [0, 0]
    json.dumps(report, allow_nan=False)
    logs[0]["actions"] = []
    report = evaluate(tasks, logs, n_boot=30)
    assert report["records"][0]["regret"] is None
    assert report["overall"][0]["completed"] < 1
    with pytest.raises(ValueError, match="duplicate"):
        evaluate(tasks, logs + logs, n_boot=2)
    with pytest.raises(ValueError, match="unknown task"):
        evaluate(tasks, [{"task_id": "missing"}], n_boot=2)


def test_selection_preserves_groups():
    tasks = golden_tasks()
    tasks[0].group_id = tasks[1].group_id = "pair"
    chosen = select_tasks(tasks, limit_groups=1)
    assert [t.task_id for t in chosen] == [t.task_id for t in tasks[:2]]


def test_invariance_requires_all_members_and_counts_failed_member():
    tasks = []
    for i in range(3):
        t = copy.deepcopy(golden_tasks()[0])
        t.task_id = f"inv-{i}"
        t.family = "invariance"
        t.group_id = "inv"
        t.meta["transform"] = f"variant-{i}"
        tasks.append(t)
    logs = [run_policy(t, "oracle") for t in tasks]
    report = evaluate(tasks, logs[:1], n_boot=5)
    assert report["analyses"][0]["invariance"]["complete_groups"] == 0
    logs[1]["actions"] = []
    report = evaluate(tasks, logs, n_boot=5)
    assert report["analyses"][0]["invariance"] == {"complete_groups": 1, "consistency": 0}


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
def test_real_sdk_serialization_with_mock_http(provider):
    sdk = pytest.importorskip(provider)
    # Match the HTTP dependency used by the installed SDK, across SDK versions.
    cls = sdk.OpenAI if provider == "openai" else sdk.Anthropic
    namespace = cls.__init__.__globals__
    http_module = namespace.get("httpx2") or namespace["httpx"]
    requests = []
    def handler(request):
        data = json.loads(request.content)
        requests.append(data)
        if provider == "openai":
            payload = {"id": "chat-test", "object": "chat.completion", "created": 0, "model": "test",
                       "choices": [{"index": 0, "finish_reason": "tool_calls", "message": {
                           "role": "assistant", "content": None, "tool_calls": [{"id": "c", "type": "function",
                               "function": {"name": "choose", "arguments": '{"candidate":"A"}'}}]}}],
                       "usage": {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13}}
        else:
            payload = {"id": "msg-test", "type": "message", "role": "assistant", "model": "test",
                       "content": [{"type": "tool_use", "id": "c", "name": "choose", "input": {"candidate": "A"}}],
                       "stop_reason": "tool_use", "stop_sequence": None,
                       "usage": {"input_tokens": 10, "output_tokens": 3}}
        return http_module.Response(200, json=payload)
    with http_module.Client(transport=http_module.MockTransport(handler)) as http:
        if provider == "openai":
            client = sdk.OpenAI(api_key="test-only", http_client=http, max_retries=0)
            backend = OpenAIBackend("test", client=client)
        else:
            client = sdk.Anthropic(api_key="test-only", http_client=http, max_retries=0)
            backend = AnthropicBackend("test", client=client)
        log = episode(backend)
    assert log["completed"] and len(requests) == 1
    assert len(requests[0]["tools"]) == 3  # measurement, choice, calculation
