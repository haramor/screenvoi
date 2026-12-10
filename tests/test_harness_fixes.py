"""Regression tests for the harness review fixes (no network, no paid calls)."""
import json
import math

from voi_bench.agent import Reply, run_episode
from voi_bench.metrics import norm_regret, score_log
from voi_bench.python_tool import calculate
from voi_bench.run import execute_condition, read_logs
from voi_bench.schema import load_tasks


class TextOnly:
    """A model that never calls a tool."""
    def __init__(self):
        self.calls = 0

    def complete(self, messages, tools, system, *, timeout, max_tokens=None):
        self.calls += 1
        return Reply(text="Let me think.", usage={"input_tokens": 10, "output_tokens": 5}, finish_reason="stop")


def golden(task_id=None):
    tasks = load_tasks("data/golden.jsonl")
    return next(t for t in tasks if t.task_id == task_id) if task_id else tasks[0]


def test_python_frame_attributes_are_blocked():
    escape = "def g():\n    yield me.gi_frame.f_back\nme = g()\nprint(next(me))\n"
    out, error = calculate(escape)
    assert error and "frame or code attributes" in out
    for attr in ("gi_code", "f_globals", "tb_frame", "co_consts", "cr_frame", "ag_frame"):
        assert calculate(f"x = 1\nprint(x.{attr})")[1]


def test_python_parser_exhaustion_is_an_error_not_a_crash():
    out, error = calculate("-" * 49000 + "1")
    assert error and "nested" in out


def test_turn_cap_stops_a_model_that_never_acts():
    backend = TextOnly()
    log = run_episode(golden(), backend, agent="t", model="t", time_limit=60, max_turns=5)
    assert log["status"] == "turn_limit" and backend.calls == 5
    assert "at most 5 replies" in log["system_prompt"]


def test_failed_episode_never_scores_better_than_completing():
    for task in load_tasks("data/golden.jsonl"):
        failed = score_log(task, {"actions": []})
        assert math.isnan(failed["regret"])
        completions = [score_log(task, {"actions": [{"type": "choose", "candidate": c.id}]})["regret"]
                       for c in task.candidates]
        assert failed["failure_regret"] >= max(completions) - 1e-12
        if failed["available_voi"] <= 1e-12 and max(completions) > 1e-12:
            # stopping is optimal here: a failure used to count as a perfect score
            assert norm_regret([failed]) is None or failed["failure_regret"] > 0


def test_resume_accepts_more_workers(tmp_path, monkeypatch):
    import voi_bench.providers as providers

    class Choose:
        def __init__(self, *args, **kwargs):
            pass

        def complete(self, messages, tools, system, *, timeout, max_tokens=None):
            name = tools[0]["input_schema"]["properties"]["candidate"]["enum"][0]
            return Reply(calls=[{"id": "c1", "name": "choose", "arguments": {"candidate": name}}],
                         usage={"input_tokens": 1, "output_tokens": 1}, finish_reason="tool_calls")

    monkeypatch.setattr(providers, "OpenAIBackend", Choose)
    settings = {"provider": "openai", "model": "test", "tasks": "data/golden.jsonl",
                "out": str(tmp_path / "runs.jsonl"), "limit": 2, "max_workers": 1}
    assert execute_condition(settings) == 2
    agent = next(read_logs(settings["out"]))["agent"]
    settings_more = {**settings, "max_workers": 4, "limit": 3}
    # a different task selection is still refused; only dispatch settings may change
    try:
        execute_condition(settings_more, resume=True)
        raise AssertionError("changed selection should be refused")
    except ValueError:
        pass
    assert execute_condition({**settings, "max_workers": 4}, resume=True) == 0
    assert {r["agent"] for r in read_logs(settings["out"])} == {agent}


def test_system_role_option_for_open_model_servers():
    from voi_bench.providers import OpenAIBackend
    backend = OpenAIBackend("m", client=object(), system_role="system")
    payload = backend.payload([{"role": "user", "content": "hi"}], [], "instructions")
    assert payload["messages"][0] == {"role": "system", "content": "instructions"}
    assert json.dumps(payload)  # serializable
