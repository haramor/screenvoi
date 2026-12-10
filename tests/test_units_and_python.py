"""Regression tests for mixed-unit scoring and persistent, isolated scratchpads."""
import copy
import math

import pytest

from voi_bench.agent import Reply, run_episode
from voi_bench.env import MeasurementEnv
from voi_bench.evaluate import evaluate
from voi_bench.generate import golden_tasks
from voi_bench import metrics as M
from voi_bench.python_tool import PythonSession, calculate, tool_spec


def scaled(task):
    task = copy.deepcopy(task)
    factor = M.CO2_MG_PER_MMOL
    task.units = "mg/g"
    for c in task.candidates:
        c.support = [v * factor for v in c.support]
        if c.obs:
            c.obs = {k: [v * factor for v in values] for k, values in c.obs.items()}
    task.true_values = {k: v * factor for k, v in task.true_values.items()}
    if task.noise:
        task.noise["offsets"] = [v * factor for v in task.noise["offsets"]]
    if task.costs:
        task.costs = {k: v * factor for k, v in task.costs.items()}
    task.oracle = None
    return task


def wrong_log(task, *, complete=True, agent="test"):
    env = MeasurementEnv(task, agent=agent)
    env.measure("C" if task.task_id.endswith("b4") else "A")
    if complete:
        env.choose("B")
    return env.log


def test_unit_conversion_preserves_choice_and_all_scored_utilities():
    task = golden_tasks()[0]
    mass = scaled(task)
    native = M.score_log(task, wrong_log(task))
    converted = M.score_log(mass, wrong_log(mass))
    assert native["regret"] == pytest.approx(.4)
    for key in M.UTILITY_FIELDS:
        if key not in native:
            continue
        assert converted[key] == pytest.approx(native[key])
        assert converted["native_utilities"][key] == pytest.approx(native[key] * 44.01)
    assert converted["units"] == "mmol/g" and converted["native_units"] == "mg/g"
    assert converted["first_measure"] == native["first_measure"]
    assert converted["first_measure_optimal"] == native["first_measure_optimal"]
    assert converted["choice_optimal"] == native["choice_optimal"]
    assert converted["voi_captured"] == pytest.approx(native["voi_captured"])
    # Source log remains in original units.
    assert wrong_log(mass)["reward"] == pytest.approx(wrong_log(task)["reward"] * 44.01)


def test_mixed_units_do_not_change_weight_or_bootstrap():
    a, b = golden_tasks()[:2]
    b.group_id = "second-independent-group"
    original = [M.score_log(t, wrong_log(t)) for t in (a, b)]
    mixed = [M.score_log(scaled(a), wrong_log(scaled(a))), original[1]]
    assert M.norm_regret(original) == pytest.approx(.5)
    assert M.norm_regret(mixed) == pytest.approx(M.norm_regret(original))
    assert M.summarize(mixed)[0]["regret"] == pytest.approx(M.summarize(original)[0]["regret"])
    assert M.cluster_bootstrap(mixed, M.norm_regret, n_boot=100) == pytest.approx(
        M.cluster_bootstrap(original, M.norm_regret, n_boot=100))


def test_costs_noise_and_incomplete_penalty_normalize_together():
    task = golden_tasks()[4]  # noisy; add a physical measurement cost
    task.costs = {"*": .1}
    task.oracle = None
    mass = scaled(task)
    logs = []
    for t in (task, mass):
        env = MeasurementEnv(t)
        env.measure("A")
        logs.append(env.log)
    records = [M.score_log(t, log) for t, log in zip((task, mass), logs)]
    assert records[0]["available_voi"] == pytest.approx(records[1]["available_voi"])
    assert math.isnan(records[1]["regret"])
    assert records[0]["failure_regret"] == pytest.approx(records[1]["failure_regret"])
    assert M.norm_regret(records) == pytest.approx(M.norm_regret(records[:1]))
    assert records[1]["units"] == "mmol/g"


def test_paired_comparisons_use_common_units():
    tasks = golden_tasks()[:2]
    logs = [wrong_log(t, agent="a") for t in tasks] + [wrong_log(t, agent="b", complete=False) for t in tasks]
    native = evaluate(tasks, logs, n_boot=50)
    mixed_tasks = [scaled(tasks[0]), tasks[1]]
    mixed_logs = [wrong_log(t, agent="a") for t in mixed_tasks] + [wrong_log(t, agent="b", complete=False) for t in mixed_tasks]
    mixed = evaluate(mixed_tasks, mixed_logs, n_boot=50)
    assert mixed["comparisons"][0]["norm_regret_a_minus_b"] == pytest.approx(
        native["comparisons"][0]["norm_regret_a_minus_b"])
    assert mixed["comparisons"][0]["ci95"] == pytest.approx(native["comparisons"][0]["ci95"])
    assert mixed["scoring"]["utility_units"] == "mmol/g"
    assert mixed["records"][0]["native_units"] == "mg/g"


def test_unsupported_units_fail_explicitly():
    task = golden_tasks()[0]
    task.units = "unknown"
    with pytest.raises(ValueError, match="unsupported scoring units"):
        M.score_log(task, wrong_log(task))


def test_variables_functions_and_imports_persist_within_session():
    with PythonSession() as session:
        assert not session.execute("import math\nx=9\ndef f(y): return math.sqrt(x)+y").error
        result = session.execute("print(f(4))")
        assert result.output == "7.0\n" and not result.error
        assert result.session_generation == 1
        assert result.execution_seconds >= 0 and result.cpu_seconds >= 0
    assert session._process is None
    # Public compatibility helper stays one-shot.
    assert calculate("print(x)")[1]


def test_episode_sessions_are_isolated_even_when_concurrent():
    with PythonSession() as a, PythonSession() as b:
        a.execute("x=1")
        assert b.execute("print(x)").error_type == "NameError"
        b.execute("x=2")
        assert a.execute("print(x)").output == "1\n"
        assert b.execute("print(x)").output == "2\n"


def test_handled_errors_keep_state_but_timeout_resets_it():
    with PythonSession() as session:
        result = session.execute("x=42\n1/0")
        assert result.error_type == "ZeroDivisionError" and not result.state_reset
        assert session.execute("print(x)").output == "42\n"
        result = session.execute("while True: pass", timeout=.1)
        assert result.error_type == "TimeoutError" and result.state_reset
        assert "state was reset" in result.output
        assert session._process is None
        result = session.execute("print(x)")
        assert result.error_type == "NameError" and result.session_generation == 2


def test_validation_failure_preserves_existing_session():
    with PythonSession() as session:
        session.execute("x=5")
        assert session.execute("import os").error
        assert session.execute("print(x)").output == "5\n"
        assert session.execute("'bad'.format(x)").error


def test_worker_crash_is_reported_and_next_call_gets_a_fresh_worker():
    with PythonSession() as session:
        session.execute("x=5")
        session._process.kill()
        session._process.wait()
        result = session.execute("print(x)")
        assert result.error and result.state_reset
        assert "state was reset" in result.output
        result = session.execute("print(3)")
        assert result.output == "3\n" and result.session_generation == 2


def test_output_limit_is_bounded_and_keeps_session_state():
    with PythonSession() as session:
        result = session.execute("x=5\nprint('x'*20000)")
        assert result.error_type == "ValueError" and not result.state_reset
        assert len(result.output) < 18000
        assert session.execute("print(x)").output == "5\n"


def test_optional_numpy_exposes_numerics_without_file_apis():
    pytest.importorskip("numpy")
    with PythonSession() as session:
        result = session.execute("import numpy as np\na=np.array([1,2,3])\nprint(np.mean(a))")
        assert result.output == "2.0\n" and not result.error
        assert session.execute("print(a.sum())").output == "6\n"
        assert session.execute("np.save('x.npy', a)").error
        assert session.execute("a.tofile('x')").error
        assert session.execute("print(a.ctypes)").error
        assert "numpy" in session.libraries
        assert "NumPy" in tool_spec()["description"]


def test_optional_scipy_normal_import_and_frozen_distribution():
    pytest.importorskip("scipy")
    with PythonSession() as session:
        result = session.execute("from scipy.stats import norm\nprint(norm.cdf(0))")
        assert result.output == "0.5\n" and not result.error
        assert session.execute("d=norm(loc=2,scale=3)\nprint(d.cdf(2))").output == "0.5\n"
        assert session.execute("import scipy.stats as stats\nprint(stats.norm.cdf(0))").output == "0.5\n"
        assert session.execute("from scipy import stats\nprint(stats.norm.cdf(0))").output == "0.5\n"


class Backend:
    def __init__(self):
        self.turn = 0
    def complete(self, *args, **kwargs):
        self.turn += 1
        if self.turn == 1:
            return Reply(calls=[{"id": "p1", "name": "python", "arguments": {"code": "x=40"}}])
        if self.turn == 2:
            return Reply(calls=[{"id": "p2", "name": "python", "arguments": {"code": "print(x+2)"}}])
        return Reply(calls=[{"id": "done", "name": "choose", "arguments": {"candidate": "B"}}])


def test_agent_persists_state_and_reports_tool_timings_and_errors():
    task = golden_tasks()[0]
    log = run_episode(task, Backend(), agent="test", model="fake")
    assert log["completed"] and log["python_mode"] == "persistent"
    results = [m for m in log["transcript"] if m["role"] == "tool"]
    assert "42" in results[1]["content"] and not results[1]["is_error"]
    assert len(log["python_calls"]) == 2
    assert all(c["elapsed_seconds"] >= c["execution_seconds"] >= 0 for c in log["python_calls"])
    report = evaluate([task], [log], n_boot=5)
    assert report["overall"][0]["python"]["calls"] == 2
    assert report["overall"][0]["python"]["instrumented_episodes"] == 1
    assert report["conditions"]["test"]["python_mode"] == "persistent"


def test_agent_cleans_up_worker_on_api_failure(monkeypatch):
    import voi_bench.agent as agent_module
    sessions = []
    class RecordingSession(PythonSession):
        def __init__(self):
            super().__init__()
            sessions.append(self)
    class Failed(Backend):
        def complete(self, *args, **kwargs):
            if self.turn == 1:
                raise RuntimeError("failure")
            return super().complete(*args, **kwargs)
    monkeypatch.setattr(agent_module, "PythonSession", RecordingSession)
    log = run_episode(golden_tasks()[0], Failed(), agent="test", model="fake")
    assert log["status"] == "api_error"
    assert len(log["python_calls"]) == 1
    assert sessions[0]._process is None and sessions[0]._closed


def test_numpy_array_methods_work_and_internals_stay_hidden():
    pytest.importorskip("numpy")
    with PythonSession() as session:
        result = session.execute("import numpy as np\na=np.array([1.0,2.0,4.0])\nprint(a.mean(), a.sum(), a.max(), round(a.std(), 3))")
        assert result.output == "2.3333333333333335 7.0 4.0 1.247\n" and not result.error
        for code in ("import numpy.ctypeslib", "from numpy import _core", "import numpy._core._methods",
                     "__import__('numpy._core._methods')"):
            assert session.execute(code).error, code


def test_numpy_elementwise_max_and_index_helpers():
    pytest.importorskip("numpy")
    with PythonSession() as session:
        result = session.execute("import numpy as np\na=np.array([1.0,5.0,3.0])\n"
                                 "print(np.maximum(a, 2.0).sum(), np.argmax(a), np.argmin(a), np.unique([2,1,2]).tolist())")
        assert result.output == "10.0 1 0 [1, 2]\n" and not result.error
