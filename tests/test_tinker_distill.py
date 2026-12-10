"""Offline tests for the Tinker distillation pilot: loss masking and the content-disjointness check.
No network or credentials; the masking tests need tml-renderers (skipped otherwise)."""
import copy
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "distill"))

from voi_bench.agent import system_prompt  # noqa: E402
from voi_bench.generate import golden_tasks  # noqa: E402
from voi_bench.resources import tools_for  # noqa: E402


# ---------------------------------------------------------------- masking
def _model_tokens(tk, thinking, tool, args_json):
    sp = tk.encode_special
    return ([sp("message_model"), sp("content_thinking")] + tk.encode_ordinary(thinking) + [sp("end_message")] +
            [sp("message_model")] + tk.encode_ordinary(tool) + [sp("content_invoke_tool_json")] +
            tk.encode_ordinary(args_json) + [sp("end_message"), sp("content_model_end_sampling")])


@pytest.fixture
def episode():
    pytest.importorskip("tml_renderers")
    from voi_bench.backends.tinker_backend import make_renderer
    r = make_renderer(0.5)
    tk = r.tokenizer
    task = golden_tasks()[0]
    name = task.candidates[0].name
    tools = tools_for(task, task.framing)
    t1 = _model_tokens(tk, "Compute the EVs first.", "python", '{"name":"python","args":{"code":"print(1+1)"}}')
    t2 = _model_tokens(tk, "Now measure.", "measure", '{"name":"measure","args":{"candidate":"%s"}}' % name)
    t3 = _model_tokens(tk, "Choose.", "choose", '{"name":"choose","args":{"candidate":"%s"}}' % name)
    def asst(toks, call):
        return {"role": "assistant", "content": "", "tool_calls": [call],
                "provider_content": {"tinker": {"tokens": toks, "logprobs": [-0.5] * len(toks)}}}
    transcript = [
        {"role": "user", "content": "TASK PROMPT: pick the best material."},
        asst(t1, {"id": "functions.python:0", "name": "python", "arguments": {"code": "print(1+1)"}}),
        {"role": "tool", "tool_call_id": "functions.python:0", "content": "OBS_PYTHON_RESULT 2", "is_error": False},
        asst(t2, {"id": "functions.measure:1", "name": "measure", "arguments": {"candidate": name}}),
        {"role": "tool", "tool_call_id": "functions.measure:1", "content": "OBS_MEASUREMENT 3.5 mmol/g", "is_error": False},
        {"role": "user", "content": "OBS_USER_NUDGE use the tools"},
        asst(t3, {"id": "functions.choose:2", "name": "choose", "arguments": {"candidate": name}}),
    ]
    return r, tools, transcript, (t1, t2, t3)


def test_mask_covers_exactly_the_sampled_tokens(episode):
    from voi_bench.backends.tinker_backend import episode_tokens
    r, tools, transcript, sampled = episode
    system = system_prompt("zero_shot", "", 900, None, max_tokens=16384, max_turns=20)
    ep = episode_tokens(r, system, tools, transcript, include_trailing=False)
    tokens, mask = ep.flat(), ep.mask()
    assert len(tokens) == len(mask)
    assert [t for t, m in zip(tokens, mask) if m] == [t for s in sampled for t in s]
    kinds = [k for k, _ in ep.segments]
    assert kinds == ["prompt", "sampled", "observation", "sampled", "observation", "sampled"]
    unmasked_text = r.tokenizer.decode([t for t, m in zip(tokens, mask) if not m])
    masked_text = r.tokenizer.decode([t for t, m in zip(tokens, mask) if m])
    for obs in ("OBS_PYTHON_RESULT", "OBS_MEASUREMENT", "OBS_USER_NUDGE", "TASK PROMPT"):
        assert obs in unmasked_text and obs not in masked_text
    # the sampled segments are byte-identical to what was sampled (no re-rendering)
    assert [toks for k, toks in ep.segments if k == "sampled"] == list(sampled)


def test_teacher_differs_only_in_prompt_and_loss_is_masked(episode):
    import opd
    from voi_bench.backends.tinker_backend import episode_tokens
    r, tools, transcript, sampled = episode
    s_sys = system_prompt("zero_shot", "", 900, None, max_tokens=16384, max_turns=20)
    skill = [{"name": "skill.md", "content": "SKILL TEXT: compute EVs.", "sha256": "x", "path": "x"}]
    t_sys = system_prompt("zero_shot", "", 900, None, skills=skill, max_tokens=16384, max_turns=20)
    s_ep = episode_tokens(r, s_sys, tools, transcript, include_trailing=False)
    t_ep = episode_tokens(r, t_sys, tools, transcript, include_trailing=False)
    ex = opd.build_example(s_ep, t_ep, transcript)
    assert ex.offset > 0 and ex.teacher_tokens[ex.offset:][len(s_ep.segments[0][1]):] == ex.tokens[len(s_ep.segments[0][1]):]
    tlp = [None] + [-1.0] * (len(ex.teacher_tokens) - 1)
    adv, kls = opd.advantages(ex, tlp, kl_coef=1.0)
    assert len(kls) == sum(ex.mask) == sum(len(s) for s in sampled)
    assert all(a == 0.0 for a, m in zip(adv, ex.mask) if not m)
    # student -0.5 vs teacher -1.0: reverse-KL estimate +0.5, advantage -0.5 (push the student toward the teacher)
    assert all(a == pytest.approx(-0.5) for a, m in zip(adv, ex.mask) if m)
    d = opd.datum_lists(ex, adv)
    assert len(d["input"]) == len(d["target_tokens"]) == len(d["advantages"]) == len(d["logprobs"])
    assert d["target_tokens"] == ex.tokens[1:]
    assert all(a == 0.0 for a, m in zip(d["advantages"], d["mask"]) if not m)


def test_teacher_mismatch_is_rejected(episode):
    import opd
    from voi_bench.backends.tinker_backend import episode_tokens
    r, tools, transcript, _ = episode
    s_sys = system_prompt("zero_shot", "", 900, None, max_tokens=16384, max_turns=20)
    other = copy.deepcopy(transcript)
    other[2]["content"] = "A DIFFERENT OBSERVATION"
    s_ep = episode_tokens(r, s_sys, tools, transcript, include_trailing=False)
    o_ep = episode_tokens(r, s_sys, tools, other, include_trailing=False)
    with pytest.raises(AssertionError):
        opd.build_example(s_ep, o_ep, transcript)


def test_next_prompt_ends_with_bridged_observation(episode):
    from voi_bench.backends.tinker_backend import episode_tokens
    r, tools, transcript, _ = episode
    system = system_prompt("zero_shot", "", 900, None, max_tokens=16384, max_turns=20)
    ep = episode_tokens(r, system, tools, transcript[:3])  # ends with a tool result
    assert ep.segments[-1][0] == "observation"
    assert "OBS_PYTHON_RESULT" in r.tokenizer.decode(ep.segments[-1][1])


# ---------------------------------------------------------------- disjointness
def _tasks():
    return [t for t in golden_tasks()]


def test_disjointness_detects_renamed_and_reordered_copies():
    import make_data as D
    a = _tasks()
    b = copy.deepcopy(a[:1])
    b[0].task_id, b[0].group_id = "other-id", "other-group"
    for c in b[0].candidates:
        c.name = "ZZ-" + c.name  # new names, same decision content
    b[0].candidates.reverse()
    if b[0].joint:
        b[0].joint["configs"] = [list(reversed(cfg)) for cfg in b[0].joint["configs"]]
    assert D.exact_key(b[0]) == D.exact_key(a[0])
    rep = D.check_disjoint({"train": a[1:] + b, "test": a[:1]})
    assert not rep["ok"] and rep["cross"]["test|train"]["exact"] == 1


def test_disjointness_detects_related_sibling_via_core_key():
    import make_data as D
    a = _tasks()
    t = next(t for t in a if any(c.is_known for c in t.candidates) and any(not c.is_known for c in t.candidates))
    sib = copy.deepcopy(t)
    sib.task_id, sib.group_id = "sib", "sib-group"
    known = next(c for c in sib.candidates if c.is_known)
    known.support = [known.support[0] + 0.5]  # a pair sibling: only the known value differs
    assert D.exact_key(sib) != D.exact_key(t) and D.core_key(sib) == D.core_key(t)
    rep = D.check_disjoint({"train": [sib], "test": [t]})
    assert not rep["ok"] and rep["cross"]["test|train"]["core"] == 1
    # clustering keeps them together
    cl = D.clusters([t, sib])
    assert cl[t.task_id] == cl[sib.task_id]


def test_disjointness_passes_clean_split_and_flags_existing():
    import make_data as D
    a = _tasks()
    uniq, seen = [], set()
    for t in a:
        if D.core_key(t) not in seen:
            seen.add(D.core_key(t))
            uniq.append(t)
    half = len(uniq) // 2
    rep = D.check_disjoint({"train": uniq[:half], "test": uniq[half:]})
    assert rep["ok"], rep
    rep = D.check_disjoint({"train": uniq[:half]}, existing_exact={D.exact_key(uniq[0])})
    assert not rep["ok"] and rep["vs_existing"]["train"]["exact"] == 1
