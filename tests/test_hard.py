"""Hard split: each kept task must defeat the shortcut it was selected against."""
import random

from voi_bench import hard as H
from voi_bench import metrics as M
from voi_bench import oracle as O
from voi_bench.baselines import run_policy
from voi_bench.render import render_prompt


def test_hard_plan_tasks_defeat_myopic_voi():
    tasks, rep = H.gen_hard_plan(random.Random(3), 4)
    assert len(tasks) == 4
    for t in tasks:
        assert t.oracle["v_opt"] - t.oracle["v_no_measure"] >= H.MIN_VOI - 1e-9
        if t.meta["hard_kind"] == "lookahead_first":
            assert "voi_myopic" in t.oracle["heuristic_fails"]
            assert t.meta["myopic_gap"] >= H.MIN_GAP - 1e-9
        else:
            assert t.costs and H.myopic_stops_wrongly(t)
        assert M.score_log(t, run_policy(t, "oracle"))["regret"] < 1e-9


def test_hard_shared_tasks_need_the_link():
    tasks, rep = H.gen_hard_shared(random.Random(4), 4)
    assert len(tasks) == 4
    for t in tasks:
        assert t.joint and t.context["shared_groups"]
        assert t.meta["indep_choice_loss"] >= H.MIN_GAP - 1e-9 or t.meta["indep_first_fails"]
        assert abs(H.independent_choice_loss(t) - t.meta["indep_choice_loss"]) < 1e-3
        assert M.score_log(t, run_policy(t, "oracle"))["regret"] < 1e-9


def test_two_groups_get_distinct_names():
    rng = random.Random(5)
    for _ in range(200):
        tasks, _ = H.gen_hard_shared(rng, 1)
        t = tasks[0]
        if len(t.context["shared_groups"]) == 2:
            break
    text = render_prompt(t)
    assert "shared unknown S1" in text and "shared unknown S2" in text
    assert "If S1 is true" in text and "Given S2" in text


def test_independent_choice_loss_is_zero_without_links():
    tasks, _ = H.gen_hard_plan(random.Random(6), 1)
    t = tasks[0]
    t.joint = None
    assert abs(H.independent_choice_loss(t)) < 1e-9
