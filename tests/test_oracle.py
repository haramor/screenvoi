import math

import pytest

from voi_bench import oracle as O
from voi_bench.baselines import POLICIES, run_policy
from voi_bench.env import MeasurementEnv
from voi_bench.generate import build, golden_tasks
from voi_bench.metrics import score_log
from voi_bench.render import FRAMINGS, render_prompt
from voi_bench.schema import Candidate, Task


def proposal(b):
    return Task("t", "golden", [Candidate("A", "A", [2, 6], [.5, .5]), Candidate("B", "B", [b], [1.0]),
                                Candidate("C", "C", [0, 10], [.9, .1])])


def test_proposal_b4_hand_values():
    o = O.annotate(proposal(4))
    # no measurement: max(4, 4, 1) = 4; measure A: .5*6 + .5*4 = 5; measure C: .1*10 + .9*4 = 4.6
    assert o["v_no_measure"] == pytest.approx(4.0)
    assert o["q"] == pytest.approx({"A": 5.0, "B": 4.0, "C": 4.6, "stop": 4.0})
    assert o["best_measure"] == ["A"]


def test_proposal_b8_hand_values():
    o = O.annotate(proposal(8))
    # measure A: A never beats 8 -> 8; measure C: .1*10 + .9*8 = 8.2
    assert o["q"] == pytest.approx({"A": 8.0, "B": 8.0, "C": 8.2, "stop": 8.0})
    assert o["best_measure"] == ["C"]
    assert "eig" in o["heuristic_fails"]  # information gain still prefers the disagreement


def test_proposal_b1_low_dominance():
    # A's worst case (2) already beats B=1 and C's mean (1) -> measuring A cannot change the pick
    o = O.annotate(proposal(1))
    assert o["voi"]["A"] == pytest.approx(0.0)
    assert o["best_measure"] == ["C"]


def test_zero_voi():
    t = Task("z", "golden", [Candidate("A", "A", [1, 3], [.5, .5]), Candidate("B", "B", [7], [1.0]),
                             Candidate("C", "C", [0, 5], [.8, .2])])
    o = O.annotate(t)
    assert o["voi_zero"] and o["v_opt"] == pytest.approx(7)


def test_noisy_hand_values():
    # A in {2,6}, B = 4.5, noise in {-1,0,+1} w.p. {.25,.5,.25}. Observations 1..7; the supports of
    # y given A=2 ({1,2,3}) and A=6 ({5,6,7}) don't overlap, so the measurement is still decisive.
    t = Task("n", "golden", [Candidate("A", "A", [2, 6], [.5, .5]), Candidate("B", "B", [4.5], [1.0])],
             noise={"offsets": [-1, 0, 1], "probs": [.25, .5, .25]})
    assert O.annotate(t)["q"]["A"] == pytest.approx(.5 * 6 + .5 * 4.5)
    # overlapping noise: y=4 is ambiguous between A=2(+2) and A=6(-2)
    t.noise = {"offsets": [-2, 2], "probs": [.5, .5]}
    M = O.Model.from_task(t)
    s = M.prior(t)
    assert M.mean(M.update(s, 0, 4.0), 0) == pytest.approx(4.0)
    # y in {0,4,8}: y=0 -> A=2 (choose B 4.5), y=8 -> A=6, y=4 -> uninformative (4 < 4.5, choose B)
    assert M.q(s, 1, 0) == pytest.approx(.25 * 4.5 + .25 * 6 + .5 * 4.5)


def test_budget2_nonmyopic_beats_myopic():
    t = Task("b2", "golden", [Candidate("A", "A", [1.5, 5.5], [.5, .5]), Candidate("B", "B", [.5, 8], [.85, .15]),
                              Candidate("C", "C", [4, 5, 8], [1 / 3, 1 / 6, .5])], budget=2)
    o = O.annotate(t)
    assert o["scores"]["voi_myopic"]["A"] == pytest.approx(0.0)
    assert o["best_measure"] == ["A"]
    assert o["q"]["A"] == pytest.approx(.5 * 6.75 + .5 * (0.15 * 8 + 0.85 * (4 / 3 + 5 / 6 + 4)), abs=1e-3)


def test_decision_eig_bounds():
    t = proposal(8)
    M = O.Model.from_task(t)
    s = M.prior(t)
    assert M.decision_eig(s, 0) == pytest.approx(0.0, abs=1e-12)  # A never best
    h = -(.1 * math.log2(.1) + .9 * math.log2(.9))
    assert M.decision_eig(s, 2) == pytest.approx(h)
    assert M.eig_value(s, 0) == pytest.approx(1.0)  # 50/50 disagreement = 1 bit, in both pair members


def test_env_and_scoring_roundtrip():
    t = golden_tasks()[1]  # b = 8
    env = MeasurementEnv(t, agent="test")
    prompt = env.reset()
    assert "MX-201" in prompt and "KR-452" in prompt
    env.measure("kr-452")  # case-insensitive name
    _, done, info = env.choose("QZ-317")
    assert done and info["reward"] == 8.0
    r = score_log(t, env.log)
    assert r["first_measure_optimal"] and r["first_measure_role"] == "longshot"


def test_render_all_framings():
    for t in golden_tasks():
        for f in FRAMINGS:
            assert "choose(" in render_prompt(t, f)


@pytest.fixture(scope="module")
def small_bench():
    from voi_bench.generate import DEFAULT_SIZES
    fams, _ = build(seed=1, **{k: 2 for k in DEFAULT_SIZES})
    return [t for ts in fams.values() for t in ts] + golden_tasks()


def test_oracle_policy_is_perfect(small_bench):
    for t in small_bench:
        r = score_log(t, run_policy(t, "oracle"))
        assert r["regret"] == pytest.approx(0.0, abs=1e-9), t.task_id


def test_no_policy_beats_oracle(small_bench):
    for t in small_bench:
        for p in POLICIES:
            assert score_log(t, run_policy(t, p))["regret"] >= -1e-9


def test_flip_pairs_switch(small_bench):
    pairs = {}
    for t in small_bench:
        if t.family == "flip_pair":
            pairs.setdefault((t.group_id, t.framing), {})[t.meta["member"]] = t
    assert pairs
    for m in pairs.values():
        roles = {v: k for k, v in m["u"].meta["roles"].items()}
        assert roles[m["u"].oracle["best_measure"][0]] == "uncertain"
        assert roles[m["l"].oracle["best_measure"][0]] == "longshot"
        # members differ only in the known material's value
        ku, kl = m["u"].meta["roles"]["known"], m["l"].meta["roles"]["known"]
        assert ku == kl and m["u"].candidate(ku).support != m["l"].candidate(kl).support


def test_invariance_preserves_answer(small_bench):
    groups = {}
    for t in small_bench:
        if t.family == "invariance":
            inv = {n: o for o, n in t.meta.get("rename", {}).items()}
            names = {inv.get(t.candidate(i).name, t.candidate(i).name) for i in t.oracle["best_measure"]}
            groups.setdefault(t.group_id, []).append(frozenset(names))
    assert groups
    for g in groups.values():
        assert len(set(g)) == 1


# ----------------------------------------------------------------------------- isotherm tasks

from voi_bench import isotherm as I  # noqa: E402
from voi_bench.env import tool_specs  # noqa: E402
from voi_bench.generate import _check_lattice  # noqa: E402


def test_langmuir_limits():
    assert I.langmuir(2.0, 60, 1.0) == pytest.approx(2.0, rel=1e-3)  # strong site saturated
    assert I.langmuir(2.0, 20, 4e-4) < 1e-3  # weak site empty at air pressure
    assert I.uptake({"sites": [{"qsat": 1, "qst": 50}]}, 0.15) > I.uptake({"sites": [{"qsat": 1, "qst": 50}]}, 4e-4)


def _trap_task():
    # U: models agree at 150 mbar / 1 bar (strong site saturated) but disagree at 0.4 mbar
    phys = {"qsat": 3.0, "qst": 24}
    u = [{"sites": [phys, {"qsat": 2.0, "qst": 46}]}, {"sites": [phys, {"qsat": 2.0, "qst": 56}]}]
    k = [{"sites": [{"qsat": 3.0, "qst": 26}, {"qsat": 1.0, "qst": 50}]}]
    spec = [("A", "MX-101", "disagreement", u, [0.5, 0.5], ["ff", "dft"]),
            ("B", "QZ-202", "known", k, [1.0], ["measured"])]
    return I.make_task("trap", "iso_pressure_trap", "dac", spec)


def test_pressure_trap_values():
    t = _trap_task()
    a = t.candidates[0]
    assert a.obs["150 mbar"][0] == a.obs["150 mbar"][1]  # indistinguishable at flue-gas pressure
    assert a.obs["0.4 mbar"][0] < t.candidates[1].support[0] < a.obs["0.4 mbar"][1]  # decision-relevant at DAC
    o = O.annotate(t)
    assert o["best_measure"] == ["A@0.4 mbar"]
    assert o["voi"]["A@150 mbar"] == pytest.approx(0.0, abs=1e-9)
    assert o["voi"]["A@1 bar"] == pytest.approx(0.0, abs=1e-9)


def test_isotherm_env_roundtrip():
    t = _trap_task()
    t.true_hypothesis, t.true_values = {"A": 1, "B": 0}, {"A": t.candidates[0].support[1], "B": t.candidates[1].support[0]}
    t.oracle = O.annotate(t)
    specs = tool_specs(t)
    assert specs[0]["input_schema"]["properties"]["condition"]["enum"] == I.CONDITIONS
    env = MeasurementEnv(t, agent="test")
    assert "0.4 mbar" in env.reset()
    _, _, err = env.measure("MX-101", "2 bar")
    assert err["error"] == "condition" and env.remaining == 1
    _, _, info = env.measure("MX-101", "0.4 MBAR")
    env.choose("MX-101")
    r = score_log(t, env.log)
    assert r["first_measure"] == "A@0.4 mbar" and r["first_measure_optimal"] and r["regret"] < 1e-9


def test_isotherm_params_framing_renders():
    assert "Q_st" in render_prompt(_trap_task(), "isotherm_params")


def test_noise_lattice_check():
    t = Task("bad", "golden", [Candidate("A", "A", [2.25, 6], [.5, .5]), Candidate("B", "B", [4], [1.0])],
             noise={"offsets": [-0.5, 0, 0.5], "probs": [.25, .5, .25]})
    with pytest.raises(ValueError):
        _check_lattice(t)


def test_application_pairs_switch(small_bench):
    pairs = {}
    for t in small_bench:
        if t.family == "iso_application_pair":
            pairs.setdefault((t.group_id, t.framing), {})[t.meta["member"]] = t
    assert pairs
    for m in pairs.values():
        assert not set(m["dac"].oracle["best_measure"]) & set(m["flue"].oracle["best_measure"])
        assert m["dac"].true_hypothesis == m["flue"].true_hypothesis  # same world, different application


# ----------------------------------------------------------------------------- shared errors

from voi_bench.generate import apply_shared  # noqa: E402


def _linked(signs, rho=1.0, k=5.0):
    t = Task("lk", "golden", [Candidate("A", "A", [2, 6], [.5, .5]), Candidate("B", "B", [2, 6], [.5, .5]),
                              Candidate("K", "K", [k], [1.0])])
    return apply_shared(t, [{"members": [0, 1], "p": 0.5, "rho": rho, "signs": signs}])


def test_linked_hand_values():
    # K = 5, A and B in {2, 6} at 50/50; v0 = 5 in every version
    # independent: measure A -> A=6: 6; A=2: max(5, E[B]=4) = 5  => 5.5
    # same-direction link (rho=1): A=6 -> B=6: 6; A=2 -> B=2: 5   => 5.5
    # opposite link (rho=1):       A=6 -> B=2: 6; A=2 -> B=6: 6   => 6.0
    ind = O.annotate(Task("i", "golden", _linked([1, 1]).candidates))
    same, opp = O.annotate(_linked([1, 1])), O.annotate(_linked([1, -1]))
    assert ind["q"]["A"] == pytest.approx(5.5)
    assert same["q"]["A"] == pytest.approx(5.5)
    assert opp["q"]["A"] == pytest.approx(6.0)
    assert opp["scores"]["voi_indep"]["A"] == pytest.approx(0.5)  # what an agent ignoring the link expects


def test_apply_shared_marginals_match_joint():
    t = _linked([1, -1], rho=0.9)
    t.candidates[0].probs, t.candidates[1].probs = [.5, .5], [.5, .5]
    t = apply_shared(t, [{"members": [0, 1], "p": 0.3, "rho": 0.9, "signs": [1, -1]}])
    M = O.Model.from_task(t)
    for i in (0, 1):
        assert M.marginal(M.prior(), i) == pytest.approx(t.candidates[i].probs)
    assert t.candidates[0].probs[1] == pytest.approx(0.3 * 0.9 + 0.7 * 0.1)
    assert t.candidates[1].probs[1] == pytest.approx(0.3 * 0.1 + 0.7 * 0.9)


def test_product_joint_equals_independent():
    t = proposal(4)
    import itertools
    cfgs = [list(c) for c in itertools.product(range(2), range(1), range(2))]
    pr = [[.5, .5][a] * 1.0 * [.9, .1][c] for a, _, c in cfgs]
    t2 = Task("j", "golden", t.candidates, joint={"configs": cfgs, "probs": pr})
    assert O.annotate(t2)["q"] == pytest.approx(O.annotate(t)["q"])


def test_linked_render_and_env():
    t = _linked([1, -1], rho=0.9)
    t.true_hypothesis, t.true_values = {"A": 1, "B": 0, "K": 0}, {"A": 6, "B": 2, "K": 5.0}
    t.oracle = O.annotate(t)
    for f in FRAMINGS:
        assert "Linked uncertainties" in render_prompt(t, f)
    r = score_log(t, run_policy(t, "oracle"))
    assert r["regret"] == pytest.approx(0.0, abs=1e-9)


def test_shared_pairs_differ_only_in_link(small_bench):
    pairs = {}
    for t in small_bench:
        if t.family == "shared_flip_pair":
            pairs.setdefault((t.group_id, t.framing), {})[t.meta["member"]] = t
    assert pairs
    for m in pairs.values():
        c, i = m["correlated"], m["independent"]
        assert c.joint and not i.joint
        assert [x.probs for x in c.candidates] == [x.probs for x in i.candidates]  # identical marginals
        assert not set(c.oracle["best_measure"]) & set(i.oracle["best_measure"])


# ----------------------------------------------------------------------------- costs, stopping, design fixes

from voi_bench.generate import Balancer, SURFACE_RULES, gen_iso_application_pairs  # noqa: E402


def test_cost_makes_stop_optimal():
    # proposal B=8: measuring C is worth 8.2 - 8 = 0.2; with cost 0.3 stopping is optimal, with 0.1 it is not
    t = proposal(8)
    t.costs = {"*": 0.3}
    o = O.annotate(t)
    assert o["best_measure"] == ["stop"] and o["q"]["C"] == pytest.approx(8.2 - 0.3)
    t.costs = {"*": 0.1}
    assert O.annotate(t)["best_measure"] == ["C"]


def test_stop_scoring_and_env_cost():
    t = golden_tasks()[-1]  # golden-stop-b8 (cost 0.3)
    env = MeasurementEnv(t)
    env.reset()
    env.choose("QZ-317")
    r = score_log(t, env.log)
    assert r["first_measure"] == "stop" and r["first_measure_optimal"] and r["regret"] == pytest.approx(0.0)
    env = MeasurementEnv(t)
    env.reset()
    _, _, m = env.measure("KR-452")
    pick = "KR-452" if m["observed"] == 10 else "QZ-317"  # act optimally on the reading
    _, _, info = env.choose(pick)
    assert info["reward"] == pytest.approx(t.true_values[t.candidate(pick).id] - 0.3)
    assert score_log(t, env.log)["regret"] == pytest.approx(0.3 - 0.2)  # paid 0.3 for 0.2 of value


def test_zero_voi_free_tasks_excluded_from_accuracy():
    t = golden_tasks()[3]  # golden-zero-voi, free measurements
    r = score_log(t, run_policy(t, "random"))
    assert r["first_measure_optimal"] is None


def test_isotherm_requires_pressure():
    t = _trap_task()
    t.true_hypothesis, t.true_values = {"A": 0, "B": 0}, {"A": t.candidates[0].support[0], "B": t.candidates[1].support[0]}
    env = MeasurementEnv(t)
    env.reset()
    _, _, info = env.measure("MX-101")  # no pressure given
    assert info.get("error") == "condition" and env.remaining == 1


def test_pressure_dependent_noise_can_make_off_target_optimal():
    # moderate binder: hypotheses differ by 0.35 at 0.4 mbar (sigma 0.25) but by 1.75 at 150 mbar (sigma 0.1)
    phys = {"qsat": 3.0, "qst": 24}
    u = [{"sites": [phys, {"qsat": 2.0, "qst": 30}]}, {"sites": [phys, {"qsat": 2.0, "qst": 44}]}]
    k = [{"sites": [{"qsat": 3.0, "qst": 26}, {"qsat": 1.0, "qst": 40}]}]
    spec = [("A", "MX-101", "disagreement", u, [0.4, 0.6], ["ff", "dft"]),
            ("B", "QZ-202", "known", k, [1.0], ["measured"])]
    t = I.make_task("ind", "iso_indirect", "dac", spec)
    o = O.annotate(t)
    assert "A@0.4 mbar" not in o["best_measure"]
    assert o["q"]["A@150 mbar"] > o["q"]["A@0.4 mbar"]


def test_balancer_rejects_overused_shortcut():
    b = Balancer({"first_listed": SURFACE_RULES["first_listed"]}, slack=0.0, warmup=1)
    t = proposal(4)
    res = b.evaluate(t, {"A"})  # A is the first uncertain material: rule hits, chance = 1/2
    assert res["first_listed"] == (True, 0.5)
    b.commit(res)  # (warmup) accepted: 1 hit vs 0.5 expected
    assert not b.ok(b.evaluate(t, {"A"}))  # a second hit: 2 hits vs 1.0 expected -> rejected
    assert b.ok(b.evaluate(t, {"C"}))  # a miss is always fine


def test_no_prestige_confound(small_bench):
    # which method predicts the higher value must vary (counterbalanced)
    firsts = {t.candidates[i].sources[1] for t in small_bench for i in range(len(t.candidates))
              if t.candidates[i].sources and len(t.candidates[i].sources) == 2}
    assert len(firsts) > 2


# ----------------------------------------------------------------------------- iso_real

from voi_bench.generate import gen_iso_real  # noqa: E402
from voi_bench.realdata.pool import GRID as POOL_GRID, load_pool  # noqa: E402


@pytest.fixture(scope="module")
def real_tasks():
    import random
    return gen_iso_real(random.Random(3), 30)[0]


def test_pool_values_on_grid_and_distinct():
    pool = load_pool()
    for m, d in pool["materials"].items():
        keys = [tuple(s["values"][c] for c in pool["conditions"]) for s in d["sources"]]
        assert len(keys) == len(set(keys)), m  # duplicates merged
        for k in keys:
            assert all(abs(v / POOL_GRID - round(v / POOL_GRID)) < 1e-6 for v in k)
    assert any("gross outlier" in e["reason"] for e in pool["excluded"])


def test_iso_real_hypotheses_are_real_sources(real_tasks):
    pool = load_pool()
    for t in real_tasks:
        for c in t.candidates:
            src = pool["materials"][t.meta["real"][c.id]["material"]]["sources"]
            vals = {tuple(s["values"][k] for k in t.conditions) for s in src}
            for h in range(len(c.support)):
                assert tuple(c.obs[k][h] for k in t.conditions) in vals
        assert len({t.meta["real"][c.id]["material"] for c in t.candidates}) == len(t.candidates)


def test_iso_real_hides_real_names_and_has_stop_tasks(real_tasks):
    pool = load_pool()
    for t in real_tasks:
        p = render_prompt(t)
        assert not any(m in p for m in pool["materials"])
        assert t.costs and t.budget == 1
    assert any(t.oracle["best_measure"] == [O.STOP] for t in real_tasks)
    assert any(t.oracle["best_measure"] != [O.STOP] for t in real_tasks)


def test_iso_real_oracle_policy_perfect(real_tasks):
    for t in real_tasks:
        assert score_log(t, run_policy(t, "oracle"))["regret"] <= 1e-9
