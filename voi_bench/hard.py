"""Hard split: tasks aimed at what frontier models still get wrong on the dev set.

On dev (10 hosted models, Dec 2026) one-step value of information is close to solved (normalized
regret 0.00-0.16). The remaining loss concentrates in two places:
  * planning: with two measurements the first one was optimal only 55% of the time, and
  * linked errors: after measuring one material of a linked group, the final choice ignored what
    the result says about the other members (most of the loss on shared_* is choice regret).
Each family below keeps only tasks where the corresponding shortcut is wrong, by an exact margin.

hard_plan    3-5 materials, budget 2-3, optionally noisy and/or costly. Kept only if one-step
             (myopic) VOI is wrong about the first action:
               lookahead_first  myopic VOI ranks a different first measurement best, and following
                                it loses >= MIN_GAP of the available value;
               lookahead_stop   with costs, no single measurement pays for itself (myopic VOI says
                                stop) but a sequence of them does.
             With noise, measuring the same material again can be optimal.
hard_shared  one linked group of 3-4 materials, or two linked groups of 2, plus 1-2 other
             materials; budget 1-2. Kept only if an agent that updates only the measured material
             (ignoring the link when it chooses) loses >= MIN_GAP of the available value after the
             optimal first measurement, or if ignoring the link picks the wrong first measurement.

Usage:  python -m voi_bench.hard --out data --seed 1 [--n-plan 750 --n-shared 750] [--shards 16]
Writes data/hard_dev.jsonl.gz and data/hard_test.jsonl.gz (same 1-in-5 hash split as the main set).
"""

from __future__ import annotations

import argparse
import random
from collections import Counter
from pathlib import Path

from . import oracle as O
from .generate import (NOISY, Balancer, _answer_materials, _clear_winner, _disagree, _finalize, _names,
                       _quick, _random_cands, _sources, apply_shared, random_candidate)
from .schema import Candidate, Task, save_tasks

MIN_GAP = 0.2  # a shortcut must lose at least this fraction of the available value
MIN_VOI = 0.25  # mmol/g: measuring must be worth at least this much (so the decision matters)
PLAN_COSTS = [0.05, 0.1, 0.2, 0.3, 0.5]
IDS = "ABCDE"


def _gap(o_full: dict, h: str) -> float:
    avail = o_full["v_opt"] - o_full["v_no_measure"]
    return (o_full["v_opt"] - o_full["heuristic_value"][h]) / avail if avail > O.TOL else 0.0


def myopic_stops_wrongly(t: Task) -> bool:
    """With costs: every single measurement has net one-step value <= 0, yet measuring is optimal."""
    M = O.Model.from_task(t)
    s = M.prior()
    v0 = M.terminal_value(s)
    one_step = max(M.q(s, 1, a) - v0 for a in range(len(M.actions)))
    return one_step <= O.TOL and M.value(s, t.budget) - v0 > O.TOL


def gen_hard_plan(rng, n: int, tag: str = "") -> tuple[list[Task], dict]:
    tasks, tries, bal = [], 0, Balancer()
    kinds = Counter()
    while len(tasks) < n and tries < 3000 * n:
        tries += 1
        m = rng.randint(3, 5)
        cands = _random_cands(rng, m)
        if sum(not c.is_known for c in cands) < 2:
            continue
        noisy = rng.random() < 0.4
        costly = rng.random() < 0.5
        budget = rng.choice([2, 2, 3])
        tid = f"hard_plan-{tag}{len(tasks) + 1:04d}"
        t = Task(task_id=tid, family="hard_plan", candidates=cands, budget=budget, group_id=tid,
                 noise=NOISY if noisy else None, costs={"*": rng.choice(PLAN_COSTS)} if costly else None,
                 framing="model_disagreement")
        o = _quick(t)
        if o["voi_zero"] or not _clear_winner(o, allow_stop=costly):
            continue
        if o["best_measure"] == [O.STOP] or o["v_opt"] - o["v_no_measure"] < MIN_VOI:
            continue
        full = O.annotate(t)
        if costly and myopic_stops_wrongly(t):
            kind = "lookahead_stop"
        elif "voi_myopic" in full["heuristic_fails"] and _gap(full, "voi_myopic") >= MIN_GAP:
            kind = "lookahead_first"
        else:
            continue
        # keep the two kinds from crowding each other out
        if kinds[kind] > 0.75 * n:
            continue
        res = bal.evaluate(t, _answer_materials(o))
        if not bal.ok(res):
            continue
        _finalize(t, rng)
        bal.commit(res)
        kinds[kind] += 1
        t.meta.update(hard_kind=kind, noisy=noisy, costly=costly, myopic_gap=round(_gap(t.oracle, "voi_myopic"), 4))
        tasks.append(t)
    return tasks, {"tries": tries, "kinds": dict(kinds), "balance": bal.report()}


def independent_choice_loss(t: Task) -> float:
    """Expected loss, as a fraction of the available value, of an agent that takes the optimal first
    measurement and then chooses as if the materials were independent (only the measured material's
    belief changes). Remaining budget is spent optimally by the correct model in both cases, so this
    isolates the choice after the first observation; budget-1 tasks are exactly that choice."""
    M = O.Model.from_task(t)
    s = M.prior()
    v0 = M.terminal_value(s)
    k = t.budget
    q = [M.q(s, k, a) for a in range(len(M.actions))]
    v_opt = max(q)
    if v_opt - v0 <= O.TOL:
        return 0.0
    a = max(range(len(q)), key=lambda x: q[x])
    Mi = M.independent(s)
    si = Mi.prior()
    loss = 0.0
    for y, py, s2 in M.observe(s, a):
        si2 = Mi.update(si, a, y)
        pick = Mi.best_choices(si2)
        right = M.terminal_value(s2)
        loss += py * (right - sum(M.mean(s2, i) for i in pick) / len(pick))
    return loss / (v_opt - v0)


def _shared_extra(rng) -> Candidate:
    kind = rng.choices(["known", "longshot", "disagreement", "spread"], [4, 2, 2, 1])[0]
    sup, pr = random_candidate(rng, kind)
    return Candidate("?", "?", sup, pr, kind, _sources(rng) if len(sup) == 2 else None)


def gen_hard_shared(rng, n: int, tag: str = "") -> tuple[list[Task], dict]:
    tasks, tries, bal = [], 0, Balancer()
    kinds = Counter()
    while len(tasks) < n and tries < 3000 * n:
        tries += 1
        layout = rng.choice(["one_group", "two_groups"])
        sizes = [rng.choice([3, 4])] if layout == "one_group" else [2, 2]
        n_extra = rng.randint(1, 2) if sum(sizes) < 4 else 1
        m = sum(sizes) + n_extra
        if m > len(IDS):
            continue
        names = _names(rng, m)
        cands, groups_idx = [], []
        for size in sizes:
            src = _sources(rng)
            idx = []
            for _ in range(size):
                idx.append(len(cands))
                cands.append(Candidate("?", "?", _disagree(rng), [0.5, 0.5], "disagreement", list(src)))
            groups_idx.append(idx)
        for _ in range(n_extra):
            cands.append(_shared_extra(rng))
        order = rng.sample(range(m), m)
        cands = [cands[i] for i in order]
        for pos, c in enumerate(cands):
            c.id, c.name = IDS[pos], names[pos]
        groups = [{"members": [order.index(i) for i in idx], "p": rng.choice([0.3, 0.4, 0.5, 0.6, 0.7]),
                   "rho": rng.choice([0.8, 0.9, 0.95, 1.0]),
                   "signs": [1] + [rng.choice([1, -1]) for _ in idx[1:]]} for idx in groups_idx]
        budget = rng.choice([1, 1, 2])
        tid = f"hard_shared-{tag}{len(tasks) + 1:04d}"
        t = Task(task_id=tid, family="hard_shared", candidates=cands, budget=budget, group_id=tid,
                 framing="model_disagreement")
        apply_shared(t, groups)
        o = _quick(t)
        if o["voi_zero"] or not _clear_winner(o) or o["v_opt"] - o["v_no_measure"] < MIN_VOI:
            continue
        loss = independent_choice_loss(t)
        full = O.annotate(t)
        indep_first = "voi_indep" in full["heuristic_fails"] and _gap(full, "voi_indep") >= MIN_GAP
        if loss >= MIN_GAP:
            kind = "linked_choice"
        elif indep_first:
            kind = "linked_first"
        else:
            continue
        if kinds[kind] > 0.75 * n:
            continue
        res = bal.evaluate(t, _answer_materials(o))
        if not bal.ok(res):
            continue
        _finalize(t, rng)
        bal.commit(res)
        kinds[kind] += 1
        t.meta.update(hard_kind=kind, layout=layout, indep_choice_loss=round(loss, 4),
                      indep_first_fails=indep_first)
        tasks.append(t)
    return tasks, {"tries": tries, "kinds": dict(kinds), "balance": bal.report()}


def _shard(args):
    fam, seed, shard, n = args
    rng = random.Random(f"{seed}:{fam}:{shard}")
    gen = {"hard_plan": gen_hard_plan, "hard_shared": gen_hard_shared}[fam]
    return fam, gen(rng, n, tag=f"s{shard:02d}-")


def build_hard(seed: int, n_plan: int, n_shared: int, shards: int = 1) -> tuple[dict, dict]:
    """Shards are independent streams (seeded by seed, family and shard), so the set is reproducible
    for a given --shards; task ids carry the shard."""
    jobs = [(fam, seed, i, n // shards + (i < n % shards))
            for fam, n in (("hard_plan", n_plan), ("hard_shared", n_shared)) for i in range(shards)]
    if shards > 1:
        from multiprocessing import Pool
        with Pool(min(shards * 2, len(jobs))) as pool:
            results = pool.map(_shard, jobs)
    else:
        results = [_shard(j) for j in jobs]
    fams, reports = {}, {}
    for fam, (tasks, rep) in results:
        fams.setdefault(fam, []).extend(tasks)
        r = reports.setdefault(fam, {"tries": 0, "kinds": Counter()})
        r["tries"] += rep["tries"]
        r["kinds"].update(rep["kinds"])
    return fams, reports


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--n-plan", type=int, default=750)
    ap.add_argument("--n-shared", type=int, default=750)
    ap.add_argument("--shards", type=int, default=1, help="parallel generator processes per family")
    a = ap.parse_args()
    fams, reports = build_hard(a.seed, a.n_plan, a.n_shared, a.shards)
    allt = [t for ts in fams.values() for t in ts]
    out = Path(a.out)
    for split in ("dev", "test"):
        k = save_tasks([t for t in allt if t.split == split], out / f"hard_{split}.jsonl.gz")
        print(f"hard_{split}: {k} tasks")
    for f, ts in fams.items():
        fails = Counter(h for t in ts for h in t.oracle["heuristic_fails"])
        print(f"  {f:12s} tasks={len(ts):4d} {dict(reports[f]['kinds'])} tries={reports[f]['tries']}")
        print(f"               heuristic failures: {dict(fails.most_common(6))}")


if __name__ == "__main__":
    main()
