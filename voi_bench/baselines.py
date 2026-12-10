"""Reference (non-LLM) policies, run through the same env + scorer the LLM agents use.

- oracle: the exact Bayes-optimal policy (must score zero regret: a pipeline check).
- heuristics (oracle.HEURISTICS): measure the uncertain action with the highest score
  (material-level heuristics measure at the target pressure), ties broken at random, then
  choose the highest posterior mean. The VOI heuristics stop when the best net value is <= 0;
  the others have no stopping rule and measure while budget remains.
- rule:<name>: the surface rules from generate.SURFACE_RULES (e.g. "measure the material with
  the highest possible value"). These are the shortcuts an agent could exploit without any
  decision reasoning; a good benchmark keeps them near chance.
- random, no_measure.

Usage:  python -m voi_bench.baselines data/test.jsonl.gz [--families flip_pair,stop_pair]
"""

from __future__ import annotations

import argparse
import random
from collections import defaultdict

from . import oracle as O
from .env import MeasurementEnv
from .generate import SURFACE_RULES
from .metrics import (application_pair_outcomes, cluster_bootstrap, flip_pair_outcomes, invariance_consistency,
                      norm_regret, pair_outcomes, score_log, shared_pair_outcomes, summarize)
from .schema import Task, load_tasks


def _pick(rng, scores, allowed):
    allowed = [a for a in allowed if scores[a] is not None]
    if not allowed:
        return None
    top = max(scores[a] for a in allowed)
    return rng.choice([a for a in allowed if scores[a] >= top - 1e-9])


def run_policy(task: Task, policy: str, seed: int = 0) -> dict:
    rng = random.Random(f"{policy}:{task.task_id}:{seed}")
    env = MeasurementEnv(task, agent=policy, seed=seed)
    env.reset()
    M = O.Model.from_task(task)
    s, k = M.prior(), task.budget
    while k > 0 and policy != "no_measure":
        allowed = O.measurable(M, s)
        if not allowed:
            break
        if policy == "random":
            a = rng.choice(allowed)
        elif policy == "oracle":
            qs = [M.q(s, k, b) for b in range(len(M.actions))]
            if max(qs) <= M.terminal_value(s) + 1e-12:
                break  # stopping is optimal
            a = _pick(rng, qs, range(len(M.actions)))
        elif policy.startswith("rule:"):
            if k < task.budget:
                break  # surface rules make one measurement
            ids = SURFACE_RULES[policy[5:]](task)
            cand = [a for a in allowed if M.ids[M.actions[a][0]] in ids and M.actions[a][1] == M.target]
            if not cand:
                break
            a = rng.choice(cand)
        else:
            sc = O.action_scores(M, s)[policy]
            a = _pick(rng, sc, allowed)
            if a is None:
                break
            if policy in ("voi_myopic", "voi_indep") and sc[a] <= 1e-12:
                break  # net value of the best measurement <= 0: stop (the VOI stopping rule)
        i, m = M.actions[a]
        _, _, info = env.measure(M.ids[i], M.cond_names[m])
        s, k = M.update(s, a, info["observed"]), k - 1
    j = rng.choice(M.best_choices(s))
    env.choose(M.ids[j])
    return env.log


POLICIES = ["oracle", "random", "no_measure"] + O.HEURISTICS
RULE_POLICIES = [f"rule:{r}" for r in SURFACE_RULES]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path", nargs="?", default="data/test.jsonl.gz")
    ap.add_argument("--families", default=None)
    ap.add_argument("--rules", action="store_true", help="also run the surface-rule shortcut policies")
    a = ap.parse_args()
    tasks = load_tasks(a.path)
    if a.families:
        keep = set(a.families.split(","))
        tasks = [t for t in tasks if t.family in keep]
    by_id = {t.task_id: t for t in tasks}
    policies = POLICIES + (RULE_POLICIES if a.rules else [])
    recs = [score_log(t, run_policy(t, p)) for t in tasks for p in policies]
    print(f"{'agent':24s} {'family':21s} {'n':>5s} {'acc':>6s} {'norm_regret [95% CI, clustered]':>34s}")
    by = defaultdict(list)
    for r in recs:
        by[(r["agent"], r["family"])].append(r)
    for s in summarize(recs):
        lo, hi = cluster_bootstrap(by[(s["agent"], s["family"])], norm_regret, n_boot=300)
        acc = f"{s['first_measure_acc']:.2f}" if s["first_measure_acc"] is not None else "  n/a"
        nr = f"{s['norm_regret']:.3f} [{lo:.3f}, {hi:.3f}]" if s["norm_regret"] is not None else "n/a"
        print(f"{s['agent']:24s} {s['family']:21s} {s['n']:5d} {acc:>6s} {nr:>34s}")
    for name, fn in [("flip-pair", flip_pair_outcomes), ("shared-link pair", shared_pair_outcomes),
                     ("application pair", application_pair_outcomes),
                     ("stop pair", lambda r: pair_outcomes(r, "stop_pair", ("measure", "stop")))]:
        out = fn(recs)
        if out:
            print(f"\n{name} outcomes:")
            for key, c in sorted(out.items()):
                if key[0] in ("oracle", "voi_myopic", "voi_indep", "eig_theta", "decision_eig", "random"):
                    print(f"  {key}: {c}")
    print("\ninvariance consistency:", {k: round(v, 2) for k, v in invariance_consistency(recs, by_id).items()})


if __name__ == "__main__":
    main()
