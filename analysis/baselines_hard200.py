"""Non-LLM reference policies on the 200 hard tasks, pooled over both hard families (no API calls).

Usage (from the repository root):
  python analysis/baselines_hard200.py > results/baselines_hard200.txt
Normalized regret = sum of regret / sum of available value over the 200 tasks (the agents' metric), with a 95% bootstrap CI
over linked task groups (2000 resamples, seed 0). Policies: voi_bench.baselines.POLICIES (oracle, random, no_measure and the
oracle.HEURISTICS: information-gain rules eig / eig_theta / eig_joint / decision_eig, candidate rules variance / mean / ucb /
pi / ei, flip_prob, and exact one-step value of information voi_myopic / voi_indep).
"""
import os
import random
import sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from voi_bench.baselines import POLICIES, run_policy  # noqa: E402
from voi_bench.metrics import score_log
from voi_bench.schema import load_tasks


def nr(recs):
    v = sum(r["available_voi"] for r in recs)
    return sum(r["regret"] for r in recs) / v


def main():
    tasks = load_tasks(os.path.join(ROOT, "data/eval_hard200.jsonl.gz"))
    rows = {p: [score_log(t, run_policy(t, p)) for t in tasks] for p in POLICIES}
    print(__doc__.strip().splitlines()[0])
    print(f"{'policy':14s} {'all 200':>24s} {'plan-ahead 100':>24s} {'shared-error 100':>24s}")
    rng = random.Random(0)
    groups = defaultdict(list)
    for i, t in enumerate(tasks):
        groups[t.group_id].append(i)
    keys = list(groups)
    boots = [[i for g in [rng.choice(keys) for _ in keys] for i in groups[g]] for _ in range(2000)]
    for p, recs in rows.items():
        cells = []
        for fam in (None, "hard_plan", "hard_shared"):
            idx = [i for i, t in enumerate(tasks) if fam is None or t.family == fam]
            sel = set(idx)
            est = nr([recs[i] for i in idx])
            bs = sorted(nr([recs[i] for i in b if i in sel]) for b in boots if any(i in sel for i in b))
            cells.append(f"{est:.3f} [{bs[int(.025 * len(bs))]:.3f},{bs[int(.975 * len(bs)) - 1]:.3f}]")
        print(f"{p:14s} " + " ".join(f"{c:>24s}" for c in cells))


if __name__ == "__main__":
    main()
