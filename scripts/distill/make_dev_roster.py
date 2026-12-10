"""Dev roster for skill selection (existing dev data only): whole linked groups from data/dev.jsonl.gz,
`--per-family` groups per family, plus a random sample of data/hard_dev.jsonl.gz (half hard_plan, half
hard_shared). Writes two roster files (one task id per line) and prints their sha256.

Usage: python scripts/distill/make_dev_roster.py --out RUN/rosters --seed 0 --groups-per-family 3 --hard 100
"""
import argparse
import hashlib
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from voi_bench.schema import load_tasks  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--groups-per-family", type=int, default=3)
    ap.add_argument("--max-group-size", type=int, default=4, help="skip larger groups (sweeps) to spread tasks")
    ap.add_argument("--hard", type=int, default=100)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    repo = Path(__file__).resolve().parents[2]
    dev = load_tasks(repo / "data/dev.jsonl.gz")
    groups = defaultdict(lambda: defaultdict(list))
    for t in dev:
        groups[t.family][t.group_id or t.task_id].append(t.task_id)
    ids = []
    for fam in sorted(groups):
        gs = [g for g in sorted(groups[fam]) if len(groups[fam][g]) <= a.max_group_size] or sorted(groups[fam])
        for g in rng.sample(gs, min(a.groups_per_family, len(gs))):
            ids.extend(groups[fam][g])
    hard = load_tasks(repo / "data/hard_dev.jsonl.gz")
    hids = []
    for fam in ("hard_plan", "hard_shared"):
        pool = sorted(t.task_id for t in hard if t.family == fam)
        hids.extend(rng.sample(pool, a.hard // 2))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, xs in (("dev_select.txt", ids), ("harddev_select.txt", hids)):
        p = out / name
        p.write_text("\n".join(xs) + "\n")
        print(name, len(xs), hashlib.sha256(p.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
