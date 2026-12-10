"""Held-out task KINDS for the distillation pilot: the two families excluded from all pilot data (train/val/test).

iso_real: all of data/eval_isoreal109 (an existing set). invariance: whole linked clusters sampled from the repo's
data/test.jsonl.gz (seed below) up to --n-invariance tasks. Checks that no task shares an exact key, core key, group
id or task id with the pilot's train / val / test splits, and that the pilot splits contain neither family.
Writes <run>/data/heldout_kinds.jsonl.gz, a roster and a manifest (sha256s).
Usage: python scripts/distill/make_heldout_kinds.py --run logs/runs/tinker_distill
"""
import argparse
import hashlib
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import make_data as M  # noqa: E402
from voi_bench.schema import load_tasks, save_tasks  # noqa: E402

REPO = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--n-invariance", type=int, default=120)
    ap.add_argument("--seed", type=int, default=20261212)
    a = ap.parse_args()
    data = Path(a.run) / "data"
    pilot = {s: load_tasks(data / f"{s}.jsonl.gz") for s in ("train", "val", "test")}
    for s, ts in pilot.items():
        bad = [t.task_id for t in ts if t.family in M.EXCLUDED_FAMILIES]
        assert not bad, f"pilot {s} contains held-out families: {bad[:3]}"
    iso = load_tasks(REPO / "data/eval_isoreal109.jsonl.gz")
    assert all(t.family == "iso_real" for t in iso)
    inv_all = [t for t in load_tasks(REPO / "data/test.jsonl.gz") if t.family == "invariance"]
    cl = M.clusters(inv_all)
    by_cluster = defaultdict(list)
    for t in inv_all:
        by_cluster[cl[t.task_id]].append(t)
    keys = sorted(by_cluster)
    random.Random(a.seed).shuffle(keys)
    inv = []
    for k in keys:
        if len(inv) + len(by_cluster[k]) > a.n_invariance:
            continue
        inv.extend(by_cluster[k])
    heldout = iso + inv
    rep = M.check_disjoint({**pilot, "heldout_kinds": heldout})
    print(json.dumps(rep["splits"]))
    # invariance tasks are relabelled/reordered copies of one decision by design, so exact duplicates WITHIN this set
    # are expected; what must hold is zero overlap with every pilot split (and the pilot splits' own checks).
    assert not any(any(v.values()) for v in rep["cross"].values()), json.dumps(rep["cross"], indent=1)
    assert all(rep["splits"][s]["within_exact_duplicates"] == 0 for s in pilot)
    out = data / "heldout_kinds.jsonl.gz"
    save_tasks(heldout, out)
    roster = "".join(t.task_id + "\n" for t in sorted(heldout, key=lambda t: t.task_id))
    (data / "heldout_kinds_roster.txt").write_text(roster)
    man = {"sources": {"iso_real": "data/eval_isoreal109.jsonl.gz (all)",
                       "invariance": f"data/test.jsonl.gz, whole clusters, seed {a.seed}, cap {a.n_invariance}"},
           "n": {"iso_real": len(iso), "invariance": len(inv), "invariance_clusters_available": len(by_cluster)},
           "groups": len({t.group_id or t.task_id for t in heldout}),
           "disjointness_vs_pilot_splits": rep["cross"], "splits": rep["splits"],
           "ok": not any(any(v.values()) for v in rep["cross"].values()),
           "sha256": {"heldout_kinds.jsonl.gz": M.sha256_file(out),
                      "heldout_kinds_roster.txt": hashlib.sha256(roster.encode()).hexdigest()}}
    (data / "heldout_kinds_manifest.json").write_text(json.dumps(man, indent=1) + "\n")
    print(json.dumps({k: man[k] for k in ("n", "groups", "ok", "sha256")}, indent=1))


if __name__ == "__main__":
    main()
