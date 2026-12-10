"""Fresh synthetic tasks for the distillation pilot, split train / val / test disjoint by CONTENT and by
related group, not just by ids or material names.

Generation: the existing generators with new seeds (voi_bench.generate.build, voi_bench.hard.build_hard).
Families kept: every main family except
  - invariance: its variants are answer-preserving transforms (rename, reorder, ...) of one task, i.e. the
    same decision content several times;
  - iso_real: its hypotheses come from a fixed pool of nine real materials, so content repeats across sets.
Plus hard_plan / hard_shared (lookahead and linked-error criteria of the hard split).
Task and group ids get the prefix "td<seed>-" (generator ids restart at 0 for every seed).

Content keys (names, ids, wording, sources, framing and rendering kinds are ignored):
  exact: budget, noise, costs, conditions, target condition, units, application, and the candidates'
         (support, probs, obs) as an order-free multiset, with the joint prior (linked errors) re-indexed
         to that order.
  core:  the uncertain candidates' (support, probs, obs) multiset + budget + noise; ignores known materials,
         costs and links. Pair / sweep siblings (which differ only in a known value, a cost or a link) share it.
Two tasks are RELATED if they share a group id or a core key; related tasks form clusters (union-find).
Rules: (1) drop every cluster that shares an exact or core key with any task in data/*.jsonl.gz;
(2) assign whole clusters to splits; (3) drop exact duplicates inside a split. check_disjoint() verifies:
no exact or core key and no group id in two splits, no exact duplicate inside a split, no key shared with
the existing data.

Usage: python scripts/distill/make_data.py --out RUN/data --seed-main 20261209 --seed-hard 20261210 \
          --scale 0.12 --n-plan 200 --n-shared 200 --shards 16
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from voi_bench.schema import load_tasks, save_tasks  # noqa: E402

EXCLUDED_FAMILIES = {"invariance", "iso_real"}
EXISTING = ("dev", "test", "golden", "hard_dev", "hard_test", "eval_test300", "eval_hard200", "eval_isoreal109",
            "skill_feedback")


def _r(x):
    return round(float(x), 9)


def _cand_key(c):
    obs = None if not c.obs else {k: [_r(v) for v in vs] for k, vs in sorted(c.obs.items())}
    return json.dumps({"s": [_r(v) for v in c.support], "p": [_r(p) for p in c.probs], "o": obs}, sort_keys=True)


def _h(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def exact_key(t):
    keys = [_cand_key(c) for c in t.candidates]
    order = sorted(range(len(keys)), key=lambda i: keys[i])
    joint = None
    if t.joint:
        joint = sorted([[cfg[i] for i in order], _r(p)] for cfg, p in zip(t.joint["configs"], t.joint["probs"]))
    return _h({"c": [keys[i] for i in order], "joint": joint, "budget": t.budget, "noise": t.noise,
               "costs": t.costs, "conditions": t.conditions, "target": t.target_condition, "units": t.units,
               "application": (t.context or {}).get("application")})


def core_key(t):
    unc = sorted(_cand_key(c) for c in t.candidates if not c.is_known)
    return _h({"u": unc, "budget": t.budget, "noise": t.noise})


def existing_keys(data_dir):
    exact, core, files = set(), set(), {}
    for name in EXISTING:
        for suffix in (".jsonl.gz", ".jsonl"):
            p = Path(data_dir) / (name + suffix)
            if p.exists():
                ts = load_tasks(p)
                files[str(p)] = len(ts)
                exact |= {exact_key(t) for t in ts}
                core |= {core_key(t) for t in ts}
                break
    return exact, core, files


def clusters(tasks):
    """Union-find over tasks linked by group id or core key -> {task_id: cluster_id}."""
    parent = {t.task_id: t.task_id for t in tasks}
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    first = {}
    for t in tasks:
        for k in (("g", t.group_id or t.task_id), ("c", core_key(t))):
            if k in first:
                parent[find(t.task_id)] = find(first[k])
            else:
                first[k] = t.task_id
    return {t.task_id: find(t.task_id) for t in tasks}


def check_disjoint(splits, existing_exact=frozenset(), existing_core=frozenset()):
    """splits: {name: [Task]}. Returns a report; report["ok"] is False on any overlap."""
    rep = {"splits": {}, "cross": {}, "vs_existing": {}}
    ok = True
    keys = {}
    for name, ts in splits.items():
        ex = [exact_key(t) for t in ts]
        keys[name] = {"exact": set(ex), "core": {core_key(t) for t in ts},
                      "group": {t.group_id or t.task_id for t in ts}, "id": {t.task_id for t in ts}}
        dup = len(ex) - len(set(ex))
        rep["splits"][name] = {"tasks": len(ts), "groups": len(keys[name]["group"]), "within_exact_duplicates": dup}
        ok &= dup == 0
        shared_ex = len(keys[name]["exact"] & existing_exact)
        shared_core = len(keys[name]["core"] & existing_core)
        rep["vs_existing"][name] = {"exact": shared_ex, "core": shared_core}
        ok &= shared_ex == 0 and shared_core == 0
    names = sorted(splits)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            r = {k: len(keys[a][k] & keys[b][k]) for k in ("exact", "core", "group", "id")}
            rep["cross"][f"{a}|{b}"] = r
            ok &= not any(r.values())
    rep["ok"] = bool(ok)
    return rep


def reid(tasks, prefix):
    for t in tasks:
        t.task_id = prefix + t.task_id
        t.group_id = prefix + (t.group_id or t.task_id[len(prefix):])
    return tasks


def assign(tasks, cluster_of, targets, seed, max_eval_cluster=None):
    """targets: {family_kind: {split: n_tasks}} where family_kind is 'hard' or 'main'. Whole clusters are
    assigned. Within each family, clusters (shuffled) go to the split furthest below its target share of
    that family (share = split target / all tasks of the kind), so each split gets the same family mix.
    Clusters larger than max_eval_cluster tasks go to train only."""
    rng = random.Random(seed)
    by_cluster = defaultdict(list)
    for t in tasks:
        by_cluster[cluster_of[t.task_id]].append(t)
    splits = {s: [] for s in ("train", "val", "test")}
    for kind in ("hard", "main"):
        cl = sorted(c for c, ts in by_cluster.items() if ts[0].family.startswith("hard_") == (kind == "hard"))
        total = sum(len(by_cluster[c]) for c in cl)
        share = {"test": targets[kind]["test"] / total, "val": targets[kind]["val"] / total}
        share["train"] = 1 - share["test"] - share["val"]
        fam = defaultdict(list)
        for c in cl:
            fam[by_cluster[c][0].family].append(c)
        for f in sorted(fam):
            cs = fam[f]
            rng.shuffle(cs)
            n_f = sum(len(by_cluster[c]) for c in cs)
            got = {s: 0 for s in share}
            for c in cs:
                size = len(by_cluster[c])
                if max_eval_cluster and size > max_eval_cluster:
                    dest = "train"
                else:
                    dest = max(share, key=lambda s: (share[s] * n_f - got[s], s == "train"))
                got[dest] += size
                splits[dest].extend(by_cluster[c])
    # drop exact duplicates inside a split (keep the first)
    for s, ts in splits.items():
        seen, kept = set(), []
        for t in ts:
            k = exact_key(t)
            if k not in seen:
                seen.add(k)
                kept.append(t)
        splits[s] = kept
    return splits


def sha256_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    from voi_bench import generate as G, hard as H
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data-dir", default=str(Path(__file__).resolve().parents[2] / "data"))
    ap.add_argument("--seed-main", type=int, default=20261209)
    ap.add_argument("--seed-hard", type=int, default=20261210)
    ap.add_argument("--seed-split", type=int, default=20261211)
    ap.add_argument("--scale", type=float, default=0.12)
    ap.add_argument("--n-plan", type=int, default=200)
    ap.add_argument("--n-shared", type=int, default=200)
    ap.add_argument("--shards", type=int, default=16)
    ap.add_argument("--test-hard", type=int, default=120)
    ap.add_argument("--test-main", type=int, default=130)
    ap.add_argument("--val-hard", type=int, default=40)
    ap.add_argument("--val-main", type=int, default=60)
    ap.add_argument("--max-eval-cluster", type=int, default=20)
    ap.add_argument("--resplit-from", help="reuse the tasks of an earlier run's train/val/test files (no generation)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sizes = {k: max(2, round(v * a.scale)) for k, v in G.DEFAULT_SIZES.items()}
    sizes["n_inv"] = 2
    sizes["n_iso_real"] = 2  # generated (cheap) then dropped; keeps the generator's rng stream standard
    if a.resplit_from:
        tasks = [t for s in ("train", "val", "test") for t in load_tasks(Path(a.resplit_from) / f"{s}.jsonl.gz")]
        prev = json.loads((Path(a.resplit_from) / "data_manifest.json").read_text())
        generated = prev["generated_by_family"]
    else:
        fams, _ = G.build(a.seed_main, **sizes)
        main_tasks = [t for f, ts in fams.items() if f not in EXCLUDED_FAMILIES for t in ts]
        hfams, _ = H.build_hard(a.seed_hard, a.n_plan, a.n_shared, a.shards)
        hard_tasks = [t for ts in hfams.values() for t in ts]
        reid(main_tasks, f"td{a.seed_main}-")
        reid(hard_tasks, f"td{a.seed_hard}-")
        tasks = main_tasks + hard_tasks
        generated = Counter(t.family for t in tasks)
    ex_exact, ex_core, ex_files = existing_keys(a.data_dir)
    cl = clusters(tasks)
    bad = {cl[t.task_id] for t in tasks if exact_key(t) in ex_exact or core_key(t) in ex_core}
    dropped = [t for t in tasks if cl[t.task_id] in bad]
    tasks = [t for t in tasks if cl[t.task_id] not in bad]
    targets = {"hard": {"test": a.test_hard, "val": a.val_hard}, "main": {"test": a.test_main, "val": a.val_main}}
    splits = assign(tasks, cl, targets, a.seed_split, a.max_eval_cluster)
    for s, ts in splits.items():
        for t in ts:
            t.split = f"distill_{s}"
    rep = check_disjoint(splits, ex_exact, ex_core)
    manifest = {"seeds": {"main": a.seed_main, "hard": a.seed_hard, "split": a.seed_split},
                "resplit_from": a.resplit_from, "max_eval_cluster": a.max_eval_cluster,
                "cluster_sizes": dict(Counter(Counter(cl.values()).values())),
                "sizes_main": sizes, "n_plan": a.n_plan, "n_shared": a.n_shared, "scale": a.scale,
                "excluded_families": sorted(EXCLUDED_FAMILIES), "generated_by_family": dict(generated),
                "dropped_overlapping_existing": {"tasks": len(dropped), "clusters": len(bad),
                                                 "by_family": dict(Counter(t.family for t in dropped))},
                "existing_files_checked": ex_files, "disjointness": rep, "files": {}}
    for s, ts in splits.items():
        p = out / f"{s}.jsonl.gz"
        save_tasks(ts, p)
        roster = out / f"{s}_roster.txt"
        roster.write_text("\n".join(t.task_id for t in ts) + "\n")
        manifest["files"][s] = {"tasks": len(ts), "path": str(p), "sha256": sha256_file(p),
                                "roster": str(roster), "roster_sha256": sha256_file(roster),
                                "by_family": dict(Counter(t.family for t in ts)),
                                "hard_kind": dict(Counter(t.meta.get("hard_kind") for t in ts if t.family.startswith("hard_")))}
    (out / "data_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps({s: manifest["files"][s]["tasks"] for s in splits}), "disjoint ok:", rep["ok"])
    print(json.dumps(rep, indent=1))
    if not rep["ok"]:
        raise SystemExit("disjointness check FAILED")


if __name__ == "__main__":
    main()
