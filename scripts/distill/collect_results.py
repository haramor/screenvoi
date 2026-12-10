"""Collect the distillation pilot's results into one JSON for figures and tables (no new model calls).

Reads the run directory (default logs/runs/tinker_distill) and writes results/distill.json with:
  val_curve:  per training run, validation regret (95% group-bootstrap CI) at every validation step; step 0 is the
              base checkpoint (LoRA starts at zero), i.e. the base/no-skill validation run. Runs: the pre-registered
              12-step runs and the 36-step follow-on runs (if present);
  val_reference: base/no-skill and base/skill-in-prompt on the validation set;
  sets:       per evaluation set, per arm: normalized regret and its measure / stop / choice / fail components with
              95% group-bootstrap CIs, rates, and paired differences. Sets: heldout_test (pre-registered), eval_hard200
              (existing set), heldout_kinds (+ iso_real / invariance subsets; follow-on). Arms not complete yet are
              skipped. Haiku arms (OpenRouter) are priced at OpenRouter list prices;
  big_models_hard200: Claude Haiku / Sonnet 5.5 on Hard200 (no skill / learned_feedback_r3), read from
              results/skill_table_original_harness_{haiku,sonnet}.txt (the skill grid on the original harness), not rerun.
Usage: python scripts/distill/collect_results.py [--run logs/runs/tinker_distill] [--out results/distill.json]
"""
import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import summarize as S  # noqa: E402
from voi_bench.schema import load_tasks  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
TINKER = {"prefill": 0.58, "sample": 1.44}
HAIKU = {"prefill": 0.10, "sample": 0.50}
PAIRS = [("base_lfr3", "base_none"), ("distilled_none", "base_none"), ("distilled_none", "base_lfr3"),
         ("control_none", "base_none"), ("distilled_none", "control_none"),
         ("distilled36_none", "base_none"), ("distilled36_none", "base_lfr3"), ("distilled36_none", "distilled_none"),
         ("control36_none", "base_none"), ("distilled36_none", "control36_none"),
         ("haiku_lfr3", "haiku_none"), ("distilled_none", "haiku_none"), ("distilled36_none", "haiku_none")]
DSEEDS = ["distilled36_none", "distilled36_s1_none", "distilled36_s2_none"]   # seed 0 = the first 36-step run
PSEEDS = ["placebo36_s0_none", "placebo36_s1_none", "placebo36_s2_none"]
TABLES = {"claude-haiku-5.5": "skill_table_original_harness_haiku.txt",
          "claude-sonnet-5.5": "skill_table_original_harness_sonnet.txt"}


def pool(arms):
    """Per-task mean over seeds of every numeric field (same tasks, same scoring); group/status from the first."""
    out = {}
    for i in arms[0]:
        e = dict(arms[0][i])
        for k, v in e.items():
            if isinstance(v, float) and k != "voi":
                e[k] = sum(a[i][k] for a in arms) / len(arms)
        out[i] = e
    return out


def dynamic_pairs(loaded):
    pairs = []
    for k, d in enumerate(DSEEDS):
        p = PSEEDS[k] if PSEEDS[k] in loaded else PSEEDS[0]
        pairs += [(d, "base_none"), (d, p)]
    pairs += [(p, "base_none") for p in PSEEDS] + [(p, "base_lfr3") for p in PSEEDS]
    pl = "placebo36_pooled" if "placebo36_pooled" in loaded else PSEEDS[0]
    pairs += [("distilled36_pooled", "base_none"), ("distilled36_pooled", "base_lfr3"), ("distilled36_pooled", pl),
              ("distilled36_pooled", "control36_none"), (pl, "base_none"), (pl, "base_lfr3")]
    return [(x, y) for x, y in pairs if x in loaded and y in loaded]


def arm_block(arm, ids):
    n = len(ids)
    return {"n": n, "levels": S.level_ci(arm, ids), "rates": {k: sum(arm[i][k] for i in ids) / n for k in S.RATES}}


def big_models():
    out = {}
    row = re.compile(r"^(none|learned_feedback_r3)\s+(\d+)\s+(\d+)\s+([\d.]+)\s+(?:([+-][\d.]+) \[([+-][\d.]+),([+-][\d.]+)\]\s+)?"
                     r"([\d.]+)\s+([\d.]+)\s+([\d.]+)")
    for model, fname in TABLES.items():
        lines = (REPO / "results" / fname).read_text().splitlines()
        start = next(i for i, l in enumerate(lines) if l.startswith(f"== {model} / eval_hard200"))
        out[model] = {"source": f"results/{fname}"}
        for l in lines[start + 1:]:
            if l.startswith("== "):
                break
            m = row.match(l)
            if m:
                g = m.groups()
                out[model][g[0]] = {"reps": int(g[1]), "n": int(g[2]), "nr": float(g[3]),
                                    "diff_vs_none": [float(x) for x in g[4:7]] if g[4] else None,
                                    "meas": float(g[7]), "stop": float(g[8]), "choice": float(g[9])}
    return out


def curve(run, name, val_tasks, base_point):
    d = run / "train" / name
    if not (d / "checkpoints.json").exists():
        return None
    pts = [{"step": 0, "nr": base_point}]
    for c in json.loads((d / "checkpoints.json").read_text()):
        arm = S.load_arm(d / "val" / f"step{c['step']:03d}.jsonl", val_tasks, TINKER)
        pts.append({"step": c["step"], "nr": S.level_ci(arm, list(arm))["pen"], "path": c["path"],
                    "deleted": bool(c.get("deleted"))})
    metrics = [json.loads(l) for l in open(d / "metrics.jsonl")]
    return {"points": pts, "reverse_kl": [m["reverse_kl_mean"] for m in metrics],
            "rollout_out_tok": [m["rollout_out_tok_mean"] for m in metrics],
            "spend_usd": json.loads((d / "spend.json").read_text())["usd"],
            "finished": "finished" in json.loads((d / "config.json").read_text())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=str(REPO / "logs/runs/tinker_distill"))
    ap.add_argument("--out", default=str(REPO / "results/distill.json"))
    a = ap.parse_args()
    run = Path(a.run)
    out = {"model": "thinkingmachines/Inkling-Small", "skill": "learned_feedback_r3",
           "skill_sha256": "ada2dd1fc6c0e050dcd50de16ef2defe80e4d1951895a52ba56dc6fb88ddfd48",
           "selected": json.loads((run / "selected_checkpoints.json").read_text()), "val_curve": {}, "sets": {},
           "big_models_hard200": big_models()}
    sel36 = run / "selected_checkpoints_s36.json"
    if sel36.exists():
        out["selected_s36"] = json.loads(sel36.read_text())
    val_tasks = {t.task_id: t for t in load_tasks(run / "data/val.jsonl.gz")}
    base_val = S.load_arm(run / "eval_val/base_none/val.jsonl", val_tasks, TINKER)
    skill_val = S.load_arm(run / "eval_val/base_lfr3/val.jsonl", val_tasks, TINKER)
    out["val_reference"] = {"base_none": S.level_ci(base_val, list(base_val))["pen"],
                            "base_lfr3": S.level_ci(skill_val, list(skill_val))["pen"], "n": len(base_val)}
    for name in ("opd_lfr3", "opd_noskill_control", "opd_lfr3_s36", "opd_noskill_control_s36", "opd_lfr3_s36_seed1",
                 "opd_lfr3_s36_seed2", "opd_placebo_s36_seed0", "opd_placebo_s36_seed1", "opd_placebo_s36_seed2"):
        c = curve(run, name, val_tasks, out["val_reference"]["base_none"])
        if c:
            out["val_curve"][name] = c

    def arms(d, fname, extra=()):
        names = ["base_none", "base_lfr3", "distilled_none", "control_none", "control36_none"] + DSEEDS + PSEEDS
        return {**{n: (d / n / f"{fname}.jsonl", TINKER) for n in names}, **dict(extra)}
    haiku = [("haiku_none", (run / "eval_test_haiku/none/test.jsonl", HAIKU)),
             ("haiku_lfr3", (run / "eval_test_haiku/learned_feedback_r3/test.jsonl", HAIKU))]
    hk = run / "eval_heldout_kinds"
    specs = {"heldout_test": (run / "data/test.jsonl.gz", None, arms(run / "eval_test", "test", haiku)),
             "eval_hard200": (REPO / "data/eval_hard200.jsonl.gz", None, arms(run / "eval_hard200", "eval_hard200")),
             "heldout_kinds": (run / "data/heldout_kinds.jsonl.gz", None, arms(hk, "heldout_kinds")),
             "heldout_kinds_iso_real": (run / "data/heldout_kinds.jsonl.gz", "iso_real", arms(hk, "heldout_kinds")),
             "heldout_kinds_invariance": (run / "data/heldout_kinds.jsonl.gz", "invariance", arms(hk, "heldout_kinds"))}
    for key, (tf, family, arm_files) in specs.items():
        tasks = {t.task_id: t for t in load_tasks(tf) if family is None or t.family == family}
        loaded = {}
        for n, (p, prices) in arm_files.items():
            if p.exists():
                arm = S.load_arm(p, tasks, prices, roster=set(tasks))
                if len(arm) == len(tasks):  # only complete arms
                    loaded[n] = arm
        ids = sorted(tasks)
        for tag, seeds in (("distilled36_pooled", DSEEDS), ("placebo36_pooled", PSEEDS)):
            have = [loaded[n] for n in seeds if n in loaded]
            if len(have) > 1:
                loaded[tag] = pool(have)
        block = {"n_tasks": len(ids), "n_groups": len({loaded["base_none"][i]["group"] for i in ids}),
                 "arms": {n: arm_block(v, ids) for n, v in loaded.items()}, "pairs": {}}
        for x, y in PAIRS + dynamic_pairs(loaded):
            if x in loaded and y in loaded and f"{x}-{y}" not in block["pairs"]:
                block["pairs"][f"{x}-{y}"] = S.paired(loaded[x], loaded[y], ids)[0]
        block["seed_spread"] = {}
        for tag, seeds in (("distilled", DSEEDS), ("placebo", PSEEDS)):
            nrs = [block["arms"][n]["levels"]["pen"][0] for n in seeds if n in block["arms"]]
            if nrs:
                m = sum(nrs) / len(nrs)
                sd = (sum((x - m) ** 2 for x in nrs) / (len(nrs) - 1)) ** 0.5 if len(nrs) > 1 else None
                block["seed_spread"][tag] = {"nr_per_seed": nrs, "mean": m, "range": max(nrs) - min(nrs), "sd": sd}
        out["sets"][key] = block
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    print("wrote", a.out)
    for key, b in out["sets"].items():
        print(f"== {key} ({b['n_tasks']} tasks, {b['n_groups']} groups)")
        for n, v in b["arms"].items():
            lv = v["levels"]
            print(f"  {n:17s} NR {lv['pen'][0]:.3f} [{lv['pen'][1]:.3f},{lv['pen'][2]:.3f}]  "
                  + "  ".join(f"{p} {lv[p][0]:.3f}" for p in S.COMPONENTS))
        for n, v in b["pairs"].items():
            print(f"  {n:40s} {v['pen'][0]:+.3f} [{v['pen'][1]:+.3f},{v['pen'][2]:+.3f}]  " + "  ".join(
                f"{c} {v[c][0]:+.3f} [{v[c][1]:+.3f},{v[c][2]:+.3f}]" for c in S.COMPONENTS))
        for tag, v in b["seed_spread"].items():
            print(f"  seeds {tag}: " + ", ".join(f"{x:.3f}" for x in v["nr_per_seed"]) + f"  mean {v['mean']:.3f}"
                  f"  range {v['range']:.3f}" + (f"  sd {v['sd']:.3f}" if v["sd"] is not None else ""))


if __name__ == "__main__":
    main()
