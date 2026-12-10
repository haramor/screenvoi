"""Complete skill x model grid on eval_hard200 (blinded skills): every model x condition, all runs of a cell pooled.

Usage (from the repository root; no API calls):
  python analysis/skill_grid_all_models.py --out-stem results/skill_grid_all [--harness v2b] [--runs logs/runs]

Runs per (model, condition), old and new harness pooled (symlinked duplicates counted once, by real path):
  old harness  llm/skills/<m>/none, llm/skills_rep2/<m>/none (no-skill only: the other conditions there showed the skill
               file name), llm/skills_blind{,_rep2,_rep3}/<m>/<cond>
  v2b harness  llm_v2b/skills_blind{,_rep2,_rep3}, llm_v2b/models_none, llm_v2b/researcher_rep*, llm_v2b/grid_fill
  bundle       researcher rep 1 (episodes.jsonl.gz; scientific framing only, A2 = abstract is left out)
<cond>_rest is merged into <cond>. Only runs holding all 200 tasks are used (others are listed as incomplete).
Abstract-framing, form, ablation and label-visible runs are not part of this grid.

Scoring = skill_table.py (metrics.score_log -> mmol/g -> penalized regret; failed episodes count with their failure
regret). A cell's runs are pooled per task (mean over runs). Normalized regret = sum regret / sum available VOI.
Change vs the same model's pooled no-skill cell: paired bootstrap over linked task groups (hard200: 200 groups),
2,000 resamples, seed 0 (skill_table.paired), 95% percentile CI; the same resamples for every cell. Components:
measure / stop / choice / fail regret, each as a share of available VOI, so they add up to the regret.
"""
import argparse, csv, gzip, json, os, sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import skill_table as S  # noqa: E402  (also puts cwd, the harness copy, on sys.path)

SNAME = "eval_hard200"
MODELS = ["claude-haiku-5.5", "claude-sonnet-5.5", "deepseek-v4.1-flash-1017", "gpt-6-luna", "kimi-k3.1-pro",
          "qwen4-35b-a3b", "gpt-6.2-sol", "qwen3-14b", "qwen3-8b", "qwen3-32b"]
CONDS = ["none", "placebo", "textbook", "model_gpt-6.2-sol", "model_claude-sonnet-5.5", "model_gemini-4-hydrogen",
         "agent_specific", "expert_procedure", "learned_feedback_r3", "learned_nofeedback_r3", "researcher"]
ROOTS = [("old", "llm/skills", True), ("old", "llm/skills_rep2", True), ("old", "llm/skills_blind", False),
         ("old", "llm/skills_blind_rep2", False), ("old", "llm/skills_blind_rep3", False),
         ("v2b", "llm_v2b/skills_blind", False), ("v2b", "llm_v2b/skills_blind_rep2", False),
         ("v2b", "llm_v2b/skills_blind_rep3", False), ("v2b", "llm_v2b/models_none", False),
         ("v2b", "llm_v2b/researcher_rep3", False), ("v2b", "llm_v2b/researcher_rep4", False),
         ("v2b", "llm_v2b/grid_fill", False), ("v2b", "llm_v2b/grid_fill_rep2", False),
         ("v2b", "llm_v2b/parley", False)]
# Runs through MIT Parley are used only for models whose Parley no-skill run matched the direct run (GPT-6.2: 0.073 vs
# 0.003, the gap is one empty reply). Parley drops reasoning effort for GPT-6 Luna (0.912 vs 0.160) and runs Sonnet with
# different thinking (0.214 vs 0.273-0.298), so those Parley runs are kept out of the pooled cells.
PARLEY_MODELS = {"gpt-6.2-sol"}
BUNDLE_EXP = {"claude-haiku-5.5": "A1", "deepseek-v4.1-flash-1017": "A3", "gpt-6-luna": "A3", "qwen4-35b-a3b": "A3",
              "kimi-k3.1-pro": "A4", "claude-sonnet-5.5": "A5"}
KEYS = ("pen",) + S.COMPONENTS
NOTES = """
Notes:
- Qwen3 8B / 14B / 32B cells (all old harness, local vLLM) are NOT interpretable as skill effects: every failed episode is a
  900 s time_limit (z = 0-turn) caused by vLLM serving load (18-24 concurrent requests per server, ~20 tok/s per stream,
  ~4.5k thinking tokens per turn); the failure rate follows which conditions shared a server, and failure regret
  dominates the totals.
- Qwen4 failures (OpenRouter) are model behaviour under the shared caps (20-turn python loops without choose, 16,384-token
  reasoning runaways), 0-4.5% per run; they still weigh heavily in its regret (fail column).
- Old-harness and v2b runs are pooled per cell (the harness change did not change skill effects on Haiku); the
  runs column shows the mix. Non-Haiku cells mostly hold 1 run, so their CIs reflect task sampling only, not run-to-run
  variation (Haiku per-run spread of a skill effect is ~0.1 on hard200).
"""


def raw_stats(paths):
    """episodes, failed, 0-turn failures and usage.cost of one run (main|rest, rest replacing main per task)."""
    recs = {}
    for p in paths:
        if os.path.isfile(p):
            for line in open(p):
                g = json.loads(line)
                recs[g["task_id"]] = g
    failed = sum(g["status"] != "completed" for g in recs.values())
    zero = sum(g["status"] != "completed" and g.get("turns", 0) == 0 for g in recs.values())
    cost = sum(((g.get("usage") or {}).get("cost") or 0) for p in paths if os.path.isfile(p)
               for g in map(json.loads, open(p)))
    return len(recs), failed, zero, cost, Counter(g["status"] for g in recs.values() if g["status"] != "completed")


def collect(runs_root, bundles, harness="all"):
    """{(model, cond): [run dict]}; run = {tag, path, recs (scored), n, failed, zero, usd, statuses}.
    harness="v2b" keeps only v2b runs and the bundled runs, so every change is against a no-skill baseline run on the
    same harness as the skill runs."""
    cells, seen, incomplete = defaultdict(list), set(), []
    for tag, root, none_only in ROOTS:
        if harness == "v2b" and tag != "v2b":
            continue
        for m in MODELS:
            if root.endswith("/parley") and m not in PARLEY_MODELS:
                continue
            for c in CONDS:
                if none_only and c != "none":
                    continue
                d = os.path.join(runs_root, root, m, c)
                main = os.path.join(d, SNAME + ".jsonl")
                if not os.path.isfile(main):
                    continue
                real = os.path.realpath(main)
                if real in seen:
                    continue
                seen.add(real)
                rest = os.path.join(runs_root, root, m, c + "_rest", SNAME + ".jsonl")
                n, failed, zero, usd, st = raw_stats([main, rest])
                run = {"tag": tag, "path": f"{root}/{m}/{c}", "n": n, "failed": failed, "zero": zero, "usd": usd,
                       "statuses": st}
                if n < 200:
                    incomplete.append(run)
                    continue
                run["recs"] = S.load_run(main + ("|" + rest if os.path.isfile(rest) else ""), SNAME, m)
                cells[(m, c)].append(run)
    for bundle in bundles:
        T = S.tasks(SNAME)
        per = defaultdict(dict)
        raw = defaultdict(dict)
        with gzip.open(os.path.join(bundle, "episodes.jsonl.gz"), "rt") as f:
            for line in f:
                g = json.loads(line)
                if g["task_set"] != SNAME or g["experiment"] == "A2":
                    continue
                m = g["model"].split("/", 1)[1]
                if BUNDLE_EXP.get(m) != g["experiment"]:
                    continue
                per[m][g["task_id"]] = S.episode(T[g["task_id"]], g, S.PRICES[m])
                raw[m][g["task_id"]] = g
        for m, recs in per.items():
            gs = raw[m].values()
            run = {"tag": "bundle", "path": f"{os.path.basename(bundle.rstrip('/'))}/{BUNDLE_EXP[m]}", "n": len(recs),
                   "failed": sum(g["status"] != "completed" for g in gs),
                   "zero": sum(g["status"] != "completed" and g.get("turns", 0) == 0 for g in gs),
                   "usd": sum(((g.get("usage") or {}).get("cost") or 0) for g in gs),
                   "statuses": Counter(g["status"] for g in gs if g["status"] != "completed"), "recs": recs}
            (cells[(m, "researcher")] if len(recs) >= 200 else incomplete).append(run)
    return cells, incomplete


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default=os.path.join(S.ROOT, "logs", "runs"), help="runs root (holds llm/ and llm_v2b/)")
    ap.add_argument("--bundle", nargs="*", default=S.BUNDLES,
                    help="the researcher-skill bundles (rep-1 format)")
    ap.add_argument("--harness", choices=["all", "v2b"], default="all",
                    help="v2b: only v2b runs + bundles (same-harness baselines)")
    ap.add_argument("--out-stem", required=True, help="output path without extension (.txt and .csv are written)")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    cells, incomplete = collect(a.runs, a.bundle, a.harness)
    ids_all = sorted(S.tasks(SNAME))
    rows, lines = [], []
    P = lines.append
    P(f"== Skill x model grid, {SNAME} (blinded skills), "
      + ("all runs per cell pooled per task" if a.harness == "all" else
         "v2b runs and the bundled runs only (no-skill baseline from the same harness), pooled per task"))
    P(f"   change = regret(skill) - regret(none) of the same model; 95% paired bootstrap CI over linked task groups "
      f"({a.n_boot} resamples, seed {a.seed}).")
    P("   components: change in measure / stop / choice / fail regret (shares of available VOI; they add up to the change).")
    P("   runs: number of 200-episode runs pooled (o = old harness, v = v2b, b = bundle); failed = failed episodes "
      "over all runs (z = of which 0-turn, i.e. no model reply); $ = usage.cost summed over runs.")
    for m in MODELS:
        if (m, "none") not in cells:
            P(f"\n{m}: no complete no-skill run")
            continue
        none_cell, _ = S.pool([r["recs"] for r in cells[(m, "none")]])
        P(f"\n{m}")
        P(f"  {'condition':25s} {'runs':>9s} {'regret':>7s}  {'change vs none [95% CI]':>26s}   "
          f"{'measure':>7s} {'stop':>7s} {'choice':>7s} {'fail':>7s}  {'failed':>13s} {'$':>7s}")
        for c in CONDS:
            runs = cells.get((m, c), [])
            if not runs:
                P(f"  {c:25s} {'MISSING':>9s}")
                rows.append({"model": m, "condition": c, "runs": 0})
                continue
            cell, _ = S.pool([r["recs"] for r in runs])
            ids = sorted(set(cell) & set(none_cell))
            reg = S.nr(cell, ids, SNAME)
            comp_lvl = {k: S.nr(cell, ids, SNAME, k) for k in S.COMPONENTS}
            tags = Counter(r["tag"][0] for r in runs)
            rtxt = f"{len(runs)} ({''.join(f'{v}{k}' for k, v in sorted(tags.items()))})"
            failed, zero = sum(r["failed"] for r in runs), sum(r["zero"] for r in runs)
            usd = sum(r["usd"] for r in runs)
            ftxt = f"{failed}/{200 * len(runs)}" + (f" z{zero}" if zero else "")
            row = {"model": m, "condition": c, "runs": len(runs), "runs_old": tags.get("o", 0),
                   "runs_v2b": tags.get("v", 0), "runs_bundle": tags.get("b", 0), "n_tasks": len(ids),
                   "regret": reg, **{f"{k}_level": v for k, v in comp_lvl.items()},
                   "failed": failed, "zero_turn": zero, "episodes": 200 * len(runs), "usd": usd,
                   "paths": ";".join(r["path"] for r in runs)}
            if c == "none":
                P(f"  {c:25s} {rtxt:>9s} {reg:7.3f}  {'(baseline)':>26s}   "
                  + " ".join(f"{comp_lvl[k]:7.3f}" for k in S.COMPONENTS) + f"  {ftxt:>13s} {usd:7.2f}")
            else:
                res, _, n_units = S.paired(cell, none_cell, ids, SNAME, n_boot=a.n_boot, seed=a.seed, keys=KEYS)
                d = res["pen"]
                sig = "*" if d[1] > 0 or d[2] < 0 else " "
                P(f"  {c:25s} {rtxt:>9s} {reg:7.3f}  {d[0]:+.3f} [{d[1]:+.3f},{d[2]:+.3f}]{sig}  "
                  + " ".join(f"{res[k][0]:+7.3f}" for k in S.COMPONENTS) + f"  {ftxt:>13s} {usd:7.2f}")
                row.update({"delta": d[0], "delta_lo": d[1], "delta_hi": d[2], "n_units": n_units,
                            **{f"d_{k}": res[k][0] for k in S.COMPONENTS},
                            **{f"d_{k}_lo": res[k][1] for k in S.COMPONENTS},
                            **{f"d_{k}_hi": res[k][2] for k in S.COMPONENTS}})
            rows.append(row)
    P("\n   component levels for none are shown in the component columns (measure / stop / choice / fail regret);"
      " * = CI excludes 0.")
    if incomplete:
        P("\nIncomplete runs left out (fewer than 200 tasks):")
        for r in incomplete:
            P(f"  {r['path']:60s} {r['n']}/200")
    missing = [(m, c) for m in MODELS for c in CONDS if not cells.get((m, c))]
    P(f"\nMissing cells ({len(missing)}): " + (", ".join(f"{m}:{c}" for m, c in missing) if missing else "none"))
    P(f"Tasks: {len(ids_all)} in {SNAME}.")
    P(NOTES.rstrip())
    text = "\n".join(lines) + "\n"
    open(a.out_stem + ".txt", "w").write(text)
    fields = (["model", "condition", "runs", "runs_old", "runs_v2b", "runs_bundle", "n_tasks", "regret", "delta",
               "delta_lo", "delta_hi", "n_units"]
              + [f"d_{k}{s}" for k in S.COMPONENTS for s in ("", "_lo", "_hi")]
              + [f"{k}_level" for k in S.COMPONENTS] + ["failed", "zero_turn", "episodes", "usd", "paths"])
    with open(a.out_stem + ".csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.5f}" if isinstance(v, float) else v) for k, v in r.items()})
    print(text)


if __name__ == "__main__":
    main()
