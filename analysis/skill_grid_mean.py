"""Skill effects averaged over a balanced set of models (every model has every skill), eval_hard200, v2b harness.

Usage (from the repository root; no API calls):
  python analysis/skill_grid_mean.py --out-stem results/skill_grid_mean [--runs logs/runs]

Why a balanced set: the full grid is incomplete, and averaging each skill over "the models it was run on" would
compare skills on different models. Claude Haiku 5.5, DeepSeek V4.1 Flash and GPT-6 Luna have all nine skills below
(Haiku has no learned-without-feedback cell, so that skill is left out of the average).

Per model: change = normalized regret(skill) - normalized regret(none), runs pooled per task, exactly as in
skill_grid_all_models.py. Mean over models = unweighted mean of the per-model changes. 95% CI: the same 2,000
bootstrap resamples of the 200 linked task groups for every model (skill_table.paired, seed 0), so the mean's CI
keeps the pairing across models. Components (measure / stop / choice / fail) are averaged the same way;
"no_fail" = change in regret with failure regret left out (pen - fail).
"""
import argparse, csv, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import skill_table as S  # noqa: E402
import skill_grid_all_models as G  # noqa: E402

MODELS = ["claude-haiku-5.5", "deepseek-v4.1-flash-1017", "gpt-6-luna"]
CONDS = ["placebo", "textbook", "researcher", "model_gpt-6.2-sol", "model_claude-sonnet-5.5",
         "model_gemini-4-hydrogen", "agent_specific", "expert_procedure", "learned_feedback_r3"]
KEYS = ("pen",) + S.COMPONENTS + ("meas_cont", "meas_pick")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default=S.RUNS, help="runs root (holds llm_v2b/)")
    ap.add_argument("--bundle", nargs="*", default=S.BUNDLES)
    ap.add_argument("--out-stem", required=True)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    cells, _ = G.collect(a.runs, a.bundle, "v2b")
    pooled = {k: S.pool([r["recs"] for r in v])[0] for k, v in cells.items()}
    lines, rows, keep = [], [], {}
    P = lines.append
    P(f"== Skill effects averaged over {len(MODELS)} models with every skill: " + ", ".join(MODELS))
    P(f"   eval_hard200, v2b runs; change vs the same model's no-skill runs; mean over models; 95% CI from "
      f"{a.n_boot} paired resamples of the 200 task groups shared by all models (seed {a.seed}).")
    P("   runs per cell: " + ", ".join(f"{m} none={len(cells[(m, 'none')])}" for m in MODELS))
    P(f"\n  {'condition':25s} {'mean change [95% CI]':>26s}  {'no-fail':>7s} {'measure':>7s} {'stop':>7s} "
      f"{'choice':>7s} {'fail':>7s}   per model ({', '.join(m.split('-')[0] for m in MODELS)})")
    for c in CONDS:
        draws, points, per_model = {k: [] for k in KEYS}, {k: [] for k in KEYS}, []
        for m in MODELS:
            cell, none = pooled[(m, c)], pooled[(m, "none")]
            ids = sorted(set(cell) & set(none))
            assert len(ids) == 200, (m, c, len(ids))
            res, dr, _ = S.paired(cell, none, ids, G.SNAME, n_boot=a.n_boot, seed=a.seed, keys=KEYS)
            for k in KEYS:
                draws[k].append(dr[k])
                points[k].append(res[k][0])
            per_model.append(res["pen"][0])
        out = {}
        for k in KEYS:
            d = np.mean(draws[k], axis=0)
            out[k] = (float(np.mean(points[k])), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)))
        nf = np.mean(draws["pen"], axis=0) - np.mean(draws["fail"], axis=0)
        out["no_fail"] = (out["pen"][0] - out["fail"][0], float(np.percentile(nf, 2.5)), float(np.percentile(nf, 97.5)))
        sig = "*" if out["pen"][1] > 0 or out["pen"][2] < 0 else " "
        P(f"  {c:25s} {out['pen'][0]:+.3f} [{out['pen'][1]:+.3f},{out['pen'][2]:+.3f}]{sig}  "
          f"{out['no_fail'][0]:+7.3f} " + " ".join(f"{out[k][0]:+7.3f}" for k in S.COMPONENTS)
          + "   " + " ".join(f"{x:+.3f}" for x in per_model))
        row = {"condition": c}
        for k in ("pen", "no_fail") + S.COMPONENTS + ("meas_cont", "meas_pick"):
            row.update({f"{k}": out[k][0], f"{k}_lo": out[k][1], f"{k}_hi": out[k][2]})
        row.update({f"model_{m}": x for m, x in zip(MODELS, per_model)})
        rows.append(row)
        keep[c] = ({k: np.mean(draws[k], axis=0) for k in KEYS}, {k: out[k][0] for k in KEYS})
    P("\n  What-to-measure regret split (mean over models; levels are normalized regret, changes vs no skill with 95% CI):")
    P("    continued = measured when stopping was optimal (possible only on the tasks with measurement costs);")
    P("    picked worse = took a measurement worth less than the best available one.")
    P(f"  {'condition':25s} {'measure':>8s} {'continued':>10s} {'picked worse':>13s}   "
      f"{'change continued [95% CI]':>27s}   {'change picked worse [95% CI]':>29s}")
    for c in ["none"] + CONDS:
        lv = {k: np.mean([S.nr(pooled[(m, c)], sorted(pooled[(m, c)]), G.SNAME, k) for m in MODELS])
              for k in ("meas", "meas_cont", "meas_pick")}
        ch = ""
        if c != "none":
            cd, cp = keep[c]
            parts = []
            for k in ("meas_cont", "meas_pick"):
                t = (cp[k], float(np.percentile(cd[k], 2.5)), float(np.percentile(cd[k], 97.5)))
                sig = "*" if t[1] > 0 or t[2] < 0 else " "
                parts.append(f"{t[0]:+.3f} [{t[1]:+.3f},{t[2]:+.3f}]{sig}")
            ch = f"{parts[0]:>27s}   {parts[1]:>29s}"
        P(f"  {c:25s} {lv['meas']:8.3f} {lv['meas_cont']:10.3f} {lv['meas_pick']:13.3f}   {ch}")
        if c != "none":
            rows[CONDS.index(c)].update({f"level_{k}": v for k, v in lv.items()})
        else:
            none_levels = lv
    P("\n  Each skill minus the expert procedure (mean over the same models; positive = the expert procedure helps more):")
    P(f"  {'condition':25s} {'total [95% CI]':>26s}   {'measure [95% CI]':>26s}   {'  of which: continued [95% CI]':>28s}"
      f"   {'picked worse [95% CI]':>26s}")
    ed, ep = keep["expert_procedure"]
    for c in CONDS:
        if c == "expert_procedure":
            continue
        cd, cp = keep[c]
        txt = []
        for k in ("pen", "meas", "meas_cont", "meas_pick"):
            d = cd[k] - ed[k]
            t = (cp[k] - ep[k], float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)))
            sig = "*" if t[1] > 0 or t[2] < 0 else " "
            txt.append(f"{t[0]:+.3f} [{t[1]:+.3f},{t[2]:+.3f}]{sig}")
            for n, v in zip(("", "_lo", "_hi"), t):
                rows[CONDS.index(c)][f"minus_expert_{k}{n}"] = v
        P(f"  {c:25s} " + "   ".join(f"{t:>26s}" for t in txt))
    P("\n   * = CI excludes 0. no-fail = change with failure regret left out (DeepSeek's no-skill runs contain one failed "
      "episode, worth -0.083 in every DeepSeek change, i.e. -0.028 in the mean).")
    open(a.out_stem + ".txt", "w").write("\n".join(lines) + "\n")
    with open(a.out_stem + ".csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
