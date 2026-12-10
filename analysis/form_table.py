"""Form-vs-content 2x2 on v2b hard200 (Haiku 5.5): content {researcher, agent_specific} x form {as written, rewritten}.
New cells: form_researcher_steps (researcher advice as explicit steps), form_agent_specific_principles (handwritten
skill as principles only); see scripts/skills/form_rewrite.py. No API calls.

Usage (from the repository root):
  python analysis/form_table.py [--runs logs/runs/llm_v2b] [--researcher-reps rep3 rep4] [--form-roots form form_rep2 form_rep3]

Every condition is pooled per task over its reps (as skill_table.py): none / placebo / agent_specific over the grid
roots skills_blind{,_rep2,_rep3}; the new cells over --form-roots; researcher over the rep-1 bundle, the rep-2 bundle
(--extra-bundles) and the researcher_<rep> roots. All differences: paired, 95% percentile bootstrap,
2,000 resamples of linked groups (hard200: one task per group), seed 0, same resamples for every row.
Components: meas / stop / choice (fail = 0 when every episode completes) of the difference.
Interaction (descriptive): within agent_specific, steps - principles = agent_specific - form_agent_specific_principles;
within researcher, steps - as written = form_researcher_steps - researcher; DiD = first - second (same resamples).
"""
import argparse, gzip, json, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import skill_table as S  # noqa: E402

MODEL, SN = "claude-haiku-5.5", "eval_hard200"
GRID = ["skills_blind", "skills_blind_rep2", "skills_blind_rep3"]
KEYS = ("pen", "meas", "stop", "choice", "fail")


def researcher(bundle, experiment, sname):
    """{task: rec} for the Haiku episodes of one experiment in a bundle (episodes.jsonl.gz)."""
    T, prices = S.tasks(sname), S.PRICES[MODEL]
    out = {}
    with gzip.open(os.path.join(bundle, "episodes.jsonl.gz"), "rt") as f:
        for line in f:
            g = json.loads(line)
            if g["experiment"] == experiment and g["task_set"] == sname and g["model"].endswith("/" + MODEL):
                out[g["task_id"]] = S.episode(T[g["task_id"]], g, prices)
    return out


def ours(runs, roots, sname):
    """{condition: [per-rep {task: rec}]} for every condition in these roots (<cond>_rest merged)."""
    cells = S.find_cells([os.path.join(runs, r) for r in roots])[(MODEL, sname)]
    return {c: [S.load_run(p, sname, MODEL) for p in paths] for c, paths in cells.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default=os.path.join(S.RUNS, "llm_v2b"))
    ap.add_argument("--bundle", default=S.BUNDLES[0])
    ap.add_argument("--researcher-reps", nargs="*", default=["rep3", "rep4"])
    ap.add_argument("--form-roots", nargs="*", default=["form", "form_rep2", "form_rep3"])
    ap.add_argument("--extra-bundles", nargs="*", default=S.BUNDLES[1:],
                    help="more researcher bundles in the bundle format (experiment A1, Haiku, eval_hard200)")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    kw = dict(unit="group", n_boot=a.boot, seed=a.seed, keys=KEYS)
    n_tasks = len(S.tasks(SN))

    grid = ours(a.runs, GRID, SN)
    form = ours(a.runs, a.form_roots, SN)
    reps = {c: grid[c] for c in ("none", "placebo", "agent_specific")}
    reps["form_agent_specific_principles"] = form["form_agent_specific_principles"]
    reps["form_researcher_steps"] = form["form_researcher_steps"]
    rres = [researcher(a.bundle, "A1", SN)] + [researcher(b, "A1", SN) for b in a.extra_bundles] + [ours(a.runs, [f"researcher_{r}"], SN)["researcher"][0]
                                                  for r in a.researcher_reps]
    reps["researcher"] = rres
    rep_names = {"none": GRID, "placebo": GRID, "agent_specific": GRID, "form_agent_specific_principles": a.form_roots,
                 "form_researcher_steps": a.form_roots,
                 "researcher": ["rep1 (bundle)"] + [f"{os.path.basename(b)} (bundle)" for b in a.extra_bundles] + [f"researcher_{r}" for r in a.researcher_reps]}
    cell = {}
    for c, rs in reps.items():
        for x in rs:
            assert len(x) == n_tasks, (c, len(x))
        cell[c], _ = S.pool(rs)
    ids = sorted(set.intersection(*(set(v) for v in cell.values())))
    assert len(ids) == n_tasks

    print(f"# {MODEL} / {SN}: {len(ids)} tasks, {len({S.unit_of(SN, i, 'group') for i in ids})} groups; "
          f"bootstrap {a.boot} resamples of groups, seed {a.seed}; reps pooled per task")
    print("\n== conditions: normalized regret (pooled), per rep, failed episodes, regret shares meas/stop/choice/fail")
    for c in ["none", "placebo", "researcher", "form_researcher_steps", "agent_specific", "form_agent_specific_principles"]:
        per = " / ".join(f"{S.nr(x, ids, SN):.3f}" for x in reps[c])
        fails = sum(int(x[i]["failed"]) for x in reps[c] for i in ids)
        shares = "/".join(f"{S.nr(cell[c], ids, SN, k):.3f}" for k in S.COMPONENTS)
        print(f"{c:32s} {S.nr(cell[c], ids, SN):.3f}  reps ({len(reps[c])}: {', '.join(rep_names[c])}) {per}  "
              f"failed {fails}  shares {shares}")

    def row(lab, x, y):
        r, d, _ = S.paired(cell[x], cell[y], ids, SN, **kw)
        print(f"{lab:52s} {S.fmt(r['pen']):>26s}  meas {S.fmt(r['meas'])}  stop {S.fmt(r['stop'])}  "
              f"choice {S.fmt(r['choice'])}" + (f"  fail {S.fmt(r['fail'])}" if abs(r['fail'][0]) > 1e-9 else ""))
        return d

    print("\n== paired differences in normalized regret (negative = new/first cell better) [95% CI], with components")
    for new, orig in [("form_researcher_steps", "researcher"), ("form_agent_specific_principles", "agent_specific")]:
        print(f"-- {new}")
        row(f"{new} - none", new, "none")
        row(f"{new} - placebo", new, "placebo")
        row(f"{new} - {orig} (as written)", new, orig)
    print("-- as-written cells and placebo (reference)")
    for c in ["researcher", "agent_specific", "placebo"]:
        row(f"{c} - none", c, "none")
    row("researcher - placebo", "researcher", "placebo")
    row("agent_specific - placebo", "agent_specific", "placebo")

    print("\n== 2x2 interaction (descriptive; same resamples)")
    d1 = row("agent_specific: steps - principles (as written - form)", "agent_specific", "form_agent_specific_principles")
    d2 = row("researcher: steps - as written (form - as written)", "form_researcher_steps", "researcher")
    did = d1["pen"] - d2["pen"]
    import numpy as np
    p1 = S.nr(cell["agent_specific"], ids, SN) - S.nr(cell["form_agent_specific_principles"], ids, SN)
    p2 = S.nr(cell["form_researcher_steps"], ids, SN) - S.nr(cell["researcher"], ids, SN)
    print(f"{'DiD = (agent_specific steps-principles) - (researcher steps-as written)':52s} "
          f"{p1 - p2:+.3f} [{np.percentile(did, 2.5):+.3f},{np.percentile(did, 97.5):+.3f}]")
    print("Cell means (rows content, columns form): " +
          f"agent_specific: steps {S.nr(cell['agent_specific'], ids, SN):.3f}, principles "
          f"{S.nr(cell['form_agent_specific_principles'], ids, SN):.3f}; researcher: steps "
          f"{S.nr(cell['form_researcher_steps'], ids, SN):.3f}, principles (as written) {S.nr(cell['researcher'], ids, SN):.3f}")

    print("\n== new cells, each rep vs none (pooled)")
    for c in ["form_researcher_steps", "form_agent_specific_principles"]:
        for root, x in zip(rep_names[c], reps[c]):
            r, _, _ = S.paired(x, cell["none"], ids, SN, **kw)
            print(f"{c:32s} {root:10s} regret {S.nr(x, ids, SN):.3f}  vs none {S.fmt(r['pen'])}")

    print("\n== difference vs none by hard_kind (normalized within the subset)")
    subsets = S.subset_values(SN, "hard_kind")
    print(f"{'condition':32s} " + " ".join(f"{str(k)[:14] + ' (n=' + str(len(v)) + ')':>24s}" for k, v in subsets.items()))
    for c in ["researcher", "form_researcher_steps", "agent_specific", "form_agent_specific_principles", "placebo"]:
        cols = []
        for k, tids in subsets.items():
            sub = sorted(set(tids) & set(ids))
            r, _, _ = S.paired(cell[c], cell["none"], sub, SN, unit="group", n_boot=a.boot, seed=a.seed)
            cols.append(S.fmt(r["pen"]))
        print(f"{c:32s} " + " ".join(f"{x:>24s}" for x in cols))


if __name__ == "__main__":
    main()
