"""How often agents use the Python tool, per model x skill condition, eval_hard200, v2b harness (+ the bundled runs).

Usage (from the repository root; no API calls):
  python analysis/python_tool_usage.py --out results/python_tool_usage.txt [--runs logs/runs]

Cells and runs are exactly those of skill_grid_all_models.collect(harness="v2b"): v2b roots, <cond>_rest replacing
the main run per task, symlinked duplicates counted once, only runs holding all 200 tasks, Parley only for GPT-6.2,
the researcher-skill bundles (experiment per model as in BUNDLE_EXP, A2 left out).

Counted field: log["python_calls"], which agent.run appends to once per executed python tool call (after argument
validation), with "error" (exception, timeout or worker crash) and "error_type". Python calls rejected at
validation, or sent after the episode was over, are not in python_calls; for v2b runs the transcript is
cross-checked (assistant tool_calls named "python") and the difference is reported.

Per cell (episodes of all runs pooled; every episode counts once):
  used   = share of episodes with >= 1 python call
  calls  = mean python calls per episode (all episodes); calls|used = mean over episodes that used python
  err    = share of python calls with error=True
Regret, descriptive only: normalized regret (sum penalized regret / sum available VOI, skill_table scoring) over the
episodes that used python vs those that did not, within each cell; also the failed-episode share of each group.
"""
import argparse, ast, gzip, json, os, sys
from collections import Counter, defaultdict
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import skill_table as S  # noqa: E402
import skill_grid_all_models as G  # noqa: E402

SNAME = G.SNAME
BALANCED = ["claude-haiku-5.5", "deepseek-v4.1-flash-1017", "gpt-6-luna"]
BAL_CONDS = ["none", "placebo", "textbook", "researcher", "model_gpt-6.2-sol", "model_claude-sonnet-5.5",
             "model_gemini-4-hydrogen", "agent_specific", "expert_procedure", "learned_feedback_r3"]


def transcript_python(g):
    """Number of python tool calls the model sent, from the transcript (None if no transcript)."""
    tr = g.get("transcript")
    if tr is None:
        return None
    n = 0
    for m in tr:
        if m.get("role") != "assistant":
            continue
        calls = m.get("tool_calls") or []
        if isinstance(calls, str):
            try:
                calls = ast.literal_eval(calls)
            except (ValueError, SyntaxError):
                calls = []
        n += sum(1 for c in calls if isinstance(c, dict) and c.get("name") == "python")
    return n


def ep_row(task, g, prices):
    pc = g.get("python_calls") or []
    rec = S.episode(task, g, prices)
    return {"n": len(pc), "err": sum(bool(c.get("error")) for c in pc),
            "etypes": Counter(c.get("error_type") for c in pc if c.get("error")),
            "resets": sum(bool(c.get("state_reset")) for c in pc),
            "tr": transcript_python(g), "enabled": g.get("python_enabled"),
            "pen": rec["pen"], "failed": rec["failed"], "voi": S._voi(SNAME, g["task_id"]), "tid": g["task_id"]}


def collect(runs_root, bundles):
    """{(model, cond): [ [episode rows of one run], ... ]}"""
    T = S.tasks(SNAME)
    cells, seen = defaultdict(list), set()
    for tag, root, none_only in G.ROOTS:
        if tag != "v2b":
            continue
        for m in G.MODELS:
            if root.endswith("/parley") and m not in G.PARLEY_MODELS:
                continue
            for c in G.CONDS:
                main = os.path.join(runs_root, root, m, c, SNAME + ".jsonl")
                if not os.path.isfile(main):
                    continue
                real = os.path.realpath(main)
                if real in seen:
                    continue
                seen.add(real)
                recs = {}
                for p in (main, os.path.join(runs_root, root, m, c + "_rest", SNAME + ".jsonl")):
                    if os.path.isfile(p):
                        with open(p) as f:
                            for line in f:
                                g = json.loads(line)
                                recs[g["task_id"]] = g
                if len(recs) < 200:
                    continue
                prices = S.PRICES.get(m, (0, 0))
                cells[(m, c)].append([ep_row(T[t], g, prices) for t, g in recs.items()])
    for bundle in bundles:
        per = defaultdict(dict)
        with gzip.open(os.path.join(bundle, "episodes.jsonl.gz"), "rt") as f:
            for line in f:
                g = json.loads(line)
                if g["task_set"] != SNAME or g["experiment"] == "A2":
                    continue
                m = g["model"].split("/", 1)[1]
                if G.BUNDLE_EXP.get(m) != g["experiment"]:
                    continue
                per[m][g["task_id"]] = ep_row(T[g["task_id"]], g, S.PRICES[m])
        for m, rows in per.items():
            if len(rows) >= 200:
                cells[(m, "researcher")].append(list(rows.values()))
    return cells


def stats(rows):
    n = len(rows)
    used = [r for r in rows if r["n"] > 0]
    unused = [r for r in rows if r["n"] == 0]
    calls = sum(r["n"] for r in rows)
    errs = sum(r["err"] for r in rows)

    def nreg(rs):
        den = sum(r["voi"] for r in rs)
        return sum(r["pen"] for r in rs) / den if rs and den > 1e-12 else float("nan")

    def fr(rs):
        return sum(r["failed"] for r in rs) / len(rs) if rs else float("nan")

    trs = [r for r in rows if r["tr"] is not None]
    return {"n": n, "used": len(used) / n, "n_used": len(used), "calls": calls / n,
            "calls_used": calls / len(used) if used else float("nan"), "n_calls": calls,
            "err": errs / calls if calls else float("nan"), "n_err": errs,
            "reg_used": nreg(used), "reg_unused": nreg(unused), "fail_used": fr(used), "fail_unused": fr(unused),
            "tr_calls": sum(r["tr"] for r in trs), "log_calls_tr": sum(r["n"] for r in trs), "n_tr": len(trs),
            "disabled": sum(r["enabled"] is False for r in rows), "resets": sum(r["resets"] for r in rows),
            "etypes": sum((r["etypes"] for r in rows), Counter())}


def pct(x):
    return "   -  " if x != x else f"{100 * x:5.1f}%"


def num(x, w=5, d=2):
    return " " * (w - 1) + "-" if x != x else f"{x:{w}.{d}f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default=S.RUNS, help="runs root (holds llm_v2b/)")
    ap.add_argument("--bundle", nargs="*", default=S.BUNDLES)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    cells = collect(a.runs, a.bundle)
    st = {k: stats([r for run in v for r in run]) for k, v in cells.items()}
    L = []
    P = L.append
    P(f"== Python tool use, {SNAME}, v2b runs + the researcher-skill bundles (cells as in skill_grid_all_models --harness v2b)")
    P("   field: log['python_calls'] (one entry per executed python call; 'error' flag per call).")
    P("   runs = 200-episode runs pooled; eps = episodes; used = share of episodes with >=1 python call; calls = mean")
    P("   python calls per episode; |used = mean over episodes that used python; err = share of calls that errored.")
    P("   regret (descriptive, not causal): normalized regret over episodes with / without python in the cell;")
    P("   fail = share of those episodes that did not complete.")
    hdr = (f"  {'model':26s} {'condition':24s} {'runs':>4s} {'eps':>5s} {'used':>6s} {'calls':>6s} {'|used':>6s} "
           f"{'err':>6s}   {'reg w/ py':>9s} {'reg w/o':>8s} {'fail w/':>7s} {'fail w/o':>8s}")

    def line(m, c):
        s = st[(m, c)]
        return (f"  {m:26s} {c:24s} {len(cells[(m, c)]):4d} {s['n']:5d} {pct(s['used'])} {num(s['calls'], 6)} "
                f"{num(s['calls_used'], 6, 1)} {pct(s['err'])}   {num(s['reg_used'], 9, 3)} {num(s['reg_unused'], 8, 3)} "
                f"{pct(s['fail_used']):>7s} {pct(s['fail_unused']):>8s}")

    P("\n-- No skill, every model with a complete v2b no-skill run")
    P(hdr)
    for m in G.MODELS:
        if (m, "none") in st:
            P(line(m, "none"))
    P("\n-- Balanced set (" + ", ".join(BALANCED) + "), every condition of skill_grid_mean.py")
    P(hdr)
    for m in BALANCED:
        for c in BAL_CONDS:
            if (m, c) in st:
                P(line(m, c))
        P("")
    P("-- Balanced set, unweighted mean over the three models (cells missing for a model are left out of its mean)")
    P(f"  {'condition':24s} {'models':>6s} {'used':>6s} {'calls':>6s} {'err (pooled calls)':>19s}   "
      f"{'reg w/ py':>9s} {'reg w/o':>8s}")
    for c in BAL_CONDS:
        ss = [st[(m, c)] for m in BALANCED if (m, c) in st]
        if not ss:
            continue
        mean = lambda k: sum(s[k] for s in ss) / len(ss)  # noqa: E731
        nanmean = lambda k: (lambda v: sum(v) / len(v) if v else float("nan"))(  # noqa: E731
            [s[k] for s in ss if s[k] == s[k]])
        nc = sum(s["n_calls"] for s in ss)
        P(f"  {c:24s} {len(ss):6d} {pct(mean('used'))} {num(mean('calls'), 6)} "
          f"{pct(sum(s['n_err'] for s in ss) / nc if nc else float('nan')):>19s}   "
          f"{num(nanmean('reg_used'), 9, 3)} {num(nanmean('reg_unused'), 8, 3)}")
    rest = [k for k in sorted(st) if not (k[1] == "none" or (k[0] in BALANCED and k[1] in BAL_CONDS))]
    if rest:
        P("\n-- Other complete v2b cells")
        P(hdr)
        for m, c in rest:
            P(line(m, c))

    P("\n-- Data checks")
    tot = Counter()
    for s in st.values():
        tot.update({k: s[k] for k in ("n", "n_calls", "n_err", "tr_calls", "log_calls_tr", "n_tr", "disabled", "resets")})
        tot.update(s["etypes"])
    P(f"  episodes {tot['n']}, python calls {tot['n_calls']}, errored {tot['n_err']}, state resets {tot['resets']}, "
      f"episodes with python_enabled=False: {tot['disabled']}")
    P("  error types: " + ", ".join(f"{k}={v}" for k, v in
                                    sorted(((k, v) for k, v in tot.items() if k not in
                                            ("n", "n_calls", "n_err", "tr_calls", "log_calls_tr", "n_tr",
                                             "disabled", "resets")), key=lambda kv: -kv[1])))
    P(f"  transcript cross-check ({tot['n_tr']} episodes with a transcript; bundles have none): python tool calls "
      f"sent {tot['tr_calls']}, logged in python_calls {tot['log_calls_tr']} (difference = calls rejected at "
      f"validation or sent after the episode ended)")
    for k, s in sorted(st.items()):
        if s["n_tr"] and s["tr_calls"] != s["log_calls_tr"]:
            P(f"    {k[0]} / {k[1]}: sent {s['tr_calls']}, logged {s['log_calls_tr']}")
    P("  runs per cell: " + "; ".join(f"{m}/{c}={len(v)}" for (m, c), v in sorted(cells.items())))
    out = "\n".join(L) + "\n"
    with open(a.out, "w") as f:
        f.write(out)
    print(out)


if __name__ == "__main__":
    main()
