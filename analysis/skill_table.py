"""Skill-study table: normalized regret per model, condition and task set, with a paired bootstrap of the
difference from the no-skill condition on the same tasks, the regret decomposition and measuring rates.

Usage (from the repository root):
  python analysis/skill_table.py <runs root> [<runs root> ...] [--unit group|task] [--by hard_kind] [--components]

Each root is laid out <root>/<model>/<condition>/<set>.jsonl.
- A <condition>_rest directory (tasks rerun after a run stopped at its spending cap) is merged into <condition>.
- Several roots holding the same model/condition/set are repeats. They are pooled per task (mean over the repeats
  that have the task) before bootstrapping.
- --unit group (default) resamples whole linked groups (task.group_id), because linked tasks are not independent.
  eval_hard200 has one task per group, so both units coincide there.
- Normalized regret = sum(penalized regret) / sum(available VOI) over the tasks.
  Components: meas + stop + choice + fail = penalized regret per episode, where `fail` is the part of an
  incomplete episode's failure regret beyond its measuring regret (0 when every episode completes).
"""
import argparse, json, os, re, sys
from collections import defaultdict
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from voi_bench import metrics as M
from voi_bench import oracle as O
from voi_bench.schema import load_tasks
from common_units import scale, to_mmol  # noqa: E402  (scores in mmol/g)

RUNS = os.path.join(ROOT, "logs", "runs")
BUNDLES = [os.path.join(ROOT, "logs", "bundles", b) for b in ("researcher_20261208", "researcher_20261209_rep2")]

SETS = {"eval_test300": os.path.join(ROOT, "data/eval_test300.jsonl.gz"),
        "eval_hard200": os.path.join(ROOT, "data/eval_hard200.jsonl.gz")}
PRICES = {"claude-haiku-5.5": (0.1, 0.5), "claude-sonnet-5.5": (2, 10), "claude-opus-5.5": (4, 20),
          "gemini-4-hydrogen": (1.5, 7.5), "gpt-6.2-sol": (2, 10), "glm-5.4": (1.4, 4.4),
          "kimi-k3.1-pro": (0.253, 8.1), "gpt-6-luna": (0.1, 0.5), "qwen4-35b-a3b": (0.06, 0.36),
          "deepseek-v4.1-flash-1017": (0.02, 0.2)}
COMPONENTS = ("meas", "stop", "choice", "fail")
FIELDS = ("pen",) + COMPONENTS + ("meas_cont", "meas_pick", "failed", "measured", "usd")
# meas = meas_cont + meas_pick (measure_split): loss from measuring when stopping was optimal, and loss from
# picking a worse measurement than the best one available.

_TASKS = {}
EXCLUDE = None  # compiled regex of task ids to leave out (sensitivity analyses), set by --exclude


def tasks(sname):
    if sname not in _TASKS:
        _TASKS[sname] = {t.task_id: t for t in load_tasks(SETS[sname])}
    return _TASKS[sname]


def measure_split(task, log):
    """Split the what-to-measure regret of one episode (native units). At each measurement step metrics.py charges
    V(s,k) - Q(s,k,a). With Q* = max over all measurements of Q(s,k,.), that equals
      [V(s,k) - Q*]      continuing when stopping was optimal (> 0 only if stopping beats every measurement,
                         which needs a measurement cost), plus
      [Q* - Q(s,k,a)]    picking a worse measurement than the best one available.
    Replays the log exactly as metrics._score_log does."""
    Mo = O.Model.from_task(task)
    s, k = Mo.prior(task), task.budget
    cont = pick = 0.0
    for act in log.get("actions", []):
        cid = task.candidate(act["candidate"]).id
        if act["type"] == "measure" and k > 0:
            a = Mo.action_index(cid, act.get("condition"))
            q_best = max(Mo.q(s, k, b) for b in range(len(Mo.actions)))
            cont += Mo.value(s, k) - q_best
            pick += q_best - Mo.q(s, k, a)
            s, k = Mo.update(s, a, act["observed"]), k - 1
        elif act["type"] == "choose":
            break
    return cont, pick


def episode(task, log, prices):
    s = to_mmol(M.score_log(task, log), task)
    cont, pick = measure_split(task, log)
    f = s["unit_scale"]
    assert abs((cont + pick) * f - s["measure_regret"]) < 1e-6, (task.task_id, cont, pick, s["measure_regret"])
    pen = M.penalized_regret(s)
    done = s["regret"] == s["regret"]
    rec = {"pen": pen, "meas": s["measure_regret"], "meas_cont": cont * f, "meas_pick": pick * f,
           "stop": s["stop_regret"] if done else 0.0, "choice": s["choice_regret"] if done else 0.0,
           "fail": 0.0 if done else pen - s["measure_regret"], "failed": float(not done),
           "measured": float(len(s["measured"]) > 0),
           "usd": (log["token_usage"]["input"] * prices[0] + log["token_usage"]["output"] * prices[1]) / 1e6}
    return rec


def load_run(path, sname, model):
    """path may be "<main>|<rest>": <cond>_rest holds tasks rerun after the main run stopped at its --max-usd cap
    (same settings); its records replace the main run's for those tasks."""
    if "|" in path:
        main, rest = path.split("|")
        out = load_run(main, sname, model)
        out.update(load_run(rest, sname, model))
        return out
    T, prices = tasks(sname), PRICES.get(model, (0, 0))
    out = {}
    for line in open(path):
        g = json.loads(line)
        if EXCLUDE is not None and EXCLUDE.search(g["task_id"]):
            continue
        out[g["task_id"]] = episode(T[g["task_id"]], g, prices)
    return out


def pool(runs):
    """Mean over repeats per task; also returns the number of repeats per task."""
    acc = defaultdict(list)
    for run in runs:
        for tid, rec in run.items():
            acc[tid].append(rec)
    return ({tid: {k: sum(r[k] for r in rs) / len(rs) for k in FIELDS} for tid, rs in acc.items()},
            {tid: len(rs) for tid, rs in acc.items()})


def find_cells(roots):
    """{(model, set): {condition: [paths over roots]}}"""
    cells = defaultdict(lambda: defaultdict(list))
    for root in roots:
        for model in sorted(os.listdir(root)):
            mdir = os.path.join(root, model)
            if not os.path.isdir(mdir):
                continue
            for c in sorted(os.listdir(mdir)):
                if c.endswith("_rest"):  # merged into <cond> below
                    continue
                for sname in SETS:
                    p = os.path.join(mdir, c, sname + ".jsonl")
                    if os.path.isfile(p):
                        rest = os.path.join(mdir, c + "_rest", sname + ".jsonl")
                        cells[(model, sname)][c].append(p + "|" + rest if os.path.isfile(rest) else p)
    return cells


def load_cell(paths, sname, model):
    return pool([load_run(p, sname, model) for p in paths])


_VOI = {}


def _voi(sname, tid):
    key = (sname, tid)
    if key not in _VOI:
        t = tasks(sname)[tid]
        o = t.oracle or M.O.annotate(t)
        _VOI[key] = (o["v_opt"] - o["v_no_measure"]) * scale(t)
    return _VOI[key]


def unit_of(sname, tid, unit):
    return (tasks(sname)[tid].group_id or tid) if unit == "group" else tid


def resample_index(n_units, n_boot, seed):
    return np.random.default_rng(seed).integers(0, n_units, size=(n_boot, n_units))


def paired(a, b, ids, sname, *, unit="group", n_boot=2000, seed=0, keys=("pen",)):
    """Difference a - b of normalized regret (and of each key's share), point estimate and 95% percentile
    bootstrap CI, resampling units (groups or tasks) of the given task ids. Returns {key: (diff, lo, hi)}
    and the per-bootstrap diff arrays."""
    ids = sorted(ids)
    units = sorted({unit_of(sname, i, unit) for i in ids})
    ui = {u: j for j, u in enumerate(units)}
    den_u = np.zeros(len(units))
    num = {k: np.zeros(len(units)) for k in keys}
    for i in ids:
        j = ui[unit_of(sname, i, unit)]
        den_u[j] += _voi(sname, i)
        for k in keys:
            num[k][j] += a[i][k] - b[i][k]
    idx = resample_index(len(units), n_boot, seed)
    den_b = den_u[idx].sum(1)
    out, draws = {}, {}
    for k in keys:
        d = num[k][idx].sum(1) / den_b
        point = num[k].sum() / den_u.sum()
        out[k] = (point, float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)))
        draws[k] = d
    return out, draws, len(units)


def nr(cell, ids, sname, key="pen"):
    den = sum(_voi(sname, i) for i in ids)
    return sum(cell[i][key] for i in ids) / den if den > 1e-12 else float("nan")


def fmt(t):
    return f"{t[0]:+.3f} [{t[1]:+.3f},{t[2]:+.3f}]"


def subset_values(sname, key):
    vals = defaultdict(list)
    for tid, t in tasks(sname).items():
        v = t.meta.get(key) if key not in ("family", "framing") else getattr(t, key)
        if v is not None:
            vals[v].append(tid)
    return dict(sorted(vals.items()))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("roots", nargs="+")
    ap.add_argument("--unit", choices=("group", "task"), default="group")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--models", help="comma list")
    ap.add_argument("--conds", help="comma list (the baseline is always kept)")
    ap.add_argument("--sets", help="comma list of eval sets")
    ap.add_argument("--baseline", default="none")
    ap.add_argument("--by", help="also report the difference per value of this task attribute (family, hard_kind, ...)")
    ap.add_argument("--components", action="store_true", help="also bootstrap the differences of meas/stop/choice/fail")
    ap.add_argument("--exclude", help="regex of task ids to leave out, e.g. units_mg_per_g (3 test300 tasks that "
                    "hold 28%% of its available VOI, because their uptakes are in mg/g)")
    args = ap.parse_args()
    global EXCLUDE
    EXCLUDE = re.compile(args.exclude) if args.exclude else None
    keep = lambda s, x: not s or x in s.split(",")
    cells = find_cells(args.roots)
    print(f"# roots: {' '.join(args.roots)}")
    print(f"# bootstrap: {args.boot} resamples of {args.unit}s, seed {args.seed}; repeats pooled per task (mean)"
          + (f"; excluding task ids matching {args.exclude!r}" if args.exclude else ""))
    for (model, sname), conds in sorted(cells.items(), key=lambda kv: (kv[0][0], list(SETS).index(kv[0][1]))):
        if not keep(args.models, model) or not keep(args.sets, sname):
            continue
        conds = {c: p for c, p in conds.items() if c == args.baseline or keep(args.conds, c)}
        data = {c: load_cell(p, sname, model) for c, p in conds.items()}
        print(f"\n== {model} / {sname}")
        print(f"{'condition':26s} {'reps':>4s} {'n':>4s} {'regret':>7s} {'diff vs ' + args.baseline + ' [95% CI]':>26s} "
              f"{'meas':>6s} {'stop':>6s} {'choice':>6s} {'fail':>4s} {'meas|VOI>0':>10s} {'meas|VOI=0':>10s} {'$/rep':>6s}")
        base = data.get(args.baseline)
        for c, (d, reps) in data.items():
            ids = sorted(d)
            diff, comp = "", None
            if base and c != args.baseline:
                common = sorted(set(d) & set(base[0]))
                res, _, _ = paired(d, base[0], common, sname, unit=args.unit, n_boot=args.boot, seed=args.seed,
                                   keys=("pen",) + (COMPONENTS if args.components else ()))
                diff = fmt(res["pen"])
                comp = res
            v = sum(_voi(sname, i) for i in ids) or 1
            pos = [i for i in ids if _voi(sname, i) > 1e-12]
            zer = [i for i in ids if _voi(sname, i) <= 1e-12]
            r = sorted(set(reps.values()))
            rtxt = str(r[0]) if len(r) == 1 else f"{r[0]}-{r[-1]}"
            nfail = sum(d[i]["failed"] * reps[i] for i in ids)
            usd = sum(d[i]["usd"] for i in ids)
            print(f"{c:26s} {rtxt:>4s} {len(ids):4d} {nr(d, ids, sname):7.3f} {diff:>26s} "
                  f"{sum(d[i]['meas'] for i in ids)/v:6.3f} {sum(d[i]['stop'] for i in ids)/v:6.3f} "
                  f"{sum(d[i]['choice'] for i in ids)/v:6.3f} {nfail:4.0f} "
                  f"{sum(d[i]['measured'] for i in pos)/max(len(pos),1):10.0%} "
                  f"{sum(d[i]['measured'] for i in zer)/max(len(zer),1):10.0%} {usd:6.2f}")
            if comp and args.components:
                print(f"{'':31s}components: " + "  ".join(f"{k} {fmt(comp[k])}" for k in COMPONENTS))
        if args.by and base:
            subsets = subset_values(sname, args.by)
            if not subsets:
                continue
            print(f"-- diff vs {args.baseline} by {args.by} (normalized within the subset)")
            wide = len(subsets) <= 5
            if wide:
                print(f"{'condition':26s} " + " ".join(f"{str(k)[:18] + ' (n=' + str(len(v)) + ')':>26s}" for k, v in subsets.items()))
            for c, (d, _) in data.items():
                if c == args.baseline:
                    continue
                row = []
                for k, tids in subsets.items():
                    common = sorted(set(tids) & set(d) & set(base[0]))
                    if not common or sum(_voi(sname, i) for i in common) <= 1e-12:
                        cell = "-"
                    else:
                        res, _, _ = paired(d, base[0], common, sname, unit=args.unit, n_boot=args.boot, seed=args.seed)
                        cell = fmt(res["pen"])
                    if wide:
                        row.append(f"{cell:>26s}")
                    else:
                        print(f"{c:26s} {str(k):24s} {len(common):4d} {cell:>26s}")
                if wide:
                    print(f"{c:26s} " + " ".join(row))

if __name__ == "__main__":
    main()
