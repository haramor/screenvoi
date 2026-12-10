"""Score Tinker-run logs and compare arms with a paired group bootstrap.

Definitions follow analysis/skill_table.py: per episode, penalized regret = meas + stop + choice + fail
(fail = the part of an incomplete episode's failure regret beyond its measuring regret), all in mmol/g;
normalized regret (NR) = sum(penalized regret) / sum(available VOI) over the tasks both arms have;
95% percentile CIs from 2,000 bootstrap resamples of whole linked groups (task.group_id), the same
resample applied to both arms. Rates (completion, errors, tokens) are paired mean differences.

Usage:
  python scripts/distill/summarize.py --tasks TASKS.jsonl.gz [--roster ROSTER.txt] \
      --arm base_none=RUN/a.jsonl --arm base_skill=RUN/b.jsonl ... [--baseline base_none] \
      [--pairs distilled:base_none,distilled:base_skill] [--prices '{"prefill":..,"sample":..}'] [--json OUT.json]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from voi_bench import metrics as M  # noqa: E402
from voi_bench.schema import load_tasks  # noqa: E402

COMPONENTS = ("meas", "stop", "choice", "fail")
RATES = ("completed", "format_error", "tool_error", "python_error", "truncated", "time_limit", "turn_limit",
         "infra_error", "measured", "turns", "python_calls", "in_tok", "out_tok", "usd")


def episode(task, log, prices):
    s = M.score_log(task, log)  # mmol/g (voi_bench >= the unit fix)
    pen = M.penalized_regret(s)
    done = not math.isnan(s["regret"])
    errs = log.get("errors", [])
    status = log.get("status")
    fmt_err = status == "api_error" and log.get("error_type") == "ModelOutputError"
    infra = status in {"api_error", "context_overflow"} and not fmt_err
    tu = log.get("token_usage", {})
    usd = (tu.get("input", 0) * prices.get("prefill", 0) + tu.get("output", 0) * prices.get("sample", 0)) / 1e6
    return {"pen": pen, "meas": s["measure_regret"], "stop": s["stop_regret"] if done else 0.0,
            "choice": s["choice_regret"] if done else 0.0, "fail": 0.0 if done else pen - s["measure_regret"],
            "voi": s["available_voi"], "completed": float(done), "format_error": float(fmt_err),
            "tool_error": float(fmt_err or any(e.get("category") in {"tool_validation", "environment_error"} for e in errs)),
            "python_error": float(any(e.get("category") == "python_error" for e in errs)),
            "truncated": float(status == "output_truncated"), "time_limit": float(status == "time_limit"),
            "turn_limit": float(status == "turn_limit"), "infra_error": float(infra),
            "measured": float(len(s["measured"]) > 0), "turns": float(log.get("turns", 0)),
            "python_calls": float(len(log.get("python_calls", []))),
            "in_tok": float(tu.get("input", 0)), "out_tok": float(tu.get("output", 0)), "usd": usd,
            "status": status, "group": task.group_id or task.task_id}


def load_arm(path, tasks, prices, roster=None):
    out = {}
    for line in open(path):
        if not line.strip():
            continue
        g = json.loads(line)
        if roster is not None and g["task_id"] not in roster:
            continue
        out[g["task_id"]] = episode(tasks[g["task_id"]], g, prices)
    return out


def nr(arm, ids, key="pen"):
    den = sum(arm[i]["voi"] for i in ids)
    return sum(arm[i][key] for i in ids) / den if den > 1e-12 else float("nan")


def paired(a, b, ids, *, n_boot=2000, seed=0):
    """a - b: NR and components (ratio of sums over groups) and rates (means), with group-bootstrap CIs."""
    ids = sorted(ids)
    groups = sorted({a[i]["group"] for i in ids})
    gi = {g: j for j, g in enumerate(groups)}
    G = len(groups)
    den = np.zeros(G)
    cnt = np.zeros(G)
    num = {k: np.zeros(G) for k in ("pen",) + COMPONENTS + RATES}
    for i in ids:
        j = gi[a[i]["group"]]
        den[j] += a[i]["voi"]
        cnt[j] += 1
        for k in num:
            num[k][j] += a[i][k] - b[i][k]
    idx = np.random.default_rng(seed).integers(0, G, size=(n_boot, G))
    out = {}
    for k, v in num.items():
        d = den if k in ("pen",) + COMPONENTS else cnt
        draws = v[idx].sum(1) / d[idx].sum(1)
        out[k] = (float(v.sum() / d.sum()), float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5)))
    return out, G


def level_ci(arm, ids, *, n_boot=2000, seed=0):
    """Per-arm NR and components with 95% percentile CIs from a bootstrap over linked groups."""
    ids = sorted(ids)
    groups = sorted({arm[i]["group"] for i in ids})
    gi = {g: j for j, g in enumerate(groups)}
    den = np.zeros(len(groups))
    num = {k: np.zeros(len(groups)) for k in ("pen",) + COMPONENTS}
    for i in ids:
        j = gi[arm[i]["group"]]
        den[j] += arm[i]["voi"]
        for k in num:
            num[k][j] += arm[i][k]
    idx = np.random.default_rng(seed).integers(0, len(groups), size=(n_boot, len(groups)))
    return {k: (float(v.sum() / den.sum()), float(np.percentile(v[idx].sum(1) / den[idx].sum(1), 2.5)),
                float(np.percentile(v[idx].sum(1) / den[idx].sum(1), 97.5))) for k, v in num.items()}


def fmt(t, p=3):
    return f"{t[0]:+.{p}f} [{t[1]:+.{p}f},{t[2]:+.{p}f}]"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", required=True, action="append")
    ap.add_argument("--roster")
    ap.add_argument("--arm", action="append", required=True, help="name=path.jsonl")
    ap.add_argument("--baseline")
    ap.add_argument("--pairs", help="comma list a:b (a - b); default: every arm vs --baseline")
    ap.add_argument("--prices", type=json.loads, default={}, help="USD per M tokens: prefill, sample")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--json")
    a = ap.parse_args()
    tasks = {t.task_id: t for f in a.tasks for t in load_tasks(f)}
    roster = set(Path(a.roster).read_text().split()) if a.roster else None
    arms = {}
    for spec in a.arm:
        name, path = spec.split("=", 1)
        arms[name] = load_arm(path, tasks, a.prices, roster)
    result = {"arms": {}, "pairs": {}}
    print(f"{'arm':28s} {'n':>4s} {'NR':>7s} {'meas':>6s} {'stop':>6s} {'choice':>6s} {'fail':>6s} "
          f"{'compl':>6s} {'fmtE':>5s} {'toolE':>5s} {'pyE':>5s} {'trunc':>5s} {'tlim':>5s} {'infra':>5s} "
          f"{'turns':>5s} {'in_tok':>7s} {'out_tok':>7s} {'usd':>7s}")
    for name, arm in arms.items():
        ids = sorted(arm)
        n = len(ids)
        row = {"n": n, "NR": nr(arm, ids), **{k: nr(arm, ids, k) for k in COMPONENTS},
               **{k: sum(arm[i][k] for i in ids) / n for k in RATES}, "usd_total": sum(arm[i]["usd"] for i in ids),
               "statuses": dict(Counter(arm[i]["status"] for i in ids))}
        result["arms"][name] = row
        print(f"{name:28s} {n:4d} {row['NR']:7.3f} {row['meas']:6.3f} {row['stop']:6.3f} {row['choice']:6.3f} "
              f"{row['fail']:6.3f} {row['completed']:6.3f} {row['format_error']:5.3f} {row['tool_error']:5.3f} "
              f"{row['python_error']:5.3f} {row['truncated']:5.3f} {row['time_limit']:5.3f} {row['infra_error']:5.3f} "
              f"{row['turns']:5.2f} {row['in_tok']:7.0f} {row['out_tok']:7.0f} {row['usd_total']:7.3f}")
        print(f"{'':28s} statuses {row['statuses']}")
    pairs = ([tuple(p.split(":")) for p in a.pairs.split(",")] if a.pairs else
             [(n, a.baseline) for n in arms if a.baseline and n != a.baseline])
    for x, y in pairs:
        ids = sorted(set(arms[x]) & set(arms[y]))
        res, G = paired(arms[x], arms[y], ids, n_boot=a.boot)
        result["pairs"][f"{x}-{y}"] = {"n_tasks": len(ids), "n_groups": G, **res}
        print(f"\n{x} - {y}  (n={len(ids)} tasks, {G} groups; paired group bootstrap, {a.boot} resamples)")
        print(f"  NR {fmt(res['pen'])}  meas {fmt(res['meas'])}  stop {fmt(res['stop'])}  "
              f"choice {fmt(res['choice'])}  fail {fmt(res['fail'])}")
        print(f"  completed {fmt(res['completed'])}  format_err {fmt(res['format_error'])}  "
              f"tool_err {fmt(res['tool_error'])}  python_err {fmt(res['python_error'])}  "
              f"out_tok {fmt(res['out_tok'], 0)}")
    if a.json:
        Path(a.json).write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
