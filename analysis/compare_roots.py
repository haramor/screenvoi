"""Compare two sets of skill-study runs condition by condition (e.g. old vs new harness, or scientific vs abstract
framing), with one joint paired bootstrap per eval set.

Usage (from the repository root):
  python analysis/compare_roots.py --a <root,root,...> --b <root,root,...> [--label-a old] [--label-b new]
      [--model claude-haiku-5.5] [--sets eval_hard200,eval_test300] [--conds c1,c2] [--unit group|task]

Each side is a list of runs roots laid out as for analysis/skill_table.py (<root>/<model>/<cond>/<set>.jsonl,
<cond>_rest merged, repeats pooled per task). Per condition, on the tasks present in all four cells (A cond,
B cond, A baseline, B baseline), it reports normalized regret (sum of penalized regret / sum of available VOI,
mmol/g) on each side, the shift B - A, the skill effect (cond - baseline) on each side, and the
difference-in-differences effect_B - effect_A. All CIs are 95% percentile intervals from the same resamples of
units (linked groups by default), so the four cells stay paired.
"""
import argparse, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import skill_table as S  # noqa: E402  (also puts cwd, the harness copy, on sys.path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", required=True, help="comma list of runs roots (side A)")
    ap.add_argument("--b", required=True, help="comma list of runs roots (side B)")
    ap.add_argument("--label-a", default="A")
    ap.add_argument("--label-b", default="B")
    ap.add_argument("--model", default="claude-haiku-5.5")
    ap.add_argument("--sets", default="eval_hard200,eval_test300")
    ap.add_argument("--conds", help="comma list (default: conditions present on both sides)")
    ap.add_argument("--baseline", default="none")
    ap.add_argument("--unit", choices=("group", "task"), default="group")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    ca, cb = S.find_cells(args.a.split(",")), S.find_cells(args.b.split(","))
    A, B = args.label_a, args.label_b
    print(f"# A ({A}): {args.a}\n# B ({B}): {args.b}")
    print(f"# bootstrap: {args.boot} resamples of {args.unit}s, seed {args.seed}; repeats pooled per task; "
          f"tasks = those present in all four cells; regret in mmol/g units (normalized)")
    for sname in args.sets.split(","):
        pa, pb = ca.get((args.model, sname), {}), cb.get((args.model, sname), {})
        if args.baseline not in pa or args.baseline not in pb:
            print(f"\n== {args.model} / {sname}: baseline missing on one side, skipped")
            continue
        conds = sorted(set(pa) & set(pb))
        if args.conds:
            conds = [c for c in conds if c in args.conds.split(",") or c == args.baseline]
        da = {c: S.load_cell(pa[c], sname, args.model) for c in conds}
        db = {c: S.load_cell(pb[c], sname, args.model) for c in conds}
        ba, bb = da[args.baseline][0], db[args.baseline][0]
        print(f"\n== {args.model} / {sname}")
        print(f"{'condition':24s} {'reps A/B':>8s} {'n':>4s} {A + ' regret':>11s} {B + ' regret':>11s} "
              f"{B + ' - ' + A + ' [95% CI]':>27s} {'effect ' + A + ' [95% CI]':>27s} {'effect ' + B + ' [95% CI]':>27s} "
              f"{'DiD ' + B + '-' + A + ' [95% CI]':>27s} {'rel ' + A:>7s} {'rel ' + B:>7s}")
        for c in [args.baseline] + [c for c in conds if c != args.baseline]:
            xa, ra = da[c]
            xb, rb = db[c]
            ids = sorted(set(xa) & set(xb) & set(ba) & set(bb))
            units = sorted({S.unit_of(sname, i, args.unit) for i in ids})
            ui = {u: j for j, u in enumerate(units)}
            den = np.zeros(len(units))
            num = {k: np.zeros(len(units)) for k in ("a", "b", "ba", "bb")}
            for i in ids:
                j = ui[S.unit_of(sname, i, args.unit)]
                den[j] += S._voi(sname, i)
                num["a"][j] += xa[i]["pen"]; num["b"][j] += xb[i]["pen"]
                num["ba"][j] += ba[i]["pen"]; num["bb"][j] += bb[i]["pen"]
            idx = S.resample_index(len(units), args.boot, args.seed)
            dboot = den[idx].sum(1)
            boot = {k: v[idx].sum(1) / dboot for k, v in num.items()}
            pt = {k: v.sum() / den.sum() for k, v in num.items()}

            def ci(f):
                d = f(boot)
                return (f(pt), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)))
            shift = S.fmt(ci(lambda x: x["b"] - x["a"]))
            if c == args.baseline:
                eff_a = eff_b = did = ""
                rel_a = rel_b = ""
            else:
                eff_a = S.fmt(ci(lambda x: x["a"] - x["ba"]))
                eff_b = S.fmt(ci(lambda x: x["b"] - x["bb"]))
                did = S.fmt(ci(lambda x: (x["b"] - x["bb"]) - (x["a"] - x["ba"])))
                rel_a = f"{(pt['a'] - pt['ba']) / pt['ba']:+.0%}" if pt["ba"] > 0.02 else "-"
                rel_b = f"{(pt['b'] - pt['bb']) / pt['bb']:+.0%}" if pt["bb"] > 0.02 else "-"
            reps = f"{max(ra.values())}/{max(rb.values())}"
            print(f"{c:24s} {reps:>8s} {len(ids):4d} {pt['a']:11.3f} {pt['b']:11.3f} {shift:>27s} {eff_a:>27s} "
                  f"{eff_b:>27s} {did:>27s} {rel_a:>7s} {rel_b:>7s}")


if __name__ == "__main__":
    main()
