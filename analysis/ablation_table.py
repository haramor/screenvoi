"""Section-ablation table: for each source skill and each of its five sections run alone, the paired difference
in normalized regret from `none` (95% bootstrap CI over groups) and the fraction of the full skill's effect.

Usage (from the repository root):
  python analysis/ablation_table.py <runs root> [<runs root> ...] [--model claude-haiku-5.5] [--unit group|task]

Roots are combined as in skill_table.py (same model/condition/set in several roots = repeats, pooled per task).
Single-section conditions are named `ablation_<source>__s<k>` (blinded) or `<source>__s<k>`; the full skill is
the condition `<source>`. Every comparison uses the tasks common to none, the full skill and all five sections
of that source, so partial runs stay paired. frac = (section effect) / (full-skill effect), a point estimate.
"""
import argparse, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import skill_table as S

SECTIONS = ["Is a measurement worth it?", "Which material to measure", "Weighing disagreeing predictions",
            "Linked errors", "Several or noisy measurements"]
PAT = re.compile(r"^(?:ablation_)?(.+)__s(\d)$")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("roots", nargs="+")
    ap.add_argument("--model", default="claude-haiku-5.5")
    ap.add_argument("--unit", choices=("group", "task"), default="group")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--by", default="hard_kind")
    ap.add_argument("--sources", help="comma list of source skills to report (default: every source found)")
    args = ap.parse_args()
    cells = S.find_cells(args.roots)
    print(f"# roots: {' '.join(args.roots)}")
    print(f"# model {args.model}; bootstrap {args.boot} resamples of {args.unit}s; repeats pooled per task")
    print("# sections: " + "; ".join(f"s{k} {t}" for k, t in enumerate(SECTIONS, 1)))
    for sname in S.SETS:
        conds = cells.get((args.model, sname))
        if not conds or "none" not in conds:
            continue
        abl = {}
        for c in conds:
            m = PAT.match(c)
            if m and (not args.sources or m[1] in args.sources.split(",")):
                abl.setdefault(m[1], {})[int(m[2])] = c
        if not abl:
            continue
        data = {c: S.load_cell(conds[c], sname, args.model) for c in
                {"none"} | {c for s in abl.values() for c in s.values()} | {s for s in abl if s in conds}}
        base = data["none"][0]
        subsets = S.subset_values(sname, args.by) if args.by else {}
        print(f"\n== {args.model} / {sname}")
        hdr = (f"{'skill':30s} {'reps':>4s} {'n':>4s} {'regret':>7s} {'diff vs none [95% CI]':>26s} {'frac':>6s} "
               f"{'d meas':>7s} {'d stop':>7s} {'d choice':>8s}")
        by_rows = []
        for src in sorted(abl):
            names = [src] if src in data else []
            names += [abl[src][k] for k in sorted(abl[src])]
            common = set(base)
            for n in names:
                common &= set(data[n][0])
            common = sorted(common)
            print(f"-- source {src}: {len(common)} common tasks" + ("" if src in data else " (full skill missing)"))
            print(hdr)
            full = None
            for n in names:
                d, reps = data[n]
                res, _, _ = S.paired(d, base, common, sname, unit=args.unit, n_boot=args.boot, seed=args.seed,
                                     keys=("pen",) + S.COMPONENTS)
                if n == src:
                    full = res["pen"][0]
                frac = f"{res['pen'][0] / full:6.2f}" if full and n != src and abs(full) > 1e-9 else ""
                r = sorted({reps[i] for i in common})
                rtxt = str(r[0]) if len(r) == 1 else f"{r[0]}-{r[-1]}"
                label = "FULL " + n if n == src else n
                print(f"{label:30s} {rtxt:>4s} {len(common):4d} {S.nr(d, common, sname):7.3f} {S.fmt(res['pen']):>26s} {frac:>6s} "
                      f"{res['meas'][0]:+7.3f} {res['stop'][0]:+7.3f} {res['choice'][0]:+8.3f}")
                row = []
                for k, tids in subsets.items():
                    sub = sorted(set(tids) & set(common))
                    if not sub or sum(S._voi(sname, i) for i in sub) <= 1e-12:
                        row.append("-")
                        continue
                    rr, _, _ = S.paired(d, base, sub, sname, unit=args.unit, n_boot=args.boot, seed=args.seed)
                    row.append(S.fmt(rr["pen"]))
                if row:
                    by_rows.append((label, row))
            print(f"{'none':30s} {'':>4s} {len(common):4d} {S.nr(base, common, sname):7.3f}")
        if by_rows:
            print(f"-- diff vs none by {args.by} (normalized within the subset)")
            print(f"{'skill':30s} " + " ".join(f"{str(k)[:18] + ' (n=' + str(len(v)) + ')':>26s}" for k, v in subsets.items()))
            for label, row in by_rows:
                print(f"{label:30s} " + " ".join(f"{x:>26s}" for x in row))


if __name__ == "__main__":
    main()
