"""Paper Figures 2 and 3, Figure 5 (Haiku components) and the seven-model grid table, in the house style
(figstyle.py). No rescoring: every number drawn is read from a results table and checked by asserts.

Sources
  grid      results/skill_grid_v2b.csv (skill_grid_all_models.py --harness v2b): per model and skill,
            normalized regret on the 200 hard tasks, change vs the same model's no-skill runs (95% paired bootstrap CI over
            linked task groups, 2000 resamples, seed 0) and the change in each regret component.
  baselines results/baselines_hard200.txt (baselines_hard200.py): non-LLM reference policies.
  mean      results/skill_grid_mean.csv (skill_grid_mean.py).

Outputs (paper/figs/*.pdf, results/tables/skill_grid.tex)
  models_noskill   No-skill regret per model, split into what to measure / when to stop / final choice / failed
                   episodes, with three reference policies as dashed lines.
  haiku_components Claude Haiku 5.5: change in total regret and in each component, per skill.
  skill_mean       Mean change over the models that have every skill (Haiku, DeepSeek, GPT-6 Luna; from
                   skill_grid_mean.py), total and per component; each model's own change as a light-grey dot.
  tables/skill_grid.tex  Every model x skill change (* = CI excludes 0, -- = not run), for the appendix.

Usage: python analysis/fig_discovery.py [--grid results/skill_grid_v2b.csv] [--baselines ...] [--mean ...]
"""
import argparse
import csv
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

import figstyle as F  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "paper/figs"
RESULTS = REPO / "results"

MODELS = [  # (key in the grid, label), skill-grid panels ordered by no-skill regret, highest first
    ("qwen4-35b-a3b", "Qwen4 35B-A3B"),
    ("claude-haiku-5.5", "Claude Haiku 5.5"),
    ("kimi-k3.1-pro", "Kimi K3.1 Pro"),
    ("claude-sonnet-5.5", "Claude Sonnet 5.5"),
    ("deepseek-v4.1-flash-1017", "DeepSeek V4.1 Flash"),
    ("gpt-6-luna", "GPT-6 Luna"),
    ("gpt-6.2-sol", "GPT-6.2 Sol"),
]
# Skill rows, top to bottom, grouped by what the skill supplies.
CONDS = [
    ("placebo", "Generic advice"),
    ("textbook", "Textbook"),
    ("researcher", "Researchers' advice"),
    ("model_gpt-6.2-sol", "Model-written: GPT-6.2"),
    ("model_claude-sonnet-5.5", "Model-written: Sonnet 5.5"),
    ("model_gemini-4-hydrogen", "Model-written: Gemini 4"),
    ("agent_specific", "Agent-specific (hand-written)"),
    ("expert_procedure", "Expert procedure (with code)"),
    ("learned_feedback_r3", "Learned from feedback"),
    ("learned_nofeedback_r3", "Learned, no feedback"),
]
GROUPS = [(0, 0, "Control"), (1, 2, "Knowledge"), (3, 5, "Model-written"), (6, 7, "Procedure"), (8, 9, "Learned")]
FAIL = {"color": "white", "edge": F.INK2, "label": "Failed episode"}


def read_grid(path):
    rows = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            rows[(r["model"], r["condition"])] = r
    return rows


def fnum(r, k):
    return float(r[k]) if r.get(k) not in (None, "") else None


def read_baselines(path):
    out = {}
    for line in open(path):
        m = re.match(r"^(\w+)\s+([\d.]+) \[([\d.]+),([\d.]+)\]", line)
        if m:
            out[m.group(1)] = (float(m.group(2)), float(m.group(3)), float(m.group(4)))
    for k in ("oracle", "random", "no_measure", "eig", "voi_myopic"):
        assert k in out, k
    assert out["oracle"][0] == 0 and out["no_measure"][0] == 1
    return out


def fig_models(grid, base):
    rows = []
    for key, label in MODELS:
        r = grid[(key, "none")]
        lv = {c: fnum(r, f"{c}_level") for c in ("meas", "stop", "choice", "fail")}
        tot = fnum(r, "regret")
        assert abs(sum(lv.values()) - tot) < 2e-3, (key, lv, tot)
        rows.append((label, tot, lv, int(r["runs"].split()[0])))
    rows.sort(key=lambda x: x[1])
    fig, ax = plt.subplots(figsize=(F.SINGLE, 2.15))
    order = [("choice", "choice"), ("stop", "stop"), ("meas", "measure")]
    for i, (label, tot, lv, nrun) in enumerate(rows):
        left = 0.0
        for k, ck in order:
            ax.barh(i, lv[k], left=left, height=0.62, color=F.COMPONENT[ck]["color"], edgecolor="white", linewidth=0.5)
            left += lv[k]
        if lv["fail"] > 0:
            ax.barh(i, lv["fail"], left=left, height=0.62, color=FAIL["color"], edgecolor=FAIL["edge"], linewidth=0.5)
            left += lv["fail"]
        runs = f"{nrun} runs" if nrun > 1 else "1 run"
        ax.text(left + 0.012, i, f"{tot:.2f}  ({runs})", va="center", ha="left", fontsize=6.5, color=F.INK)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.set_ylim(-0.6, len(rows) - 0.4 + 1.25)
    refs = [("voi_myopic", "One-step VOI rule", "center"), ("eig", "Most informative\nmeasurement", "right"),
            ("random", "Random\nmeasurement", "left")]
    top = len(rows) - 0.45
    for k, lab, ha in refs:
        x = base[k][0]
        ax.plot([x, x], [-0.6, top], color=F.INK2, linewidth=0.7, linestyle=(0, (2, 2)), zorder=0)
        dx = {"center": 0, "right": 0.01, "left": -0.01}[ha]
        ax.text(x + dx, top + 0.08, f"{lab}\n{x:.2f}", ha=ha, va="bottom", fontsize=6, color=F.INK2, linespacing=0.95)
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("Normalized regret, no skill (0 = ideal plan, 1 = never measuring)")
    handles = [Patch(facecolor=F.COMPONENT[c]["color"], edgecolor="white", label=lab)
               for c, lab in (("choice", "Final choice"), ("stop", "When to stop"), ("measure", "What to measure"))]
    handles.append(Patch(facecolor="white", edgecolor=F.INK2, linewidth=0.5, label=FAIL["label"]))
    ax.legend(handles=handles, loc="lower right", fontsize=6, handlelength=1.0, borderaxespad=0.1,
              bbox_to_anchor=(1.0, 0.0))
    F.save(fig, OUT / "models_noskill")
    plt.close(fig)
    return rows


def cond_style(cond):
    return F.SOURCE[F.condition_source(cond)]



def fig_haiku(grid):
    key = "claude-haiku-5.5"
    panels = [("", "Total regret"), ("d_meas", "What to measure"), ("d_stop", "When to stop"), ("d_choice", "Final choice")]
    conds = [(c, lab) for c, lab in CONDS if grid.get((key, c), {}).get("delta") not in (None, "")]
    fig, axes = plt.subplots(1, 4, figsize=(F.DOUBLE, 2.05), sharey=True)
    ys = list(range(len(conds)))[::-1]
    for ax, (k, title) in zip(axes, panels):
        for y, (c, _) in zip(ys, conds):
            r = grid.get((key, c))
            if r is None or r.get("delta") in (None, ""):
                ax.text(0.015, y, "not run", ha="left", va="center", fontsize=5.5, color="#9c9c9c")
                continue
            if k == "":
                d, lo, hi = fnum(r, "delta"), fnum(r, "delta_lo"), fnum(r, "delta_hi")
                parts = sum(fnum(r, f"d_{p}") for p in ("meas", "stop", "choice", "fail"))
                assert abs(parts - d) < 2e-3, (c, parts, d)
            else:
                d, lo, hi = fnum(r, k), fnum(r, k + "_lo"), fnum(r, k + "_hi")
            s = cond_style(c)
            sig = hi < 0 or lo > 0
            ax.plot([lo, hi], [y, y], color=s["color"], linewidth=0.9)
            ax.plot([d], [y], marker=s["marker"], markersize=4.2, markeredgewidth=0.9, linestyle="none",
                    markerfacecolor=s["color"] if sig else "white", markeredgecolor=s["color"], zorder=3)
        F.zero_line(ax)
        ax.set_xlim(-0.5, 0.15)
        ax.set_xlabel("Change vs no skill")
        for a, b, _ in GROUPS[1:]:
            ax.axhline(ys[a] + 0.5, color="#e3e3e3", linewidth=0.5, zorder=0)
    none = grid[(key, "none")]
    CONDS_H = conds
    lv = [float(none["regret"])] + [fnum(none, f"{p}_level") for p in ("meas", "stop", "choice")]
    for ax, (k, title), v in zip(axes, panels, lv):
        ax.set_title(f"{title}\n(no skill: {v:.2f})", fontsize=7.5, loc="left", linespacing=1.0)
    axes[0].set_yticks(ys, [lab for _, lab in CONDS_H])
    axes[0].set_ylim(-0.6, len(CONDS_H) - 0.4)
    fig.subplots_adjust(wspace=0.1)
    F.save(fig, OUT / "haiku_components")
    plt.close(fig)

MEAN_MODELS = [("claude-haiku-5.5", "H", "Claude Haiku 5.5"), ("deepseek-v4.1-flash-1017", "D", "DeepSeek V4.1 Flash"),
               ("gpt-6-luna", "L", "GPT-6 Luna")]


def fig_mean(grid, mean_path):
    """Mean change over the three models that have every skill (skill_grid_mean.py), total and per component, with each
    model's own change as a small light-grey dot on the same row."""
    mean = {r["condition"]: r for r in csv.DictReader(open(mean_path))}
    conds = [(c, lab) for c, lab in CONDS if c in mean]
    panels = [("pen", "", "Total regret"), ("meas", "d_meas", "What to measure"), ("stop", "d_stop", "When to stop"),
              ("choice", "d_choice", "Final choice")]
    fig, axes = plt.subplots(1, 4, figsize=(F.DOUBLE, 2.1), sharey=True)
    ys = list(range(len(conds)))[::-1]
    xlims = {"pen": (-0.4, 0.1), "meas": (-0.1, 0.04), "stop": (-0.1, 0.04), "choice": (-0.32, 0.06)}
    for ax, (mk, gk, title) in zip(axes, panels):
        xlo, xhi = xlims[mk]
        for y, (c, _) in zip(ys, conds):
            r = mean[c]
            d, lo, hi = float(r[mk]), float(r[mk + "_lo"]), float(r[mk + "_hi"])
            per = []
            for key, ch, _ in MEAN_MODELS:
                g = grid[(key, c)]
                per.append(fnum(g, "delta") if gk == "" else fnum(g, gk))
            assert abs(sum(per) / len(per) - d) < 2e-3, (c, mk, per, d)
            for (key, ch, _), v in zip(MEAN_MODELS, per):
                assert xlo <= v <= xhi, (c, mk, ch, v)
                ax.plot([v], [y - 0.08], marker="o", markersize=2.6, markeredgewidth=0, linestyle="none",
                        markerfacecolor="#c4c4c4", zorder=2)
            s = cond_style(c)
            sig = hi < 0 or lo > 0
            ax.plot([lo, hi], [y - 0.08] * 2, color=s["color"], linewidth=0.9)
            ax.plot([d], [y - 0.08], marker=s["marker"], markersize=4.2, markeredgewidth=0.9, linestyle="none",
                    markerfacecolor=s["color"] if sig else "white", markeredgecolor=s["color"], zorder=3)
        F.zero_line(ax)
        ax.set_xlim(xlo, xhi)
        ax.set_xlabel("Change vs no skill")
        if mk in ("meas", "stop"):
            ax.set_xticks([-0.1, -0.05, 0.0])
        for a, b, _ in GROUPS[1:]:
            if a < len(ys):
                ax.axhline(ys[a] + 0.5, color="#e3e3e3", linewidth=0.5, zorder=0)
    lv = []
    for k in ("regret", "meas_level", "stop_level", "choice_level"):
        lv.append(sum(float(grid[(key, "none")][k]) for key, _, _ in MEAN_MODELS) / len(MEAN_MODELS))
    for ax, (_, _, title), v in zip(axes, panels, lv):
        ax.set_title(f"{title}\n(no skill: {v:.2f})", fontsize=7.5, loc="left", linespacing=1.0)
    axes[0].set_yticks(ys, [lab for _, lab in conds])
    axes[0].set_ylim(-0.6, len(conds) - 0.4)
    fig.subplots_adjust(wspace=0.1)
    F.save(fig, OUT / "skill_mean")
    plt.close(fig)


def table_grid(grid, path):
    """LaTeX table: every model x skill cell (change vs no skill, * = 95% CI excludes 0); -- = not run."""
    cols = [m for m in MODELS]
    short = {"qwen4-35b-a3b": "Qwen4", "claude-haiku-5.5": "Haiku", "kimi-k3.1-pro": "Kimi",
             "claude-sonnet-5.5": "Sonnet", "deepseek-v4.1-flash-1017": "DeepSeek", "gpt-6-luna": "Luna",
             "gpt-6.2-sol": "GPT-6.2"}
    L = ["\\begin{tabular}{@{}l" + "r" * len(cols) + "@{}}", "\\toprule",
         "Skill & " + " & ".join(short[k] for k, _ in cols) + " \\\\", "\\midrule"]
    def runs(r):
        return r["runs"].split()[0]
    L.append("No skill (regret) & " + " & ".join(f"{float(grid[(k, 'none')]['regret']):.3f}" for k, _ in cols) + " \\\\")
    L.append("\\quad runs & " + " & ".join(runs(grid[(k, 'none')]) for k, _ in cols) + " \\\\")
    L.append("\\midrule")
    for c, lab in CONDS:
        cells = []
        for k, _ in cols:
            r = grid.get((k, c))
            if r is None or r.get("delta") in (None, ""):
                cells.append("--")
                continue
            d, lo, hi = fnum(r, "delta"), fnum(r, "delta_lo"), fnum(r, "delta_hi")
            star = "$^{*}$" if hi < 0 or lo > 0 else "\\phantom{$^{*}$}"
            cells.append(f"${d:+.3f}${star}".replace("$-", "$-").replace("+", "{+}"))
        L.append(lab.replace("'", "'") + " & " + " & ".join(cells) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", default=str(RESULTS / "skill_grid_v2b.csv"))
    ap.add_argument("--baselines", default=str(RESULTS / "baselines_hard200.txt"))
    ap.add_argument("--mean", default=str(RESULTS / "skill_grid_mean.csv"))
    a = ap.parse_args()
    F.use()
    grid = read_grid(a.grid)
    base = read_baselines(a.baselines)
    rows = fig_models(grid, base)
    fig_haiku(grid)
    fig_mean(grid, a.mean)
    table_grid(grid, RESULTS / "tables" / "skill_grid.tex")
    for label, tot, lv, n in rows:
        print(f"{label:22s} {tot:.3f} runs {n}  " + "  ".join(f"{k} {v:.3f}" for k, v in lv.items()))
    print({k: base[k] for k in ("voi_myopic", "eig", "random", "decision_eig")})


if __name__ == "__main__":
    main()
