"""Skill distillation (Inkling Small on Tinker): can the learned_feedback_r3 skill be trained into the weights?

(a) Validation regret (107 fresh tasks, no skill in the prompt) vs training step, 36-step runs. Red: student distilled
    from the base model with the skill in its prompt (3 seeds). Grey filled: teacher with the generic-advice text in
    its prompt (3 seeds). Grey hollow squares: teacher without any skill (a no-op by
    construction: teacher = student at step 0, so the gradient is zero). Step 0 = base model. Reference lines: base
    model without the skill and with it in the prompt.
(b) Held-out test (247 fresh tasks, frozen before training), (c) Hard200 (existing set) and (d) task kinds never
    trained on (109 iso_real + 119 invariance): normalized regret split into what to measure / when to stop / final
    choice (+ unfinished episodes, charged as stopping and picking the worst option); whisker = 95% group-bootstrap CI
    on the total. 36-step rows: per-task mean over seeds (small dots = single seeds); each run's checkpoint picked on
    validation only (lowest validation regret). "12 steps" = the pre-registered first checkpoint. The 12-step no-skill
    teacher control (0.50 / 0.55 / 0.35) is omitted: it is the base model up to sampling noise.
    Claude Haiku on the test set: 1 run each via OpenRouter, same harness. Claude Haiku / Sonnet on Hard200: from the
    earlier skill grid (2-3 runs, older harness), no CI shown.
Numbers come from results/distill.json (scripts/distill/collect_results.py); nothing is rescored here.
Usage: python analysis/fig_distill.py  ->  paper/figs/distill.pdf
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import figstyle as fs

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results" / "distill.json"
PAPER = ROOT / "paper" / "figs"

PARTS = ["meas", "stop", "choice", "fail"]
PART_COLOR = {"meas": fs.COMPONENT["measure"]["color"], "stop": fs.COMPONENT["stop"]["color"],
              "choice": fs.COMPONENT["choice"]["color"], "fail": "#e3e3e3"}
LEARNED = fs.SOURCE["learned"]["color"]
PLACEBO = fs.SOURCE["placebo"]["color"]
NOSKILL_T = fs.SOURCE["none"]["color"]
SEEDS = {"distilled36": ["distilled36_none", "distilled36_s1_none", "distilled36_s2_none"],
         "placebo36": ["placebo36_s0_none", "placebo36_s1_none", "placebo36_s2_none"]}
# row key -> (style, paper label, slide label)
ROWS = {
    "base_none": ("none", "No skill", "No skill"),
    "base_lfr3": ("prompt", "Skill in prompt", "Skill in prompt"),
    "distilled_none": ("trained", "Distilled, 12 steps", "Skill trained in, short run"),
    "distilled36": ("trained", "Distilled, 36-step runs", "Skill trained in"),
    "placebo36": ("placebo", "Generic teacher, 36 steps", "Control: teacher with generic advice"),
    "control36_none": ("noskill_t", "No-skill teacher, 36 steps", "Control: teacher without skill"),
    "haiku_none": ("none", "Claude Haiku, no skill", "Claude Haiku, no skill"),
    "haiku_lfr3": ("prompt", "Claude Haiku, skill in prompt", "Claude Haiku, skill in prompt"),
}
INKLING = ["base_none", "base_lfr3", "distilled_none", "distilled36", "placebo36", "control36_none"]
# distill_main (paper body): only the arms the claim rests on. The no-skill teacher is left out because a teacher identical
# to the student gives no training signal (it is a pipeline check, not a control); the 12-step pilot and the Claude rows
# stay in the full figure (distill.pdf, appendix).
CLEAN = ["base_none", "base_lfr3", "distilled36", "placebo36"]
BIG = [("claude-haiku-5.5", "none", "Claude Haiku, no skill"),
       ("claude-haiku-5.5", "learned_feedback_r3", "Claude Haiku, skill in prompt"),
       ("claude-sonnet-5.5", "none", "Claude Sonnet, no skill"),
       ("claude-sonnet-5.5", "learned_feedback_r3", "Claude Sonnet, skill in prompt")]
CURVES = [("opd_lfr3_s36", LEARNED, "trained"), ("opd_lfr3_s36_seed1", LEARNED, "trained"),
          ("opd_lfr3_s36_seed2", LEARNED, "trained"), ("opd_placebo_s36_seed0", PLACEBO, "placebo"),
          ("opd_placebo_s36_seed1", PLACEBO, "placebo"), ("opd_placebo_s36_seed2", PLACEBO, "placebo"),
          ("opd_noskill_control_s36", NOSKILL_T, "noskill_t")]

TEXT = {
    "paper": {
        "parts": {"meas": "What to measure", "stop": "When to stop", "choice": "Final choice", "fail": "Unfinished episode"},
        "a": "(a) Validation (107 new tasks), no skill in prompt", "b": "(b) Test (247 new tasks)",
        "c": "(c) 200 hard tasks (existing set)", "d": "(d) Task kinds never trained on (228)",
        "ya": "Normalized regret (lower is better)", "xa": "Training step (32 episodes each)",
        "xb": "Normalized regret (lower is better)",
        "leg": {"trained": "Teacher with skill", "placebo": "Teacher with generic advice", "noskill_t": "Teacher without skill"},
        "seed": "single seed", "ref_none": "no skill", "ref_skill": "skill in\nprompt",
    },
}


def marker(style, msz):
    if style == "none":
        return fs.marker_kw("none", size=msz)
    if style in ("prompt", "trained"):
        kw = fs.marker_kw("learned", size=msz)
        if style == "prompt":
            kw.update(markerfacecolor="white")  # same skill; hollow = in the prompt, filled = trained in
        return kw
    if style == "placebo":
        return fs.marker_kw("placebo", size=msz)
    return dict(marker="s", markersize=msz * 0.9, markerfacecolor="white", markeredgecolor=NOSKILL_T,
                markeredgewidth=1.0, color=NOSKILL_T, linestyle="none")


def panel_curve(ax, d, t, fsz, msz, clean=False):
    ref_none, ref_skill = d["val_reference"]["base_none"][0], d["val_reference"]["base_lfr3"][0]
    ax.axhline(ref_none, color=fs.INK2, linewidth=0.8, linestyle=(0, (2, 2)), zorder=1)
    ax.axhline(ref_skill, color=LEARNED, linewidth=0.8, linestyle=(0, (1, 1.5)), zorder=1)
    xmax = 12
    for name, color, style in CURVES:
        if name not in d["val_curve"] or (clean and style == "noskill_t"):
            continue
        pts = d["val_curve"][name]["points"]
        xmax = max(xmax, pts[-1]["step"])
        xs, ys = [p["step"] for p in pts], [p["nr"][0] for p in pts]
        thin = style == "noskill_t"
        ax.plot(xs, ys, color=color, linewidth=0.7 if thin else 1.0, alpha=0.9, zorder=3 if style == "trained" else 2)
        ax.plot(xs, ys, zorder=4, **marker(style, msz * 0.75))
    ax.text(xmax + 0.8, ref_none, t["ref_none"], va="center", ha="left", fontsize=fsz - 1, color=fs.INK2)
    ax.text(xmax + 0.8, ref_skill, t["ref_skill"], va="center", ha="left", fontsize=fsz - 1, color=fs.INK2,
            linespacing=0.9)
    ax.set_xticks(list(range(0, xmax + 1, 4)))
    ax.set_xlim(-1, xmax + 0.6)
    ax.set_ylim(0, 0.75)
    ax.set_xlabel(t["xa"], fontsize=fsz)
    ax.set_ylabel(t["ya"], fontsize=fsz)
    ax.set_title(t["a"], fontsize=fsz, pad=4)
    ax.tick_params(labelsize=fsz - 1)
    handles = []
    for style, color in (("trained", LEARNED), ("placebo", PLACEBO)) + ((("noskill_t", NOSKILL_T),) if not clean else ()):
        kw = marker(style, msz)
        kw.pop("linestyle", None)
        handles.append(Line2D([], [], linewidth=1.0, label=t["leg"][style], **kw))
    ax.legend(handles=handles, loc="lower left", fontsize=fsz - 1, handlelength=1.6)


def bar_row(ax, y, lv, total_ci, style, fsz, msz, xr, seeds=()):
    left = 0.0
    for p in PARTS:
        w = lv[p]
        if w > 0:
            ax.barh(y, w, left=left, height=0.62, color=PART_COLOR[p], edgecolor="white", linewidth=0.8, zorder=2)
        left += w
    tot = left
    if total_ci is not None:
        lo, hi = total_ci
        ax.errorbar(tot, y, xerr=[[tot - lo], [hi - tot]], ecolor=fs.INK, elinewidth=0.8, zorder=3, linestyle="none")
    for v in seeds:  # single seeds: small dots on the row's upper edge
        kw = marker(style, msz * 0.5)
        ax.plot(v, y - 0.42, zorder=4, **kw)
    ax.plot(tot, y, zorder=5, **marker(style, msz))
    label = f"{tot:.2f}" + (f" ({len(seeds)} runs)" if len(seeds) > 1 else "")
    ax.text(xr, y, label, va="center", ha="right", fontsize=fsz - 1, color=fs.INK)


def row_data(block, key):
    """(levels dict, CI, single-seed totals) for a row; 36-step rows use the pooled arm when there are >1 seeds."""
    arms = block["arms"]
    if key in SEEDS:
        have = [n for n in SEEDS[key] if n in arms]
        if not have:
            return None
        src = arms[f"{key}_pooled"] if len(have) > 1 else arms[have[0]]
        seeds = [arms[n]["levels"]["pen"][0] for n in have] if len(have) > 1 else []
    elif key in arms:
        src, seeds = arms[key], []
    else:
        return None
    lv = src["levels"]
    return {p: lv[p][0] for p in PARTS}, lv["pen"][1:], seeds


def panel_bars(ax, block, kind, title, fsz, msz, big=None, bigsrc=None, xr=1.12, keys=None):
    rows = []  # (label, levels, ci, style, is_claude, seeds)
    for key in keys if keys is not None else INKLING + ["haiku_none", "haiku_lfr3"]:
        r = row_data(block, key)
        if r:
            rows.append((ROWS[key][1 if kind == "paper" else 2], r[0], r[1], ROWS[key][0], key.startswith("haiku"), r[2]))
    for model, cond, label in big or []:
        r = (bigsrc or {}).get(model, {}).get(cond)
        if r:
            rows.append((label, {"meas": r["meas"], "stop": r["stop"], "choice": r["choice"], "fail": 0.0}, None,
                         "none" if cond == "none" else "prompt", True, []))
    ys, y, heading = [], 0.0, None
    for i, row in enumerate(rows):
        if i and row[4] and not rows[i - 1][4]:
            y += 0.9  # gap (with a heading) before the Claude rows
            heading = (y - 0.95, "Claude, earlier runs (no CI)" if big else "Claude, same tasks and harness")
        ys.append(y)
        y += 1.0
    for yi, (label, lv, ci, style, _, seeds) in zip(ys, rows):
        bar_row(ax, yi, lv, ci, style, fsz, msz, xr, seeds)
    if heading:
        ax.text(0.0, heading[0], heading[1], va="center", ha="left", fontsize=fsz - 1, color=fs.INK2, style="italic",
                bbox=dict(facecolor="white", edgecolor="none", pad=0.6), zorder=6)
    base = block["arms"]["base_none"]["levels"]["pen"][0]
    ax.axvline(base, color=fs.INK2, linewidth=0.8, linestyle=(0, (2, 2)), zorder=1)
    ax.set_yticks(ys, [r[0] for r in rows])
    ax.set_ylim(ys[-1] + 0.6, -0.8)
    ax.tick_params(axis="y", length=0, labelsize=fsz)
    ax.tick_params(axis="x", labelsize=fsz - 1)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(0, xr)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8])
    ax.set_title(title, fontsize=fsz, pad=4)


def figure(d, kind, size, fsz, msz, path, clean=False):
    t = TEXT[kind]
    if clean:  # one row: test / 200 hard tasks / held-out kinds (the training curve is in the full figure)
        fig, axs = plt.subplots(1, 3, figsize=size, gridspec_kw={"wspace": 0.12})
        for ax, setkey, title in zip(axs, ("heldout_test", "eval_hard200", "heldout_kinds"),
                                     ("(a) Test (247 new tasks)", "(b) 200 hard tasks (existing set)",
                                      "(c) Task kinds never trained on (228)")):
            panel_bars(ax, d["sets"][setkey], kind, title, fsz, msz, keys=CLEAN, xr=0.95)
            ax.set_xlabel(t["xb"], fontsize=fsz)
        for ax in axs[1:]:
            ax.set_yticklabels([])
        handles = [Patch(facecolor=PART_COLOR[p], edgecolor=fs.INK2 if p == "fail" else "white", linewidth=0.5,
                         label=t["parts"][p]) for p in PARTS if p != "fail"]
        handles += [Line2D([], [], color=fs.INK, linewidth=0.8, label="95% CI"),
                    Line2D([], [], marker="o", markersize=msz * 0.5, color=fs.INK2, linestyle="none", label=t["seed"])]
        fig.subplots_adjust(top=0.8)
        fig.legend(handles=handles, ncol=5, loc="lower center", fontsize=fsz - 1, handlelength=1.0, columnspacing=1.2,
                   bbox_to_anchor=(0.5, 0.9), frameon=False)
        fs.save(fig, path)
        plt.close(fig)
        return
    fig = plt.figure(figsize=size)
    gs = fig.add_gridspec(2, 2, wspace=0.62 if kind == "paper" else 0.78, hspace=0.42)
    ax_a, ax_b = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    ax_c, ax_d = fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])
    keys = CLEAN if clean else None
    panel_curve(ax_a, d, t, fsz, msz, clean=clean)
    panel_bars(ax_b, d["sets"]["heldout_test"], kind, t["b"], fsz, msz, keys=keys)
    panel_bars(ax_c, d["sets"]["eval_hard200"], kind, t["c"], fsz, msz, big=None if clean else BIG,
               bigsrc=d["big_models_hard200"], keys=keys)
    panel_bars(ax_d, d["sets"]["heldout_kinds"], kind, t["d"], fsz, msz, keys=keys)
    for ax in (ax_c, ax_d):
        ax.set_xlabel(t["xb"], fontsize=fsz)
    handles = [Patch(facecolor=PART_COLOR[p], edgecolor=fs.INK2 if p == "fail" else "white", linewidth=0.5,
                     label=t["parts"][p]) for p in PARTS]
    handles += [Line2D([], [], color=fs.INK, linewidth=0.8, label="95% CI"),
                Line2D([], [], marker="o", markersize=msz * 0.5, color=fs.INK2, linestyle="none", label=t["seed"])]
    fig.subplots_adjust(top=0.92)
    fig.legend(handles=handles, ncol=6, loc="lower center", fontsize=fsz - 1, handlelength=1.0, columnspacing=1.2,
               bbox_to_anchor=(0.5, 0.955), frameon=False)
    fs.save(fig, path)
    plt.close(fig)


def main():
    fs.use()
    d = json.loads(DATA.read_text())
    figure(d, "paper", (fs.DOUBLE, 6.8), 7, 4, PAPER / "distill")
    for key, b in d["sets"].items():
        print(f"== {key} ({b['n_tasks']} tasks, {b['n_groups']} groups)")
        for arm, v in b["arms"].items():
            lv = v["levels"]
            print(f"  {arm:20s} " + "  ".join(f"{p} {lv[p][0]:.3f}" for p in PARTS)
                  + f"  total {lv['pen'][0]:.3f} [{lv['pen'][1]:.3f},{lv['pen'][2]:.3f}]")
        for name, v in b["pairs"].items():
            print(f"  {name:40s} {v['pen'][0]:+.3f} [{v['pen'][1]:+.3f},{v['pen'][2]:+.3f}]")


if __name__ == "__main__":
    main()
