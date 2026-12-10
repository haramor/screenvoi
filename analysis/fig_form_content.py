"""Content vs form (paper Figure 7, fig:form-content): does a skill help because of what it says or how it is written? Claude Haiku 5.5,
200 hard tasks, v2b harness, blinded skills. Change in normalized regret vs no skill, 95% paired group-bootstrap CIs.

Each skill is shown as written and rewritten in the other form, with the advice held fixed (rewrites by a model,
checked by a second model for added or dropped advice; small hand edits recorded in
skills/form_*.fidelity.txt). Runs: 3 per cell; researchers' advice as written: 4. Filled marker = as
written, hollow = rewritten.
Source: results/form_vs_content.txt (parsed, no rescoring).
Usage: python analysis/fig_form_content.py  ->  paper/figs/form_content.pdf
"""
import re
from pathlib import Path
import matplotlib.pyplot as plt
import figstyle as fs

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "results" / "form_vs_content.txt"
PAPER = ROOT / "paper" / "figs"
ROW = re.compile(r"^(\S+) - none\s+([+-][\d.]+) \[([+-][\d.]+),([+-][\d.]+)\]")
ORDER = [  # (key, label, source, rewritten, group)
    ("agent_specific", "As written (steps to follow)", "agent_specific", False, 0),
    ("form_agent_specific_principles", "Rewritten as principles only", "agent_specific", True, 0),
    ("researcher", "As written (principles)", "researcher", False, 1),
    ("form_researcher_steps", "Rewritten as explicit steps", "researcher", True, 1),
    ("placebo", "Generic advice (same length, no method)", "placebo", False, 2),
]
GROUP = {0: "Handwritten skill", 1: "Researchers' advice"}


def read():
    d = {}
    for line in TABLE.read_text().splitlines():
        m = ROW.match(line)
        if m and m.group(1) not in d:
            d[m.group(1)] = tuple(float(x) for x in m.groups()[1:])
    assert {k for k, *_ in ORDER} <= set(d), d.keys()
    assert d["agent_specific"][0] == -0.271 and d["form_agent_specific_principles"][0] == -0.249
    assert d["researcher"][0] == -0.052 and d["form_researcher_steps"][0] == -0.059
    return d


def draw(d, size, fsz, msz, path):
    fig, ax = plt.subplots(figsize=size)
    ys, y, labels, ticks = {}, 0.0, [], []
    for key, label, src, rew, g in ORDER:
        if key in ("form_agent_specific_principles", "form_researcher_steps"):
            y += 1.0
        elif ys:
            y += 1.0 + (0.9 if g in (1, 2) else 0)
        ys[key] = y
    for g, name in GROUP.items():
        first = min(ys[k] for k, *_, gg in ORDER if gg == g)
        ax.text(-0.445, first - 0.62, name, fontsize=fsz, fontweight="bold", ha="left", va="bottom", color=fs.INK)
    for key, label, src, rew, g in ORDER:
        dv, lo, hi = d[key]
        kw = fs.marker_kw(src, size=msz)
        if rew:
            kw["markerfacecolor"] = "white"
        ax.errorbar(dv, ys[key], xerr=[[dv - lo], [hi - dv]], elinewidth=1.2, zorder=3, **kw)
        ax.text(hi + 0.012, ys[key], f"{dv:+.2f}".replace("-", "\u2212"), va="center", ha="left", fontsize=fsz - 1, color=fs.INK)
        labels.append(label)
        ticks.append(ys[key])
    fs.zero_line(ax)
    ax.set_yticks(ticks, labels)
    ax.invert_yaxis()
    ax.set_xlim(-0.45, 0.16)
    ax.set_ylim(max(ticks) + 0.6, -1.0)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, labelsize=fsz)
    ax.tick_params(axis="x", labelsize=fsz - 1)
    ax.set_xlabel("Change in regret vs no skill (lower is better), 95% CI", fontsize=fsz)
    fs.save(fig, path)
    plt.close(fig)


def main():
    fs.use()
    d = read()
    draw(d, (fs.SINGLE * 1.5, 2.2), 7, 4.5, PAPER / "form_content")
    for k, v in d.items():
        print(k, v)


if __name__ == "__main__":
    main()
