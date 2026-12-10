"""Which part of the handwritten skill matters (single-section ablation; paper Figure 6, fig:ablation-sections). Claude Haiku 5.5, Hard200,
v2b harness, blinded skills, 3 runs per condition; change in normalized regret vs no skill with 95% paired
group-bootstrap CIs.

Each variant keeps one of the five sections of the handwritten skill (78-131 words) and drops the rest; the full skill
is 495 words and the generic advice 479. CIs are not adjusted for multiple comparisons.
Source: results/ablation_single_section.txt, sections (A) and (B) (parsed, no rescoring).
Usage: python analysis/fig_ablation.py  ->  paper/figs/ablation_sections.pdf
"""
import re
from pathlib import Path
import matplotlib.pyplot as plt
import figstyle as fs

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "results" / "ablation_single_section.txt"
PAPER = ROOT / "paper" / "figs"
SECTION = {"s1": ("Is a measurement worth it?", 131), "s2": ("Which material to measure", 93),
           "s3": ("Weighing disagreeing predictions", 78), "s4": ("Linked errors", 109),
           "s5": ("Several or noisy measurements", 112)}
ROW = re.compile(r"^(FULL agent_specific|ablation_agent_specific__s\d|placebo)\s+(\d+)\s+(\d+)\s+([\d.]+)\s+"
                 r"([+-][\d.]+) \[([+-][\d.]+),([+-][\d.]+)\]")


def read():
    rows = {}
    for line in TABLE.read_text().splitlines():
        m = ROW.match(line)
        if not m:
            continue
        name = m.group(1)
        key = "full" if name.startswith("FULL") else ("placebo" if name == "placebo" else name.rsplit("__", 1)[1])
        if key in rows:                                  # first occurrence = the vs-none tables
            continue
        rows[key] = dict(reps=int(m.group(2)), regret=float(m.group(4)),
                         d=float(m.group(5)), lo=float(m.group(6)), hi=float(m.group(7)))
    assert set(rows) == {"full", "placebo", *SECTION}, rows.keys()
    assert all(r["reps"] == 3 for r in rows.values())
    assert abs(rows["full"]["d"] + 0.271) < 1e-9 and abs(rows["s2"]["d"] + 0.291) < 1e-9
    assert abs(rows["placebo"]["d"] + 0.084) < 1e-9
    return rows


def draw(rows, size, fsz, msz, path):
    sections = sorted(SECTION, key=lambda s: rows[s]["d"])
    order = ["full"] + sections + ["placebo"]
    label = {"full": "Full skill (all five sections, 495 words)", "placebo": "Generic advice (same length, no method)"}
    label.update({s: f"Only “{SECTION[s][0]}” ({SECTION[s][1]} words)" for s in SECTION})
    ys = {c: i + (0.5 if c in SECTION else 0) + (1.0 if c == "placebo" else 0) for i, c in enumerate(order)}
    fig, ax = plt.subplots(figsize=size)
    full = rows["full"]
    ax.axvspan(full["lo"], full["hi"], color=fs.SOURCE["agent_specific"]["color"], alpha=0.12, lw=0, zorder=0)
    ax.axvline(full["d"], color=fs.SOURCE["agent_specific"]["color"], lw=0.9, ls=(0, (3, 2)), zorder=1)
    fs.zero_line(ax)
    for c in order:
        r = rows[c]
        src = "placebo" if c == "placebo" else "agent_specific"
        kw = fs.marker_kw(src, size=msz * (1.25 if c == "full" else 1.0))
        ax.errorbar(r["d"], ys[c], xerr=[[r["d"] - r["lo"]], [r["hi"] - r["d"]]], elinewidth=1.1, zorder=3, **kw)
        if c in SECTION:
            share = r["d"] / full["d"]
            ax.text(1.02, ys[c], f"{share:.0%}", va="center", ha="left", fontsize=fsz - 1, color=fs.INK,
                    transform=ax.get_yaxis_transform(), clip_on=False)
    ax.text(1.02, ys[sections[0]] - 0.75, "share of\nfull effect", va="bottom", ha="left", fontsize=fsz - 2,
            color=fs.INK2, linespacing=1.0, transform=ax.get_yaxis_transform(), clip_on=False)
    ax.set_yticks([ys[c] for c in order], [label[c] for c in order])
    ax.get_yticklabels()[0].set_fontweight("bold")
    ax.invert_yaxis()
    ax.set_xlim(-0.45, 0.08)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, labelsize=fsz)
    ax.tick_params(axis="x", labelsize=fsz - 1)
    ax.set_xlabel("Change in regret vs no skill (lower is better), 95% CI", fontsize=fsz)
    fs.save(fig, path)
    plt.close(fig)


def main():
    fs.use()
    rows = read()
    draw(rows, (fs.DOUBLE * 0.72, 2.0), 7, 4.5, PAPER / "ablation_sections")
    for c, r in rows.items():
        print(c, r)


if __name__ == "__main__":
    main()
