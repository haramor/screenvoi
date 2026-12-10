"""Paper Figures 8 and 9, parsed from results tables (no rescoring); every number drawn is checked by asserts.

kinds_change (Figure 9, fig:kinds-change) -- Where on the hard tasks the skills help. Change in normalized regret vs no skill (lower is
  better; 95% group-bootstrap CI, 2000 resamples), Claude Haiku 5.5, Hard200, original harness (stateless Python tool),
  blinded skill files; 3 runs per condition pooled per task (2 for the round-3 learned skills). Regret is normalized
  within each kind of hard task. Linked errors (hard_shared): an agent that ignores the link either makes the wrong
  final choice after measuring (37 tasks) or picks the wrong first measurement (63 tasks). Plan ahead (hard_plan):
  one-step value of information picks the wrong first measurement (84 tasks), or says no single measurement pays for
  itself although a sequence of them does, so the agent should not stop (16 tasks).
  Source: results/skill_table_original_harness_haiku.txt, section "diff vs none by hard_kind".

chemistry_removed (Figure 8, fig:chem-removed) -- Skill effects with and without the chemistry story. Change in normalized regret vs no
  skill (95% group-bootstrap CI) for Claude Haiku 5.5 on Hard200 with the v2b harness, 3 runs per condition, with the
  usual scientific framing (filled) and an abstract framing with no chemistry words in the prompt (hollow). The measure
  tool's description says "CO2 uptake" in both versions.
  Sources: results/framing_sci_vs_abstract.txt, results/skill_table_haiku_v2b.txt,
  results/skill_table_haiku_abstract.txt.

Usage: python analysis/fig_kinds_chemistry.py  ->  paper/figs/{kinds_change,chemistry_removed}.pdf
"""
import re
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import figstyle as fs

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
PAPER = ROOT / "paper" / "figs"
HAIKU_OLD = RES / "skill_table_original_harness_haiku.txt"
V2B = RES / "skill_table_haiku_v2b.txt"
FRAMING = RES / "framing_sci_vs_abstract.txt"
ABSTRACT = RES / "skill_table_haiku_abstract.txt"

NUM = r"([+-]?[\d.]+)"
CI = rf"{NUM} \[{NUM},{NUM}\]"
LABEL = {"none": "No skill", "placebo": "Generic advice", "textbook": "Textbook",
         "model_claude-sonnet-5.5": "Written by Sonnet", "model_gemini-4-hydrogen": "Written by Gemini",
         "expert_procedure": "Expert procedure", "learned_nofeedback_r3": "Rewritten, no feedback",
         "agent_specific": "Agent-specific", "model_gpt-6.2-sol": "Written by GPT",
         "learned_feedback_r3": "Learned from feedback"}
# Rows of the kinds figure, top to bottom: conditions by total regret on Hard200, highest first.
KIND_ORDER = ["placebo", "textbook", "model_claude-sonnet-5.5", "model_gemini-4-hydrogen", "expert_procedure",
              "learned_nofeedback_r3", "agent_specific", "model_gpt-6.2-sol", "learned_feedback_r3"]


def ci_err(d, lo, hi):
    return [[d - lo], [hi - d]]


def block_lines(path, block):
    """Lines of one '== <block>' section, up to the next '== ' header."""
    out, inside = [], False
    for line in path.read_text().splitlines():
        if line.startswith("== "):
            inside = line.strip() == f"== {block}"
            continue
        if inside:
            out.append(line)
    assert out, (path, block)
    return out


def diff_vs_none(path, block):
    """Main rows of a skill_table block: {cond: (diff, lo, hi)} and the no-skill regret."""
    rows, none = {}, None
    for line in block_lines(path, block):
        if line.startswith("-- "):
            break
        t = line.split()
        if not t or t[0] in ("condition", "components:"):
            continue
        if t[0] == "none":
            none = float(t[3])
            continue
        m = re.match(rf"^(\S+)\s+\d+\s+\d+\s+[\d.]+\s+{CI}", line)
        rows[m.group(1)] = tuple(map(float, m.groups()[1:]))
    return rows, none


def text_ctx(fsz, tsz):
    return plt.rc_context({"font.size": fsz, "axes.titlesize": fsz, "axes.labelsize": fsz, "legend.fontsize": fsz,
                           "xtick.labelsize": tsz, "ytick.labelsize": tsz})


# ---------------------------------------------------------------- 1. change by kind of hard task
KINDS = ["linked_choice", "linked_first", "lookahead_first", "lookahead_stop"]
KIND_TITLE = {"linked_choice": ("Linked errors", "final choice"), "linked_first": ("Linked errors", "what to measure first"),
              "lookahead_first": ("Plan ahead", "what to measure first"), "lookahead_stop": ("Plan ahead", "when to stop")}


def read_kinds():
    lines = block_lines(HAIKU_OLD, "claude-haiku-5.5 / eval_hard200")
    i = next(k for k, l in enumerate(lines) if l.startswith("-- diff vs none by hard_kind"))
    head = re.findall(r"(\w+) \(n=(\d+)\)", lines[i + 1])
    assert [h[0] for h in head] == KINDS
    n = {k: int(v) for k, v in head}
    assert n == {"linked_choice": 37, "linked_first": 63, "lookahead_first": 84, "lookahead_stop": 16}
    rows = {}
    for line in lines[i + 2:]:
        t = line.split()
        if not t:
            break
        v = [float(x) for m in re.findall(CI, line) for x in m]
        assert len(v) == 12, line
        rows[t[0]] = {k: tuple(v[3 * j:3 * j + 3]) for j, k in enumerate(KINDS)}
    assert rows["learned_feedback_r3"]["linked_first"] == (-0.576, -0.848, -0.340)
    assert rows["placebo"]["lookahead_stop"] == (0.033, -0.060, 0.139)
    return rows, n


def fig_kinds(size, fsz, tsz, msz, path, wspace=0.15):
    rows, n = read_kinds()
    cond = KIND_ORDER
    assert set(cond) == set(rows), (set(cond) ^ set(rows))
    with text_ctx(fsz, tsz):
        fig, axes = plt.subplots(1, 4, figsize=size, sharey=True, sharex=True, gridspec_kw={"wspace": wspace})
        for ax, k in zip(axes, KINDS):
            for y, c in enumerate(cond):
                d, lo, hi = rows[c][k]
                ax.errorbar(d, y, xerr=ci_err(d, lo, hi), elinewidth=1.0, zorder=3, **fs.marker_kw(fs.condition_source(c), msz))
            fs.zero_line(ax)
            ax.set_title(f"{KIND_TITLE[k][0]} ({n[k]} tasks):\n{KIND_TITLE[k][1]}", pad=4)
            ax.tick_params(axis="y", length=0)
        axes[0].set_yticks(range(len(cond)), [LABEL[c] for c in cond])
        axes[0].set_ylim(len(cond) - 0.5, -0.5)
        axes[0].set_xlim(-0.9, 0.4)
        axes[0].set_xticks([-0.8, -0.4, 0.0], ["\u22120.8", "\u22120.4", "0"])
        for ax in axes[1:]:
            ax.spines["left"].set_visible(False)
        fig.supxlabel("Change in regret vs no skill (lower is better), 95% CI", fontsize=fsz, y=-0.03)
        fs.save(fig, path)
        plt.close(fig)
    return rows, n


# ---------------------------------------------------------------- 4. with vs without chemistry
COND4 = ["placebo", "expert_procedure", "model_gpt-6.2-sol", "learned_feedback_r3"]   # fig_components order


def read_framing():
    rows, none = {}, None
    for line in block_lines(FRAMING, "claude-haiku-5.5 / eval_hard200"):
        m = re.match(r"^none\s+3/3\s+\d+\s+([\d.]+)\s+([\d.]+)", line)
        if m:
            none = tuple(map(float, m.groups()))
            continue
        m = re.match(rf"^(\S+)\s+3/3\s+\d+\s+[\d.]+\s+[\d.]+\s+{CI}\s+{CI}\s+{CI}\s+{CI}", line)
        if m:
            v = list(map(float, m.groups()[1:]))
            rows[m.group(1)] = dict(sci=tuple(v[3:6]), abs=tuple(v[6:9]), did=tuple(v[9:12]))
    assert none == (0.561, 0.473) and set(rows) == set(COND4)
    sci, n_sci = diff_vs_none(V2B, "claude-haiku-5.5 / eval_hard200")
    ab, n_ab = diff_vs_none(ABSTRACT, "claude-haiku-5.5 / eval_hard200")
    assert (n_sci, n_ab) == none and all(rows[c]["sci"] == sci[c] and rows[c]["abs"] == ab[c] for c in COND4)
    assert all(rows[c]["abs"][2] < 0 for c in COND4)                       # every skill still helps
    assert rows["learned_feedback_r3"]["did"] == (0.104, 0.001, 0.214)
    assert rows["model_gpt-6.2-sol"]["did"] == (0.120, 0.004, 0.242)
    return rows, none


def fig_chem(size, fsz, tsz, msz, path):
    rows, none = read_framing()
    off = 0.17
    with text_ctx(fsz, tsz):
        fig, ax = plt.subplots(figsize=size)
        for y, c in enumerate(COND4):
            r = rows[c]
            ax.plot([r["sci"][0], r["abs"][0]], [y - off, y + off], color="#b0b0b0", linewidth=0.7, zorder=2)
            for key, dy, hollow in (("sci", -off, False), ("abs", off, True)):
                d, lo, hi = r[key]
                kw = fs.marker_kw(fs.condition_source(c), msz)
                if hollow:
                    kw["markerfacecolor"] = "white"
                ax.errorbar(d, y + dy, xerr=ci_err(d, lo, hi), elinewidth=1.0, zorder=3, **kw)
        fs.zero_line(ax)
        ax.set_yticks(range(len(COND4)), [LABEL[c] for c in COND4])
        ax.set_ylim(len(COND4) - 0.45, -0.55)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.set_xlim(-0.5, 0.08)
        ax.set_xlabel("Change in regret vs no skill (lower is better), 95% CI")
        g = dict(marker="o", markersize=msz, markeredgecolor=fs.INK2, markeredgewidth=1.0, linestyle="none")
        handles = [Line2D([], [], markerfacecolor=fs.INK2, label=f"With chemistry (no skill {none[0]:.3f})", **g),
                   Line2D([], [], markerfacecolor="white", label=f"Without chemistry (no skill {none[1]:.3f})", **g)]
        ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=1, handletextpad=0.3)
        fs.save(fig, path)
        plt.close(fig)
    return rows, none


def main():
    fs.use()
    rows, n = fig_kinds((fs.DOUBLE, 2.5), 7, 7, 4, PAPER / "kinds_change")
    chem, cn = fig_chem((fs.SINGLE, 2.1), 7, 7, 4, PAPER / "chemistry_removed")
    print("kinds (n):", n)
    for c in rows:
        print(f"  {LABEL[c]:24s}", "  ".join(f"{k} {rows[c][k][0]:+.3f}" for k in KINDS))
    print("chemistry: no skill", cn, {LABEL[c]: (r["sci"][0], r["abs"][0], r["did"][0]) for c, r in chem.items()})


if __name__ == "__main__":
    main()
