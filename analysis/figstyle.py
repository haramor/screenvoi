"""House style for every paper figure. Import this module and call `use()` before plotting.

Rules:
- Hue means skill source, nothing else. Each source keeps one colour and one marker in every figure.
- Controls are neutral: no skill = hollow grey circle, generic advice (condition key "placebo") = filled grey, expert procedure = black diamond.
- Models are never colour-coded; they are named by direct labels.
- Regret components (measure / stop / choice) use a grey ramp, so they never clash with sources.
- Normalized regret everywhere (lower is better); effects are shown as change from "no skill" with 95% CIs.
- Serif type (Times New Roman; STIX, a Times-compatible face, where it is not installed), clean black axes,
  no grid, no hatching. Vector PDF, fonts embedded as TrueType, 8 pt text at print size.
"""
import matplotlib as mpl

# Print sizes (inches) for a two-column workshop template.
SINGLE = 3.25
DOUBLE = 6.75

INK = "#191919"        # titles, values, labels
INK2 = "#666666"       # axis ticks, legend, secondary text
AXIS = INK            # axis lines and ticks

# Skill sources. Five hues from the reference categorical palette, chosen so EVERY pair stays apart
# (scatter plots compare all pairs): worst all-pairs protan/deutan dE 8.3, normal-vision dE 17.2 (OKLab x100).
# Yellow is below 3:1 contrast on white, so yellow marks always carry a direct label or a legend entry.
SOURCE = {
    "researcher":     {"color": "#257de0", "marker": "o", "label": "Researchers"},
    "textbook":       {"color": "#008a17", "marker": "s", "label": "Textbook"},
    "agent_specific": {"color": "#f2a600", "marker": "^", "label": "Agent-specific"},
    "model":          {"color": "#00b894", "marker": "v", "label": "Model-written"},
    "learned":        {"color": "#ec4647", "marker": "P", "label": "Learned from feedback"},
    # controls
    "none":           {"color": "#666666", "marker": "o", "label": "No skill", "hollow": True},
    "placebo":        {"color": "#9c9c9c", "marker": "o", "label": "Generic advice"},
    "expert":         {"color": INK,       "marker": "D", "label": "Expert procedure"},
}
SOURCE_ORDER = ["researcher", "textbook", "agent_specific", "model", "learned", "placebo", "expert"]

# Regret components: ordinal grey ramp (lightest step still >= 2:1 on white), separated by thin white edges.
COMPONENT = {
    "choice":  {"color": "#3a3a3a", "label": "Choice regret"},
    "stop":    {"color": "#7a7a7a", "label": "Stop regret"},
    "measure": {"color": "#b0b0b0", "label": "Measure regret"},
}
COMPONENT_ORDER = ["choice", "stop", "measure"]


def condition_source(cond):
    """Map a run's condition name to its source key."""
    if cond == "none" or cond == "placebo":
        return cond
    if cond.startswith("expert"):
        return "expert"
    if cond.startswith("researcher"):
        return "researcher"
    if cond.startswith("model_"):
        return "model"
    if cond.startswith("learned"):
        return "learned"
    if cond.startswith("textbook"):
        return "textbook"
    if cond.startswith("agent_specific"):
        return "agent_specific"
    raise KeyError(cond)


def marker_kw(source, size=5):
    s = SOURCE[source]
    face = "white" if s.get("hollow") else s["color"]
    return dict(marker=s["marker"], markersize=size, markerfacecolor=face, markeredgecolor=s["color"],
                markeredgewidth=1.0, color=s["color"], linestyle="none")


def use():
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "legend.fontsize": 7, "axes.titleweight": "normal", "axes.titlelocation": "left",
        "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": False, "axes.axisbelow": True,
        "xtick.direction": "out", "ytick.direction": "out", "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.minor.visible": False,
        "lines.linewidth": 0.9, "errorbar.capsize": 0,
        "legend.frameon": False, "legend.handlelength": 1.2, "legend.borderaxespad": 0.2,
        "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def zero_line(ax, axis="x"):
    """Reference line for 'no change from no skill'."""
    (ax.axvline if axis == "x" else ax.axhline)(0, color=INK2, linewidth=0.8, linestyle=(0, (2, 2)), zorder=1)


def save(fig, path):
    """Write <path>.pdf, creating the directory if needed."""
    from pathlib import Path
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(path) + ".pdf")
