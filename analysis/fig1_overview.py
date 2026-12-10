"""Figure 1 of the workshop paper: what a task is, what the agent gets, how the optimal plan is computed and how the
agent is scored -- with ONE real hard task (hard_shared-s09-0042) and Claude Haiku 5.5's two logged episodes on it.

Every number drawn is computed here from the task file and checked against the logs (asserts):
  task      data/eval_hard200.jsonl.gz, hard_shared-s09-0042: 5 materials, each with two predictions and their stated
            probabilities; 4 of them share one hidden error factor; 1 free, exact measurement.
  values    voi_bench.oracle.annotate: the exact value of measuring each material (expected uptake gained).
  episodes  Claude Haiku 5.5, seed 0 (logs/runs/llm/..., original Python tool):
              no skill          measures QZ-257, chooses PD-664
              expert procedure  measures PD-664, chooses RW-507
            regret and its split from voi_bench.metrics.score_log.
Style: figstyle.py (hue = skill source only; the optimal plan and all non-skill marks are black/grey; regret parts use
the grey ramp of the other figures).

Usage: python analysis/fig1_overview.py  ->  paper/figs/fig1_overview.pdf
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402

import figstyle as F  # noqa: E402
from voi_bench import oracle as O  # noqa: E402
from voi_bench.metrics import score_log  # noqa: E402
from voi_bench.schema import load_tasks  # noqa: E402

RUNS = REPO / "logs" / "runs"
TASK_ID = "hard_shared-s09-0042"
LOGS = {"none": RUNS / "llm/skills/claude-haiku-5.5/none/eval_hard200.jsonl",
        "expert": RUNS / "llm/skills_blind/claude-haiku-5.5/expert_procedure/eval_hard200.jsonl"}
OUT = REPO / "paper/figs/fig1_overview"

# ------------------------------------------------------------------ data, with checks
task = next(t for t in load_tasks(REPO / "data/eval_hard200.jsonl.gz") if t.task_id == TASK_ID)
assert task.budget == 1 and not task.noise and not task.costs
name = {c.id: c.name for c in task.candidates}
cand = {c.id: c for c in task.candidates}
orc = O.annotate(task)
VOI = orc["voi"]
AVAIL = orc["v_opt"] - orc["v_no_measure"]
group = task.context["shared_groups"][0]
assert len(task.context["shared_groups"]) == 1 and set(group["members"]) == {"A", "C", "D", "E"}
assert orc["best_measure"] == ["C"] and name["C"] == "PD-664" and name["B"] == "QZ-257"


def read_log(path):
    recs = [json.loads(line) for line in open(path) if f'"task_id": "{TASK_ID}"' in line[:80]]
    assert len(recs) == 1
    return recs[0]


LOG = {k: read_log(p) for k, p in LOGS.items()}
SC = {k: score_log(task, d) for k, d in LOG.items()}
assert [a["candidate"] for a in LOG["none"]["actions"]] == ["B", "C"]
assert [a["candidate"] for a in LOG["expert"]["actions"]] == ["C", "A"]
assert all(d["model"] == "anthropic/claude-haiku-5.5" and d["seed"] == 0 for d in LOG.values())
REG = {k: SC[k]["regret"] for k in SC}
assert abs(REG["none"] - SC["none"]["measure_regret"]) < 1e-9 and REG["expert"] < 1e-9
assert abs(REG["none"] - (VOI["C"] - VOI["B"])) < 1e-9

ROWS = ["C", "A", "D", "E", "B"]  # linked group first (PD-664 on top), the unlinked material last

# ------------------------------------------------------------------ drawing helpers (inches)
F.use()
W, H = F.DOUBLE, 2.45
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")
GREY = "#7a7a7a"
LIGHT = "#d9d9d9"
FS, SM = 7.5, 6.8
COLW = [1.5, 1.5, 1.5, 1.5]
GAP = (W - sum(COLW)) / 3
X = [sum(COLW[:k]) + GAP * k for k in range(4)]
TOP = H - 0.05


def text(x, y, s, size=FS, **kw):
    kw.setdefault("va", "top")
    kw.setdefault("ha", "left")
    kw.setdefault("color", F.INK)
    return ax.text(x, y, s, fontsize=size, **kw)


def header(k, title):
    x = X[k]
    ax.add_patch(plt.Circle((x + 0.075, TOP - 0.085), 0.072, fill=False, linewidth=0.7, color=F.INK))
    text(x + 0.075, TOP - 0.085, str(k + 1), size=7, ha="center", va="center")
    text(x + 0.2, TOP - 0.005, title, size=8.5, weight="bold")
    ax.plot([x, x + COLW[k]], [TOP - 0.2, TOP - 0.2], color=F.INK, linewidth=0.6)
    if k < 3:
        xa = x + COLW[k] + GAP / 2
        ax.annotate("", xy=(xa + 0.05, H / 2), xytext=(xa - 0.05, H / 2),
                    arrowprops=dict(arrowstyle="-|>", color=F.INK, linewidth=0.7, mutation_scale=6))


def marker(x, y, src, size=4.6):
    ax.plot([x], [y], **{"linestyle": "none", **F.marker_kw(src, size=size)})


# ------------------------------------------------------------------ 1. the task
header(0, "A decision task")
x0 = X[0]
text(x0, TOP - 0.26, "Pick the material with the highest\nCO$_2$ uptake. One free measurement.", size=SM)
y_top, dy = TOP - 0.68, 0.2
lo, hi = 3.0, 12.0
px0, px1 = x0 + 0.5, x0 + COLW[0] - 0.22


def px(v):
    return px0 + (v - lo) / (hi - lo) * (px1 - px0)


for r, cid in enumerate(ROWS):
    y = y_top - r * dy - (0.08 if cid == "B" else 0)
    c = cand[cid]
    text(x0, y, c.name, size=SM, va="center")
    ax.plot([px(min(c.support)), px(max(c.support))], [y, y], color=LIGHT, linewidth=0.8, zorder=1)
    for v, p in zip(c.support, c.probs):
        ax.plot([px(v)], [y], "o", markersize=2.2 + 5.0 * p ** 0.5, color=F.INK, markeredgewidth=0, zorder=2)
ylink0, ylink1 = y_top + 0.06, y_top - 3 * dy - 0.06
bx = px1 + 0.07
ax.plot([bx - 0.03, bx, bx, bx - 0.03], [ylink0, ylink0, ylink1, ylink1], color=F.INK, linewidth=0.6)
text(bx + 0.04, (ylink0 + ylink1) / 2, "linked\nerrors", size=SM - 0.6, va="center", rotation=90, ha="left",
     linespacing=0.9)
ya = y_top - 4 * dy - 0.25
ax.plot([px(lo), px(hi)], [ya, ya], color=F.INK, linewidth=0.5)
for v in (4, 8, 12):
    ax.plot([px(v)] * 2, [ya, ya - 0.03], color=F.INK, linewidth=0.5)
    text(px(v), ya - 0.04, f"{v}", size=SM - 0.6, ha="center")
text((px(lo) + px(hi)) / 2, ya - 0.15, "predicted uptake (mmol/g)", size=SM - 0.6, ha="center")
text(x0, ya - 0.33, "Dot size: stated probability of each\nprediction. 3,987 tasks of 18 kinds,\nplus 200 hard tasks.",
     size=SM - 0.4, color=GREY)

# ------------------------------------------------------------------ 2. the agent and its skill
header(1, "An LLM agent + skill")
x1 = X[1]
text(x1, TOP - 0.26, "A one-page skill in the prompt,\nby source:", size=SM)
groups = [("Control", [("placebo", "Generic advice")]),
          ("Knowledge", [("textbook", "Textbook"), ("researcher", "Researchers' advice")]),
          ("Model-written", [("model", "GPT, Sonnet, Gemini")]),
          ("Author-written", [("agent_specific", "Hand-written"), ("expert", "Expert procedure")]),
          ("Learned", [("learned", "From feedback")])]
y = TOP - 0.66
for gname, items in groups:
    text(x1, y, gname, size=SM - 0.4, color=GREY, va="center")
    for src, lab in items:
        marker(x1 + 0.66, y, src, size=4.0)
        text(x1 + 0.73, y, lab, size=SM - 0.4, va="center")
        y -= 0.15
    y -= 0.03
ax.plot([x1, x1 + COLW[1]], [y + 0.06, y + 0.06], color=LIGHT, linewidth=0.5)
text(x1, y - 0.02, "Tools: measure, choose, Python.", size=SM)

# ------------------------------------------------------------------ 3. the exact optimal plan
header(2, "The exact optimal plan")
x2 = X[2]
text(x2, TOP - 0.26, "Value of measuring each material\n(expected uptake gained, mmol/g):", size=SM)
y_top3 = TOP - 0.68
bx0, bscale = x2 + 0.5, 1.3
for r, cid in enumerate(ROWS):
    y = y_top3 - r * dy - (0.08 if cid == "B" else 0)
    text(x2, y, name[cid], size=SM, va="center")
    v = VOI[cid]
    ax.add_patch(Rectangle((bx0, y - 0.055), v * bscale, 0.11, color=F.INK if cid == "C" else "#b0b0b0", linewidth=0))
    text(bx0 + v * bscale + 0.04, y, f"{v:.2f}", size=SM - 0.4, va="center")
    if cid == "C":
        marker(bx0 + v * bscale + 0.3, y, "expert", size=3.8)
    if cid == "B":
        marker(bx0 + v * bscale + 0.3, y, "none", size=3.8)
ax.plot([bx0, bx0], [y_top3 + 0.1, y_top3 - 4 * dy - 0.18], color=F.INK, linewidth=0.5)
yk = y_top3 - 4 * dy - 0.3
text(x2, yk, "What Claude Haiku 5.5 measured:", size=SM - 0.4, color=GREY)
marker(x2 + 0.05, yk - 0.24, "none", size=3.8)
text(x2 + 0.12, yk - 0.24, "no skill", size=SM - 0.4, va="center")
marker(x2 + 0.68, yk - 0.24, "expert", size=3.8)
text(x2 + 0.75, yk - 0.24, "expert procedure", size=SM - 0.4, va="center")
text(x2, yk - 0.4, "PD-664 pays because its error is\nlinked to three others.", size=SM - 0.4, color=GREY)

# ------------------------------------------------------------------ 4. regret, split by step
header(3, "Score: regret, by step")
x3 = X[3]
text(x3, TOP - 0.26, "Expected uptake lost vs the optimal\nplan, split into three parts:", size=SM)
y = TOP - 0.7
for key, lab in (("measure", "what to measure"), ("stop", "when to stop"), ("choice", "final choice")):
    ax.add_patch(Rectangle((x3, y - 0.05), 0.14, 0.1, color=F.COMPONENT[key]["color"], linewidth=0))
    text(x3 + 0.2, y, lab, size=SM, va="center")
    y -= 0.16
y -= 0.1
text(x3, y, "This task (mmol/g):", size=SM, color=GREY)
y -= 0.25
sc = 1.3
for k, lab in (("none", "no skill"), ("expert", "expert")):
    marker(x3 + 0.05, y, k, size=3.8)
    text(x3 + 0.13, y, lab, size=SM, va="center")
    xb = x3 + 0.62
    m = SC[k]["measure_regret"]
    if m > 1e-9:
        ax.add_patch(Rectangle((xb, y - 0.055), m * sc, 0.11, color=F.COMPONENT["measure"]["color"], linewidth=0))
    text(xb + m * sc + 0.04, y, f"{REG[k]:.2f}", size=SM - 0.4, va="center")
    y -= 0.19
ax.plot([x3 + 0.62] * 2, [y + 0.5, y + 0.08], color=F.INK, linewidth=0.5)
text(x3, y - 0.06, "Normalized over a task set:\n0 = optimal plan, 1 = never measuring.", size=SM - 0.4, color=GREY)

F.save(fig, OUT)
print(f"VOI {{{', '.join(f'{name[k]}: {VOI[k]:.3f}' for k in ROWS)}}}  available {AVAIL:.3f}  "
      f"regret none {REG['none']:.3f}  expert {REG['expert']:.3f}")
