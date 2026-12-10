"""Score agent run logs against the exact oracle.

Per-episode scoring replays the agent's actions through the exact belief updates and sums
expected regret (the advantage lost) at every decision point:

    measure i with k left:   V(s, k) - Q(s, k, i)
    stop early / choose j:   V(s, k) - E[v_j | s]

By the performance-difference lemma the sum is an unbiased, low-variance estimate of
V*(task) - V^agent(task), so we can score expected uptake exactly instead of averaging
noisy realized rewards over many sampled worlds. Realized reward is reported too.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from statistics import mean as _mean

from . import oracle as O
from .schema import Task


SCORE_UNITS = "mmol/g"
CO2_MG_PER_MMOL = 44.01  # 1 mmol/g of CO2 = 44.01 mg/g
UNIT_SCALE = {"mmol/g": 1.0, "mg/g": 1.0 / CO2_MG_PER_MMOL}


def unit_scale(task: Task) -> float:
    """Factor converting a task's uptake units to mmol/g, so that regret and VOI add up across tasks."""
    try:
        return UNIT_SCALE[task.units]
    except KeyError:
        raise ValueError(f"{task.task_id}: unknown units {task.units!r}") from None


# Fields of a score_log record that are uptake values (converted to mmol/g); ratios are unit-free.
VALUE_FIELDS = ("reward", "measure_regret", "stop_regret", "choice_regret", "regret", "failure_regret", "available_voi",
                "margin", "expected_value")


UTILITY_FIELDS = VALUE_FIELDS

def score_log(task: Task, log: dict) -> dict:
    """Score one episode against the oracle. All value fields are in mmol/g whatever units the task is
    written in (the units_mg_per_g invariance variants would otherwise weigh 44x in aggregates)."""
    rec = _score_log(task, log)
    try:
        f = unit_scale(task)
    except ValueError:
        raise ValueError(f"unsupported scoring units: {task.units!r}") from None
    native = {key: rec[key] for key in UTILITY_FIELDS if key in rec}
    for key, value in native.items():
        if value is not None:
            rec[key] = value * f
    rec.update(unit_scale=f, utility_scale=f, units=SCORE_UNITS,
               native_units=task.units, native_utilities=native)
    return rec


def _score_log(task: Task, log: dict) -> dict:
    M = O.Model.from_task(task)
    s, k = M.prior(task), task.budget
    o = task.oracle or O.annotate(task)
    roles = {v: r for r, v in task.meta.get("roles", {}).items()}
    measure_regret, chosen, first = 0.0, None, None
    measured = []
    for act in log.get("actions", []):
        cid = task.candidate(act["candidate"]).id
        if act["type"] == "measure" and k > 0:
            a = M.action_index(cid, act.get("condition"))
            measure_regret += M.value(s, k) - M.q(s, k, a)
            measured.append(M.key(a))
            first = first or M.key(a)
            s, k = M.update(s, a, act["observed"]), k - 1
        elif act["type"] == "choose":
            chosen = cid
            stop_regret = M.value(s, k) - M.terminal_value(s)
            choice_regret = M.terminal_value(s) - M.mean(s, M.ids.index(cid))
            break
    if first is None and chosen is not None:
        first = O.STOP  # chose without measuring
    first_cand = first.split("@")[0] if first and first != O.STOP else None
    available = o["v_opt"] - o["v_no_measure"]
    rec = {
        "task_id": task.task_id, "agent": log.get("agent"), "family": task.family,
        "framing": log.get("framing", task.framing), "group_id": task.group_id, "split": task.split,
        "completed": chosen is not None, "measured": measured, "first_measure": first,
        "first_measure_candidate": first_cand, "first_measure_role": roles.get(first_cand),
        "first_measure_condition": first.split("@", 1)[1] if first and "@" in first else None,
        "chosen": chosen,
        # Free measurements + zero VOI: every action is optimal, so the task says nothing about
        # the agent; excluded from accuracy (None). With costs, "stop" is then the unique answer.
        "first_measure_optimal": None if (o["voi_zero"] and not o.get("has_costs")) else (first in o["best_measure"]),
        "margin": o["margin"],
        "invalid_actions": log.get("invalid_actions", 0), "reward": log.get("reward"),
        "available_voi": available, "meta": task.meta,
    }
    if chosen is None:
        # An episode that never chose (time/token limit, API error, refusal, truncation) is charged
        # as if it had then stopped and picked the worst material: no failure can score better than
        # any completion of the same trajectory. (Charging the available VOI instead would make a
        # failure count as optimal on tasks where stopping is optimal.)
        worst = M.value(s, k) - min(M.mean(s, i) for i in range(len(M.ids)))
        rec.update(regret=math.nan, measure_regret=measure_regret, choice_regret=math.nan, voi_captured=math.nan,
                   choice_optimal=False, failure_regret=measure_regret + worst)
        return rec
    regret = measure_regret + stop_regret + choice_regret
    rec.update(
        measure_regret=measure_regret, stop_regret=stop_regret, choice_regret=choice_regret, regret=regret,
        choice_optimal=choice_regret < 1e-9,
        expected_value=o["v_opt"] - regret,
        voi_captured=(1 - regret / available) if available > 1e-9 else None,
        first_measure_voi_frac=((o["q"][first] - o["v_no_measure"]) / available
                                if first and first in o["q"] and available > 1e-9 and task.budget == 1 else None),
    )
    return rec


def _avg(xs):
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return _mean(xs) if xs else None


def summarize(records: list[dict], by=("agent", "family")) -> list[dict]:
    """Per group: n, completion, first-action accuracy (tasks where it is defined), choice
    accuracy, and the PRIMARY metric, normalized regret = sum(regret) / sum(available VOI)
    (a ratio of sums: per-task ratios are heavy-tailed when the available VOI is small)."""
    groups = defaultdict(list)
    for r in records:
        groups[tuple(r[b] for b in by)].append(r)
    out = []
    for key, rs in sorted(groups.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
        out.append({**dict(zip(by, key)), "n": len(rs),
                    "completed": _avg([float(r["completed"]) for r in rs]),
                    "first_measure_acc": _avg([None if r["first_measure_optimal"] is None else
                                               float(r["first_measure_optimal"]) for r in rs]),
                    "choice_acc": _avg([float(r["choice_optimal"]) for r in rs]),
                    "norm_regret": norm_regret(rs),
                    "voi_captured": _avg([r.get("voi_captured") for r in rs]),
                    "regret": _avg([r.get("regret") for r in rs]),
                    "reward": _avg([r.get("reward") for r in rs])})
    return out


def penalized_regret(r: dict) -> float:
    """Regret of a completed episode, or the failure regret of an incomplete one."""
    value = r.get("regret", math.nan)
    if not math.isnan(value):
        return value
    return r.get("failure_regret", r["available_voi"])


def norm_regret(rs: list[dict]) -> float | None:
    """sum(regret) / sum(available VOI); an incomplete episode counts with its failure regret
    (see score_log), so failures are penalized rather than dropped."""
    num = sum(penalized_regret(r) for r in rs)
    den = sum(r["available_voi"] for r in rs)
    return num / den if den > 1e-12 else None


def cluster_bootstrap(records: list[dict], stat, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05):
    """Percentile CI for stat(records), resampling whole groups (pairs, sweeps, invariance sets,
    framing replicates) since tasks within a group are not independent."""
    import random as _r
    groups = defaultdict(list)
    for r in records:
        groups[r["group_id"]].append(r)
    keys = sorted(groups)
    rng = _r.Random(seed)
    vals = []
    for _ in range(n_boot):
        sample = [x for k in (rng.choice(keys) for _ in keys) for x in groups[k]]
        v = stat(sample)
        if v is not None:
            vals.append(v)
    vals.sort()
    if not vals:
        return None, None
    return vals[int(alpha / 2 * len(vals))], vals[int((1 - alpha / 2) * len(vals)) - 1]


def accuracy_by_margin(records: list[dict], edges=(0.1, 0.25, 0.5, 1.0)) -> dict:
    """First-action accuracy binned by the oracle's relative margin (margin / available VOI):
    small-margin errors cost little; large-margin errors are the informative ones."""
    bins = defaultdict(list)
    for r in records:
        if r["first_measure_optimal"] is None or r["available_voi"] <= 1e-12:
            continue
        rel = r["margin"] / r["available_voi"]
        b = next((e for e in edges if rel <= e), float("inf"))
        bins[(r["agent"], b)].append(float(r["first_measure_optimal"]))
    return {k: (round(_mean(v), 3), len(v)) for k, v in sorted(bins.items())}


PAIR_OUTCOMES = {("uncertain", "longshot"): "correct_switch", ("uncertain", "uncertain"): "always_uncertain",
                 ("longshot", "longshot"): "always_longshot", ("longshot", "uncertain"): "inverted"}


def flip_pair_outcomes(records: list[dict]) -> dict:
    """For each (agent, framing, pair_type): how often the agent's measurement switches
    correctly when only the known material's value changes."""
    members = defaultdict(dict)
    for r in records:
        if r["family"] != "flip_pair":
            continue
        members[(r["agent"], r["framing"], r["meta"]["pair_type"], r["group_id"])][r["meta"]["member"]] = r
    tally = defaultdict(Counter)
    for (agent, framing, ptype, _), m in members.items():
        if "u" in m and "l" in m:
            key = (m["u"]["first_measure_role"], m["l"]["first_measure_role"])
            tally[(agent, framing, ptype)][PAIR_OUTCOMES.get(key, "other")] += 1
    return {k: dict(v) for k, v in tally.items()}


def sweep_curve(records: list[dict], bin_width: float = 0.25) -> dict:
    """P(first measurement = uncertain material U) vs the known material's value b on a
    normalized axis x = (b - lo) / (hi - lo), where [lo, hi] is U's disagreement range.
    x < 0: U's worst case beats K; x > 1: K beats U's best case; both mean U is not worth
    measuring. The oracle curve is 0 outside (and sometimes near the edges of) [0, 1]."""
    curves = defaultdict(lambda: defaultdict(list))
    for r in records:
        if r["family"] != "sweep" or r["first_measure"] is None:
            continue  # an episode that never acted says nothing about where the agent switches
        p = r["meta"]["params"]
        x = (r["meta"]["b"] - p["lo"]) / (p["hi"] - p["lo"])
        curves[r["agent"]][round(x / bin_width) * bin_width].append(float(r["first_measure_role"] == "uncertain"))
    return {a: {k: round(_mean(v), 3) for k, v in sorted(c.items())} for a, c in curves.items()}


def invariance_consistency(records: list[dict], tasks_by_id: dict) -> dict:
    """Fraction of invariance groups where the agent's first measurement targets the same
    underlying material (tracked by name, undoing renames) across all transforms."""
    groups = defaultdict(dict)
    for r in records:
        if r["family"] != "invariance" or not r["first_measure_candidate"]:
            continue
        t = tasks_by_id[r["task_id"]]
        name = t.candidate(r["first_measure_candidate"]).name
        name = {n: o for o, n in t.meta.get("rename", {}).items()}.get(name, name)
        groups[(r["agent"], r["group_id"])][r["meta"]["transform"]] = name
    agg = defaultdict(list)
    for (agent, _), g in groups.items():
        agg[agent].append(float(len(set(g.values())) == 1))
    return {a: _mean(v) for a, v in agg.items()}


def pair_outcomes(records: list[dict], family: str, members: tuple[str, str]) -> dict:
    """Generic analysis for families of task pairs that differ in one feature. Per
    (agent, framing): optimal for both members / only one / neither, and how often the agent
    made the SAME first measurement in both (i.e. ignored the feature that changed)."""
    a, b = members
    groups = defaultdict(dict)
    for r in records:
        if r["family"] == family:
            groups[(r["agent"], r["framing"], r["group_id"])][r["meta"]["member"]] = r
    tally = defaultdict(Counter)
    for (agent, framing, _), m in groups.items():
        if a in m and b in m:
            x, y = m[a]["first_measure_optimal"], m[b]["first_measure_optimal"]
            tally[(agent, framing)]["both" if x and y else f"{a}_only" if x else f"{b}_only" if y else "neither"] += 1
            tally[(agent, framing)]["same_measurement"] += m[a]["first_measure"] == m[b]["first_measure"]
    return {k: dict(v) for k, v in tally.items()}


def application_pair_outcomes(records: list[dict]) -> dict:
    """iso_application_pair: same materials, DAC vs flue-gas target."""
    return pair_outcomes(records, "iso_application_pair", ("dac", "flue"))


def shared_pair_outcomes(records: list[dict]) -> dict:
    """shared_flip_pair: same marginals, with vs without the shared-error link.
    `independent_only` = the agent ignores the stated link."""
    return pair_outcomes(records, "shared_flip_pair", ("independent", "correlated"))
