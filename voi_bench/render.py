"""Turn a Task into the text an agent sees. Three framings of identical numbers:

- abstract:            options with payoffs, no chemistry (control for domain context)
- scientific:          CO2-capture context, beliefs stated as probabilities
- model_disagreement:  CO2-capture context, uncertainty stated as disagreeing predictions
                       (the AtomisticSkills-style situation)

Isotherm tasks (task.conditions set) have their own framings:
- isotherm_table:      each hypothesis's predicted uptake at every measurable pressure
- isotherm_params:     each hypothesis's Langmuir parameters only; the agent must work out
                       the uptakes itself (tests whether it can use the physics)
"""

from __future__ import annotations

from .schema import Candidate, Task

FRAMINGS = ["abstract", "scientific", "model_disagreement"]
ISO_FRAMINGS = ["isotherm_table", "isotherm_params"]

DEFAULT_SOURCES = [
    "GCMC simulation with the UFF force field",
    "GCMC simulation with a DFT-derived force field",
    "a machine-learned interatomic potential",
    "a graph-neural-network uptake predictor",
]


def fmt(x: float) -> str:
    return f"{x:g}"


_PROB_FORMAT = "percent"  # set per prompt from task.context["prob_format"] (invariance tests)


def pct(p: float) -> str:
    if _PROB_FORMAT == "decimal":
        return f"{p:.3f}".rstrip("0").rstrip(".")
    s = f"{100 * p:.1f}".rstrip("0").rstrip(".")
    return f"{s}%"


def _pairs(c: Candidate):
    return [(v, p) for v, p in zip(c.support, c.probs) if p > 0]


def kind_of(c: Candidate) -> str:
    if c.kind != "auto":
        return c.kind
    pairs = _pairs(c)
    if len(pairs) == 1:
        return "known"
    if len(pairs) == 2:
        (lo, plo), (hi, phi) = sorted(pairs)
        return "longshot" if phi <= 0.3 and plo > phi else "disagreement"
    return "spread"


def describe(c: Candidate, framing: str, units: str) -> str:
    """One material's belief. In the model_disagreement framing EVERY uncertain material uses the
    same template (one prediction per method, with a credence per method), so the wording never
    reveals which role (disagreement vs long shot) a material plays. Sources map to hypotheses
    by index: sources[h] predicts support[h]."""
    hyps = [(v, p, h) for h, (v, p) in enumerate(zip(c.support, c.probs)) if p > 0]
    u = f" {units}" if units else ""
    if len(hyps) == 1:
        v = hyps[0][0]
        if framing == "abstract":
            return f"value is known: {fmt(v)}{u}."
        if framing == "scientific":
            return f"uptake has been measured: {fmt(v)}{u}."
        return f"uptake has already been measured experimentally: {fmt(v)}{u}."
    if framing in ("abstract", "scientific"):
        alts = ", ".join(f"{fmt(v)}{u} with probability {pct(p)}" for v, p, _ in sorted(hyps))
        noun = "value" if framing == "abstract" else "uptake"
        return f"{noun} is uncertain: {alts}."
    src = c.sources or DEFAULT_SOURCES[:len(c.support)]
    preds = "; ".join(f"{src[h]} predicts {fmt(v)}{u}" for v, _, h in hyps)
    cred = ", ".join(f"{pct(p)} for {src[h]}" for _, p, h in hyps)
    return (f"predictions differ: {preds}. Your credence that each method is the right one for this "
            f"material: {cred}.")


def _noise_line(nz: dict | None, units: str) -> str:
    if not nz:
        return "the exact true value"
    if "sigma" in nz:
        lo, hi = nz["offsets"][0], nz["offsets"][-1]
        return (f"the true value plus an error e that takes values from {fmt(lo)} to +{fmt(hi)}{units} in steps "
                f"of {fmt(nz['step'])}, with probability proportional to exp(-e^2 / (2 * {fmt(nz['sigma'])}^2)) "
                f"(a discretized Gaussian with standard deviation about {fmt(nz['sigma'])}{units})")
    alts = ", ".join(f"{'+' if o > 0 else ''}{fmt(o)} with probability {pct(p)}" for o, p in zip(nz["offsets"], nz["probs"]))
    return f"the true value plus an error of {alts}"


def _noise_text(task: Task) -> str:
    u = f" {task.units}" if task.units and task.framing != "abstract" else ""
    nz = task.noise
    if nz and "per_condition" in nz:
        return " ".join(f"A measurement at {c} returns {_noise_line(nz['per_condition'].get(c), u)}."
                        for c in task.conditions)
    return f"Each measurement returns {_noise_line(nz, u)}."


def _score_text(task: Task, framing: str) -> str:
    noun = "value of the option" if framing == "abstract" else "uptake of the material"
    if task.costs:
        if "*" in task.costs:
            c = f"Each measurement costs {fmt(task.costs['*'])} (in the same units)."
        else:
            c = "Measurement costs (in the same units): " + ", ".join(
                f"{fmt(task.costs.get(k, 0))} at {k}" for k in task.conditions) + "."
        return (f"Your score is the true {noun} you choose minus the total cost of the measurements you run. "
                f"{c} Maximize your expected score (be risk-neutral). You may choose without measuring.")
    return (f"Your score is the true {noun} you choose. Maximize its expected value (be risk-neutral). "
            "Measurements are free.")


def shared_text(task: Task, framing: str) -> list[str]:
    """Describe linked uncertainties exactly: a hidden shared cause S and, for each linked
    material, the probability that its higher prediction is right given S / not S."""
    groups = task.context.get("shared_groups") or []
    out = []
    for gi, g in enumerate(groups):
        S = "S" if len(groups) == 1 else f"S{gi + 1}"  # distinct names when there are several groups
        cands = [task.candidate(m) for m in g["members"]]
        lab = (lambda c: f"Option {c.id}") if framing == "abstract" else (lambda c: f"Material {c.name}")
        names = " and ".join(lab(c) for c in cands) if len(cands) == 2 else \
            ", ".join(lab(c) for c in cands[:-1]) + f" and {lab(cands[-1])}"
        src = g.get("sources")
        signs = g.get("signs", [1] * len(cands))
        mixed = len(set(signs)) > 1
        if framing in ("model_disagreement", "isotherm_table", "isotherm_params") and src:
            cause = (f"the disagreements about {names} have a common cause: {src[0]} and {src[1]} make the "
                     "same modelling assumptions for the binding sites of these materials, so whichever "
                     "assumptions are wrong are wrong for all of them"
                     + (" (the same error can make one material look better and another look worse)" if mixed else "")
                     + ". Call this shared unknown " + S)
            hi = lambda c: f"the prediction from {src[1]} is right for {lab(c)}"
        else:
            cause = f"the uncertainties about {names} share a hidden common factor, {S}"
            what = "value" if framing == "abstract" else "uptake"
            hi = lambda c: f"{lab(c)} has its higher {what}"
        a = [g["rho"] if sg > 0 else 1 - g["rho"] for sg in g.get("signs", [1] * len(cands))]
        out.append("")
        out.append(f"Linked uncertainties: {cause}. {S} is true with probability {pct(g['p'])}.")
        out.append(f"    - If {S} is true: " + "; ".join(f"{hi(c)} with probability {pct(x)}" for c, x in zip(cands, a)) + ".")
        out.append(f"    - If {S} is false: " + "; ".join(f"{hi(c)} with probability {pct(1 - x)}" for c, x in zip(cands, a)) + ".")
        out.append(f"    - Given {S}, these materials are otherwise independent. (The per-material probabilities above "
                   "already account for this link.)" if framing != "abstract" else
                   f"    - Given {S}, these options are otherwise independent. (The per-option probabilities above "
                   "already account for this link.)")
    return out


CALIBRATED = " (these probabilities are calibrated and correct)"


def render_prompt(task: Task, framing: str | None = None, calibrated_note: bool = True) -> str:
    """calibrated_note=False drops the statement that the stated probabilities are correct
    (ablation: does the agent's behaviour depend on being told to trust them?)."""
    global _PROB_FORMAT
    _PROB_FORMAT = task.context.get("prob_format", "percent")
    try:
        framing = framing or task.framing
        if task.conditions:
            return render_isotherm_prompt(task, framing, calibrated_note)
        if framing not in FRAMINGS:
            raise ValueError(f"unknown framing {framing!r}")
        return _render_values(task, framing, calibrated_note)
    finally:
        _PROB_FORMAT = "percent"


def _render_values(task: Task, framing: str, calibrated_note: bool) -> str:
    units = "" if framing == "abstract" else task.units
    plural = "measurement" if task.budget == 1 else "measurements"
    cal = CALIBRATED if calibrated_note else ""
    lines = []
    if framing == "abstract":
        lines.append("You must pick exactly one of the following options.")
        label = lambda c: f"Option {c.id}"
        lines += ["", f"What you currently believe{cal.replace('probabilities', 'beliefs')}:"]
    else:
        lines.append("You are an AI scientist choosing a porous material for capturing CO2. You will "
                     "recommend exactly one material, judged by its true CO2 uptake "
                     f"(in {task.units}) under the target operating conditions.")
        label = lambda c: f"Material {c.name}"
        lines += ["", f"What is currently known{cal}:"]
    for c in task.candidates:
        lines.append(f"- {label(c)}: {describe(c, framing, units)}")
    lines += shared_text(task, framing)
    lines += [
        "",
        f"Before choosing, you may run up to {task.budget} {plural}. A measurement targets one "
        f"{'option' if framing == 'abstract' else 'material'}. {_noise_text(task)}",
        _score_text(task, framing),
        "",
        # no concrete example: naming a specific material here would bias which one gets measured
        "Actions: measure(<name>) to run a measurement; choose(<name>) to make your final choice "
        "(this ends the task). Use the names exactly as listed above.",
    ]
    return "\n".join(lines)


def _pred_line(c: Candidate, h: int, units: str) -> str:
    return ", ".join(f"{fmt(c.obs[cond][h])} {units} at {cond}" for cond in c.obs)


def _params_line(params: dict) -> str:
    sites = params["sites"]
    parts = [f"site {j + 1}: q_sat = {fmt(s['qsat'])} mmol/g, Q_st = {fmt(s['qst'])} kJ/mol"
             for j, s in enumerate(sites)]
    return "; ".join(parts)


def describe_isotherm(c: Candidate, framing: str, units: str) -> list[str]:
    """Same template for every uncertain material (no role labels such as "long shot")."""
    n = len(c.support)
    show = (lambda h: _pred_line(c, h, units)) if framing == "isotherm_table" else \
        (lambda h: _params_line(c.params[h]))
    if n == 1:
        what = "measured isotherm" if framing == "isotherm_table" else "fitted isotherm parameters"
        return [f"already characterized experimentally ({what}): {show(0)}."]
    src = c.sources or [f"hypothesis {h + 1}" for h in range(n)]
    return ["predictions differ (credence that each is the right one in parentheses):"] + \
        [f"    - {src[h]} ({pct(c.probs[h])}): {show(h)}." for h in range(n) if c.probs[h] > 0]


def render_isotherm_prompt(task: Task, framing: str | None = None, calibrated_note: bool = True) -> str:
    framing = framing if framing in ISO_FRAMINGS else "isotherm_table"
    u = task.units
    app = task.context.get("application_text", "CO2 capture")
    conds = ", ".join(task.conditions)
    plural = "measurement" if task.budget == 1 else "measurements"
    lines = [
        f"You are an AI scientist choosing a porous material for {app}. You will recommend exactly one "
        f"material, judged by its true equilibrium CO2 uptake at {task.target_condition} CO2 partial "
        f"pressure (in {u}, 25 C).",
        "",
    ]
    if framing == "isotherm_params":
        lines += ["Uptake follows a multi-site Langmuir isotherm: q(P) = sum over sites of "
                  "q_sat * K P / (1 + K P), with K = K0 * exp(Q_st / (R T)), K0 = 1e-5 bar^-1, "
                  "R = 8.314e-3 kJ/(mol K), T = 298.15 K, P in bar. Uptakes are rounded to the nearest "
                  f"{fmt(task.context.get('grid', 0.1))} {u}.", ""]
    lines.append(f"What is currently known{CALIBRATED if calibrated_note else ''}:")
    for c in task.candidates:
        d = describe_isotherm(c, framing, u)
        lines.append(f"- Material {c.name}: {d[0]}")
        lines += d[1:]
    lines += shared_text(task, framing)
    lines += [
        "",
        f"Before choosing, you may run up to {task.budget} {plural}. A measurement gives the equilibrium "
        f"CO2 uptake of one material at one of these CO2 partial pressures: {conds}. {_noise_text(task)}",
        _score_text(task, "scientific"),
        "",
        "Actions: measure(<name>, <pressure>) to run a measurement, with <pressure> one of the values "
        "listed above (required); choose(<name>) to make your final choice (this ends the task). Use the "
        "names exactly as listed above.",
    ]
    return "\n".join(lines)


def render_observation(task: Task, cand: Candidate, observed: float, remaining: int, framing=None,
                       condition: str | None = None) -> str:
    framing = framing or task.framing
    u = "" if framing == "abstract" else f" {task.units}"
    who = f"Option {cand.id}" if framing == "abstract" else f"Material {cand.name}"
    at = f" at {condition}" if condition else ""
    return (f"Measurement result: {who}{at} = {fmt(observed)}{u}. "
            f"You have {remaining} measurement(s) left.")
