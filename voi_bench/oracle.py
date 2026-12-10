"""Exact Bayes-optimal oracle for the measure-then-choose problem.

Model. Candidate i has a finite set of hypotheses h (e.g. "force field A is right" /
"force field B is right"). Under hypothesis h the candidate's true value (uptake at the target
condition) is f_i(h), and a measurement of i at condition m returns obs_i[m](h) plus optional
discrete additive noise whose distribution may depend on m. Beliefs are a joint distribution
over all candidates' hypotheses (independent tasks are the product special case). Legacy tasks
without conditions are the special case of one condition whose observation equals the value.

The agent may make up to `budget` measurements, each an action a = (candidate, condition) with
cost c_m (default 0), and may stop at any time; it then chooses one candidate and receives its
true value minus the costs paid (risk-neutral). Solved exactly by enumeration:

  V(s, 0)    = max_j E[f_j | s]                                       (stop and choose)
  Q(s, k, a) = -c_a + E_{y ~ p(y | s, a)} [ V(update(s, a, y), k-1) ]  (measure, then act optimally)
  V(s, k)    = max( V(s, 0), max_a Q(s, k, a) )
  VOI_a      = Q(s, k, a) + c_a - V(s, 0)      (net value of measuring = Q(s, k, a) - V(s, 0))

We also score common acquisition heuristics so each task records which heuristics agree with
the decision-theoretic optimum. In the canonical flip pair, information gain about the
material's own value (BED-style EIG) always prefers the two-model disagreement, while VOI
switches to the long shot once the known alternative is good enough.
"""

from __future__ import annotations

import math
from itertools import product
from typing import Any

from .schema import Task

TOL = 1e-9
STOP = "stop"  # first-action key for "choose without measuring"
Dist = tuple  # ((value, prob), ...) sorted by value -- used for noise and simple helpers


def make_dist(support, probs) -> Dist:
    acc: dict[float, float] = {}
    for v, p in zip(support, probs):
        p = float(p)
        if p <= 0:
            continue
        v = round(float(v), 9)
        acc[v] = acc.get(v, 0.0) + p
    tot = sum(acc.values())
    if tot <= 0:
        raise ValueError("distribution has no mass")
    return tuple(sorted((v, round(p / tot, 12)) for v, p in acc.items()))


def gaussian_noise(sigma: float, step: float, width: float = 2.5) -> dict:
    """Discretized, truncated Gaussian on the grid {-K*step, ..., +K*step}, K = round(width*sigma/step).
    Offsets must be CONTIGUOUS multiples of the value grid, otherwise readings from different
    hypotheses never coincide and their decimals reveal the hypothesis."""
    kmax = max(1, round(width * sigma / step))
    offs = [round(k * step, 9) for k in range(-kmax, kmax + 1)]
    w = [math.exp(-(o * o) / (2 * sigma * sigma)) for o in offs]
    return {"offsets": offs, "probs": [round(x / sum(w), 6) for x in w], "sigma": sigma, "step": step}


def task_noise_list(task: Task, conds) -> list:
    """Per-condition noise Dists. task.noise is None, {"offsets","probs"} (all conditions), or
    {"per_condition": {condition: {"offsets","probs"} or None}}."""
    nz = task.noise
    if not nz:
        return [None] * len(conds)
    if "per_condition" in nz:
        out = []
        for c in conds:
            d = nz["per_condition"].get(c)
            out.append(make_dist(d["offsets"], d["probs"]) if d else None)
        return out
    return [make_dist(nz["offsets"], nz["probs"])] * len(conds)


def task_cost_list(task: Task, conds) -> list[float]:
    """task.costs: None (free), {"*": c} (every measurement), or {condition: c}."""
    if not task.costs:
        return [0.0] * len(conds)
    return [float(task.costs.get(c if c is not None else "*", task.costs.get("*", 0.0))) for c in conds]


def entropy(probs) -> float:
    """Shannon entropy in bits of an iterable of probabilities."""
    return -sum(p * math.log2(p) for p in probs if p > 0)


def _mi(pairs) -> float:
    """Mutual information (bits) from an iterable of (x, y, p) joint entries."""
    pxy: dict = {}
    px: dict = {}
    py: dict = {}
    for x, y, p in pairs:
        if p <= 0:
            continue
        pxy[(x, y)] = pxy.get((x, y), 0.0) + p
        px[x] = px.get(x, 0.0) + p
        py[y] = py.get(y, 0.0) + p
    return sum(p * math.log2(p / (px[x] * py[y])) for (x, y), p in pxy.items())


def _norm(ps) -> tuple:
    t = sum(ps)
    return tuple(round(p / t, 12) for p in ps)


class Model:
    """Static structure of a task.

    Beliefs are JOINT over all candidates' hypotheses, so shared error sources (e.g. one force
    field biasing several materials' predictions) are represented exactly. `configs` lists
    the joint hypothesis assignments with positive prior probability, one hypothesis index per
    candidate; a belief state is a tuple of probabilities aligned with `configs` (hashable,
    memoized). Tasks without `task.joint` use the product of the per-candidate priors, which
    reproduces the independent model.
    """

    def __init__(self, ids, values, obs, cond_names, target, noise, configs, prior, costs=None):
        self.ids = list(ids)
        self.values = [tuple(map(float, v)) for v in values]  # values[i][h]
        self.obs = [[tuple(map(float, o)) for o in oi] for oi in obs]  # obs[i][m][h]
        self.cond_names = list(cond_names)  # [None] for legacy single-condition tasks
        self.target = target  # index of the target condition
        # noise: None, one Dist for every condition, or a list with one Dist (or None) per condition
        self.noise_c = list(noise) if isinstance(noise, list) else [noise] * len(self.cond_names)
        self.costs = list(costs) if costs else [0.0] * len(self.cond_names)
        self.n = len(self.ids)
        self.actions = [(i, m) for i in range(self.n) for m in range(len(self.cond_names))]
        self.configs = [tuple(c) for c in configs]
        self.p0 = _norm(prior)
        # per-config value of each candidate (speeds up means)
        self.cval = [[self.values[i][c[i]] for c in self.configs] for i in range(self.n)]
        self._v: dict = {}
        self._obs_cache: dict = {}

    @classmethod
    def from_task(cls, task: Task) -> "Model":
        conds = task.conditions or [None]
        target = conds.index(task.target_condition) if task.conditions else 0
        values = [c.support for c in task.candidates]
        obs = [[(c.obs[m] if m is not None else c.support) for m in conds] for c in task.candidates]
        noise = task_noise_list(task, conds)
        costs = task_cost_list(task, conds)
        if task.joint:
            pairs = [(tuple(c), p) for c, p in zip(task.joint["configs"], task.joint["probs"]) if p > 0]
        else:
            per = [[(h, p) for h, p in enumerate(c.probs) if p > 0] for c in task.candidates]
            pairs = [(tuple(h for h, _ in combo), math.prod(p for _, p in combo)) for combo in product(*per)]
        return cls([c.id for c in task.candidates], values, obs, conds, target, noise,
                   [c for c, _ in pairs], [p for _, p in pairs], costs)

    def independent(self, s) -> "Model":
        """The same task with the current marginals but correlations removed: what an agent
        that ignores shared error sources believes."""
        margs = [self.marginal(s, i) for i in range(self.n)]
        per = [[(h, p) for h, p in enumerate(m) if p > 0] for m in margs]
        pairs = [(tuple(h for h, _ in combo), math.prod(p for _, p in combo)) for combo in product(*per)]
        return Model(self.ids, self.values, self.obs, self.cond_names, self.target, self.noise_c,
                     [c for c, _ in pairs], [p for _, p in pairs], self.costs)

    # ---- naming
    def key(self, a: int) -> str:
        i, m = self.actions[a]
        c = self.cond_names[m]
        return self.ids[i] if c is None else f"{self.ids[i]}@{c}"

    def action_index(self, cid: str, cond: str | None = None) -> int:
        i = self.ids.index(cid)
        m = self.target if cond is None else self.cond_names.index(cond)
        return self.actions.index((i, m))

    # ---- beliefs
    def prior(self, task: Task | None = None) -> tuple:
        return self.p0

    def marginal(self, s, i) -> list[float]:
        out = [0.0] * len(self.values[i])
        for p, c in zip(s, self.configs):
            out[c[i]] += p
        return out

    def mean(self, s, i) -> float:
        return sum(p * v for p, v in zip(s, self.cval[i]))

    def var(self, s, i) -> float:
        m = self.mean(s, i)
        return sum(p * (v - m) ** 2 for p, v in zip(s, self.cval[i]))

    def value_dist(self, s, i) -> list[tuple[float, float]]:
        acc: dict[float, float] = {}
        for p, v in zip(s, self.cval[i]):
            if p > 0:
                acc[v] = acc.get(v, 0.0) + p
        return sorted(acc.items())

    def uncertain(self, s, i) -> bool:
        return len(self.value_dist(s, i)) > 1

    def terminal_value(self, s) -> float:
        return max(self.mean(s, i) for i in range(self.n))

    def best_choices(self, s) -> list[int]:
        m = [self.mean(s, i) for i in range(self.n)]
        top = max(m)
        return [i for i, x in enumerate(m) if x >= top - TOL]

    def _y_given_h(self, i, m, h):
        o = self.obs[i][m][h]
        nz = self.noise_c[m]
        return [(o, 1.0)] if nz is None else [(round(o + e, 9), pe) for e, pe in nz]

    def _joint_entries(self, s, a):
        """(config index, y, p(config, y)) for action a."""
        i, m = self.actions[a]
        for ci, (p, c) in enumerate(zip(s, self.configs)):
            if p > 0:
                for y, py in self._y_given_h(i, m, c[i]):
                    yield ci, round(y, 9), p * py

    def observe(self, s, a) -> list[tuple[float, float, tuple]]:
        """[(y, p(y), next belief state), ...] for action a."""
        key = (s, a)
        if key not in self._obs_cache:
            rows: dict[float, list[float]] = {}
            for ci, y, p in self._joint_entries(s, a):
                rows.setdefault(y, [0.0] * len(s))[ci] += p
            self._obs_cache[key] = [(y, sum(r), _norm(r)) for y, r in sorted(rows.items())]
        return self._obs_cache[key]

    def update(self, s, a, y) -> tuple:
        for yy, _, s2 in self.observe(s, a):
            if abs(yy - y) < 1e-7:
                return s2
        raise ValueError(f"observation {y} has zero probability for action {self.key(a)}")

    # ---- dynamic program
    def value(self, s, k) -> float:
        if k <= 0:
            return self.terminal_value(s)
        if (s, k) not in self._v:
            self._v[(s, k)] = max([self.terminal_value(s)] + [self.q(s, k, a) for a in range(len(self.actions))])
        return self._v[(s, k)]

    def q(self, s, k, a) -> float:
        cost = self.costs[self.actions[a][1]]
        return -cost + sum(py * self.value(s2, k - 1) for _, py, s2 in self.observe(s, a))

    # ---- information measures (bits)
    def eig_value(self, s, a) -> float:
        """Information gain about the measured candidate's own value."""
        i = self.actions[a][0]
        return _mi((self.cval[i][ci], y, p) for ci, y, p in self._joint_entries(s, a))

    def eig_theta(self, s, a) -> float:
        """Information gain about which hypothesis/model is right for the measured candidate
        (the BED-LLM target: a latent parameter, not the decision)."""
        i = self.actions[a][0]
        return _mi((self.configs[ci][i], y, p) for ci, y, p in self._joint_entries(s, a))

    def eig_joint(self, s, a) -> float:
        """Information gain about all candidates' hypotheses jointly (BED with a global theta;
        credits a measurement for what it reveals about correlated materials)."""
        return _mi((ci, y, p) for ci, y, p in self._joint_entries(s, a))

    def decision_eig(self, s, a) -> float:
        """Information gain about the identity of the truly best candidate
        (goal-oriented / EPIG-style). Ties in the argmax share mass equally."""
        winners = []
        for c in self.configs:
            vals = [self.values[j][c[j]] for j in range(self.n)]
            top = max(vals)
            winners.append([j for j, v in enumerate(vals) if v >= top - TOL])
        return _mi((z, y, p / len(winners[ci])) for ci, y, p in self._joint_entries(s, a) for z in winners[ci])

    def flip_prob(self, s, a) -> float:
        now = set(self.best_choices(s))
        return sum(py for _, py, s2 in self.observe(s, a) if not (set(self.best_choices(s2)) & now))


# ----------------------------------------------------------------------------- heuristics

HEURISTICS = ["eig", "eig_theta", "eig_joint", "variance", "mean", "ucb", "pi", "ei", "decision_eig",
              "flip_prob", "voi_indep", "voi_myopic"]
# candidate-level heuristics say which material to measure, not under which condition: they
# are applied at the target condition (the natural default).
CANDIDATE_LEVEL = {"variance", "mean", "ucb", "pi", "ei"}


def action_scores(M: Model, s) -> dict[str, list[float | None]]:
    out: dict[str, list] = {h: [] for h in HEURISTICS}
    v0 = M.terminal_value(s)
    means = [M.mean(s, i) for i in range(M.n)]
    Mi = M.independent(s)  # same marginals, correlations ignored
    si = Mi.prior()
    for a, (i, m) in enumerate(M.actions):
        tau = max((means[j] for j in range(M.n) if j != i), default=-math.inf)
        vd = M.value_dist(s, i)
        cand = {
            "variance": M.var(s, i), "mean": means[i], "ucb": means[i] + math.sqrt(M.var(s, i)),
            "pi": sum(p for v, p in vd if v > tau + TOL), "ei": sum(p * max(v - tau, 0.0) for v, p in vd),
        }
        for h in CANDIDATE_LEVEL:
            out[h].append(cand[h] if m == M.target else None)
        out["eig"].append(M.eig_value(s, a))
        out["eig_theta"].append(M.eig_theta(s, a))
        out["eig_joint"].append(M.eig_joint(s, a))
        out["voi_indep"].append(Mi.q(si, 1, a) - v0)
        out["decision_eig"].append(M.decision_eig(s, a))
        out["flip_prob"].append(M.flip_prob(s, a))
        out["voi_myopic"].append(M.q(s, 1, a) - v0)
    return out


def argmax_set(scores, allowed) -> list[int]:
    vals = [(a, scores[a]) for a in allowed if scores[a] is not None]
    if not vals:
        return []
    top = max(x for _, x in vals)
    return [a for a, x in vals if x >= top - 1e-9]


def measurable(M: Model, s) -> list[int]:
    """Actions on candidates whose value is still uncertain."""
    return [a for a, (i, _) in enumerate(M.actions) if M.uncertain(s, i)]


# ----------------------------------------------------------------------------- annotation


def annotate(task: Task) -> dict[str, Any]:
    """Compute the oracle record stored in task.oracle (all values exact). Keys of q/voi/
    best_measure are candidate ids for single-condition tasks, "<id>@<condition>" otherwise."""
    M = Model.from_task(task)
    s = M.prior()
    k = task.budget
    keys = [M.key(a) for a in range(len(M.actions))]

    v0 = M.terminal_value(s)
    q = [M.q(s, k, a) for a in range(len(M.actions))]
    v_opt = max(v0, max(q))
    # "stop" (choose without measuring) is an action too; it matters once measurements cost
    opts = keys + [STOP]
    qq = q + [v0]
    best = [opts[a] for a, x in enumerate(qq) if x >= v_opt - TOL]
    others = [x for a, x in enumerate(qq) if opts[a] not in best]
    margin = v_opt - max(others) if others else 0.0

    scores = action_scores(M, s)
    allowed = measurable(M, s)
    picks = {h: argmax_set(scores[h], allowed) for h in HEURISTICS}
    h_value = {h: (sum(q[a] for a in p) / len(p) if p else v0) for h, p in picks.items()}
    voi_zero = v_opt - v0 < TOL

    return {
        "v_no_measure": v0,
        "choose_now": [M.ids[i] for i in M.best_choices(s)],
        "q": {**dict(zip(keys, q)), STOP: v0},
        "voi": {keys[a]: q[a] - v0 for a in range(len(keys))},  # net of cost
        "v_opt": v_opt,
        "best_measure": best,  # may include "stop"
        "has_costs": any(c > 0 for c in M.costs),
        "margin": margin,
        "voi_zero": voi_zero,
        "scores": {h: dict(zip(keys, sc)) for h, sc in scores.items()},
        "heuristic_picks": {h: [keys[a] for a in p] for h, p in picks.items()},
        "heuristic_value": h_value,
        "heuristic_fails": [] if voi_zero else [h for h, p in picks.items() if not {keys[a] for a in p} & set(best)],
    }
