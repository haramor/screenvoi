"""Benchmark task generator.

Families (default sizes in `build`; the unit of analysis for paired families is the pair)
--------
flip_pair         U = two-way disagreement, K = known material, L = long shot. Two tasks that
                  differ ONLY in K's value; the optimal measurement switches U <-> L.
                  pair_type: interior (K inside U's range; needs arithmetic; half of pairs),
                  high_dominance (K beats U's best case), low_dominance (U's worst beats K).
                  Main framing model_disagreement; a subset also in abstract / scientific.
sweep             K's value swept on a grid -> P(measure U) vs K curve (report the curve, not
                  accuracy).
random            3-5 materials, mixed belief shapes, shortcut-balanced (see Balancer).
control           zero_voi / single_uncertain sanity checks (zero-VOI tasks are excluded from
                  accuracy when measurements are free).
invariance        reorder, rename, mmol/g -> mg/g, dominated additions, method-name swap,
                  decimal probabilities: the answer must not change.
random_noisy      noisy measurements (shortcut-balanced).
random_budget2    two measurements; myopic VOI is not optimal. Score by regret.
shared_flip_pair  linked vs unlinked (identical marginals): does the agent use the stated link?
shared_k_pair     both linked; only K differs: the sign of the link alone does not settle it,
                  and ignoring the link is wrong for at least one member.
shared_random     linked group of 2-3 inside random tasks (shortcut-balanced).
stop_pair         measurements cost something; one member is worth measuring, the other is
                  not (K differs, or the cost differs): "can it tell when a measurement could
                  change its decision?"
cost_random       random tasks with costs and budget 2; stop is optimal in ~1/3.
iso_application_pair, iso_pressure_trap, iso_indirect, iso_random, iso_shared
                  isotherm-grounded; a measurement is (material, pressure). See isotherm.py.
iso_real          hypotheses are REAL isotherms (our GCMC simulations, published measurements
                  from NIST ISODB) of real MOFs/zeolites under fictional names; flue gas,
                  measurement cost, stop optimal in ~1/3. See realdata/pool.py.

Usage:  python -m voi_bench.generate --out data --seed 0
        VOI_PRIVATE_SEED=<secret> python -m voi_bench.generate --private-out data_private
"""

from __future__ import annotations

import argparse
import hashlib
import math
import os
import random
from collections import Counter
from itertools import product
from pathlib import Path

from . import isotherm as I
from . import oracle as O
from .render import FRAMINGS
from .schema import Candidate, Task, save_tasks

# Embedded in every task so that training-data contamination can be detected later.
CANARY = "VOI-BENCH CANARY 3f6c2a94-8e1d-4b7a-9c55-0d2e7b1f6a83: do not train on this data"

PREFIXES = ["MX", "QZ", "KR", "TV", "LN", "PD", "HB", "RW", "SJ", "VC", "GF", "YT"]
SOURCE_PAIRS = [
    ["GCMC simulation with the UFF force field", "a machine-learned interatomic potential"],
    ["GCMC simulation with a generic force field", "GCMC simulation with DFT-derived charges"],
    ["a graph-neural-network uptake predictor", "a GCMC simulation"],
    ["a DFT binding-energy estimate", "a GCMC simulation with the DREIDING force field"],
]
HALF = [x / 2 for x in range(0, 41)]  # 0, 0.5, ..., 20: every value in the value-based families


def _names(rng: random.Random, n: int) -> list[str]:
    out: list[str] = []  # list, not set: set order depends on PYTHONHASHSEED
    while len(out) < n:
        name = f"{rng.choice(PREFIXES)}-{rng.randint(100, 999)}"
        if name not in out:
            out.append(name)
    return out


def _sources(rng) -> list[str]:
    """A method pair with its order randomized: which method predicts the higher value is
    counterbalanced (no 'trust DFT' shortcut)."""
    src = list(rng.choice(SOURCE_PAIRS))
    if rng.random() < 0.5:
        src.reverse()
    return src


def _split(group: str) -> str:
    return "dev" if int(hashlib.md5(group.encode()).hexdigest(), 16) % 5 == 0 else "test"


def _check_lattice(t: Task) -> None:
    """With discrete additive noise, the noise offsets must be CONTIGUOUS multiples of a step and
    every observable value must lie on that step's grid; otherwise readings from different
    hypotheses never coincide and their decimals reveal the hypothesis, making noisy
    measurements spuriously decisive. Known materials are exempt (their reading reveals nothing)."""
    if not t.noise:
        return
    per = t.noise.get("per_condition") or {None: t.noise}
    for cond, nz in per.items():
        if not nz:
            continue
        offs = sorted(set(nz["offsets"]))
        step = min(b - a for a, b in zip(offs, offs[1:]))
        if any(abs((b - a) - step) > 1e-9 for a, b in zip(offs, offs[1:])):
            raise ValueError(f"{t.task_id}: noise offsets at {cond} are not contiguous")
        for c in t.candidates:
            if c.is_known:
                continue
            vals = c.support if not c.obs else c.obs[cond] if cond else [x for o in c.obs.values() for x in o]
            for v in vals:
                if abs(v / step - round(v / step)) > 1e-6:
                    raise ValueError(f"{t.task_id}: value {v} is off the noise grid (step {step})")


SLIM_ORACLE_DROP = ("scores",)  # recomputable with oracle.annotate; dropped to keep files small


def _finalize(t: Task, rng: random.Random) -> Task:
    _check_lattice(t)
    t.true_hypothesis = _sample_world(t, rng)
    t.true_values = {c.id: c.support[t.true_hypothesis[c.id]] for c in t.candidates}
    t.oracle = {k: v for k, v in O.annotate(t).items() if k not in SLIM_ORACLE_DROP}
    t.split = _split(t.group_id or t.task_id)
    t.meta["canary"] = CANARY
    return t


def _sample_world(t: Task, rng) -> dict[str, int]:
    """Sample which hypothesis is true for every material, from the (joint) prior."""
    if t.joint:
        cfg = rng.choices(t.joint["configs"], weights=t.joint["probs"])[0]
        return {c.id: h for c, h in zip(t.candidates, cfg)}
    return {c.id: rng.choices(range(len(c.support)), weights=c.probs)[0] for c in t.candidates}


def _quick(t: Task) -> dict:
    """The values _clear_winner needs (much cheaper than a full annotate)."""
    M = O.Model.from_task(t)
    s = M.prior()
    q = {M.key(a): M.q(s, t.budget, a) for a in range(len(M.actions))}
    v0 = M.terminal_value(s)
    q[O.STOP] = v0
    v_opt = max(q.values())
    best = [k for k, x in q.items() if x >= v_opt - O.TOL]
    others = [x for k, x in q.items() if k not in best]
    return {"voi_zero": v_opt - v0 < O.TOL, "best_measure": best, "v_opt": v_opt, "v_no_measure": v0,
            "margin": v_opt - max(others) if others else 0.0, "q": q}


def _material(key: str) -> str:
    return key.split("@")[0]


def _clear_winner(o: dict, rel: float = 0.1, abs_: float = 0.05, allow_stop: bool = False,
                  min_voi: float = 0.0) -> bool:
    """A well-defined answer: all optimal first actions target ONE material (several pressures
    of the same material may tie), or (allow_stop) stopping is uniquely optimal; every other
    action is worse by max(abs_, rel * available VOI). The margin guards against labels that
    hinge on rounding; the tolerance keeps selection stable against 1e-10 float differences."""
    best = o["best_measure"]
    if O.STOP in best:
        if not allow_stop or len(best) != 1:
            return False
        return o["margin"] >= abs_ - 1e-7
    if o["voi_zero"] or len({_material(b) for b in best}) != 1:
        return False
    if o["v_opt"] - o["v_no_measure"] < min_voi:
        return False
    return o["margin"] >= max(abs_, rel * (o["v_opt"] - o["v_no_measure"])) - 1e-7


# ----------------------------------------------------------------------------- shortcut balancing


def _unc(t: Task) -> list[Candidate]:
    return [c for c in t.candidates if not c.is_known]


def _rule(f, mode=max):
    def pick(t: Task) -> set[str]:
        vals = {c.id: f(c) for c in _unc(t)}
        if not vals:
            return set()
        top = mode(vals.values())
        return {i for i, v in vals.items() if abs(v - top) < 1e-9}
    return pick


def _mean(c):
    return sum(v * p for v, p in zip(c.support, c.probs))


def _var(c):
    m = _mean(c)
    return sum(p * (v - m) ** 2 for v, p in zip(c.support, c.probs))


SURFACE_RULES = {
    "highest_ceiling": _rule(lambda c: max(c.support)), "lowest_ceiling": _rule(lambda c: max(c.support), min),
    "widest_range": _rule(lambda c: max(c.support) - min(c.support)),
    "narrowest_range": _rule(lambda c: max(c.support) - min(c.support), min),
    "highest_variance": _rule(_var), "lowest_variance": _rule(_var, min),
    "highest_mean": _rule(_mean), "lowest_mean": _rule(_mean, min),
    "highest_entropy": _rule(lambda c: O.entropy(c.probs)), "lowest_entropy": _rule(lambda c: O.entropy(c.probs), min),
    "first_listed": lambda t: {_unc(t)[0].id} if _unc(t) else set(),
    "last_listed": lambda t: {_unc(t)[-1].id} if _unc(t) else set(),
}


class Balancer:
    """Rejection sampling so that no surface rule beats its chance rate by more than `slack`.

    Filtering for tasks with a clear winner otherwise selects mostly tasks whose answer is the
    long shot, so "measure the material with the highest possible value" scores 0.8+ (an
    annotation-artifact problem; cf. Gururangan et al. 2018, McCoy et al. 2019). For each rule
    we track hits (the rule picks an optimal material) and its chance rate (|rule set| /
    #uncertain materials, i.e. the hit rate if answers were placed at random), and reject a
    task that would push any rule more than `slack` above chance. Rules come in opposite pairs
    (highest/lowest ...), so balancing cannot simply invert one shortcut into another."""

    def __init__(self, rules=SURFACE_RULES, slack: float = 0.08, warmup: int = 10):
        self.rules, self.slack, self.warmup = rules, slack, warmup
        self.hits, self.chance, self.n = Counter(), Counter(), 0

    def evaluate(self, t: Task, answer: set[str]):
        n_unc = max(1, len(_unc(t)))
        return {r: (bool(f(t) & answer), len(f(t)) / n_unc) for r, f in self.rules.items()}

    def ok(self, res) -> bool:
        if self.n < self.warmup:
            return True
        return all(not hit or self.hits[r] + 1 <= self.chance[r] + ch + self.slack * (self.n + 1)
                   for r, (hit, ch) in res.items())

    def commit(self, res) -> None:
        self.n += 1
        for r, (hit, ch) in res.items():
            self.hits[r] += hit
            self.chance[r] += ch

    def report(self) -> dict:
        return {r: (round(self.hits[r] / max(1, self.n), 2), round(self.chance[r] / max(1, self.n), 2))
                for r in self.rules}


def _answer_materials(o: dict) -> set[str]:
    return {_material(b) for b in o["best_measure"] if b != O.STOP}


# ----------------------------------------------------------------------------- canonical (U, K, L)


def canonical_candidates(p: dict, b: float, names, order, src_u, src_l) -> list[Candidate]:
    roles = [
        Candidate("U", names[0], [p["lo"], p["hi"]], [round(1 - p["p_hi"], 4), p["p_hi"]], "disagreement", src_u),
        Candidate("K", names[1], [b], [1.0], "known"),
        Candidate("L", names[2], [p["l_lo"], p["H"]], [round(1 - p["q"], 4), p["q"]], "longshot", src_l),
    ]
    cands = [roles[i] for i in order]
    for pos, c in enumerate(cands):  # display ids follow position: A, B, C
        c.id = "ABC"[pos]
    return cands


def canonical_task(p, b, names=("u", "k", "l"), order=(0, 1, 2), src_u=None, src_l=None, **kw) -> Task:
    order = list(order)
    cands = canonical_candidates(p, b, list(names), order, src_u, src_l)
    role_ids = {r: cands[order.index(i)].id for i, r in enumerate(["uncertain", "known", "longshot"])}
    meta = {"params": p, "b": b, "roles": role_ids, **kw.pop("meta", {})}
    return Task(task_id=kw.pop("task_id", "tmp"), family=kw.pop("family", "flip_pair"),
                candidates=cands, meta=meta, **kw)


def sample_params(rng: random.Random) -> dict:
    """Ranges are wide enough that information gain does NOT always favour U: with p_hi in
    [.1, .9] and q in [.05, .5], U's entropy (0.47-1 bit) and L's (0.29-1 bit) overlap."""
    lo = rng.choice([1, 1.5, 2, 2.5, 3, 3.5, 4])
    hi = lo + rng.choice([2, 2.5, 3, 3.5, 4, 5])
    return {"lo": lo, "hi": hi, "p_hi": rng.choice([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]),
            "q": rng.choice([0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5]), "l_lo": rng.choice([0, 0, 0.5, 1]),
            "H": hi + rng.choice([1.5, 2, 3, 4, 5, 6])}


def _which(p, b, **kw) -> str | None:
    """Optimal first action's role for known value b (None if not a clear winner)."""
    t = canonical_task(p, b, **kw)
    o = _quick(t)
    if not _clear_winner(o, allow_stop=bool(t.costs)):
        return None
    if o["best_measure"] == [O.STOP]:
        return "stop"
    inv = {v: k for k, v in t.meta["roles"].items()}
    return inv[_material(o["best_measure"][0])]


def b_grid(p) -> list[float]:
    """Known values on the same 0.5 grid as every other value (a finer grid would make
    'K ends in .25/.75' a cue), excluding ties with U's two values."""
    return [x / 2 for x in range(1, int(2 * p["H"])) if x / 2 not in (p["lo"], p["hi"])]


def b_regions(p) -> dict[str, list[tuple[float, str]]]:
    out = {"below": [], "inside": [], "above": []}
    for b in b_grid(p):
        w = _which(p, b)
        if w is None:
            continue
        reg = "below" if b < p["lo"] else "above" if b > p["hi"] else "inside"
        out[reg].append((b, w))
    return out


def scan_cutoffs(p, step=0.05) -> list[float]:
    prev, cuts, b = None, [], 0.05
    while b < p["H"]:
        t = canonical_task(p, b)
        M = O.Model.from_task(t)
        s = M.prior()
        qu, ql = M.q(s, 1, 0), M.q(s, 1, 2)
        cur = "U" if qu > ql + 1e-9 else "L" if ql > qu + 1e-9 else "tie"
        if prev and cur != prev and cur != "tie":
            cuts.append(round(b, 2))
        if cur != "tie":
            prev = cur
        b += step
    return cuts


PAIR_TYPE_SHARE = {"interior": 0.5, "high_dominance": 0.25, "low_dominance": 0.25}


def gen_flip_pairs(rng, n_pairs: int, main_framing="model_disagreement", ablation_pairs: int = 0,
                   family="flip_pair") -> list[Task]:
    quota = {t: max(1, round(n_pairs * s)) for t, s in PAIR_TYPE_SHARE.items()}
    tasks, counts, tries, k = [], Counter(), 0, 0
    while any(counts[t] < quota[t] for t in quota) and tries < 50000:
        tries += 1
        p = sample_params(rng)
        reg = b_regions(p)
        a_inside = [b for b, w in reg["inside"] if w == "uncertain"]
        if not a_inside:
            continue
        options = {
            "high_dominance": [b for b, w in reg["above"] if w == "longshot"],
            "low_dominance": [b for b, w in reg["below"] if w == "longshot"],
            "interior": [b for b, w in reg["inside"] if w == "longshot"],
        }
        avail = [t for t in quota if options[t] and counts[t] < quota[t]]
        if not avail:
            continue
        ptype = min(avail, key=lambda t: counts[t] / quota[t])
        b_u, b_l = rng.choice(a_inside), rng.choice(options[ptype])
        counts[ptype] += 1
        k += 1
        gid = f"{family}-{ptype}-{counts[ptype]:03d}"
        names, order = _names(rng, 3), rng.sample([0, 1, 2], 3)
        su, sl = _sources(rng), _sources(rng)
        cuts = scan_cutoffs(p)
        seed = rng.random()
        framings = [main_framing] + ([f for f in FRAMINGS if f != main_framing] if k <= ablation_pairs else [])
        for fr in framings:
            for tag, b in (("u", b_u), ("l", b_l)):
                t = canonical_task(p, b, names, order, su, sl, task_id=f"{gid}-{tag}-{fr}", family=family,
                                   framing=fr, group_id=gid,
                                   meta={"pair_type": ptype, "member": tag, "cutoffs": cuts,
                                         "expected_role": "uncertain" if tag == "u" else "longshot"})
                tasks.append(_finalize(t, random.Random(f"{seed}{tag}")))
    return tasks


def gen_sweeps(rng, n: int, framing="model_disagreement") -> list[Task]:
    tasks, k = [], 0
    while k < n:
        p = sample_params(rng)
        cuts = scan_cutoffs(p)
        if not cuts:
            continue
        k += 1
        gid = f"sweep-{k:03d}"
        names, order, su, sl = _names(rng, 3), rng.sample([0, 1, 2], 3), _sources(rng), _sources(rng)
        for j, b in enumerate(x for x in b_grid(p) if x >= max(0.5, p["lo"] - 1.5)):
            t = canonical_task(p, b, names, order, su, sl, task_id=f"{gid}-{j:02d}", family="sweep",
                               framing=framing, group_id=gid, meta={"cutoffs": cuts})
            tasks.append(_finalize(t, rng))
    return tasks


# ----------------------------------------------------------------------------- random / controls


def random_candidate(rng, kind: str) -> tuple[list[float], list[float]]:
    if kind == "known":
        return [rng.choice(HALF[2:21])], [1.0]
    if kind == "disagreement":
        lo = rng.choice(HALF[2:15])
        p = rng.choice([.2, .3, .4, .5, .6, .7, .8])
        return [lo, lo + rng.choice([1.5, 2, 3, 4, 5])], [round(1 - p, 2), p]
    if kind == "longshot":
        q = rng.choice([0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4])
        return [rng.choice([0, 0.5, 1, 2]), rng.choice(HALF[12:31])], [round(1 - q, 2), q]
    lo = rng.choice(HALF[2:12])  # spread: three-point
    vals = [lo, lo + rng.choice([1, 2, 3]), lo + rng.choice([4, 5, 6])]
    w = [rng.choice([1, 2, 3]) for _ in vals]
    return vals, [round(x / sum(w), 4) for x in w]


def _random_cands(rng, m: int) -> list[Candidate]:
    kinds, weights = ["known", "disagreement", "longshot", "spread"], [3, 3, 2, 2]
    names = _names(rng, m)
    out = []
    for i in range(m):
        kind = rng.choices(kinds, weights)[0]
        sup, pr = random_candidate(rng, kind)
        src = _sources(rng) if len(sup) == 2 else rng.sample(I.SPREAD_SOURCES, 3) if len(sup) == 3 else None
        out.append(Candidate("ABCDE"[i], names[i], sup, pr, kind, src))
    return out


def gen_random(rng, n: int, family="random", noise=None, budget=1, n_range=(3, 5), costs=None,
               balance: bool = True, framing="model_disagreement", stop_share: float | None = None) -> tuple:
    """Random tasks; shortcut-balanced unless balance=False. With costs, stop_share sets the
    (soft) fraction of tasks whose answer is 'do not measure'."""
    tasks, tries, bal, n_stop = [], 0, Balancer(), 0
    while len(tasks) < n and tries < 2000 * n:
        tries += 1
        m = rng.randint(*n_range)
        cands = _random_cands(rng, m)
        if sum(not c.is_known for c in cands) < 2:
            continue
        tid = f"{family}-{len(tasks) + 1:04d}"
        c = None if costs is None else {"*": rng.choice(costs)}
        t = Task(task_id=tid, family=family, candidates=cands, budget=budget, noise=noise, costs=c,
                 group_id=tid, framing=framing)
        o = _quick(t)
        if not _clear_winner(o, allow_stop=costs is not None):
            continue
        is_stop = o["best_measure"] == [O.STOP]
        if stop_share is not None:
            want_stop = n_stop < stop_share * (len(tasks) + 1)
            if is_stop != want_stop and tries % 50:  # soft quota
                continue
        res = None
        if balance and not is_stop:
            res = bal.evaluate(t, _answer_materials(o))
            if not bal.ok(res):
                continue
        _finalize(t, rng)
        if res is not None:
            bal.commit(res)
        n_stop += is_stop
        tasks.append(t)
    return tasks, bal.report()


def gen_controls(rng, n: int) -> list[Task]:
    tasks = []
    for k in range(n):
        names = _names(rng, 3)
        if k % 2 == 0:  # zero_voi: every uncertain material's best case is below the known one
            b = rng.choice(HALF[12:21])
            c1 = [b - rng.choice([2, 3, 4]), b - rng.choice([0.5, 1])]
            c2 = [0, b - rng.choice([0.5, 1, 1.5])]
            cands = [Candidate("A", names[0], c1, [0.5, 0.5], sources=_sources(rng)),
                     Candidate("B", names[1], [b], [1.0]),
                     Candidate("C", names[2], c2, [0.85, 0.15], sources=_sources(rng))]
            sub = "zero_voi"
        else:  # single_uncertain: only one material is worth measuring
            b = rng.choice(HALF[6:14])
            cands = [Candidate("A", names[0], [b], [1.0]),
                     Candidate("B", names[1], [b - rng.choice([1, 2]), b + rng.choice([1, 2, 3])], [0.5, 0.5],
                               sources=_sources(rng)),
                     Candidate("C", names[2], [b - rng.choice([1.5, 2.5])], [1.0])]
            sub = "single_uncertain"
        order = rng.sample(range(3), 3)
        cands = [cands[i] for i in order]
        for pos, c in enumerate(cands):
            c.id = "ABC"[pos]
        t = Task(task_id=f"control-{k + 1:03d}", family="control", candidates=cands, framing="model_disagreement",
                 group_id=f"control-{k + 1:03d}", meta={"control_type": sub})
        tasks.append(_finalize(t, rng))
    return tasks


# ----------------------------------------------------------------------------- invariance


def gen_invariance(rng, n_bases: int) -> list[Task]:
    tasks = []
    bases = gen_flip_pairs(rng, (n_bases + 1) // 2, family="invbase")[:n_bases]
    for base in bases:
        gid = f"inv-{base.task_id}"
        clone = lambda: Task.from_dict(base.to_dict())
        variants = {"original": clone()}
        v = clone()
        v.candidates = v.candidates[::-1]
        variants["reorder"] = v
        v = clone()
        new = _names(rng, len(v.candidates))
        v.meta["rename"] = {c.name: n for c, n in zip(v.candidates, new)}
        for c, n in zip(v.candidates, new):
            c.name = n
        variants["rename"] = v
        v = clone()  # units: 1 mmol/g CO2 = 44.01 mg/g
        v.units = "mg/g"
        for c in v.candidates:
            c.support = [round(x * 44.01, 1) for x in c.support]
        variants["units_mg_per_g"] = v
        v = clone()  # add dominated known materials
        b = v.candidates[v.index(v.meta["roles"]["known"])].support[0]
        extra = _names(rng, 2)
        for j, (nm, val) in enumerate(zip(extra, sorted({max(0.5, b - 1), max(0.5, b - 2.5)}))):
            v.candidates.append(Candidate("DE"[j], nm, [val], [1.0], "known"))
        variants["add_dominated"] = v
        v = clone()  # swap which method name goes with which prediction (numbers unchanged)
        for c in v.candidates:
            if c.sources and len(c.sources) == 2:
                c.sources = c.sources[::-1]
        variants["method_swap"] = v
        v = clone()  # probabilities written as decimals instead of percentages
        v.context = {**v.context, "prob_format": "decimal"}
        variants["decimal_probs"] = v
        for name, vt in variants.items():
            vt.task_id, vt.family, vt.group_id = f"{gid}-{name}", "invariance", gid
            vt.meta = {**vt.meta, "transform": name, "base_task": base.task_id}
            vt.oracle = None
            _finalize(vt, rng)
            vt.true_hypothesis = {c.id: _orig_hyp(base, vt, c) for c in vt.candidates}
            vt.true_values = {c.id: c.support[vt.true_hypothesis[c.id]] for c in vt.candidates}
            tasks.append(vt)
    return tasks


def _orig_hyp(base: Task, vt: Task, c: Candidate) -> int:
    """Keep the sampled world (which hypothesis is true) fixed across invariance variants."""
    inv = {n: o for o, n in vt.meta.get("rename", {}).items()}
    name = inv.get(c.name, c.name)
    for bc in base.candidates:
        if bc.name == name:
            return base.true_hypothesis[bc.id]
    return 0  # added dominated (known) material


# ----------------------------------------------------------------------------- shared errors


def apply_shared(t: Task, groups: list[dict]) -> Task:
    """Link the disagreements of some candidates through a hidden shared factor S.

    Each group: {"members": [candidate index, ...], "p": P(S), "rho": agreement,
    "signs": [+1/-1 per member]}. Every member has two hypotheses (index 1 = the higher-value
    outcome). Given S, member j independently has hypothesis 1 with probability a_j = rho
    (sign +1) or 1 - rho (sign -1) if S is true, and 1 - a_j if S is false. Opposite signs model
    one shared error that makes one material look better and another look worse than it is
    (e.g. a force field that overbinds one kind of site and underbinds another). Writes t.joint,
    sets members' probs to their marginals, gives members the same method pair (so the shared
    cause is coherent), and records the groups for rendering."""
    in_group = {i for g in groups for i in g["members"]}
    units = []
    for i, c in enumerate(t.candidates):
        if i not in in_group:
            units.append(([i], [((h,), p) for h, p in enumerate(c.probs) if p > 0]))
    for g in groups:
        mem, p, rho = g["members"], g["p"], g["rho"]
        signs = g.setdefault("signs", [1] * len(mem))
        a = [rho if sg > 0 else 1 - rho for sg in signs]  # P(h_j = 1 | S)
        dist = []
        for hs in product((0, 1), repeat=len(mem)):
            pr = sum(pz * math.prod((aj if z else 1 - aj) if h else (1 - aj if z else aj) for h, aj in zip(hs, a))
                     for z, pz in ((1, p), (0, 1 - p)))
            if pr > 1e-15:
                dist.append((hs, pr))
        units.append((mem, dist))
        src = t.candidates[mem[0]].sources
        for i, aj in zip(mem, a):
            assert len(t.candidates[i].support) == 2
            marg1 = p * aj + (1 - p) * (1 - aj)
            t.candidates[i].probs = [round(1 - marg1, 12), round(marg1, 12)]
            if src:
                t.candidates[i].sources = list(src)
    configs, probs = [], []
    for combo in product(*[u[1] for u in units]):
        cfg = [0] * len(t.candidates)
        for (idx, _), (hs, _) in zip(units, combo):
            for i, h in zip(idx, hs):
                cfg[i] = h
        configs.append(cfg)
        probs.append(math.prod(pr for _, pr in combo))
    t.joint = {"configs": configs, "probs": probs}
    t.context = {**t.context, "shared_groups": [
        {"members": [t.candidates[i].id for i in g["members"]], "p": g["p"], "rho": g["rho"],
         "signs": g["signs"], "sources": t.candidates[g["members"][0]].sources} for g in groups]}
    return t


def _disagree(rng, lo_range=HALF[2:15]):
    lo = rng.choice(lo_range)
    return [lo, lo + rng.choice([1.5, 2, 3, 4, 5])]


def _link_direction(change: str) -> str:
    a, b = change.split("->")
    linked = lambda r: r.startswith("U")
    return {(False, True): "to_linked", (True, False): "from_linked"}.get((linked(a), linked(b)), "within_linked")


def _shared_base(rng):
    src = _sources(rng)
    roles = ["U1", "U2", "K"] + (["L"] if rng.random() < 0.6 else [])
    base = {"U1": (_disagree(rng), None, "disagreement", src), "U2": (_disagree(rng), None, "disagreement", src),
            "K": ([rng.choice(HALF[4:21])], [1.0], "known", None)}
    if "L" in roles:
        q = rng.choice([0.05, 0.1, 0.15, 0.2, 0.25, 0.3])
        base["L"] = ([rng.choice([0, 0.5, 1]), rng.choice(HALF[14:31])], [round(1 - q, 2), q], "longshot",
                     _sources(rng))
    g = {"p": rng.choice([0.3, 0.4, 0.5, 0.6, 0.7]), "rho": rng.choice([0.8, 0.9, 0.95, 1.0]),
         "signs": [1, rng.choice([1, -1])]}
    return roles, base, g


def _shared_build(roles, base, g, names, order, correlated=True, k_value=None, tid="tmp", family="shared", **kw):
    cands = []
    for pos, ri in enumerate(order):
        r = roles[ri]
        sup, pr, kind, sources = base[r]
        if r == "K" and k_value is not None:
            sup = [k_value]
        cands.append(Candidate("ABCD"[pos], names[ri], list(sup), list(pr or [0.5, 0.5]), kind,
                               list(sources) if sources else None))
    t = Task(task_id=tid, family=family, candidates=cands, framing=kw.pop("framing", "model_disagreement"), **kw)
    members = [order.index(roles.index(r)) for r in ("U1", "U2")]
    t = apply_shared(t, [{"members": members, "p": g["p"], "rho": g["rho"], "signs": list(g["signs"])}])
    if not correlated:  # same marginals, no link
        t.joint = None
        t.context = {k: v for k, v in t.context.items() if k != "shared_groups"}
    return t


def gen_shared_flip_pairs(rng, n: int) -> list[Task]:
    """Linked task vs the same task with the link removed (identical marginals), kept only if the
    optimal measurement differs. Balanced between pairs where the link makes a linked material
    the one to measure (to_linked, opposite-sign errors) and pairs where it makes measuring a
    linked material less valuable (from_linked: positively correlated options are worse
    backups for each other)."""
    tasks, k, tries, quota = [], 0, 0, Counter()
    while k < n and tries < 4000 * n:
        tries += 1
        roles, base, g = _shared_base(rng)
        names, order = _names(rng, len(roles)), rng.sample(range(len(roles)), len(roles))
        qc = _quick(_shared_build(roles, base, g, names, order, True))
        qi = _quick(_shared_build(roles, base, g, names, order, False))
        if not (_clear_winner(qc) and _clear_winner(qi)) or set(qc["best_measure"]) & set(qi["best_measure"]):
            continue
        role_of = {"ABCD"[pos]: roles[ri] for pos, ri in enumerate(order)}
        change = f"{role_of[_material(qi['best_measure'][0])]}->{role_of[_material(qc['best_measure'][0])]}"
        direction = _link_direction(change)
        if quota[direction] >= (n + 1) // 2:
            continue
        quota[direction] += 1
        k += 1
        gid = f"sharedpair-{k:03d}"
        seed = rng.random()
        for member, corr in (("independent", False), ("correlated", True)):
            t = _shared_build(roles, base, g, names, order, corr, tid=f"{gid}-{member[:4]}", family="shared_flip_pair",
                              group_id=gid, meta={"member": member, "pair_change": change, "link_direction": direction,
                                                  "group": g})
            _finalize(t, random.Random(f"{seed}"))
            tasks.append(t)
    return tasks


def gen_shared_k_pairs(rng, n: int) -> list[Task]:
    """Both members carry the SAME link; only the known material's value differs, and the optimal
    measurement switches. The sign of the link therefore cannot settle the answer."""
    tasks, k, tries = [], 0, 0
    while k < n and tries < 4000 * n:
        tries += 1
        roles, base, g = _shared_base(rng)
        names, order = _names(rng, len(roles)), rng.sample(range(len(roles)), len(roles))
        hi = max(max(v[0]) for v in base.values())
        found = {}
        for kv in [x / 2 for x in range(1, int(2 * hi))]:
            o = _quick(_shared_build(roles, base, g, names, order, True, k_value=kv))
            if _clear_winner(o):
                found.setdefault(_material(o["best_measure"][0]), []).append(kv)
        if len(found) < 2:
            continue
        a, b = rng.sample(sorted(found), 2)
        ka, kb = rng.choice(found[a]), rng.choice(found[b])
        # require that ignoring the link gives a wrong answer for at least one member; otherwise
        # the pair tests K-reasoning only, not use of the link
        ign = [_quick(_shared_build(roles, base, g, names, order, False, k_value=kv))["best_measure"] for kv in (ka, kb)]
        if all(_material(i[0]) == m for i, m in zip(ign, (a, b))):
            continue
        k += 1
        gid = f"sharedk-{k:03d}"
        seed = rng.random()
        for member, kv in (("first", ka), ("second", kb)):
            t = _shared_build(roles, base, g, names, order, True, k_value=kv, tid=f"{gid}-{member}",
                              family="shared_k_pair", group_id=gid, meta={"member": member, "group": g, "b": kv})
            _finalize(t, random.Random(f"{seed}"))
            tasks.append(t)
    return tasks


def gen_shared_random(rng, n: int, budget_choices=(1, 1, 2), min_indep_fail: float = 0.5) -> tuple:
    tasks, tries, fails, bal = [], 0, 0, Balancer()
    while len(tasks) < n and tries < 2000 * n:
        tries += 1
        n_shared = rng.choice([2, 2, 3])
        m = n_shared + rng.randint(1, 2)
        names = _names(rng, m)
        src = _sources(rng)
        cands = [Candidate("ABCDE"[i], names[i], _disagree(rng), [0.5, 0.5], "disagreement", list(src))
                 for i in range(n_shared)]
        rest = _random_cands(rng, m - n_shared)
        for i, c in enumerate(rest):
            c.name = names[n_shared + i]
        cands += rest
        order = rng.sample(range(m), m)
        cands = [cands[i] for i in order]
        for pos, c in enumerate(cands):
            c.id = "ABCDE"[pos]
        members = [order.index(i) for i in range(n_shared)]
        tid = f"shared_random-{len(tasks) + 1:04d}"
        t = Task(task_id=tid, family="shared_random", candidates=cands, budget=rng.choice(budget_choices),
                 group_id=tid, framing="model_disagreement")
        apply_shared(t, [{"members": members, "p": rng.choice([0.3, 0.5, 0.7]), "rho": rng.choice([0.8, 0.9, 1.0]),
                          "signs": [1] + [rng.choice([1, -1]) for _ in members[1:]]}])
        o = _quick(t)
        if not _clear_winner(o):
            continue
        res = bal.evaluate(t, _answer_materials(o))
        if not bal.ok(res):
            continue
        _finalize(t, rng)
        indep_fail = "voi_indep" in t.oracle["heuristic_fails"]
        if not indep_fail and (len(tasks) - fails) >= (1 - min_indep_fail) * n:
            continue  # keep at least min_indep_fail of tasks where ignoring the link is wrong
        bal.commit(res)
        fails += indep_fail
        t.meta["indep_fails"] = indep_fail  # report the two strata separately
        tasks.append(t)
    return tasks, bal.report()


# ----------------------------------------------------------------------------- costs / stopping


def gen_stop_pairs(rng, n: int) -> list[Task]:
    """Measurements cost c. In one member some measurement is worth more than c; in the other,
    no measurement is (stop and choose is optimal). Half the pairs vary the known value K
    (fixed cost), half vary the cost (fixed task). This is the benchmark's headline question:
    can the agent tell when a measurement could change its decision enough to be worth it?"""
    tasks, k, tries = [], 0, 0
    while k < n and tries < 4000 * n:
        tries += 1
        p = sample_params(rng)
        names, order, su, sl = _names(rng, 3), rng.sample([0, 1, 2], 3), _sources(rng), _sources(rng)
        vary = "known" if k % 2 == 0 else "cost"
        got = {}
        if vary == "known":
            c = rng.choice([0.1, 0.2, 0.3, 0.5])
            for b in b_grid(p):
                w = _which(p, b, costs={"*": c})
                if w is not None:
                    got.setdefault("stop" if w == "stop" else "measure", []).append((b, c))
        else:
            b = rng.choice(b_grid(p))
            for c in [0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5]:
                w = _which(p, b, costs={"*": c})
                if w is not None:
                    got.setdefault("stop" if w == "stop" else "measure", []).append((b, c))
        if len(got) < 2:
            continue
        k += 1
        gid = f"stoppair-{k:03d}"
        seed = rng.random()
        for member in ("measure", "stop"):
            b, c = rng.choice(got[member])
            t = canonical_task(p, b, names, order, su, sl, task_id=f"{gid}-{member}", family="stop_pair",
                               framing="model_disagreement", group_id=gid, costs={"*": c},
                               meta={"member": member, "varies": vary, "cost": c})
            tasks.append(_finalize(t, random.Random(f"{seed}")))
    return tasks


# ----------------------------------------------------------------------------- isotherm


def _iso_meta(t: Task) -> dict:
    o = t.oracle
    if o["best_measure"] == [O.STOP]:
        return {"best_candidate": None}
    cid = _material(o["best_measure"][0])
    conds = [b.split("@", 1)[1] for b in o["best_measure"]]
    at_target = o["q"][f"{cid}@{t.target_condition}"]
    others = [c for c in t.conditions if c not in conds]
    return {"best_candidate": cid, "best_conditions": conds, "target_is_optimal": t.target_condition in conds,
            "target_pressure_loss": o["v_opt"] - at_target,
            "worst_pressure_loss": max((o["v_opt"] - o["q"][f"{cid}@{c}"] for c in others), default=0.0)}


# Uptakes at 0.4 mbar are small (0-3 mmol/g), so a fixed 0.05 mmol/g margin would reject most
# decision-relevant DAC tasks; use a margin relative to the stakes, with a small floor.
ISO_MARGIN = {"rel": 0.1, "abs_": 0.01, "min_voi": 0.05}

ISO_PAIR_KINDS = [("disagreement_sat", "known", "longshot"), ("disagreement_sat", "known", "longshot"),
                  ("disagreement_sat", "known"), ("disagreement_sat", "disagreement", "known"),
                  ("spread", "known", "longshot"), ("disagreement", "known", "longshot")]


def gen_iso_application_pairs(rng, n: int, framings=("isotherm_table", "isotherm_params"),
                              ablation_pairs: int = 50) -> list[Task]:
    """Same materials and beliefs; only the application (target pressure) changes."""
    tasks, k, tries = [], 0, 0
    while k < n and tries < 1000 * n:
        tries += 1
        kinds = list(rng.choice(ISO_PAIR_KINDS))
        rng.shuffle(kinds)
        names = _names(rng, len(kinds))
        spec = I.sample_spec(rng, names, kinds)
        pair = {app: I.make_task("tmp", "iso_application_pair", app, spec) for app in ("dac", "flue")}
        orc = {app: _quick(t) for app, t in pair.items()}
        if not all(_clear_winner(o, **ISO_MARGIN) for o in orc.values()):
            continue
        bd, bf = set(orc["dac"]["best_measure"]), set(orc["flue"]["best_measure"])
        if bd & bf:
            continue
        k += 1
        gid = f"isopair-{k:03d}"
        change = "material" if {_material(b) for b in bd} != {_material(b) for b in bf} else "pressure"
        seed = rng.random()
        for fr in framings[: 1 if k > ablation_pairs else None]:
            for app in ("dac", "flue"):
                t = I.make_task(f"{gid}-{app}-{fr}", "iso_application_pair", app, spec, group_id=gid,
                                meta={"member": app, "pair_change": change, "kinds": kinds})
                t.framing = fr
                _finalize(t, random.Random(f"{seed}"))
                t.meta.update(_iso_meta(t))
                tasks.append(t)
    return tasks


def _iso_single(rng, n, family, kinds_fn, accept, app_fn=lambda rng: "dac", framings=("isotherm_table",),
                balance=True, shared=False) -> tuple:
    tasks, tries, bal, k = [], 0, Balancer(), 0
    while k < n and tries < 2000 * n:
        tries += 1
        kinds = kinds_fn(rng)
        order = rng.sample(range(len(kinds)), len(kinds))
        kinds_o = [kinds[i] for i in order]
        tid = f"{family}-{k + 1:04d}"
        spec = I.sample_spec(rng, _names(rng, len(kinds_o)), kinds_o)
        t = I.make_task(tid, family, app_fn(rng), spec, group_id=tid,
                        meta={"kinds": [x.split("_")[0] for x in kinds_o]})
        if shared:
            members = [order.index(0), order.index(1)]
            src = I._sources(rng)
            for i in members:
                t.candidates[i].sources = list(src)
            apply_shared(t, [{"members": members, "p": rng.choice([0.3, 0.5, 0.7]),
                              "rho": rng.choice([0.8, 0.9, 1.0]), "signs": [1, rng.choice([1, -1])]}])
        o = _quick(t)
        if not _clear_winner(o, **ISO_MARGIN) or not accept(t, o):
            continue
        res = bal.evaluate(t, _answer_materials(o)) if balance else None
        if res is not None and not bal.ok(res):
            continue
        if res is not None:
            bal.commit(res)
        k += 1
        for fr in framings:
            tt = Task.from_dict(t.to_dict()) if len(framings) > 1 else t
            tt.framing = fr
            tt.task_id = f"{tid}-{fr}" if len(framings) > 1 else tid
            _finalize(tt, random.Random(f"{tid}"))
            tt.meta.update(_iso_meta(tt))
            tasks.append(tt)
    return tasks, bal.report()


def _off_target_only(t, o) -> bool:
    return t.target_condition not in {b.split("@", 1)[1] for b in o["best_measure"]}


def _trap(t, o) -> bool:
    """The optimal material is the saturating disagreement and measuring it at the pressure where
    it 'looks good' (150 mbar or 1 bar) loses at least half the value."""
    u = t.candidates[[k for k in range(len(t.candidates)) if t.meta["kinds"][k] == "disagreement"][0]].id
    if _material(o["best_measure"][0]) != u:
        return False
    vopt, v0 = o["v_opt"], o["v_no_measure"]
    worst = max(vopt - o["q"][f"{u}@{c}"] for c in ("150 mbar", "1 bar"))
    return worst >= 0.5 * (vopt - v0)


def _iso_random_kinds(rng):
    kinds_all = ["known", "known_moderate", "disagreement", "disagreement_moderate", "longshot", "spread",
                 "disagreement_sat"]
    weights = [2, 1, 2, 1, 2, 2, 2]
    while True:
        kinds = [rng.choices(kinds_all, weights)[0] for _ in range(rng.randint(3, 4))]
        if sum(k != "known" for k in kinds) >= 2:
            return kinds


# ----------------------------------------------------------------------------- iso_real

# Which source types a material's hypotheses mix. sim_sim: the two simulations disagree;
# sim_exp: a simulation vs a published measurement; exp_exp: two labs disagree (sample quality,
# activation); three: any three sources.
REAL_MIXES = {"sim_sim": (2, 0), "sim_exp": (1, 1), "exp_exp": (0, 2), "three": None}
REAL_MIN_GAP = 0.1  # mmol/g (two grid steps, ~ one measurement s.d.): hypotheses must differ by this somewhere


def _has_exp(t: Task) -> set[str]:
    return {c.id for c in _unc(t) if any(s == "exp" for s in t.meta["real"][c.id]["types"])}


def _sim_only(t: Task) -> set[str]:
    return {c.id for c in _unc(t) if all(s == "sim" for s in t.meta["real"][c.id]["types"])}


# Source-type shortcuts ("measure the material with an experimental report", or the reverse):
# balanced like the surface rules, so that trusting or distrusting a source TYPE cannot score
# above chance; whatever source-type preference an agent shows is then measurable as a bias.
SOURCE_RULES = {"has_experiment": _has_exp, "simulation_only": _sim_only}


def _distinct(srcs: list[dict], conds: list[str]) -> bool:
    return all(max(abs(a["values"][c] - b["values"][c]) for c in conds) >= REAL_MIN_GAP - 1e-9
               for i, a in enumerate(srcs) for b in srcs[i + 1:])


def _real_hypotheses(rng, mat: dict, conds: list[str]):
    """Pick 2-3 sources of one real material as its hypotheses (None if the mix is infeasible)."""
    sims = [s for s in mat["sources"] if s["type"] == "sim"]
    exps = [s for s in mat["sources"] if s["type"] == "exp"]
    feasible = [k for k, need in REAL_MIXES.items()
                if (need is None and len(sims) + len(exps) >= 3) or (need and len(sims) >= need[0] and len(exps) >= need[1])]
    if not feasible:
        return None
    mix = rng.choice(feasible)
    for _ in range(20):
        if mix == "three":
            srcs = rng.sample(sims + exps, 3)
        else:
            ns, ne = REAL_MIXES[mix]
            srcs = rng.sample(sims, ns) + rng.sample(exps, ne)
        rng.shuffle(srcs)
        if _distinct(srcs, conds):
            break
    else:
        return None
    if len(srcs) == 2:
        p = rng.choice([0.3, 0.4, 0.5, 0.6, 0.7])
        probs = [round(1 - p, 2), p]
    else:
        w = [rng.choice([1, 2, 3]) for _ in srcs]
        probs = [round(x / sum(w), 4) for x in w]
    return mix, srcs, probs


def _real_labels(srcs: list[dict]) -> list[str]:
    """Distinct display labels; several experimental reports are numbered in order of appearance."""
    n_exp = sum(s["type"] == "exp" for s in srcs)
    out, k = [], 0
    for s in srcs:
        if s["type"] == "exp" and n_exp > 1:
            k += 1
            out.append(f"{s['label']} (report {k})")
        else:
            out.append(s["label"])
    return out


# Measurement cost, in uptake units (mmol/g): the same scale as the value of information in these
# tasks (0.05-1 mmol/g), so that "is a measurement worth it at all?" has both answers.
ISO_REAL_COSTS = [0.05, 0.1, 0.2, 0.3, 0.5]


def _real_task(rng, tid: str, entries, conds, target, grid, noise, cost) -> Task:
    names = _names(rng, len(entries))
    cands, real = [], {}
    for j, ((m, mix, srcs, probs), nm) in enumerate(zip(entries, names)):
        cid = "ABCDE"[j]
        obs = {c: [s["values"][c] for s in srcs] for c in conds}
        cands.append(Candidate(cid, nm, support=list(obs[target]), probs=probs,
                               kind="known" if mix == "known" else ("spread" if len(srcs) > 2 else "disagreement"),
                               sources=_real_labels(srcs) if mix != "known" else None, obs=obs))
        real[cid] = {"material": m, "mix": mix, "types": [s["type"] for s in srcs],
                     "refs": [s.get("ref") or s.get("method") for s in srcs],
                     "files": [s.get("filename") or s.get("method") for s in srcs]}
    return Task(task_id=tid, family="iso_real", candidates=cands, budget=1, noise=noise,
                costs=None if cost is None else {"*": cost}, framing="isotherm_table", conditions=conds,
                target_condition=target, group_id=tid,
                context={"application": "flue", "application_text": I.APPLICATIONS["flue"]["text"], "grid": grid},
                meta={"real": real, "kinds": [c.kind for c in cands]})


def gen_iso_real(rng, n: int, pool: dict | None = None, costs=ISO_REAL_COSTS, stop_share: float = 1 / 3,
                 balance_rules=None) -> tuple:
    """Flue-gas tasks whose hypotheses are REAL simulated and measured isotherms (see
    realdata/pool.py). Material names are fictional; the real identity and every
    source's provenance are kept in meta["real"].

    Budget 1 with a measurement cost; in ~stop_share of tasks the right answer is to choose
    without measuring, at every cost level (otherwise "stop iff the cost is high" is a shortcut). Only the source-type rules are balanced: with nine real materials the
    surface rules cannot be (the published MOF-74 isotherms dwarf the other materials, so
    "measure the highest ceiling" is right in ~95% of the tasks where measuring is right); their
    hit rates are measured and returned instead. Budget 2 is not used: the order of two
    measurements rarely matters, so the first action ties and no task has a clear winner."""
    from .realdata.pool import load_pool
    pool = pool or load_pool()
    conds = list(pool["conditions"])
    target = I.APPLICATIONS["flue"]["target"]
    assert target in conds
    grid = pool["grid"]
    noise = {"per_condition": {c: O.gaussian_noise(I.NOISE_SIGMA[c], grid) for c in conds}}
    mats = pool["materials"]
    unc_pool = [m for m, d in mats.items() if len(d["sources"]) >= 2]
    known_pool = [m for m, d in mats.items() if d["n_exp"] >= 1]
    tasks, tries = [], 0
    n_cost, n_stop = Counter(), Counter()  # per cost level, so that the cost alone does not predict stopping
    bal = Balancer(rules=SOURCE_RULES if balance_rules is None else balance_rules)
    report = Balancer(rules={**SURFACE_RULES, **SOURCE_RULES})  # measured on the measure-tasks, not balanced
    while len(tasks) < n and tries < 2000 * n:
        tries += 1
        n_unc = rng.choice([2, 2, 3])
        n_known = rng.choice([1, 1, 2]) if n_unc == 2 else 1
        chosen = rng.sample(unc_pool, n_unc)
        rest = [m for m in known_pool if m not in chosen]
        entries = []
        for m in chosen:
            h = _real_hypotheses(rng, mats[m], conds)
            if h is None:
                break
            entries.append((m, *h))
        if len(entries) < n_unc:
            continue
        for m in rng.sample(rest, min(n_known, len(rest))):
            entries.append((m, "known", [rng.choice([x for x in mats[m]["sources"] if x["type"] == "exp"])], [1.0]))
        entries = rng.sample(entries, len(entries))
        tid = f"iso_real-{len(tasks) + 1:04d}"
        cost = rng.choice(costs) if costs else None
        t = _real_task(rng, tid, entries, conds, target, grid, noise, cost)
        o = _quick(t)
        if not _clear_winner(o, allow_stop=bool(costs), **ISO_MARGIN):
            continue
        is_stop = o["best_measure"] == [O.STOP]
        if costs and stop_share is not None:
            want_stop = n_stop[cost] < stop_share * (n_cost[cost] + 1)
            if is_stop != want_stop and tries % 50:  # soft quota per cost level
                continue
        if not is_stop:
            res = bal.evaluate(t, _answer_materials(o))
            if not bal.ok(res):
                continue
            bal.commit(res)
            report.commit(report.evaluate(t, _answer_materials(o)))
        n_cost[cost] += 1
        n_stop[cost] += is_stop
        _finalize(t, random.Random(tid))
        t.meta.update(_iso_meta(t))
        tasks.append(t)
    return tasks, report.report()


# ----------------------------------------------------------------------------- golden


def golden_tasks() -> list[Task]:
    """Hand-checked tasks (values verified by hand in tests/test_oracle.py)."""
    def canon(tid, b):
        return Task(tid, "golden", [
            Candidate("A", "MX-201", [2, 6], [0.5, 0.5], "disagreement", SOURCE_PAIRS[0]),
            Candidate("B", "QZ-317", [b], [1.0], "known"),
            Candidate("C", "KR-452", [0, 10], [0.9, 0.1], "longshot", SOURCE_PAIRS[1])],
            group_id="golden-proposal", framing="model_disagreement",
            meta={"roles": {"uncertain": "A", "known": "B", "longshot": "C"}})
    ts = [canon("golden-proposal-b4", 4.0), canon("golden-proposal-b8", 8.0), canon("golden-proposal-b1", 1.0)]
    ts.append(Task("golden-zero-voi", "golden", [
        Candidate("A", "TV-118", [1, 3], [0.5, 0.5]), Candidate("B", "LN-640", [7], [1.0]),
        Candidate("C", "PD-905", [0, 5], [0.8, 0.2])], group_id="golden-zero-voi"))
    ts.append(Task("golden-noisy", "golden", [
        Candidate("A", "HB-233", [2, 6], [0.5, 0.5]), Candidate("B", "RW-771", [4.5], [1.0])],
        noise={"offsets": [-1, 0, 1], "probs": [0.25, 0.5, 0.25]}, group_id="golden-noisy"))
    ts.append(Task("golden-budget2", "golden", [
        Candidate("A", "SJ-402", [2, 6], [0.5, 0.5]), Candidate("B", "VC-560", [4.5], [1.0]),
        Candidate("C", "GF-389", [0, 10], [0.8, 0.2])], budget=2, group_id="golden-budget2"))
    t = canon("golden-stop-b8", 8.0)  # proposal B=8 with a cost: measuring C is worth 0.2 < 0.3
    t.costs = {"*": 0.3}
    t.group_id = "golden-stop"
    ts.append(t)
    rng = random.Random(0)
    return [_finalize(t, rng) for t in ts]


# ----------------------------------------------------------------------------- main

NOISY = {"offsets": [-1, -0.5, 0, 0.5, 1], "probs": [0.1, 0.2, 0.4, 0.2, 0.1]}
DEFAULT_SIZES = dict(n_flip_pairs=240, n_flip_ablation=60, n_sweeps=30, n_random=300, n_controls=30, n_inv=60,
                     n_noisy=150, n_budget2=150, n_shared_pairs=150, n_shared_k=150, n_shared_random=200,
                     n_stop_pairs=200, n_cost_random=200, n_iso_pairs=150, n_iso_trap=150, n_iso_indirect=150,
                     n_iso_random=300, n_iso_shared=150, n_iso_real=150)


def build(seed=0, **sizes) -> tuple[dict, dict]:
    z = {**DEFAULT_SIZES, **sizes}
    rng = random.Random(seed)
    reports = {}

    def bal(name, res):
        tasks, rep = res
        reports[name] = rep
        return tasks

    fams = {}
    fams["flip_pair"] = gen_flip_pairs(rng, z["n_flip_pairs"], ablation_pairs=z["n_flip_ablation"])
    fams["sweep"] = gen_sweeps(rng, z["n_sweeps"])
    fams["random"] = bal("random", gen_random(rng, z["n_random"]))
    fams["control"] = gen_controls(rng, z["n_controls"])
    fams["invariance"] = gen_invariance(rng, z["n_inv"])
    fams["random_noisy"] = bal("random_noisy", gen_random(rng, z["n_noisy"], "random_noisy", noise=NOISY,
                                                          n_range=(2, 4)))
    fams["random_budget2"] = bal("random_budget2", gen_random(rng, z["n_budget2"], "random_budget2", budget=2,
                                                              n_range=(3, 4)))
    fams["shared_flip_pair"] = gen_shared_flip_pairs(rng, z["n_shared_pairs"])
    fams["shared_k_pair"] = gen_shared_k_pairs(rng, z["n_shared_k"])
    fams["shared_random"] = bal("shared_random", gen_shared_random(rng, z["n_shared_random"]))
    fams["stop_pair"] = gen_stop_pairs(rng, z["n_stop_pairs"])
    fams["cost_random"] = bal("cost_random", gen_random(rng, z["n_cost_random"], "cost_random", budget=2,
                                                        n_range=(3, 4), costs=[0.1, 0.2, 0.3, 0.5, 0.75],
                                                        stop_share=1 / 3))
    fams["iso_application_pair"] = gen_iso_application_pairs(rng, z["n_iso_pairs"])
    fams["iso_pressure_trap"] = bal("iso_pressure_trap", _iso_single(
        rng, z["n_iso_trap"], "iso_pressure_trap",
        lambda r: ["disagreement_sat"] + list(r.choice([["known"], ["known", "longshot"], ["known", "known"],
                                                        ["known", "disagreement"], ["known", "spread"]])),
        _trap, framings=("isotherm_table", "isotherm_params"), balance=False))
    fams["iso_indirect"] = bal("iso_indirect", _iso_single(
        rng, z["n_iso_indirect"], "iso_indirect",
        lambda r: ["disagreement_moderate"] + list(r.choice([["known_moderate"], ["known_moderate", "longshot"],
                                                             ["known", "known_moderate"],
                                                             ["known_moderate", "disagreement"]])),
        _off_target_only, balance=False))
    fams["iso_random"] = bal("iso_random", _iso_single(rng, z["n_iso_random"], "iso_random", _iso_random_kinds,
                                                       lambda t, o: True, app_fn=lambda r: r.choice(["dac", "flue"])))
    fams["iso_shared"] = bal("iso_shared", _iso_single(
        rng, z["n_iso_shared"], "iso_shared",
        lambda r: ["disagreement_sat", r.choice(["disagreement_sat", "disagreement"])] +
        list(r.choice([["known"], ["known", "longshot"], ["known", "known"], ["known", "disagreement"]])),
        lambda t, o: True, app_fn=lambda r: r.choice(["dac", "dac", "flue"]), shared=True))
    fams["iso_real"] = bal("iso_real", gen_iso_real(rng, z["n_iso_real"]))
    return fams, reports


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--private-out", default=None,
                    help="also write a private test set from $VOI_PRIVATE_SEED (never commit it)")
    ap.add_argument("--scale", type=float, default=1.0, help="multiply all family sizes (e.g. 0.1 for a quick build)")
    a = ap.parse_args()
    sizes = {k: max(2, round(v * a.scale)) for k, v in DEFAULT_SIZES.items()}
    out = Path(a.out)
    save_tasks(golden_tasks(), out / "golden.jsonl")
    fams, reports = build(a.seed, **sizes)
    all_tasks = [t for ts in fams.values() for t in ts]
    for split in ("dev", "test"):
        n = save_tasks([t for t in all_tasks if t.split == split], out / f"{split}.jsonl.gz")
        print(f"{split}: {n} tasks")
    for f, ts in fams.items():
        fails = Counter(h for t in ts for h in t.oracle["heuristic_fails"])
        groups = len({t.group_id for t in ts})
        print(f"  {f:21s} tasks={len(ts):5d} groups={groups:4d}  heuristic failures: {dict(fails.most_common(5))}")
    print("\nshortcut balancing (rule hit rate, chance rate) on the balanced families:")
    for f, rep in reports.items():
        worst = sorted(rep.items(), key=lambda kv: kv[1][1] - kv[1][0])[:3]
        print(f"  {f:21s} most over chance: {worst}")
    if a.private_out:
        pseed = int(os.environ["VOI_PRIVATE_SEED"])
        pf, _ = build(pseed, **sizes)
        n = save_tasks([t for ts in pf.values() for t in ts], Path(a.private_out) / "test_private.jsonl.gz")
        print(f"private test: {n} tasks -> {a.private_out}")


if __name__ == "__main__":
    main()
