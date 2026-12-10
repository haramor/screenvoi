"""Isotherm-grounded task family (the AtomisticSkills CO2 setting, cf. its Fig. 5).

Each material's CO2 uptake follows a dual-site Langmuir isotherm: a physisorption site plus
an optional strong (chemisorption-like) binding site,

    q(P) = sum_s qsat_s * K_s P / (1 + K_s P),   K_s = K0 * exp(Qst_s / (R T)).

The uptake that matters depends on the application: ~0.4 mbar CO2 for direct air capture
(DAC) and ~150 mbar for flue gas. At flue-gas pressure the strong site is saturated under
almost any binding strength, so two models that disagree about the strong site's binding
energy predict similar flue-gas uptake but very different DAC uptake. This is the
AtomisticSkills finding: the material that screened well was useful for flue gas, not air.

A measurement is (material, pressure). Measurement error depends on pressure: at 0.4 mbar
very little CO2 is adsorbed (often less than one molecule per simulation box), so a direct
measurement there is much noisier than at 150 mbar or 1 bar. Hence measuring at the target
pressure is not automatically best: when two hypotheses differ more (relative to the error)
at a higher pressure, the off-target measurement is more informative about the target value.
Measuring at a pressure where the hypotheses agree is worthless.

Families
  iso_application_pair  the same materials, target = DAC vs flue gas; the optimal
                        measurement (material and/or pressure) differs between the two
  iso_pressure_trap     DAC target; the material worth measuring has a disagreement that only
                        shows at air-capture pressure, so measuring it at 150 mbar or 1 bar
                        (where it "looks good") is worth little
  iso_indirect          DAC target; the most informative measurement is at a HIGHER pressure
                        (the hypotheses differ there by more than the measurement error)
  iso_random            3-4 materials, random hypothesis structures, either application
"""

from __future__ import annotations

import math
import random

from .schema import Candidate, Task

R = 8.314e-3  # kJ / (mol K)
T = 298.15  # K
K0 = 1e-5  # 1/bar, Langmuir pre-exponential factor (order of magnitude typical for CO2)

CONDITIONS = ["0.4 mbar", "150 mbar", "1 bar"]
PRESSURE_BAR = {"0.4 mbar": 4e-4, "150 mbar": 0.15, "1 bar": 1.0}
APPLICATIONS = {
    "dac": {"target": "0.4 mbar",
            "text": "direct air capture (CO2 partial pressure about 0.4 mbar, i.e. 400 ppm in air)"},
    "flue": {"target": "150 mbar",
             "text": "post-combustion capture from flue gas (CO2 partial pressure about 150 mbar, i.e. 15%)"},
}
GRID = 0.05  # mmol/g: predictions are rounded to this grid; noise offsets are contiguous multiples of it
NOISE_SIGMA = {"0.4 mbar": 0.25, "150 mbar": 0.1, "1 bar": 0.1}  # mmol/g, see module docstring

FF_PAIRS = [
    ("GCMC with a generic (UFF) force field", "GCMC with DFT-derived binding-site parameters"),
    ("a machine-learned interatomic potential", "periodic DFT binding-energy calculations"),
    ("GCMC with the DREIDING force field", "GCMC with a force field fitted to DFT at the open metal site"),
]


def langmuir(qsat: float, qst: float, p_bar: float) -> float:
    k = K0 * math.exp(qst / (R * T))
    return qsat * k * p_bar / (1 + k * p_bar)


def uptake(params: dict, p_bar: float) -> float:
    return sum(langmuir(s["qsat"], s["qst"], p_bar) for s in params["sites"])


def predictions(params: dict) -> dict[str, float]:
    # Rounded to GRID; the noise lives on the same grid (see oracle.gaussian_noise), otherwise
    # the decimals of a noisy reading would identify the hypothesis.
    return {c: round(round(uptake(params, PRESSURE_BAR[c]) / GRID) * GRID, 2) for c in CONDITIONS}


def noise_model() -> dict:
    from .oracle import gaussian_noise
    return {"per_condition": {c: gaussian_noise(NOISE_SIGMA[c], GRID) for c in CONDITIONS}}


# ----------------------------------------------------------------------------- hypotheses


def _phys(rng):
    return {"qsat": rng.choice([2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0]), "qst": rng.choice([20, 22, 24, 26, 28, 30])}


def _strong(rng, lo=40, hi=66):
    return {"qsat": rng.choice([0.5, 1.0, 1.5, 2.0, 2.5, 3.0]), "qst": rng.choice(range(lo, hi, 2))}


SPREAD_SOURCES = ["GCMC with a generic (UFF) force field", "GCMC with DFT-derived binding-site parameters",
                  "a machine-learned interatomic potential", "periodic DFT binding-energy calculations"]


def hyp_known(rng):
    sites = [_phys(rng)] + ([_strong(rng)] if rng.random() < 0.6 else [])
    return [{"sites": sites}], [1.0], ["experimentally measured isotherm"]


def hyp_disagreement(rng, saturating: bool | None = None):
    """Two models agree on the physisorption site but disagree about the strong site's binding
    energy (a generic force field typically underestimates it).

    saturating=True (the AtomisticSkills situation): both energies are high enough that the
    strong site is saturated at flue-gas pressure, so the models agree at 150 mbar and 1 bar
    and disagree only at air-capture pressure. saturating=False: the weaker estimate is low
    enough that the models also disagree at higher pressures."""
    if saturating is None:
        saturating = rng.random() < 0.6
    phys = _phys(rng)
    qsat2 = rng.choice([1.0, 1.5, 2.0, 2.5, 3.0])
    if saturating:
        weak_qst = rng.choice([42, 44, 46])
        strong_qst = weak_qst + rng.choice([6, 8, 10, 12, 16])
    else:
        strong_qst = rng.choice(range(44, 66, 2))
        weak_qst = strong_qst - rng.choice([14, 16, 20])
    p_strong = rng.choice([0.3, 0.4, 0.5, 0.6, 0.7])
    h_weak = {"sites": [phys, {"qsat": qsat2, "qst": weak_qst}]}
    h_strong = {"sites": [phys, {"qsat": qsat2, "qst": strong_qst}]}
    return [h_weak, h_strong], [round(1 - p_strong, 2), p_strong], _sources(rng)


def _sources(rng) -> list[str]:
    """Which method predicts the stronger binding is counterbalanced, so that 'trust the more
    sophisticated method' priors are not confounded with the answer."""
    src = list(rng.choice(FF_PAIRS))
    if rng.random() < 0.5:
        src.reverse()
    return src


def hyp_longshot(rng):
    q = rng.choice([0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4])
    phys = {"qsat": rng.choice([1.0, 1.5, 2.0, 2.5]), "qst": rng.choice([18, 20, 22, 24])}
    strong = {"qsat": rng.choice([2.0, 2.5, 3.0, 3.5, 4.0]), "qst": rng.choice(range(50, 68, 2))}
    return ([{"sites": [phys]}, {"sites": [phys, strong]}], [round(1 - q, 2), q], _sources(rng))


def hyp_spread(rng):
    phys = _phys(rng)
    qsat2 = rng.choice([1.0, 1.5, 2.0, 2.5])
    qsts = sorted(rng.sample(range(36, 66, 2), 3))
    w = [rng.choice([1, 2, 3]) for _ in qsts]
    return ([{"sites": [phys, {"qsat": qsat2, "qst": x}]} for x in qsts], [round(x / sum(w), 4) for x in w],
            rng.sample(SPREAD_SOURCES, 3))


def hyp_disagreement_moderate(rng):
    """Disagreement about a MODERATE binding site (38-46 kJ/mol vs 10-16 kJ/mol weaker): the two
    hypotheses differ by only ~0.1-0.4 mmol/g at 0.4 mbar (within the error of a direct low-pressure
    measurement) but by ~1-2 mmol/g at 150 mbar, so measuring at the higher pressure is the
    informative way to learn the DAC uptake."""
    phys = _phys(rng)
    qsat2 = rng.choice([1.0, 1.5, 2.0, 2.5, 3.0])
    strong_qst = rng.choice([38, 40, 42, 44, 46])
    weak_qst = strong_qst - rng.choice([10, 12, 14, 16])
    p_strong = rng.choice([0.3, 0.4, 0.5, 0.6, 0.7])
    return ([{"sites": [phys, {"qsat": qsat2, "qst": weak_qst}]}, {"sites": [phys, {"qsat": qsat2, "qst": strong_qst}]}],
            [round(1 - p_strong, 2), p_strong], _sources(rng))


def hyp_known_moderate(rng):
    sites = [_phys(rng), {"qsat": rng.choice([1.0, 1.5, 2.0, 2.5, 3.0]), "qst": rng.choice([38, 40, 42, 44, 46, 48])}]
    return [{"sites": sites}], [1.0], ["experimentally measured isotherm"]


KINDS = {"known": hyp_known, "disagreement": hyp_disagreement, "longshot": hyp_longshot, "spread": hyp_spread,
         "disagreement_sat": lambda rng: hyp_disagreement(rng, saturating=True),
         "disagreement_moderate": hyp_disagreement_moderate, "known_moderate": hyp_known_moderate}


def make_candidate(cid: str, name: str, kind: str, hyps, probs, sources, target: str) -> Candidate:
    preds = [predictions(h) for h in hyps]
    return Candidate(cid, name, support=[p[target] for p in preds], probs=probs, kind=kind, sources=sources,
                     obs={c: [p[c] for p in preds] for c in CONDITIONS}, params=hyps)


def make_task(task_id: str, family: str, app: str, spec: list[tuple], **kw) -> Task:
    """spec: [(id, name, kind, hyps, probs, sources), ...]"""
    target = APPLICATIONS[app]["target"]
    cands = [make_candidate(cid, nm, kind, h, p, s, target) for cid, nm, kind, h, p, s in spec]
    return Task(task_id=task_id, family=family, candidates=cands, noise=noise_model(), framing="isotherm_table",
                conditions=list(CONDITIONS), target_condition=target,
                context={"application": app, "application_text": APPLICATIONS[app]["text"], "grid": GRID}, **kw)


def sample_spec(rng, names, kinds) -> list[tuple]:
    out = []
    for j, (nm, kind) in enumerate(zip(names, kinds)):
        h, p, s = KINDS[kind](rng)
        out.append(("ABCDE"[j], nm, kind.split("_")[0], h, p, s))
    return out
