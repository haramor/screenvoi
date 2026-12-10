"""Task schema shared by the generator, the oracle, the agent harness and the scoring code.

Everything that crosses the boundary between the benchmark (tasks + oracle) and the agent/eval side is defined here.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

SCHEMA_VERSION = "0.2"


@dataclass
class Candidate:
    """One material. Its true uptake is unknown to the agent; `support`/`probs` is the
    agent's (correct) prior over it. A candidate with a single support point is known.

    Hypotheses: entry h of `support`/`probs` is one hypothesis about the material (e.g. "model
    X is right"): its value at the target condition and its probability. For tasks with several
    measurable conditions, `obs[cond][h]` is what a measurement at `cond` returns under h, and
    `sources[h]` / `params[h]` describe the hypothesis."""

    id: str  # stable internal id ("A", "B", ...); also accepted as an action argument
    name: str  # display name shown to the agent (fictional codes, to avoid memorised priors)
    support: list[float]
    probs: list[float]
    kind: str = "auto"  # known | disagreement | longshot | spread (used for rendering)
    sources: list[str] | None = None  # e.g. model names for the "model_disagreement" framing
    obs: dict[str, list[float]] | None = None  # condition -> observation under each hypothesis
    params: list[dict] | None = None  # physical parameters of each hypothesis (isotherm tasks)

    @property
    def is_known(self) -> bool:
        return sum(1 for p in self.probs if p > 0) == 1


@dataclass
class Task:
    task_id: str
    family: str  # flip_pair | sweep | random | control | invariance | golden | ...
    candidates: list[Candidate]
    budget: int = 1  # number of measurements allowed before choosing
    # None = exact; {"offsets": [...], "probs": [...]} for every condition; or
    # {"per_condition": {condition: {"offsets", "probs"} | None}}
    noise: dict | None = None
    costs: dict | None = None  # None = free; {"*": c} per measurement; or {condition: c}
    framing: str = "scientific"  # abstract | scientific | model_disagreement
    units: str = "mmol/g"
    true_values: dict[str, float] = field(default_factory=dict)  # hidden from the agent
    true_hypothesis: dict[str, int] = field(default_factory=dict)  # hidden; index into support
    conditions: list[str] | None = None  # measurable conditions (None = measure the value itself)
    target_condition: str | None = None  # condition whose uptake is the payoff
    context: dict[str, Any] = field(default_factory=dict)  # e.g. application, shared_groups
    # Joint prior over hypothesis assignments, for correlated (shared-error) tasks:
    # {"configs": [[h_A, h_B, ...], ...], "probs": [...]}. None = candidates independent.
    # Candidate.probs must equal the marginals of this joint.
    joint: dict | None = None
    group_id: str | None = None  # links flip pairs / sweeps / invariance variants
    split: str = "test"
    meta: dict[str, Any] = field(default_factory=dict)
    oracle: dict[str, Any] | None = None  # filled by oracle.annotate()

    def candidate(self, key: str) -> Candidate:
        """Look up a candidate by id or display name (case-insensitive)."""
        k = str(key).strip().lower()
        for c in self.candidates:
            if c.id.lower() == k or c.name.lower() == k:
                return c
        raise KeyError(f"unknown candidate {key!r}")

    def condition(self, key: str | None) -> str | None:
        """Resolve a condition name (case/space-insensitive). A bare number is accepted when it
        equals the number of exactly one condition ("0.4" -> "0.4 mbar"); substrings are not, so
        "50 mbar" or "4" cannot silently become "150 mbar" or "0.4 mbar".
        For tasks with conditions a condition is required: defaulting to the target would hand
        the agent the answer to "which pressure is worth measuring"."""
        if not self.conditions:
            return None
        if key is None or str(key).strip() == "":
            raise KeyError("this task requires a measurement condition (pressure)")
        norm = lambda x: str(x).lower().replace(" ", "")
        k = norm(key)
        exact = [c for c in self.conditions if norm(c) == k]
        if exact:
            return exact[0]
        try:
            num = float(k)
        except ValueError:
            raise KeyError(f"unknown condition {key!r}") from None
        same = [c for c in self.conditions if _leading_number(c) == num]
        if len(same) == 1:
            return same[0]
        raise KeyError(f"unknown condition {key!r}")

    def index(self, key: str) -> int:
        cid = self.candidate(key).id
        return next(i for i, c in enumerate(self.candidates) if c.id == cid)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["schema_version"] = SCHEMA_VERSION
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Task":
        d = dict(d)
        d.pop("schema_version", None)
        d["candidates"] = [Candidate(**c) for c in d["candidates"]]
        return cls(**d)


def _leading_number(cond: str) -> float | None:
    """The number a condition name starts with ("150 mbar" -> 150.0), or None."""
    head = str(cond).strip().split(" ")[0]
    try:
        return float(head)
    except ValueError:
        return None


def _open(path: Path, mode: str):
    """Transparent gzip for *.gz (task files are ~10x smaller compressed)."""
    if path.suffix == ".gz":
        import gzip
        return gzip.open(path, mode + "t", encoding="utf-8")
    return path.open(mode)


def save_tasks(tasks: Iterable[Task], path: str | Path) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with _open(path, "w") as f:
        for t in tasks:
            f.write(json.dumps(t.to_dict()) + "\n")
            n += 1
    return n


def load_tasks(path: str | Path) -> list[Task]:
    path = Path(path)
    if not path.exists() and Path(str(path) + ".gz").exists():
        path = Path(str(path) + ".gz")
    with _open(path, "r") as f:
        return [Task.from_dict(json.loads(line)) for line in f if line.strip()]


# Agent run log (written by env.MeasurementEnv, consumed by metrics.score_log):
# {
#   "task_id": str, "agent": str,
#   "actions": [{"type": "measure", "candidate": "A", "condition": None, "observed": 6.0},
#               {"type": "choose",  "candidate": "A"}],
#   "reward": float | None,        # true uptake of the chosen material
#   "invalid_actions": int,
#   "transcript": optional, anything the agent side wants to keep
# }
