"""Text environment the agent interacts with. The agent side only needs:

    env = MeasurementEnv(task)
    prompt = env.reset()
    env.step({"type": "measure", "candidate": "MX-214"}) -> (text, done, info)
    env.step({"type": "measure", "candidate": "MX-214", "condition": "0.4 mbar"})  # isotherm tasks
    env.step({"type": "choose",  "candidate": "MX-214"}) -> (text, done, info)
    env.log  -> dict in the run-log format (see schema.py)

tool_specs(task) gives JSON-schema tool definitions for function-calling agents.
"""

from __future__ import annotations

import hashlib
import random

from .render import render_observation, render_prompt
from .schema import Task

_CAND = {"type": "string", "description": "Material name as listed."}

TOOL_SPECS = [
    {
        "name": "measure",
        "description": "Measure the CO2 uptake of one material (uses one measurement).",
        "input_schema": {"type": "object", "properties": {"candidate": _CAND}, "required": ["candidate"]},
    },
    {
        "name": "choose",
        "description": "Make your final recommendation. Ends the episode.",
        "input_schema": {"type": "object", "properties": {"candidate": _CAND}, "required": ["candidate"]},
    },
]


def tool_specs(task: Task) -> list[dict]:
    """Tool definitions for this task; adds a `condition` argument when the task has several
    measurable conditions."""
    if not task.conditions:
        return TOOL_SPECS
    measure = {
        "name": "measure",
        "description": "Measure the CO2 uptake of one material at one pressure (uses one measurement).",
        "input_schema": {"type": "object", "properties": {
            "candidate": _CAND,
            "condition": {"type": "string", "enum": list(task.conditions),
                          "description": "CO2 partial pressure at which to measure."}},
            "required": ["candidate", "condition"]},
    }
    return [measure, TOOL_SPECS[1]]


class MeasurementEnv:
    def __init__(self, task: Task, framing: str | None = None, agent: str = "unknown", seed: int = 0):
        self.task = task
        self.framing = framing or task.framing
        self.agent = agent
        h = int(hashlib.sha256(f"{task.task_id}:{seed}".encode()).hexdigest()[:12], 16)
        self.rng = random.Random(h)
        self.reset()

    def reset(self) -> str:
        self.remaining = self.task.budget
        self.done = False
        self.cost_paid = 0.0
        self.log = {"task_id": self.task.task_id, "agent": self.agent, "framing": self.framing,
                    "actions": [], "reward": None, "uptake": None, "cost": 0.0, "invalid_actions": 0}
        return render_prompt(self.task, self.framing)

    def _measure_value(self, cid: str, cond: str | None) -> float:
        c = self.task.candidate(cid)
        if cond is None:
            v = self.task.true_values[cid]
        else:
            v = c.obs[cond][self.task.true_hypothesis[cid]]
        nz = self.task.noise
        if nz and "per_condition" in nz:
            nz = nz["per_condition"].get(cond)
        if nz:
            v += self.rng.choices(nz["offsets"], weights=nz["probs"])[0]
        return round(v, 9)

    def _cost(self, cond: str | None) -> float:
        c = self.task.costs or {}
        return float(c.get(cond if cond is not None else "*", c.get("*", 0.0)))

    def _invalid(self, msg: str, err: str):
        self.log["invalid_actions"] += 1
        return msg, False, {"error": err}

    def step(self, action: dict) -> tuple[str, bool, dict]:
        if self.done:
            return "The episode is over.", True, {"error": "done"}
        typ = str(action.get("type", "")).lower()
        try:
            cand = self.task.candidate(action.get("candidate", ""))
        except KeyError:
            names = ", ".join(c.name for c in self.task.candidates)
            return self._invalid(f"Unknown material {action.get('candidate')!r}. Valid names: {names}.", "unknown")
        if typ == "measure":
            if self.remaining <= 0:
                return self._invalid("No measurements left; you must choose now.", "budget")
            try:
                cond = self.task.condition(action.get("condition"))
            except KeyError:
                valid = ", ".join(self.task.conditions or [])
                given = action.get("condition")
                if given is None or str(given).strip() == "":
                    return self._invalid(f"This task needs a pressure for each measurement: {valid}.", "condition")
                return self._invalid(f"Unknown condition {given!r}. Valid: {valid}.", "condition")
            y = self._measure_value(cand.id, cond)
            self.remaining -= 1
            self.cost_paid += self._cost(cond)
            self.log["cost"] = self.cost_paid
            self.log["actions"].append({"type": "measure", "candidate": cand.id, "condition": cond, "observed": y})
            return render_observation(self.task, cand, y, self.remaining, self.framing, cond), False, {"observed": y}
        if typ == "choose":
            self.done = True
            u = self.task.true_values[cand.id]
            r = u - self.cost_paid
            self.log["actions"].append({"type": "choose", "candidate": cand.id})
            self.log["uptake"], self.log["reward"] = u, r
            return f"You chose {cand.name}. Its true value is {u:g}.", True, {"reward": r, "uptake": u}
        return self._invalid(f"Unknown action type {typ!r}; use measure or choose.", "action")

    # convenience wrappers
    def measure(self, candidate: str, condition: str | None = None):
        return self.step({"type": "measure", "candidate": candidate, "condition": condition})

    def choose(self, candidate: str):
        return self.step({"type": "choose", "candidate": candidate})
