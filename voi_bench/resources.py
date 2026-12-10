"""Explicit experiment context, tool validation, usage and shared budget accounting."""
from __future__ import annotations

import copy
import hashlib
import json
import math
import re
import threading
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

from .env import tool_specs
from .python_tool import tool_spec
from .render import FRAMINGS, ISO_FRAMINGS


def positive(value, name, *, optional=True):
    if value is None and optional:
        return
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite")


def effective_framing(task, requested=None):
    framing = requested or task.framing
    allowed = ISO_FRAMINGS if task.conditions else FRAMINGS
    if framing not in allowed:
        raise ValueError(f"{task.task_id}: framing {framing!r} is incompatible; expected {allowed}")
    return framing


def load_skills(paths):
    result = []
    for path in paths:
        path = Path(path).resolve()
        content = path.read_text(encoding="utf-8")
        result.append({"name": path.name, "path": str(path), "sha256": hashlib.sha256(content.encode()).hexdigest(),
                       "content": content})
    return result


def skills_text(skills):
    return "\n\n".join(f"<skill name={json.dumps(s['name'])}>\n{s['content']}\n</skill>" for s in skills)


def tools_for(task, framing=None):
    """Tool schemas whose candidate enum lists exactly the labels the prompt shows: option IDs in
    the abstract framing, material names otherwise. Listing both (as "name = id" aliases) revealed
    the internal IDs, which in invariance "reorder" variants give away the original order, and
    added names that the abstract framing leaves out. validate_call still accepts either form."""
    specs = copy.deepcopy(tool_specs(task)) + [tool_spec()]
    abstract = (framing or task.framing) == "abstract"
    labels = [c.id if abstract else c.name for c in task.candidates]
    for tool in specs:
        schema = tool["input_schema"]
        schema["additionalProperties"] = False
        if "candidate" in schema["properties"]:
            schema["properties"]["candidate"]["enum"] = labels
            schema["properties"]["candidate"]["description"] = (
                "The option, as labelled in the task." if abstract else "The material name, as listed in the task.")
    return specs


def canonical_pressure(task, value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("A pressure string is required.")
    try:
        return task.condition(value)
    except KeyError:
        pass
    def bar(text):
        m = re.fullmatch(r"\s*([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)\s*(bar|mbar|kpa|pa)\s*", text, re.I)
        if not m:
            return None
        return Decimal(m[1]) * {"bar": Decimal(1), "mbar": Decimal('.001'),
                               "pa": Decimal('.00001'), "kpa": Decimal('.01')}[m[2].lower()]
    value_bar = bar(value)
    if value_bar is not None:
        for condition in task.conditions or []:
            if value_bar == bar(condition):
                return condition
    raise ValueError(f"Unsupported pressure. Choose one of: {task.conditions}")


def validate_call(task, name, arguments):
    if name not in {"measure", "choose", "python"} or not isinstance(arguments, dict):
        raise ValueError("Use measure, choose or python with a JSON object.")
    allowed = {"code"} if name == "python" else {"candidate"}
    if name == "measure" and task.conditions:
        allowed.add("condition")
    if set(arguments) - allowed:
        raise ValueError(f"Unexpected arguments; allowed: {sorted(allowed)}")
    if name == "python":
        if not isinstance(arguments.get("code"), str):
            raise ValueError("python requires a code string.")
        return arguments
    if not isinstance(arguments.get("candidate"), str):
        raise ValueError("candidate must be a material name or ID string.")
    try:
        cid = task.candidate(arguments["candidate"]).id
    except KeyError:
        raise ValueError(f"Unknown material. Choose from {[c.name for c in task.candidates]}") from None
    result = {"candidate": cid}
    if name == "measure" and task.conditions:
        result["condition"] = canonical_pressure(task, arguments.get("condition"))
    return result


def usage_tokens(usage):
    """Normalize counts without double-counting reasoning, cached or total fields."""
    if "prompt_tokens" in usage:
        details = usage.get("prompt_tokens_details") or {}
        return {"input": usage.get("prompt_tokens") or 0, "output": usage.get("completion_tokens") or 0,
                "cached_input": details.get("cached_tokens") or 0, "cache_write": 0}
    read, write = usage.get("cache_read_input_tokens") or 0, usage.get("cache_creation_input_tokens") or 0
    return {"input": (usage.get("input_tokens") or 0) + read + write, "output": usage.get("output_tokens") or 0,
            "cached_input": read, "cache_write": write}


def conservative_count(payload):
    # Byte count + generous framing overhead, not a provider-exact tokenizer count.
    size = len(json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    return {"tokens": size + 1024, "method": "conservative_utf8_bytes_plus_1024", "exact": False}


def cost_usd(tokens, prices):
    if not prices:
        return 0.0
    ordinary = max(0, tokens["input"] - tokens.get("cached_input", 0) - tokens.get("cache_write", 0))
    return (ordinary * prices["input"] + tokens["output"] * prices["output"] +
            tokens.get("cached_input", 0) * prices.get("cached_input", prices["input"]) +
            tokens.get("cache_write", 0) * prices.get("cache_write", prices["input"])) / 1e6


@dataclass
class Reservation:
    tokens: int
    usd: float


class BudgetExceeded(Exception):
    pass


class Ledger:
    """Atomic reservations shared by concurrent episodes. Unknown requests keep reservations.

    Costs are estimates under user-supplied rates, not a guarantee about remote billing.
    """
    def __init__(self, *, max_tokens=None, max_usd=None, initial_tokens=0, initial_usd=0):
        positive(max_tokens, "max_total_tokens")
        positive(max_usd, "max_usd")
        self.max_tokens, self.max_usd = max_tokens, max_usd
        self.tokens, self.usd = initial_tokens, initial_usd
        self.lock = threading.Lock()

    def reserve(self, inputs, outputs, prices):
        amount = inputs + outputs
        rate = max(prices.values()) if prices else 0
        dollars = (inputs * rate + outputs * prices["output"]) / 1e6 if prices else 0
        with self.lock:
            if self.max_tokens is not None and self.tokens + amount > self.max_tokens:
                raise BudgetExceeded("total_token_budget")
            if self.max_usd is not None and self.usd + dollars > self.max_usd + 1e-12:
                raise BudgetExceeded("cost_budget")
            self.tokens += amount
            self.usd += dollars
        return Reservation(amount, dollars)

    def settle(self, reservation, usage, prices):
        counts = usage_tokens(usage) if usage else None
        amount = counts["input"] + counts["output"] if counts else reservation.tokens
        dollars = cost_usd(counts, prices) if counts else reservation.usd
        with self.lock:
            self.tokens += amount - reservation.tokens
            self.usd += dollars - reservation.usd
        return {"tokens": amount, "estimated_usd": dollars, "usage_known": bool(usage)}

    def snapshot(self):
        with self.lock:
            return {"tokens": self.tokens, "estimated_usd": self.usd,
                    "max_tokens": self.max_tokens, "max_usd": self.max_usd}
