"""Expand JSON condition matrices and replicates with one roster and shared resource ledger."""
from __future__ import annotations

import fcntl
import itertools
import json
from pathlib import Path
import re

from .resources import Ledger
from .run import execute_condition, existing_charges, prepare


def expand(path):
    path = Path(path).resolve()
    config = json.loads(path.read_text())
    allowed = {"version", "defaults", "conditions", "output_dir", "max_workers", "requests_per_minute", "max_total_tokens", "max_usd"}
    if set(config) - allowed or config.get("version") != 1:
        raise ValueError("experiment needs version 1 and recognized top-level keys")
    if not isinstance(config.get("conditions"), list) or not config["conditions"]:
        raise ValueError("experiment needs a nonempty conditions list")
    base = path.parent
    output = Path(config.get("output_dir", "runs"))
    if not output.is_absolute():
        output = base / output
    prepared, names, roster = [], set(), None
    for condition in config["conditions"]:
        if not isinstance(condition, dict) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", condition.get("name", "")):
            raise ValueError("each condition needs a simple unique name")
        if condition["name"] in names:
            raise ValueError("duplicate condition name")
        names.add(condition["name"])
        matrix = condition.get("matrix", {})
        if not isinstance(matrix, dict) or any(not isinstance(v, list) or not v for v in matrix.values()):
            raise ValueError("matrix axes must be nonempty lists")
        if {"name", "seeds", "matrix", "agent", "out", "seed"} & set(matrix):
            raise ValueError("matrix cannot override identity; use seeds for replicates")
        # A seed given only in "defaults" applies too (it used to be replaced by 0).
        seeds = condition.get("seeds", [condition.get("seed", config.get("defaults", {}).get("seed", 0))])
        if not isinstance(seeds, list) or not seeds or len(set(seeds)) != len(seeds):
            raise ValueError("seeds must be a nonempty list of unique integers")
        ordinary = {k: v for k, v in condition.items() if k not in {"name", "matrix", "seeds"}}
        if {"agent", "out"} & set(ordinary):
            raise ValueError("experiment controls agent/out labels")
        axes = list(matrix)
        combinations = itertools.product(*(matrix[k] for k in axes)) if axes else [()]
        for index, values in enumerate(combinations):
            overrides = {**ordinary, **dict(zip(axes, values))}
            settings = {**config.get("defaults", {}), **overrides}
            # A condition can switch the alternative budget mode inherited from defaults.
            if overrides.get("context_limit") is not None and "time_limit" not in overrides:
                settings["time_limit"] = None
            if overrides.get("time_limit") is not None and "context_limit" not in overrides:
                settings["context_limit"] = None
            for key in ("max_workers", "requests_per_minute", "max_total_tokens", "max_usd"):
                if key in config:
                    settings[key] = config[key]
            for seed in seeds:
                c = {**settings, "seed": seed}
                if not isinstance(seed, int) or isinstance(seed, bool):
                    raise ValueError("replicate seeds must be integers")
                name = condition["name"] + (f"-m{index}" if axes else "") + f"-seed{seed}"
                c.update(agent=name, out=str(output / f"{name}.jsonl"))
                for key in ("tasks", "instructions_file"):
                    if key in c and c[key] is not None:
                        p = Path(c[key])
                        c[key] = str(p if p.is_absolute() else base / p)
                c["skills"] = [str(Path(p) if Path(p).is_absolute() else base / p) for p in c.get("skills", [])]
                item = prepare(c)
                if prepared and any(item[1][k] != prepared[0][1][k] for k in
                                    ("max_total_tokens", "max_usd", "requests_per_minute")):
                    raise ValueError("shared budgets and request rate must be configured consistently across conditions")
                ids = item[2]["selected_task_ids"]
                dataset = item[2]["dataset_sha256"]
                identity = (ids, dataset)
                if roster is None:
                    roster = identity
                elif identity != roster:
                    raise ValueError("all conditions/replicates must select the same task roster and dataset")
                prepared.append(item)
    return config, prepared, output


def run_experiment(path, *, resume=False, dry_run=False):
    config, conditions, output = expand(path)
    if dry_run:
        print(json.dumps({"conditions": len(conditions), "selected_task_ids": conditions[0][2]["selected_task_ids"]}, indent=2))
        for item in conditions:
            execute_condition({}, dry_run=True, prepared=item)
        return
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".experiment.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("another process is running this experiment") from exc
        return _run_locked(path, config, conditions, output, resume)


def _run_locked(path, config, conditions, output, resume):
    from .providers import RateLimiter
    # Conditions execute in deterministic order; episodes within each condition run concurrently.
    # This keeps a shared concurrency ceiling and resource ledger across the whole experiment.
    initial = [existing_charges(item[1]["out"]) for item in conditions] if resume else []
    first = conditions[0][1]
    ledger = Ledger(max_tokens=config.get("max_total_tokens", first["max_total_tokens"]),
                    max_usd=config.get("max_usd", first["max_usd"]),
                    initial_tokens=sum(t for t, _ in initial), initial_usd=sum(c for _, c in initial))
    limiter = RateLimiter(config.get("requests_per_minute", first["requests_per_minute"]))
    snapshot = {"version": 1, "source_config": json.loads(Path(path).read_text()),
                "runs": [item[2] for item in conditions]}
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / "experiment.manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != snapshot:
        raise ValueError("experiment manifest changed; choose a new output_dir")
    manifest.write_text(json.dumps(snapshot, indent=2) + "\n")
    for item in conditions:
        execute_condition({}, resume=resume, prepared=item, ledger=ledger, rate_limiter=limiter)
        from .evaluate import read_logs
        statuses = {r.get("status") for r in read_logs(item[1]["out"])}
        if statuses & {"api_error", "cost_budget", "total_token_budget"}:
            raise SystemExit(1)
    print(json.dumps({"experiment_budget": ledger.snapshot()}))
