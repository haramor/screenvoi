"""Run one reproducible LLM/reference condition, or a JSON experiment matrix."""
from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import fcntl
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import math
import os
from pathlib import Path
import sys

from .agent import PROMPTS, run_episode, system_prompt
from .evaluate import read_logs
from .render import FRAMINGS, ISO_FRAMINGS, render_prompt
from .resources import Ledger, effective_framing, load_skills, positive
from .schema import load_tasks

DEFAULTS = {"tasks": "data/dev.jsonl.gz", "policy": "oracle", "prompt_variant": "zero_shot",
            "seed": 0, "instructions": "", "skills": [], "time_limit": None, "context_limit": None,
            "model_context_window": None, "max_episode_tokens": None, "max_tokens": 16384,
            "max_turns": 20, "system_role": "developer",
            "temperature": None, "python_timeout": 10, "request_timeout": 120,
            "token_counter": "estimate", "retries": 0, "retry_backoff": 1,
            "reasoning_effort": None, "thinking": None, "thinking_budget": None,
            "effort": None, "prices": None, "max_workers": 1, "requests_per_minute": None,
            "max_total_tokens": None, "max_usd": None}
CONDITION_KEYS = set(DEFAULTS) | {"provider", "model", "agent", "out", "families", "task_ids", "limit",
                                "limit_groups", "framing", "instructions_file"}


def fingerprint(tasks):
    return hashlib.sha256(b"\n".join(json.dumps(t.to_dict(), sort_keys=True, separators=(",", ":")).encode()
                                     for t in tasks)).hexdigest()


def select_tasks(tasks, *, families=None, task_ids=None, limit=None, limit_groups=None):
    selected = [t for t in tasks if (not families or t.family in families) and (not task_ids or t.task_id in task_ids)]
    if task_ids and set(task_ids) - {t.task_id for t in tasks}:
        raise ValueError("selection contains unknown task IDs")
    if families and set(families) - {t.family for t in tasks}:
        raise ValueError("selection contains unknown families")
    if limit_groups is not None:
        groups = set(list(dict.fromkeys(t.group_id or t.task_id for t in selected))[:limit_groups])
        selected = [t for t in selected if (t.group_id or t.task_id) in groups]
    return selected[:limit] if limit is not None else selected


def package_versions():
    result = {"python": sys.version.split()[0]}
    for package in ("openai", "anthropic", "numpy", "scipy"):
        try:
            result[package] = version(package)
        except PackageNotFoundError:
            result[package] = None
    return result


def prepare(settings):
    unknown = set(settings) - CONDITION_KEYS
    if unknown:
        raise ValueError(f"unknown settings: {sorted(unknown)}")
    c = {**DEFAULTS, **settings}
    if not c.get("provider") or not c.get("out"):
        raise ValueError("provider and out are required")
    if c["time_limit"] is not None and c["context_limit"] is not None:
        raise ValueError("choose time_limit OR context_limit")
    if c["time_limit"] is None and c["context_limit"] is None:
        c["time_limit"] = 120
    if c.get("limit") is not None and c.get("limit_groups") is not None:
        raise ValueError("choose limit OR limit_groups")
    integers = {"context_limit", "model_context_window", "max_episode_tokens", "max_tokens",
                "max_workers", "limit", "limit_groups", "max_total_tokens", "thinking_budget", "max_turns"}
    for key in integers | {"time_limit", "python_timeout", "request_timeout", "retry_backoff", "max_usd", "requests_per_minute"}:
        value = c.get(key)
        positive(value, key)
        if value is not None and key in integers and (isinstance(value, bool) or not isinstance(value, int)):
            raise ValueError(f"{key} must be an integer")
    if not isinstance(c["seed"], int) or isinstance(c["seed"], bool):
        raise ValueError("seed must be an integer")
    if not isinstance(c["retries"], int) or isinstance(c["retries"], bool) or c["retries"] < 0:
        raise ValueError("retries must be a nonnegative integer")
    if c["temperature"] is not None and (not isinstance(c["temperature"], (int, float)) or not math.isfinite(c["temperature"])):
        raise ValueError("temperature must be finite")
    if c["provider"] not in {"baseline", "openai", "anthropic"}:
        raise ValueError("provider must be openai, anthropic or baseline")
    if c["provider"] != "baseline" and not c.get("model"):
        raise ValueError("an explicit model is required")
    if not isinstance(c["skills"], list) or any(not isinstance(p, str) for p in c["skills"]):
        raise ValueError("skills must be an ordered list of paths")
    if not isinstance(c["instructions"], str):
        raise ValueError("instructions must be a string")
    if c["prompt_variant"] not in PROMPTS:
        raise ValueError("invalid prompt_variant")
    if c["token_counter"] not in {"estimate", "provider"} or (c["token_counter"] == "provider" and c["provider"] != "anthropic"):
        raise ValueError("provider token counting is available only for Anthropic")
    if c["system_role"] not in {"developer", "system"} or (c["provider"] != "openai" and c["system_role"] != "developer"):
        raise ValueError("system_role applies to the openai provider only (developer or system)")
    if c["provider"] != "openai" and c["reasoning_effort"] is not None:
        raise ValueError("reasoning_effort is OpenAI-only")
    if c["provider"] != "anthropic" and any(c[k] is not None for k in ("thinking", "thinking_budget", "effort")):
        raise ValueError("thinking/thinking_budget/effort are Anthropic-only")
    if c["thinking"] not in {None, "enabled", "adaptive"}:
        raise ValueError("thinking must be enabled or adaptive")
    if c["thinking"] == "enabled" and not (c["thinking_budget"] is not None and 1024 <= c["thinking_budget"] < c["max_tokens"]):
        raise ValueError("manual thinking needs 1024 <= thinking_budget < max_tokens")
    if c["thinking"] != "enabled" and c["thinking_budget"] is not None:
        raise ValueError("thinking_budget requires enabled thinking")
    if c["effort"] is not None and c["thinking"] != "adaptive":
        raise ValueError("effort requires adaptive thinking")
    if c["thinking"] and c["temperature"] is not None:
        raise ValueError("omit temperature with Anthropic thinking")
    prices = c["prices"]
    if prices is not None:
        if not isinstance(prices, dict) or not {"input", "output"} <= set(prices) or set(prices) - {"input", "output", "cached_input", "cache_write"}:
            raise ValueError("prices needs input/output USD per million tokens; optional cached_input/cache_write")
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0 for v in prices.values()):
            raise ValueError("prices must be finite and nonnegative")
    if c["max_usd"] is not None and not prices and c["provider"] != "baseline":
        raise ValueError("max_usd requires explicit token prices")
    for key in ("families", "task_ids"):
        if isinstance(c.get(key), str):
            c[key] = c[key].split(",")
    tasks = select_tasks(load_tasks(c["tasks"]), families=c.get("families"), task_ids=c.get("task_ids"),
                         limit=c.get("limit"), limit_groups=c.get("limit_groups"))
    if not tasks:
        raise ValueError("no tasks selected")
    for task in tasks:
        effective_framing(task, c.get("framing"))
    skills = load_skills(c["skills"])
    instructions = c["instructions"]
    if c.get("instructions_file"):
        instructions = Path(c["instructions_file"]).read_text(encoding="utf-8") + "\n" + instructions
    if c["provider"] == "baseline":
        from .baselines import POLICIES, RULE_POLICIES
        if c["policy"] not in POLICIES + RULE_POLICIES:
            raise ValueError("unknown baseline policy")
        if c.get("framing") or instructions or skills:
            raise ValueError("baseline mode does not accept framing, instructions or skills")
    manifest = {"version": 2, "settings": c, "instructions": instructions, "skills": skills,
                "selected_task_ids": [t.task_id for t in tasks], "dataset_sha256": fingerprint(tasks),
                "source_sha256": hashlib.sha256(b"".join(p.read_bytes() for p in sorted(Path(__file__).parent.rglob("*.py")))).hexdigest(),
                "versions": package_versions()}
    # Dispatch settings change speed, not results, so they are left out of the run identity: a run
    # can be resumed with more workers or a different request rate.
    identity = {**manifest, "settings": {k: v for k, v in c.items() if k not in DISPATCH_KEYS}}
    run_id = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]
    c["agent"] = c.get("agent") or f"{c['provider']}/{c.get('model') or c['policy']}/{run_id}"
    manifest["agent"] = c["agent"]
    manifest["run_id"] = run_id
    return tasks, c, manifest


DISPATCH_KEYS = {"max_workers", "requests_per_minute"}


def _without_dispatch(manifest):
    settings = {k: v for k, v in manifest.get("settings", {}).items() if k not in DISPATCH_KEYS}
    return {**manifest, "settings": settings}


def _drop_torn_last_line(stream, path):
    """A hard kill can leave a partial final record. Its episode was never completed, so drop the
    fragment (its task is rerun) instead of refusing to resume."""
    stream.seek(0)
    data = stream.read()
    if not data or data.endswith("\n"):
        return
    head, _, last = data.rpartition("\n")
    try:
        json.loads(last)
    except json.JSONDecodeError:
        stream.truncate(len(head) + 1 if head else 0)
        print(f"{path}: dropped a partial final record; its task will be rerun", file=sys.stderr)


def existing_charges(output):
    if not Path(output).exists():
        return 0, 0.0
    records = list(read_logs(output))
    return sum(r.get("resource_tokens", 0) for r in records), sum(r.get("estimated_cost_usd", 0) for r in records)


def run_batch(tasks, output, config, execute, *, resume=False, max_workers=1, on_existing=None):
    """Single durable writer, bounded concurrent episodes, immutable manifest, no overwritten attempts."""
    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    manifest = out.with_suffix(out.suffix + ".manifest.json")
    with out.open("a+") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(f"another process is writing {out}") from exc
        stream.seek(0)
        nonempty = bool(stream.read(1))
        if nonempty and not resume:
            raise ValueError("output already contains runs; use --resume or a new --out")
        if manifest.exists():
            if _without_dispatch(json.loads(manifest.read_text())) != _without_dispatch(config):
                raise ValueError("run configuration or selected dataset changed; use a new --out")
        elif nonempty:
            raise ValueError("existing logs have no manifest; use a new --out")
        else:
            manifest.write_text(json.dumps(config, indent=2, allow_nan=False) + "\n")
        _drop_torn_last_line(stream, out)
        existing = list(read_logs(out))
        seen = {r["task_id"] for r in existing}
        if len(seen) != len(existing) or seen - {t.task_id for t in tasks}:
            raise ValueError("duplicate or unexpected task IDs in existing output")
        if on_existing:
            on_existing(existing)
        stream.seek(0, os.SEEK_END)
        if stream.tell():
            stream.seek(stream.tell() - 1)
            if stream.read(1) != "\n":
                stream.write("\n")
        pending_tasks = iter(t for t in tasks if t.task_id not in seen)
        stopped, count = False, 0
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = {}
            def submit():
                task = next(pending_tasks, None)
                if task is not None:
                    futures[pool.submit(execute, task)] = task
            for _ in range(max_workers):
                submit()
            while futures:
                done, _ = wait(futures, return_when=FIRST_COMPLETED)
                for future in done:
                    task = futures.pop(future)
                    log = future.result()
                    stream.write(json.dumps(log, allow_nan=False) + "\n")
                    stream.flush()
                    os.fsync(stream.fileno())
                    count += 1
                    print(f"{task.task_id}: {log.get('status', 'completed')}", file=sys.stderr)
                    if log.get("status") in {"api_error", "cost_budget", "total_token_budget"}:
                        stopped = True
                if not stopped:
                    for _ in done:
                        submit()
        return count


def execute_condition(settings, *, resume=False, dry_run=False, ledger=None, rate_limiter=None, prepared=None):
    tasks, c, manifest = prepared or prepare(settings)
    if dry_run:
        print(json.dumps(manifest, indent=2))
        print(system_prompt(c["prompt_variant"], manifest["instructions"], c["time_limit"], c["context_limit"],
                            skills=manifest["skills"], max_episode_tokens=c["max_episode_tokens"], max_tokens=c["max_tokens"],
                            max_turns=c["max_turns"]))
        print(render_prompt(tasks[0], effective_framing(tasks[0], c.get("framing"))))
        return 0
    own_ledger = ledger is None
    if own_ledger:
        ledger = Ledger(max_tokens=c["max_total_tokens"], max_usd=c["max_usd"])
    def restore(records):
        if own_ledger:
            ledger.tokens = sum(r.get("resource_tokens", 0) for r in records)
            ledger.usd = sum(r.get("estimated_cost_usd", 0) for r in records)
    if c["provider"] == "baseline":
        from .baselines import run_policy
        def execute(task):
            from .agent import _RENDER_LOCK
            # Reference-policy episodes are short and share the legacy renderer too.
            with _RENDER_LOCK:
                log = run_policy(task, c["policy"], seed=c["seed"])
            log.update(agent=c["agent"], model=c["policy"], status="completed", completed=True, seed=c["seed"],
                       run_id=manifest["run_id"])
            return log
    else:
        from .providers import AnthropicBackend, OpenAIBackend, RateLimiter
        limiter = rate_limiter or RateLimiter(c["requests_per_minute"])
        options = {"max_tokens": c["max_tokens"], "temperature": c["temperature"], "timeout": c["request_timeout"], "rate_limiter": limiter}
        if c["provider"] == "openai":
            backend = OpenAIBackend(c["model"], reasoning_effort=c["reasoning_effort"], system_role=c["system_role"], **options)
        else:
            backend = AnthropicBackend(c["model"], thinking=c["thinking"], thinking_budget=c["thinking_budget"], effort=c["effort"], **options)
        def execute(task):
            keys = ("prompt_variant", "seed", "time_limit", "context_limit", "model_context_window",
                    "max_episode_tokens", "max_tokens", "max_turns", "request_timeout", "python_timeout", "token_counter", "retries", "retry_backoff")
            log = run_episode(task, backend, agent=c["agent"], model=c["model"], framing=c.get("framing"),
                              instructions=manifest["instructions"], skills=manifest["skills"],
                              ledger=ledger, prices=c["prices"], run_id=manifest["run_id"], **{k: c[k] for k in keys})
            log["versions"] = manifest["versions"]
            log["model_settings"] = {k: c[k] for k in ("reasoning_effort", "thinking", "thinking_budget", "effort", "temperature", "max_tokens")}
            return log
    count = run_batch(tasks, c["out"], manifest, execute, resume=resume, max_workers=c["max_workers"], on_existing=restore)
    print(f"Wrote {count} episodes to {c['out']}")
    return count


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--experiment", type=Path, help="JSON matrix configuration; use alone with --resume/--dry-run")
    ap.add_argument("--provider", choices=("openai", "anthropic", "baseline"))
    for key in ("tasks", "model", "policy", "agent", "out", "families", "task_ids", "instructions", "instructions_file"):
        ap.add_argument("--" + key.replace("_", "-"))
    ap.add_argument("--skill", action="append", dest="skills", help="explicit skill text; repeat in desired order")
    ap.add_argument("--framing", choices=FRAMINGS + ISO_FRAMINGS)
    ap.add_argument("--prompt-variant", choices=PROMPTS)
    budget = ap.add_mutually_exclusive_group()
    budget.add_argument("--time-limit", type=float, help="episode seconds; default 120 when no context limit is set")
    budget.add_argument("--context-limit", type=int, help="context tokens including output reserve; no episode time cap (--max-turns still applies)")
    limits = ap.add_mutually_exclusive_group()
    limits.add_argument("--limit", type=int)
    limits.add_argument("--limit-groups", type=int)
    for key in ("max_tokens", "model_context_window", "max_episode_tokens", "max_total_tokens", "max_workers", "thinking_budget", "seed", "retries", "max_turns"):
        ap.add_argument("--" + key.replace("_", "-"), type=int)
    for key in ("temperature", "python_timeout", "request_timeout", "retry_backoff", "requests_per_minute", "max_usd"):
        ap.add_argument("--" + key.replace("_", "-"), type=float)
    ap.add_argument("--prices", type=json.loads, help='USD per million tokens, e.g. {"input":1,"output":4}')
    ap.add_argument("--token-counter", choices=("estimate", "provider"))
    ap.add_argument("--system-role", choices=("developer", "system"),
                    help="role for the instructions with --provider openai; use system for vLLM and other open-model servers")
    ap.add_argument("--reasoning-effort", choices=("none", "minimal", "low", "medium", "high", "xhigh", "max"))
    ap.add_argument("--thinking", choices=("enabled", "adaptive"))
    ap.add_argument("--effort", help="Anthropic adaptive effort, subject to model support")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    settings = {k: v for k, v in vars(args).items() if v is not None and k not in {"experiment", "resume", "dry_run"}}
    try:
        if args.experiment:
            if settings:
                raise ValueError("--experiment cannot be combined with single-condition settings")
            from .experiment import run_experiment
            run_experiment(args.experiment, resume=args.resume, dry_run=args.dry_run)
        else:
            if not settings.get("provider") or not settings.get("out"):
                raise ValueError("--provider and --out are required")
            execute_condition(settings, resume=args.resume, dry_run=args.dry_run)
            if not args.dry_run:
                statuses = {r.get("status") for r in read_logs(settings["out"])}
                if statuses & {"api_error", "cost_budget", "total_token_budget"}:
                    raise SystemExit(1)
    except (ValueError, OSError, ImportError) as exc:
        ap.error(str(exc))


if __name__ == "__main__":
    main()
