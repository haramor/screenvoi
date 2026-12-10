"""Offline evaluation of JSONL run logs: python -m voi_bench.evaluate --help."""
from __future__ import annotations

import argparse
import json
import math
import itertools
from collections import Counter, defaultdict
from pathlib import Path

from . import metrics as M
from .schema import load_tasks


def json_safe(value):
    """Strict JSON (null for undefined metrics), including tuple-keyed analyses."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {(" | ".join(map(str, k)) if isinstance(k, tuple) else str(k)): json_safe(v)
                for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(x) for x in value]
    return value


def read_logs(path):
    with Path(path).open() as f:
        for line_number, line in enumerate(f, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path}:{line_number}: invalid JSON") from exc


def evaluate(tasks, logs, *, n_boot=2000, seed=0, expected_task_ids=None, allow_unmatched=False,
             expected_agents=None):
    if n_boot < 1:
        raise ValueError("n_boot must be positive")
    by_id = {t.task_id: t for t in tasks}
    records, seen = [], set()
    expected = set(expected_task_ids) if expected_task_ids is not None else set(by_id)
    if expected - set(by_id):
        raise ValueError("expected roster contains unknown tasks")
    run_ids = defaultdict(set)
    conditions = {}
    for log in logs:
        tid = log["task_id"]
        if tid not in by_id:
            raise ValueError(f"unknown task_id: {tid}")
        if not isinstance(log.get("agent"), str) or not log["agent"]:
            raise ValueError("every run needs a nonempty agent label")
        if expected_agents is not None and log["agent"] not in expected_agents:
            raise ValueError("run agent does not match expected conditions")
        key = (log.get("agent"), tid)
        if key in seen:
            raise ValueError(f"duplicate run: {key}; use separate agent names for replicates")
        seen.add(key)
        if tid not in expected:
            raise ValueError(f"task outside expected roster: {tid}")
        if log.get("run_id"):
            run_ids[log.get("agent")].add(log["run_id"])
        record = M.score_log(by_id[tid], log)
        record["status"] = log.get("status", "completed" if record["completed"] else "incomplete")
        record["usage"] = log.get("usage", {})
        record["framing_override"] = log.get("framing_override", False)
        record["run_id"] = log.get("run_id")
        record["token_usage"] = log.get("token_usage", {})
        record["estimated_cost_usd"] = log.get("estimated_cost_usd", 0)
        record["error_category"] = log.get("error_category")
        record["error_counts"] = dict(Counter(e.get("category", "unknown") for e in log.get("errors", [])))
        record["request_attempts"] = len(log.get("attempts", []))
        python_calls = log.get("python_calls")
        record["python"] = None if python_calls is None else {
            "calls": len(python_calls),
            "errors": sum(c["error"] for c in python_calls),
            "state_resets": sum(c["state_reset"] for c in python_calls),
            "elapsed_seconds": sum(c["elapsed_seconds"] for c in python_calls),
            "execution_seconds": sum(c["execution_seconds"] or 0 for c in python_calls),
            "cpu_seconds": sum(c["cpu_seconds"] or 0 for c in python_calls),
            "timed_calls": sum(c["execution_seconds"] is not None for c in python_calls),
            "error_types": dict(Counter(c["error_type"] for c in python_calls if c["error"]))}
        conditions.setdefault(log["agent"], {"run_id": log.get("run_id"), "model": log.get("model"),
            "prompt_variant": log.get("prompt_variant"), "model_settings": log.get("model_settings"),
            "skills": [{k: s[k] for k in ("name", "path", "sha256")} for s in log.get("skills", [])],
            "time_limit": log.get("time_limit"), "context_limit": log.get("context_limit"),
            "prices": log.get("prices"), "versions": log.get("versions"),
            "python_mode": log.get("python_mode", "stateless" if log.get("python_enabled") else None),
            "python_libraries": log.get("python_libraries")})
        # Unset group IDs should be independent bootstrap units.
        record["group_id"] = record["group_id"] or tid
        records.append(record)
    if any(len(ids) > 1 for ids in run_ids.values()):
        raise ValueError("an agent label mixes run configurations")
    agents = defaultdict(dict)
    for agent in expected_agents or []:
        agents[agent] = {}
    for r in records:
        agents[r["agent"]][r["task_id"]] = r
    coverage = {str(a): {"expected": len(expected), "attempted": len(rs),
                         "missing_task_ids": sorted(expected - set(rs)),
                         "incomplete": sum(not r["completed"] for r in rs.values())}
                for a, rs in agents.items()}
    same_coverage = len({frozenset(rs) for rs in agents.values()}) <= 1
    complete_coverage = all(set(rs) == expected for rs in agents.values())
    if not allow_unmatched and (not same_coverage or (expected_task_ids is not None and not complete_coverage)):
        raise ValueError("unmatched or incomplete task coverage; provide complete runs or explicitly allow unmatched coverage")
    grouped = defaultdict(list)
    for r in records:
        grouped[(r["agent"], r["family"], r["framing"])].append(r)
    summary = M.summarize(records, by=("agent", "family", "framing"))
    for row in summary:
        rs = grouped[(row["agent"], row["family"], row["framing"])]
        row["norm_regret_ci95"] = M.cluster_bootstrap(rs, M.norm_regret, n_boot=n_boot, seed=seed)
    overall = M.summarize(records, by=("agent",))
    for row in overall:
        rs = [r for r in records if r["agent"] == row["agent"]]
        row["norm_regret_ci95"] = M.cluster_bootstrap(rs, M.norm_regret, n_boot=n_boot, seed=seed)
        row["tasks_missing"] = len(expected) - len({r["task_id"] for r in rs})
        row["estimated_cost_usd"] = sum(r["estimated_cost_usd"] for r in rs)
        row["status_counts"] = dict(Counter(r["status"] for r in rs))
        row["request_attempts"] = sum(r["request_attempts"] for r in rs)
        row["normalized_token_usage"] = dict(sum((Counter(r["token_usage"]) for r in rs), Counter()))
        row["error_counts"] = dict(sum((Counter(r["error_counts"]) for r in rs), Counter()))
        instrumented = [r["python"] for r in rs if r["python"] is not None]
        row["python"] = {key: sum(r[key] for r in instrumented) for key in (
            "calls", "errors", "state_resets", "elapsed_seconds", "execution_seconds", "cpu_seconds", "timed_calls")}
        row["python"]["instrumented_episodes"] = len(instrumented)
        row["python"]["error_types"] = dict(sum((Counter(r["error_types"]) for r in instrumented), Counter()))
        usage = defaultdict(float)
        for r in rs:
            for key, value in r["usage"].items():
                if isinstance(value, (int, float)):
                    usage[key] += value
        row["usage"] = dict(usage)
    # Some legacy analyses group only by agent; partition framings to prevent overwrites.
    analyses = []
    partitions = defaultdict(list)
    for r in records:
        partitions[(r["agent"], r["framing"])].append(r)
    for (agent, framing), rs in partitions.items():
        # Invariance consistency is meaningful only for complete transformation sets.
        expected_groups = defaultdict(set)
        for t in tasks:
            if t.family == "invariance":
                expected_groups[t.group_id].add(t.task_id)
        observed = defaultdict(set)
        for r in rs:
            if r["family"] == "invariance":
                observed[r["group_id"]].add(r["task_id"])
        complete = {g for g, ids in observed.items() if ids == expected_groups.get(g)}
        inv = [r for r in rs if r["group_id"] in complete and r["first_measure_candidate"]]
        # Include failures/stops as inconsistent, rather than silently omitting them.
        consistent = 0
        for g in complete:
            members = [r for r in inv if r["group_id"] == g]
            if len(members) == len(expected_groups[g]):
                consistent += M.invariance_consistency(members, by_id).get(agent, 0)
        analyses.append({"agent": agent, "framing": framing,
                         "flip_pairs": M.flip_pair_outcomes(rs),
                         "stop_pairs": M.pair_outcomes(rs, "stop_pair", ("measure", "stop")),
                         "shared_pairs": M.shared_pair_outcomes(rs),
                         "application_pairs": M.application_pair_outcomes(rs),
                         "sweep": M.sweep_curve(rs),
                         "accuracy_by_margin": M.accuracy_by_margin(rs),
                         "invariance": {"complete_groups": len(complete),
                                        "consistency": consistent / len(complete) if complete else None}})
    comparisons = []
    for a, b in itertools.combinations(sorted(agents), 2):
        common = sorted(set(agents[a]) & set(agents[b]))
        pairs = []
        for tid in common:
            x, y = agents[a][tid], agents[b][tid]
            pairs.append({"group_id": x["group_id"], "available_voi": x["available_voi"],
                          "delta": M.penalized_regret(x) - M.penalized_regret(y)})
        def difference(sample):
            denominator = sum(r["available_voi"] for r in sample)
            return sum(r["delta"] for r in sample) / denominator if denominator > 1e-12 else None
        comparisons.append({"agent_a": a, "agent_b": b, "n_matched_tasks": len(common),
                            "matched_task_ids": common, "coverage_matched": set(agents[a]) == set(agents[b]),
                            "norm_regret_a_minus_b": difference(pairs),
                            "ci95": M.cluster_bootstrap(pairs, difference, n_boot=n_boot, seed=seed) if pairs else [None, None]})
    return json_safe({"overall": overall, "summary": summary, "analyses": analyses,
                      "comparisons": comparisons, "coverage": coverage, "conditions": conditions, "coverage_matched": same_coverage,
                      "coverage_complete": complete_coverage, "expected_task_ids": sorted(expected),
                      "records": records, "bootstrap": {"n": n_boot, "seed": seed},
                      "scoring": {"version": 2, "utility_units": M.SCORE_UNITS,
                                  "co2_mg_per_mmol": M.CO2_MG_PER_MMOL,
                                  "native_values": "records[].native_utilities"}})


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("logs", nargs="+", help="JSONL run logs")
    ap.add_argument("--tasks", default="data/dev.jsonl.gz")
    ap.add_argument("--out", required=True, help="JSON report path")
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--roster", type=Path, help="JSON list of expected task IDs; otherwise use sibling run manifests")
    ap.add_argument("--allow-unmatched-coverage", action="store_true", help="explicitly permit partial/unmatched coverage; comparisons use only shared tasks")
    args = ap.parse_args()
    tasks = load_tasks(args.tasks)
    roster = json.loads(args.roster.read_text()) if args.roster else None
    manifest_rosters = []
    expected_agents = []
    for path in args.logs:
        p = Path(path)
        manifest = p.with_suffix(p.suffix + ".manifest.json")
        if manifest.exists():
            m = json.loads(manifest.read_text())
            if "selected_task_ids" in m:
                expected_agents.append(m["agent"])
                from .run import fingerprint
                selected = {t.task_id: t for t in tasks}
                ids = m["selected_task_ids"]
                if any(tid not in selected for tid in ids) or fingerprint([selected[tid] for tid in ids]) != m["dataset_sha256"]:
                    ap.error("task data does not match run manifest")
                manifest_rosters.append(set(ids))
    if manifest_rosters:
        if any(ids != manifest_rosters[0] for ids in manifest_rosters):
            if not args.allow_unmatched_coverage:
                ap.error("run manifests declare different task rosters")
        if roster is None:
            roster = sorted(set.union(*manifest_rosters))
    try:
        report = evaluate(tasks,
                          (log for p in args.logs for log in read_logs(p)),
                          n_boot=args.bootstrap, seed=args.seed, expected_task_ids=roster,
                          allow_unmatched=args.allow_unmatched_coverage,
                          expected_agents=expected_agents if len(expected_agents) == len(args.logs) else None)
    except ValueError as exc:  # e.g. incomplete coverage after a run stopped early
        ap.error(str(exc))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for row in report["overall"]:
        print(json.dumps(row))


if __name__ == "__main__":
    main()
