"""Run the VOI harness with an Inkling checkpoint on Tinker (base or fine-tuned), with or without a skill.

The episode loop is voi_bench.agent.run_episode, unchanged: same measure / choose / python tools and
schemas, same system prompt (zero_shot + skills block + limits), same skill injection
(resources.skills_text). Only the backend differs (voi_bench.backends.tinker_backend).

Inference budget comes from one JSON config (configs/distill/inference.json) shared by every arm.

Usage (from the repository root; needs the tinker packages and TINKER_API_KEY):
  python scripts/distill/run_eval.py --config configs/distill/inference.json \
      --tasks data/dev.jsonl.gz --task-ids-file ROSTER.txt [--skill skills/blind/<cond>/skill.md] \
      [--model-path tinker://.../sampler_weights/...] --out RUN/eval/<arm>/<set>.jsonl [--workers 16]
Resumable: rerunning the same command skips finished task ids (the manifest must match).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import common  # noqa: E402
from voi_bench.agent import run_episode  # noqa: E402
from voi_bench.resources import load_skills  # noqa: E402
from voi_bench.run import fingerprint  # noqa: E402
from voi_bench.schema import load_tasks  # noqa: E402

EPISODE_KEYS = ("prompt_variant", "seed", "time_limit", "max_tokens", "max_turns", "request_timeout",
                "python_timeout", "retries", "retry_backoff")


def select(tasks, ids=None, limit=None):
    if ids is not None:
        by = {t.task_id: t for t in tasks}
        missing = [i for i in ids if i not in by]
        if missing:
            raise SystemExit(f"{len(missing)} roster ids not in the task file, e.g. {missing[:3]}")
        tasks = [by[i] for i in ids]
    return tasks[:limit] if limit else tasks


def sampling_client(sc, cfg, model_path=None):
    fut = (sc.create_sampling_client(model_path=model_path) if model_path
           else sc.create_sampling_client(base_model=cfg["model"]))
    return fut.result() if hasattr(fut, "result") else fut


def make_backend(cfg, sampling_client, model_path):
    from voi_bench.backends.tinker_backend import TinkerBackend, TinkerSettings
    s = TinkerSettings(model=cfg["model"], model_path=model_path, effort=cfg["effort"],
                       temperature=cfg["temperature"], top_p=cfg["top_p"], seed=cfg["seed"],
                       context_window=cfg["context_window"])
    return TinkerBackend(s, sampling_client)


def episode(task, backend, cfg, skills, agent, run_id):
    log = run_episode(task, backend, agent=agent, model=cfg["model"], skills=skills,
                      model_context_window=cfg["context_window"], prices=cfg.get("prices_harness"),
                      run_id=run_id, **{k: cfg[k] for k in EPISODE_KEYS})
    log["tinker"] = {k: cfg[k] for k in ("model", "effort", "temperature", "top_p", "context_window")}
    log["tinker"]["model_path"] = backend.settings.model_path
    log["versions"] = common.versions()
    return log


def run_condition(tasks, out, cfg, *, skills, sampling_client, model_path, workers, manifest_extra=None,
                  on_log=None, resume=True):
    """Run tasks into out (jsonl) with a manifest; returns the list of logs written by this call."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    manifest = {"config": cfg, "skills": [{k: s[k] for k in ("name", "path", "sha256")} for s in skills],
                "model_path": model_path, "task_ids": [t.task_id for t in tasks],
                "dataset_sha256": fingerprint(tasks), "source_sha256": common.source_sha256(),
                "git": common.git_commit(), "versions": common.versions(), **(manifest_extra or {})}
    identity = {k: manifest[k] for k in ("config", "skills", "model_path", "task_ids", "dataset_sha256")}
    run_id = common.sha256_text(json.dumps(identity, sort_keys=True))[:16]
    manifest["run_id"] = run_id
    mpath = out.with_suffix(out.suffix + ".manifest.json")
    done = set()
    if out.exists() and out.stat().st_size:
        if not resume:
            raise SystemExit(f"{out} exists; use a new --out")
        old = common.load_json(mpath)
        if {k: old.get(k) for k in identity} != identity:
            raise SystemExit(f"{out}: configuration changed since the run started; use a new --out")
        with out.open() as f:
            for line in f:
                if line.strip():
                    done.add(json.loads(line)["task_id"])
    else:
        common.write_json(mpath, manifest)
    pending = [t for t in tasks if t.task_id not in done]
    backend = make_backend(cfg, sampling_client, model_path)
    agent = f"tinker/{cfg['model']}/{run_id}"
    lock = threading.Lock()
    written = []
    t0 = time.time()
    with out.open("a") as stream, ThreadPoolExecutor(max_workers=workers) as pool:
        it = iter(pending)
        futures = {}
        def submit():
            t = next(it, None)
            if t is not None:
                futures[pool.submit(episode, t, backend, cfg, skills, agent, run_id)] = t
        for _ in range(workers):
            submit()
        while futures:
            finished, _ = wait(futures, return_when=FIRST_COMPLETED)
            for fut in finished:
                task = futures.pop(fut)
                log = fut.result()
                with lock:
                    stream.write(json.dumps(log, allow_nan=False) + "\n")
                    stream.flush()
                    os.fsync(stream.fileno())
                written.append(log)
                if on_log:
                    on_log(task, log)
                print(f"{task.task_id}: {log['status']} turns={log['turns']} out_tok={log['token_usage']['output']} "
                      f"[{len(done) + len(written)}/{len(tasks)} {time.time() - t0:.0f}s]", file=sys.stderr, flush=True)
                submit()
    return written


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--task-ids-file", help="roster: one task id per line (order kept)")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--skill", action="append", default=[])
    ap.add_argument("--model-path", help="tinker:// sampler weights; default: the base model")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    cfg = common.load_json(a.config)
    ids = [x.strip() for x in Path(a.task_ids_file).read_text().split() if x.strip()] if a.task_ids_file else None
    tasks = select(load_tasks(a.tasks), ids, a.limit)
    skills = load_skills(a.skill)
    sc = common.service_client("eval")
    client = sampling_client(sc, cfg, a.model_path)
    extra = {"tasks_file": a.tasks, "tasks_file_sha256": common.sha256_file(a.tasks),
             "roster_file": a.task_ids_file, "roster_sha256": common.sha256_file(a.task_ids_file) if a.task_ids_file else None}
    logs = run_condition(tasks, a.out, cfg, skills=skills, sampling_client=client, model_path=a.model_path,
                         workers=a.workers, manifest_extra=extra)
    print(f"wrote {len(logs)} episodes to {a.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
