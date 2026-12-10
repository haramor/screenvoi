"""On-policy self-distillation of a skill into Inkling-Small on Tinker (pilot).

Student and teacher start from the same base checkpoint. The teacher is the frozen base model with the
skill in its system prompt (or, for the matched control, with NO skill: same data, steps and
hyperparameters). The student never sees the skill. Each step:
  1. snapshot the current student weights and roll out `batch` training tasks in the real harness
     (voi_bench.agent.run_episode: measure / choose / python tools; inference budget = inference config);
  2. rebuild each rollout's exact token sequence under the student's and the teacher's system prompts
     (scripts/distill/opd.py) and score the student's sampled tokens with the teacher (compute_logprobs);
  3. one importance_sampling update with per-token advantage -kl_coef * (logp_student - logp_teacher) on
     sampled assistant tokens only (prompt, tool results and other observations are masked out).
Every `val_every` steps the weights are saved for sampling and evaluated on the validation roster
WITHOUT a skill. Checkpoint selection uses validation results only (select_checkpoint.py).

Usage: python scripts/distill/train_opd.py --config configs/distill/opd_skill.json
Records in RUN/train/<name>/: config.json, metrics.jsonl, checkpoints.json, rollouts/, val/, spend.json.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import common  # noqa: E402
import opd  # noqa: E402
from run_eval import run_condition, sampling_client  # noqa: E402
from voi_bench import metrics as M  # noqa: E402
from voi_bench.agent import system_prompt  # noqa: E402
from voi_bench.backends.tinker_backend import episode_tokens, make_renderer  # noqa: E402
from voi_bench.resources import effective_framing, load_skills, tools_for  # noqa: E402
from voi_bench.schema import load_tasks  # noqa: E402


def nr(tasks_by_id, logs):
    recs = [M.score_log(tasks_by_id[g["task_id"]], g) for g in logs]
    den = sum(r["available_voi"] for r in recs)
    return (sum(M.penalized_regret(r) for r in recs) / den) if den > 1e-12 else float("nan")


def teacher_system(inf, skills):
    return system_prompt(inf["prompt_variant"], "", inf["time_limit"], None, skills=skills,
                         max_tokens=inf["max_tokens"], max_turns=inf["max_turns"])


def main():
    import tinker
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    a = ap.parse_args()
    cfg = common.load_json(a.config)
    inf = common.load_json(cfg["inference_config"])
    rates = cfg["rates_usd_per_mtok"]
    out = Path(cfg["run_dir"]) / cfg["name"]
    if (out / "metrics.jsonl").exists():
        raise SystemExit(f"{out} already has a training run; use a new name")
    out.mkdir(parents=True, exist_ok=True)
    teacher_skills = load_skills(cfg["teacher_skills"])
    student_system = teacher_system(inf, [])
    t_system = teacher_system(inf, teacher_skills)
    record = {"config": cfg, "inference": inf, "teacher_skills": [{k: s[k] for k in ("name", "path", "sha256")} for s in teacher_skills],
              "train_tasks_sha256": common.sha256_file(cfg["train_tasks"]),
              "val_tasks_sha256": common.sha256_file(cfg["val_tasks"]), "git": common.git_commit(),
              "source_sha256": common.source_sha256(), "versions": common.versions(), "started": time.strftime("%F %T")}
    common.write_json(out / "config.json", record)

    train = load_tasks(cfg["train_tasks"])
    val = load_tasks(cfg["val_tasks"])[:cfg.get("val_limit")]
    by_id = {t.task_id: t for t in train + val}
    rng = random.Random(cfg["seed"])
    order = []
    sc = common.service_client(f"train-{cfg['name']}")
    tc = sc.create_lora_training_client(base_model=inf["model"], rank=cfg["lora_rank"], seed=cfg["seed"],
                                        user_metadata={"run": cfg["name"]})
    tc = tc.result() if hasattr(tc, "result") else tc
    teacher = sampling_client(sc, inf)  # frozen base checkpoint
    renderer = make_renderer(inf["effort"])
    spend = {"rollout_prefill": 0, "rollout_sample": 0, "teacher_prefill": 0, "train": 0, "val_prefill": 0, "val_sample": 0}
    checkpoints = []

    def usd():
        return (rates["prefill"] * (spend["rollout_prefill"] + spend["teacher_prefill"] + spend["val_prefill"]) +
                rates["sample"] * (spend["rollout_sample"] + spend["val_sample"]) + rates["train"] * spend["train"]) / 1e6

    def validate(step, path):
        client = sampling_client(sc, inf, path)
        logs = run_condition(val, out / "val" / f"step{step:03d}.jsonl", inf, skills=[], sampling_client=client,
                             model_path=path, workers=cfg["workers"], manifest_extra={"role": "validation", "step": step})
        spend["val_prefill"] += sum(g["token_usage"]["input"] for g in logs)
        spend["val_sample"] += sum(g["token_usage"]["output"] for g in logs)
        v = {"step": step, "path": path, "val_nr": nr(by_id, logs),
             "val_completed": sum(g["completed"] for g in logs) / len(logs), "val_n": len(logs)}
        checkpoints.append(v)
        common.write_json(out / "checkpoints.json", checkpoints)
        common.append_status(cfg["run_dir"] + "/..", f"[{cfg['name']}] step {step} val NR {v['val_nr']:.3f} "
                             f"completed {v['val_completed']:.3f} ckpt {path}")
        return v

    # rollout_seed_from_seed: training rollouts sample with the run's seed (validation keeps the inference seed, so every
    # run is validated identically); with seed 0 this is the same as before.
    roll_inf = dict(inf, seed=cfg["seed"]) if cfg.get("rollout_seed_from_seed") else inf
    rest = sc.create_rest_client() if cfg.get("keep_best_only") else None

    def prune(cks):
        """Free-storage mode: keep only the checkpoint the selection rule would pick so far (lowest validation NR,
        ties -> earlier step) and delete the superseded one. Validation results of deleted checkpoints stay recorded."""
        live = [c for c in cks if not c.get("deleted")]
        best = min(live, key=lambda c: (c["val_nr"], c["step"]))
        for c in live:
            if c is not best:
                rest.delete_checkpoint_from_tinker_path(c["path"]).result()
                c["deleted"] = time.strftime("%F %T")
        common.write_json(out / "checkpoints.json", cks)

    for step in range(cfg["steps"]):
        t0 = time.time()
        if len(order) < cfg["batch"]:
            fresh = list(train)
            rng.shuffle(fresh)
            order.extend(fresh)
        batch, order = order[:cfg["batch"]], order[cfg["batch"]:]
        student = tc.save_weights_and_get_sampling_client()
        student = student.result() if hasattr(student, "result") else student
        logs = run_condition(batch, out / "rollouts" / f"step{step:03d}.jsonl", roll_inf, skills=[], sampling_client=student,
                             model_path=f"{cfg['name']}:student-step{step}", workers=cfg["workers"],
                             manifest_extra={"role": "training rollouts", "step": step})
        spend["rollout_prefill"] += sum(g["token_usage"]["input"] for g in logs)
        spend["rollout_sample"] += sum(g["token_usage"]["output"] for g in logs)
        examples = []
        for g in logs:
            if g["system_prompt"] != student_system:
                raise AssertionError("rollout system prompt differs from the reconstructed student prompt")
            if not any(m["role"] == "assistant" for m in g["transcript"]):
                continue
            task = by_id[g["task_id"]]
            tools = tools_for(task, effective_framing(task, g.get("requested_framing")))
            s_ep = episode_tokens(renderer, student_system, tools, g["transcript"], include_trailing=False)
            t_ep = episode_tokens(renderer, t_system, tools, g["transcript"], include_trailing=False)
            examples.append(opd.build_example(s_ep, t_ep, g["transcript"]))
        futures = [teacher.compute_logprobs(tinker.ModelInput.from_ints(ex.teacher_tokens)) for ex in examples]
        data, kls, n_tok = [], [], 0
        for ex, fut in zip(examples, futures):
            tlp = fut.result()
            spend["teacher_prefill"] += len(ex.teacher_tokens)
            adv, kl = opd.advantages(ex, tlp, cfg["kl_coef"])
            kls.extend(kl)
            d = opd.datum_lists(ex, adv)
            n_tok += len(d["input"])
            data.append(tinker.Datum(model_input=tinker.ModelInput.from_ints(d["input"]),
                                     loss_fn_inputs={"target_tokens": d["target_tokens"], "logprobs": d["logprobs"],
                                                     "advantages": d["advantages"]}))
        spend["train"] += n_tok
        fb = tc.forward_backward(data, "importance_sampling").result()
        tc.optim_step(tinker.AdamParams(learning_rate=cfg["learning_rate"], beta1=0.9, beta2=0.95, eps=1e-8)).result()
        row = {"step": step, "episodes": len(logs), "examples": len(examples), "train_tokens": n_tok,
               "sampled_tokens": len(kls), "reverse_kl_mean": sum(kls) / max(1, len(kls)),
               "rollout_nr": nr(by_id, logs), "rollout_completed": sum(g["completed"] for g in logs) / len(logs),
               "rollout_out_tok_mean": sum(g["token_usage"]["output"] for g in logs) / len(logs),
               "loss_metrics": {k: float(v) for k, v in (getattr(fb, "metrics", None) or {}).items()},
               "spend_usd": usd(), "seconds": time.time() - t0}
        with open(out / "metrics.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps(row), file=sys.stderr, flush=True)
        common.write_json(out / "spend.json", {**spend, "usd": usd(), "rates": rates})
        if (step + 1) % cfg["val_every"] == 0 or step + 1 == cfg["steps"]:
            path = tc.save_weights_for_sampler(name=f"{cfg['name']}-step{step + 1:03d}").result().path
            validate(step + 1, path)
            if cfg.get("keep_best_only"):
                prune(checkpoints)
            common.write_json(out / "spend.json", {**spend, "usd": usd(), "rates": rates})
        if usd() > cfg["max_usd"]:
            common.append_status(cfg["run_dir"] + "/..", f"[{cfg['name']}] STOPPED at spend guard ${usd():.2f}")
            break
    record["finished"] = time.strftime("%F %T")
    record["spend_usd"] = usd()
    common.write_json(out / "config.json", record)


if __name__ == "__main__":
    main()
