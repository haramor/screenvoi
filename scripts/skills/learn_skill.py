"""Learned-from-experience skills.

A writer model (Claude Sonnet 5.5 via OpenRouter) revises a skill over several rounds. In the `feedback` arm it sees
the evaluated agent's (Claude Haiku 5.5) scored episodes on a fixed feedback set (dev + hard_dev tasks only); in the
`nofeedback` control arm it is only asked to improve the skill.

Every step writes its result to disk and is skipped when its output exists, so any command can be rerun after a kill.
Every skill is skills/blind/learned_<arm>_r<k>/skill.md (the harness shows the file name to the agent, so all
conditions use the same name); runs go to logs/runs/llm/skills_blind/claude-haiku-5.5/learned_<arm>_r<k>/.
The learned skill of an arm is its LAST round (fixed before any evaluation); all rounds are reported as a curve.
Agent runs and writer calls go through OpenRouter (OPENROUTER_API_KEY). Run from the repository root:
  python scripts/skills/learn_skill.py feedback-set          # build data/skill_feedback.jsonl.gz, check disjointness
  python scripts/skills/learn_skill.py all --rounds 3        # writer calls, feedback-set runs, evals
  python scripts/skills/learn_skill.py write --arm feedback --round 2   # one writer step
  python scripts/skills/learn_skill.py stats <run.jsonl> [--tasks ...]  # what the writer would see
  python scripts/skills/learn_skill.py table                 # regret per round per arm on the eval sets
  python scripts/skills/learn_skill.py spend                 # USD used (run logs + writer calls)
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import random
import re
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
R = REPO / "logs"
CODE = REPO
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(REPO / "analysis"))
from voi_bench import metrics as M  # noqa: E402
from voi_bench import oracle as O  # noqa: E402
from voi_bench.schema import load_tasks  # noqa: E402
from common_units import to_mmol  # noqa: E402  (tables score in mmol/g; the writer's feedback text is unchanged)

AGENT_MODEL, AGENT_PRICES = "anthropic/claude-haiku-5.5", (0.1, 0.5)
WRITER_MODEL = "anthropic/claude-sonnet-5.5"
BLIND = REPO / "skills/blind"  # every skill is <dir>/skill.md so the agent sees the same file name in all conditions
START = BLIND / "model_claude-sonnet-5.5/skill.md"
FEEDBACK_SET = REPO / "data/skill_feedback.jsonl.gz"
RUNS = R / "runs/llm/skills_blind/claude-haiku-5.5"  # learned_* runs and the blinded baselines
NONE = R / "runs/llm/skills/claude-haiku-5.5/none"
HEADINGS = ["Is a measurement worth it?", "Which material to measure", "Weighing disagreeing predictions",
            "Linked errors", "Several or noisy measurements"]
TITLE = "# Advice for deciding what to measure"
SEED = 20261207
N_WORST, PER_FAMILY_WORST = 12, 2
FEEDBACK_MAX_USD = 0.6  # per feedback-set run (expected ~$0.15-0.25)
EVAL_MAX_USD = 1.5  # per eval set (expected ~$0.45)
EVAL_SETS = {"eval_test300": CODE / "data/eval_test300.jsonl.gz", "eval_hard200": CODE / "data/eval_hard200.jsonl.gz"}
HELD_OUT = ["eval_test300", "eval_hard200", "hard_test", "test"]
TOL = 1e-9


def word_cap():
    """Longest existing skill in skills/ (excluding expert_procedure), in words."""
    return max(len(p.read_text().split()) for p in (REPO / "skills").glob("*.md") if p.stem != "expert_procedure")


# ----------------------------------------------------------------------------- feedback set

def read_raw(path):
    with gzip.open(path, "rt") as f:
        return [line for line in f if line.strip()]


def task_signature(t):
    return json.dumps([[c.support, c.probs, c.obs] for c in t.candidates] + [t.budget, t.joint], sort_keys=True,
                      default=str)


def cmd_feedback_set(args):
    """~3 tasks per dev family (whole groups) + 25 hard_plan + 25 hard_shared from hard_dev, fixed seed."""
    rng = random.Random(SEED)
    chosen_lines = []
    for src, per_family_min, per_family_groups in (("dev", 3, None), ("hard_dev", None, 25)):
        lines = read_raw(CODE / f"data/{src}.jsonl.gz")
        tasks = load_tasks(CODE / f"data/{src}.jsonl.gz")
        assert [t.task_id for t in tasks] == [json.loads(x)["task_id"] for x in lines]
        groups = defaultdict(lambda: defaultdict(list))  # family -> group -> line indices
        for i, t in enumerate(tasks):
            groups[t.family][t.group_id or t.task_id].append(i)
        for fam in sorted(groups):
            gids = sorted(groups[fam])
            rng.shuffle(gids)
            picked, n_groups = [], 0
            for g in gids:
                if per_family_min is not None and len(picked) >= per_family_min:
                    break
                if per_family_groups is not None and n_groups >= per_family_groups:
                    break
                picked += groups[fam][g]
                n_groups += 1
            chosen_lines += [lines[i] for i in sorted(picked)]
    ids = [json.loads(x)["task_id"] for x in chosen_lines]
    assert len(ids) == len(set(ids))
    # disjointness from every held-out set: task ids, group ids and task content
    fb = {t.task_id: t for t in load_tasks_lines(chosen_lines)}
    report = {}
    for name in HELD_OUT:
        ho = load_tasks(CODE / f"data/{name}.jsonl.gz")
        report[name] = {"n": len(ho), "shared_task_ids": len(set(fb) & {t.task_id for t in ho}),
                        "shared_group_ids": len({t.group_id for t in fb.values() if t.group_id} &
                                                {t.group_id for t in ho if t.group_id}),
                        "shared_content": len({task_signature(t) for t in fb.values()} &
                                              {task_signature(t) for t in ho})}
        assert report[name]["shared_task_ids"] == 0, (name, report[name])
    fams = Counter(t.family for t in fb.values())
    print(json.dumps({"n": len(fb), "families": dict(sorted(fams.items())), "disjointness": report}, indent=1))
    if FEEDBACK_SET.exists():
        old = [json.loads(x)["task_id"] for x in read_raw(FEEDBACK_SET)]
        assert old == ids, "existing feedback set differs from the seeded selection; not overwriting"
        print("feedback set already exists and matches:", FEEDBACK_SET)
        return
    with gzip.open(FEEDBACK_SET, "wt") as f:
        f.writelines(chosen_lines)
    (FEEDBACK_SET.parent / "skill_feedback.disjointness.json").write_text(
        json.dumps({"seed": SEED, "n": len(fb), "families": dict(sorted(fams.items())), "task_ids": ids,
                    "disjointness": report}, indent=1) + "\n")
    print("wrote", FEEDBACK_SET)


def load_tasks_lines(lines):
    import tempfile
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as f:
        f.writelines(lines)
    try:
        return load_tasks(f.name)
    finally:
        os.unlink(f.name)


# ----------------------------------------------------------------------------- runs

def skill_dir(arm, k):
    return BLIND / f"learned_{arm}_r{k}"


def skill_path(arm, k):
    return START if k == 0 else skill_dir(arm, k) / "skill.md"


def run_name(arm, k):
    return "learned_start_r0" if k == 0 else f"learned_{arm}_r{k}"


def run_feedback(arm, k):
    """Haiku with skill_k on the feedback set, through the same script and settings as the grid."""
    name = run_name(arm, k)
    out = RUNS / name / "skill_feedback.jsonl"
    report = RUNS / name / "skill_feedback.report.json"
    if report.exists():
        return out
    env = {kk: v for kk, v in os.environ.items() if kk not in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY")}
    env.update(TAG=f"../skills_blind/claude-haiku-5.5/{name}", WORKERS="6", EXTRA=f"--skill {skill_path(arm, k)}")
    cmd = ["bash", str(REPO / "scripts/openrouter_run.sh"), str(CODE), AGENT_MODEL, str(AGENT_PRICES[0]),
           str(AGENT_PRICES[1]), str(FEEDBACK_MAX_USD), str(FEEDBACK_SET)]
    print(time.strftime("%H:%M:%S"), "feedback-set run:", name, flush=True)
    subprocess.run(cmd, env=env, check=True)
    if not report.exists():
        raise SystemExit(f"{name}: feedback-set run did not finish (no report); rerun to resume")
    return out


# ----------------------------------------------------------------------------- scoring and feedback text

def score_run(path, tasks):
    by_id = {t.task_id: t for t in tasks}
    out = []
    for line in open(path):
        g = json.loads(line)
        t = by_id[g["task_id"]]
        out.append((t, g, to_mmol(M.score_log(t, g), t)))
    return out


def nr(rs):
    v = sum(r["available_voi"] for r in rs)
    return sum(M.penalized_regret(r) for r in rs) / v if v > 1e-12 else float("nan")


def oracle_of(t):
    return t.oracle or O.annotate(t)


def components(rs):
    v = sum(r["available_voi"] for r in rs) or float("nan")
    ok = [r for r in rs if r["regret"] == r["regret"]]
    return {"norm_regret": nr(rs), "measure": sum(r["measure_regret"] for r in ok) / v,
            "stop": sum(r["stop_regret"] for r in ok) / v, "choice": sum(r["choice_regret"] for r in ok) / v,
            "failed": len(rs) - len(ok)}


def behaviour(scored):
    """Over/under-measurement and decision error rates (counts and denominators)."""
    c = Counter()
    for t, g, r in scored:
        o = oracle_of(t)
        stop_only = o["best_measure"] == [O.STOP]
        must_measure = O.STOP not in o["best_measure"]
        measured = bool(r["measured"])
        c["n"] += 1
        c["stop_only"] += stop_only
        c["over_measure"] += stop_only and measured
        c["must_measure"] += must_measure
        c["under_measure"] += must_measure and not measured
        first_ok = r["first_measure_optimal"]
        if first_ok is not None:
            c["first_defined"] += 1
            c["first_optimal"] += bool(first_ok)
        c["any_bad_measure"] += r["measure_regret"] > TOL
        c["stopped_too_early"] += (r.get("stop_regret") or 0) > TOL
        c["wrong_final_choice"] += (r.get("choice_regret") or 0) > TOL
        c["n_measurements"] += len(r["measured"])
        c["budget"] += t.budget
    return c


def label(t, key):
    """Oracle action key ('A', 'A@1 bar', 'stop') -> what the agent saw (material name, condition)."""
    if key == O.STOP:
        return "stop measuring and choose now"
    cid, _, cond = key.partition("@")
    name = cid if t.framing == "abstract" else t.candidate(cid).name
    return f"measure {name}" + (f" at {cond}" if cond else "")


def cand_label(t, cid):
    return cid if t.framing == "abstract" else t.candidate(cid).name


def oracle_trace(t, g):
    """Replay the agent's actions; at each decision point give the oracle's action values."""
    Mo = O.Model.from_task(t)
    s, k = Mo.prior(t), t.budget
    lines = []
    for step, act in enumerate(g.get("actions", []), 1):
        v = Mo.value(s, k)
        means = sorted(((Mo.mean(s, i), Mo.ids[i]) for i in range(Mo.n)), reverse=True)
        opts = [(Mo.terminal_value(s), O.STOP)] + ([(Mo.q(s, k, a), Mo.key(a)) for a in range(len(Mo.actions))]
                                                   if k > 0 else [])
        opts.sort(key=lambda x: -x[0])
        best = [lab for q, lab in opts if q >= v - 1e-9]
        shown = opts[:5]
        lines.append(f"  Decision {step} ({k} measurement(s) left): optimal = {', '.join(label(t, b) for b in best)}; "
                     f"expected final uptake under optimal play after each action: "
                     + "; ".join(f"{label(t, lab)} {q:.3f}" for q, lab in shown)
                     + f". Current expected uptakes: " + ", ".join(f"{cand_label(t, c)} {m:.2f}" for m, c in means[:4]))
        cid = t.candidate(act["candidate"]).id
        if act["type"] == "measure" and k > 0:
            a = Mo.action_index(cid, act.get("condition"))
            lines.append(f"    Agent: {label(t, Mo.key(a))} (expected loss {v - Mo.q(s, k, a):.3f}) -> observed "
                         f"{act['observed']}")
            s, k = Mo.update(s, a, act["observed"]), k - 1
        elif act["type"] == "choose":
            i = Mo.ids.index(cid)
            lines.append(f"    Agent: choose {cand_label(t, cid)} (expected loss {v - Mo.mean(s, i):.3f}; of which "
                         f"stopping early {v - Mo.terminal_value(s):.3f}, wrong choice "
                         f"{Mo.terminal_value(s) - Mo.mean(s, i):.3f})")
            break
    return lines


def clip(s, n):
    s = " ".join(str(s).split())
    return s if len(s) <= n else s[:n] + " [...]"


def agent_notes(g):
    """What the agent wrote and computed (its hidden reasoning tokens are not returned by the API)."""
    out = []
    for m in g.get("transcript", []):
        if m.get("role") == "assistant":
            if m.get("content"):
                out.append(f"    text: {clip(m['content'], 500)}")
            for tc in m.get("tool_calls") or []:
                if tc["name"] == "python":
                    out.append(f"    python: {clip(tc['arguments'].get('code', ''), 400)}")
        elif m.get("role") == "tool" and "Measurement result" not in str(m.get("content")) \
                and "Recommendation recorded" not in str(m.get("content")):
            out.append(f"    -> {clip(m.get('content'), 200)}")
    return out


def task_text(g):
    for m in g.get("transcript", []):
        if m.get("role") == "user":
            return m["content"] if isinstance(m["content"], str) else json.dumps(m["content"])
    return ""


def pct(a, b):
    return f"{a}/{b} ({100 * a / b:.0f}%)" if b else f"{a}/0"


def feedback_text(scored):
    """Aggregate statistics + the worst episodes, as plain text for the writer."""
    rs = [r for _, _, r in scored]
    c = components(rs)
    b = behaviour(scored)
    lines = [f"Tasks: {len(rs)}. Normalized regret (sum of expected uptake lost vs the optimal policy / sum of the "
             f"value of information available; 0 = optimal, 1 = no better than never measuring when measuring "
             f"helps): {c['norm_regret']:.3f}.",
             f"Regret by component (same normalization): bad measurement choices {c['measure']:.3f}, stopping too "
             f"early {c['stop']:.3f}, wrong final choice {c['choice']:.3f}. Episodes that never chose: {c['failed']}.",
             f"Over-measurement: measured when the only optimal action was to choose without measuring: "
             f"{pct(b['over_measure'], b['stop_only'])}.",
             f"Under-measurement: chose without measuring when measuring was strictly better: "
             f"{pct(b['under_measure'], b['must_measure'])}.",
             f"First action optimal: {pct(b['first_optimal'], b['first_defined'])}. Episodes with at least one "
             f"suboptimal measurement: {b['any_bad_measure']}; that stopped too early: {b['stopped_too_early']}; "
             f"whose final choice was not the best given what was known: {b['wrong_final_choice']}.",
             f"Measurements used: {b['n_measurements']} of {b['budget']} allowed.", "",
             "By task family (n, normalized regret, measure / stop / choice components):"]
    fam = defaultdict(list)
    for t, _, r in scored:
        fam[t.family].append(r)
    for f in sorted(fam):
        cf = components(fam[f])
        lines.append(f"- {f}: n={len(fam[f])}, regret {cf['norm_regret']:.3f} "
                     f"({cf['measure']:.3f} / {cf['stop']:.3f} / {cf['choice']:.3f})")
    # worst episodes: largest absolute regret (that is what drives the ratio), at most 2 per family
    ranked = sorted(scored, key=lambda x: -M.penalized_regret(x[2]))
    worst, per = [], Counter()
    for t, g, r in ranked:
        if M.penalized_regret(r) <= TOL or len(worst) >= N_WORST:
            break
        if per[t.family] >= PER_FAMILY_WORST:
            continue
        per[t.family] += 1
        worst.append((t, g, r))
    lines += ["", f"The {len(worst)} episodes with the largest regret (at most {PER_FAMILY_WORST} per family):"]
    for n, (t, g, r) in enumerate(worst, 1):
        o = oracle_of(t)
        lines += ["", f"### Episode {n} (family {t.family}; regret {M.penalized_regret(r):.3f}; value of information "
                      f"available {r['available_voi']:.3f}; status {g.get('status')})",
                  "Task as the agent saw it:", task_text(g).strip(), "",
                  "Oracle before any action: optimal first action(s): "
                  + ", ".join(label(t, x) for x in o["best_measure"])
                  + f"; expected uptake with optimal play {o['v_opt']:.3f}, choosing now {o['v_no_measure']:.3f}.",
                  "Agent's actions with the oracle's evaluation at each step:", *oracle_trace(t, g)]
        notes = agent_notes(g)
        if notes:
            lines += ["Agent's visible notes and calculations:", *notes]
    return "\n".join(lines), {"components": c, "behaviour": dict(b), "worst": [t.task_id for t, _, _ in worst]}


def tasks_only_text(k):
    """Tasks-only control arm, round k: the same practice tasks (same ids, same order) that the feedback writer saw
    in its round k, as task text only. No agent actions, observations, regret, oracle values or aggregate results.
    Task text is the first user message of the feedback-set run that fed feedback round k (identical in every run)."""
    fb_meta = json.loads((skill_dir("feedback", k) / "response.json").read_text())["feedback_summary"]
    ids = fb_meta["worst"]
    run = RUNS / run_name("feedback", k - 1) / "skill_feedback.jsonl"
    eps = {g["task_id"]: g for g in map(json.loads, open(run))}
    T = {t.task_id: t for t in load_tasks(FEEDBACK_SET)}
    lines = []
    for n, i in enumerate(ids, 1):
        lines += ["" if n > 1 else "", f"### Task {n} (family {T[i].family})", task_text(eps[i]).strip()]
    return "\n".join(lines).strip(), {"tasks": ids, "source": f"learned_feedback_r{k}/response.json worst list"}


# ----------------------------------------------------------------------------- writer

def setting_text():
    brief = (REPO / "skills/sources/researcher_brief.md").read_text()
    return brief[brief.index("## The setting the agent faces"):brief.index("## What we would like from you")].strip()


def writer_prompt(arm, k, skill, feedback=None):
    cap = word_cap()
    p = [("We are studying how to make AI agents better at deciding which experiment to run next and when to stop "
          "experimenting and commit to a decision. Below is the setting the agent faces."), "", setting_text(), "",
         "## How the agent is scored",
         ("Each task is scored against an exact optimal policy (an oracle that knows the probabilities and plans all "
          "measurements). Regret is the expected uptake (net of measurement costs) the agent loses relative to that "
          "optimal policy, summed over its decisions. It splits into three parts: measuring a worse material than the "
          "best available one (measure), stopping and choosing while a measurement was still worth its cost (stop), "
          "and choosing a material whose expected uptake is not the highest given what is known (choice). Measuring "
          "when it is not worth the cost also counts as measure regret."), "",
         "## The current skill",
         ("The agent receives the following advice, verbatim, in its system prompt before every task:"), "",
         "<skill>", skill.strip(), "</skill>", ""]
    if arm == "feedback":
        p += ["## How the agent did with this skill",
              ("We ran the agent (a smaller, faster model than you) with this skill on a set of practice tasks of the "
               "same kinds it will face later. These practice tasks will not be reused: the revised skill will be "
               "tested on new tasks. Here are aggregate results, followed by the episodes where it lost the most."), "",
              feedback, "",
              "## Your job",
              ("Revise the skill so that the agent makes better decisions on new tasks of these kinds. Diagnose the "
               "recurring mistakes behind the failures above and change the advice to prevent them, while keeping what "
               "already works. Write general rules, procedures and checks, not facts about these particular tasks.")]
    elif arm == "tasksonly":
        p += ["## Practice tasks",
              ("Here are practice tasks of the same kinds the agent will face later, shown exactly as the agent sees "
               "them. These practice tasks will not be reused: the revised skill will be tested on new tasks."), "",
              feedback, "",
              "## Your job",
              ("Revise the skill so that the agent makes better decisions on new tasks of these kinds. Work out what "
               "these tasks demand (what has to be computed or checked to decide well) and change the advice so that "
               "the agent handles them correctly, while keeping what already works. Write general rules, procedures "
               "and checks, not facts about these particular tasks.")]
    else:
        p += ["## Your job",
              ("Revise the skill so that the agent makes better decisions on new tasks of this kind. Look for advice "
               "that is missing, unclear, wrong or likely to be misapplied, and improve it, while keeping what already "
               "works.")]
    p += ["", "Rules for the revised skill:",
          "- Keep exactly these five section headings, in this order, each on its own line starting with '## ': "
          + "; ".join(f"'## {h}'" for h in HEADINGS) + f". Start the document with the line '{TITLE}'.",
          f"- At most {cap} words in total.",
          "- No code blocks. Do not name specific materials or quote numbers from specific tasks; a short generic "
          "worked example is fine.",
          "- Write it for the agent, who reads it before each task and has a Python calculator.",
          "", "Reply with the complete revised skill in Markdown and nothing else."]
    return "\n".join(p)


def validate(text):
    text = text.strip()
    text = re.sub(r"^```(?:markdown|md)?\s*\n(.*)\n```$", r"\1", text, flags=re.S).strip()
    problems = []
    heads = [ln[3:].strip() for ln in text.splitlines() if ln.startswith("## ")]
    if heads != HEADINGS:
        problems.append(f"the '## ' headings must be exactly {HEADINGS} in that order; got {heads}")
    if "```" in text:
        problems.append("it contains a code block; code blocks are not allowed")
    if re.search(r"\b[A-Z]{2}-\d{3}\b", text):
        problems.append("it names specific materials (codes like XX-123); remove them")
    n = len(text.split())
    if n > word_cap():
        problems.append(f"it has {n} words; the limit is {word_cap()}, so cut at least {n - word_cap() + 30} words")
    if not text.startswith(TITLE):
        text = TITLE + "\n\n" + text if not text.startswith("# ") else text
        if not text.startswith(TITLE):
            problems.append(f"the first line must be '{TITLE}'")
    return text + "\n", problems


def openrouter_client():
    from openai import OpenAI
    return OpenAI(base_url="https://openrouter.ai/api/v1",
                  api_key=os.environ["OPENROUTER_API_KEY"])


def cmd_write(args):
    write_round(args.arm, args.round)


def write_round(arm, k):
    out = skill_path(arm, k)
    if out.exists():
        print("exists:", out)
        return out
    prev = skill_path(arm, k - 1)
    if not prev.exists():
        raise SystemExit(f"missing previous skill {prev}")
    fb = meta_fb = None
    if arm == "feedback":
        run = RUNS / run_name(arm, k - 1) / "skill_feedback.jsonl"
        if not (RUNS / run_name(arm, k - 1) / "skill_feedback.report.json").exists():
            raise SystemExit(f"feedback-set run of round {k - 1} not finished: {run}")
        scored = score_run(run, load_tasks(FEEDBACK_SET))
        fb, meta_fb = feedback_text(scored)
    elif arm == "tasksonly":
        fb, meta_fb = tasks_only_text(k)
    prompt = writer_prompt(arm, k, prev.read_text(), fb)
    out.parent.mkdir(parents=True, exist_ok=True)
    (out.parent / "prompt.txt").write_text(prompt)
    client = openrouter_client()
    messages = [{"role": "user", "content": prompt}]
    calls = []
    for attempt in range(1, 6):
        r = client.chat.completions.create(model=WRITER_MODEL, messages=messages, max_tokens=16384,
                                           reasoning_effort="medium")
        raw = r.choices[0].message.content or ""
        usage = r.model_dump().get("usage") or {}
        calls.append({"attempt": attempt, "usage": usage, "cost": usage.get("cost"), "model": r.model,
                      "finish_reason": r.choices[0].finish_reason, "response": raw})
        text, problems = validate(raw)
        print(f"{arm} r{k} attempt {attempt}: {len(text.split())} words, cost {usage.get('cost')}, "
              f"problems: {problems}", flush=True)
        if not problems:
            break
        messages += [{"role": "assistant", "content": raw},
                     {"role": "user", "content": "The revised skill breaks these rules: " + "; ".join(problems)
                      + ". Reply with the complete corrected skill in Markdown and nothing else."}]
    (out.parent / "response.json").write_text(json.dumps(
        {"writer": WRITER_MODEL, "reasoning_effort": "medium", "max_tokens": 16384,
         "previous_skill": str(prev.relative_to(REPO)),
         "feedback_summary": meta_fb, "calls": calls, "messages_after_first": messages[1:],
         "time": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=1) + "\n")
    if problems:
        raise SystemExit(f"{arm} r{k}: writer output still invalid after 5 attempts: {problems}")
    out.write_text(text)
    print("wrote", out)
    return out


# ----------------------------------------------------------------------------- loop / table

def run_eval(name):
    """Haiku with skills/blind/<name>/skill.md on eval_test300 + eval_hard200 (same script/settings as the grid)."""
    d = RUNS / name
    if all((d / f"{s}.report.json").exists() for s in EVAL_SETS):
        return
    env = {kk: v for kk, v in os.environ.items() if kk not in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY")}
    env.update(TAG=f"../skills_blind/claude-haiku-5.5/{name}", WORKERS="6",
               EXTRA=f"--skill {BLIND / name / 'skill.md'}")
    cmd = ["bash", str(REPO / "scripts/openrouter_run.sh"), str(CODE), AGENT_MODEL, str(AGENT_PRICES[0]),
           str(AGENT_PRICES[1]), str(EVAL_MAX_USD), "data/eval_test300.jsonl.gz", "data/eval_hard200.jsonl.gz"]
    print(time.strftime("%H:%M:%S"), "eval run:", name, flush=True)
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "eval.log", "a") as log:
        subprocess.run(cmd, env=env, check=True, stdout=log, stderr=subprocess.STDOUT)
    print(time.strftime("%H:%M:%S"), "eval done:", name, flush=True)


def cmd_all(args):
    """Everything in one job (the per-user job limit is tight): the feedback loop in this thread, and the eval of
    each round's skill in a pool as soon as the skill exists. With --feedback-curve, also run the skills that are
    not needed by the writer (feedback r_K, nofeedback r_1..K) on the feedback set."""
    from concurrent.futures import ThreadPoolExecutor
    futs = []
    with ThreadPoolExecutor(max_workers=args.parallel) as pool:
        for k in range(1, args.rounds + 1):
            write_round("nofeedback", k)
            futs.append(pool.submit(run_eval, f"learned_nofeedback_r{k}"))
        for k in range(1, args.rounds + 1):
            run_feedback("feedback", k - 1)
            write_round("feedback", k)
            futs.append(pool.submit(run_eval, f"learned_feedback_r{k}"))
        if args.feedback_curve:
            run_feedback("feedback", args.rounds)
            for k in range(1, args.rounds + 1):
                run_feedback("nofeedback", k)
        bad = [f.exception() for f in futs if f.exception()]
    if bad:
        raise SystemExit(f"eval failures: {bad}")
    print("all done; final skills (last round, fixed before evaluation):",
          f"learned_feedback_r{args.rounds}, learned_nofeedback_r{args.rounds}")


def feedback_scores(arm, rounds):
    T = load_tasks(FEEDBACK_SET)
    out = {}
    for k in range(0, rounds + 1):
        p = RUNS / run_name(arm, k) / "skill_feedback.jsonl"
        if (RUNS / run_name(arm, k) / "skill_feedback.report.json").exists():
            out[k] = nr([to_mmol(r, t) for t, _, r in score_run(p, T)])
    return out


def scored_map(path, T):
    return {r["task_id"]: to_mmol(r, t) for t, _, r in score_run(path, list(T.values()))}


def boot_diff(a, b, ids, groups, n=2000, seed=0):
    """Paired cluster bootstrap of nr(a) - nr(b): resample whole groups of tasks."""
    by_g = defaultdict(list)
    for i in ids:
        by_g[groups[i]].append(i)
    keys = sorted(by_g)
    rng = random.Random(seed)
    d = []
    for _ in range(n):
        s = [i for g in (rng.choice(keys) for _ in keys) for i in by_g[g]]
        d.append(nr([a[i] for i in s]) - nr([b[i] for i in s]))
    d.sort()
    return d[int(0.025 * n)], d[int(0.975 * n)]


START_ROW = "start r0 (model_claude-sonnet-5.5)"


def cmd_table(args):
    rows = [("none", NONE)] + [(c, RUNS / c) for c in args.baselines]
    rows.append((START_ROW, RUNS / "model_claude-sonnet-5.5"))
    for arm in ARMS:
        for k in range(1, args.rounds + 1):
            if arm == "tasksonly" and not (RUNS / f"learned_{arm}_r{k}").exists():
                continue
            rows.append((f"learned_{arm}_r{k}", RUNS / f"learned_{arm}_r{k}"))
    paths = dict(rows)
    fbT = {t.task_id: t for t in load_tasks(FEEDBACK_SET)}
    print("Feedback set (n=%d), normalized regret per round (round 0 = start skill):" % len(fbT))
    for arm in ("feedback", "nofeedback"):
        sc = feedback_scores(arm, args.rounds)
        if arm == "nofeedback" and 0 in feedback_scores("feedback", 0):
            sc[0] = feedback_scores("feedback", 0)[0]
        print(f"  {arm:10s}", {k: round(v, 3) for k, v in sorted(sc.items())})
    print("  (tasksonly: not run on the feedback set; its writer sees no results)")
    for sname, spath in EVAL_SETS.items():
        T = {t.task_id: t for t in load_tasks(spath)}
        groups = {i: (t.group_id or i) for i, t in T.items()}
        data = {}
        for name, d in rows:
            p = d / f"{sname}.jsonl"
            if p.exists():
                sm = scored_map(p, T)
                if len(sm) == len(T):
                    data[name] = sm
                else:
                    print(f"  ({name}/{sname}: {len(sm)}/{len(T)} episodes, skipped)")
            else:
                print(f"  ({name}/{sname}: no run yet)")
        base, start = data.get("none"), data.get(START_ROW)
        print(f"\n== claude-haiku-5.5 / {sname} (paired group-bootstrap 95% CIs, 2000 resamples; blinded skill files)")
        print(f"{'condition':36s} {'regret':>7s} {'vs none [95% CI]':>26s} {'vs start r0 [95% CI]':>26s} "
              f"{'meas':>6s} {'stop':>6s} {'choice':>6s} {'over':>9s} {'under':>9s} {'$':>5s}")
        for name, sm in data.items():
            rs = list(sm.values())
            c = components(rs)
            cols = []
            for ref in (base, start):
                if ref is None or ref is sm:
                    cols.append("")
                    continue
                ids = sorted(set(sm) & set(ref))
                lo, hi = boot_diff(sm, ref, ids, groups)
                cols.append(f"{nr([sm[i] for i in ids]) - nr([ref[i] for i in ids]):+.3f} [{lo:+.3f},{hi:+.3f}]")
            b = behaviour([(T[r["task_id"]], None, r) for r in rs])
            usd = run_cost(paths[name] / f"{sname}.jsonl")
            print(f"{name:36s} {c['norm_regret']:7.3f} {cols[0]:>26s} {cols[1]:>26s} {c['measure']:6.3f} "
                  f"{c['stop']:6.3f} {c['choice']:6.3f} {b['over_measure']:3d}/{b['stop_only']:<5d} "
                  f"{b['under_measure']:3d}/{b['must_measure']:<5d} {usd:5.2f}")
        arm_compare(data, groups, args.rounds)
    print("\nover = measured when choosing now was the unique optimum; under = chose without measuring when measuring "
          "was strictly better (count / tasks of that kind).")


ARMS = ("feedback", "nofeedback", "tasksonly")


def arm_compare(data, groups, rounds, n=2000, seed=0):
    """Arm A minus arm B, paired by task: per round, and the mean over rounds 1..K (each bootstrap resample draws
    the same groups for every round)."""
    pairs = [("feedback", "nofeedback"), ("tasksonly", "nofeedback"), ("feedback", "tasksonly")]
    for a, b in pairs:
        ks = [k for k in range(1, rounds + 1) if f"learned_{a}_r{k}" in data and f"learned_{b}_r{k}" in data]
        if not ks:
            continue
        A = [data[f"learned_{a}_r{k}"] for k in ks]
        B = [data[f"learned_{b}_r{k}"] for k in ks]
        ids = sorted(set.intersection(*[set(x) for x in A + B]))
        by_g = defaultdict(list)
        for i in ids:
            by_g[groups[i]].append(i)
        keys = sorted(by_g)
        rng = random.Random(seed)
        draws = []
        for _ in range(n):
            s = [i for g in (rng.choice(keys) for _ in keys) for i in by_g[g]]
            draws.append([nr([x[i] for i in s]) - nr([y[i] for i in s]) for x, y in zip(A, B)])
        point = [nr([x[i] for i in ids]) - nr([y[i] for i in ids]) for x, y in zip(A, B)]
        txt = []
        for j, k in enumerate(ks):
            d = sorted(r[j] for r in draws)
            txt.append(f"r{k} {point[j]:+.3f} [{d[int(0.025 * n)]:+.3f},{d[int(0.975 * n)]:+.3f}]")
        m = sorted(sum(r) / len(r) for r in draws)
        txt.append(f"mean {sum(point) / len(point):+.3f} [{m[int(0.025 * n)]:+.3f},{m[int(0.975 * n)]:+.3f}]")
        print(f"  {a} - {b}: " + "; ".join(txt))


def run_cost(path):
    if not Path(path).exists():
        return 0.0
    return sum(json.loads(x).get("estimated_cost_usd", 0) for x in open(path))


SONNET_RUN = R / "runs/llm/skills_blind/claude-sonnet-5.5"


def cmd_spend(args):
    total_runs, total_writer, total_sonnet = 0.0, 0.0, 0.0
    for d in sorted(RUNS.glob("learned_*")) if RUNS.exists() else []:
        for p in sorted(d.glob("*.jsonl")) + sorted(d.glob("*.jsonl.402")):
            c = run_cost(p)
            total_runs += c
            print(f"  {d.name}/{p.name}: ${c:.3f}")
    for p in sorted(BLIND.glob("learned_*/response*.json")):
        c = sum((x.get("cost") or 0) for x in json.loads(p.read_text())["calls"])
        total_writer += c
        print(f"  writer {p.parent.name}/{p.name}: ${c:.3f}")
    for d in sorted(SONNET_RUN.glob("learned_*")) if SONNET_RUN.exists() else []:
        for p in sorted(d.glob("*.jsonl")) + sorted(d.glob("*.jsonl.402")):
            c = run_cost(p)
            total_sonnet += c
            print(f"  sonnet {d.name}/{p.name}: ${c:.3f}")
    print(f"agent runs ${total_runs:.2f}, writer ${total_writer:.2f}, Sonnet eval ${total_sonnet:.2f}; "
          f"total ${total_runs + total_writer + total_sonnet:.2f}")


def cmd_stats(args):
    T = load_tasks(args.tasks)
    text, meta = feedback_text(score_run(args.run, T))
    print(text if args.full else text[:args.chars])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("feedback-set").set_defaults(f=cmd_feedback_set)
    p = sub.add_parser("write")
    p.add_argument("--arm", choices=("feedback", "nofeedback", "tasksonly"), required=True)
    p.add_argument("--round", type=int, required=True)
    p.set_defaults(f=cmd_write)
    p = sub.add_parser("table")
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--baselines", nargs="*", default=["textbook"], help="blinded grid conditions to include")
    p.set_defaults(f=cmd_table)
    p = sub.add_parser("all")
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--parallel", type=int, default=2, help="concurrent eval runs (each uses 6 API workers)")
    p.add_argument("--feedback-curve", action="store_true", help="also run every round on the feedback set")
    p.set_defaults(f=cmd_all)
    sub.add_parser("spend").set_defaults(f=cmd_spend)
    p = sub.add_parser("stats")
    p.add_argument("run")
    p.add_argument("--tasks", default=str(FEEDBACK_SET))
    p.add_argument("--full", action="store_true")
    p.add_argument("--chars", type=int, default=6000)
    p.set_defaults(f=cmd_stats)
    args = ap.parse_args()
    args.f(args)


if __name__ == "__main__":
    main()
