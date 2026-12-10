# ScreenVOI

Code, data, agent logs and paper source for

> **Would Another Measurement Change the Decision? Providing a Value-of-Information Solver Improves LLM
> Measurement Decisions.** Hara Moraitaki and Sarah Pan, MIT.

Final project for MIT 6.S951 AI for Science: Generative AI for Scientific Discovery.

## Overview

ScreenVOI is a benchmark of measurement decisions in CO2-capture materials screening. Each task gives an agent up
to five candidate materials. For each material the agent sees either a measured CO2 uptake (mmol/g) or the
disagreeing predictions of two or three computational methods, with calibrated probabilities that each is right.
In some tasks several materials share one hidden modelling error ("linked errors"), so measuring one of them
changes what the agent should believe about the others. The agent has a budget of 1-3 measurements, which may be
noisy and may cost uptake. It acts through three tools, `measure`, `choose` and a Python interpreter with NumPy,
and must end by choosing one material.

**Exact optimal plan.** Because the hypotheses are finite and the budget is small, `voi_bench/oracle.py` solves
each task exactly by dynamic programming over the joint belief. For a belief state s with k measurements left:
T(s) is the value of stopping and choosing the best material, Q(s, k, a) the value of measurement a followed by
optimal play, and V(s, k) = max(T(s), max_a Q(s, k, a)).

**Regret.** `voi_bench/metrics.py` replays each episode through the oracle. For an episode that measures
a_1..a_τ and then chooses material î:

```
regret = Σ_t [V(s_t,k_t) − Q(s_t,k_t,a_t)]      loss from measurement actions   (measure_regret)
       + [V(s_τ,k_τ) − T(s_τ)]                   loss from stopping early        (stop_regret)
       + [T(s_τ) − E[u_î | s_τ]]                 loss at the final choice        (choice_regret)
```

The first term splits exactly into measuring when stopping was optimal, V − Q* with Q* = max_a Q(s_t,k_t,a)
(possible only when measurements cost something), and choosing a worse measurement than the best available,
Q* − Q(s_t,k_t,a_t) (`analysis/skill_table.py`, `measure_split`). An episode that never chooses is charged its
measurement regret plus the loss from the worst material. Over a task set, normalized regret = Σ regret /
Σ (V_opt − V_no-measure): 0 is the optimal plan and 1 is the same as never measuring.

**Task sets** (`data/`, one JSON task per line):

| File | Tasks | Use |
|---|---:|---|
| `eval_hard200.jsonl.gz` | 200 | The hard set used for the main results: 100 `hard_plan` + 100 `hard_shared`. |
| `hard_dev.jsonl.gz`, `hard_test.jsonl.gz` | 288, 1,173 | Hard split (`voi_bench/hard.py`). |
| `dev.jsonl.gz`, `test.jsonl.gz` | 1,032, 3,987 | Broader suite of 18 task kinds (`voi_bench/generate.py`). |
| `eval_test300.jsonl.gz` | 323 | About 17 tasks per kind of the broader suite. |
| `eval_isoreal109.jsonl.gz` | 109 | Tasks built from real isotherms (held-out kinds in the distillation experiment). |
| `skill_feedback.jsonl.gz` | 133 | Practice tasks the learned skill was revised on, disjoint from all evaluation sets. |
| `golden.jsonl` | 7 | Small tasks with known answers, used by the tests. |
| `real/` | | Isotherm sources (NIST ISODB, GCMC) behind the real-material tasks. |

`hard_plan` tasks are those where one-step value of information picks the wrong first measurement or stops too
early. `hard_shared` tasks are those where ignoring linked errors leads to the wrong measurement or the wrong
final choice.

**Skills.** A skill is a one-page markdown file placed in the agent's prompt. The ten conditions (generic advice,
textbook, researchers' advice, three model-written skills, agent-specific, expert procedure, learned from feedback,
rewritten without feedback), the ablation and rewritten variants, and how each was made are listed in
`skills/README.md`.

## Repository layout

```
voi_bench/        the benchmark and the agent harness
  schema.py         Task and Candidate data classes; load_tasks / save_tasks
  generate.py       task generator for the broader suite (18 kinds)
  hard.py           hard split (hard_plan, hard_shared)
  isotherm.py, realdata/   isotherm and real-material tasks
  oracle.py         exact dynamic program (V, Q, T) and heuristic reference policies
  metrics.py        per-episode scoring: regret and its three terms
  evaluate.py       summary report over run logs
  baselines.py      reference policies (optimal, one-step VOI, information gain, random, ...)
  render.py, env.py task text shown to the agent; measurement environment
  agent.py, providers.py, python_tool.py, resources.py   agent loop, API clients, Python tool, token budgets
  run.py            command-line runner
  backends/         sampling through Tinker (distillation experiment)
data/             task sets (table above)
skills/           skill texts; blind/<condition>/skill.md are the files the runs used
logs/             agent episodes behind every result (compressed; table below)
analysis/         scripts that score the logs and draw the paper's figures and tables
results/          result tables used in the paper; coauthor/: sources of the appendix grid
paper/            LaTeX source, figures and tables of the paper
scripts/
  openrouter_run.sh   launcher used for all API agent runs
  skills/             generation of the model-written, learned, ablation and rewritten skills
  distill/            on-policy self-distillation: data, training, evaluation, collection
configs/distill/  distillation configs and frozen data manifests
slurm/distill/    SLURM wrappers for the distillation steps
tests/            pytest suite
```

Main analysis scripts (`analysis/`):

| Script | What it does |
|---|---|
| `skill_table.py` | Scores runs of one or more models and conditions; paired skill-vs-no-skill differences with bootstrap CIs. |
| `skill_grid_all_models.py` | Skill × model grid on the 200 hard tasks (`--harness v2b` for the paper). |
| `skill_grid_mean.py` | Skill effects averaged over the three models that have every skill, including the measurement split. |
| `baselines_hard200.py` | Reference policies on the 200 hard tasks. |
| `python_tool_usage.py` | How often agents call the Python tool, per model and skill. |
| `ablation_table.py`, `form_table.py`, `compare_roots.py` | Section ablation, content-vs-form rewrites, chemistry vs abstract framing. |
| `glm_kimi_results.py` | Summary of the GLM and Kimi runs in `logs/bundles/glm_kimi_grid_20261210`. |
| `fig*.py`, `figstyle.py` | Paper figures (they read only `results/`). |
| `reproduce.py` | Runs the scoring scripts and then the figure scripts. |

## Logs

`logs/runs_*.tar.xz` unpack to `logs/runs/<harness>/<study>/<model>/<condition>/eval_hard200.jsonl`, one episode
per line. `_rep2`, `_rep3` are repeated runs of the same cells; a `<condition>_rest` folder holds the remainder of
an interrupted run and is merged with `<condition>`.

| Directory | Contents |
|---|---|
| `llm/skills`, `llm/skills_rep2` | original harness, no-skill runs (including GLM-5.4, Qwen3-8B, Qwen3-14B) |
| `llm/skills_blind{,_rep2,_rep3}` | original harness, skill conditions (including Qwen3-8B, Qwen3-14B) |
| `llm_v2b/models_none`, `llm_v2b/skills_blind{,_rep2,_rep3}`, `llm_v2b/grid_fill{,_rep2}`, `llm_v2b/parley` | v2b harness, seven-model grid (`parley`: GPT-6.2 Sol) |
| `llm_v2b/researcher_rep3`, `llm_v2b/researcher_rep4` | v2b harness, researchers' advice runs 3-4 |
| `llm_v2b/ablation*`, `llm_v2b/form*`, `llm_v2b/abstract*` | Claude Haiku 5.5: section ablation, rewritten skills, abstract framing |
| `tinker_distill/` | distillation data splits, training records, checkpoints list and evaluation episodes |

The two harness versions score identically; in the v2b version (the code in `voi_bench/`) the Python tool keeps
state across calls within an episode, and in the original version each call starts fresh.

`logs/bundles/` holds runs shared as per-task scores: `researcher_20261208` and `researcher_20261209_rep2`
(researchers' advice runs 1-2 and controls) and `glm_kimi_grid_20261210` (GLM-5.4 skill runs and Kimi K3.1 Pro
runs).

An episode record contains `task_id`, `model`, `status`, `actions` (each measurement with its observed value, then
the choice), the full transcript (`turns`), `system_prompt` (with the skill text), `python_calls`, token usage and
cost. Scoring uses only `task_id`, `status` and `actions`.

## Running the code

Python 3.10 or later; the benchmark uses only the standard library, the analysis needs NumPy, SciPy and
Matplotlib.

```bash
pip install -e ".[analysis,dev]"
python -m pytest -q tests

# score reference policies on the hard tasks (no API key)
python -m voi_bench.baselines data/eval_hard200.jsonl.gz

# run an LLM agent with a skill (needs an API key for the model provider)
python -m voi_bench.run --provider openai --model anthropic/claude-haiku-5.5 \
  --tasks data/eval_hard200.jsonl.gz --skill skills/blind/expert_procedure/skill.md \
  --out runs/haiku/expert_procedure/eval_hard200.jsonl
python -m voi_bench.evaluate runs/haiku/expert_procedure/eval_hard200.jsonl --tasks data/eval_hard200.jsonl.gz

# rebuild the result tables and figures from the bundled logs (no API calls)
make logs && make results          # or: python analysis/reproduce.py --figures (figures only)
```

The agent runs in the paper used OpenRouter (`OPENAI_BASE_URL=https://openrouter.ai/api/v1`) through
`scripts/openrouter_run.sh`; run settings are recorded in each episode's `model_settings`. The distillation
experiment runs on Tinker and needs a Tinker account; its steps are `scripts/distill/make_data.py`, `train_opd.py` (one
config per arm in `configs/distill/`), `run_eval.py` and `collect_results.py`.

## Code for each figure and table

- Figure 1: `analysis/fig1_overview.py`
- Figures 2, 3 and 5: `analysis/fig_discovery.py`
- Figure 4: `analysis/fig_distill.py`
- Figure 6: `analysis/fig_ablation.py`
- Figure 7: `analysis/fig_form_content.py`
- Figures 8 and 9: `analysis/fig_kinds_chemistry.py`
- Reference policies table: `analysis/baselines_hard200.py`
- Measurement split table: `analysis/skill_grid_mean.py`
- Python tool use table: `analysis/python_tool_usage.py`
- Appendix skill grid and exploratory models: `analysis/skill_grid_all_models.py`, `analysis/glm_kimi_results.py`,
  `analysis/skill_table.py`
