# ScreenVOI

Code, data, episode logs and paper source for

> **Would Another Measurement Change the Decision? Providing a Value-of-Information Solver Improves LLM
> Measurement Decisions.** Hara Moraitaki and Sarah Pan, MIT.

ScreenVOI is a benchmark of measurement decisions in CO2-capture materials screening. An agent sees candidate
materials with disagreeing uptake predictions, decides which (if any) measurements to run, and recommends one
material. Because the prior is finite and calibrated, the optimal measurement plan is computed exactly, and every
episode is scored by how much expected uptake it loses against that plan, split into what to measure, when to stop
and the final choice.

The repository contains:

- `voi_bench/`: task generator, exact oracle, scoring, and the agent harness (OpenAI-compatible or Anthropic API).
- `data/`: the task sets, including `eval_hard200.jsonl.gz` (the 200 hard tasks used in the paper).
- `skills/`: every skill condition compared in the paper, with how each was made.
- `logs/`: every agent episode behind the paper's results (compressed), so all figures and tables can be rebuilt
  offline without API calls.
- `analysis/`: the scripts that turn logs into the paper's tables and figures, with one entry point.
- `scripts/`, `configs/`, `slurm/`: skill generation, the agent launcher, and the on-policy distillation experiment.
- `paper/`: LaTeX source of the paper.

Contents:
[1. The benchmark](#1-the-benchmark) ·
[2. Installation](#2-installation) ·
[3. Quick start: score a policy](#3-quick-start-score-a-policy) ·
[4. Running an LLM agent with a skill](#4-running-an-llm-agent-with-a-skill) ·
[5. Reproducing the paper](#5-reproducing-the-paper) ·
[6. Repository layout](#6-repository-layout) ·
[7. Data and log formats](#7-data-and-log-formats) ·
[8. Skill distillation (Tinker)](#8-skill-distillation-tinker) ·
[9. What is not included](#9-what-is-not-included)

---

## 1. The benchmark

### Tasks

Each task gives K ≤ 5 candidate materials. For each material the agent is told either a measured CO2 uptake
(mmol/g) or the disagreeing predictions of two or three computational methods together with calibrated
probabilities that each is right. In some tasks several materials share one hidden modelling error ("linked
errors"), stated in the prompt, so measuring one of them changes what the agent should believe about the others.
The agent has a budget of 1-3 measurements, which may be noisy and may cost uptake. It acts through three tools:
`measure(material[, condition])`, `choose(material)` and a Python interpreter with NumPy. Its reward is the true
uptake of the chosen material minus measurement costs. Material names are fictional codes.

Task sets in `data/` (one JSON task per line, gzipped):

| File | Tasks | Use |
|---|---:|---|
| `eval_hard200.jsonl.gz` | 200 | The hard set used for all main results: 100 `hard_plan` + 100 `hard_shared`, drawn from `hard_test`. |
| `hard_dev.jsonl.gz`, `hard_test.jsonl.gz` | 288, 1,173 | Hard split (`python -m voi_bench.hard`). |
| `test.jsonl.gz`, `dev.jsonl.gz` | 3,987, 1,032 | The broader suite, 18 task kinds (`python -m voi_bench.generate`). |
| `eval_test300.jsonl.gz` | 323 | About 17 tasks per kind of the broader suite, whole linked groups. |
| `eval_isoreal109.jsonl.gz` | 109 | Tasks built from real isotherms (used as held-out kinds in the distillation experiment). |
| `skill_feedback.jsonl.gz` | 133 | Practice tasks the learned skill was revised on (disjoint from all evaluation sets; see `skill_feedback.disjointness.json`). |
| `golden.jsonl` | 7 | Hand-checked tasks used by the tests. |
| `real/` | | Real-material isotherm sources (NIST ISODB, GCMC) behind the `iso_real` kind. |

The two hard kinds (`voi_bench/hard.py`) keep only tasks where a common shortcut is wrong by at least 20% of the
available value:

- `hard_plan`: 3-5 materials, budget 2-3, sometimes noisy and/or costly. One-step value of information
  (the knowledge gradient) picks the wrong first measurement (`lookahead_first`), or says no single measurement
  pays for itself although a sequence does (`lookahead_stop`).
- `hard_shared`: linked groups of materials. An agent that ignores the link either makes the wrong final choice
  after measuring (`linked_choice`) or picks the wrong first measurement (`linked_first`).

The other 16 kinds (`voi_bench/generate.py` docstring) are matched pairs that flip the optimal action by
changing one factor, shortcut-balanced random tasks, stop/cost tasks, and isotherm tasks where a measurement is a
(material, pressure) pair.

### Exact optimal plan

With finite hypotheses, K ≤ 5 and a small budget, `voi_bench/oracle.py` solves the decision problem exactly by
dynamic programming over the joint belief (no sampling). For belief state s with k measurements left:

- `T(s) = max_i E[u_i | s]`: value of stopping now and choosing the best material (`Model.terminal_value`);
- `Q(s, k, a)`: value of measurement a (net of its cost) followed by optimal play (`Model.q`);
- `V(s, k) = max(T(s), max_a Q(s, k, a))`: optimal value (`Model.value`).

### Regret and its decomposition

An episode is replayed through the oracle (`voi_bench/metrics.py`, `score_log`). For an episode that measures
a_1..a_τ and then picks material î:

```
regret = Σ_t [V(s_t,k_t) − Q(s_t,k_t,a_t)]      what to measure   (measure_regret)
       + [V(s_τ,k_τ) − T(s_τ)]                   when to stop      (stop_regret)
       + [T(s_τ) − E[u_î | s_τ]]                 final choice      (choice_regret)
```

All three terms are non-negative and use expected values under the belief, so a lucky outcome does not excuse a
poor decision. The measure term splits exactly into

```
V(s_t,k_t) − Q(s_t,k_t,a_t) = [V(s_t,k_t) − Q*_t]  +  [Q*_t − Q(s_t,k_t,a_t)],    Q*_t = max_a Q(s_t,k_t,a)
                               measuring when          picking a worse
                               stopping was optimal    measurement
```

The first part can be positive only when measurements cost something (48 of the 200 hard tasks). It is computed
in `analysis/skill_table.py` (`measure_split`).

Episodes that fail (time limit, token limit, empty reply, API error) receive their measurement regret plus the
loss from choosing the worst material ("failure regret"; `metrics.penalized_regret`).

Over a task set, **normalized regret** = Σ regret / Σ (V_opt − V_no-measure): 0 is the optimal plan, 1 is the
same as never measuring and choosing the material with the highest prior mean. Values above 1 are possible.
Regret is reported in mmol/g (`analysis/common_units.py` converts tasks given in other units).

### Statistics

Skill effects are paired differences in normalized regret against the same model's no-skill runs on the same
tasks. Runs of one condition are pooled per task. 95% confidence intervals come from 2,000 bootstrap resamples
over linked task groups (seed 0), unadjusted for multiple comparisons. The three-model mean (Claude Haiku 5.5,
DeepSeek V4.1 Flash, GPT-6 Luna) weights the models equally and uses shared resamples.

---

## 2. Installation

Python 3.10 or later. The benchmark itself has no dependencies beyond the standard library; the analysis needs
NumPy, SciPy and Matplotlib.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[analysis,dev]"        # benchmark + analysis + pytest
pip install -e ".[agents]"              # to run LLM agents (openai / anthropic clients)
python -m pytest -q tests               # 117 passed, 7 skipped (the skipped tests need tinker)
```

Versions used to produce and check the committed results: Python 3.11, numpy 2.4.6, scipy 1.17.1,
matplotlib 3.11.2 (`requirements.txt`).

---

## 3. Quick start: score a policy

Reference policies need no API key. Run the exact optimal policy and the one-step value-of-information policy on
20 hard tasks, then score both:

```bash
python -m voi_bench.run --provider baseline --policy oracle     --tasks data/eval_hard200.jsonl.gz --limit 20 --out runs/oracle.jsonl
python -m voi_bench.run --provider baseline --policy voi_myopic --tasks data/eval_hard200.jsonl.gz --limit 20 --out runs/voi_myopic.jsonl
python -m voi_bench.evaluate runs/oracle.jsonl runs/voi_myopic.jsonl --tasks data/eval_hard200.jsonl.gz --out runs/report.json
```

`evaluate` prints one summary line per log (normalized regret `norm_regret` with its bootstrap CI, first-measure
and choice accuracy, completion rate, cost) and writes the full report to `runs/report.json`. On these 20 tasks
the oracle has normalized regret 0.0 and `voi_myopic` 0.30.

Other reference policies: `random`, `no_measure`, and the heuristics in `voi_bench.oracle.HEURISTICS` (`eig`,
`eig_theta`, `decision_eig`, `variance`, `ucb`, ...). `python -m voi_bench.baselines data/eval_hard200.jsonl.gz`
scores all of them at once.

From Python:

```python
import json
from voi_bench.schema import load_tasks
from voi_bench.render import render_prompt
from voi_bench import metrics

tasks = {t.task_id: t for t in load_tasks("data/eval_hard200.jsonl.gz")}
log = json.loads(open("runs/voi_myopic.jsonl").readline())
task = tasks[log["task_id"]]
print(render_prompt(task))               # the text the agent sees
s = metrics.score_log(task, log)         # measure_regret, stop_regret, choice_regret, regret, available_voi, ...
```

---

## 4. Running an LLM agent with a skill

**Needs an API key and costs money.** All agent runs in the paper used an OpenAI-compatible endpoint
(OpenRouter) with the settings below. Estimated cost of one run on the 200 hard tasks (mean over the bundled v2b
logs, from token counts at list prices): DeepSeek V4.1 Flash $0.24, GPT-6 Luna $0.40, Qwen4 35B-A3B $0.45,
Claude Haiku 5.5 $0.46, GPT-6.2 Sol $1.02, Kimi K3.1 Pro $2.29, Claude Sonnet 5.5 $3.22. `--max-usd` stops a run
at a hard limit computed from the given token prices.

```bash
export OPENAI_BASE_URL=https://openrouter.ai/api/v1
export OPENAI_API_KEY=<your OpenRouter key>
python -m voi_bench.run --provider openai --model anthropic/claude-haiku-5.5 \
  --tasks data/eval_hard200.jsonl.gz --out runs/haiku/expert_procedure/eval_hard200.jsonl \
  --skill skills/blind/expert_procedure/skill.md \
  --system-role system --max-tokens 16384 --time-limit 900 --request-timeout 600 --retries 3 \
  --reasoning-effort medium --max-workers 6 \
  --prices '{"input":0.1,"output":0.5}' --max-usd 1.2 --resume
python -m voi_bench.evaluate runs/haiku/expert_procedure/eval_hard200.jsonl \
  --tasks data/eval_hard200.jsonl.gz --out runs/haiku/expert_procedure/report.json
```

Omit `--skill` for the no-skill condition. `--prices` are USD per million input/output tokens and must match the
provider's prices for `--max-usd` to be meaningful. `--resume` continues an interrupted run. `--limit N` runs the
first N tasks. `--provider anthropic` uses the Anthropic API directly (`ANTHROPIC_API_KEY`).

`scripts/openrouter_run.sh` wraps the same command (used for every agent run in the paper): it reads
`OPENROUTER_API_KEY`, retries episodes that failed with HTTP 402 during prepaid-balance top-ups, and runs
`evaluate` afterwards:

```bash
OPENROUTER_API_KEY=... TAG=claude-haiku-5.5/expert_procedure WORKERS=6 \
  EXTRA="--skill skills/blind/expert_procedure/skill.md" \
  bash scripts/openrouter_run.sh . anthropic/claude-haiku-5.5 0.1 0.5 1.2 data/eval_hard200.jsonl.gz
# -> logs/runs/llm/or/claude-haiku-5.5/expert_procedure/eval_hard200.jsonl (+ .report.json)
```

Models in the paper (OpenRouter ids): `anthropic/claude-haiku-5.5`, `anthropic/claude-sonnet-5.5`,
`moonshotai/kimi-k3.1-pro`, `deepseek/deepseek-v4.1-flash-1017`, `openai/gpt-6-luna`, `qwen/qwen4-35b-a3b`, and
GPT-6.2 Sol (`gpt-6.2-sol`, run through a different OpenAI-compatible endpoint with the same settings).

**Harness versions.** The logs come from two versions of the harness, with identical scoring:

- *original* (`logs/runs/llm/`): the Python tool is stateless (each call starts fresh).
- *v2b* (`logs/runs/llm_v2b/`): the Python tool keeps state across calls within an episode; this is the code in
  `voi_bench/` and the version used for the main results.

Skill-generation scripts (`scripts/skills/`, all need `OPENROUTER_API_KEY`) are described in `skills/README.md`.

---

## 5. Reproducing the paper

Everything below is offline. It rescores the bundled episode logs with `voi_bench` and redraws the figures.

**Reference outputs.** `results/` holds the result tables the paper was written from, and `paper/figs/` and
`paper/tables/` hold the paper's figures and tables, all committed as they were produced. The `results/*` files are
copies of the original analysis outputs, renamed to the fixed names the scripts use. Their numbers are unchanged;
absolute cluster paths in their `#` comment lines were shortened to `logs/runs/...`. Some of their prose notes
mention internal working files (for example `GRID_FILL_STATUS.md`, `RUNBOOK`) that are not part of this
repository. `results/coauthor/` holds the hand-assembled appendix table (`skill_results_updated.tex`) and its
cell-by-cell source list (`skill_results_reconciliation.csv`).

```bash
pip install -e ".[analysis]"
make logs        # unpack logs/runs_*.tar.xz into logs/runs/ (about 1.1 GB)
make results     # = python analysis/reproduce.py: rewrites results/ and paper/figs/ from the logs
git diff --stat  # compare the regenerated files with the committed reference outputs
```

`analysis/reproduce.py` runs in two stages and prints the time of each step:

1. **Scoring**: each analysis script reads `logs/runs/` (and the researcher bundles in `logs/bundles/`) and writes
   a table in `results/`.
2. **Figures**: each figure script reads only `results/` and writes `paper/figs/<name>.pdf`. The figure scripts
   assert the numbers quoted in the paper, so they stop with an error if an input table does not reproduce them.

`python analysis/reproduce.py --figures` redraws the figures from the committed `results/` without rescoring (about
10 seconds). `--only <step> ...` runs selected steps. A full run took 63.5 minutes on one CPU core (Python 3.11,
numpy 2.4.6, scipy 1.17.1, matplotlib 3.11.2). The slowest steps were the three skill grids and the Python-tool
count, 8-16 minutes each.

Build the PDF with `make paper` (`latexmk`; needs a TeX Live installation with `tcolorbox`, `cleveref`,
`listingsutf8`).

### Paper item → script → inputs

| Paper item | Figure / table script | Results table (stage 1 script) | Logs |
|---|---|---|---|
| Figure 1 (overview) | `fig1_overview.py` | reads two episodes directly | `llm/skills/claude-haiku-5.5/none`, `llm/skills_blind/claude-haiku-5.5/expert_procedure` |
| Figure 2 (models without a skill) | `fig_discovery.py` | `skill_grid_v2b.csv` (`skill_grid_all_models.py --harness v2b`), `baselines_hard200.txt` (`baselines_hard200.py`) | `llm_v2b/*` |
| Figure 3 (skill effects, three-model mean) | `fig_discovery.py` | `skill_grid_mean.csv` (`skill_grid_mean.py`) | `llm_v2b/*`, `bundles/researcher_*` |
| Figure 4 (distillation) | `fig_distill.py` | `distill.json` (`scripts/distill/collect_results.py`) | `tinker_distill/` |
| Tables `tab:related`, `tab:conditions`, `tab:kinds`, `tab:family-examples` | static text in `main.tex` | | |
| Table `tab:baselines` (reference policies) | | `baselines_hard200.txt` | none (tasks only) |
| Table `tab:grid` (appendix skill grid, `paper/tables/skill_grid.tex`) and `tab:exploratory` | assembled by hand; sources per cell in `results/coauthor/skill_results_reconciliation.csv` | v2b cells: `skill_grid_v2b.txt`; cells from the original harness: `skill_grid_all.txt` (`skill_grid_all_models.py --harness all`); GLM and four Kimi cells: `bundles/glm_kimi_grid_20261210/summary.csv` (`glm_kimi_results.py --verify`) | `llm/*`, `llm_v2b/*`, `bundles/glm_kimi_grid_20261210` |
| Figure 5 (Haiku regret components) | `fig_discovery.py` | `skill_grid_v2b.csv` | `llm_v2b/*` |
| Table `tab:split` (measure split) | | `skill_grid_mean.txt` | `llm_v2b/*` |
| Figure 6 (single-section ablation) | `fig_ablation.py` | `ablation_single_section.txt` (`ablation_table.py` + `skill_table.py --components`) | `llm_v2b/skills_blind*`, `llm_v2b/ablation*` |
| Figure 7 (content vs form) | `fig_form_content.py` | `form_vs_content.txt` (`form_table.py`) | `llm_v2b/skills_blind*`, `llm_v2b/form*`, `llm_v2b/researcher_rep*`, `bundles/researcher_*` |
| Figure 8 (chemistry removed) | `fig_kinds_chemistry.py` | `framing_sci_vs_abstract.txt` (`compare_roots.py`), `skill_table_haiku_v2b.txt`, `skill_table_haiku_abstract.txt` (`skill_table.py`) | `llm_v2b/skills_blind*`, `llm_v2b/abstract*` |
| Figure 9 (change by kind of hard task) | `fig_kinds_chemistry.py` | `skill_table_original_harness_haiku.txt` (`skill_table.py --by hard_kind`); `_haiku` and `_sonnet` are also read by `scripts/distill/collect_results.py` | `llm/skills_blind*` |
| Python tool use (supporting analysis) | | `python_tool_usage.txt` (`python_tool_usage.py`) | `llm_v2b/*` |

All paths in the table are relative to `analysis/`, `results/` and `logs/runs/` respectively; the exact
commands are listed in `analysis/reproduce.py`.

### Verification

`analysis/reproduce.py` was run from a clean environment (fresh virtualenv, logs unpacked from the archives) and
its outputs were compared with the reference outputs:

- Every number identical: `skill_grid_v2b` (txt and csv), `skill_grid_mean` (txt and csv), `baselines_hard200`,
  `python_tool_usage`, `framing_sci_vs_abstract`, `form_vs_content`, `distill.json`.
- `ablation_single_section`: sections (A) and (B), the parts the figure reads, are identical. The reference file
  has further sections (per-repetition effects, effects against the full skill) that `reproduce.py` does not write.
- `skill_table_haiku_v2b`, `skill_table_haiku_abstract`, `skill_table_original_harness_{haiku,sonnet}`: every main
  row (regret, change versus no skill and its CI, components) on the 200 hard tasks is identical. The reference
  files also contain `eval_test300` blocks, whose logs are not bundled. The by-kind rows of the original-harness
  tables, which Figure 9 reads, are identical. Not checked: the per-component rows of all four tables, and the
  by-kind rows of the two v2b tables.
- All 9 paper figures: the figures redrawn from the regenerated tables are pixel-identical to the paper's figures
  (rendered at 100 dpi). Every figure script's assertions on the paper's numbers passed.

Not re-verified:

- `skill_grid_all` (all runs of every cell, both harnesses). Regenerating it from the bundled logs gives different
  numbers for GPT-6 Luna, because it includes Luna runs added after the reference file was written, and it adds a
  GPT-6.2 Sol block. The Haiku and Sonnet blocks match.
- The hand-assembled appendix tables (`tab:grid` in `paper/tables/skill_grid.tex`, and `tab:exploratory` in
  `main.tex`). Their seven-model cells from the v2b harness equal `skill_grid_v2b`. The cells taken from the
  original harness, the GLM and Qwen3 columns, and the Kimi cells from the GLM/Kimi bundle were not re-derived. In
  addition, the GLM no-skill reference (0.473) comes from an original-harness GLM run that is not among the
  bundled logs.

### Re-running the agents instead of the logs

To regenerate the logs themselves, run section 4's command for every (model, condition, repetition) cell. Output
directories follow `logs/runs/<harness>/<study>/<model>/<condition>/eval_hard200.jsonl`; the studies are listed
in section 6. The bundled v2b logs cost about $75 in total by the same estimate. Model outputs are not deterministic, so new runs will differ from the logs within
the reported confidence intervals.

---

## 6. Repository layout

```
voi_bench/            benchmark and harness
  schema.py           Task / Candidate dataclasses, load_tasks / save_tasks
  generate.py, hard.py, isotherm.py, realdata/   task generators (broader suite, hard split, isotherms, real data)
  oracle.py           exact dynamic program (V, Q, T) and the heuristic reference policies
  metrics.py          per-episode scoring: regret and its measure / stop / choice decomposition
  evaluate.py         offline report over one or more run logs (python -m voi_bench.evaluate)
  baselines.py        reference policies on a task file (python -m voi_bench.baselines)
  env.py, render.py   measurement environment; task -> prompt text
  agent.py, providers.py, python_tool.py, resources.py   LLM agent loop, API clients, Python tool, budgets
  run.py, experiment.py   command-line runner (python -m voi_bench.run)
  backends/tinker_backend.py   sampling through Tinker (distillation experiment)
data/                 task sets (section 1)
skills/               skill conditions; skills/README.md describes each
  blind/<condition>/skill.md   the files the runs used
  sources/            researcher brief, Wikipedia texts for the textbook skill, expert-procedure code
logs/
  runs_llm.tar.xz             original-harness runs (logs/runs/llm/)
  runs_llm_v2b.tar.xz         v2b-harness runs (logs/runs/llm_v2b/)
  runs_tinker_distill.tar.xz  distillation experiment (logs/runs/tinker_distill/)
  bundles/            researcher-skill runs and the GLM / Kimi grid, as summary tables
analysis/             stage 1 (scoring) and stage 2 (figure) scripts, reproduce.py, glm_kimi_results.py
results/              reference result tables (section 5); coauthor/: appendix-table sources
paper/                main.tex, appendix_skills.tex, references.bib, figs/, tables/
scripts/
  openrouter_run.sh   agent launcher used for all API runs
  skills/             generation of the model-written, learned, ablation and rewritten skills
  distill/            on-policy distillation (section 8)
configs/distill/      distillation configs and frozen data manifests
slurm/distill/        SLURM wrappers for the distillation steps
tests/                pytest suite
```

Run directories under `logs/runs/` (each holds `<model>/<condition>/eval_hard200.jsonl`; `_rep2`, `_rep3`
are repetitions of the same cells):

| Directory | Contents |
|---|---|
| `llm/skills`, `llm/skills_rep2` | original harness, no-skill runs of every model |
| `llm/skills_blind{,_rep2,_rep3}` | original harness, skill conditions |
| `llm_v2b/models_none`, `llm_v2b/skills_blind{,_rep2,_rep3}`, `llm_v2b/grid_fill{,_rep2}`, `llm_v2b/parley` | v2b harness, the 7-model grid (`parley`: GPT-6.2 Sol) |
| `llm_v2b/researcher_rep3`, `llm_v2b/researcher_rep4` | v2b harness, researchers' advice runs 3-4 (runs 1-2 are in `bundles/`) |
| `llm_v2b/ablation{,_rep2,_rep3}` | single-section ablation, Claude Haiku 5.5 |
| `llm_v2b/form{,_rep2,_rep3}` | content-vs-form rewrites, Claude Haiku 5.5 |
| `llm_v2b/abstract{,_rep2,_rep3}` | abstract framing (no chemistry words), Claude Haiku 5.5 |
| `tinker_distill/` | distillation data, training records and evaluation episodes |

A directory named `<condition>_rest` holds the remainder of an interrupted run of the same cell; the analysis
merges it with `<condition>`.

---

## 7. Data and log formats

**Task** (`voi_bench.schema.Task`, one JSON object per line):

```
task_id, group_id, family, split, framing, budget
candidates        list of {id, name, support (uptake hypotheses), probs, kind, sources, obs, params}
conditions        null, or measurable pressures, e.g. ["0.4 mbar", "150 mbar", "1 bar"]
target_condition  the pressure whose uptake is the payoff (isotherm tasks)
joint             joint prior for linked-error tasks
context           application text and linked groups (rendered into the prompt)
true_values, true_hypothesis   hidden from the agent; used by the environment
oracle            hidden; precomputed q-values, available VOI, best measurement, heuristic picks
meta              hard_kind (lookahead_first, lookahead_stop, linked_first, linked_choice), costs, noise, ...
```

Only `render_prompt(task)` and the environment's replies reach the agent.

**Episode log** (one JSON object per line of `<set>.jsonl`): `task_id`, `agent`, `model`, `status`
(`completed`, `time_limit`, `token_limit`, `api_error`, ...), `actions` (each measurement and its observed value,
then the choice), `reward`, `cost`, `turns` (the full transcript: model replies, tool calls and tool results),
`system_prompt` (including the skill text), `skills`, `python_calls`, `token_usage`, `estimated_cost_usd`,
`model_settings`, `versions`, `seed`, `run_id`. Scoring needs only `task_id`, `status` and `actions`.

**Results tables** (`results/*.txt`) are plain text written by the stage 1 scripts; the `.csv` files hold the
same numbers in machine-readable form (one row per model × condition: normalized regret, its components and
paired differences vs no skill with CI bounds).

**Bundles** (`logs/bundles/`): `researcher_20261208` and `researcher_20261209_rep2` hold the per-task scores of
Claude Haiku 5.5 runs with the researchers' advice and its controls (runs 1-2), in the format read by
`analysis/skill_table.py`; `glm_kimi_grid_20261210` holds the GLM and Kimi runs (one per condition) used for the GLM column and four Kimi cells of the appendix grid, verified offline by `python analysis/glm_kimi_results.py --verify`.

---

## 8. Skill distillation (Tinker)

The post-training experiment (Figure 4) trains the skill into an open model (Inkling-Small via the Tinker API) by on-policy
distillation: the student (LoRA, no skill in the prompt) samples episodes, and the frozen base model with the
skill in its prompt scores the student's tokens; the loss is the per-token reverse KL. Controls: the same training
with the generic advice in the teacher's prompt, and with no skill in the teacher's prompt.

**Needs Tinker access (`TINKER_API_KEY`, read from `~/.config/tinker/api_key` or `$TINKER_API_KEY_FILE`) and
costs money** (each training run is capped by `max_usd` in its config, $12 for the paper's runs).
Install `pip install -e ".[agents,distill]"`.

```bash
# 1. fresh tasks, split train / val / test disjoint by content (local CPU; checksums in configs/distill/frozen/)
python scripts/distill/make_data.py --out logs/runs/tinker_distill/data --seed-main 20261209 --seed-hard 20261210 \
  --scale 0.12 --n-plan 200 --n-shared 200 --shards 16
python scripts/distill/make_heldout_kinds.py --run logs/runs/tinker_distill
# 2. train (one config per arm and seed: opd_lfr3_s36*, opd_placebo_s36_seed*, opd_control_s36)
python scripts/distill/train_opd.py --config configs/distill/opd_skill_s36.json
# 3. evaluate a checkpoint, the base model, or the base model with the skill in the prompt
python scripts/distill/run_eval.py --config configs/distill/inference.json --tasks <set.jsonl.gz> \
  --task-ids-file <roster> --out <out.jsonl> [--skill skills/blind/learned_feedback_r3/skill.md] [--model-path tinker://...]
# 4. collect everything into results/distill.json (offline; part of analysis/reproduce.py)
python scripts/distill/collect_results.py
```

`slurm/distill/*.sbatch` wrap steps 1-3 for a SLURM cluster. Pre-registered plans are in
`configs/distill/frozen/`. The bundled `logs/runs/tinker_distill/` contains the data splits, training metrics,
selected checkpoints, and every evaluation episode, so step 4 and the figure run offline.

---

## 9. What is not included

- No script writes the hand-assembled appendix tables (`tab:grid`, `tab:exploratory`). Their sources are listed per
  cell in `results/coauthor/skill_results_reconciliation.csv`, and their re-verification status is in section 5.
- The original-harness GLM-5.4 no-skill run (the GLM reference, 0.473) is not among the bundled logs.
- Logs for `eval_test300` are not bundled. The reference tables' `eval_test300` blocks cannot be regenerated.
- The script that drew `eval_hard200` (100 `hard_plan` + 100 `hard_shared` from `hard_test`) and `eval_test300`
  from the larger sets is not included. The sets themselves are.
- The GCMC and MLIP simulation jobs that produced `data/real/gcmc_*.json` are not included. Their outputs are.
- Runs of conditions not reported in the paper are not included. The raw researcher responses are not included
  either; only the distilled researcher skill is.
