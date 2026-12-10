"""Regenerate every result table and paper figure from the bundled episode logs (no API calls).

Usage (from the repository root, after `make logs` has unpacked logs/*.tar.xz):
  python analysis/reproduce.py              # score the logs, then draw the figures
  python analysis/reproduce.py --figures    # draw the figures from the tables already in results/
  python analysis/reproduce.py --only skill_grid_mean baselines

Step 1 (scoring) rescores the logs with voi_bench and writes the tables in results/.
Step 2 (figures) reads only results/ and writes paper/figs/*.pdf and results/tables/skill_grid.tex.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = "logs/runs"
V2B = [f"{RUNS}/llm_v2b/{r}" for r in ("skills_blind", "skills_blind_rep2", "skills_blind_rep3")]
ORIGINAL = [f"{RUNS}/llm/{r}" for r in ("skills_blind", "skills_blind_rep2", "skills_blind_rep3")]
ABSTRACT = [f"{RUNS}/llm_v2b/{r}" for r in ("abstract", "abstract_rep2", "abstract_rep3")]
ABLATION = V2B + [f"{RUNS}/llm_v2b/{r}" for r in ("ablation", "ablation_rep2", "ablation_rep3")]
SECTIONS = ",".join(f"ablation_agent_specific__s{k}" for k in range(1, 6))

# (name, list of commands, output file for their concatenated stdout or None)
SCORING = [
    ("skill_grid_v2b", [["analysis/skill_grid_all_models.py", "--harness", "v2b", "--out-stem", "results/skill_grid_v2b"]], None),
    ("skill_grid_all", [["analysis/skill_grid_all_models.py", "--harness", "all", "--out-stem", "results/skill_grid_all"]], None),
    ("skill_grid_mean", [["analysis/skill_grid_mean.py", "--out-stem", "results/skill_grid_mean"]], None),
    ("baselines", [["analysis/baselines_hard200.py"]], "results/baselines_hard200.txt"),
    ("python_tool_usage", [["analysis/python_tool_usage.py", "--out", "results/python_tool_usage.txt"]], None),
    ("skill_table_original_harness_haiku",
     [["analysis/skill_table.py", *ORIGINAL, "--models", "claude-haiku-5.5",
       "--sets", "eval_hard200", "--by", "hard_kind", "--components"]], "results/skill_table_original_harness_haiku.txt"),
    ("skill_table_original_harness_sonnet",
     [["analysis/skill_table.py", *ORIGINAL, "--models", "claude-sonnet-5.5",
       "--sets", "eval_hard200", "--by", "hard_kind", "--components"]], "results/skill_table_original_harness_sonnet.txt"),
    ("skill_table_haiku_v2b",
     [["analysis/skill_table.py", *V2B, "--models", "claude-haiku-5.5", "--sets", "eval_hard200",
       "--by", "hard_kind", "--components"]],
     "results/skill_table_haiku_v2b.txt"),
    ("skill_table_haiku_abstract",
     [["analysis/skill_table.py", *ABSTRACT, "--models", "claude-haiku-5.5", "--sets", "eval_hard200",
       "--by", "hard_kind", "--components"]],
     "results/skill_table_haiku_abstract.txt"),
    ("framing_sci_vs_abstract",
     [["analysis/compare_roots.py", "--a", ",".join(V2B), "--b", ",".join(ABSTRACT), "--label-a", "sci",
       "--label-b", "abs", "--sets", "eval_hard200",
       "--conds", "placebo,expert_procedure,model_gpt-6.2-sol,learned_feedback_r3"]],
     "results/framing_sci_vs_abstract.txt"),
    ("ablation_single_section",
     [["analysis/ablation_table.py", *ABLATION, "--sources", "agent_specific"],
      ["analysis/skill_table.py", *ABLATION, "--models", "claude-haiku-5.5", "--sets", "eval_hard200",
       "--conds", f"agent_specific,placebo,{SECTIONS}", "--components"]],
     "results/ablation_single_section.txt"),
    ("form_vs_content", [["analysis/form_table.py"]], "results/form_vs_content.txt"),
    ("distill", [["scripts/distill/collect_results.py"]], None),
]
FIGURES = [
    ("fig1_overview", [["analysis/fig1_overview.py"]], None),
    ("fig_discovery", [["analysis/fig_discovery.py"]], None),
    ("fig_distill", [["analysis/fig_distill.py"]], None),
    ("fig_ablation", [["analysis/fig_ablation.py"]], None),
    ("fig_form_content", [["analysis/fig_form_content.py"]], None),
    ("fig_kinds_chemistry", [["analysis/fig_kinds_chemistry.py"]], None),
]


def run(name, cmds, out):
    t0 = time.time()
    chunks = []
    for cmd in cmds:
        p = subprocess.run([sys.executable, *cmd], cwd=ROOT, capture_output=True, text=True)
        if p.returncode != 0:
            sys.stderr.write(p.stdout + p.stderr)
            raise SystemExit(f"{name}: {' '.join(cmd)} failed")
        chunks.append(p.stdout)
    if out:
        (ROOT / out).write_text("\n".join(chunks))
    print(f"{name:30s} {time.time() - t0:7.1f} s" + (f"  -> {out}" if out else ""), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--figures", action="store_true", help="skip scoring; draw figures from results/")
    ap.add_argument("--only", nargs="*", help="run only these steps (names as printed)")
    a = ap.parse_args()
    if not a.figures and not (ROOT / RUNS).is_dir():
        raise SystemExit(f"{RUNS}/ not found: run `make logs` first to unpack the episode logs")
    (ROOT / "results" / "tables").mkdir(parents=True, exist_ok=True)
    steps = ([] if a.figures else SCORING) + FIGURES
    t0 = time.time()
    for name, cmds, out in steps:
        if a.only and name not in a.only:
            continue
        run(name, cmds, out)
    print(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
