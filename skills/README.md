# Skills

A skill is a markdown file placed in the agent's prompt before the task. Each condition has two identical copies:

- `skills/<condition>.md`: the readable copy, named by condition.
- `skills/blind/<condition>/skill.md`: the copy the runs used. The harness shows the model the skill's file name
  (`<skill name="...">`), so every condition uses the same name, `skill.md`, and the model cannot read the
  condition from it.

Pass a skill to the harness with `--skill skills/blind/<condition>/skill.md`. The no-skill condition (`none`) has no file.

| Condition | Paper label | File(s) | How it was made |
|---|---|---|---|
| `placebo` | Generic advice | `placebo.md` | Generic guidance under the same five headings as the other skills, with no task-specific method (479 words). |
| `textbook` | Textbook | `textbook.md` | Verbatim excerpts from 8 Wikipedia articles; the article texts are in `sources/wikipedia_api/`. |
| `researcher` | Researchers' advice | `researcher.md` | Distilled from written answers by 10 student researchers to `sources/researcher_brief.md`. |
| `model_gpt-6.2-sol`, `model_claude-sonnet-5.5`, `model_gemini-4-hydrogen` | Written by GPT / Sonnet / Gemini | `model_*.md`, prompt in `model_*.md.prompt.txt` | Each model answered the same brief: `scripts/skills/model_written_skill.py`. |
| `agent_specific` | Agent-specific | `agent_specific.md` | Written by the authors for this benchmark (495 words, five sections). |
| `expert_procedure` | Expert procedure | `expert_procedure.md` | Python implementation of the exact recursive value calculation, with instructions for encoding beliefs. The embedded code is also in `sources/expert_procedure_code.py`. |
| `learned_feedback_r1..r3` | Learned from feedback (r3) | `blind/learned_feedback_r<k>/` | Claude Sonnet 5.5 revised the Sonnet-written skill over three rounds, each time seeing Claude Haiku 5.5's scored episodes on a feedback set disjoint from the evaluation sets: `scripts/skills/learn_skill.py`. Each round's folder holds the writer prompt (`prompt.txt`) and the raw response (`response.json`). |
| `learned_tasksonly_r3` | Not reported in the paper | `blind/learned_tasksonly_r3/` | Exploratory variant run only in the GLM/Kimi bundle (`logs/bundles/glm_kimi_grid_20261210`). |
| `learned_nofeedback_r1..r3` | Rewritten, no feedback (r3) | `blind/learned_nofeedback_r<k>/` | Same writer and rounds without the episodes (control). |
| `ablation_agent_specific__s1..s5` | Single-section ablation | `blind/ablation_agent_specific__s<k>/` | The title and exactly one of the five sections of `agent_specific.md`: `scripts/skills/make_section_ablation.py`. |
| `form_agent_specific_principles` | Agent-specific rewritten as principles | `form_agent_specific_principles.md` (+ `.prompt.txt`, `.fidelity.txt`) | Rewritten by Claude Sonnet 5.5 and checked for added or dropped advice by GPT-6.2: `scripts/skills/form_rewrite.py`. |
| `form_researcher_steps` | Researchers' advice rewritten as steps | `form_researcher_steps.md` (+ `.prompt.txt`, `.fidelity.txt`) | As above. |
