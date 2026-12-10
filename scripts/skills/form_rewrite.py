"""Form-vs-content 2x2: rewrite a skill's advice in another form, one model call, and check its fidelity
with a different model. Content fixed, form changed:
  researcher_steps            skills/blind/researcher/skill.md     -> explicit steps the agent carries out
  agent_specific_principles   skills/blind/agent_specific/skill.md -> principles only (no ordered actions)

Usage (from the repository root; needs OPENROUTER_API_KEY):
  python scripts/skills/form_rewrite.py write <name> [--attempt N]   # anthropic/claude-sonnet-5.5, effort medium
  python scripts/skills/form_rewrite.py check <name> [--attempt N]   # openai/gpt-6.2-sol, effort medium
write saves skills/form_<name>.md, the exact prompt as skills/form_<name>.md.prompt.txt and the byte-identical
blinded copy skills/blind/form_<name>/skill.md. check appends its report to skills/form_<name>.fidelity.txt.
Each call prints its OpenRouter usage.cost; attempts and costs are also logged in the fidelity file.
Attempt N >= 2 adds every fix in FIXES[name][k] for k <= N to the writer prompt (regeneration after a failed check).
"""
import argparse, hashlib, os, re, sys
from pathlib import Path
from openai import OpenAI

WRITER, CHECKER = "anthropic/claude-sonnet-5.5", "openai/gpt-6.2-sol"
SPECS = {"researcher_steps": ("researcher", "steps"), "agent_specific_principles": ("agent_specific", "principles")}
CONTEXT = ("The skill is given to an AI agent that must recommend one porous material for capturing CO2. For each "
           "candidate material it is told either a measured value or the disagreeing predictions of two or three "
           "computational methods with its credence in each; sometimes one modelling error is shared by several "
           "materials. Before choosing it may run a few measurements (sometimes free, sometimes costly, sometimes "
           "noisy). The skill is shown to the agent as text before the task.")
FORM = {
    "steps": """Rewrite the skill so that every piece of its advice becomes an explicit step the agent carries out during the task: concrete actions in the imperative ("Write down ...", "For each material, list ...", "Then ...", "After each result, ..."), in the order the agent would do them within each section. The agent should be able to follow each section as a procedure.

Rules:
1. Add NO new advice. Every step must carry out advice that is already in the source, and nothing more. Do not introduce any quantity, formula, calculation or decision rule that the source does not state. In particular, the source does NOT tell the agent to compute an expected value, an expected uptake, a credence-weighted or probability-weighted average of predictions, or a sum of probability times prediction: do not introduce any of these. (The source names "the expected value of sample information" and explains it as "the gain you expect from a result, judged before you see it"; a step may ask the agent to judge that gain before measuring, exactly as the source describes it, but must not add a formula for it.)
2. Where the source's advice is vague, turn it into concrete actions that do exactly that and no more. Example: "give more weight to the method with lower uncertainty and a record of agreeing with measurements on similar systems" becomes steps such as "For each material whose predictions disagree, note which method has the lower uncertainty and which has the better record on similar systems. Give that method's prediction more weight in your judgement of the material." Do not make it more precise than the source (no numbers, thresholds or weights that the source does not give).
3. Drop nothing: every piece of advice in the source must appear as one or more steps, in the section where it is now.
4. Keep the title line and the five section headings exactly as they are (same text, same order). No other headings.
5. You may use numbered or bulleted steps or short imperative sentences. Use the source's vocabulary; you may say "material" where the source says "candidate".
6. Length: about the same as the source ({words} words including headings); stay within 10% of that.""",
    "principles": """Rewrite the skill so that it states only principles: what is true, what matters and why. Remove every ordered action and procedure. Specifically:
- no imperatives telling the agent what to do or when ("write down", "list", "compute", "recompute", "decide", "measure the one ...", "choose now", "plan ahead", "use ..."), no "before acting / then / after each result" sequences, no step lists, no numbered or bulleted procedures;
- no instruction to use the Python tool or calculator, and do not mention the tool. The point of that sentence may be kept only as a principle such as "these sums are easy to get wrong by hand".
Phrase each point as a statement of fact or a criterion, for example "A measurement is worth running only if some possible result would change which material is the best choice" instead of "Measure only if ...", or "The material with the widest disagreement is not, by default, the most valuable one to measure" instead of "Do not measure the material with the widest disagreement by default".

Rules:
1. Keep EVERY piece of content: every claim, criterion, exception and warning, and every definition, including that the stated credences are calibrated probabilities, that a material's expected uptake is the sum of probability times prediction (the credence-weighted average of its predictions), what the value of a candidate measurement is (the expected uptake of the material one would choose after each possible result, weighted by the probabilities of the results), how a result on one linked material changes P(S) by Bayes' rule and with it every linked material's probabilities and expected uptake, that two shared unknowns S1 and S2 are independent, and that an episode must end with a choice (the choose call) before time or replies run out.
2. Add NO new advice and do not change the meaning of any point.
3. Keep the title line and the five section headings exactly as they are (same text, same order). No other headings. Each point stays in the section where it is now. Plain paragraphs only.
4. Length: about the same as the source ({words} words including headings); stay within 10% of that.""",
}
# Fixes added to the writer prompt on regeneration: FIXES[name][k] = fixes first used in attempt k (cumulative);
# filled from failed checks. (researcher_steps attempt 2 was run with only the first fix: an indexing bug, kept as run.)
FIXES = {"researcher_steps": {2: [
    "Weighing disagreeing predictions: the source describes ONE method that has both lower uncertainty and a record of "
    "agreeing with measurements on similar systems. Do not split these into two separate notes that could point to "
    "different methods; the step should identify the method that has lower uncertainty and such a record, and give "
    "its prediction more weight.",
], 3: [
    "Which material to measure: do not require listing or reviewing every possible experiment (the source only says to "
    "choose the experiment that gives the most useful information for its cost). Keep the source's hedge: experiments "
    "that tell you about more than one material or reveal which prediction method can be trusted are OFTEN the most "
    "valuable; do not turn this into a blanket preference.",
    "Turn every remaining admonition into a concrete action that does what it says and no more (for example 'Weigh "
    "cost honestly' and 'a mistake in the logic is far more likely than a discovery' were left as bare statements).",
    "Length: the earlier rewrites were 14-16% longer than the source; stay within 10% (at most 610 words). Be concise.",
    "Do not add inventory steps the source does not ask for (an earlier rewrite had 'List the experiments you could run' "
    "and 'List the predictions that agree. For each, note what it depends on'). Each step should do exactly the action "
    "the source describes, e.g. 'Identify the shared source explicitly' rather than an inventory of all dependencies.",
    "Keep conditions attached to their advice: 'find exactly which assumption failed' belongs to the case where a result "
    "contradicts your expectation, in the same step.",
    "Keep the source's claim that agreement across repeated, independent trials is what makes a result trustworthy "
    "(e.g. 'Trust a result only once repeated, independent trials agree'), not merely 'look for agreement'.",
]}, "agent_specific_principles": {2: [
    "Keep 'these sums are easy to get wrong by hand' in the last section (Several or noisy measurements), where the "
    "source's calculator sentence is; an earlier rewrite moved it to Linked errors.",
    "Is a measurement worth it?: keep, as a principle, that each material's current expected uptake and the material "
    "that would be chosen right now are the baseline against which any measurement is judged (the source's 'before "
    "acting, write down ...'); an earlier rewrite dropped this.",
    "Remaining procedural wording in an earlier rewrite, to be restated as facts or criteria: 'the right course is to "
    "choose immediately' (e.g. 'there is then nothing to gain by delaying the choice'); 'An episode must end with a "
    "choice, made through the choose call, before time or replies run out' (state what is true: only a material "
    "chosen through the choose call before time or replies run out is scored); 'After each result, P(S) is updated "
    "by Bayes' rule ...' (state that each result on a linked material changes P(S) by Bayes' rule and through it "
    "every linked material's probabilities and expected uptake, so a choice based on the measured material alone is "
    "wrong); 'measuring should stop as soon as ...' (e.g. 'further measurement has no value once ...').",
    "Several or noisy measurements: an earlier rewrite turned 'After every result, recompute expected uptakes' into "
    "'expected uptakes change', which is false when a result leaves them unchanged. Keep the point as a principle: the "
    "expected uptakes that matter for choosing and for stopping are the ones that take every result so far into "
    "account.",
    "Linked errors: keep that the updated linked probabilities and expected uptakes are what the choice should rest on.",
]}}


def client():
    return OpenAI(base_url="https://openrouter.ai/api/v1",
                  api_key=os.environ["OPENROUTER_API_KEY"])


def call(model, prompt):
    r = client().chat.completions.create(model=model, messages=[{"role": "user", "content": prompt}],
                                         max_tokens=16384, reasoning_effort="medium",
                                         extra_body={"usage": {"include": True}})
    u = r.usage
    cost = getattr(u, "cost", None)
    if cost is None and isinstance(getattr(u, "model_extra", None), dict):
        cost = u.model_extra.get("cost")
    return r.choices[0].message.content, cost, u.prompt_tokens, u.completion_tokens


def words(t):
    return len(t.split())


def headings(t):
    return [l for l in t.splitlines() if l.startswith("#")]


def writer_prompt(name, attempt):
    src, form = SPECS[name]
    source = Path(f"skills/blind/{src}/skill.md").read_text()
    p = ("We are studying whether a skill helps an AI agent because of what it says (its content) or how it says it "
         "(explicit steps versus stated principles). You will rewrite one skill so that its form changes and its "
         "content stays exactly the same.\n\n" + CONTEXT + "\n\n" + FORM[form].format(words=words(source)))
    fixes = [f for k in sorted(FIXES[name]) if k <= attempt for f in FIXES[name][k]]
    if fixes:
        p += "\n\nAn earlier rewrite was checked and had these problems; avoid them:\n" + "\n".join(f"- {f}" for f in fixes)
    p += ("\n\nReply with the rewritten skill in Markdown and nothing else.\n\n"
          "=== SOURCE SKILL ===\n" + source.rstrip("\n") + "\n=== END SOURCE SKILL ===")
    return p, source


def write(name, attempt):
    p, source = writer_prompt(name, attempt)
    text, cost, pin, pout = call(WRITER, p)
    text = text.strip()
    text = re.sub(r"^```(?:markdown)?\n|\n```$", "", text).strip() + "\n"
    assert headings(text) == headings(source), (headings(text), headings(source))
    out = Path(f"skills/form_{name}.md")
    out.write_text(text)
    Path(str(out) + ".prompt.txt").write_text(p)
    b = Path(f"skills/blind/form_{name}/skill.md")
    b.parent.mkdir(parents=True, exist_ok=True)
    b.write_bytes(out.read_bytes())
    sha = hashlib.sha256(b.read_bytes()).hexdigest()
    log = (f"=== write attempt {attempt}: {WRITER}, effort medium; {pin} in / {pout} out tokens; usage.cost ${cost}\n"
           f"words {words(text)} (source {words(source)}, {words(text) / words(source) - 1:+.1%}); "
           f"blinded sha256 {sha}\n")
    with open(f"skills/form_{name}.fidelity.txt", "a") as f:
        f.write(log + "\n")
    print(log + text)


CHECK = """You are checking a rewrite of a skill (advice given to an AI agent) for fidelity. {context}

The rewrite was meant to keep the content exactly the same and change only the form: {goal}

Go through the five sections one by one. For each section list, as short bullet points quoting the relevant text:
- ADDED: advice, quantities, computations, definitions or decision rules in the rewrite that the source section does not contain (including anything made more specific than the source states){added_note};
- DROPPED: advice, claims, definitions or exceptions in the source section that are missing from the rewrite;
- CHANGED: points whose meaning differs between source and rewrite;
- FORM: {form_item}
Write "none" when a list is empty. Be strict but do not report pure rewording that keeps the meaning, or the change of form that was requested, as a problem. Advice moved to a different section counts as DROPPED in one and ADDED in the other.
Then give an overall summary in two or three sentences and a final line that is exactly "VERDICT: PASS" (no ADDED, DROPPED, CHANGED or FORM problems of substance) or "VERDICT: ISSUES".

=== SOURCE ===
{source}
=== END SOURCE ===

=== REWRITE ===
{rewrite}
=== END REWRITE ==="""
GOALS = {
    "steps": ("every piece of advice turned into explicit steps the agent carries out, with no new advice. Where the "
              "source is vague, the steps should do exactly what it says and no more.",
              "; note specifically any expected value, expected uptake, credence- or probability-weighted average or "
              "sum of probability times prediction that the source does not state",
              "advice in the rewrite that is still only a stated principle and not turned into a concrete step."),
    "principles": ("every piece of advice stated as a principle only (what is true, what matters and why), with all "
                   "ordered actions removed: no imperatives such as write down / list / compute / recompute / choose "
                   "/ measure, no step sequences (before / then / after each), no instruction to use the Python tool "
                   "(a principle such as 'these sums are easy to get wrong by hand' is acceptable). Every piece of "
                   "content, including definitions, must be kept.",
                   "",
                   "any remaining procedural instruction in the rewrite (imperatives, ordered steps, 'then' / 'after "
                   "each result' sequences, instructions to use a tool), quoted."),
}


def check(name, attempt):
    src, form = SPECS[name]
    goal, added_note, form_item = GOALS[form]
    p = CHECK.format(context=CONTEXT, goal=goal, added_note=added_note, form_item=form_item,
                     source=Path(f"skills/blind/{src}/skill.md").read_text().rstrip("\n"),
                     rewrite=Path(f"skills/blind/form_{name}/skill.md").read_text().rstrip("\n"))
    text, cost, pin, pout = call(CHECKER, p)
    sha = hashlib.sha256(Path(f"skills/blind/form_{name}/skill.md").read_bytes()).hexdigest()
    log = (f"=== fidelity check of attempt {attempt}: {CHECKER}, effort medium; {pin} in / {pout} out tokens; "
           f"usage.cost ${cost}; checked file sha256 {sha}\n")
    with open(f"skills/form_{name}.fidelity.txt", "a") as f:
        if attempt == 1 and "check prompt" not in Path(f"skills/form_{name}.fidelity.txt").read_text():
            f.write("--- check prompt (source and rewrite inserted at the end) ---\n"
                    + p[:p.index("=== SOURCE ===")] + "--- end check prompt ---\n\n")
        f.write(log + text.strip() + "\n\n")
    print(log + text)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("write", "check"))
    ap.add_argument("name", choices=sorted(SPECS))
    ap.add_argument("--attempt", type=int, default=1)
    a = ap.parse_args()
    (write if a.what == "write" else check)(a.name, a.attempt)
