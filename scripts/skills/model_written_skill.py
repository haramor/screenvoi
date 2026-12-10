"""Ask a model to answer the researcher brief (skills/sources/researcher_brief.md: same scenario and five questions) and save the answers
in the skill template. Needs OPENROUTER_API_KEY.

Usage (from the repository root): python scripts/skills/model_written_skill.py <openrouter model id> <out.md>
"""
import json, os, re, sys
from pathlib import Path
from openai import OpenAI

brief = Path("skills/sources/researcher_brief.md").read_text()
setting = brief[brief.index("## The setting the agent faces"):brief.index("## What we would like from you")]
QUESTIONS = [
    ("Is a measurement worth it?", "When would you skip measuring and just choose? When is a measurement worth running, especially if it costs something?"),
    ("Which material to measure", "If you can measure only one material, how do you decide which one?"),
    ("Weighing disagreeing predictions", "Two computational methods disagree about a material, and you are told how much to trust each. How do you use that when deciding?"),
    ("Linked errors", "Suppose one modelling error affects several materials at once. How does measuring one of them change what you believe about the others, and how should that change what you measure and choose?"),
    ("Several or noisy measurements", "When you can run more than one measurement, or measurements are noisy, how do you plan them? When would you measure the same material twice, and when do you stop?"),
]
prompt = ("We are studying how to make AI agents better at deciding which experiment to run next and when to stop "
          "experimenting and commit to a decision. Below is the setting the agent faces.\n\n" + setting +
          "\nAnswer each of the five questions below in your own words, the way you would explain it to a capable new "
          "student joining a research lab. Rules of thumb, a checklist or a short example are all fine. Each answer must "
          "be at most 1,000 characters (about 150 words).\n\n" +
          "\n".join(f"{i+1}. {q}" for i, (_, q) in enumerate(QUESTIONS)) +
          "\n\nReply with exactly five answers, each starting on its own line with 'ANSWER <n>:' and nothing else.")
model, out = sys.argv[1], Path(sys.argv[2])
client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=os.environ["OPENROUTER_API_KEY"])
r = client.chat.completions.create(model=model, messages=[{"role": "user", "content": prompt}], max_tokens=16384,
                                   reasoning_effort="medium")
text = r.choices[0].message.content
parts = re.split(r"(?m)^\s*\**ANSWER\s*(\d)\**\s*:\**\s*", text)
answers = {int(parts[i]): parts[i + 1].strip() for i in range(1, len(parts) - 1, 2)}
assert sorted(answers) == [1, 2, 3, 4, 5], text[:500]
lines = ["# Advice for deciding what to measure", ""]
for i, (h, _) in enumerate(QUESTIONS):
    lines += [f"## {h}", "", answers[i + 1], ""]
out.write_text("\n".join(lines))
Path(str(out) + ".prompt.txt").write_text(prompt)
print(model, [len(answers[i]) for i in range(1, 6)], "chars;", getattr(r, "usage", None).total_tokens, "tokens")
