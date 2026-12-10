# Help us teach an AI agent to decide what to measure

*About 30 minutes. Thank you!*

We are studying how to make AI agents better at a basic part of scientific work: deciding **which experiment
to run next, and when to stop experimenting and commit**. We want to learn which kind of advice actually helps
an agent: advice from working scientists like you, from textbooks, from engineers who tune agents, or from
the agent itself. Your piece of writing (a "skill") will be given to AI agents, and we will measure exactly
how much it changes their decisions.

## The setting the agent faces

The agent must recommend **one porous material for capturing CO₂**. Its score is the true CO₂ uptake of the
material it picks (higher is better). For each candidate it is told what is known:

- some materials were already **measured** (the value is known);
- for others, **two or three computational methods disagree** (for example a GCMC simulation and a
  machine-learned potential), and the agent is told how much to trust each method;
- sometimes the errors are **linked**: one modelling error affects several materials at once, so learning the
  truth about one material tells you something about the others.

Before choosing, the agent may run a small number of **measurements** (usually 1–3). A measurement reveals a
material's true uptake, sometimes with noise. Sometimes measurements are free; sometimes each one costs
something, which is subtracted from the score. The agent may also choose without measuring.

Here is a real example of what the agent sees:

> What is currently known (these probabilities are calibrated and correct):
> - Material MX-201: predictions differ: GCMC simulation with the UFF force field predicts 2 mmol/g; a
>   machine-learned interatomic potential predicts 6 mmol/g. Your credence that each method is the right one for
>   this material: 50% / 50%.
> - Material QZ-317: uptake has already been measured experimentally: 1 mmol/g.
> - Material KR-452: predictions differ: GCMC with a generic force field predicts 0 mmol/g; GCMC with
>   DFT-derived charges predicts 10 mmol/g. Credence: 90% / 10%.
>
> Before choosing, you may run up to 1 measurement. Each measurement returns the exact true value.
> Measurements are free. Your score is the true uptake of the material you choose.

The agent has two actions, `measure(material)` and `choose(material)`, and a Python calculator.

## What we would like from you

Answer five short questions **in your own words, about 150 words each**, the way you would explain it to a
capable new student joining your lab. Draw on your own research experience; rules of thumb, a checklist or a
short example are all fine. Please **don't** use AI tools to write or polish your answers, and don't look up
this project's code or data: we want your advice.

1. **Is a measurement worth it?** When would you skip measuring and just choose? When is a measurement worth
   running, especially if it costs something?
2. **Which material to measure.** If you can measure only one material, how do you decide which one?
3. **Weighing disagreeing predictions.** Two computational methods disagree about a material, and you are told
   how much to trust each. How do you use that when deciding?
4. **Linked errors.** Suppose one modelling error affects several materials at once. How does measuring one of
   them change what you believe about the others, and how should that change what you measure and choose?
5. **Several or noisy measurements.** When you can run more than one measurement, or measurements are noisy,
   how do you plan them? When would you measure the same material twice, and when do you stop?
6. *(Optional)* **Other advice.** Anything else a new lab member should know about this kind of decision?

**How your answers are used.** Your answers are assembled **verbatim** into one skill, under these headings in
this order; the only change we make is removing names or identifying details. Skills from textbooks, from
agent engineers and from AI models fill the same headings, so the sources differ only in what they say.

## A few questions about you (for the analysis only)

1. Your field and career stage (e.g. "chemistry PhD student, 3rd year").
2. How much experience do you have with: experimental lab work / computational simulation /
   statistics, probability or decision theory / machine learning? (none, some, a lot)
3. Roughly how long did writing this take?

## Consent

Your skill will be used to run AI agents on our benchmark, and we would like to **release the text with our
paper** (credited by name, or anonymously: your choice). Tell us which you prefer. You can withdraw it at any
time before publication.

**Please send it back by: ______** (to ______).
