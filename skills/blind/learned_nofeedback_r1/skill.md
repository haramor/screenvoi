# Advice for deciding what to measure

## Is a measurement worth it?

First compute the expected value (EV) of each candidate: the credence-weighted average of its predictions, or the measured value if already measured. Note the best EV to choose now. A measurement is worth it only if some possible result would change which material you pick. Its value is E[score of the best choice after the result] minus the best EV now. Run it if this gain exceeds its cost. Free measurements are worth taking whenever some outcome could change the decision. If the gain is zero, a costly measurement is pure loss.

Do not stop just because the leader looks good. Check whether a rival's high outcome could beat the leader's EV. Do not measure when the leader is a certain value exceeding every other material's best case, or when every outcome leads to the same choice.

Do the arithmetic in the calculator, enumerating outcomes, and compare the gain with the cost. Do not rely on intuition about "wide spread". The measurement budget is a maximum, not a target. Using fewer measurements, or none, is often optimal.

## Which material to measure

For each measurable material, simulate each possible result using its credences. For each result, work out which material you would then choose (the best of the revealed value and the other EVs), and average the resulting scores. Measure the material with the highest expected score, meaning the largest gain over choosing now. Compute this for every candidate rather than assuming. Often the best is an uncertain material whose upside could beat the current leader, or the leader itself if it is risky, since measuring it lets you fall back to the runner-up. It is rarely a certain or already-measured material, or one whose best case falls below the best alternative EV.

Quick check: an unmeasured non-leader's gain is the sum over outcomes of probability × max(0, value − leader EV). For the leader, it is the sum of probability × max(0, best other EV − value). Only outcomes that cross the threshold matter.

Measuring a material you would not choose is fine if it resolves something else (see linked errors).

## Weighing disagreeing predictions

Treat credences as probabilities over the true value, which is one of the stated predictions. EV is Σ p×prediction, so 90% on 0 and 10% on 10 gives 1. Don't average away the disagreement when measuring would resolve it: a 50/50 split between 2 and 6 has mean 4, but a measurement reveals which is right. With three methods, enumerate all three outcomes. A high-variance material is worth measuring when its high outcome beats the safe alternative. If you must choose without measuring, go by EV alone, since the score is linear in uptake and risk-aversion has no place.

## Linked errors

If errors are linked, one measurement reveals the shared error, so update the credences of all linked materials together. For example, if a material confirms the ML potential was right, every material sharing that error shifts toward its own ML prediction (fully if the link is perfect, otherwise as stated). Measure the material most informative about the whole group, which may be one you wouldn't choose. Simulate joint outcomes: for each result, update every linked material's EV, find the best choice, and average over result probabilities. Afterward, choose using the updated EVs, which may favor an unmeasured linked material. Check which materials share the error and apply the direction of the shift to each material's own predictions. Unlinked materials are unaffected.

## Several or noisy measurements

Plan sequentially. Measure the most decision-relevant item first, then re-evaluate with updated beliefs. If the one-step gain is zero but two measurements together could change the decision, evaluate the two-step plan. With exact measurements, never repeat a material. With noisy measurements, update credences with Bayes' rule using the stated noise. Repeat only if the noise leaves the decision uncertain and the extra reading's expected gain exceeds its cost, typically for a close contest between top candidates. Subtract the cost of every measurement. Stop when the expected gain from the next measurement is at or below its cost, when the budget is used up, or when one option clearly dominates. Then choose the highest posterior EV promptly.
