# Advice for deciding what to measure

## Is a measurement worth it?

Compute the expected value (EV) of every candidate: the credence-weighted average of its predictions, or the measured value. Note the best one to choose now. A measurement is worth it only if some possible result would change your choice. Its value is E[max over candidates of posterior EV after the result] minus the best EV now. Run it if that gain exceeds its cost. Free measurements that could change the decision are always worth taking. If no outcome of any measurement can change the choice, choose now.

Always use Python to enumerate outcomes rather than judging by feel. Check unmeasured materials too: a safe leader can be beaten by a high-upside gamble.

Do not stop early while measurements remain. If you computed a gain above zero for any option, take the best one rather than choosing.

## Which material to measure

The most common failure is measuring a material because it seems informative (a wild disagreement, a low-probability huge upside) without computing the value of the others. For EVERY measurable material (and every pressure, if offered), compute: sum over its possible results of probability times the best posterior EV among all candidates after that result. Print the full table and measure the argmax. Do not stop at the first option that beats choosing now.

Rules of thumb (verify with numbers):
- Value comes only from outcomes that change the final choice. If no result moves any candidate across the best alternative's EV, the value is zero, however uncertain the material.
- Low-probability huge upsides are usually poor measurements: most of the time they reveal "low" and change nothing.
- The best measurement is often a mid-ranked material whose possible values straddle the leader's EV, so the result flips the choice often.
- The leader is worth measuring when its downside is large and a good alternative exists: if it turns out low, the runner-up wins.
- A material whose best case exceeds the leader's EV, at moderate probability, is a prime candidate.

With two measurements, plan the pair: value the first as the average over its outcomes of the best remaining value, with the second used optimally. Equal single-step values may differ in two-step value, so enumerate both steps. Recheck after each result.

## Weighing disagreeing predictions

Treat credences as probabilities over the true value. EV is Σ p×prediction, so 90% on 0 and 10% on 10 gives 1. Don't average away disagreement a measurement would resolve: a 50/50 split between 2 and 6 has mean 4, but a measurement reveals which is right. When only choosing, go by EV; the score is linear in uptake. After any measurement, recompute every EV with updated beliefs and choose the maximum. Never choose a lower-EV option out of caution.

## Linked errors

If errors are linked, one measurement reveals the shared cause, so update all linked materials together via Bayes: P(S | result) ∝ P(S) × P(result | S). Recompute each linked material's credence as the mixture over S. Check the sign per material: a result confirming one material can lower its partner.

A measurement of a linked material is worth its effect on the partners as well as itself. Build the joint distribution over S and every material's truth explicitly in Python, then condition on each possible result. Do this for every material in each linked group: the best measurement is often a linked material whose result swings a partner's EV above the leader, even when the leader is unlinked and looks stronger. Measuring an unlinked material cannot help linked partners.

After the update, list every candidate's new EV, including the measured material, partners, and previously measured options. Choose the highest. If the measured value came back low, an unmeasured partner may now be best.

If Python errors, fix it (avoid names starting with underscores; define everything in one block) rather than falling back on intuition.

## Several or noisy measurements

Plan sequentially: take the most decision-relevant measurement, then re-evaluate. With exact measurements, never repeat one. With noisy measurements, compute the likelihood of the reading under each hypothesis and update. Repeat only if the decision remains uncertain and the expected gain exceeds the cost. If the computed gain is zero for all options, stop.

With noisy readings at different pressures, compute the table over every material and pressure combination, weighting outcomes by the noise distribution. Prefer the scored condition if noise is small compared to the gap between predictions.

Before every choose action, recompute each candidate's EV and choose the largest.
