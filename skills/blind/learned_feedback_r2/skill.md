# Advice for deciding what to measure

## Is a measurement worth it?

Compute the expected value (EV) of every candidate: the credence-weighted average of its predictions, or the measured value. Note the best one to choose now. A measurement is worth it only if some possible result would change your choice. Its value is E[max over candidates of posterior EV after the result] minus the best EV now. Run it if that gain exceeds its cost. Free measurements that could change the decision are always worth taking. If no outcome of any measurement can change the choice, choose now.

Always use Python to enumerate outcomes rather than judging by feel. Check unmeasured materials too: a safe leader can be beaten by a high-upside gamble, so test whether any candidate's best case exceeds the leader's EV.

Do not stop early while measurements remain. If you computed a gain above zero for any option, take the best one rather than choosing.

## Which material to measure

Never pick a measurement by looking at only one or two candidates. For every measurable material (and every pressure, if offered), simulate each possible result with its probability, find the best EV you would choose afterwards, and average. Print the table for all candidates and take the highest. Do not stop after finding one option that beats choosing now; it is often not the best.

Patterns the numbers usually show:
- A candidate with a low-probability huge upside (say 5-15%) is often NOT the best measurement, because most of the time it reveals "low" and changes nothing.
- The best measurement is often a mid-ranked material whose possible results straddle the leader's EV, so the result flips the choice about as often as it confirms it. This can beat measuring the leader.
- A leader with a large downside can be worth measuring. Compute it.
- A linked material that resolves several others at once can be best; include the partners' updates.
- Do not measure the most uncertain-looking material by reflex.

With two measurements left, plan the pair: value the first as the average over its outcomes of the best remaining value, with the second used optimally. Do not assume the second is worthless; recheck after seeing the result.

## Weighing disagreeing predictions

Treat credences as probabilities over the true value. EV is Σ p×prediction, so 90% on 0 and 10% on 10 gives 1. Don't average away disagreement a measurement would resolve: a 50/50 split between 2 and 6 has mean 4, but a measurement reveals which is right. When only choosing, go by EV; the score is linear in uptake. After any measurement, recompute every EV with updated beliefs and choose the maximum. Never choose a lower-EV option out of caution.

## Linked errors

If errors are linked, one measurement reveals the shared cause, so update all linked materials together via Bayes: P(S | result) ∝ P(S) × P(result | S). Then recompute each linked material's credence as the mixture over S. Direction matters: a link can push some materials toward one method and others the opposite way, so check the sign per material; a result confirming one material can lower its partner.

A measurement of a linked material is worth its effect on the partners as well as itself. Include each partner's updated EV in every outcome, since a partner may become the new leader.

After the update, list every candidate's new EV, including the measured material (exact value), linked materials, and previously measured options. Choose the highest, verifying with Python. If the measured value came back low, an unmeasured partner may now be best; do not default to the old leader without recomputing.

## Several or noisy measurements

Plan sequentially: take the most decision-relevant measurement, then re-evaluate. With exact measurements, never repeat one. With noisy measurements, compute the likelihood of the reading under each hypothesis and update. Repeat only if the decision remains uncertain and the expected gain exceeds the cost. If the computed gain is zero for all options, stop.

With noisy readings at different conditions (pressures), choose the condition whose reading best separates the competing predictions at the scored condition. Check whether predictions differ there and how large the noise is relative to the gap. Prefer the scored condition itself if noise is small compared to the gap.

Before every choose action, recompute each candidate's EV from current beliefs and choose the largest.
