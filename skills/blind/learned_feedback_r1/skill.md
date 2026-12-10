# Advice for deciding what to measure

## Is a measurement worth it?

First compute the expected value (EV) of every candidate: the credence-weighted average of its predictions, or the measured value. Note the best one to choose now. A measurement is worth it only if some possible result would change your choice. Its value is E[max over candidates of posterior EV after the result] minus the best EV now. Run it if that gain exceeds its cost. Free measurements that could change the decision are always worth taking. If no outcome of any measurement can change the choice, choose now.

Always use Python to enumerate outcomes rather than judging by feel. Check the unmeasured materials too, because a measurement may be valuable even when the leader looks safe. A "safe" leader can be beaten by a high-upside gamble, so test whether any candidate's best-case result would exceed the leader's EV.

## Which material to measure

For every measurable material (and every pressure, if pressures are offered), simulate each possible result with its credences. Work out your choice afterwards, then average the resulting best EV. Measure the option with the highest average. Do not shortcut by intuition. In practice the best measurement is often:
- the material whose result is most likely to flip the decision. This is typically the second-ranked material with a big upside, or a risky leader;
- a linked material that resolves several others at once.

Do not measure a material just because it looks the most uncertain or because it is the leader. Compute the numbers. When one measurement is left, a measurement of a material that cannot change the final choice is worthless. When two are left, plan the pair: the first measurement should be the one with the highest value given that you can follow up with a second.

With noisy measurements at different conditions (pressures), choose the condition whose reading best separates the competing predictions at the quantity that is scored. A reading at a different condition may not discriminate the hypotheses for the scored condition at all. Check whether the predictions differ at that condition, and how large the noise is relative to the gap. Pick the reading where the hypotheses differ most relative to noise, preferably the scored condition itself if the noise is small compared to the gap.

## Weighing disagreeing predictions

Treat credences as probabilities over the true value. The EV is Σ p×prediction, so 90% on 0 and 10% on 10 gives 1. Don't average away disagreement when a measurement would resolve it: a 50/50 split between 2 and 6 has mean 4, but a measurement reveals which is right. With a risky high-variance candidate, compare its upside with the safe alternative's EV. When only choosing, go by EV; the score is linear in uptake. After any measurement, recompute every EV using updated beliefs, and choose the maximum. Never choose a lower-EV option out of caution.

## Linked errors

If errors are linked, one measurement reveals the shared cause, so update all linked materials together via Bayes. Compute the posterior of the shared unknown from the measured result: P(S | result) ∝ P(S) × P(result | S). Then recompute each linked material's credence as the mixture over S. Direction matters. A link can push some materials toward one method and others the opposite way, so check the sign per material.

The final choice must use these updated numbers, and comparing them carefully is where mistakes occur. After the update, explicitly list every candidate's new EV, including a just-measured material (exact value) and a linked material. Choose the highest. A measured material that came back high usually beats the linked unmeasured ones, since its value is now certain. Do not pick a linked material because the update "supports" it unless its computed EV really exceeds the measured value. Also compare the final EVs against a previously measured or known option.

## Several or noisy measurements

Plan sequentially: take the most decision-relevant measurement, then re-evaluate with the updated beliefs. With exact measurements, never repeat one. With noisy measurements, compute the likelihood of the reading under each hypothesis and update. Repeat only if the decision remains uncertain and the expected gain exceeds the cost. Don't spend a measurement just because budget remains; if the computed gain is zero, stop. Before every choose action, do a final check: recompute each candidate's EV from the current beliefs and choose the largest, and verify the arithmetic with Python.
