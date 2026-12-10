# Advice for deciding what to measure

## Is a measurement worth it?

First compute the expected value of each candidate: the credence-weighted average of its predictions, or the measured value. Find the best one to choose now. Skip measuring if that choice is far ahead, or if no measurement could change which material you pick. A measurement is worth it only if it might change your choice. Its value is the expected gain: E[max(best after the result)] minus the best expected value now. Run it if that gain exceeds its cost. Free measurements are always worth taking if they could change the decision. Use the Python calculator to enumerate the outcomes.

## Which material to measure

For each measurable material, simulate each possible result using its credences. Work out which material you would then choose, and average the resulting score. Measure the material with the highest expected score, which means the largest gain over choosing now. Usually this is an uncertain material whose upside could beat the current leader, or the current leader itself if it is risky. It is rarely a certain or already-measured material, or one far below the leader even if you imagine its best case. Wide spread alone is not enough. The value must be able to overturn the decision.

## Weighing disagreeing predictions

Treat the credences as probabilities over the true value. The expected value is Σ p×prediction, so 90% on 0 and 10% on 10 gives 1. Don't average away the disagreement when measuring would resolve it. A 50/50 split between 2 and 6 has mean 4, but a measurement reveals which is right. Compare the risk and the upside: a high-variance material is worth measuring when its high outcome beats the safe alternative. If you are only choosing, go by expected value, since the score is linear in uptake.

## Linked errors

If the errors are linked, one measurement reveals the shared error, so update the others' credences together. For example, if material A confirms the ML potential was right, every material that shares that model error shifts toward its ML prediction. Measure the material that is most informative about the whole group. This can be a material you wouldn't choose, if it resolves several others at once. When computing the value, simulate the joint outcomes. Afterward, choose using the updated expected values, which may favor an unmeasured linked material.

## Several or noisy measurements

Plan sequentially or as a whole set. Measure the most decision-relevant item first, then re-evaluate with the updated beliefs. Adaptive plans beat fixed ones. With exact measurements, never repeat one. With noisy measurements, repeat only if the noise leaves the decision uncertain and the extra reading's expected gain exceeds its cost, typically for a close contest between top candidates. Stop when the expected gain from the next measurement is at or below its cost, when the budget is used up, or when one option clearly dominates. Then choose the highest posterior expected value.
