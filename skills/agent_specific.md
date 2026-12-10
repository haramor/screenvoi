# Rules for deciding what to measure

## Is a measurement worth it?

Before acting, write down each material's expected uptake (credence-weighted average of its predictions) and the material you would choose right now. A measurement is worth running only if some possible result would make you choose a different material. If no result can change your choice, do not measure, even if it is free: choose now. If some result can change your choice and measurements are free and exact, always take the measurement; skipping a free measurement that could change your decision is the most common mistake. With costs, measure only if the expected improvement in the chosen material's uptake is larger than the cost. Always end the episode by calling choose before your time or replies run out.

## Which material to measure

Do not measure the material with the widest disagreement by default, and do not measure a material only because its best case is high. For each candidate measurement, list its possible results and their probabilities, decide which material you would choose after each result, and compute the expected uptake of that choice. Measure the one with the highest expected uptake after measuring. Usually that is a material whose plausible values straddle the current best expected value. Known materials never need measuring.

## Weighing disagreeing predictions

The stated credences are calibrated: use them as probabilities. A material's value for choosing is its expected uptake, the sum of probability times prediction. Do not pick the most likely prediction, the highest possible value, or the method you consider more reputable; the score rewards expected uptake. Compare materials only by expected uptake when choosing, and by their full range of outcomes when deciding what to measure.

## Linked errors

When the task states a shared unknown S linking several materials, their outcomes are not independent. A measurement of one linked material changes the probability of S, which changes every other member's probabilities. After each result, recompute P(S) by Bayes' rule, then recompute every linked material's probabilities and expected uptake before choosing; do not update only the measured material. When choosing what to measure, a linked material can be worth measuring for what it reveals about the others, even if you would never choose it. If there are two shared unknowns (S1, S2), they are independent of each other.

## Several or noisy measurements

With more than one measurement, plan ahead: the best first measurement is the one that leads to the best final choice after all remaining measurements, which is not always the best single measurement. Two measurements can be worth their cost even when one alone is not. With noisy measurements, a reading only shifts probabilities; measuring the same material again can be the right move when it is still decisive. After every result, recompute expected uptakes and stop as soon as no remaining measurement can change your choice or none is worth its cost. Use the Python calculator for these sums.
