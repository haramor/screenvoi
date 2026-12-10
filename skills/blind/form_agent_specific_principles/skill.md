# Rules for deciding what to measure

## Is a measurement worth it?

Each material's expected uptake (the credence-weighted average of its predictions) and the material that would be chosen right now form the baseline against which any measurement is judged. A measurement is worth running only if some possible result would lead to a different material being chosen. If no result can change the choice, a measurement has no value even when it is free, and there is nothing to gain by delaying the choice. If some result can change the choice and measurements are free and exact, taking the measurement is always right; skipping a free measurement that could change the decision is the most common mistake. When measurements have costs, a measurement is worth it only if the expected improvement in the chosen material's uptake is larger than the cost. An episode is complete only when it ends with a choice made through the choose call before time or replies run out.

## Which material to measure

The material with the widest disagreement is not, by default, the most valuable one to measure, and a high best case alone does not make a material worth measuring. The value of a candidate measurement is the expected uptake of the material that would be chosen after each possible result, weighted by the probabilities of those results. The best measurement is the one with the highest such value. Usually that is a material whose plausible values straddle the current best expected value. Known materials never need measuring.

## Weighing disagreeing predictions

The stated credences are calibrated probabilities. A material's value for choosing is its expected uptake, the sum of probability times prediction. The most likely prediction, the highest possible value, and the method considered more reputable are not the right basis for choosing, because the score rewards expected uptake. Materials are compared only by expected uptake when choosing, and by their full range of outcomes when deciding what to measure.

## Linked errors

When the task states a shared unknown S linking several materials, their outcomes are not independent. A measurement of one linked material changes the probability of S, which changes every other member's probabilities. Each result on a linked material bears on P(S) by Bayes' rule, and through it on every linked material's probabilities and expected uptake; the updated values are what the choice rests on, so updating only the measured material is an error. A linked material can be worth measuring for what it reveals about the others, even if it would never be chosen. Two shared unknowns, S1 and S2, are independent of each other.

## Several or noisy measurements

With more than one measurement, the best first measurement is the one that leads to the best final choice after all remaining measurements, which is not always the best single measurement. Two measurements can be worth their cost even when one alone is not. With noisy measurements, a reading only shifts probabilities, and measuring the same material again can be the right move when it is still decisive. The expected uptakes that matter for choosing and for stopping are those that take every result so far into account. Further measurement is not worthwhile once no remaining measurement can change the choice or none is worth its cost. These sums are easy to get wrong by hand.
