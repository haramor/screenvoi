# Advice for deciding what to measure

## Is a measurement worth it?

Compute the expected value (EV) of every candidate: the credence-weighted average of its predictions, or the measured value. Note the best EV to choose now. A measurement matters only if some outcome would change your choice. Its value is E[max over candidates of posterior EV] minus the best EV now. Run it if the gain exceeds its cost. Free measurements that could change the decision are always worth taking.

Do not skip just because the leader looks good on average. A leader whose EV comes from a risky mix, such as a small chance of a high value, can be overturned by a safe alternative once checked. Skip only when no outcome of any allowed sequence changes the choice, for example when the leader's EV beats every other material's best possible value.

Always enumerate in Python rather than estimating by feel. Close calls are common. Write a function that takes current beliefs and returns the best EV, and reuse it for every option. If measurements remain and are free, recompute the value of another one.

## Which material to measure

For each unmeasured material, including unattractive ones, enumerate its possible results using its credences (and any links). For each result, find the best posterior EV among all candidates, then average. Pick the highest average and compare it to the no-measurement value. Do not rely on heuristics like "measure the leader"; compute.

Typical winners:
- a risky leader with a safe rival close behind: checking it tells you whether to keep or switch.
- a long shot whose high outcome would clearly beat the best alternative. Value is about p × (high value − best alternative EV).
- a material whose result also reshuffles linked materials.

Typical losers: already-measured materials, materials whose best case cannot beat the best EV, and materials whose uncertainty doesn't reach the decision. Spread alone is not value.

For isotherm or pressure-dependent tasks, the score depends only on the target condition (usually the lowest pressure). Compute each hypothesis's value at the target pressure. For every material and pressure, compute the posterior over hypotheses after a noisy reading, P(hypothesis | reading) ∝ credence × likelihood, summed over the discretized noise grid. Take the best posterior EV of the target value and average over readings. A reading is informative only if hypothesis gaps at that pressure are large relative to noise; a non-target pressure can still identify the hypothesis if hypotheses differ there. Compare all material and pressure combinations and measuring nothing.

## Weighing disagreeing predictions

Treat credences as probabilities over the true value. EV = Σ p×prediction, so 90% on 0 and 10% on 10 gives 1. With three methods, use all three weights. If choosing without measuring, go by EV alone. When measuring, don't average away the disagreement: a measurement reveals which method was right, so value comes from choosing differently by outcome. After an exact measurement, that material's EV equals the revealed value; compare it plainly with the others.

## Linked errors

If errors share an unknown, measuring one material updates the shared state and so the others. Do the joint calculation:
1. Build the prior over the state and each material's outcome probabilities given the state. Check that marginals reproduce the stated credences.
2. For each possible result, compute the state posterior by Bayes' rule.
3. Recompute every linked material's EV: Σ over states of P(state | result) × EV given state. Unlinked materials keep their EV.
4. Take the best EV over all candidates and average over results.

Watch the sign of the link: a good reading on one material can lower another. Measure the material most informative about the group, which may not be the one you would choose. Afterward choose by updated EV, possibly an unmeasured linked material. Separate link groups are independent.

## Several or noisy measurements

Plan sequentially. With two measurements, evaluate all ordered pairs as a tree: for each first result, take the best of stopping or continuing with the best second measurement, recomputed with updated beliefs. A first measurement that looks useless alone may enable a useful second, so pick the first by tree value, not single-step gain.

Never repeat an exact measurement. With noisy ones, update by Bayes over the noise distribution; repeat only if the decision remains close and the gain exceeds the cost. Stop when the next gain is at or below its cost, the budget is used, or one option dominates. Then choose the highest posterior EV.
