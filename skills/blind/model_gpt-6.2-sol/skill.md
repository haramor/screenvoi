# Advice for deciding what to measure

## Is a measurement worth it?

If you stop now, choose the material with the highest expected uptake. Skip measuring if no plausible result would change that choice, or if the expected improvement is too small to justify the cost. To price a measurement, imagine each possible result, update your beliefs, and find the best choice after that result. Average those best expected uptakes, weighting by how likely each result is. The measurement is worth running if the gain over choosing now exceeds its cost, including the value of a measurement slot you might use elsewhere.

## Which material to measure

For each possible measurement, work out what you’d choose after each result, then average the expected uptake of those choices. Pick the measurement with the highest net gain, not necessarily the one with the widest prediction spread. In the example, assuming no linked errors, measuring MX-201 gives an expected score of 4: you still pick it whether it’s 2 or 6. Measuring KR-452 gives 4.6: pick it if it’s 10 (10% chance), and otherwise pick MX-201, whose expected uptake is 4.

## Weighing disagreeing predictions

Treat the predictions as possible true values and the trust weights as their probabilities. For MX-201, a 50/50 split between 2 and 6 gives an expected uptake of 4 mmol/g. Use that mean to rank it if you must choose now, but keep both possibilities when evaluating measurements. A material with a low mean can still be worth testing if it has a small chance of being good enough to beat your current favorite.

## Linked errors

Update your belief about the shared error first, then carry that update over to every material it affects. For example, if a measurement favors one force field over another and the same force-field error affects several candidates, revise their predictions too. The best material to measure may be one you’d never choose: it might distinguish the competing explanations especially well and tell you which other candidate to pick. Afterward, rank all materials by their updated expected uptake.

## Several or noisy measurements

Plan a sequence that can branch: for each possible result, ask whether you’d choose immediately or run another measurement, and include those follow-up options when valuing the first test. With noisy results, update using how likely the reading is at each possible true uptake; don’t treat it as exact. Repeat a measurement when fresh noise allows the repeat to resolve a close decision better than testing another candidate. Repeating won’t remove a shared systematic bias. Stop when the budget runs out or no remaining measurement plan offers enough expected improvement to cover its costs.
