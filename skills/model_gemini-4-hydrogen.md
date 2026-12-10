# Advice for deciding what to measure

## Is a measurement worth it?

Skip measuring and choose right away whenever a measurement can't change your decision—or isn't worth its cost. Specifically, compute the Value of Information (VOI): the expected score you'd get if you measure first and then pick the best option, minus the highest expected uptake you can get by choosing blind right now. If no measurement can change which material wins (for instance, one material's worst-case uptake beats every other material's best-case), VOI is zero, so skip it. If measurements are free, any positive VOI justifies measuring. When each measurement costs c, run it only if VOI > c. Rule of thumb: don't pay to resolve uncertainty that doesn't affect your final pick, or where the expected improvement in your chosen material's uptake is smaller than the measurement fee.

## Which material to measure

Pick the material that maximizes your expected final score after you see the result—not necessarily the most uncertain material or the one with the highest current average. For each candidate you could measure, imagine every possible outcome, ask "which material would I choose if I saw this?", and take the probability-weighted average of those final scores. Take the prompt's example: choosing blind, you'd pick MX-201 (expected uptake 4 vs. 1 for QZ-317 and KR-452). Measuring MX-201 gives 6 or 2—either way you still pick MX-201, so your expected score stays 4 (zero gain!). Measuring KR-452 gives a 10% chance of 10 (you switch to KR-452) and a 90% chance of 0 (you fall back to MX-201 at 4), raising your expected score to 4.6. You measure the long-shot upside because you have a safe fallback if it fails.

## Weighing disagreeing predictions

Treat the trust weights as probabilities for the material's true uptake. First, use them to compute the material's expected uptake (e.g., 90% × 0 + 10% × 10 = 1 mmol/g). If you have to choose without measuring, you rank materials by these expected values. Second, when deciding whether to measure, look at how each possible outcome compares to your other candidates. A material with low trust in a huge number has a low average, so you wouldn't pick it blind—but that upside makes it valuable to test if you can fall back to a solid alternative. Conversely, if both methods agree closely enough that neither outcome changes your ranking against the rest of the field, the disagreement doesn't matter. In short: probabilities set your baseline score when choosing blind, and they weight the branches when calculating whether a test could change your mind.

## Linked errors

When an error is linked across materials, measuring one acts like a diagnostic test for the whole group. Once you see the true uptake of one material, you update your belief about which modelling error occurred (via Bayes' rule), which immediately shifts the probabilities and expected uptakes of every other linked material. This changes strategy in two ways. First, for measuring: you might test a material you never intend to choose—even one with mediocre uptake—if its two methods disagree sharply and cleanly reveal which method is right for a much stronger material. Second, for choosing: even if the tested material disappoints, learning that a promising method is accurate can boost an unmeasured linked material enough to make it your best final pick.

## Several or noisy measurements

Plan sequentially rather than picking all experiments upfront: run one measurement, update your beliefs, and then decide whether and what to test next, because the best second step depends on what the first reveals. When measurements are noisy, a single reading doesn't give certainty—use Bayes' rule to shift your credences based on how likely that reading is under each hypothesis. It makes sense to measure the same material twice when a noisy first reading leaves you near a decision boundary (you're still unsure if it beats your best alternative) and a second reading is cheap enough to be worth the extra clarity. Stop measuring when you hit your budget limit, or when the expected gain in your final pick's uptake from any remaining tests no longer exceeds their cost.
