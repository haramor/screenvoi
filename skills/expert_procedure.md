# Exact procedure for deciding what to measure

## Is a measurement worth it?

The score is the expected uptake of the material you finally choose, minus measurement costs. Compute it exactly with the Python calculator using the code at the end: `plan(H, budget, actions, noise, cost)` returns every first action ranked by the best expected score achievable after it, with "stop" meaning choose now. Measure only if a measurement ranks above "stop"; otherwise choose the material with the highest expected uptake (`best_now(H)[1]` lists them).

## Which material to measure

Run the measurement ranked first by `plan`. Actions are the indices of the materials in the order listed (or `(material index, pressure)` pairs when a measurement needs a pressure; then give `obs` one entry per pair). After a result, keep only the hypotheses consistent with it (for noisy readings, weight each by the probability of the observed error), then call `plan` again with one fewer measurement.

## Weighing disagreeing predictions

Encode beliefs as a list H of hypotheses `(probability, val, obs)`: `val[m]` is material m's uptake at the target, `obs[a]` what action a would read. For independent materials, H is every combination of their options, with probabilities multiplied; a known material has one option.

## Linked errors

For a shared unknown S, enumerate S true and S false. Given S, each linked material takes its higher prediction with the stated probability, independently; multiply P(S) by those probabilities. With two shared unknowns, enumerate both. Never treat linked materials as independent.

## Several or noisy measurements

`noise` is a list of (offset, probability) pairs, `[(0, 1)]` when exact, or a dict per action when it depends on pressure; `cost` is a number or a dict per action. `plan` looks ahead over all remaining measurements, so it handles repeated measurements and stopping.

```python
def best_now(H):
    tot = sum(h[0] for h in H)
    n = len(H[0][1])
    means = [sum(h[0] * h[1][m] for h in H) / tot for m in range(n)]
    return max(means), means

def branches(H, a, noise):
    nz = noise[a] if isinstance(noise, dict) else noise
    out = {}
    for p, val, obs in H:
        for e, pe in nz:
            y = round(obs[a] + e, 6)
            out.setdefault(y, []).append((p * pe, val, obs))
    return list(out.values())

def q_value(H, a, k, actions, noise, cost):
    tot = sum(h[0] for h in H)
    c = cost[a] if isinstance(cost, dict) else cost
    return -c + sum(sum(h[0] for h in G) / tot * value(G, k - 1, actions, noise, cost)
                    for G in branches(H, a, noise))

def value(H, k, actions, noise, cost):
    best = best_now(H)[0]
    if k > 0:
        for a in actions:
            best = max(best, q_value(H, a, k, actions, noise, cost))
    return best

def plan(H, k, actions, noise, cost):
    q = {a: q_value(H, a, k, actions, noise, cost) for a in actions}
    q["stop"] = best_now(H)[0]
    return sorted(q.items(), key=lambda kv: -kv[1])
```
