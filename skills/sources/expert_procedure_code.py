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
