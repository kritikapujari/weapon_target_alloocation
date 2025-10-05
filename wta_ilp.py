import pandas as pd
import pulp

def run_ilp(W, T, P, solver=None):
    weapons = list(W['weapon_id'])
    targets = list(T['target_id'])

    ammo = {row.weapon_id: int(row.ammo) for row in W.itertuples()}
    value = {row.target_id: float(row.value) for row in T.itertuples()}
    Pdict = {(r.weapon_id, r.target_id): float(r.kill_prob) for r in P.itertuples()}
    rdict = {(r.weapon_id, r.target_id): int(r.in_range) for r in P.itertuples()} if 'in_range' in P.columns else {k:1 for k in Pdict}

    prob = pulp.LpProblem('WTA', pulp.LpMaximize)
    x = pulp.LpVariable.dicts('x', (weapons, targets), lowBound=0, upBound=1, cat='Binary')

    prob += pulp.lpSum([x[w][t] * Pdict.get((w,t),0) * value[t] for w in weapons for t in targets])

    for w in weapons:
        prob += pulp.lpSum([x[w][t] for t in targets]) <= ammo[w]

    for w in weapons:
        for t in targets:
            prob += x[w][t] <= rdict.get((w,t),1)

    if solver:
        prob.solve(solver)
    else:
        prob.solve()

    assignments = []
    for w in weapons:
        for t in targets:
            val = pulp.value(x[w][t])
            if val == 1:
                assignments.append((w,t))
    objective = pulp.value(prob.objective)
    return assignments, objective
