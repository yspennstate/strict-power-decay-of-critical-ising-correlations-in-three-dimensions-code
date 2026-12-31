"""
Audit 2 independent verification script 2 (pure Python stdlib, zero external deps):
Exact odd-edge trail exploration, endpoint-change inequality (eq:prefix),
exact disjointness of Omega(l, u), nested prefix->child induction,
mixture Cauchy-Schwarz inequality (line 961), and Subsection 6.4 conditional
capacity lower bound P(z in C | prefix, S) >= 1 - sqrt(1 - q_H(z, S)) >= q_H(z, S) / 2.
"""

import math
import random
from audit2_currents_and_folding import (
    exact_spin_matrix,
    enumerate_single_currents,
    component_of,
    group_by_partition,
    merge_partitions,
    comp_in_partition,
)


def high_temp_spin_matrix(n_verts, edges, active_mask):
    active_edges = [edges[i] for i in range(len(edges)) if active_mask & (1 << i)]
    F, Z_curr = exact_spin_matrix(n_verts, active_edges)
    prod_cosh = 1.0
    for _, _, J in active_edges:
        prod_cosh *= math.cosh(J)
    Z_o = Z_curr / prod_cosh
    return F, Z_o


def explore_to_ball(n_verts, edges, edge_orders, active_mask, omega_mask, start, target, stop_ball_mask):
    y = start
    rem = active_mask
    tests = []
    if stop_ball_mask & (1 << y):
        return True, y, rem, tuple(tests)
    while y != target:
        found = False
        for e_idx in edge_orders[y]:
            if rem & (1 << e_idx):
                rem ^= (1 << e_idx)
                bit = 1 if (omega_mask & (1 << e_idx)) else 0
                tests.append((e_idx, bit))
                if bit == 1:
                    u, v, _ = edges[e_idx]
                    y = v if y == u else u
                    found = True
                    break
        assert found, "Exploration stuck! Boundary parity invariant violated."
        if stop_ball_mask & (1 << y):
            return True, y, rem, tuple(tests)
    return False, y, rem, tuple(tests)


def test_exploration_and_prefix(name, n_verts, edges, c, d, B_set):
    print(f"\n=== Testing Odd-Edge Exploration & eq:prefix on {name} ===")
    m = len(edges)
    rng = random.Random(101)
    edge_orders = [[] for _ in range(n_verts)]
    for idx, (u, v, _) in enumerate(edges):
        edge_orders[u].append(idx)
        edge_orders[v].append(idx)
    for v in range(n_verts):
        rng.shuffle(edge_orders[v])

    full_mask = (1 << m) - 1
    F_full, Z_o_full = high_temp_spin_matrix(n_verts, edges, full_mask)
    tweights = [math.tanh(J) for _, _, J in edges]

    target_bmask = (1 << c) ^ (1 << d)
    B_mask = sum(1 << x for x in B_set)
    assert not (B_mask & (1 << c)) and not (B_mask & (1 << d))

    configs_cd = []
    total_cd_weight = 0.0
    for om in range(1 << m):
        bm = 0
        w = 1.0
        for i in range(m):
            if om & (1 << i):
                u, v, _ = edges[i]
                bm ^= (1 << u) ^ (1 << v)
                w *= tweights[i]
        if bm == target_bmask:
            configs_cd.append((om, w))
            total_cd_weight += w

    assert abs(total_cd_weight - Z_o_full * F_full[c][d]) < 1e-12

    by_test_list = {}
    revisit_count = 0
    for om, w in configs_cd:
        entered, y_prime, rem, tlist = explore_to_ball(
            n_verts, edges, edge_orders, full_mask, om, c, d, B_mask
        )
        # Check if trail revisited any vertex (good stress test!)
        vis = {c}
        cur = c
        revisited = False
        for ei, bit in tlist:
            if bit == 1:
                a, b, _ = edges[ei]
                cur = b if cur == a else a
                if cur in vis:
                    revisited = True
                vis.add(cur)
        if revisited:
            revisit_count += 1
        by_test_list.setdefault(tlist, []).append((om, w, entered, y_prime, rem))

    F_cache = {}
    def get_FZ(mask):
        if mask not in F_cache:
            F_cache[mask] = high_temp_spin_matrix(n_verts, edges, mask)
        return F_cache[mask]

    max_cond_law_err = 0.0
    for tlist, items in by_test_list.items():
        entered, y_prime, rem = items[0][2], items[0][3], items[0][4]
        prob_tlist = sum(w for _, w, _, _, _ in items) / total_cd_weight
        k_weight = 1.0
        for e_idx, bit in tlist:
            if bit == 1:
                k_weight *= tweights[e_idx]
        F_rem, Z_rem = get_FZ(rem)
        expected_prob = k_weight * Z_rem * F_rem[y_prime][d] / (Z_o_full * F_full[c][d])
        max_cond_law_err = max(max_cond_law_err, abs(prob_tlist - expected_prob))

    print(f"  Configs with vertex revisits before B: {revisit_count}/{len(configs_cd)}")
    print(f"  Conditional parity law max error:      {max_cond_law_err:.3e}")
    assert max_cond_law_err < 1e-12

    max_excess = -1.0
    for u in B_set:
        lhs = 0.0
        seen_cu_configs = set()
        for tlist, items in by_test_list.items():
            entered, y_prime, rem = items[0][2], items[0][3], items[0][4]
            if not entered:
                continue
            prob_tlist = sum(w for _, w, _, _, _ in items) / total_cd_weight
            F_rem, Z_rem = get_FZ(rem)
            assert F_rem[y_prime][d] > 0.0
            lhs += prob_tlist * (F_rem[y_prime][u] / F_rem[y_prime][d])

            fixed_bits = {e_idx: bit for e_idx, bit in tlist}
            free_edges = [i for i in range(m) if i not in fixed_bits]
            base_om = sum((1 << e_idx) for e_idx, bit in fixed_bits.items() if bit == 1)
            for sub in range(1 << len(free_edges)):
                om = base_om
                for k, ei in enumerate(free_edges):
                    if sub & (1 << k):
                        om |= (1 << ei)
                bm = 0
                for i in range(m):
                    if om & (1 << i):
                        a, b, _ = edges[i]
                        bm ^= (1 << a) ^ (1 << b)
                if bm == ((1 << c) ^ (1 << u)):
                    assert om not in seen_cu_configs, "DISJOINTNESS VIOLATED!"
                    seen_cu_configs.add(om)
                    ent_u, yp_u, rem_u, tlist_u = explore_to_ball(
                        n_verts, edges, edge_orders, full_mask, om, c, u, B_mask
                    )
                    assert ent_u and tlist_u == tlist and yp_u == y_prime

        rhs = F_full[c][u] / F_full[c][d]
        max_excess = max(max_excess, lhs - rhs)
        assert lhs <= rhs + 1e-12, f"eq:prefix failed for u={u}: {lhs} > {rhs}"

    print(f"  eq:prefix max (LHS - RHS) over B:      {max_excess:.3e} (must be <= 0)")
    print(f"  Disjointness of Omega(l, u) verified:  YES (100% exact)")

    if len(B_set) >= 2:
        inner_u = next(iter(B_set))
        outer_only = B_set - {inner_u}
        outer_mask = sum(1 << x for x in outer_only)
        inner_mask = 1 << inner_u
        stop_first = outer_mask | inner_mask
        prefixes = {}
        for om, w in configs_cd:
            ent, yp, rem, tlist = explore_to_ball(
                n_verts, edges, edge_orders, full_mask, om, c, d, stop_first
            )
            if ent and (yp in outer_only):
                prefixes.setdefault(tlist, []).append((om, w, yp, rem))

        max_nested_excess = -1.0
        for tlist, items in prefixes.items():
            yp, rem = items[0][2], items[0][3]
            F_H, _ = get_FZ(rem)
            pref_w = sum(w for _, w, _, _ in items)
            lhs_nested = 0.0
            for om, w, _, _ in items:
                ent2, yp2, rem2, _ = explore_to_ball(
                    n_verts, edges, edge_orders, rem, om, yp, d, inner_mask
                )
                if ent2:
                    F_H2, _ = get_FZ(rem2)
                    lhs_nested += (w / pref_w) * (F_H2[yp2][inner_u] / F_H2[yp2][d])
            rhs_nested = F_H[yp][inner_u] / F_H[yp][d]
            max_nested_excess = max(max_nested_excess, lhs_nested - rhs_nested)
            assert lhs_nested <= rhs_nested + 1e-12
        print(f"  Nested prefix->child max (LHS - RHS):  {max_nested_excess:.3e} (must be <= 0)")


def test_mixture_inequality():
    print("\n=== Testing Mixture Cauchy-Schwarz Inequality (line 961) ===")
    rng = random.Random(777)
    max_ratio = 0.0
    for _ in range(40):
        n = rng.randint(4, 7)
        edges = []
        for u in range(n):
            for v in range(u + 1, n):
                if rng.random() < 0.45:
                    edges.append((u, v, rng.uniform(0.05, 0.9)))
        F, _ = exact_spin_matrix(n, edges)
        raw_h = [rng.random() for _ in range(n)]
        s_h = sum(raw_h)
        h = [x / s_h for x in raw_h]
        w = [rng.random() * (1 if rng.random() < 0.7 else 0) for _ in range(n)]
        ell = [sum(F[i][j] * h[j] for j in range(n)) for i in range(n)]
        for y in range(n):
            lhs = sum(w[z] * F[y][z] * ell[z] for z in range(n)) ** 2
            rhs = 2.0 * ell[y] * sum(
                w[z] * w[k] * F[y][z] * F[z][k] * ell[k]
                for z in range(n) for k in range(n)
            )
            assert lhs <= rhs + 1e-12, f"Mixture inequality failed: {lhs} > {rhs}"
            if rhs > 1e-14:
                max_ratio = max(max_ratio, lhs / rhs)
    print(f"  Max ratio LHS/RHS over 40 random graphs: {max_ratio:.6f} (must be <= 1)")


def test_terminal_capacity_lower_bound():
    print("\n=== Testing Subsection 6.4 Conditional Lower Bound P(z in C | S) >= q_H(z,S)/2 ===")
    n_verts = 6
    edges = [(0, 1, 0.4), (1, 2, 0.5), (2, 3, 0.35), (3, 4, 0.45),
             (4, 5, 0.3), (5, 0, 0.4), (0, 3, 0.25), (1, 4, 0.3), (2, 5, 0.2)]
    F, Z_H = exact_spin_matrix(n_verts, edges)
    grouped = enumerate_single_currents(n_verts, edges)
    part0 = group_by_partition(n_verts, edges, [(om, w) for (bm, om), w in grouped.items() if bm == 0])
    y, d = 0, 3
    part_yd = group_by_partition(
        n_verts, edges, [(om, w) for (bm, om), w in grouped.items() if bm == ((1 << y) ^ (1 << d))]
    )

    # Precompute union of two independent sourceless currents once
    union_00 = {}
    for p1, w1 in part0:
        for p2, w2 in part0:
            pu = merge_partitions(p1, p2)
            union_00[pu] = union_00.get(pu, 0.0) + (w1 * w2) / (Z_H * Z_H)

    by_S = {}
    for p1, w1 in part_yd:
        S = comp_in_partition(p1, y)
        by_S.setdefault(S, []).append((p1, w1))

    min_slack_sqrt = float("inf")
    min_slack_half = float("inf")
    for S, items_S in by_S.items():
        wS_total = sum(w1 for _, w1 in items_S)
        prob_in_C = [0.0] * n_verts
        for p1, w1 in items_S:
            for p2, w2 in part0:
                pu = merge_partitions(p1, p2)
                C = comp_in_partition(pu, y)
                p = (w1 / wS_total) * (w2 / Z_H)
                for z in range(n_verts):
                    if C & (1 << z):
                        prob_in_C[z] += p

        q_S = [0.0] * n_verts
        for pu, p in union_00.items():
            for z in range(n_verts):
                if comp_in_partition(pu, z) & S:
                    q_S[z] += p

        for z in range(n_verts):
            lb_sqrt = 1.0 - math.sqrt(max(0.0, 1.0 - q_S[z]))
            lb_half = 0.5 * q_S[z]
            min_slack_sqrt = min(min_slack_sqrt, prob_in_C[z] - lb_sqrt)
            min_slack_half = min(min_slack_half, prob_in_C[z] - lb_half)
            assert prob_in_C[z] >= lb_sqrt - 1e-12
            assert prob_in_C[z] >= lb_half - 1e-12

    print(f"  Number of distinct components S checked: {len(by_S)}")
    print(f"  Min slack vs 1 - sqrt(1 - q_H(z, S)):    {min_slack_sqrt:.6f} (must be >= 0)")
    print(f"  Min slack vs q_H(z, S) / 2:              {min_slack_half:.6f} (must be >= 0)")


if __name__ == "__main__":
    edges_g1 = [
        (0, 1, 0.45), (1, 2, 0.5), (3, 4, 0.4), (4, 5, 0.55),
        (0, 3, 0.35), (1, 4, 0.6), (2, 5, 0.3), (1, 3, 0.4), (2, 4, 0.35),
        (0, 4, 0.25)
    ]
    test_exploration_and_prefix("6-vert dense graph (with revisits)", 6, edges_g1, c=0, d=5, B_set={2, 4})

    cube_edges = []
    for x in range(2):
        for y in range(2):
            for z in range(2):
                u = 4 * x + 2 * y + z
                if x == 0:
                    cube_edges.append((u, u + 4, 0.3))
                if y == 0:
                    cube_edges.append((u, u + 2, 0.3))
                if z == 0:
                    cube_edges.append((u, u + 1, 0.3))
    test_exploration_and_prefix("2x2x2 cube", 8, cube_edges, c=0, d=7, B_set={2, 3, 6})

    test_mixture_inequality()
    test_terminal_capacity_lower_bound()

    print("\nALL AUDIT 2 EXPLORATION & CAPACITY CHECKS PASSED!")
