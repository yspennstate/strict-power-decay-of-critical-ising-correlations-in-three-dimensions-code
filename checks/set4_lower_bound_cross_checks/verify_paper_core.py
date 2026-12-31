#!/usr/bin/env python3
"""
Independent pure-Python verification of core finite-graph identities in the rest
of the paper:
- Lemma 7 (eq:one, eq:two, eq:rank) via exact two-current enumeration on finite graphs
- Lemma 8 (eq:mixed avoidance bound)
- Lemma 9 (eq:projection PSD erasure bound)
- Section 6.1 odd-edge exploration endpoint-change inequality (eq:prefix)
- Lemma 11 (MST scale-counting lemma in fibres)
"""
import itertools
import math
import random


def ising_exact(n, edges):
    """Exact spin matrix F and 4-point correlations on n vertices."""
    N = 1 << n
    energies = [0.0] * N
    max_e = -1e300
    for mask in range(N):
        e = 0.0
        for u, v, K in edges:
            e += K if (((mask >> u) ^ (mask >> v)) & 1) == 0 else -K
        energies[mask] = e
        if e > max_e:
            max_e = e
    w = [math.exp(e - max_e) for e in energies]
    Z = sum(w)
    probs = [x / Z for x in w]
    F = [[0.0] * n for _ in range(n)]
    for mask, p in enumerate(probs):
        s = [1.0 if ((mask >> i) & 1) else -1.0 for i in range(n)]
        for i in range(n):
            F[i][i] += p
            for j in range(i + 1, n):
                val = p * s[i] * s[j]
                F[i][j] += val
                F[j][i] += val
    return F, probs


def two_current_weights_by_support(n, edges, sources_1, sources_2):
    """
    Exact marginal weights of the SUPPORT (set of edges with n1_e + n2_e > 0)
    in two independent random currents with sources_1, sources_2.
    For each edge e with coupling K:
      - parity 0, count 0: weight 1
      - parity 0, count >= 2 (even positive): weight cosh(K) - 1
      - parity 1, count >= 1 (odd): weight sinh(K)
    We enumerate the 2^m odd-edge patterns for current 1 and current 2 separately,
    and for edges with both parities 0, split into count 0 (w=1) vs count>0 (w=cosh^2(K)-1).
    """
    m = len(edges)
    # Precompute valid odd-edge masks for each source set
    def valid_odd_masks(src_set):
        target_parity = 0
        for v in src_set:
            target_parity ^= (1 << v)
        res = []
        for emask in range(1 << m):
            deg_par = 0
            w = 1.0
            for idx, (u, v, K) in enumerate(edges):
                if (emask >> idx) & 1:
                    deg_par ^= (1 << u) ^ (1 << v)
                    w *= math.sinh(K)
                else:
                    w *= math.cosh(K)
            if deg_par == target_parity:
                res.append((emask, w))
        return res

    # Exact distribution of active edge set (edges with n1_e + n2_e > 0):
    # Given odd masks (m1, m2):
    # - if edge e is odd in either current, it is definitely active (prob 1 given parity).
    # - if edge e is even in both currents, P(n1_e=0 and n2_e=0 | both even) = 1 / cosh(K)^2.
    m1_list = valid_odd_masks(sources_1)
    m2_list = valid_odd_masks(sources_2)
    Z1 = sum(w for _, w in m1_list)
    Z2 = sum(w for _, w in m2_list)

    # Accumulate exact probability of each active-edge subset (mask of length m)
    active_probs = {}
    for e1, w1 in m1_list:
        for e2, w2 in m2_list:
            base_p = (w1 * w2) / (Z1 * Z2)
            forced = e1 | e2
            free_edges = [idx for idx in range(m) if not ((forced >> idx) & 1)]
            # Expand over subsets of free_edges
            for sub in range(1 << len(free_edges)):
                act = forced
                p = base_p
                for bit_i, e_idx in enumerate(free_edges):
                    K = edges[e_idx][2]
                    c2 = math.cosh(K) ** 2
                    if (sub >> bit_i) & 1:
                        act |= (1 << e_idx)
                        p *= (1.0 - 1.0 / c2)
                    else:
                        p *= (1.0 / c2)
                active_probs[act] = active_probs.get(act, 0.0) + p
    return active_probs


def component_of(n, edges, active_mask, start):
    adj = [[] for _ in range(n)]
    for idx, (u, v, _) in enumerate(edges):
        if (active_mask >> idx) & 1:
            adj[u].append(v)
            adj[v].append(u)
    vis = {start}
    stack = [start]
    while stack:
        x = stack.pop()
        for y in adj[x]:
            if y not in vis:
                vis.add(y)
                stack.append(y)
    return frozenset(vis)


def verify_lemmas_7_8_9():
    print("=== Lemmas 7, 8, 9: Exact two-current enumeration on 5-vertex graph ===")
    n = 5
    edges = [(0, 1, 0.4), (1, 2, 0.5), (2, 3, 0.35), (3, 4, 0.45), (0, 2, 0.3), (1, 3, 0.25), (2, 4, 0.3)]
    F, _ = ising_exact(n, edges)

    # Lemma 7: Q_{uv} for u=0, v=4
    u, v = 0, 4
    ap_uv = two_current_weights_by_support(n, edges, [u, v], [])
    # Check eq:one for every z
    for z in range(n):
        p_z = sum(p for am, p in ap_uv.items() if z in component_of(n, edges, am, u))
        rhs = F[u][z] * F[v][z] / F[u][v]
        assert abs(p_z - rhs) < 1e-12, f"eq:one mismatch at z={z}: {p_z} vs {rhs}"

    # Check eq:two (and exact identity with -E[(F(z,k)-B)^2])
    for z in range(n):
        for k in range(n):
            p_zk = sum(p for am, p in ap_uv.items() if (z in component_of(n, edges, am, u) and k in component_of(n, edges, am, u)))
            rhs = (F[z][k] / F[u][v]) * (F[u][z] * F[v][k] + F[u][k] * F[v][z])
            # Also compute exact E[(F(z,k) - B)^2]
            eb2 = 0.0
            for am, p in ap_uv.items():
                C = component_of(n, edges, am, u)
                if z in C or k in C:
                    B = 0.0
                else:
                    sub_edges = [(a, b, K) for (a, b, K) in edges if a not in C and b not in C]
                    F_sub, _ = ising_exact(n, sub_edges)
                    B = F_sub[z][k]
                eb2 += p * ((F[z][k] - B) ** 2)
            assert abs(p_zk - (rhs - eb2)) < 1e-11, f"eq:two exact identity failed at ({z},{k})"
            assert p_zk <= rhs + 1e-12
    print("  Lemma 7 (eq:one & exact eq:two identity): PASS (max err < 1e-11)")

    # Check eq:rank for I = component of i=2 in two sourceless currents
    ap_00 = two_current_weights_by_support(n, edges, [], [])
    i_site = 2
    EF_minus_I = [[0.0] * n for _ in range(n)]
    for am, p in ap_00.items():
        I = component_of(n, edges, am, i_site)
        sub_edges = [(a, b, K) for (a, b, K) in edges if a not in I and b not in I]
        F_sub, _ = ising_exact(n, sub_edges)
        for z in range(n):
            if z in I: continue
            for k in range(n):
                if k in I: continue
                EF_minus_I[z][k] += p * F_sub[z][k]
    for z in range(n):
        for k in range(n):
            lhs = F[z][k] - EF_minus_I[z][k]
            rhs = F[z][i_site] * F[i_site][k]
            assert abs(lhs - rhs) < 1e-12, f"eq:rank mismatch at ({z},{k})"
    print("  Lemma 7 (eq:rank): PASS (max err < 1e-12)")

    # Lemma 8 (lem:mixed): D_0 = {2}, J = H \ D_0, sources u=0, v=1
    D0 = {2}
    J_edges = [(a, b, K) for (a, b, K) in edges if a not in D0 and b not in D0]
    u, v = 0, 1
    ap_H = two_current_weights_by_support(n, edges, [u, v], [])
    q_miss = sum(p for am, p in ap_H.items() if component_of(n, edges, am, u).isdisjoint(D0))
    # Mixed pair: current 1 on H (sources uv), current 2 on J (sourceless)
    # Build exact mixed distribution
    def odd_masks(e_list, srcs):
        tp = 0
        for s in srcs: tp ^= (1 << s)
        out = []
        m = len(e_list)
        for em in range(1 << m):
            dp = 0; w = 1.0
            for idx, (a, b, K) in enumerate(e_list):
                if (em >> idx) & 1:
                    dp ^= (1 << a) ^ (1 << b)
                    w *= math.sinh(K)
                else:
                    w *= math.cosh(K)
            if dp == tp:
                out.append((em, w))
        return out

    m1 = odd_masks(edges, [u, v])
    m2 = odd_masks(J_edges, [])
    Z1 = sum(w for _, w in m1)
    Z2 = sum(w for _, w in m2)
    j_map = {edges.index(e): ji for ji, e in enumerate(J_edges)}
    p_mixed_miss = 0.0
    for e1, w1 in m1:
        for e2, w2 in m2:
            # Map e2 bits to edges indices
            e2_full = 0
            for ei, ji in j_map.items():
                if (e2 >> ji) & 1:
                    e2_full |= (1 << ei)
            forced = e1 | e2_full
            free = [idx for idx in range(len(edges)) if not ((forced >> idx) & 1)]
            base_p = (w1 * w2) / (Z1 * Z2)
            for sub in range(1 << len(free)):
                act = forced
                p = base_p
                for bi, ei in enumerate(free):
                    K = edges[ei][2]
                    # If ei in J, both currents live on ei (prob both 0 given even = 1/cosh^2);
                    # else only current 1 lives on ei (prob 0 given even = 1/cosh).
                    p0 = (1.0 / (math.cosh(K) ** 2)) if ei in j_map else (1.0 / math.cosh(K))
                    if (sub >> bi) & 1:
                        act |= (1 << ei)
                        p *= (1.0 - p0)
                    else:
                        p *= p0
                if component_of(n, edges, act, u).isdisjoint(D0):
                    p_mixed_miss += p
    assert p_mixed_miss <= math.sqrt(q_miss) + 1e-12
    print(f"  Lemma 8 (lem:mixed): P_mixed_miss={p_mixed_miss:.6f} <= sqrt(Q_miss)={math.sqrt(q_miss):.6f}: PASS")

    # Lemma 9 (lem:projection): S = {1, 3}, z = 0, arbitrary nu on S
    S = [1, 3]
    z = 0
    q_zS = sum(p for am, p in ap_00.items() if not component_of(n, edges, am, z).isdisjoint(S))
    for nu1 in [0.0, 0.3, 0.5, 0.8, 1.0]:
        nu = {1: nu1, 3: 1.0 - nu1}
        num = (sum(F[z][s] * nu[s] for s in S)) ** 2
        den = sum(F[a][b] * nu[a] * nu[b] for a in S for b in S)
        assert q_zS >= num / den - 1e-12
    print(f"  Lemma 9 (lem:projection): q_H(0, {{1,3}})={q_zS:.6f} >= projection bound for all nu: PASS")


def verify_exploration_prefix_eq():
    print("=== Section 6.1: Odd-edge exploration endpoint-change inequality (eq:prefix) ===")
    # 6-vertex graph: c=0, ball={3,4}, D={3,4}, d=5
    n = 6
    edges = [
        (0, 1, 0.4), (0, 2, 0.5), (1, 2, 0.3),
        (1, 3, 0.45), (2, 4, 0.4), (3, 4, 0.35),
        (3, 5, 0.5), (4, 5, 0.4), (2, 5, 0.25), (1, 4, 0.2)
    ]
    c, d = 0, 5
    ball = {3, 4}
    D = [3, 4]
    F_all, _ = ising_exact(n, edges)
    m = len(edges)
    # Incident edge order at each vertex: ascending edge index
    inc = [[] for _ in range(n)]
    for idx, (u, v, _) in enumerate(edges):
        inc[u].append((idx, v))
        inc[v].append((idx, u))

    # Enumerate ALL odd-edge configurations with boundary {c, d}
    target = (1 << c) ^ (1 << d)
    Z_cd = 0.0
    configs = []
    for em in range(1 << m):
        dp = 0
        w = 1.0
        for idx, (u, v, K) in enumerate(edges):
            if (em >> idx) & 1:
                dp ^= (1 << u) ^ (1 << v)
                w *= math.tanh(K)
        if dp == target:
            Z_cd += w
            configs.append((em, w))

    # Run deterministic exploration from c until first entry into ball or reaching d
    lhs = 0.0
    for em, w in configs:
        prob = w / Z_cd
        tested = set()
        tip = c
        entered = False
        while tip != d:
            if tip in ball:
                entered = True
                break
            # Find first untested incident edge at tip that is odd
            moved = False
            for e_idx, nxt in inc[tip]:
                if e_idx in tested:
                    continue
                tested.add(e_idx)
                if (em >> e_idx) & 1:
                    tip = nxt
                    moved = True
                    break
            assert moved
        if entered:
            H_edges = [edges[idx] for idx in range(m) if idx not in tested]
            F_H, _ = ising_exact(n, H_edges)
            if F_H[tip][d] > 0:
                lhs += prob * sum(F_H[tip][u] / F_H[tip][d] for u in D)
    rhs = sum(F_all[c][u] / F_all[c][d] for u in D)
    assert lhs <= rhs + 1e-12, f"eq:prefix VIOLATED: {lhs} > {rhs}"
    print(f"  eq:prefix check: E[1_entry sum F_H'(y',u)/F_H'(y',d)] = {lhs:.6f} <= RHS = {rhs:.6f}: PASS")


def verify_mst_scale_counting():
    print("=== Lemma 11: MST scale-counting bound in fibres ===")
    rng = random.Random(123)
    L = 2
    c_par, C_par = 0.25, 4.0
    # Bound from proof: sum_{e in MST} sum_{r=L^-k >= |e|/C} |e|/(c*r) <= (N-1) * (C/c) * (L/(L-1))
    bound_fac = (C_par / c_par) * (L / (L - 1.0))
    max_ratio = 0.0
    for _ in range(100):
        N = rng.randint(2, 25)
        pts = [(rng.uniform(0, 1), rng.uniform(0, 1)) for _ in range(N)]
        # Count scales k in [-5, 30] where some pair has distance in [c*L^-k, C*L^-k]
        dists = []
        for i in range(N):
            for j in range(i + 1, N):
                dists.append(math.hypot(pts[i][0] - pts[j][0], pts[i][1] - pts[j][1]))
        cnt = 0
        for k in range(-5, 35):
            r = L ** (-k)
            if any(c_par * r <= d <= C_par * r for d in dists):
                cnt += 1
        ratio = cnt / (N - 1)
        max_ratio = max(max_ratio, ratio)
        assert cnt <= bound_fac * (N - 1) + 1e-9
    print(f"  100 random point clouds: max scales/(N-1) = {max_ratio:.3f} <= MST bound {bound_fac:.3f}: PASS")


if __name__ == "__main__":
    verify_lemmas_7_8_9()
    verify_exploration_prefix_eq()
    verify_mst_scale_counting()
    print("ALL CORE PAPER CHECKS PASSED!")
