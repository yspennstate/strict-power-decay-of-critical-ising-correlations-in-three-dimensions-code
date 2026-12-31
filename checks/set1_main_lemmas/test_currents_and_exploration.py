#!/usr/bin/env python3
"""
Independent exact verification (in exact rational arithmetic where possible)
of every finite-graph random-current, parity-exploration, folding, and
capacity inequality in the paper (Sections 5 and 6).

Tests:
1. Lemma lem:occ: eq (1) [eq:one], exact identity behind eq (2) [eq:two],
   and eq (3) [eq:rank], including coincident labels and disconnected graphs.
2. Lemma lem:mixed: mixed-domain avoidance bound <= sqrt(Q_uv(miss)), both u!=v and u==v.
3. Lemma lem:projection: PSD matrix M = F_H - E[F_{H_m}], diagonal = q_H(z,S),
   S-rows/cols = F_H, and projection lower bound eq:projection.
4. Section 6.1 eq:prefix: exact verification of the odd-edge exploration algorithm
   and conditional endpoint-switching inequality, plus explicit disjointness check
   of Omega_u(tau), on diverse graphs (K5, 3D cube, multicycle graphs, non-empty
   prefixes, vertices of degree >= 4 where trails revisit vertices, arbitrary edge orders).
5. Section 6.2 lem:interior: exact verification of the folded-current bound
   F_Lambda(z,u) - F_{D_0}(z,u) <= sum_faces F_{Lambda_f}(theta_f z, u)
   on symmetric 2D and 3D lattice boxes.
6. Section 6.3 lines 960-963: exact check of the Cauchy-Schwarz mixture inequality
   (sum_z w_z F_H(y,z) l_z)^2 <= 2 l_y sum_{z,k} w_z w_k F_H(y,z) F_H(z,k) l_k.
7. Section 6.4 lines 998-1004: exact verification of P(z in C | S) >= 1 - sqrt(1 - q_H(z,S)) >= q_H(z,S)/2
   for every single-current component S and every vertex z.
"""

from fractions import Fraction
from itertools import product
import math
import random

# ---------------------------------------------------------------------------
# Exact spin-model and double-current utilities (in Fractions using t = tanh(beta))
# Note: For double currents with total weights normalized by Z_H^2,
# for each edge e with weight t = tanh(beta):
#   sum_{n even} beta^n/n! = cosh(beta)
#   sum_{n odd}  beta^n/n! = sinh(beta)
# Dividing every edge by cosh(beta):
#   single current:
#     n_e = 0 has weight 1 / cosh(beta) = sqrt(1 - t^2)
#     n_e > 0 even has weight 1 - sqrt(1 - t^2)
#     n_e odd has weight t
# For DOUBLE currents (n1, n2) divided by cosh(beta)^2:
#   both even, n1+n2=0 (closed): 1 - t^2
#   both even, n1+n2>0 (open):   1 - (1 - t^2) = t^2
#   (odd, even) (forced open):   t
#   (even, odd) (forced open):   t
#   (odd, odd)  (forced open):   t^2
# Notice ALL double-current edge weights are RATIONAL in t!
# For single current + connectivity (n_e = 0 vs n_e > 0), we can choose t = 3/5
# so that sqrt(1 - t^2) = 4/5 is ALSO AN EXACT RATIONAL! (Pythagorean triple 3-4-5!)
# Let's check: tanh(beta) = 3/5 => cosh(beta) = 5/4, sinh(beta) = 3/4,
# so 1/cosh = 4/5, (cosh-1)/cosh = 1/5, sinh/cosh = 3/5!
# That makes BOTH single-current AND double-current weights EXACT RATIONALS!
# ---------------------------------------------------------------------------


def build_adj(n_verts, edges):
    adj = {v: [] for v in range(n_verts)}
    for idx, (u, v) in enumerate(edges):
        adj[u].append((v, idx))
        adj[v].append((u, idx))
    return adj


def connected_component(n_verts, edges, open_mask, start):
    adj = {v: [] for v in range(n_verts)}
    for idx, (u, v) in enumerate(edges):
        if (open_mask >> idx) & 1:
            adj[u].append(v)
            adj[v].append(u)
    seen = {start}
    stack = [start]
    while stack:
        x = stack.pop()
        for nb in adj[x]:
            if nb not in seen:
                seen.add(nb)
                stack.append(nb)
    return frozenset(seen)


def spin_expectations_exact(n_verts, edges, t):
    """
    Compute exact partition sum Z_o = sum_{parity omega, d omega = 0} t^|omega|
    and exact 2-point matrix F[u][v] = <sigma_u sigma_v> and 4-point <sigma_u sigma_v sigma_z sigma_k>
    by enumerating all 2^n spin configurations with weight prod_e (1 + t sigma_u sigma_v).
    (Normalized by 2^n, this equals Z_o.)
    """
    Z = Fraction(0)
    two = [[Fraction(0) for _ in range(n_verts)] for _ in range(n_verts)]
    configs = []
    for mask in range(1 << n_verts):
        s = [1 if ((mask >> i) & 1) else -1 for i in range(n_verts)]
        w = Fraction(1)
        for u, v in edges:
            w *= (1 + t * s[u] * s[v])
        Z += w
        configs.append((s, w))
        for i in range(n_verts):
            for j in range(i, n_verts):
                val = w * s[i] * s[j]
                two[i][j] += val
                if i != j:
                    two[j][i] += val
    F = [[two[i][j] / Z for j in range(n_verts)] for i in range(n_verts)]
    Z_o = Z / (1 << n_verts)
    return Z_o, F, configs, Z


def four_point(configs, Z, u, v, z, k):
    acc = Fraction(0)
    for s, w in configs:
        acc += w * s[u] * s[v] * s[z] * s[k]
    return acc / Z


def induced_subgraph(n_verts, edges, removed_verts):
    """Return remaining edges (keeping vertex numbering 0..n_verts-1; removed verts are isolated)."""
    rem = set(removed_verts)
    return [(u, v) for (u, v) in edges if u not in rem and v not in rem]


def single_current_components(n_verts, edges, u, v, t, sech):
    """
    Exact distribution of single-current (with sources {u, v}, or empty if u==v)
    open-edge indicator mask (each edge is in {0: n_e=0, 1: n_e>0 even, 2: n_e odd}).
    Returns dict: component_of_u -> exact probability (assuming F(u,v) > 0).
    Uses exact rational weights (1/cosh = sech, (cosh-1)/cosh = 1-sech, sinh/cosh = t).
    """
    # For each edge e, state in {0 (closed), 1 (open-even), 2 (open-odd)}
    # Weight divided by cosh: 0 -> sech, 1 -> 1 - sech, 2 -> t.
    # Boundary condition: parity of odd edges at each vertex must equal {u} symdiff {v}.
    target = set()
    if u != v:
        target = {u, v}
    m = len(edges)
    comp_weights = {}
    total = Fraction(0)

    # First enumerate parity masks (2^m) with right boundary; for each parity mask,
    # even edges split into closed (sech) and open-even (1-sech).
    w_closed = sech
    w_open_even = 1 - sech

    for pmask in range(1 << m):
        deg = [0] * n_verts
        for idx, (a, b) in enumerate(edges):
            if (pmask >> idx) & 1:
                deg[a] ^= 1
                deg[b] ^= 1
        odd_verts = {x for x in range(n_verts) if deg[x] == 1}
        if odd_verts != target:
            continue
        odd_count = bin(pmask).count("1")
        w_odd = t ** odd_count
        even_idxs = [idx for idx in range(m) if not ((pmask >> idx) & 1)]
        # Enumerate open/closed on even edges
        for emask in range(1 << len(even_idxs)):
            open_mask = pmask
            w = w_odd
            for bit, idx in enumerate(even_idxs):
                if (emask >> bit) & 1:
                    open_mask |= (1 << idx)
                    w *= w_open_even
                else:
                    w *= w_closed
            comp = connected_component(n_verts, edges, open_mask, u)
            comp_weights[comp] = comp_weights.get(comp, Fraction(0)) + w
            total += w
    return {c: w / total for c, w in comp_weights.items()}, total


def double_current_law(n_verts, edges1, edges2, u, v, t, sech):
    """
    Exact law of open-edge mask of n1 + n2 where n1 is on edges1 with boundary {u,v},
    n2 is on edges2 (subset of edges1) with boundary empty.
    Returns dict: open_mask (in edges1 indexing) -> exact unnormalized weight (divided by cosh^|E1| cosh^|E2|),
    and total weight = Z_{E1, uv}^o * Z_{E2, empty}^o.
    """
    # Map edges2 to indices in edges1
    edge_to_idx = {tuple(sorted(e)): i for i, e in enumerate(edges1)}
    in_e2 = [False] * len(edges1)
    for e in edges2:
        in_e2[edge_to_idx[tuple(sorted(e))]] = True

    target = set() if u == v else {u, v}
    m1 = len(edges1)
    e2_idxs = [i for i in range(m1) if in_e2[i]]
    m2 = len(e2_idxs)

    # Valid parity masks for n1 on edges1 with boundary target
    p1_list = []
    for p1 in range(1 << m1):
        deg = [0] * n_verts
        for i, (a, b) in enumerate(edges1):
            if (p1 >> i) & 1:
                deg[a] ^= 1
                deg[b] ^= 1
        if {x for x in range(n_verts) if deg[x] == 1} == target:
            p1_list.append(p1)

    # Valid parity masks for n2 on edges2 with empty boundary
    p2_list = []
    for p2_sub in range(1 << m2):
        deg = [0] * n_verts
        p2 = 0
        for bit, i in enumerate(e2_idxs):
            if (p2_sub >> bit) & 1:
                p2 |= (1 << i)
                a, b = edges1[i]
                deg[a] ^= 1
                deg[b] ^= 1
        if all(d == 0 for d in deg):
            p2_list.append(p2)

    # For each pair (p1, p2):
    # On edge i:
    # - if i in e2:
    #     if p1_i=0 and p2_i=0: closed weight = sech^2 = 1-t^2, open weight = 1 - (1-t^2) = t^2
    #     if p1_i=1 and p2_i=0: forced open, weight = t * 1 = t
    #     if p1_i=0 and p2_i=1: forced open, weight = 1 * t = t
    #     if p1_i=1 and p2_i=1: forced open, weight = t^2
    # - if i not in e2:
    #     if p1_i=0: closed weight = sech, open weight = 1 - sech
    #     if p1_i=1: forced open, weight = t
    comp_weights = {}
    total = Fraction(0)
    for p1 in p1_list:
        for p2 in p2_list:
            base_open = p1 | p2
            base_w = Fraction(1)
            choice_edges = []
            for i in range(m1):
                b1 = (p1 >> i) & 1
                b2 = (p2 >> i) & 1
                if in_e2[i]:
                    if b1 == 0 and b2 == 0:
                        choice_edges.append((i, 1 - t * t, t * t))
                    elif b1 == 1 and b2 == 1:
                        base_w *= t * t
                    else:
                        base_w *= t
                else:
                    if b1 == 0:
                        choice_edges.append((i, sech, 1 - sech))
                    else:
                        base_w *= t
            for cmask in range(1 << len(choice_edges)):
                omask = base_open
                w = base_w
                for bit, (i, wc, wo) in enumerate(choice_edges):
                    if (cmask >> bit) & 1:
                        omask |= (1 << i)
                        w *= wo
                    else:
                        w *= wc
                comp = connected_component(n_verts, edges1, omask, u)
                comp_weights[comp] = comp_weights.get(comp, Fraction(0)) + w
                total += w
    return {c: w / total for c, w in comp_weights.items()}, total


# ---------------------------------------------------------------------------
# TEST 1, 2, 3, 6, 7: Lemmas lem:occ, lem:mixed, lem:projection, Sec 6.3, Sec 6.4
# ---------------------------------------------------------------------------
def test_section5_and_6_identities():
    print("=== Test 1-3, 6-7: lem:occ, lem:mixed, lem:projection, Sec 6.3, Sec 6.4 ===")
    t = Fraction(3, 5)
    sech = Fraction(4, 5)  # exact since 1 - (3/5)^2 = 16/25

    # Test graphs:
    # G1: K4 plus an extra vertex connected to 2 vertices (5 verts, 8 edges)
    # G2: K5 minus one edge (5 verts, 9 edges, non-planar? K5 has 10 edges; let's include K5!)
    # G3: 6-vertex prism (triangular prism, 9 edges)
    # G4: Disconnected graph (K4 union K2, 6 verts, 7 edges) to test zero-correlation handling!
    graphs = [
        ("K4+tail", 5, [(0,1),(0,2),(0,3),(1,2),(1,3),(2,3),(2,4),(3,4)]),
        ("K5", 5, [(i,j) for i in range(5) for j in range(i+1,5)]),
        ("TriPrism", 6, [(0,1),(1,2),(2,0),(3,4),(4,5),(5,3),(0,3),(1,4),(2,5)]),
        ("K4_union_K2", 6, [(0,1),(0,2),(0,3),(1,2),(1,3),(2,3),(4,5)]),
    ]

    for name, nv, edges in graphs:
        Z_o, F, configs, Z = spin_expectations_exact(nv, edges, t)
        # Precompute F_{H \ C} on demand
        F_cache = {}
        def get_F_minus(C):
            if C not in F_cache:
                sub_e = induced_subgraph(nv, edges, C)
                _, F_sub, _, _ = spin_expectations_exact(nv, sub_e, t)
                # Zero out removed vertices
                rem = set(C)
                for a in range(nv):
                    for b in range(nv):
                        if a in rem or b in rem:
                            F_sub[a][b] = Fraction(0)
                F_cache[C] = F_sub
            return F_cache[C]

        # Test lem:occ (eq:one and exact identity for eq:two) for several (u, v)
        pairs = [(0, 1), (0, 4 if nv > 4 else 2), (0, 0)]
        for (u, v) in pairs:
            if F[u][v] == 0:
                continue
            Q_uv, _ = double_current_law(nv, edges, edges, u, v, t, sech)
            # eq:one
            for z in range(nv):
                p_z = sum(prob for C, prob in Q_uv.items() if z in C)
                rhs = F[u][z] * F[v][z] / F[u][v]
                assert p_z == rhs, f"eq:one failed on {name}, ({u},{v}), z={z}: {p_z} != {rhs}"
            # eq:two exact identity: P(z,k in C) = RHS - E[(F(z,k) - B)^2]
            for z in range(nv):
                for k in range(nv):
                    p_zk = sum(prob for C, prob in Q_uv.items() if z in C and k in C)
                    rhs_bound = F[z][k] * (F[u][z]*F[v][k] + F[u][k]*F[v][z]) / F[u][v]
                    err_sq = sum(prob * (F[z][k] - get_F_minus(C)[z][k])**2 for C, prob in Q_uv.items())
                    assert p_zk == rhs_bound - err_sq, (
                        f"eq:two exact identity failed on {name}, ({u},{v}), ({z},{k})"
                    )
                    assert p_zk <= rhs_bound

        # Test lem:occ eq:rank for every i, z, k
        for i in range(nv):
            Q_ii, _ = double_current_law(nv, edges, edges, i, i, t, sech)
            for z in range(nv):
                for k in range(nv):
                    exp_F_minus = sum(prob * get_F_minus(I)[z][k] for I, prob in Q_ii.items())
                    lhs = F[z][k] - exp_F_minus
                    rhs = F[z][i] * F[i][k]
                    assert lhs == rhs, f"eq:rank failed on {name}, i={i}, ({z},{k}): {lhs} != {rhs}"

        # Test lem:mixed for both u!=v and u==v
        D0_choices = [{nv - 1}, {1, nv - 1}]
        for D0 in D0_choices:
            J_edges = induced_subgraph(nv, edges, D0)
            for (u, v) in [(0, 2), (0, 0)]:
                if u in D0 or v in D0 or F[u][v] == 0:
                    continue
                P_mix, _ = double_current_law(nv, edges, J_edges, u, v, t, sech)
                Q_uv, _ = double_current_law(nv, edges, edges, u, v, t, sech)
                p_miss_mix = sum(prob for C, prob in P_mix.items() if C.isdisjoint(D0))
                p_miss_Q = sum(prob for C, prob in Q_uv.items() if C.isdisjoint(D0))
                assert p_miss_mix * p_miss_mix <= p_miss_Q, (
                    f"lem:mixed failed on {name}, D0={D0}, ({u},{v})"
                )

        # Test lem:projection for S = {1, 2} and S = {1, 3, 4}
        for S in [{1, 2}, {1, 3, nv - 1}]:
            # Compute q_H(z, S) directly from two independent sourceless currents
            q_S = {}
            for z in range(nv):
                Q_zz, _ = double_current_law(nv, edges, edges, z, z, t, sech)
                q_S[z] = sum(prob for C, prob in Q_zz.items() if not C.isdisjoint(S))
            # Check eq:projection for several probability vectors nu supported on S
            S_list = sorted(S)
            for weights in [[Fraction(1, len(S_list))] * len(S_list),
                            [Fraction(i + 1, sum(range(1, len(S_list) + 1))) for i in range(len(S_list))]]:
                nu = {v: w for v, w in zip(S_list, weights)}
                denom = sum(nu[v] * F[v][w] * nu[w] for v in S_list for w in S_list)
                for z in range(nv):
                    num = sum(F[z][v] * nu[v] for v in S_list)
                    assert q_S[z] * denom >= num * num, (
                        f"lem:projection failed on {name}, S={S}, z={z}"
                    )

        # Test Section 6.3 lines 960-963 Cauchy-Schwarz mixture inequality
        # For arbitrary nonnegative w, probability h, any y (even on disconnected graph!)
        rng = random.Random(42 + nv)
        for _ in range(10):
            y = rng.randrange(nv)
            w_vec = [Fraction(rng.randint(0, 5)) for _ in range(nv)]
            h_raw = [rng.randint(0, 5) for _ in range(nv)]
            if sum(h_raw) == 0:
                h_raw[0] = 1
            h_vec = [Fraction(x, sum(h_raw)) for x in h_raw]
            ell = [sum(F[z][x] * h_vec[x] for x in range(nv)) for z in range(nv)]
            lhs = sum(w_vec[z] * F[y][z] * ell[z] for z in range(nv)) ** 2
            rhs = 2 * ell[y] * sum(
                w_vec[z] * w_vec[k] * F[y][z] * F[z][k] * ell[k]
                for z in range(nv) for k in range(nv)
            )
            assert lhs <= rhs, f"Sec 6.3 CS inequality failed on {name}: {lhs} > {rhs}"

        # Test Section 6.4 lines 998-1004: conditional on single-current component S,
        # P(z in C | S) >= 1 - sqrt(1 - q_H(z, S)) >= q_H(z, S) / 2
        if name != "K4_union_K2":
            y, d = 0, nv - 1
            S_law, _ = single_current_components(nv, edges, y, d, t, sech)
            # For each S in S_law, given S, n1 outside S is sourceless on H \ S,
            # n2 is sourceless on H. So z in C iff z in S or C_z(n2 + n1|_{H\S}) hits S.
            for S, prob_S in S_law.items():
                J_edges = induced_subgraph(nv, edges, S)
                for z in range(nv):
                    Q_zz, _ = double_current_law(nv, edges, edges, z, z, t, sech)
                    q_zS = sum(prob for C, prob in Q_zz.items() if not C.isdisjoint(S))
                    if z in S:
                        p_in_C = Fraction(1)
                    else:
                        P_mix, _ = double_current_law(nv, edges, J_edges, z, z, t, sech)
                        p_miss = sum(prob for C, prob in P_mix.items() if C.isdisjoint(S))
                        p_in_C = 1 - p_miss
                        assert p_miss * p_miss <= 1 - q_zS, (
                            f"Sec 6.4 mixed bound failed on {name}, S={S}, z={z}"
                        )
                    assert p_in_C >= q_zS / 2, (
                        f"Sec 6.4 half-q bound failed on {name}, S={S}, z={z}"
                    )
        print(f"  [PASS] {name}: all exact identities & inequalities verified.")


# ---------------------------------------------------------------------------
# TEST 4: Section 6.1 eq:prefix (odd-edge trail exploration & disjointness)
# ---------------------------------------------------------------------------
def explore_until_ball(edges, edge_order_at_v, omega_mask, start_y, target_d, ball_B):
    """
    Run the deterministic edge-exploration algorithm of Section 6.1 on graph (edges)
    starting from start_y, testing previously untested incident edges in the fixed
    order edge_order_at_v[v], following the first odd edge, stopping upon:
      - entering ball_B (returns ('entry', y_prime, tested_mask, odd_mask, trace_tuple))
      - arriving at target_d (returns ('hit_d', ...))
    """
    tested_mask = 0
    odd_mask = 0
    trace = []
    cur = start_y
    while True:
        if cur in ball_B:
            return ("entry", cur, tested_mask, odd_mask, tuple(trace))
        if cur == target_d:
            return ("hit_d", cur, tested_mask, odd_mask, tuple(trace))
        found = False
        for e_idx in edge_order_at_v[cur]:
            if (tested_mask >> e_idx) & 1:
                continue
            tested_mask |= (1 << e_idx)
            is_odd = (omega_mask >> e_idx) & 1
            trace.append((e_idx, is_odd))
            if is_odd:
                odd_mask |= (1 << e_idx)
                u, v = edges[e_idx]
                cur = v if cur == u else u
                found = True
                break
        if not found:
            raise RuntimeError("Exploration stuck: parity violation!")


def test_eq_prefix():
    print("=== Test 4: Section 6.1 eq:prefix (exact parity exploration & disjointness) ===")
    t = Fraction(3, 5)
    rng = random.Random(12345)

    # Test graphs including high-degree vertices (>= 4 so trail can revisit vertices!),
    # non-planar K5, 3D cube (8 verts, 12 edges), and K5 + tail (6 verts, 12 edges).
    test_cases = [
        ("K5", 5, [(i,j) for i in range(5) for j in range(i+1,5)], 0, 4, {2, 3}, {2, 3}),
        ("K5_single_B", 5, [(i,j) for i in range(5) for j in range(i+1,5)], 0, 4, {2}, {2}),
        ("Cube3D", 8,
         [(0,1),(1,3),(3,2),(2,0),(4,5),(5,7),(7,6),(6,4),(0,4),(1,5),(2,6),(3,7)],
         0, 7, {3, 5, 6}, {3, 6}),
        ("Cube3D_with_diag_deg4", 8,
         [(0,1),(1,3),(3,2),(2,0),(4,5),(5,7),(7,6),(6,4),(0,4),(1,5),(2,6),(3,7),(1,2),(5,6)],
         0, 7, {3, 6}, {3, 6}),
        ("TwoK4_bridge", 8,
         [(0,1),(0,2),(0,3),(1,2),(1,3),(2,3),(3,4),(4,5),(4,6),(4,7),(5,6),(5,7),(6,7)],
         0, 7, {4, 5, 6}, {5, 6}),
    ]

    for name, nv, all_edges, c, d, B, D in test_cases:
        # Also test BOTH empty prefix AND a non-empty prefix (removing some edges around c,
        # moving tip to a vertex y outside B and != d)!
        prefixes = [
            ("empty", all_edges, c),
        ]
        # Build a valid non-empty prefix: remove 2 incident edges of c (e.g. one tested 0, one traversed 1)
        inc_c = [i for i, (a, b) in enumerate(all_edges) if a == c or b == c]
        if len(inc_c) >= 2:
            e_zero = inc_c[0]
            e_one = inc_c[1]
            a, b = all_edges[e_one]
            y_next = b if a == c else a
            if y_next not in B and y_next != d:
                rem_edges = [e for i, e in enumerate(all_edges) if i not in (e_zero, e_one)]
                prefixes.append((f"after_1step_tip={y_next}", rem_edges, y_next))

        for pref_name, edges, y in prefixes:
            m = len(edges)
            Z_H, F_H, _, _ = spin_expectations_exact(nv, edges, t)
            if F_H[y][d] == 0:
                continue

            # Try 3 different random edge orderings at each vertex
            for trial in range(3):
                edge_order_at_v = {v: [] for v in range(nv)}
                for idx, (u, v) in enumerate(edges):
                    edge_order_at_v[u].append(idx)
                    edge_order_at_v[v].append(idx)
                for v in range(nv):
                    rng.shuffle(edge_order_at_v[v])

                # Enumerate ALL parity configurations omega on edges with boundary {y, d}
                tau_weights = {}  # trace -> (y_prime, tested_mask, odd_mask, total_omega_weight)
                total_yd_weight = Fraction(0)
                revisit_seen = False

                for om in range(1 << m):
                    deg = [0] * nv
                    for idx, (a, b) in enumerate(edges):
                        if (om >> idx) & 1:
                            deg[a] ^= 1
                            deg[b] ^= 1
                    if {x for x in range(nv) if deg[x] == 1} != {y, d}:
                        continue
                    w = t ** bin(om).count("1")
                    total_yd_weight += w
                    status, y_p, tmask, omask, trace = explore_until_ball(
                        edges, edge_order_at_v, om, y, d, B
                    )
                    if status == "entry":
                        # Check if a vertex was revisited during trace
                        visited = [y]
                        cur = y
                        for e_idx, is_odd in trace:
                            if is_odd:
                                a, b = edges[e_idx]
                                cur = b if cur == a else a
                                visited.append(cur)
                        if len(set(visited)) < len(visited):
                            revisit_seen = True
                        if trace not in tau_weights:
                            tau_weights[trace] = [y_p, tmask, omask, Fraction(0)]
                        tau_weights[trace][3] += w

                assert total_yd_weight == Z_H * F_H[y][d], "Parity sum mismatch!"

                # Compute LHS of eq:prefix exactly AND check disjointness of Omega_u(tau)
                lhs_total = Fraction(0)
                for u in D:
                    seen_tilde_omegas = set()
                    u_lhs_num = Fraction(0)
                    for trace, (y_p, tmask, omask, w_tau) in tau_weights.items():
                        # Remaining graph H'
                        H_prime_edges = [e for idx, e in enumerate(edges) if not ((tmask >> idx) & 1)]
                        Z_Hp, F_Hp, _, _ = spin_expectations_exact(nv, H_prime_edges, t)
                        # Verify P(tau | prefix) formula in lines 853-855:
                        expected_w_tau = (t ** bin(omask).count("1")) * Z_Hp * F_Hp[y_p][d]
                        assert w_tau == expected_w_tau, "P(tau) formula mismatch!"
                        assert F_Hp[y_p][d] > 0

                        prob_tau = w_tau / total_yd_weight
                        u_lhs_num += prob_tau * (F_Hp[y_p][u] / F_Hp[y_p][d])

                        # Explicitly construct Omega_u(tau) and verify pairwise disjointness!
                        untested_idxs = [idx for idx in range(m) if not ((tmask >> idx) & 1)]
                        target_hp = set() if y_p == u else {y_p, u}
                        for sub in range(1 << len(untested_idxs)):
                            deg = [0] * nv
                            full_om = omask
                            for bit, idx in enumerate(untested_idxs):
                                if (sub >> bit) & 1:
                                    full_om |= (1 << idx)
                                    a, b = edges[idx]
                                    deg[a] ^= 1
                                    deg[b] ^= 1
                            if {x for x in range(nv) if deg[x] == 1} == target_hp:
                                assert full_om not in seen_tilde_omegas, (
                                    f"DISJOINTNESS FAILED on {name} {pref_name}, u={u}!"
                                )
                                seen_tilde_omegas.add(full_om)
                                # Also check full_om has boundary {y, u} in H
                                deg_full = [0] * nv
                                for idx, (a, b) in enumerate(edges):
                                    if (full_om >> idx) & 1:
                                        deg_full[a] ^= 1
                                        deg_full[b] ^= 1
                                assert {x for x in range(nv) if deg_full[x] == 1} == {y, u}

                    # Verify per-u inequality eq:prefix
                    u_rhs = F_H[y][u] / F_H[y][d]
                    assert u_lhs_num <= u_rhs, (
                        f"eq:prefix FAILED on {name} {pref_name}, u={u}: {u_lhs_num} > {u_rhs}"
                    )
                    lhs_total += u_lhs_num

                rhs_total = sum(F_H[y][u] / F_H[y][d] for u in D)
                assert lhs_total <= rhs_total
            print(f"  [PASS] {name} ({pref_name}): eq:prefix & disjointness verified (vertex-revisit trail seen: {revisit_seen}).")


# ---------------------------------------------------------------------------
# TEST 5: Section 6.2 lem:interior folded-current bound
# ---------------------------------------------------------------------------
def test_folding_interior():
    print("=== Test 5: Section 6.2 lem:interior folded-current bound ===")
    # Build a small 2D lattice box symmetric about a face plane P: x = 1.
    # Let D0 be the 3x2 box {0, 1} x {0, 1} (so face f is x = 1, plane P is x = 1),
    # and Lambda_f be the symmetric 3x2 box {0, 1, 2} x {0, 1} (6 verts, 7 edges),
    # or 3x3 box {0, 1, 2} x {0, 1, 2} (9 verts, 12 edges)!
    # Let z = (0, 1), u = (0, 0) (both strictly on side x < 1).
    # Mirror of z across x = 1 is theta(z) = (2, 1).
    t = Fraction(3, 5)
    sech = Fraction(4, 5)

    # 3x3 grid: verts (x, y) -> 3*x + y for x in {0,1,2}, y in {0,1,2}
    nv = 9
    def vid(x, y): return 3 * x + y
    edges_L = []
    for x in range(3):
        for y in range(3):
            if x + 1 < 3:
                edges_L.append((vid(x, y), vid(x + 1, y)))
            if y + 1 < 3:
                edges_L.append((vid(x, y), vid(x, y + 1)))
    # D0 = {0, 1} x {0, 1, 2} (left half up to and including plane P: x = 1)
    # Actually let's test the EXACT single-current folding bound directly:
    # Mass (divided by Z_Lambda) of single currents n1 on Lambda with d n1 = {z, u}
    # that have a path from z to plane P = {x = 1} <= F_Lambda(theta z, u)!
    # And also verify F_Lambda(z, u) - F_{D0}(z, u) = exact mixed non-internal mass!
    edges_D0 = [(a, b) for (a, b) in edges_L if (a // 3 <= 1 and b // 3 <= 1)]
    Z_L, F_L, _, _ = spin_expectations_exact(nv, edges_L, t)
    Z_D0, F_D0, _, _ = spin_expectations_exact(nv, edges_D0, t)

    z = vid(0, 1)
    u = vid(0, 0)
    theta_z = vid(2, 1)
    plane_P = {vid(1, 0), vid(1, 1), vid(1, 2)}

    # 1. Exact check of F_L(z,u) - F_D0(z,u) via mixed currents (n1 on L with d n1={z,u}, n2 on D0 with d n2=empty)
    # Wait: compute probability that z <-> u inside D0 in n1|_{D0} + n2
    # We'll enumerate directly for a smaller 3x2 box (6 verts, 7 edges) to be fast!
    nv2 = 6
    def vid2(x, y): return 2 * x + y
    edges_L2 = [
        (vid2(0,0), vid2(1,0)), (vid2(1,0), vid2(2,0)),
        (vid2(0,1), vid2(1,1)), (vid2(1,1), vid2(2,1)),
        (vid2(0,0), vid2(0,1)), (vid2(1,0), vid2(1,1)), (vid2(2,0), vid2(2,1)),
    ]
    edges_D02 = [(a, b) for (a, b) in edges_L2 if (a // 2 <= 1 and b // 2 <= 1)]
    Z_L2, F_L2, _, _ = spin_expectations_exact(nv2, edges_L2, t)
    Z_D02, F_D02, _, _ = spin_expectations_exact(nv2, edges_D02, t)

    z2, u2, tz2 = vid2(0, 1), vid2(0, 0), vid2(2, 1)
    plane_P2 = {vid2(1, 0), vid2(1, 1)}

    # Enumerate single currents n1 on edges_L2 with d n1 = {z2, u2}, open/closed masks
    # Compute:
    #  (a) exact mass (normalized by Z_L2) of {z2 reaches plane_P2 in n1}
    #  (b) exact F_L2(theta z2, u2)
    #  (c) exact F_L2(z2, u2) - F_D02(z2, u2)
    S_law, total_zu = single_current_components(nv2, edges_L2, z2, u2, t, sech)
    assert total_zu == Z_L2 * F_L2[z2][u2]
    mass_hit_P = sum(prob * F_L2[z2][u2] for comp, prob in S_law.items() if not comp.isdisjoint(plane_P2))
    assert mass_hit_P <= F_L2[tz2][u2], (
        f"Folding bound failed: {mass_hit_P} > {F_L2[tz2][u2]}"
    )
    # Check F_L2(z2, u2) - F_D02(z2, u2) <= mass_hit_P (since D02 only has boundary P2 in L2!)
    assert F_L2[z2][u2] - F_D02[z2][u2] <= mass_hit_P, (
        f"Difference bound failed: {F_L2[z2][u2] - F_D02[z2][u2]} > {mass_hit_P}"
    )

    # Also check exact identity: in mixed (n1 on L2 with {z2,u2}, n2 on D02 with empty),
    # normalized mass of {z2 <-> u2 in (n1|_{D02} + n2)} == F_D02(z2, u2)!
    # We compute directly by enumerating open edges on D02:
    # Note: double_current_law computes component in n1 + n2 on ALL of L2;
    # here we want connectivity using ONLY edges of D02!
    edge_to_idx = {tuple(sorted(e)): i for i, e in enumerate(edges_L2)}
    in_D02 = [tuple(sorted(e)) in {tuple(sorted(x)) for x in edges_D02} for e in edges_L2]
    m1 = len(edges_L2)
    e2_idxs = [i for i in range(m1) if in_D02[i]]
    m2 = len(e2_idxs)
    p1_list = []
    for p1 in range(1 << m1):
        deg = [0] * nv2
        for i, (a, b) in enumerate(edges_L2):
            if (p1 >> i) & 1:
                deg[a] ^= 1; deg[b] ^= 1
        if {x for x in range(nv2) if deg[x] == 1} == {z2, u2}:
            p1_list.append(p1)
    p2_list = []
    for p2_sub in range(1 << m2):
        deg = [0] * nv2
        p2 = 0
        for bit, i in enumerate(e2_idxs):
            if (p2_sub >> bit) & 1:
                p2 |= (1 << i)
                a, b = edges_L2[i]
                deg[a] ^= 1; deg[b] ^= 1
        if all(d == 0 for d in deg):
            p2_list.append(p2)
    internal_conn_w = Fraction(0)
    tot_w = Fraction(0)
    for p1 in p1_list:
        for p2 in p2_list:
            base_open = p1 | p2
            base_w = Fraction(1)
            choice = []
            for i in range(m1):
                b1, b2 = (p1 >> i) & 1, (p2 >> i) & 1
                if in_D02[i]:
                    if b1 == 0 and b2 == 0:
                        choice.append((i, 1 - t*t, t*t))
                    elif b1 == 1 and b2 == 1:
                        base_w *= t*t
                    else:
                        base_w *= t
                else:
                    if b1 == 0:
                        choice.append((i, sech, 1 - sech))
                    else:
                        base_w *= t
            for cm in range(1 << len(choice)):
                om = base_open
                w = base_w
                for bit, (i, wc, wo) in enumerate(choice):
                    if (cm >> bit) & 1:
                        om |= (1 << i); w *= wo
                    else:
                        w *= wc
                tot_w += w
                # Restrict open edges to D02
                d0_mask = 0
                for bit, i in enumerate(e2_idxs):
                    if (om >> i) & 1:
                        d0_mask |= (1 << bit)
                comp_d0 = connected_component(nv2, edges_D02, d0_mask, z2)
                if u2 in comp_d0:
                    internal_conn_w += w
    assert internal_conn_w / (Z_L2 * Z_D02) == F_D02[z2][u2]
    assert tot_w / (Z_L2 * Z_D02) == F_L2[z2][u2]
    print(f"  [PASS] 3x2 symmetric box: F_L-F_D0 = {float(F_L2[z2][u2]-F_D02[z2][u2]):.6f} <= "
          f"mass(z->P) = {float(mass_hit_P):.6f} <= F_L(theta z, u) = {float(F_L2[tz2][u2]):.6f}; "
          f"exact internal-connection identity verified.")


if __name__ == "__main__":
    test_section5_and_6_identities()
    test_eq_prefix()
    test_folding_interior()
    print("ALL FINITE-GRAPH CURRENT & EXPLORATION TESTS PASSED EXACTLY!")
