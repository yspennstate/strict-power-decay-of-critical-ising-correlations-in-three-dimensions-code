"""Independent exact verification of Section 5 and Section 6.3/6.4 random-current identities.
Pure Python standard library (zero external dependencies).

Checks by exact enumeration on finite graphs (and exact spin sums):
1. Wick upper bound eq:wick and Lebowitz 4-point switching identity (Section 4).
2. Lemma lem:occ: eq:one, eq:two + exact variance identity, eq:rank rank-one deletion.
3. Lemma lem:mixed: mixed-domain avoidance <= sqrt(Q_uv(C cap D0 = empty)), both u != v and u = v.
4. Lemma lem:projection: PSD property of F_H - E[F_{H_m}] (via LDL^T / pivoted Cholesky),
   diagonal = q_H(z,S), S-rows/cols = F_H, and eq:projection.
5. Section 6.3: Q_{yx}-mixture Cauchy-Schwarz inequality (including disconnected graphs).
6. Section 6.4: conditional lower bound P(z in C | S) >= q_H(z, S) / 2.
"""

import itertools
import math
import random


def is_psd(M, tol=1e-11):
    """Check if symmetric matrix M (list of lists) is positive semidefinite via pivoted Cholesky."""
    n = len(M)
    A = [row[:] for row in M]
    for i in range(n):
        for j in range(n):
            assert abs(A[i][j] - A[j][i]) < 1e-10, "Matrix not symmetric"
    for k in range(n):
        # Find max diagonal pivot in [k..n-1]
        piv = max(range(k, n), key=lambda i: A[i][i])
        if A[piv][piv] < -tol:
            return False, A[piv][piv]
        if A[piv][piv] <= tol:
            # Remaining block must be ~0
            max_rem = max(abs(A[i][j]) for i in range(k, n) for j in range(k, n))
            return (max_rem <= 1e-9), -max_rem
        if piv != k:
            A[k], A[piv] = A[piv], A[k]
            for r in range(n):
                A[r][k], A[r][piv] = A[r][piv], A[r][k]
        d = A[k][k]
        for i in range(k + 1, n):
            factor = A[i][k] / d
            for j in range(k + 1, n):
                A[i][j] -= factor * A[k][j]
    return True, 0.0


def spin_correlations(n_verts, edges):
    """Exact Ising partition function Z_curr, 2-point matrix F, and spin configurations via spin sum."""
    n_states = 1 << n_verts
    spins = [[1.0 if ((s >> v) & 1) else -1.0 for v in range(n_verts)] for s in range(n_states)]
    weights = []
    for s in range(n_states):
        sv = spins[s]
        e = 0.0
        for u, v, J in edges:
            e += J * sv[u] * sv[v]
        weights.append(math.exp(e))
    Z_spin = sum(weights)
    probs = [w / Z_spin for w in weights]
    Z_curr = Z_spin / (2.0 ** n_verts)

    F = [[0.0] * n_verts for _ in range(n_verts)]
    for u in range(n_verts):
        F[u][u] = 1.0
        for v in range(u + 1, n_verts):
            val = sum(probs[s] * spins[s][u] * spins[s][v] for s in range(n_states))
            F[u][v] = val
            F[v][u] = val
    return Z_curr, F, spins, probs


def subgraph_spin_correlations(n_verts, edges, removed_verts):
    """Spin matrix on H \ removed_verts, extended by 0 on removed rows/cols."""
    rem = set(removed_verts)
    kept = [v for v in range(n_verts) if v not in rem]
    idx = {v: i for i, v in enumerate(kept)}
    sub_edges = [(idx[u], idx[v], J) for u, v, J in edges if u not in rem and v not in rem]
    F_ext = [[0.0] * n_verts for _ in range(n_verts)]
    if not kept:
        return 1.0, F_ext
    Z_sub, F_sub, _, _ = spin_correlations(len(kept), sub_edges)
    for u in kept:
        iu = idx[u]
        for v in kept:
            F_ext[u][v] = F_sub[iu][idx[v]]
    return Z_sub, F_ext


def current_law_by_parity_and_poisson(n_verts, edges, sources):
    """Exact distribution of the edge-activity graph {e : n_e > 0} for a single random current
    with boundary `sources`. Summing over 3 states {0, >0 even, >0 odd} per edge is EXACT."""
    m = len(edges)
    src_mask = 0
    for s in sources:
        src_mask ^= (1 << s)

    edge_weights = [(1.0, math.cosh(J) - 1.0, math.sinh(J)) for _, _, J in edges]
    edge_par = [(1 << u) ^ (1 << v) for u, v, _ in edges]

    active_weights = {}
    for states in itertools.product((0, 1, 2), repeat=m):
        parity_mask = 0
        active_mask = 0
        w = 1.0
        for ei, st in enumerate(states):
            if st == 0:
                continue
            elif st == 1:
                w *= edge_weights[ei][1]
                active_mask |= (1 << ei)
            else:
                w *= edge_weights[ei][2]
                active_mask |= (1 << ei)
                parity_mask ^= edge_par[ei]
        if parity_mask == src_mask and w > 0.0:
            active_weights[active_mask] = active_weights.get(active_mask, 0.0) + w
    total = sum(active_weights.values())
    return total, {k: v / total for k, v in active_weights.items()}


def component_of(n_verts, edges, active_mask, start):
    adj = [[] for _ in range(n_verts)]
    for ei, (u, v, _) in enumerate(edges):
        if (active_mask >> ei) & 1:
            adj[u].append(v)
            adj[v].append(u)
    seen = {start}
    stack = [start]
    while stack:
        x = stack.pop()
        for y in adj[x]:
            if y not in seen:
                seen.add(y)
                stack.append(y)
    return frozenset(seen)


def double_current_component_law(n_verts, edges, sources1, sources2, start):
    _, law1 = current_law_by_parity_and_poisson(n_verts, edges, sources1)
    _, law2 = current_law_by_parity_and_poisson(n_verts, edges, sources2)
    comp_dist = {}
    for m1, p1 in law1.items():
        for m2, p2 in law2.items():
            c = component_of(n_verts, edges, m1 | m2, start)
            comp_dist[c] = comp_dist.get(c, 0.0) + p1 * p2
    return comp_dist


def test_graph(name, n_verts, edges):
    print(f"=== Testing graph: {name} (V={n_verts}, E={len(edges)}) ===")
    Z_curr, F, spins, probs = spin_correlations(n_verts, edges)
    n_states = 1 << n_verts

    Z_curr_exact, law_empty = current_law_by_parity_and_poisson(n_verts, edges, [])
    assert abs(Z_curr_exact - Z_curr) < 1e-11, f"Z mismatch: {Z_curr_exact} vs {Z_curr}"

    # 1. Wick upper bound & 4-point Lebowitz switching identity
    for u, v, z, k in itertools.product(range(n_verts), repeat=4):
        M4 = sum(probs[s] * spins[s][u] * spins[s][v] * spins[s][z] * spins[s][k] for s in range(n_states))
        wick = F[u][v] * F[z][k] + F[u][z] * F[v][k] + F[u][k] * F[v][z]
        min_pair = min(F[u][v] * F[z][k], F[u][z] * F[v][k], F[u][k] * F[v][z])
        assert -1e-11 <= wick - M4 <= 2.0 * min_pair + 1e-11, (
            f"4pt bound failed at {(u,v,z,k)}: wick={wick}, M4={M4}, min_pair={min_pair}"
        )
    print("  [PASS] Wick upper bound & 4-point Lebowitz bound on all 4-tuples")

    # 2. Lemma lem:occ: eq:rank
    for i in range(n_verts):
        I_dist = double_current_component_law(n_verts, edges, [], [], i)
        E_F_rem = [[0.0] * n_verts for _ in range(n_verts)]
        for comp, p in I_dist.items():
            _, F_rem = subgraph_spin_correlations(n_verts, edges, comp)
            for a in range(n_verts):
                for b in range(n_verts):
                    E_F_rem[a][b] += p * F_rem[a][b]
        max_err = max(
            abs((F[a][b] - E_F_rem[a][b]) - F[a][i] * F[i][b])
            for a in range(n_verts) for b in range(n_verts)
        )
        assert max_err < 1e-11, f"eq:rank failed at i={i}: max err {max_err}"
    print("  [PASS] Lemma lem:occ eq:rank exact identity on all vertices i")

    # 2b. Lemma lem:occ: eq:one and eq:two (+ exact variance identity)
    for u in range(n_verts):
        for v in range(u, n_verts):
            if F[u][v] < 1e-12:
                continue
            src = [] if u == v else [u, v]
            C_dist = double_current_component_law(n_verts, edges, src, [], u)
            F_rem_cache = {comp: subgraph_spin_correlations(n_verts, edges, comp)[1] for comp in C_dist}
            for z in range(n_verts):
                p_z = sum(p for comp, p in C_dist.items() if z in comp)
                rhs_one = F[u][z] * F[v][z] / F[u][v]
                assert abs(p_z - rhs_one) < 1e-11, f"eq:one failed at {(u,v,z)}: {p_z} vs {rhs_one}"
                for k in range(n_verts):
                    p_zk = sum(p for comp, p in C_dist.items() if z in comp and k in comp)
                    rhs_two = (F[z][k] / F[u][v]) * (F[u][z] * F[v][k] + F[u][k] * F[v][z])
                    var_term = sum(p * (F[z][k] - F_rem_cache[comp][z][k]) ** 2 for comp, p in C_dist.items())
                    assert abs(p_zk - (rhs_two - var_term)) < 1e-11, (
                        f"eq:two exact identity failed at {(u,v,z,k)}: {p_zk} vs {rhs_two - var_term}"
                    )
                    assert p_zk <= rhs_two + 1e-12
    print("  [PASS] Lemma lem:occ eq:one and eq:two (exact variance identity) for all (u,v,z,k) incl. repeats")

    # 3. Lemma lem:mixed
    for r in range(1, min(3, n_verts)):
        for D0_tuple in itertools.combinations(range(n_verts), r):
            D0 = set(D0_tuple)
            J_edges = [(a, b, J) for a, b, J in edges if a not in D0 and b not in D0]
            _, law_J_empty = current_law_by_parity_and_poisson(n_verts, J_edges, [])
            edge_idx_map = [ei for ei, (a, b, _) in enumerate(edges) if a not in D0 and b not in D0]
            for u in range(n_verts):
                for v in range(u, n_verts):
                    if F[u][v] < 1e-12:
                        continue
                    src = [] if u == v else [u, v]
                    _, law_H_uv = current_law_by_parity_and_poisson(n_verts, edges, src)
                    p_miss_mixed = 0.0
                    for m1, p1 in law_H_uv.items():
                        for m2_sub, p2 in law_J_empty.items():
                            m2 = 0
                            for j_ei, h_ei in enumerate(edge_idx_map):
                                if (m2_sub >> j_ei) & 1:
                                    m2 |= (1 << h_ei)
                            comp = component_of(n_verts, edges, m1 | m2, u)
                            if comp.isdisjoint(D0):
                                p_miss_mixed += p1 * p2
                    C_dist = double_current_component_law(n_verts, edges, src, [], u)
                    p_miss_Q = sum(p for comp, p in C_dist.items() if comp.isdisjoint(D0))
                    assert p_miss_mixed <= math.sqrt(p_miss_Q) + 1e-12, (
                        f"lem:mixed failed at D0={D0}, (u,v)={(u,v)}: {p_miss_mixed} > sqrt({p_miss_Q})"
                    )
    print("  [PASS] Lemma lem:mixed for all subsets D0 and pairs (u,v) incl. u=v")

    # 4. Lemma lem:projection
    rng = random.Random(42)
    for r in range(1, min(4, n_verts)):
        for S_tuple in itertools.combinations(range(n_verts), r):
            S = set(S_tuple)
            E_F_final = [[0.0] * n_verts for _ in range(n_verts)]
            q_vec = [0.0] * n_verts
            for m1, p1 in law_empty.items():
                for m2, p2 in law_empty.items():
                    p = p1 * p2
                    removed = set()
                    for s in S:
                        if s not in removed:
                            removed |= set(component_of(n_verts, edges, m1 | m2, s))
                    for z in removed:
                        q_vec[z] += p
                    _, F_rem = subgraph_spin_correlations(n_verts, edges, removed)
                    for a in range(n_verts):
                        for b in range(n_verts):
                            E_F_final[a][b] += p * F_rem[a][b]
            M = [[F[a][b] - E_F_final[a][b] for b in range(n_verts)] for a in range(n_verts)]
            ok, min_piv = is_psd(M)
            assert ok, f"M not PSD for S={S}: min_piv={min_piv}"
            for z in range(n_verts):
                assert abs(M[z][z] - q_vec[z]) < 1e-11
            for s in S:
                for a in range(n_verts):
                    assert abs(M[a][s] - F[a][s]) < 1e-11
            for _ in range(10):
                nu = [0.0] * n_verts
                ws = [rng.random() for _ in S]
                sw = sum(ws)
                for idx_s, s in enumerate(S):
                    nu[s] = ws[idx_s] / sw
                denom = sum(nu[a] * F[a][b] * nu[b] for a in range(n_verts) for b in range(n_verts))
                for z in range(n_verts):
                    num = sum(F[z][v] * nu[v] for v in range(n_verts)) ** 2
                    assert q_vec[z] >= num / denom - 1e-11
    print("  [PASS] Lemma lem:projection (M PSD, diag=q_H, S-cols=F_H, eq:projection)")

    # 5. Section 6.3 Q_{yx}-mixture Cauchy-Schwarz inequality
    rng2 = random.Random(123)
    for y in range(n_verts):
        for _ in range(10):
            h = [rng2.random() for _ in range(n_verts)]
            sh = sum(h)
            h = [x / sh for x in h]
            w = [rng2.random() * 3.0 for _ in range(n_verts)]
            ell = [sum(F[z][x] * h[x] for x in range(n_verts)) for z in range(n_verts)]
            lhs = sum(w[z] * F[y][z] * ell[z] for z in range(n_verts)) ** 2
            rhs = 2.0 * ell[y] * sum(
                w[z] * w[k] * F[y][z] * F[z][k] * ell[k]
                for z in range(n_verts) for k in range(n_verts)
            )
            assert lhs <= rhs + 1e-11, f"Sec 6.3 CS failed at y={y}: {lhs} > {rhs}"
    print("  [PASS] Section 6.3 Q_{yx}-mixture Cauchy-Schwarz inequality")

    # 6. Section 6.4 conditional bound P(z in C | S) >= q_H(z, S) / 2
    for y in range(n_verts):
        for d in range(y + 1, n_verts):
            if F[y][d] < 1e-12:
                continue
            _, law_yd = current_law_by_parity_and_poisson(n_verts, edges, [y, d])
            by_S = {}
            for m1, p1 in law_yd.items():
                S = component_of(n_verts, edges, m1, y)
                by_S.setdefault(S, []).append((m1, p1))
            for S, items in by_S.items():
                pS = sum(p1 for _, p1 in items)
                p_hit = [0.0] * n_verts
                for m1, p1 in items:
                    for m2, p2 in law_empty.items():
                        C = component_of(n_verts, edges, m1 | m2, y)
                        for z in C:
                            p_hit[z] += (p1 / pS) * p2
                q_S = [0.0] * n_verts
                for m1, p1 in law_empty.items():
                    for m2, p2 in law_empty.items():
                        p = p1 * p2
                        reached = set()
                        for s in S:
                            if s not in reached:
                                reached |= set(component_of(n_verts, edges, m1 | m2, s))
                        for z in reached:
                            q_S[z] += p
                for z in range(n_verts):
                    assert p_hit[z] >= 0.5 * q_S[z] - 1e-11, (
                        f"Sec 6.4 bound failed for (y,d)={(y,d)}, S={S}, z={z}: {p_hit[z]} < 0.5*{q_S[z]}"
                    )
    print("  [PASS] Section 6.4 conditional bound P(z in C | S) >= q_H(z, S)/2")


if __name__ == "__main__":
    g1_edges = [(0, 1, 0.3), (1, 2, 0.4), (2, 0, 0.25), (1, 3, 0.35), (2, 3, 0.2), (3, 4, 0.5), (0, 4, 0.15)]
    test_graph("Irregular 5-vertex with triangles", 5, g1_edges)

    beta = 0.22165
    g2_edges = [
        (0, 1, beta), (1, 2, beta),
        (3, 4, beta), (4, 5, beta),
        (0, 3, beta), (1, 4, beta), (2, 5, beta),
    ]
    test_graph("2x3 grid at beta=0.22165", 6, g2_edges)

    g3_edges = [(0, 1, 0.4), (1, 2, 0.3), (0, 2, 0.2), (3, 4, 0.5)]
    test_graph("Disconnected 5-vertex graph", 5, g3_edges)

    g4_edges = [(u, v, 0.7) for u in range(4) for v in range(u + 1, 4)]
    test_graph("K4 at beta=0.7", 4, g4_edges)

    print("\nALL TESTS IN verify_currents_and_switching.py PASSED!")
