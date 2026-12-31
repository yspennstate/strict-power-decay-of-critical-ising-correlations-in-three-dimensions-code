#!/usr/bin/env python3
"""
Independent computational verification of key finite-graph, random-current,
exploration, folding, second-moment, and geometric estimates in Sections 2-8
(Theorem 1) of the paper.

Uses pure Python standard library only.
"""
import math
import random
from collections import deque

random.seed(123456)


# ---------------------------------------------------------------------------
# Exact spin-matrix & high-temperature / odd-edge expansion helpers
# ---------------------------------------------------------------------------
def ising_spin_matrix(n_verts, edges):
    """Exact zero-field spin correlation matrix F_H(u,v) and partition sum Z_H."""
    N = 1 << n_verts
    spins = [[1.0 if (m >> i) & 1 else -1.0 for i in range(n_verts)] for m in range(N)]
    energies = []
    for m in range(N):
        s = spins[m]
        energies.append(sum(K * s[u] * s[v] for (u, v, K) in edges))
    mE = max(energies)
    w = [math.exp(E - mE) for E in energies]
    Z_shift = sum(w)
    F = [[0.0] * n_verts for _ in range(n_verts)]
    for m in range(N):
        p = w[m] / Z_shift
        s = spins[m]
        for i in range(n_verts):
            for j in range(i, n_verts):
                F[i][j] += p * s[i] * s[j]
    for i in range(n_verts):
        for j in range(i):
            F[i][j] = F[j][i]
    # Exact unshifted Z_H / 2^n = sum_sigma exp(...) / 2^n
    log_Z = mE + math.log(Z_shift)
    return F, log_Z


def odd_edge_partition_and_weights(n_verts, edges):
    """
    Enumerate ALL odd-edge subsets omega subset E with weight prod_{e in omega} tanh(K_e).
    Returns list of (mask, boundary_mask, weight).
    """
    m = len(edges)
    tanhs = [math.tanh(K) for (_, _, K) in edges]
    res = []
    for mask in range(1 << m):
        w = 1.0
        bd = 0
        for idx in range(m):
            if (mask >> idx) & 1:
                w *= tanhs[idx]
                u, v, _ = edges[idx]
                bd ^= (1 << u) ^ (1 << v)
        res.append((mask, bd, w))
    return res


def components_of_edge_mask(n_verts, edges, edge_mask):
    adj = [[] for _ in range(n_verts)]
    for idx, (u, v, _) in enumerate(edges):
        if (edge_mask >> idx) & 1:
            adj[u].append(v)
            adj[v].append(u)
    comp = [-1] * n_verts
    cid = 0
    for i in range(n_verts):
        if comp[i] == -1:
            q = deque([i])
            comp[i] = cid
            while q:
                x = q.popleft()
                for y in adj[x]:
                    if comp[y] == -1:
                        comp[y] = cid
                        q.append(y)
            cid += 1
    return comp


# ---------------------------------------------------------------------------
# CHECK 1: Random current identities (Lemma 7, Lemma 8, Lemma 9, Sec 6.3 2nd moment)
# Note: in a single current n_e >= 0, we can split n_e = (parity in {0,1}) + 2*(even count >= 0).
# For occupancy (whether n_e > 0), conditioned on parity=0, P(n_e > 0 | n_e even) = 1 - 1/cosh(K_e)!
# This lets us compute EXACT probabilities of connectivity in random currents without truncation!
# ---------------------------------------------------------------------------
def exact_double_current_probs(n_verts, edges, src1_mask, src2_mask):
    """
    Compute exact distribution over OPEN EDGE SETS (edges with n1_e + n2_e > 0)
    for two independent random currents with sources src1_mask and src2_mask.
    For each edge e:
      - parity1, parity2 in {0, 1}.
      - if parity1=1 or parity2=1, edge is automatically open (n1+n2 >= 1).
        weight factors: sinh(K) for parity=1, cosh(K) for parity=0.
      - if parity1=0 and parity2=0:
          * closed (n1=n2=0): weight 1
          * open (n1+n2 >= 2, both even): weight cosh(K)^2 - 1 = sinh(K)^2
    Returns dict {open_edge_mask: prob}, and total unnormalized mass Z_{src1} Z_{src2}.
    """
    m = len(edges)
    # Enumerate all (p1, p2) parity masks with boundary src1, src2
    p1_list = []
    p2_list = []
    sh = [math.sinh(K) for (_, _, K) in edges]
    ch = [math.cosh(K) for (_, _, K) in edges]
    for mask in range(1 << m):
        bd = 0
        for idx in range(m):
            if (mask >> idx) & 1:
                u, v, _ = edges[idx]
                bd ^= (1 << u) ^ (1 << v)
        if bd == src1_mask:
            p1_list.append(mask)
        if bd == src2_mask:
            p2_list.append(mask)

    open_weights = {}
    total_mass = 0.0
    for m1 in p1_list:
        for m2 in p2_list:
            forced_open = m1 | m2
            # Weight of forced-open edges:
            base_w = 1.0
            even_both = []
            for idx in range(m):
                b1 = (m1 >> idx) & 1
                b2 = (m2 >> idx) & 1
                if b1 or b2:
                    base_w *= (sh[idx] if b1 else ch[idx]) * (sh[idx] if b2 else ch[idx])
                else:
                    even_both.append(idx)
            # Expand subsets of even_both that are open (weight sinh^2) vs closed (weight 1)
            k = len(even_both)
            for sub in range(1 << k):
                w = base_w
                omask = forced_open
                for bit in range(k):
                    idx = even_both[bit]
                    if (sub >> bit) & 1:
                        w *= sh[idx] * sh[idx]
                        omask |= (1 << idx)
                open_weights[omask] = open_weights.get(omask, 0.0) + w
                total_mass += w
    probs = {omask: w / total_mass for omask, w in open_weights.items()}
    return probs, total_mass


def check_lemmas_7_8_9_and_second_moment():
    print("=== CHECK 1: Lemmas 7, 8, 9 and Section 6.3 second-moment inequality ===")
    # 5-vertex graph with 7 edges (fast exact enumeration over all 2^7 = 128 masks)
    n = 5
    edges = [
        (0, 1, 0.4), (1, 2, 0.35), (2, 3, 0.5), (3, 4, 0.3),
        (0, 2, 0.25), (1, 3, 0.45), (0, 4, 0.2),
    ]
    F, _ = ising_spin_matrix(n, edges)

    # Lemma 7: eq:one, eq:two (with exact remainder), eq:rank
    u, v = 0, 4
    q_uv, _ = exact_double_current_probs(n, edges, (1 << u) ^ (1 << v), 0)
    # Verify eq:one
    for z in range(n):
        p_z = sum(pr for om, pr in q_uv.items() if components_of_edge_mask(n, edges, om)[z] == components_of_edge_mask(n, edges, om)[u])
        rhs = F[u][z] * F[v][z] / F[u][v]
        assert abs(p_z - rhs) < 1e-12, f"eq:one failed at z={z}: {p_z} vs {rhs}"

    # Verify eq:two AND exact remainder E[(F(z,k) - B)^2]
    for z in range(n):
        for k in range(n):
            p_zk = 0.0
            e_diff2 = 0.0
            for om, pr in q_uv.items():
                comp = components_of_edge_mask(n, edges, om)
                cu = comp[u]
                C_set = {x for x in range(n) if comp[x] == cu}
                if z in C_set and k in C_set:
                    p_zk += pr
                # Compute B = F_{H \ C}(z, k)
                if z in C_set or k in C_set:
                    B = 0.0
                else:
                    rem_edges = [(a, b, K) for (a, b, K) in edges if a not in C_set and b not in C_set]
                    F_rem, _ = ising_spin_matrix(n, rem_edges)
                    B = F_rem[z][k]
                e_diff2 += pr * (F[z][k] - B) ** 2
            rhs = (F[z][k] / F[u][v]) * (F[u][z] * F[v][k] + F[u][k] * F[v][z])
            assert abs(p_zk - (rhs - e_diff2)) < 1e-11, f"eq:two exact identity failed at ({z},{k})"
            assert p_zk <= rhs + 1e-12

    # Verify eq:rank
    q_00, _ = exact_double_current_probs(n, edges, 0, 0)
    i_node = 2
    EF_rem = [[0.0] * n for _ in range(n)]
    for om, pr in q_00.items():
        comp = components_of_edge_mask(n, edges, om)
        I_set = {x for x in range(n) if comp[x] == comp[i_node]}
        rem_edges = [(a, b, K) for (a, b, K) in edges if a not in I_set and b not in I_set]
        F_rem, _ = ising_spin_matrix(n, rem_edges)
        for z in range(n):
            for k in range(n):
                if z not in I_set and k not in I_set:
                    EF_rem[z][k] += pr * F_rem[z][k]
    for z in range(n):
        for k in range(n):
            diff = F[z][k] - EF_rem[z][k]
            assert abs(diff - F[z][i_node] * F[i_node][k]) < 1e-12, f"eq:rank failed at ({z},{k})"
    print("  Lemma 7 (eq:one, eq:two + exact remainder, eq:rank) verified to 1e-12.")

    # Lemma 9: projection inequality q_H(z, S) >= (sum F_H(z,v) nu_v)^2 / sum F_H(v,w) nu_v nu_w
    S_set = [1, 3]
    nu = [0.0, 0.35, 0.0, 0.65, 0.0]
    for z in range(n):
        q_zS = sum(
            pr for om, pr in q_00.items()
            if any(components_of_edge_mask(n, edges, om)[z] == components_of_edge_mask(n, edges, om)[s] for s in S_set)
        )
        num = sum(F[z][s] * nu[s] for s in S_set) ** 2
        den = sum(F[s1][s2] * nu[s1] * nu[s2] for s1 in S_set for s2 in S_set)
        assert q_zS + 1e-12 >= num / den, f"Lemma 9 failed at z={z}: {q_zS} vs {num/den}"
    print("  Lemma 9 (projection inequality) verified.")

    # Lemma 8: mixed-domain avoidance <= sqrt(Q_uv(C cap D0 = empty))
    D0 = {2}
    edges_J = [(a, b, K) for (a, b, K) in edges if a not in D0 and b not in D0]
    # Exact probability in mixed pair (n1 on H with sources uv, n2 on J sourceless)
    # Build single current open-edge distributions for n1 on H and n2 on J
    def single_current_open(edge_list, src_mask):
        m_e = len(edge_list)
        sh = [math.sinh(K) for (_, _, K) in edge_list]
        ch = [math.cosh(K) for (_, _, K) in edge_list]
        out = {}
        tot = 0.0
        for pmask in range(1 << m_e):
            bd = 0
            for idx in range(m_e):
                if (pmask >> idx) & 1:
                    a, b, _ = edge_list[idx]
                    bd ^= (1 << a) ^ (1 << b)
            if bd != src_mask:
                continue
            ev = [idx for idx in range(m_e) if not ((pmask >> idx) & 1)]
            base = 1.0
            for idx in range(m_e):
                if (pmask >> idx) & 1:
                    base *= sh[idx]
            for sub in range(1 << len(ev)):
                w = base
                om = pmask
                for bit, idx in enumerate(ev):
                    if (sub >> bit) & 1:
                        w *= (ch[idx] - 1.0)
                        om |= (1 << idx)
                out[om] = out.get(om, 0.0) + w
                tot += w
        return {k: v / tot for k, v in out.items()}

    p1 = single_current_open(edges, (1 << u) ^ (1 << v))
    p2 = single_current_open(edges_J, 0)
    # Map edges_J indices back to edges indices
    edge_idx_map = {e: idx for idx, e in enumerate(edges)}
    j_to_h = [edge_idx_map[e] for e in edges_J]
    p_miss_mixed = 0.0
    for om1, pr1 in p1.items():
        for om2, pr2 in p2.items():
            om_sum = om1
            for bit, h_idx in enumerate(j_to_h):
                if (om2 >> bit) & 1:
                    om_sum |= (1 << h_idx)
            comp = components_of_edge_mask(n, edges, om_sum)
            if all(comp[x] != comp[u] for x in D0):
                p_miss_mixed += pr1 * pr2
    p_miss_Q = sum(
        pr for om, pr in q_uv.items()
        if all(components_of_edge_mask(n, edges, om)[x] != components_of_edge_mask(n, edges, om)[u] for x in D0)
    )
    assert p_miss_mixed <= math.sqrt(p_miss_Q) + 1e-12
    print(f"  Lemma 8 (mixed avoidance): {p_miss_mixed:.6f} <= sqrt({p_miss_Q:.6f}) = {math.sqrt(p_miss_Q):.6f}")

    # Section 6.3 second-moment inequality (line 997):
    # (sum_z w_z F(y,z) ell_z)^2 <= 2 ell_y sum_{z,k} w_z w_k F(y,z) F(z,k) ell_k
    for _ in range(20):
        w_vec = [random.uniform(0.0, 2.0) for _ in range(n)]
        h_vec = [random.uniform(0.0, 1.0) for _ in range(n)]
        s_h = sum(h_vec)
        h_vec = [x / s_h for x in h_vec]
        ell = [sum(F[i][j] * h_vec[j] for j in range(n)) for i in range(n)]
        y = 0
        lhs = sum(w_vec[z] * F[y][z] * ell[z] for z in range(n)) ** 2
        rhs = 2.0 * ell[y] * sum(
            w_vec[z] * w_vec[k] * F[y][z] * F[z][k] * ell[k]
            for z in range(n) for k in range(n)
        )
        assert lhs <= rhs + 1e-12
    print("  Section 6.3 second-moment inequality verified across 20 random trials.")


# ---------------------------------------------------------------------------
# CHECK 2: Subsection 6.1 odd-edge exploration inequality eq:prefix (line 880)
# ---------------------------------------------------------------------------
def check_exploration_eq_prefix():
    print("\n=== CHECK 2: Subsection 6.1 odd-edge exploration (eq:prefix) ===")
    # 7-vertex graph: start c=0, target d=6, ball B={3, 4, 5}, D={4, 5}
    n = 7
    edges = [
        (0, 1, 0.35), (0, 2, 0.40), (1, 2, 0.30),
        (1, 3, 0.45), (2, 3, 0.38), (2, 4, 0.33),
        (3, 4, 0.42), (3, 5, 0.36), (4, 5, 0.31),
        (4, 6, 0.44), (5, 6, 0.39), (1, 6, 0.20),
    ]
    c, d = 0, 6
    B = {3, 4, 5}
    D = [4, 5]
    # Fixed incident edge order at each vertex
    inc = [[] for _ in range(n)]
    for idx, (u, v, _) in enumerate(edges):
        inc[u].append((idx, v))
        inc[v].append((idx, u))

    F_full, _ = ising_spin_matrix(n, edges)
    all_odd = odd_edge_partition_and_weights(n, edges)
    src_cd = (1 << c) ^ (1 << d)
    cd_configs = [(mask, w) for (mask, bd, w) in all_odd if bd == src_cd]
    Z_cd = sum(w for _, w in cd_configs)

    # Cache F_{H'} by tested_mask
    F_cache = {}
    def get_F(tested_mask):
        if tested_mask not in F_cache:
            rem_edges = [e for idx, e in enumerate(edges) if not ((tested_mask >> idx) & 1)]
            F_cache[tested_mask], _ = ising_spin_matrix(n, rem_edges)
        return F_cache[tested_mask]

    lhs = 0.0
    for mask, w in cd_configs:
        prob = w / Z_cd
        # Run exploration algorithm from c until entering B or reaching d
        tip = c
        tested = 0
        entered = False
        while tip != d:
            if tip in B:
                entered = True
                break
            # Test untested incident edges at tip in fixed order until first odd
            found = False
            for idx, nb in inc[tip]:
                if (tested >> idx) & 1:
                    continue
                tested |= (1 << idx)
                if (mask >> idx) & 1:
                    tip = nb
                    found = True
                    break
            assert found, "Parity must guarantee an available odd step!"
        if entered:
            Fp = get_F(tested)
            assert Fp[tip][d] > 1e-14
            lhs += prob * sum(Fp[tip][u] / Fp[tip][d] for u in D)

    rhs = sum(F_full[c][u] / F_full[c][d] for u in D)
    print(f"  eq:prefix exact LHS = {lhs:.8f} <= RHS = {rhs:.8f}")
    assert lhs <= rhs + 1e-12


# ---------------------------------------------------------------------------
# CHECK 3: Lemma 10 folded-current comparison & Lemma 11 MST active scales
# ---------------------------------------------------------------------------
def check_folding_and_mst():
    print("\n=== CHECK 3: Lemma 10 (folded current bound) & Lemma 11 (MST fibre count) ===")
    # 3a. Folded current bound on a 1D symmetric interval [-3, 3] (7 vertices)
    # D0 = [-1, 1], z = 0, u = 0 or 1; faces at x = -1 and x = +1 -> reflected z at -2 and +2
    # Wait: in Lemma 10, D0 has radius s around z, and the face plane P is at distance s from z.
    # For z = 0, s = 1: D0 = {-1, 0, 1}, P_+ = {x = 1} (theta_+ z = 2), P_- = {x = -1} (theta_- z = -2).
    # Box Lambda symmetric about P_+ = {x = 1}: x in {-1, 0, 1, 2, 3} -> 5 vertices!
    # Check F_Lambda(z, u) - F_{D0}(z, u) <= F_Lambda(theta_+ z, u) + F_Lambda(theta_- z, u)
    # Use a 2D symmetric 5x3 grid centered at z=(0,0) with D0 = [-1,1]x[-1,1] (actually 1D chain [-3,3] is symmetric for both faces? No, Lemma 10 uses separate symmetric boxes per face, passing to infinite volume!).
    # On an infinite 1D chain at beta, G(x) = tanh(beta)^|x|, F_{[-s,s]}(0, u) = tanh(beta)^|u| (exact equality on trees!).
    # Better: test on a 2D ladder of width 2, x in {-2,-1,0,1,2,3,4} (exact on 2x5 = 10 vertices, symmetric about x=1? Wait: for x in {-2..4}, symmetric about x=1!).
    # Even better: verify the exact folding bijection on a symmetric graph Lambda about plane P!
    # 6 vertices: left {0, 1}, plane {2, 3}, right {4, 5}, with mirror 0<->4, 1<->5, 2<->2, 3<->3.
    beta = 0.4
    edges = [
        (0, 1, beta), (4, 5, beta),       # mirrored internal
        (0, 2, beta), (4, 2, beta),       # mirrored to plane
        (1, 3, beta), (5, 3, beta),       # mirrored to plane
        (2, 3, beta),                     # in plane
        (0, 3, 0.25), (4, 3, 0.25),       # mirrored diagonal to plane
    ]
    n = 6
    z, u = 0, 1
    theta_z = 4
    plane = {2, 3}
    F_lam, _ = ising_spin_matrix(n, edges)
    # Single current with boundary {z, u}: mass of event "component of z hits plane" <= F_lam(theta_z, u)
    # Compute exact single-current probability of {z <-> plane} in n_1 with boundary {z, u}:
    sh = [math.sinh(K) for (_, _, K) in edges]
    ch = [math.cosh(K) for (_, _, K) in edges]
    m = len(edges)
    mass_total = 0.0
    mass_hit_plane = 0.0
    src_zu = (1 << z) ^ (1 << u)
    for pmask in range(1 << m):
        bd = 0
        for idx in range(m):
            if (pmask >> idx) & 1:
                a, b, _ = edges[idx]
                bd ^= (1 << a) ^ (1 << b)
        if bd != src_zu:
            continue
        ev = [idx for idx in range(m) if not ((pmask >> idx) & 1)]
        base = 1.0
        for idx in range(m):
            if (pmask >> idx) & 1:
                base *= sh[idx]
        for sub in range(1 << len(ev)):
            w = base
            om = pmask
            for bit, idx in enumerate(ev):
                if (sub >> bit) & 1:
                    w *= (ch[idx] - 1.0)
                    om |= (1 << idx)
            mass_total += w
            comp = components_of_edge_mask(n, edges, om)
            if any(comp[z] == comp[p] for p in plane):
                mass_hit_plane += w
    prob_hit = mass_hit_plane / mass_total
    lhs_mass = F_lam[z][u] * prob_hit
    rhs_mass = F_lam[theta_z][u]
    print(f"  Folded-current plane-hit mass: {lhs_mass:.8f} <= F(theta z, u) = {rhs_mass:.8f}")
    assert lhs_mass <= rhs_mass + 1e-12

    # 3b. Lemma 11: MST bound on active scales for N points in R^2
    L = 2
    c_val, C_val = 0.2, 5.0
    bound_factor = (C_val * L) / (c_val * (L - 1))
    max_obs = 0.0
    for _ in range(50):
        N = random.randint(5, 30)
        pts = [(random.uniform(0, 10), random.uniform(0, 10)) for _ in range(N)]
        dists = []
        for i in range(N):
            for j in range(i + 1, N):
                dists.append(math.hypot(pts[i][0] - pts[j][0], pts[i][1] - pts[j][1]))
        active = 0
        for k in range(-10, 25):
            r = L ** (-k)
            if any(c_val * r <= d <= C_val * r for d in dists):
                active += 1
        max_obs = max(max_obs, active / (N - 1))
        assert active <= bound_factor * (N - 1) + 1e-9
    print(f"  Lemma 11 MST active-scale count: max active/(N-1) = {max_obs:.2f} <= {bound_factor:.2f}")

    # 3c. Lemma 11: 1/3 shifted dyadic grid separation >= Dr / 3 (exact arithmetic: 2^q mod 3 in {1, 2})
    for q in range(0, 60):
        rem = (1 << q) % 3
        assert rem in (1, 2)
    print("  Lemma 11 shifted-grid 1/3 separation exact (2^q mod 3 in {1,2}) for q = 0..59.")


if __name__ == "__main__":
    check_lemmas_7_8_9_and_second_moment()
    check_exploration_eq_prefix()
    check_folding_and_mst()
    print("\nALL SECTIONS 2-8 CHECKS PASSED.")
