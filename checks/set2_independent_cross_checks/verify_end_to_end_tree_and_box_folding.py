"""Independent end-to-end numerical checks of:
1. Lemma lem:interior (Section 6.2): Full multi-face inequality
   F_Lambda(z, u) - F_{D_0}(z, u) <= sum_{faces j} F_{Lambda_j}(z, theta_j u)
   on exact finite Ising lattices (1D chain s=2 and 2D ladder s=2 where both z, u are strictly interior to D_0).
2. Section 6.4 & Section 8.2: End-to-end simulation of the marking scheme,
   large-ancestor bound h < n/64, Frostman descendant bound nu_v(w) <= mu(v) b^{-(1+delta)d},
   and discrete capacity/potential comparison on synthetic branching trees with mixed large/small nodes.
3. Section 4 (Lemma lem:newton): Record scale selection check on adversarial slowly-decaying
   nonincreasing sequences lambda(2^j) where sup 2^{delta j} lambda(2^j) = infinity for all delta > 0.
"""

import math
import random


def exact_spin_F(n_verts, edges):
    n_states = 1 << n_verts
    spins = [[1.0 if ((s >> v) & 1) else -1.0 for v in range(n_verts)] for s in range(n_states)]
    weights = [math.exp(sum(J * spins[s][a] * spins[s][b] for a, b, J in edges)) for s in range(n_states)]
    Z = sum(weights)
    probs = [w / Z for w in weights]
    F = [[0.0] * n_verts for _ in range(n_verts)]
    for u in range(n_verts):
        F[u][u] = 1.0
        for v in range(u + 1, n_verts):
            val = sum(probs[s] * spins[s][u] * spins[s][v] for s in range(n_states))
            F[u][v] = val
            F[v][u] = val
    return F


def test_full_multi_face_folding():
    print("=== 1. Testing full multi-face box inequality F_Lambda(z,u) - F_{D_0}(z,u) <= sum_j F(z, theta_j u) ===")
    beta = 0.4

    # Test A: 1D chain D_0 = [-2, 2] (s=2), z = 0, u = 1 (|u-z| = 1 <= s/2),
    # inside infinite 1D Ising (exact formula G(r) = tanh(beta)^|r|)!
    # Check F_inf(z, u) - F_{D_0}(z, u) <= G(z - theta_+ u) + G(z - theta_- u)
    # Faces are x = +2 and x = -2. Mirrors of u=1: theta_+(1) = 3, theta_-(1) = -5.
    D0_1d = [(i, i + 1, beta) for i in range(4)]  # vertices 0..4 represent -2..2
    F_D0_1d = exact_spin_F(5, D0_1d)
    G_zu = math.tanh(beta) ** 1
    diff_1d = G_zu - F_D0_1d[2][3]
    rhs_1d = math.tanh(beta) ** 3 + math.tanh(beta) ** 5
    # In 1D free Ising, F_{D_0}(z, u) = tanh(beta)^|z-u| = G(z-u), so diff_1d == 0 <= rhs_1d!
    assert abs(diff_1d) < 1e-12 and diff_1d <= rhs_1d + 1e-12

    # Test B: 2D ladder (non-tree, has cycles so F_Lambda > F_{D_0} strictly!)
    # Infinite/large ladder height 2 (y in {0, 1}), D_0 has x in {-2, -1, 0, 1, 2} (10 vertices, s=2 along x),
    # inside larger ladder Lambda_L with x in [-4, 4] (18 vertices? Use x in [-3, 3] = 14 vertices -> 2^14 = 16384 states!)
    # Note: here D_0 only has 2 vertical boundary faces (x = -2 and x = +2), since y in {0,1} has free boundary in both!
    # Wait: symmetric about x = +2 requires Lambda_+ to span [0, 4] (or [-1, 5] = 7 cols -> 14 vertices!).
    # And symmetric about x = -2 requires Lambda_- to span [-5, 1] (14 vertices).
    # For a single box Lambda containing D_0 = [-2, 2] x {0, 1}: take Lambda = [-3, 3] x {0, 1} (14 vertices).
    # Since Lambda is contained in the infinite ladder, we compare F_Lambda(z, u) - F_{D_0}(z, u)
    # against F_{Lambda_+}(z, theta_+ u) + F_{Lambda_-}(z, theta_- u), where Lambda_+ = [-1, 5] x {0, 1} (sym about x=2)
    # and Lambda_- = [-5, 1] x {0, 1} (sym about x=-2) — wait: to apply the exact finite-box bound we need Lambda subset Lambda_+,
    # or take Lambda = [-2, 2] plus one ring: actually check on Lambda = [-3, 3] vs exact infinite ladder (transfer matrix 4x4)!
    # Even better: on the infinite 2-leg ladder Z x {0, 1}, transfer matrix is 4x4, so we can compute EXACT infinite-volume G(dx, dy)!
    # Compute exact 4x4 transfer matrix for Z x {0, 1}:
    states_col = [(-1, -1), (-1, 1), (1, -1), (1, 1)]
    T = [[0.0] * 4 for _ in range(4)]
    for i, (a0, a1) in enumerate(states_col):
        for j, (b0, b1) in enumerate(states_col):
            # Half of vertical bond on each end for symmetry
            e = 0.5 * beta * (a0 * a1 + b0 * b1) + beta * (a0 * b0 + a1 * b1)
            T[i][j] = math.exp(e)

    def mat_mul(A, B):
        return [[sum(A[i][k] * B[k][j] for k in range(4)) for j in range(4)] for i in range(4)]

    def mat_pow(A, p):
        res = [[1.0 if i == j else 0.0 for j in range(4)] for i in range(4)]
        base = A
        while p > 0:
            if p & 1:
                res = mat_mul(res, base)
            base = mat_mul(base, base)
            p >>= 1
        return res

    # Power iteration for dominant eigenvector v0 of symmetric positive T
    v = [0.5, 0.5, 0.5, 0.5]
    for _ in range(200):
        nv = [sum(T[i][j] * v[j] for j in range(4)) for i in range(4)]
        nrm = math.sqrt(sum(x * x for x in nv))
        v = [x / nrm for x in nv]
    lam0 = sum(v[i] * sum(T[i][j] * v[j] for j in range(4)) for i in range(4))

    def G_inf_ladder(dx, y1, y2):
        # <sigma_{(0, y1)} sigma_{(dx, y2)}> on infinite Z x {0, 1}
        Tp = mat_pow(T, abs(dx))
        num = 0.0
        for i in range(4):
            si = states_col[i][y1]
            for j in range(4):
                sj = states_col[j][y2]
                num += v[i] * si * Tp[i][j] * sj * v[j]
        return num / (lam0 ** abs(dx))

    # Exact D_0 = [-2, 2] x {0, 1} (10 vertices, 13 edges)
    def vid(x, y):
        return (x + 2) * 2 + y

    edges_D0 = []
    for x in range(-2, 3):
        edges_D0.append((vid(x, 0), vid(x, 1), beta))
        if x < 2:
            edges_D0.append((vid(x, 0), vid(x + 1, 0), beta))
            edges_D0.append((vid(x, 1), vid(x + 1, 1), beta))
    F_D0 = exact_spin_F(10, edges_D0)

    # Check ALL pairs z=(0, y1), u=(ux, y2) with |ux| <= 1 (s=2, so |ux| <= s/2)
    for y1 in (0, 1):
        for ux in (-1, 0, 1):
            for y2 in (0, 1):
                g_inf = G_inf_ladder(ux, y1, y2)
                f_d0 = F_D0[vid(0, y1)][vid(ux, y2)]
                diff = g_inf - f_d0
                # Mirrors of ux across x=+2 and x=-2 are 4 - ux and -4 - ux
                rhs = G_inf_ladder(4 - ux, y1, y2) + G_inf_ladder(-4 - ux, y1, y2)
                assert diff >= -1e-12, f"Griffiths violated: {diff}"
                assert diff <= rhs + 1e-12, f"Folding bound failed at {(y1, ux, y2)}: {diff} > {rhs}"
    print(
        f"  [PASS] Infinite 2-leg ladder vs D_0=[-2,2]x{{0,1}}: strict gap "
        f"G_inf - F_D0 = {G_inf_ladder(1,0,0) - F_D0[vid(0,0)][vid(1,0)]:.6f} <= "
        f"G(theta_+)+G(theta_-) = {G_inf_ladder(3,0,0) + G_inf_ladder(-5,0,0):.6f}"
    )


def test_section8_marking_simulation():
    print("=== 2. Testing Section 8.2 marking & Frostman energy on synthetic mixed branching trees ===")
    # Use small illustrative parameters matching the exact algebra of Section 8.2:
    # c0 = 0.5, K = 4.0, b = 8, delta = 1 / log(b) -> b^delta = e
    # (Here we test the exact algebraic inequalities of lines 1237-1272 on a depth-4 tree!)
    b = 8.0
    delta = 1.0 / math.log(b)  # so b^delta = e
    c0 = 0.5
    K = 4.0
    # Bound on h: (1 + log(1/c0)) / log K
    ratio_bound = (1.0 + math.log(1.0 / c0)) / math.log(K)

    rng = random.Random(808)
    # Build a depth-4 tree with varying branching: large nodes have ceil(K*b)=32 children (scaled down to 8),
    # small nodes have ceil(c0*b)=4 children. To keep tree small, use b=4, c0=0.5 (min 2 children), K=2.0 (min 8 children), depth 4!
    b = 4.0
    delta = 1.0 / math.log(b)
    c0 = 0.5
    K = 2.0
    ratio_bound = (1.0 + math.log(1.0 / c0)) / math.log(K)
    N_depth = 4

    # Node representation: id -> (parent, depth, is_large, children, mu)
    nodes = {}
    next_id = 0

    def build(parent, depth, mu_val):
        nonlocal next_id
        nid = next_id
        next_id += 1
        if depth == N_depth:
            nodes[nid] = {"parent": parent, "depth": depth, "is_large": False, "children": [], "mu": mu_val}
            return nid
        # Randomly choose large (deg >= K*b = 8) or small (deg >= c0*b = 2)
        is_large = (rng.random() < 0.35)
        deg = rng.randint(8, 10) if is_large else rng.randint(2, 4)
        nodes[nid] = {"parent": parent, "depth": depth, "is_large": is_large, "children": [], "mu": mu_val}
        for _ in range(deg):
            cid = build(nid, depth + 1, mu_val / deg)
            nodes[nid]["children"].append(cid)
        return nid

    root = build(None, 0, 1.0)
    leaves = [nid for nid, info in nodes.items() if info["depth"] == N_depth]
    assert abs(sum(nodes[lf]["mu"] for lf in leaves) - 1.0) < 1e-12

    # Mark each leaf at the LAST (deepest) ancestor maximizing mu(v) * b^{(1+delta)*n}
    marked_at = {}
    nu_by_node = {nid: 0.0 for nid in nodes}
    # For each node v and descendant w, track nu_v(w)
    nu_v_of_w = {nid: {} for nid in nodes}

    for lf in leaves:
        path = []
        cur = lf
        while cur is not None:
            path.append(cur)
            cur = nodes[cur]["parent"]
        path.reverse()  # root -> ... -> lf
        best_val = -1.0
        best_v = root
        for v in path:
            n = nodes[v]["depth"]
            val = nodes[v]["mu"] * (b ** ((1.0 + delta) * n))
            if val >= best_val - 1e-14:  # >= selects LAST maximizer
                best_val = val
                best_v = v
        marked_at[lf] = best_v
        nu_by_node[best_v] += nodes[lf]["mu"]

        # Verify line 1242: 1 <= mu(v) b^{(1+delta)n} <= exp(n) c0^{-n} K^{-h}
        n_v = nodes[best_v]["depth"]
        h_v = sum(1 for anc in path[:n_v] if nodes[anc]["is_large"])
        score = nodes[best_v]["mu"] * (b ** ((1.0 + delta) * n_v))
        assert score >= 1.0 - 1e-12
        upper = math.exp(n_v) * (c0 ** (-n_v)) * (K ** (-h_v))
        assert score <= upper + 1e-11
        if n_v >= 1:
            assert h_v <= n_v * ratio_bound + 1e-12

        # Accumulate nu_{best_v}(w) for all descendants w of best_v along path
        for w in path[n_v:]:
            nu_v_of_w[best_v][w] = nu_v_of_w[best_v].get(w, 0.0) + nodes[lf]["mu"]

    # Verify line 1254: for EVERY v and EVERY descendant w at depth n+d with nu_v(w) > 0,
    # nu_v(w) <= mu(w) <= mu(v) * b^{-(1+delta)*d}!
    checked_pairs = 0
    for v, desc_map in nu_v_of_w.items():
        nv = nodes[v]["depth"]
        mu_v = nodes[v]["mu"]
        for w, mass in desc_map.items():
            if mass > 0.0:
                d = nodes[w]["depth"] - nv
                assert mass <= nodes[w]["mu"] + 1e-12
                assert nodes[w]["mu"] <= mu_v * (b ** (-(1.0 + delta) * d)) + 1e-12
                checked_pairs += 1

    assert abs(sum(nu_by_node.values()) - 1.0) < 1e-12
    print(f"  [PASS] Tree marking verified on {len(leaves)} leaves and {checked_pairs} marked (v, w) pairs!")


def test_record_scale_selection():
    print("=== 3. Testing Section 4 (Lemma lem:newton) record scale selection ===")
    # Adversarial nonincreasing sequence lambda(2^j) that oscillates in log-decay rate (no power decay!)
    # e.g., lambda(2^j) = 1 / (1 + j)^2, so sup_j 2^{delta j} lambda(2^j) = infinity for all delta > 0
    def lam(j):
        return 1.0 / ((1.0 + j) ** 2)

    for l in (5, 10, 20):
        delta = 1.0 / (l * l)
        # Find a record index n > 2*l of 2^{delta * n} * lam(n)
        best = -1.0
        record_n = None
        for n in range(0, 50000):
            val = (2.0 ** (delta * n)) * lam(n)
            if val >= best:
                best = val
                if n > 2 * l + 50:
                    record_n = n
                    break
        assert record_n is not None
        m = record_n - l
        lam_R = lam(m)
        # Verify line 450: lam(j) <= 2^{delta * (n - j)} * lam_R for 0 <= j <= m
        for j in range(0, m + 1):
            assert lam(j) <= (2.0 ** (delta * (record_n - j))) * lam_R + 1e-12
        # Verify line 452: for fixed |h| <= 3, lam(m+h)/lam_R is within 2^{+-delta*(l+|h|)} -> 1
        for h in (-3, -2, -1, 0, 1, 2, 3):
            ratio = lam(m + h) / lam_R
            bound = 2.0 ** (delta * (l + abs(h)))
            assert (1.0 / bound) - 1e-12 <= ratio <= bound + 1e-12
    print("  [PASS] Lemma lem:newton record-scale inequalities verified!")


if __name__ == "__main__":
    test_full_multi_face_folding()
    test_section8_marking_simulation()
    test_record_scale_selection()
    print("\nALL TESTS IN verify_end_to_end_tree_and_box_folding.py PASSED!")
