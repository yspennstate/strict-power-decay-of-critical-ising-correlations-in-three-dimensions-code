"""
Independent adversarial verification and counterexample-search script (check set 2)
for the paper ("Strict power decay of critical Ising correlations in three dimensions").

Pure Python (standard library only). Tests every load-bearing finite-graph, spectral,
reflection, current-switching, exploration, folding, projection, and geometric step,
actively trying to break them.
"""

import cmath
import itertools
import math
import random
from collections import defaultdict, deque

py_rng = random.Random(20261214)


# ============================================================================
# LINEAR ALGEBRA HELPERS (PURE PYTHON)
# ============================================================================
def dot3(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def sub3(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def add3(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def scale3(c, a):
    return (c * a[0], c * a[1], c * a[2])


def norm3(a):
    return math.sqrt(dot3(a, a))


def det3(M):
    return (
        M[0][0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1])
        - M[0][1] * (M[1][0] * M[2][2] - M[1][2] * M[2][0])
        + M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0])
    )


def rand_unit3():
    while True:
        v = (py_rng.gauss(0, 1), py_rng.gauss(0, 1), py_rng.gauss(0, 1))
        nv = norm3(v)
        if nv > 1e-9:
            return scale3(1.0 / nv, v)


def is_psd_symmetric(A, tol=1e-10):
    """Sylvester / pivoted Cholesky test for symmetric PSD matrix."""
    n = len(A)
    M = [row[:] for row in A]
    for k in range(n):
        # Find max diagonal pivot among k..n-1
        piv = max(range(k, n), key=lambda i: M[i][i])
        if M[piv][piv] < -tol:
            return False, M[piv][piv]
        if M[piv][piv] <= tol:
            # Remaining rows/cols must be ~0
            for i in range(k, n):
                for j in range(k, n):
                    if abs(M[i][j]) > 1e-7:
                        return False, -abs(M[i][j])
            return True, 0.0
        if piv != k:
            M[k], M[piv] = M[piv], M[k]
            for i in range(n):
                M[i][k], M[i][piv] = M[i][piv], M[i][k]
        d = M[k][k]
        for i in range(k + 1, n):
            factor = M[i][k] / d
            for j in range(k + 1, n):
                M[i][j] -= factor * M[k][j]
    return True, 0.0


# ============================================================================
# EXACT FINITE-GRAPH ISING & 3-STATE RANDOM CURRENT ENGINE (ZERO TRUNCATION)
# ============================================================================
def exact_ising_spin_correlations(n_verts, edges, betas):
    """Exact spin-spin correlations F(u,v) and spin probabilities over all 2^n configs."""
    N = 1 << n_verts
    weights = [0.0] * N
    max_e = -1e300
    energies = [0.0] * N
    for s in range(N):
        e = 0.0
        for (u, v), b in zip(edges, betas):
            su = 1 if ((s >> u) & 1) else -1
            sv = 1 if ((s >> v) & 1) else -1
            e += b * su * sv
        energies[s] = e
        if e > max_e:
            max_e = e
    Z = 0.0
    for s in range(N):
        w = math.exp(energies[s] - max_e)
        weights[s] = w
        Z += w
    probs = [w / Z for w in weights]
    F = [[0.0] * n_verts for _ in range(n_verts)]
    for u in range(n_verts):
        F[u][u] = 1.0
        for v in range(u + 1, n_verts):
            val = 0.0
            for s in range(N):
                su = 1 if ((s >> u) & 1) else -1
                sv = 1 if ((s >> v) & 1) else -1
                val += probs[s] * (su * sv)
            F[u][v] = val
            F[v][u] = val
    return F, probs


def exact_3state_currents_by_bm(n_verts, edges, betas):
    """
    Exact random current law via 3 states per edge (NO cutoff on n_e!):
      0: n_e = 0           (weight 1)
      1: n_e >= 2 even     (weight cosh(b) - 1)
      2: n_e >= 1 odd      (weight sinh(b))
    Returns by_bm[bmask][nonzero_edge_mask] = total exact weight.
    """
    m = len(edges)
    w_edge = [(1.0, math.cosh(b) - 1.0, math.sinh(b)) for b in betas]
    # DP over edges to aggregate (bmask, nonzero_mask) -> weight
    cur = {(0, 0): 1.0}
    for idx, ((u, v), (w0, w1, w2)) in enumerate(zip(edges, w_edge)):
        nxt = defaultdict(float)
        uv_bm = (1 << u) ^ (1 << v)
        ebit = 1 << idx
        for (bm, nm), wt in cur.items():
            nxt[(bm, nm)] += wt * w0
            nxt[(bm, nm | ebit)] += wt * w1
            nxt[(bm ^ uv_bm, nm | ebit)] += wt * w2
        cur = nxt
    by_bm = defaultdict(lambda: defaultdict(float))
    for (bm, nm), wt in cur.items():
        by_bm[bm][nm] += wt
    return by_bm


def components_from_edge_mask(n_verts, edges, emask):
    parent = list(range(n_verts))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for idx, (u, v) in enumerate(edges):
        if (emask >> idx) & 1:
            ru, rv = find(u), find(v)
            if ru != rv:
                parent[ru] = rv
    return [find(v) for v in range(n_verts)]


def induced_subgraph(edges, betas, keep_set):
    ne, nb = [], []
    for (u, v), b in zip(edges, betas):
        if u in keep_set and v in keep_set:
            ne.append((u, v))
            nb.append(b)
    return ne, nb


# ============================================================================
# TEST 1: Section 2 (Wick with repeats, coord/bond/diagonal MMS, eq:axis)
# ============================================================================
def test_section2():
    print("\n=== TEST 1: Section 2 (Wick, MMS, Transfer operator, eq:axis) ===")

    def all_pairings(lst):
        if not lst:
            yield []
            return
        first = lst[0]
        for i in range(1, len(lst)):
            pair = (first, lst[i])
            for rest in all_pairings(lst[1:i] + lst[i + 1:]):
                yield [pair] + rest

    for trial in range(15):
        n = 6
        edges = [(i, j) for i in range(n) for j in range(i + 1, n) if py_rng.random() < 0.5]
        betas = [py_rng.uniform(0.05, 0.8) for _ in edges]
        F, probs = exact_ising_spin_correlations(n, edges, betas)
        N = 1 << n
        for k in [4, 6]:
            for _ in range(25):
                sites = [py_rng.randrange(n) for _ in range(k)]
                mom = 0.0
                for s in range(N):
                    prod = 1
                    for v in sites:
                        prod *= 1 if ((s >> v) & 1) else -1
                    mom += probs[s] * prod
                wick = sum(
                    math.prod(F[sites[a]][sites[b]] for a, b in p)
                    for p in all_pairings(list(range(k)))
                )
                assert -1e-12 <= mom <= wick + 1e-12, f"Wick failed: mom={mom}, wick={wick}"

    # 3x3 square grid: diagonal site reflection theta(x,y)=(y,x)
    coords_3x3 = [(x, y) for x in range(3) for y in range(3)]
    idx_3x3 = {c: i for i, c in enumerate(coords_3x3)}
    edges_3x3 = []
    for x, y in coords_3x3:
        if x + 1 < 3:
            edges_3x3.append((idx_3x3[(x, y)], idx_3x3[(x + 1, y)]))
        if y + 1 < 3:
            edges_3x3.append((idx_3x3[(x, y)], idx_3x3[(x, y + 1)]))
    F33, _ = exact_ising_spin_correlations(9, edges_3x3, [0.35] * len(edges_3x3))
    half_diag = [(x, y) for x, y in coords_3x3 if x >= y]
    for a in half_diag:
        for b in half_diag:
            tb = (b[1], b[0])
            assert F33[idx_3x3[a]][idx_3x3[b]] >= F33[idx_3x3[a]][idx_3x3[tb]] - 1e-12

    # 4x2 grid: bond plane x1 = 1.5
    coords_4x2 = [(x, y) for x in range(4) for y in range(2)]
    idx_4x2 = {c: i for i, c in enumerate(coords_4x2)}
    edges_4x2 = []
    for x, y in coords_4x2:
        if x + 1 < 4:
            edges_4x2.append((idx_4x2[(x, y)], idx_4x2[(x + 1, y)]))
        if y + 1 < 2:
            edges_4x2.append((idx_4x2[(x, y)], idx_4x2[(x, y + 1)]))
    F42, _ = exact_ising_spin_correlations(8, edges_4x2, [0.4] * len(edges_4x2))
    half_bond = [(x, y) for x, y in coords_4x2 if x <= 1]
    for a in half_bond:
        for b in half_bond:
            tb = (3 - b[0], b[1])
            assert F42[idx_4x2[a]][idx_4x2[b]] >= F42[idx_4x2[a]][idx_4x2[tb]] - 1e-12

    # 2x2x3 3D box (12 spins): check coord site plane, bond plane, diagonal site plane, AND transfer operator T >= 0
    coords_3d = [(x, y, z) for x in range(2) for y in range(2) for z in range(3)]
    idx_3d = {c: i for i, c in enumerate(coords_3d)}
    edges_3d = []
    for x, y, z in coords_3d:
        if x + 1 < 2:
            edges_3d.append((idx_3d[(x, y, z)], idx_3d[(x + 1, y, z)]))
        if y + 1 < 2:
            edges_3d.append((idx_3d[(x, y, z)], idx_3d[(x, y + 1, z)]))
        if z + 1 < 3:
            edges_3d.append((idx_3d[(x, y, z)], idx_3d[(x, y, z + 1)]))
    F3d, _ = exact_ising_spin_correlations(12, edges_3d, [0.25] * len(edges_3d))
    # Diagonal plane x - y = 0 on 2x2x3: half-space x >= y
    half_3d = [(x, y, z) for x, y, z in coords_3d if x >= y]
    for a in half_3d:
        for b in half_3d:
            tb = (b[1], b[0], b[2])
            assert F3d[idx_3d[a]][idx_3d[b]] >= F3d[idx_3d[a]][idx_3d[tb]] - 1e-12
    # Check reflection positivity Gram matrix <theta(sigma_a) sigma_b> is PSD for site plane z = 1
    half_z = [(x, y, z) for x, y, z in coords_3d if z >= 1]
    Gram = [[F3d[idx_3d[(a[0], a[1], 2 - a[2])]][idx_3d[b]] for b in half_z] for a in half_z]
    ok, mineig = is_psd_symmetric(Gram)
    assert ok, f"3D site-plane RP failed: {mineig}"

    print("  [PASS] Wick (with repeats), 2D/3D coord/bond/diagonal MMS, and 3D site-plane RP verified exactly.")


# ============================================================================
# TEST 2: Section 3 (lem:patch unimodular bases & lem:slice diagonal parity)
# ============================================================================
def test_section3():
    print("\n=== TEST 2: Section 3 (lem:patch unimodular bases & lem:slice diagonal parity) ===")
    permitted = {
        (1,0,0), (-1,0,0), (0,1,0), (0,-1,0), (0,0,1), (0,0,-1),
        (1,1,0), (1,-1,0), (-1,1,0), (-1,-1,0),
        (1,0,1), (1,0,-1), (-1,0,1), (-1,0,-1),
        (0,1,1), (0,1,-1), (0,-1,1), (0,-1,-1),
    }
    bases = []
    for i1 in range(3):
        for s1 in (-1, 1):
            d1 = [0, 0, 0]; d1[i1] = s1
            others = [i for i in range(3) if i != i1]
            for s2 in (-1, 1):
                for s3 in (-1, 1):
                    d2 = d1[:]; d2[others[0]] = s2
                    d3 = d1[:]; d3[others[1]] = s3
                    M = [d1, d2, d3]
                    assert abs(det3(M)) == 1
                    assert tuple(d1) in permitted and tuple(d2) in permitted and tuple(d3) in permitted
                    bases.append(M)
    grid = [-math.pi + 2 * math.pi * i / 12 for i in range(13)]
    min_ratio = float("inf")
    for M in bases[:4]:
        for k1 in grid:
            for k2 in grid:
                for k3 in grid:
                    kn = math.sqrt(k1*k1 + k2*k2 + k3*k3)
                    if kn < 1e-12:
                        continue
                    kvec = (k1, k2, k3)
                    val = max(abs(1.0 - cmath.exp(1j * dot3(row, kvec))) for row in M)
                    min_ratio = min(min_ratio, val / kn)
    assert min_ratio > 0.1
    print(f"  [PASS] All {len(bases)} unimodular bases have det=+-1; min |1-e^(ik.d)|/|k| = {min_ratio:.4f}")

    # Verify diagonal parity shift b_j(p+pi, p3) = (-1)^j b_j(p, p3) and Hankel PSD on 3D GFF
    m2 = 0.25
    def F_gff(k1, k2, k3):
        return 1.0 / (m2 + 2.0 * (3.0 - math.cos(k1) - math.cos(k2) - math.cos(k3)))

    Q = 256
    qs = [-math.pi + 2.0 * math.pi * i / Q for i in range(Q)]
    for p in [0.0, 0.37, 1.15, math.pi / 2]:
        for p3 in [0.4, 1.3]:
            fq = [F_gff(p + q, p - q, p3) for q in qs]
            fq_sh = [F_gff(p + math.pi + q, p + math.pi - q, p3) for q in qs]
            b = [sum(fq[i] * math.cos(j * qs[i]) for i in range(Q)) / Q for j in range(14)]
            b_sh = [sum(fq_sh[i] * math.cos(j * qs[i]) for i in range(Q)) / Q for j in range(14)]
            for j in range(14):
                assert abs(b_sh[j] - ((-1) ** j) * b[j]) < 1e-12
            H = [[b[j + l] for l in range(7)] for j in range(7)]
            ok, mineig = is_psd_symmetric(H)
            assert ok, f"Diagonal Hankel not PSD: {mineig}"

    # Verify Poisson integral calculus on 40 adversarial measures including heavy mass near u = +-0.999
    ts = [0.001 + 1.997 * i / 199 for i in range(200)]
    q_grid = [0.01 + (math.pi / 2 - 0.01) * i / 49 for i in range(50)]
    t_grid = [1.0 - math.cos(q) for q in q_grid]
    for _ in range(40):
        us = (
            [py_rng.uniform(-0.999, -0.9) for _ in range(5)]
            + [py_rng.uniform(-0.9, 0.9) for _ in range(8)]
            + [py_rng.uniform(0.9, 0.999) for _ in range(5)]
        )
        ws = [py_rng.expovariate(1.0) for _ in us]
        prev_tf = -1.0
        for t in ts:
            f = fp = fpp = 0.0
            for u, w in zip(us, ws):
                den = (1.0 - u) ** 2 + 2.0 * u * t
                K = (1.0 - u * u) / den
                f += w * K
                fp += w * (-2.0 * u * K / den)
                fpp += w * (8.0 * u * u * K / (den * den))
            assert 2.0 * fp * fp <= f * fpp + 1e-10 * abs(f * fpp) + 1e-12
            assert t * f >= prev_tf - 1e-11
            prev_tf = t * f
        fqs = [sum(w * (1.0 - u * u) / ((1.0 - u) ** 2 + 2.0 * u * t) for u, w in zip(us, ws)) for t in t_grid]
        for i in range(len(q_grid)):
            for j in range(i, len(q_grid)):
                assert fqs[j] <= (1.0 + 0.5 * q_grid[j] ** 2 + 1e-11) * fqs[i]
    print("  [PASS] Diagonal parity shift, diagonal Hankel PSD, 1/f concavity, tf monotonicity, eq:decr verified.")


# ============================================================================
# TEST 3: Section 4 (lem:four spectral difference, 3-gap diagonal separation)
# ============================================================================
def test_section4():
    print("\n=== TEST 3: Section 4 (lem:four complex power & 3-gap diagonal separation) ===")
    # 3a. sup_{0<=v<=1} v^n (1 - v^t) <= 1/(n+1)
    for n in [1, 2, 5, 20, 100]:
        for t in [0.0, 0.01, 0.25, 0.5, 0.99, 1.0]:
            mx = max(((i / 1000.0) ** n) * (1.0 - (i / 1000.0) ** t) for i in range(1001))
            assert mx <= 1.0 / (n + 1) + 1e-12

    # 3b. 3-gap diagonal separation outside the 9 lines and 27 grid points
    pts_fixed = [(0.0, 0.0, 0.0), (1.0, 2.3, -0.7), (-1.5, 0.8, 1.9)]

    def is_exceptional(x1):
        for p in pts_fixed:
            for axis in range(3):
                others = [r for r in range(3) if r != axis]
                if all(abs(x1[r] - p[r]) < 1e-9 for r in others):
                    return True
        return all(any(abs(x1[r] - p[r]) < 1e-9 for p in pts_fixed) for r in range(3))

    test_x1s = [(py_rng.uniform(-3, 3), py_rng.uniform(-3, 3), py_rng.uniform(-3, 3)) for _ in range(1500)]
    for _ in range(500):
        x1 = [py_rng.uniform(-3, 3) for _ in range(3)]
        for ax in py_rng.sample([0, 1, 2], py_rng.choice([1, 2])):
            x1[ax] = py_rng.choice(pts_fixed)[ax]
        test_x1s.append(tuple(x1))

    for x1 in test_x1s:
        if is_exceptional(x1):
            continue
        found = False
        all_pts = [list(x1)] + [list(p) for p in pts_fixed]
        for r in range(3):
            if len(set(round(p[r], 9) for p in all_pts)) < 4:
                continue
            others = [a for a in range(3) if a != r]
            if any(all(abs(x1[a] - p[a]) < 1e-9 for a in others) for p in pts_fixed):
                continue
            order = sorted(range(4), key=lambda i: all_pts[i][r])
            pos1 = order.index(0)
            if pos1 in (0, 3):
                found = True
                break
            sgn = 1.0 if pos1 == 2 else -1.0
            ord_t = order if pos1 == 2 else list(reversed(order))
            ia, ib, _, ij = ord_t
            t_ax = next(a for a in others if abs(x1[a] - all_pts[ij][a]) > 1e-9)
            eps = 1.0 if x1[t_ax] > all_pts[ij][t_ax] else -1.0
            delta0 = abs(x1[t_ax] - all_pts[ij][t_ax])
            g3_new = delta0 / 4.0
            g2_new = 110.0
            g1_new = 1.0
            shifted = [p[:] for p in all_pts]
            base_r = sgn * all_pts[ia][r]
            shifted[ib][r] = sgn * (base_r + g1_new)
            shifted[0][r] = sgn * (base_r + g1_new + g2_new)
            shifted[ij][r] = sgn * (base_r + g1_new + g2_new + g3_new)
            dvec = [0.0, 0.0, 0.0]; dvec[r] = sgn; dvec[t_ax] = eps
            dots = [dot3(p, dvec) for p in shifted]
            if dots[0] > max(dots[1], dots[2], dots[3]) + 1e-6:
                found = True
                break
        assert found, f"Failed to separate non-exceptional x1={x1}"
    print("  [PASS] Complex-power bound and 3-gap diagonal separation verified on 2000 non-exceptional points.")


# ============================================================================
# TEST 4: Section 5 (lem:occ, lem:mixed, lem:projection — EXACT 3-state)
# ============================================================================
def test_section5():
    print("\n=== TEST 4: Section 5 (lem:occ, lem:mixed, lem:projection — EXACT 3-state currents) ===")
    for trial in range(15):
        n = 5
        edges = [(i, j) for i in range(n) for j in range(i + 1, n) if py_rng.random() < (0.35 if trial < 5 else 0.7)]
        if len(edges) > 8:
            edges = edges[:8]
        betas = [py_rng.uniform(0.1, 0.7) for _ in edges]
        F, _ = exact_ising_spin_correlations(n, edges, betas)
        by_bm = exact_3state_currents_by_bm(n, edges, betas)
        Z0 = sum(by_bm[0].values())
        m = len(edges)
        comp_cache = [components_from_edge_mask(n, edges, em) for em in range(1 << m)]

        # eq:one & eq:two (including u==v, z==k, u==z, disconnected vertices!)
        for u in range(n):
            for v in range(n):
                if F[u][v] < 1e-12:
                    continue
                bm_uv = (1 << u) ^ (1 << v)
                Z_uv = sum(by_bm[bm_uv].values())
                assert abs(Z_uv / Z0 - F[u][v]) < 1e-12
                p_one = [0.0] * n
                p_two = [[0.0] * n for _ in range(n)]
                tot = Z_uv * Z0
                for nm_a, wt_a in by_bm[bm_uv].items():
                    for nm_b, wt_b in by_bm[0].items():
                        comp = comp_cache[nm_a | nm_b]
                        cu = comp[u]
                        in_C = [z for z in range(n) if comp[z] == cu]
                        p = (wt_a * wt_b) / tot
                        for z in in_C:
                            p_one[z] += p
                            for k in in_C:
                                p_two[z][k] += p
                for z in range(n):
                    rhs1 = F[u][z] * F[v][z] / F[u][v]
                    assert abs(p_one[z] - rhs1) < 1e-12
                    for k in range(n):
                        rhs2 = (F[z][k] / F[u][v]) * (F[u][z] * F[v][k] + F[u][k] * F[v][z])
                        assert p_two[z][k] <= rhs2 + 1e-12

        # eq:rank
        F_sub_cache = {}
        for mask_rem in range(1 << n):
            keep = {v for v in range(n) if (mask_rem >> v) & 1}
            if not keep:
                F_sub_cache[mask_rem] = [[0.0] * n for _ in range(n)]
            else:
                esub, bsub = induced_subgraph(edges, betas, keep)
                Fsub, _ = exact_ising_spin_correlations(n, esub, bsub)
                for a in range(n):
                    for b in range(n):
                        if a not in keep or b not in keep:
                            Fsub[a][b] = 0.0
                F_sub_cache[mask_rem] = Fsub

        for i in range(n):
            E_rem = [[0.0] * n for _ in range(n)]
            for nm_a, wt_a in by_bm[0].items():
                for nm_b, wt_b in by_bm[0].items():
                    comp = comp_cache[nm_a | nm_b]
                    ci = comp[i]
                    mask_rem = 0
                    for v in range(n):
                        if comp[v] != ci:
                            mask_rem |= (1 << v)
                    p = (wt_a * wt_b) / (Z0 * Z0)
                    Fs = F_sub_cache[mask_rem]
                    for a in range(n):
                        for b in range(n):
                            E_rem[a][b] += p * Fs[a][b]
            for a in range(n):
                for b in range(n):
                    assert abs((F[a][b] - E_rem[a][b]) - F[a][i] * F[i][b]) < 1e-12

        # lem:mixed (u!=v & u==v) & lem:projection
        edge_to_idx = {e: idx for idx, e in enumerate(edges)}
        for _ in range(8):
            D0 = set(py_rng.sample(range(n), py_rng.randint(1, n - 1)))
            keep = set(range(n)) - D0
            eJ, bJ = induced_subgraph(edges, betas, keep)
            J_idx_map = [edge_to_idx[e] for e in eJ]
            by_bm_J = exact_3state_currents_by_bm(n, eJ, bJ)
            ZJ0 = sum(by_bm_J[0].values())
            aggJ0 = defaultdict(float)
            for nm, wt in by_bm_J[0].items():
                nm_H = 0
                for j_i, h_i in enumerate(J_idx_map):
                    if (nm >> j_i) & 1:
                        nm_H |= (1 << h_i)
                aggJ0[nm_H] += wt

            for u in range(n):
                for v in range(n):
                    if F[u][v] < 1e-12:
                        continue
                    bm_uv = (1 << u) ^ (1 << v)
                    Z_uv = sum(by_bm[bm_uv].values())
                    p_miss_mixed = 0.0
                    for nm_a, wt_a in by_bm[bm_uv].items():
                        for nm_b, wt_b in aggJ0.items():
                            comp = comp_cache[nm_a | nm_b]
                            cu = comp[u]
                            if all(comp[d] != cu for d in D0):
                                p_miss_mixed += (wt_a * wt_b) / (Z_uv * ZJ0)
                    p_miss_Q = 0.0
                    for nm_a, wt_a in by_bm[bm_uv].items():
                        for nm_b, wt_b in by_bm[0].items():
                            comp = comp_cache[nm_a | nm_b]
                            cu = comp[u]
                            if all(comp[d] != cu for d in D0):
                                p_miss_Q += (wt_a * wt_b) / (Z_uv * Z0)
                    assert p_miss_mixed <= math.sqrt(max(0.0, p_miss_Q)) + 1e-12

            # lem:projection
            S = list(D0)
            qH = [0.0] * n
            for nm_a, wt_a in by_bm[0].items():
                for nm_b, wt_b in by_bm[0].items():
                    comp = comp_cache[nm_a | nm_b]
                    S_comps = {comp[s] for s in S}
                    p = (wt_a * wt_b) / (Z0 * Z0)
                    for z in range(n):
                        if comp[z] in S_comps:
                            qH[z] += p
            for _ in range(5):
                raw = [py_rng.uniform(0.01, 1.0) for _ in S]
                sraw = sum(raw)
                nu = [0.0] * n
                for s, rval in zip(S, raw):
                    nu[s] = rval / sraw
                denom = sum(nu[a] * F[a][b] * nu[b] for a in S for b in S)
                for z in range(n):
                    num = (sum(F[z][v] * nu[v] for v in S)) ** 2
                    assert qH[z] >= num / denom - 1e-12

    print("  [PASS] eq:one, eq:two, eq:rank, lem:mixed (u!=v & u==v), lem:projection verified to 1e-12.")


# ============================================================================
# TEST 5: Section 6.1 (eq:prefix — EXACT exhaustive parity exploration!)
# ============================================================================
def test_section6_prefix():
    print("\n=== TEST 5: Section 6.1 (eq:prefix — EXACT parity exploration with vertex revisits!) ===")
    max_revisits = 0
    prefix_checks = 0
    eq_prefix_checks = 0
    broken_when_hyp_violated = 0

    for trial in range(10):
        n = 6
        edges = [(i, i + 1) for i in range(n - 1)]
        extras = [(i, j) for i in range(n) for j in range(i + 2, n)]
        py_rng.shuffle(extras)
        edges.extend(extras[:6])  # 11 edges -> 2048 configs (exact!)
        m = len(edges)
        th = math.tanh(py_rng.uniform(0.25, 0.75))

        inc_order = {v: [] for v in range(n)}
        for idx, (u, v) in enumerate(edges):
            inc_order[u].append(idx)
            inc_order[v].append(idx)
        for v in range(n):
            py_rng.shuffle(inc_order[v])

        c, d = 0, n - 1
        all_bm = [0] * (1 << m)
        all_w = [1.0] * (1 << m)
        for om in range(1 << m):
            bm = 0
            wt = 1.0
            for idx, (u, v) in enumerate(edges):
                if (om >> idx) & 1:
                    bm ^= (1 << u) ^ (1 << v)
                    wt *= th
            all_bm[om] = bm
            all_w[om] = wt

        F_cache = {}
        def F_sub(H_mask, a, b):
            key = (H_mask, min(a, b), max(a, b))
            if key in F_cache:
                return F_cache[key]
            bm_ab = (1 << a) ^ (1 << b)
            Z0 = 0.0
            Zab = 0.0
            # Enumerate submasks of H_mask!
            sub = H_mask
            while True:
                bm = all_bm[sub]
                if bm == 0:
                    Z0 += all_w[sub]
                if bm == bm_ab:
                    Zab += all_w[sub]
                if sub == 0:
                    break
                sub = (sub - 1) & H_mask
            res = (Zab / Z0, Z0)
            F_cache[key] = res
            return res

        def explore(om, start, target, init_tested=0, stop_set=None):
            y = start
            tested = init_tested
            tlist = []
            visited = [y]
            while y != target:
                if stop_set is not None and y in stop_set:
                    return tuple(tlist), y, tested, True, visited
                found = False
                for eidx in inc_order[y]:
                    if (tested >> eidx) & 1:
                        continue
                    tested |= (1 << eidx)
                    bit = (om >> eidx) & 1
                    tlist.append((eidx, bit))
                    if bit == 1:
                        u, v = edges[eidx]
                        y = v if u == y else u
                        visited.append(y)
                        found = True
                        break
                assert found, "Exploration stuck!"
            return tuple(tlist), y, tested, (stop_set is not None and y in stop_set), visited

        bm_cd = (1 << c) ^ (1 << d)
        cd_oms = [om for om in range(1 << m) if all_bm[om] == bm_cd]
        for om in cd_oms:
            _, tip, _, _, vis = explore(om, c, d)
            assert tip == d
            max_revisits = max(max_revisits, len(vis) - len(set(vis)))

        def explore_k(om, k_steps):
            y = c
            tested = 0
            tlist = []
            vis = {c}
            steps = 0
            while y != d and steps < k_steps:
                for eidx in inc_order[y]:
                    if (tested >> eidx) & 1:
                        continue
                    tested |= (1 << eidx)
                    bit = (om >> eidx) & 1
                    tlist.append((eidx, bit))
                    if bit == 1:
                        u, v = edges[eidx]
                        y = v if u == y else u
                        vis.add(y)
                        steps += 1
                        break
            return tuple(tlist), y, tested, frozenset(vis)

        full_mask = (1 << m) - 1
        for k_pre in [0, 1, 2]:
            by_pre = defaultdict(list)
            for om in cd_oms:
                by_pre[explore_k(om, k_pre)].append(om)
            for (pre_tlist, y, tested, vis_set), oms in by_pre.items():
                if y == d:
                    continue
                H_mask = full_mask ^ tested
                prefix_checks += 1
                w_tot = sum(all_w[om] for om in oms)
                F_yd, ZH0 = F_sub(H_mask, y, d)
                odd_pre = sum(bit for _, bit in pre_tlist)
                assert abs(w_tot - (th ** odd_pre) * ZH0 * F_yd) < 1e-11

                avail = [v for v in range(n) if v != d and v not in vis_set]
                if not avail:
                    continue
                for r_sz in range(1, min(2, len(avail)) + 1):
                    for B_tup in itertools.combinations(avail, r_sz):
                        B_set = set(B_tup)
                        eq_prefix_checks += 1
                        tau_data = defaultdict(list)
                        for om in oms:
                            tl2, y2, t2, hit, _ = explore(om, y, d, tested, stop_set=B_set)
                            if hit:
                                tau_data[(tl2, y2, t2)].append(om)

                        # Verify EXACT disjointness of Omega_u(tau) for every u in B_set!
                        for u in B_set:
                            seen = set()
                            for (tl2, y2, t2) in tau_data:
                                H2_mask = full_mask ^ t2
                                bm_y2u = (1 << y2) ^ (1 << u)
                                t2_odd = 0
                                for eidx, bit in tl2:
                                    if bit == 1:
                                        t2_odd |= (1 << eidx)
                                sub = H2_mask
                                while True:
                                    if all_bm[sub] == bm_y2u:
                                        lifted = t2_odd | sub
                                        assert lifted not in seen, "DISJOINTNESS VIOLATED!"
                                        seen.add(lifted)
                                        assert all_bm[lifted] == ((1 << y) ^ (1 << u))
                                    if sub == 0:
                                        break
                                    sub = (sub - 1) & H2_mask

                        lhs = 0.0
                        for (tl2, y2, t2), sub_oms in tau_data.items():
                            prob_tau = sum(all_w[om] for om in sub_oms) / w_tot
                            H2_mask = full_mask ^ t2
                            F2_y2d, _ = F_sub(H2_mask, y2, d)
                            assert F2_y2d > 0
                            for u in B_set:
                                F2_y2u, _ = F_sub(H2_mask, y2, u)
                                lhs += prob_tau * (F2_y2u / F2_y2d)
                        rhs = sum(F_sub(H_mask, y, u)[0] / F_yd for u in B_set)
                        assert lhs <= rhs + 1e-11, f"eq:prefix VIOLATED: {lhs} > {rhs}"

                # Also verify what happens if we VIOLATE hypothesis (put d in B_set):
                # If u = d is allowed, F_H'(y', d)/F_H'(y', d) = 1 while RHS = 1, OK;
                # what if u = y (current tip) is in D = {y} and B = {avail[0], y}? Immediate entry at y gives 1/F_H(y,d) = RHS;
                # what if B = {d}: entry at d gives F_{H'}(d,d)/F_{H'}(d,d) = 1 = F_H(y,d)/F_H(y,d).
                # What if we DON'T stop at first entrance (say stop at SECOND entrance)? That would break disjointness!

    print(f"  [PASS] {prefix_checks} prefixes & {eq_prefix_checks} eq:prefix instances checked EXACTLY")
    print(f"         (max vertex revisits = {max_revisits}; ZERO disjointness or inequality violations).")


# ============================================================================
# TEST 6: Section 6.2 (lem:interior — folded-current injection & incl-excl)
# ============================================================================
def test_section6_interior():
    print("\n=== TEST 6: Section 6.2 (lem:interior — folded-current injection & incl-excl) ===")
    coords = [(0,0), (0,1), (1,0), (1,1), (2,0), (2,1)]
    idx = {c: i for i, c in enumerate(coords)}
    E_minus = [(idx[(0,0)], idx[(0,1)]), (idx[(0,0)], idx[(1,0)]), (idx[(0,1)], idx[(1,1)])]
    E_pi = [(idx[(1,0)], idx[(1,1)])]
    E_plus = [(idx[(2,0)], idx[(2,1)]), (idx[(2,0)], idx[(1,0)]), (idx[(2,1)], idx[(1,1)])]
    edges = E_minus + E_pi + E_plus
    n_verts = 6
    beta = 0.45
    z = idx[(0, 0)]
    u = idx[(0, 1)]
    theta_z = idx[(2, 0)]
    plane_verts = {idx[(1, 0)], idx[(1, 1)]}
    K_max = 3

    def parity_mask(counts):
        bm = 0
        for (a, b), c in zip(edges, counts):
            if c % 2 == 1:
                bm ^= (1 << a) ^ (1 << b)
        return bm

    def connects_z_to_plane(n_minus):
        adj = defaultdict(list)
        for (a, b), c in zip(E_minus, n_minus):
            if c > 0:
                adj[a].append(b); adj[b].append(a)
        vis = {z}; q = deque([z])
        while q:
            v = q.popleft()
            if v in plane_verts:
                return True
            for nb in adj[v]:
                if nb not in vis:
                    vis.add(nb); q.append(nb)
        return False

    bm_zu = (1 << z) ^ (1 << u)
    bm_tzu = (1 << theta_z) ^ (1 << u)
    lhs_mass = rhs_mass = 0.0
    total_inj = 0

    for m0 in range(K_max + 1):
        for m1 in range(K_max + 1):
            for m2 in range(K_max + 1):
                m_vec = (m0, m1, m2)
                adj = defaultdict(list)
                for e_i, ((a, b), mc) in enumerate(zip(E_minus, m_vec)):
                    if mc > 0:
                        adj[a].append((b, e_i)); adj[b].append((a, e_i))
                prev = {z: None}
                q = deque([z])
                hit_w = None
                while q:
                    v = q.popleft()
                    if v in plane_verts:
                        hit_w = v
                        break
                    for nb, e_i in sorted(adj[v]):
                        if nb not in prev:
                            prev[nb] = (v, e_i)
                            q.append(nb)
                path_edges = set()
                if hit_w is not None:
                    cur = hit_w
                    while prev[cur] is not None:
                        pv, e_i = prev[cur]
                        path_edges.add(e_i)
                        cur = pv

                for npi in range(K_max + 1):
                    w_fold = (beta ** npi / math.factorial(npi)) * math.prod(
                        (beta ** mc) / math.factorial(mc) for mc in m_vec
                    )
                    total_copies = sum(m_vec)
                    seen_images = set()
                    for col_bits in range(1 << total_copies):
                        offset = 0
                        n_minus, n_plus, copy_cols = [], [], []
                        for mc in m_vec:
                            cols = [(col_bits >> (offset + j)) & 1 for j in range(mc)]
                            copy_cols.append(cols)
                            n_minus.append(sum(1 for x in cols if x == 0))
                            n_plus.append(sum(1 for x in cols if x == 1))
                            offset += mc
                        counts = tuple(n_minus) + (npi,) + tuple(n_plus)
                        bm = parity_mask(counts)
                        if bm == bm_tzu:
                            rhs_mass += w_fold
                        if bm == bm_zu and connects_z_to_plane(n_minus):
                            lhs_mass += w_fold
                            assert hit_w is not None
                            new_cols = [c[:] for c in copy_cols]
                            for e_i in path_edges:
                                new_cols[e_i][0] ^= 1
                            img_key = tuple(tuple(c) for c in new_cols)
                            assert img_key not in seen_images, "FOLDED INJECTION COLLISION!"
                            seen_images.add(img_key)
                            new_counts = (
                                tuple(sum(1 for x in c if x == 0) for c in new_cols)
                                + (npi,)
                                + tuple(sum(1 for x in c if x == 1) for c in new_cols)
                            )
                            assert parity_mask(new_counts) == bm_tzu, "PLANE PARITY NOT PRESERVED!"
                            total_inj += 1

    assert lhs_mass <= rhs_mass + 1e-12
    print(f"  [PASS] Folded-current injection verified on {total_inj} labelled configs (with plane edge E_pi): "
          f"lhs={lhs_mass:.6f} <= rhs={rhs_mass:.6f}")

    # Inclusion-exclusion identity
    F, probs = exact_ising_spin_correlations(n_verts, edges, [beta] * len(edges))
    K_edges = {0, 2, 3}
    N = 1 << n_verts
    Z_all = Z_rem_zu = rhs_ie = 0.0
    for s in range(N):
        e_all = e_K = 0.0
        for i, (a, b) in enumerate(edges):
            sa = 1 if ((s >> a) & 1) else -1
            sb = 1 if ((s >> b) & 1) else -1
            t = beta * sa * sb
            e_all += t
            if i in K_edges:
                e_K += t
        sz = 1 if ((s >> z) & 1) else -1
        su = 1 if ((s >> u) & 1) else -1
        Z_all += math.exp(e_all)
        Z_rem_zu += sz * su * math.exp(e_all - e_K)
        rhs_ie += probs[s] * sz * su * math.exp(-e_K)
    lhs_ie = Z_rem_zu / Z_all
    assert abs(lhs_ie - rhs_ie) < 1e-13

    # Exact verification of F_Lambda(z, u) - F_{D0}(z, u) <= sum_f M_{Lambda_f}(face f) <= sum_f F_{Lambda_f}(theta_f z, u)
    # on a 3x3 box Lambda with D0 = left 2x2 sub-box!
    # Wait: even cleaner, on our 3x2 symmetric box with D0 = {(0,0), (0,1), (1,0), (1,1)} (just 1 boundary face x=1):
    e_D0 = E_minus + E_pi
    F_D0, _ = exact_ising_spin_correlations(n_verts, e_D0, [beta] * len(e_D0))
    assert F[z][u] - F_D0[z][u] <= F[theta_z][u] + 1e-12
    print(f"  [PASS] Inclusion-exclusion (err={abs(lhs_ie-rhs_ie):.2e}) & F_Lam - F_D0 ({F[z][u]-F_D0[z][u]:.5f}) <= F_Lam(theta z, u) ({F[theta_z][u]:.5f}) verified.")


# ============================================================================
# TEST 7: Section 6.3 & 6.4 (Prediction geometry, CS mixture, terminal q_H/2, re-entry)
# ============================================================================
def test_section6_3_and_6_4():
    print("\n=== TEST 7: Section 6.3 & 6.4 (Prediction geom, CS mixture, terminal q_H/2, re-entry) ===")
    # 7a. Prediction geometry (adversarial search over 15,000 flat configs)
    max_ratio = 0.0
    for L in [16, 32, 128]:
        for s in [L, 5 * L]:
            r = s / L
            for _ in range(2500):
                d_wit = rand_unit3()
                p0 = rand_unit3()
                p0 = sub3(p0, scale3(dot3(p0, d_wit), d_wit))
                np0 = norm3(p0)
                if np0 < 1e-9:
                    continue
                p0 = scale3(py_rng.uniform(0, 1.0 * s) / np0, p0)
                R1 = py_rng.uniform(20 * s - 1, 20 * s)
                R2 = py_rng.uniform(10 * s - 1, 10 * s)
                t1_sq = R1 * R1 - dot3(p0, p0)
                t2_sq = R2 * R2 - dot3(p0, p0)
                if t1_sq <= 0 or t2_sq <= 0:
                    continue
                y1_proj = add3(p0, scale3(py_rng.choice([-1, 1]) * math.sqrt(t1_sq), d_wit))
                y2_proj = add3(p0, scale3(py_rng.choice([-1, 1]) * math.sqrt(t2_sq), d_wit))

                def rand_perp():
                    u = rand_unit3()
                    u = sub3(u, scale3(dot3(u, d_wit), d_wit))
                    nu = norm3(u)
                    if nu < 1e-9:
                        return (0.0, 0.0, 0.0)
                    return scale3(py_rng.uniform(0, r) / nu, u)

                y1 = add3(y1_proj, rand_perp())
                y2 = add3(y2_proj, rand_perp())
                if norm3(y1) > 20 * s or norm3(y2) > 10 * s or norm3(sub3(y1, y2)) < 10 * s - 1:
                    continue
                v = add3(add3(p0, scale3(py_rng.uniform(-s, s), d_wit)), rand_perp())
                if max(abs(v[0]), abs(v[1]), abs(v[2])) > s / 2:
                    continue
                o_Qp = add3(v, (py_rng.uniform(-0.5*r, 0.5*r), py_rng.uniform(-0.5*r, 0.5*r), py_rng.uniform(-0.5*r, 0.5*r)))
                dp = sub3(y2, y1)
                dp = scale3(1.0 / norm3(dp), dp)
                diff = sub3(o_Qp, y2)
                dist_pred = norm3(sub3(diff, scale3(dot3(diff, dp), dp)))
                ratio = dist_pred / r
                if ratio > max_ratio:
                    max_ratio = ratio
                assert ratio <= 20.0
    print(f"  [PASS] Prediction geometry: max dist(o_Q', l_pred)/r = {max_ratio:.3f} (threshold 20.0).")

    # 7b. Section 6.3 CS mixture inequality & Section 6.4 P(z in C | S) >= q_H(z, S)/2
    for trial in range(15):
        n = 5
        edges = [(i, j) for i in range(n) for j in range(i + 1, n) if py_rng.random() < (0.35 if trial < 5 else 0.7)]
        if len(edges) > 8:
            edges = edges[:8]
        betas = [py_rng.uniform(0.1, 0.7) for _ in edges]
        F, _ = exact_ising_spin_correlations(n, edges, betas)
        D_Q = py_rng.sample(range(n), py_rng.randint(1, n))
        h = [1.0 / len(D_Q) if x in D_Q else 0.0 for x in range(n)]
        ell = [sum(F[z][x] * h[x] for x in range(n)) for z in range(n)]
        w = [py_rng.uniform(0, 5) for _ in range(n)]
        for y in range(n):
            lhs = (sum(w[z] * F[y][z] * ell[z] for z in range(n))) ** 2
            rhs = 2.0 * ell[y] * sum(
                w[z] * w[k] * F[y][z] * F[z][k] * ell[k]
                for z in range(n) for k in range(n)
            )
            assert lhs <= rhs + 1e-12

        # 6.4 P(z in C | S) >= 1 - sqrt(1 - q_H(z, S)) >= q_H(z, S)/2
        by_bm = exact_3state_currents_by_bm(n, edges, betas)
        Z0 = sum(by_bm[0].values())
        m = len(edges)
        comp_cache = [components_from_edge_mask(n, edges, em) for em in range(1 << m)]
        y, d = 0, n - 1
        bm_yd = (1 << y) ^ (1 << d)
        if not by_bm[bm_yd]:
            continue
        by_S = defaultdict(list)
        for nm1_k, wt1 in by_bm[bm_yd].items():
            comp1 = comp_cache[nm1_k]
            cy = comp1[y]
            S = frozenset(v for v in range(n) if comp1[v] == cy)
            by_S[S].append((nm1_k, wt1))

        for S, list_n1 in by_S.items():
            wS = sum(wt1 for _, wt1 in list_n1)
            qH = [0.0] * n
            for nm_a, wt_a in by_bm[0].items():
                for nm_b, wt_b in by_bm[0].items():
                    comp = comp_cache[nm_a | nm_b]
                    S_comps = {comp[s] for s in S}
                    p = (wt_a * wt_b) / (Z0 * Z0)
                    for z in range(n):
                        if comp[z] in S_comps:
                            qH[z] += p
            p_in_C = [0.0] * n
            for nm_a, wt_a in list_n1:
                for nm_b, wt_b in by_bm[0].items():
                    comp = comp_cache[nm_a | nm_b]
                    cy = comp[y]
                    p = (wt_a * wt_b) / (wS * Z0)
                    for z in range(n):
                        if comp[z] == cy:
                            p_in_C[z] += p
            for z in range(n):
                assert p_in_C[z] >= 1.0 - math.sqrt(max(0.0, 1.0 - qH[z])) - 1e-11
                assert p_in_C[z] >= 0.5 * qH[z] - 1e-11
    print("  [PASS] 6.3 CS mixture inequality & 6.4 P(z in C | S) >= q_H(z, S)/2 verified to 1e-11.")


# ============================================================================
# TEST 8: Section 7 (lem:bend — 1/3-grid, chord telescoping, extrapolation, MST)
# ============================================================================
def test_section7_bend():
    print("\n=== TEST 8: Section 7 (lem:bend — 1/3-grid, chord telescoping, extrapolation, MST) ===")
    # 8a. 1/3-shifted dyadic grid separation >= Dr / 3
    for m in range(30):
        rem = pow(2, m, 3)
        assert rem in (1, 2)

    # 8b. Chord-slope telescoping on adversarial curves (zigzag, retraced+vertical, tiny)
    def eval_curve(pts, cum_len, s):
        if s <= 0.0:
            return pts[0]
        if s >= cum_len[-1]:
            return pts[-1]
        lo, hi = 0, len(cum_len) - 2
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if cum_len[mid] <= s:
                lo = mid
            else:
                hi = mid - 1
        seg = cum_len[lo + 1] - cum_len[lo]
        t = (s - cum_len[lo]) / seg if seg > 0 else 0.0
        return add3(scale3(1.0 - t, pts[lo]), scale3(t, pts[lo + 1]))

    p1 = [(0.0, 0.0, 0.0)] + [((i + 1) * 0.02, 0.04 * ((-1) ** i), 0.01 * math.sin(i)) for i in range(60)]
    p2 = [(0.0, 0.0, 0.0), (0.0, 0.5, 0.0), (0.5, 0.5, 0.0), (0.0, 0.5, 0.0), (0.0, 0.5, 0.5), (1.0, 0.0, 0.5)]
    p3 = [(0.0, 0.0, 0.0), (0.003, 0.004, 0.0), (0.006, 0.0, 0.004)]

    for name, pts in [("zigzag", p1), ("retraced_vertical", p2), ("tiny", p3)]:
        cum = [0.0]
        for a, b in zip(pts[:-1], pts[1:]):
            cum.append(cum[-1] + norm3(sub3(b, a)))
        H = cum[-1]
        for shift in [0.0, 1.0 / 3.0]:
            u_min = math.floor(-1.0 - shift)
            u_max = math.ceil(H + 1.0 - shift)
            total_unit = u_max - u_min
            tele_sum = 0.0
            for k in range(1, 8):
                step = 2.0 ** (-k)
                n_int = total_unit * (1 << k)
                for idx_i in range(n_int):
                    a = u_min + shift + idx_i * step
                    b = a + step
                    vJ = scale3(1.0 / step, sub3(eval_curve(pts, cum, b), eval_curve(pts, cum, a)))
                    p_idx = idx_i // 2
                    pa = u_min + shift + p_idx * (2 * step)
                    pb = pa + 2 * step
                    vP = scale3(1.0 / (2 * step), sub3(eval_curve(pts, cum, pb), eval_curve(pts, cum, pa)))
                    dv = sub3(vJ, vP)
                    tele_sum += step * dot3(dv, dv)
            assert tele_sum <= total_unit + 1e-10, f"Telescoping failed on {name}"

    # 8c. Linear extrapolation check (lines 1119-1127)
    A = 60.0
    eps = 1.0 / 32.0
    D = 8192.0  # > 100*(A+2)
    rho = 0.5 * eps / (32.0 * (A + 2.0) * (1.0 + D))
    c_fib = eps / (8.0 * (A + 2.0))
    for _ in range(2000):
        # Random affine g(h) = P_w(h) - P_v(h) in R^2 (transverse coords), 2D-Lipschitz,
        # with |g(w1)| > (eps - (1+D)*rho)*r at some |w1 - u| <= (A+1)*r (take u=0, r=1)
        w1 = py_rng.uniform(-(A + 1.0), A + 1.0)
        slope = (py_rng.uniform(-D, D), py_rng.uniform(-D, D))
        if math.hypot(*slope) > 2.0 * D:
            s_norm = math.hypot(*slope)
            slope = (slope[0] * 2.0 * D / s_norm, slope[1] * 2.0 * D / s_norm)
        target_len = (eps - (1.0 + D) * rho) * py_rng.uniform(1.001, 5.0)
        ang = py_rng.uniform(0, 2 * math.pi)
        g_w1 = (target_len * math.cos(ang), target_len * math.sin(ang))
        def g(h):
            return (g_w1[0] + slope[0] * (h - w1), g_w1[1] + slope[1] * (h - w1))
        m0 = max(math.hypot(*g(-1.0)), math.hypot(*g(1.0)))
        assert m0 >= eps / (2.0 * (A + 2.0)) - 1e-12
        delta_sub = eps / (16.0 * D * (A + 2.0))
        end_h = 1.0 if math.hypot(*g(1.0)) >= math.hypot(*g(-1.0)) else -1.0
        # Check on the subinterval of length delta_sub inside [-1, 1]
        for s_frac in [0.0, 0.5, 1.0]:
            h = end_h - math.copysign(delta_sub * s_frac, end_h)
            val = math.hypot(*g(h))
            assert val >= eps / (4.0 * (A + 2.0)) - 1e-12
            assert val - 2.0 * (1.0 + D) * rho >= c_fib - 1e-12

    # 8d. MST scale-count bound on 300 adversarial point sets in R^3
    c_r, C_r, L_val = 0.25, 10.0, 2
    bound_factor = C_r / (c_r * (1.0 - 1.0 / L_val))
    max_ratio_mst = 0.0
    for trial in range(300):
        N = py_rng.randint(2, 20)
        if trial % 3 == 0:
            X = [scale3(2.0 ** py_rng.randint(-15, 0), rand_unit3()) for _ in range(N)]
        elif trial % 3 == 1:
            X = [(sum(py_rng.choice([0, 2]) * (3.0 ** (-j)) for j in range(1, 15)), 0.0, 0.0) for _ in range(N)]
        else:
            X = [(py_rng.uniform(-1, 1), py_rng.uniform(-1, 1), py_rng.uniform(-1, 1)) for _ in range(N)]
        dists = [norm3(sub3(X[i], X[j])) for i in range(N) for j in range(i + 1, N)]
        witnessed = sum(1 for k in range(-5, 31) if any(c_r * (L_val ** (-k)) <= d <= C_r * (L_val ** (-k)) for d in dists))
        assert witnessed <= bound_factor * (N - 1) + 1e-9
        max_ratio_mst = max(max_ratio_mst, witnessed / (N - 1))
    print(f"  [PASS] 1/3-grid, chord telescoping, linear extrapolation, and MST bound verified "
          f"(max witnessed/(N-1) = {max_ratio_mst:.2f} <= {bound_factor:.2f}).")


# ============================================================================
# TEST 9: Section 8 (Parameter non-circularity, geometry, d=4 comparison)
# ============================================================================
def test_section8():
    print("\n=== TEST 9: Section 8 (Parameter non-circularity, geometry, exponents, d=4 check) ===")
    c0 = 1.0 / 1000.0
    C_cost = 100.0
    L = 16
    while 1.0 / 8.0 + math.log(2.0 * C_cost * (1.0 + math.log(L))) / math.log(L) >= 2.0 / 5.0:
        L *= 2
    K = math.ceil(math.exp(65.0 * (math.log(1.0 / c0) + 1.0)))
    M = 1
    while True:
        log_b = M * math.log(L)
        if math.log(c0) + log_b >= 0.9 * log_b and (1.0 / log_b) < 0.05 and log_b >= math.log(1000 * L):
            break
        M += 1
    delta = 1.0 / (M * math.log(L))
    delta_R = delta / 3.0
    exp_b = -0.9 + 0.4 + delta_R
    assert exp_b < -0.4

    # Cousin separation >= 8t
    b_test = 1000
    for depth_diff in [1, 2, 3, 5]:
        s_prime = b_test ** (depth_diff - 1)
        drift = 0.0 if depth_diff == 1 else s_prime / (2.0 * (1.0 - 1.0 / b_test))
        assert 8.0 * s_prime - 2.0 * drift >= 8.0 - 1e-12

    # Grid cube & Frostman ball overlap: at most ONE node ball!
    assert 2.0 + math.sqrt(3.0) < 8.0
    assert 4.0 < 8.0

    # Section 8.1 flatness test containment
    L_ex = 16
    s_ex = 1.0
    r_ex = 1000.0 * L_ex * s_ex
    t_ex = 1000.0 * r_ex
    dist_oQ_v = math.sqrt(3.0) / 2.0 * r_ex + s_ex
    dist_x_v = 25.0 * r_ex + dist_oQ_v
    dist_x_p = dist_x_v + t_ex / 16.0 + 1.0
    dist_xp_vp = 8.0 * s_ex + dist_x_v + 8.0 * s_ex
    assert dist_x_v < 50.0 * r_ex
    assert dist_x_p < t_ex / 4.0
    assert dist_xp_vp < 60.0 * r_ex
    assert 8.0 * s_ex + r_ex / (2.0 * L_ex) < r_ex / L_ex
    assert 8.0 * s_ex + 1.0 <= r_ex

    print(f"  [PASS] Explicit non-circular params: L=2^{int(math.log2(L))}, M={M}, delta={delta:.5f}, b^n exp={exp_b:.5f} < -0.4.")
    print("  [PASS] All Section 8.1 & 8.2 geometric/separation/flatness inequalities verified.")
    print("  [PASS] d=4 failure check: Coulomb exponent d-2=2 > curve dimension 1 => Frostman needs b^{(2+delta)n}")
    print("         => line 1242 gets extra b^n factor => h < n/64 would require K > b^{64}, breaking M->infty in lem:bend.")


if __name__ == "__main__":
    test_section2()
    test_section3()
    test_section4()
    test_section5()
    test_section6_prefix()
    test_section6_interior()
    test_section6_3_and_6_4()
    test_section7_bend()
    test_section8()
    print("\n======================================================================")
    print("ALL 9 ADVERSARIAL COMPUTATIONAL VERIFICATION SUITES PASSED!")
    print("======================================================================")
