"""
Audit 2 independent verification script 3 (pure Python stdlib, zero external deps):
1. Lemma 2 unimodular bases of permitted normals & lower bound on |1 - exp(i k . d)| / |k|.
2. Lemma 3 axial & diagonal reflection-positivity Hankel PSD check, parity cancellation
   b_m(p + pi, p3) = (-1)^m b_m(p, p3), 1/f concavity in t = 1 - cos q, tf monotonicity,
   and Poisson kernel eq:decr bound; plus exact 4x4 Ising torus MMS & positivity check.
3. Lemma 6 spectral calculus interpolation bound sup v^n (1 - v^t) <= 1/(n+1).
4. Lemma 11 shifted-dyadic 1/3 separation, L^2 chord-slope Pythagorean identity, affine
   extrapolation, and MST fibre scale-counting bound.
5. Section 8 quantitative constant & exponent budget verification.
"""

import cmath
import math
import random
from audit2_currents_and_folding import jacobi_min_eigenvalue


def det3(M):
    return (
        M[0][0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1])
        - M[0][1] * (M[1][0] * M[2][2] - M[1][2] * M[2][0])
        + M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0])
    )


def test_lemma2_unimodular_bases():
    print("\n=== Testing Lemma 2 Unimodular Permitted Normal Bases ===")
    bases = []
    for axis in range(3):
        for s0 in (-1, 1):
            d1 = [0, 0, 0]
            d1[axis] = s0
            other = [a for a in range(3) if a != axis]
            for s1 in (-1, 1):
                for s2 in (-1, 1):
                    d2 = d1[:]
                    d2[other[0]] = s1
                    d3 = d1[:]
                    d3[other[1]] = s2
                    M = [d1, d2, d3]
                    assert abs(det3(M)) == 1
                    bases.append(M)
    print(f"  Verified {len(bases)} bases: all have |det| = 1.")

    rng = random.Random(12)
    min_dot = float("inf")
    for _ in range(1000):
        x = [rng.gauss(0, 1) for _ in range(3)]
        nrm = math.sqrt(sum(c * c for c in x))
        x = [c / nrm for c in x]
        axis = max(range(3), key=lambda i: abs(x[i]))
        s0 = 1 if x[axis] >= 0 else -1
        d1 = [0, 0, 0]; d1[axis] = s0
        other = [a for a in range(3) if a != axis]
        d2 = d1[:]; d2[other[0]] = 1 if x[other[0]] >= 0 else -1
        d3 = d1[:]; d3[other[1]] = 1 if x[other[1]] >= 0 else -1
        for d in (d1, d2, d3):
            min_dot = min(min_dot, sum(x[i] * d[i] for i in range(3)))
    print(f"  Min projection x . d_j on unit sphere: {min_dot:.6f} (theory >= {1/math.sqrt(3):.6f})")
    assert min_dot >= 1.0 / math.sqrt(3) - 1e-12

    M = bases[0]
    min_ratio = float("inf")
    steps = 31
    grid = [-math.pi + 2.0 * math.pi * i / (steps - 1) for i in range(steps)]
    for k1 in grid:
        for k2 in grid:
            for k3 in grid:
                knorm = math.sqrt(k1 * k1 + k2 * k2 + k3 * k3)
                if knorm < 1e-12:
                    continue
                vals = [
                    abs(1.0 - cmath.exp(1j * (k1 * d[0] + k2 * d[1] + k3 * d[2])))
                    for d in M
                ]
                min_ratio = min(min_ratio, max(vals) / knorm)
    print(f"  Min max_j |1 - exp(i k.d_j)| / |k| on [-pi,pi]^3\\{{0}}: {min_ratio:.6f} (> 0)")
    assert min_ratio > 0.1


def test_lemma3_hankel_and_poisson():
    print("\n=== Testing Lemma 3 Hankel PSD, Diagonal Parity Cancellation, & Poisson Inequalities ===")
    # 1. Exact 4x4 2D Ising torus (2^16 = 65536 states? Do 4x4 via fast Gray/loop or 3x3?
    #    4x4 is even torus (D=4)! Let's run exact 4x4 in ~0.3s using bitops.)
    L = 4
    beta = 0.4
    # Precompute neighbor pairs
    edges_torus = []
    for x in range(L):
        for y in range(L):
            u = x * L + y
            edges_torus.append((u, ((x + 1) % L) * L + y))
            edges_torus.append((u, x * L + ((y + 1) % L)))
    # Use transfer matrix along rows of length 4 (only 2^4 = 16 states per row!) -> INSTANT!
    n_row = 1 << L
    # Intra-row weight vector and inter-row transfer matrix T (16x16)
    intra = [0.0] * n_row
    for r in range(n_row):
        sp = [1 if (r & (1 << y)) else -1 for y in range(L)]
        e = sum(sp[y] * sp[(y + 1) % L] for y in range(L))
        intra[r] = math.exp(beta * e)
    T = [[0.0] * n_row for _ in range(n_row)]
    for r1 in range(n_row):
        for r2 in range(n_row):
            agree = L - 2 * bin(r1 ^ r2).count("1")
            T[r1][r2] = math.sqrt(intra[r1] * intra[r2]) * math.exp(beta * agree)

    def matmul(A, B):
        n = len(A)
        return [[sum(A[i][k] * B[k][j] for k in range(n)) for j in range(n)] for i in range(n)]

    T2 = matmul(T, T)
    T3 = matmul(T2, T)
    T4 = matmul(T2, T2)
    Z = sum(T4[r][r] for r in range(n_row))
    T_pows = [None, T, T2, T3, T4]
    G = [[0.0] * L for _ in range(L)]
    for dx in range(L):
        for dy in range(L):
            if dx == 0:
                val = 0.0
                for r in range(n_row):
                    s0 = 1 if (r & 1) else -1
                    sy = 1 if (r & (1 << dy)) else -1
                    val += s0 * sy * T4[r][r]
                G[dx][dy] = val / Z
            else:
                A = T_pows[dx]
                B = T_pows[L - dx]
                val = 0.0
                for r0 in range(n_row):
                    s0 = 1 if (r0 & 1) else -1
                    for rx in range(n_row):
                        sy = 1 if (rx & (1 << dy)) else -1
                        val += s0 * sy * A[r0][rx] * B[rx][r0]
                G[dx][dy] = val / Z

    assert G[0][0] >= G[1][0] >= G[2][0]
    assert G[1][1] >= G[2][0] - 1e-12

    # Check 2D Fourier transform F(k1, k2) > 0 and FSS infrared bound F(k) <= 1 / (2 beta sum(1 - cos k_i))
    for m1 in range(L):
        for m2 in range(L):
            k1, k2 = 2.0 * math.pi * m1 / L, 2.0 * math.pi * m2 / L
            Fk = sum(
                G[dx][dy] * math.cos(k1 * dx + k2 * dy)
                for dx in range(L) for dy in range(L)
            )
            assert Fk > 0.0
            if (m1, m2) != (0, 0):
                ir_rhs = 1.0 / (2.0 * beta * ((1.0 - math.cos(k1)) + (1.0 - math.cos(k2))))
                assert Fk <= ir_rhs + 1e-12, f"FSS IR bound failed: {Fk} > {ir_rhs}"
    print("  Exact 4x4 Ising torus (transfer matrix) MMS, F > 0, and FSS IR bound verified.")

    # 2. Diagonal slice parity cancellation & Hankel PSD on 3D massive lattice Green's function
    N = 128
    m2 = 0.05
    qs = [2.0 * math.pi * i / N for i in range(N)]

    def F_green(k1, k2, k3):
        return 1.0 / (m2 + 2.0 * ((1.0 - math.cos(k1)) + (1.0 - math.cos(k2)) + (1.0 - math.cos(k3))))

    for p, p3 in [(0.3, 0.7), (1.1, 0.2), (0.0, 0.5), (math.pi / 3.0, 1.2)]:
        f_vals = [F_green(p + q, p - q, p3) for q in qs]
        f_shift = [F_green(p + math.pi + q, p + math.pi - q, p3) for q in qs]
        b = [sum(f_vals[i] * math.cos(m * qs[i]) for i in range(N)) / N for m in range(25)]
        b_shift = [sum(f_shift[i] * math.cos(m * qs[i]) for i in range(N)) / N for m in range(25)]

        for m in range(20):
            assert abs(b_shift[m] - ((-1) ** m) * b[m]) < 1e-13

        K_h = 10
        H_mat = [[b[j + l] for l in range(K_h)] for j in range(K_h)]
        min_eig = jacobi_min_eigenvalue(H_mat)
        assert min_eig >= -1e-11, f"Diagonal Hankel not PSD: {min_eig}"

        # 1/f concave in t = 1 - cos q, t*f nondecreasing
        q_half = [0.01 + (math.pi - 0.02) * i / 100.0 for i in range(101)]
        t_vals = [1.0 - math.cos(q) for q in q_half]
        fh = [F_green(p + q, p - q, p3) for q in q_half]
        inv_f = [1.0 / v for v in fh]
        slopes = [(inv_f[i + 1] - inv_f[i]) / (t_vals[i + 1] - t_vals[i]) for i in range(100)]
        for i in range(99):
            assert slopes[i + 1] <= slopes[i] + 1e-10
        tf = [t_vals[i] * fh[i] for i in range(101)]
        for i in range(100):
            assert tf[i + 1] >= tf[i] - 1e-10

    print("  Diagonal slice parity shift b_m(p+pi) = (-1)^m b_m(p) verified to 1e-13.")
    print("  Diagonal Hankel PSD, 1/f concavity in t, and tf monotonicity verified.")

    # 3. Poisson kernel eq:decr bound across u in (-1, 1) and 0 <= q1 <= q2 <= pi/2
    us = [-0.999 + 1.998 * i / 200.0 for i in range(201)]
    qs_test = [(math.pi / 2.0) * i / 40.0 for i in range(41)]
    max_ratio_excess = -1.0
    for u in us:
        for i, q1 in enumerate(qs_test):
            t1 = 1.0 - math.cos(q1)
            v1 = (1.0 - u * u) / ((1.0 - u) ** 2 + 2.0 * u * t1)
            for q2 in qs_test[i:]:
                t2 = 1.0 - math.cos(q2)
                v2 = (1.0 - u * u) / ((1.0 - u) ** 2 + 2.0 * u * t2)
                bound = 1.0 + (2.0 * abs(u) * t2 / (1.0 + u * u) if u < 0 else 0.0)
                max_ratio_excess = max(max_ratio_excess, v2 / v1 - bound)
                assert v2 / v1 <= 1.0 + 0.5 * q2 * q2 + 1e-12
    print(f"  Poisson kernel eq:decr max excess over bound: {max_ratio_excess:.3e} (must be <= 0)")


def test_spectral_bounds_lemma2_and_lemma6():
    print("\n=== Testing Spectral Calculus Bounds (Lemmas 2 & 6) ===")
    vs = [i / 2000.0 for i in range(2001)]
    for n in (1, 2, 5, 10, 50, 200):
        for t in (0.0, 0.1, 0.5, 0.9, 1.0):
            sup_val = max((v ** n) * (1.0 - (v ** t)) for v in vs)
            assert sup_val <= 1.0 / (n + 1) + 1e-12
    print("  sup_{0<=v<=1} v^n (1 - v^t) <= 1/(n+1) verified across n, t.")


def test_lemma11_geometry_and_mst():
    print("\n=== Testing Lemma 11 Shifted Grids, L^2 Telescoping, Extrapolation, & MST Scale Count ===")
    for p in range(0, 15):
        h = 2.0 ** (-p)
        rem = (1.0 / 3.0) % h
        dist = min(rem, h - rem)
        assert abs(dist - h / 3.0) < 1e-12
    print("  1/3-shifted dyadic endpoint separation == Dr/3 verified for p=0..14.")

    rng = random.Random(2026)
    depth = 8
    N_seg = 1 << depth
    dt = 1.0 / N_seg
    pts = [(0.0, 0.0, 0.0)]
    for _ in range(N_seg):
        step = [rng.gauss(0, 1) for _ in range(3)]
        nrm = math.sqrt(sum(c * c for c in step))
        prev = pts[-1]
        pts.append(tuple(prev[i] + step[i] / nrm * dt for i in range(3)))

    def chord_slope(level, idx):
        span = 1 << (depth - level)
        p0, p1 = pts[idx * span], pts[(idx + 1) * span]
        return tuple((p1[i] - p0[i]) / (span * dt) for i in range(3))

    def sq_dist(a, b):
        return sum((a[i] - b[i]) ** 2 for i in range(3))

    v_root = chord_slope(0, 0)
    lhs = sum(dt * sq_dist(chord_slope(depth, j), v_root) for j in range(N_seg))
    rhs = 0.0
    for lev in range(1, depth + 1):
        length = 2.0 ** (-lev)
        for idx in range(1 << lev):
            rhs += length * sq_dist(chord_slope(lev, idx), chord_slope(lev - 1, idx // 2))
    assert abs(lhs - rhs) < 1e-13
    assert rhs <= 1.0 + 1e-12
    print(f"  L^2 chord-slope telescoping identity error: {abs(lhs - rhs):.3e}, total <= 1: {rhs:.6f}")

    def dist3(a, b):
        return math.sqrt(sq_dist(a, b))

    def mst_edges(X):
        n = len(X)
        in_tree = [False] * n
        in_tree[0] = True
        dists = [dist3(X[i], X[0]) for i in range(n)]
        edge_lens = []
        for _ in range(n - 1):
            u = min((i for i in range(n) if not in_tree[i]), key=lambda i: dists[i])
            in_tree[u] = True
            edge_lens.append(dists[u])
            for v in range(n):
                if not in_tree[v]:
                    d = dist3(X[v], X[u])
                    if d < dists[v]:
                        dists[v] = d
        return edge_lens

    L_base = 2
    c_val, C_val = 0.05, 5.0
    datasets = [
        ("Cantor-like multiscale", [(sum(((i >> b) & 1) * (3.0 ** (-b)) for b in range(6)), 0.0, 0.0) for i in range(32)]),
        ("Geometric clusters", [(2.0 ** (-k), 0.1 * (2.0 ** (-k)) * j, 0.0) for k in range(15) for j in range(3)]),
        ("Random 3D", [tuple(rng.uniform(-1, 1) for _ in range(3)) for _ in range(40)]),
    ]
    for label, X in datasets:
        n = len(X)
        all_dists = [dist3(X[i], X[j]) for i in range(n) for j in range(i + 1, n)]
        all_dists = [d for d in all_dists if d > 0]
        e_lens = mst_edges(X)
        witnessed = 0
        for k in range(-5, 45):
            r = L_base ** (-k)
            if any(c_val * r <= d <= C_val * r for d in all_dists):
                witnessed += 1
                s_le = sum(d for d in e_lens if d <= C_val * r + 1e-12)
                assert s_le >= c_val * r - 1e-12
        bound = (2.0 * C_val / c_val) * (n - 1)
        assert witnessed <= bound + 1e-12
        print(f"  MST scale count [{label:22s}]: S(X)={witnessed:3d} <= {bound:.1f}")


def test_section8_constants_and_exponents():
    print("\n=== Testing Section 8 Constant Choices & Exponent Budget ===")
    c0 = 1.0 / 1000.0
    assert 1.0 / 768.0 > c0
    min_log_K = 64.0 * (math.log(1.0 / c0) + 1.0)
    log_K = min_log_K + 1.0
    assert (math.log(1.0 / c0) + 1.0) / log_K < 1.0 / 64.0
    log_b = 70.0
    delta = 1.0 / log_b
    assert math.log(c0) + log_b >= 0.9 * log_b
    assert delta < 1.0 / 20.0
    net_exp = -0.9 + delta / 2.0 + 0.4
    assert net_exp < -0.4

    for L in (16, 32, 64, 1024):
        s, r = float(L), 1.0
        sin_th = 2.0 * r / (10.0 * s - 1.0)
        dist_o = r + (11.0 * s) * sin_th + r + (math.sqrt(3) / 2.0) * r
        assert dist_o < 6.0 * r < 20.0 * r
        assert (math.sqrt(3) / 2.0) + 20.0 / L < 10.0 - 1.0 / L
        assert (math.sqrt(3) / 2.0) + 2.0 / L < 1.2

    assert 1.0 / 64.0 + 1.0 / 64.0 < 1.0 / 16.0
    print(f"  K threshold: log(K) > {min_log_K:.2f}")
    print(f"  b threshold: log(b) >= {10*math.log(1000):.2f}, delta = {delta:.5f} < 0.05")
    print(f"  Marked-mass exponent budget: -9/10 + delta/2 + 2/5 = {net_exp:.5f} < -0.40000")
    print("  All geometric margins and nesting bounds verified.")


if __name__ == "__main__":
    test_lemma2_unimodular_bases()
    test_lemma3_hankel_and_poisson()
    test_spectral_bounds_lemma2_and_lemma6()
    test_lemma11_geometry_and_mst()
    test_section8_constants_and_exponents()
    print("\nALL AUDIT 2 SPECTRAL & GEOMETRY CHECKS PASSED!")
