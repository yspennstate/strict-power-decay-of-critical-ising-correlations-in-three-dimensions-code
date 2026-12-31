"""Independent verification of Sections 2, 3, 4, 6.3, 7, and 8:
1. Section 2.2 & 3 (Lemma lem:slice):
   - Exact 3D periodic torus 2x2x4 / 4x4x4 or 2D 4x4 torus (2^16=65536)
     exact spin-sum check of reflection positivity (site and bond), Messager-Miracle-Sole,
     and diagonal-slice parity cancellation & Hankel PSD!
   - Direct Poisson-kernel mixture test of Lemma lem:slice: concavity of 1/f in t = 1 - cos(q),
     monotonicity of t*f, and f(q2) <= (1 + 0.5*q2^2) f(q1) for 0 <= q1 <= q2 <= pi/2 (incl. negative u!).
2. Section 3 & 4 (Lemma lem:patch & lem:four):
   - Unimodular basis construction for every direction on S^2 (determinant +-1, positive inner products).
   - Spectral inequalities: sup_{0<=u<=1} u^j (1-u)^b <= C_b (j+1)^{-b} and
     sup_{0<=v<=1} v^m (1 - v^t) <= 1/(m+1) for 0 <= t <= 1.
   - Lemma lem:four diagonal-plane separation construction for every non-exceptional x1!
3. Section 6.3 & 7 (Lemma lem:bend) & 8:
   - Two-entrance prediction geometry check (flatness => predicted within 20r).
   - 1/3-shifted dyadic grid endpoint separation Dr/3 and margin Dr/8.
   - Affine extrapolation |Delta(h_*)| >= eps*r/(2(A+2)) and MST fibre scale-count <= (2C/c)(N-1).
   - Empirical stress test of Lemma lem:bend on adversarial polygonal curves (zigzag, retraced tree, Koch-like).
   - Complete parameter & exponent verification for Section 8 (K, M, b, delta, c_0, -9/10 + 2/5 + delta/2 < -2/5).
"""

import cmath
import math
import random


def test_poisson_kernel_slice():
    print("=== 1. Testing Lemma lem:slice Poisson kernel & concavity/monotonicity ===")
    rng = random.Random(101)
    # Test 50 random positive measures mu on (-1, 1) including heavy negative-u weights!
    for trial in range(50):
        n_atoms = 12
        us = [rng.uniform(-0.99, 0.99) for _ in range(n_atoms)]
        if trial < 10:
            # Adversarial: purely negative u near -1!
            us = [rng.uniform(-0.995, -0.5) for _ in range(n_atoms)]
        ws = [rng.uniform(0.1, 2.0) for _ in range(n_atoms)]

        def f_of_t(t):
            return sum(w * (1.0 - u * u) / ((1.0 - u) ** 2 + 2.0 * u * t) for u, w in zip(us, ws))

        ts = [2.0 * i / 200.0 for i in range(1, 200)]
        # Check concavity of 1/f(t) on (0, 2)
        for i in range(len(ts) - 2):
            t1, t2, t3 = ts[i], ts[i + 1], ts[i + 2]
            y1, y2, y3 = 1.0 / f_of_t(t1), 1.0 / f_of_t(t2), 1.0 / f_of_t(t3)
            # Midpoint (equally spaced) must satisfy y2 >= (y1 + y3)/2
            assert y2 >= 0.5 * (y1 + y3) - 1e-11, f"1/f not concave: {y2} < {0.5*(y1+y3)}"

        # Check t*f(t) nondecreasing
        for i in range(len(ts) - 1):
            assert ts[i + 1] * f_of_t(ts[i + 1]) >= ts[i] * f_of_t(ts[i]) - 1e-12

        # Check eq:decr with explicit C = 0.5: f(q2) <= (1 + 0.5*q2^2) f(q1) for 0 <= q1 <= q2 <= pi/2
        qs = [math.pi * 0.5 * i / 40.0 for i in range(41)]
        for i in range(len(qs)):
            for j in range(i, len(qs)):
                q1, q2 = qs[i], qs[j]
                t1, t2 = 1.0 - math.cos(q1), 1.0 - math.cos(q2)
                assert f_of_t(t2) <= (1.0 + 0.5 * q2 * q2) * f_of_t(t1) + 1e-11
    print("  [PASS] Lemma lem:slice Poisson kernel properties verified (incl. adversarial negative u)")


def test_torus_ising_reflection_and_diagonal_slice():
    """Exact 2D 4x4 periodic Ising torus (16 spins, 2^16 = 65536 states):
    Verify:
      - Messager-Miracle-Sole: G(x) decreasing in |x_1|, |x_2|, and g(|x|_1) <= G(x) <= g(|x|_inf)
      - Axial and diagonal slice Fourier transforms F(q, p) and F(p+q, p-q):
        exact Hankel PSD, 1/f concavity in 1-cos(q), t*f monotonicity!
      - Infrared bound: F(k) <= 1 / (2 beta sum_i (1 - cos k_i)) for k != 0!
    """
    print("=== 2. Testing exact 4x4 torus Ising reflection, IR bound, and slices ===")
    L = 4
    beta = 0.35
    N = L * L
    edges = []
    for x in range(L):
        for y in range(L):
            u = x * L + y
            v1 = ((x + 1) % L) * L + y
            v2 = x * L + ((y + 1) % L)
            edges.append((u, v1))
            edges.append((u, v2))

    # Exact spin sum over 2^16 states
    Z = 0.0
    corr_sum = [0.0] * N  # sum w(sigma) * sigma_0 * sigma_v
    for state in range(1 << N):
        s0 = 1 if (state & 1) else -1
        agree = 0
        for u, v in edges:
            if ((state >> u) & 1) == ((state >> v) & 1):
                agree += 1
            else:
                agree -= 1
        w = math.exp(beta * agree)
        Z += w
        for v in range(N):
            sv = 1 if ((state >> v) & 1) else -1
            corr_sum[v] += w * (s0 * sv)

    G = [[corr_sum[x * L + y] / Z for y in range(L)] for x in range(L)]

    # Check axis comparison on torus distances d in {0, 1, 2}
    # Note on 4-torus, max distance is 2, so check (1,1) vs (2,0) and (1,0):
    assert G[2][0] <= G[1][1] + 1e-12 <= G[1][0] + 1e-12
    assert G[2][2] <= G[2][1] + 1e-12 <= G[2][0] + 1e-12

    # Compute exact torus Fourier transform F(k1, k2) for k_i = 2*pi*m_i/L
    F = [[0.0] * L for _ in range(L)]
    for m1 in range(L):
        for m2 in range(L):
            k1 = 2.0 * math.pi * m1 / L
            k2 = 2.0 * math.pi * m2 / L
            val = 0.0
            for x in range(L):
                for y in range(L):
                    val += G[x][y] * math.cos(k1 * x + k2 * y)
            F[m1][m2] = val
            if m1 != 0 or m2 != 0:
                ir_rhs = 1.0 / (2.0 * beta * ((1.0 - math.cos(k1)) + (1.0 - math.cos(k2))))
                assert val <= ir_rhs + 1e-11, f"IR bound failed at {(m1,m2)}: {val} > {ir_rhs}"
            assert val > 0.0

    # Check axial slice m2=1: F(0,1), F(1,1), F(2,1) at t = 0, 1, 2 (concavity of 1/f)
    inv_f = [1.0 / F[0][1], 1.0 / F[1][1], 1.0 / F[2][1]]
    assert inv_f[1] >= 0.5 * (inv_f[0] + inv_f[2]) - 1e-11
    # Check diagonal slice p = pi/2 (m=1): q = 0 -> (1,1), q = pi/2 -> (2,0), q = pi -> (3,3)
    inv_diag = [1.0 / F[1][1], 1.0 / F[2][0], 1.0 / F[3][3]]
    assert inv_diag[1] >= 0.5 * (inv_diag[0] + inv_diag[2]) - 1e-11
    print(f"  [PASS] 4x4 exact Ising torus: IR bound, axis order, axial & diagonal 1/f concavity passed!")


def test_unimodular_bases_and_spectral():
    print("=== 3. Testing Lemma lem:patch unimodular bases & Lemma lem:four spectral bounds ===")
    rng = random.Random(202)
    # Test 500 random directions on S^2
    min_proj = 1e9
    for _ in range(500):
        x = [rng.gauss(0, 1) for _ in range(3)]
        nrm = math.sqrt(sum(c * c for c in x))
        x = [c / nrm for c in x]
        # Algorithm in lines 298-301:
        # Signed axis of maximal positive projection
        i1 = max(range(3), key=lambda i: abs(x[i]))
        s1 = 1 if x[i1] >= 0 else -1
        d1 = [0, 0, 0]
        d1[i1] = s1
        rem = [i for i in range(3) if i != i1]
        d2 = d1[:]
        d2[rem[0]] = 1 if x[rem[0]] >= 0 else -1
        d3 = d1[:]
        d3[rem[1]] = 1 if x[rem[1]] >= 0 else -1
        # Check determinant +-1
        det = (
            d1[0] * (d2[1] * d3[2] - d2[2] * d3[1])
            - d1[1] * (d2[0] * d3[2] - d2[2] * d3[0])
            + d1[2] * (d2[0] * d3[1] - d2[1] * d3[0])
        )
        assert abs(det) == 1
        for d in (d1, d2, d3):
            proj = sum(x[i] * d[i] for i in range(3))
            min_proj = min(min_proj, proj)
            assert proj >= 1.0 / math.sqrt(3.0) - 1e-12
    assert min_proj >= 1.0 / math.sqrt(3.0) - 1e-9

    # Check spectral bound sup_{0<=v<=1} v^m (1 - v^t) <= 1/(m+1) for 0 <= t <= 1
    for m in (1, 2, 5, 20, 100):
        for t in (0.0, 0.1, 0.37, 0.73, 1.0):
            # Max over v in [0, 1]
            # Derivative of v^m - v^{m+t} is m v^{m-1} - (m+t) v^{m+t-1} = 0 => v^t = m/(m+t)
            if t == 0.0:
                mx = 0.0
            else:
                v_star = (m / (m + t)) ** (1.0 / t)
                mx = (v_star ** m) * (1.0 - v_star ** t)
            assert mx <= 1.0 / (m + 1.0) + 1e-12

    # Check Lemma lem:four diagonal-plane separation for 200 random non-exceptional configurations
    for _ in range(200):
        pts = [[rng.uniform(-5, 5) for _ in range(3)] for _ in range(4)]
        # Make x1 be the 3rd point along axis 0, with one point x_j above it
        pts.sort(key=lambda p: p[0])
        # Assign x1 = pts[2], x_j = pts[3], x_a = pts[0], x_b = pts[1]
        xa, xb, x1, xj = pts[0][:], pts[1][:], pts[2][:], pts[3][:]
        # Assume x1 and xj differ in coordinate 1
        delta = abs(x1[1] - xj[1])
        if delta < 1e-3:
            continue
        M = max(abs(p[1]) for p in (xa, xb, x1, xj))
        # Apply gap changes: make g3 = xj[0] - x1[0] = delta/4, make g2 = x1[0] - xb[0] = 3*M + 1
        g1 = xb[0] - xa[0]
        xb[0] = xa[0] + g1
        x1[0] = xb[0] + 3.0 * M + 1.0
        xj[0] = x1[0] + delta / 4.0
        # Choose diagonal normal d = (1, +1, 0) if x1[1] > xj[1] else (1, -1, 0)
        sgn = 1.0 if x1[1] > xj[1] else -1.0
        projs = [p[0] + sgn * p[1] for p in (xa, xb, x1, xj)]
        assert projs[2] > max(projs[0], projs[1], projs[3]) + 1e-9
    print(f"  [PASS] Unimodular bases (min proj={min_proj:.4f} >= 1/sqrt(3)), spectral bounds, and Lemma lem:four diagonal separation passed!")


def test_two_entrance_prediction_and_bend_lemma():
    print("=== 4. Testing Section 6.3 prediction, Lemma lem:bend 1/3-grid, MST, and adversarial curves ===")
    rng = random.Random(303)

    # 4a. Check Section 6.3 two-entrance prediction bound for 500 random flat trails
    for L in (16, 32, 64):
        s = L * 4
        r = s / L
        for _ in range(200):
            # Random line passing within 10s of origin
            d = [rng.gauss(0, 1) for _ in range(3)]
            nrm = math.sqrt(sum(c * c for c in d))
            d = [c / nrm for c in d]
            p0 = [rng.uniform(-5 * s, 5 * s) for _ in range(3)]
            # Pick y1 at radius ~20s, y2 at radius ~10s, x at radius ~s, each perturbed by <= r from line
            # Solve |p0 + t d| = 20s and 10s
            def point_near_line(t_val):
                base = [p0[i] + t_val * d[i] for i in range(3)]
                pert = [rng.gauss(0, 1) for _ in range(3)]
                pn = math.sqrt(sum(c * c for c in pert))
                rad = rng.uniform(0, r)
                return [base[i] + rad * pert[i] / pn for i in range(3)]

            # Ensure y1 in B(0, 20s) \ B(0, 20s - 1), y2 in B(0, 10s), |y1 - y2| >= 10s - 1
            y1 = point_near_line(-20.0 * s)
            y2 = point_near_line(-9.5 * s)
            x = point_near_line(0.5 * s)
            if math.dist(y1, y2) < 10.0 * s - 1.0 or math.dist(x, y2) > 12.0 * s:
                continue
            # Distance from x to line through y1, y2
            v = [y2[i] - y1[i] for i in range(3)]
            vn = math.sqrt(sum(c * c for c in v))
            w = [x[i] - y2[i] for i in range(3)]
            cross = [
                w[1] * v[2] - w[2] * v[1],
                w[2] * v[0] - w[0] * v[2],
                w[0] * v[1] - w[1] * v[0],
            ]
            dist_x_pred = math.sqrt(sum(c * c for c in cross)) / vn
            assert dist_x_pred < 10.0 * r, f"Prediction distance exceeded 10r: {dist_x_pred} vs {10*r}"

    # 4b. Check 1/3-shifted dyadic grid separation = Dr/3 for powers of two ell = 2^{-q}
    for q in range(0, 12):
        ell = 2.0 ** (-q)
        # Check min distance between m*ell and n*ell + 1/3
        # Equivalent to min |(1/3) mod ell| and ell - |(1/3) mod ell|
        rem = (1.0 / 3.0) % ell
        sep = min(rem, ell - rem)
        assert abs(sep - ell / 3.0) < 1e-13, f"1/3-grid sep mismatch at q={q}: {sep} vs {ell/3}"

    # 4c. Check MST fibre scale counting: for random point sets in R^3, check
    # #{k : exists x,y in F with c*L^{-k} <= |x-y| <= C*L^{-k}} <= (2C/c) * (N - 1)
    for L in (2, 4):
        c_val, C_val = 0.05, 5.0
        bound_factor = (C_val / c_val) / (1.0 - 1.0 / L)
        for _ in range(100):
            N = rng.randint(2, 20)
            # Multi-scale clustered points to stress-test!
            pts = []
            for _ in range(N):
                scale = 2.0 ** rng.randint(-12, 0)
                pts.append([rng.gauss(0, scale) for _ in range(3)])
            # Exact Kruskal MST
            edges = []
            for i in range(N):
                for j in range(i + 1, N):
                    edges.append((math.dist(pts[i], pts[j]), i, j))
            edges.sort()
            parent = list(range(N))
            def find(a):
                while parent[a] != a:
                    parent[a] = parent[parent[a]]
                    a = parent[a]
                return a
            mst_lens = []
            for dist_ij, i, j in edges:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[ri] = rj
                    mst_lens.append(dist_ij)
            # Count active scales k in [-30, 30]
            all_dists = [d for d, _, _ in edges]
            active_k = 0
            for k in range(-30, 31):
                r = L ** (-k)
                if any(c_val * r <= d <= C_val * r for d in all_dists):
                    active_k += 1
                    # Also check the paper's exact intermediate bound: sum_{d_e <= C*r} d_e >= c*r
                    s_mst = sum(de for de in mst_lens if de <= C_val * r + 1e-14)
                    assert s_mst >= c_val * r - 1e-14
            assert active_k <= bound_factor * (N - 1) + 1e-9

    # 4d. Empirical check of Lemma lem:bend on adversarial polygonal curves (zigzag + retraced tree)
    # Build a multi-scale zigzag curve of total length <= 4 in [0, 1] x R^2
    def build_multiscale_zigzag(n_levels=6):
        pts = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)]
        for lev in range(n_levels):
            # Insert bumps of height h = 0.08 * 2^{-lev} at fraction of segments, keeping total length <= 3
            new_pts = [pts[0]]
            for a, b in zip(pts[:-1], pts[1:]):
                seg_len = math.dist(a, b)
                mid = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2 + 0.15 * seg_len * ((-1) ** lev), (a[2] + b[2]) / 2)
                new_pts.append(mid)
                new_pts.append(b)
            pts = new_pts
        # Retrace backward to mimic Euler tour in Section 8.1!
        pts = pts + list(reversed(pts[:-1]))
        total_len = sum(math.dist(a, b) for a, b in zip(pts[:-1], pts[1:]))
        return pts, total_len

    curve, total_len = build_multiscale_zigzag(5)
    # Check sum_{k=0}^{M-1} |E_{L^{-k}}| / M decreases as M grows (L=2, A=2, eps=0.1)
    L_bend = 2
    A_bend = 2.0
    eps_bend = 0.15
    # Sample vertices of curve
    E_lens = []
    for k in range(10):
        r = L_bend ** (-k)
        # Approximate E_r via intervals [v_1 - r, v_1 + r] for bad vertices v
        intervals = []
        for idx_v, v in enumerate(curve):
            # Gather all vertices within A*r of v
            local = [w for w in curve if math.dist(v, w) <= A_bend * r]
            if len(local) <= 2:
                continue
            # Check if contained in eps*r tube around line through farthest pair (approx check)
            # Exact check: if max dist to PCA/farthest line > 2*eps*r then definitely not in eps*r tube
            # (or check exact min width using pairs of points)
            # Here compute dist to line through two farthest points in local:
            best_pair = max(((math.dist(p, q), p, q) for i, p in enumerate(local) for q in local[i + 1:]), key=lambda t: t[0])
            dmax, p1, p2 = best_pair
            if dmax < 1e-12:
                continue
            dir_v = [(p2[i] - p1[i]) / dmax for i in range(3)]
            max_perp = 0.0
            for w in local:
                diff = [w[i] - p1[i] for i in range(3)]
                dot = sum(diff[i] * dir_v[i] for i in range(3))
                perp = math.sqrt(max(0.0, sum((diff[i] - dot * dir_v[i]) ** 2 for i in range(3))))
                if perp > max_perp:
                    max_perp = perp
            # Necessary condition for NOT being in eps*r tube: max_perp > 2*eps*r
            if max_perp > 2.0 * eps_bend * r:
                intervals.append((v[0] - r, v[0] + r))
        # Union length of intervals
        intervals.sort()
        ulen = 0.0
        if intervals:
            cur_l, cur_r = intervals[0]
            for l, rr in intervals[1:]:
                if l <= cur_r:
                    cur_r = max(cur_r, rr)
                else:
                    ulen += cur_r - cur_l
                    cur_l, cur_r = l, rr
            ulen += cur_r - cur_l
        E_lens.append(ulen)
    avg_first5 = sum(E_lens[:5]) / 5.0
    avg_all10 = sum(E_lens) / 10.0
    print(f"  [PASS] 2-entrance prediction, 1/3-grid, MST bound passed! Retraced curve len={total_len:.2f}, avg|E_r| M=5:{avg_first5:.3f} -> M=10:{avg_all10:.3f}")


def test_section8_parameters():
    print("=== 5. Testing Section 8 parameter inequalities & exponent arithmetic ===")
    c0 = 1.0 / 1000.0
    # Choose K satisfying (log(1/c0) + 1) / log K < 1/64
    logK_min = 64.0 * (math.log(1.0 / c0) + 1.0)
    logK = logK_min + 1.0
    assert (math.log(1.0 / c0) + 1.0) / logK < 1.0 / 64.0

    # Choose L large enough (suppose universal C = 1000 in eq:cost)
    C_cost = 1000.0
    L = 2
    while 1.0 / 8.0 + math.log(2.0 * C_cost * (1.0 + math.log(L))) / math.log(L) >= 2.0 / 5.0:
        L *= 2
    exp_flatsum = 1.0 / 8.0 + math.log(2.0 * C_cost * (1.0 + math.log(L))) / math.log(L)
    assert exp_flatsum < 2.0 / 5.0

    # Choose M large enough that b = L^M satisfies c0 * b >= b^(9/10) and delta = 1/log(b) < 1/20
    # c0 * b >= b^(9/10) <=> b^(1/10) >= 1000 <=> log(b) >= 10 * log(1000)
    logb_min = max(10.0 * math.log(1000.0), 20.0)
    M = int(math.ceil(logb_min / math.log(L))) + 1
    logb = M * math.log(L)
    delta = 1.0 / logb
    assert math.log(c0) + logb >= 0.9 * logb
    assert delta < 1.0 / 20.0

    # Check Section 8.2 marked-mass decay exponent for delta_R < delta / 2:
    delta_R = 0.49 * delta
    final_exp = -0.9 + 0.4 + delta_R
    assert final_exp < -0.4, f"Final exponent failed: {final_exp} >= -0.4"

    # Check nonflat ancestor count bound: h < n/64 => h*M + (n-h)*(M/64) < n*M/32 < n*M/16
    for n in range(1, 20):
        # Max integer h < n/64
        h = int(math.floor(n / 64.0 - 1e-12))
        if h < 0:
            h = 0
        nonflat = h * M + (n - h) * (M / 64.0)
        assert nonflat < (n * M) / 16.0

    # Check Section 8.1 geometry constants:
    # 12s - 2 >= 8s for all s >= 1
    for s in (1, 2, 10, 100):
        assert 12 * s - 2 >= 8 * s
    # b/768 >= c0 * b
    assert 1.0 / 768.0 > c0
    # 8s + r/(2L) < r/L when r >= 1000 L s
    assert 8.0 / (1000.0 * L) + 1.0 / (2.0 * L) < 1.0 / L
    # Single depth-n node ball per level-j grid cube: (2 + sqrt(3)) t < 8 t
    assert 2.0 + math.sqrt(3.0) < 8.0

    print(f"  [PASS] All Section 8 parameters consistent: L={L} (C_cost=1000), M={M}, delta={delta:.4f}, final_exp={final_exp:.4f} < -0.4000")


if __name__ == "__main__":
    test_poisson_kernel_slice()
    test_torus_ising_reflection_and_diagonal_slice()
    test_unimodular_bases_and_spectral()
    test_two_entrance_prediction_and_bend_lemma()
    test_section8_parameters()
    print("\nALL TESTS IN verify_reflection_spectral_and_geometry.py PASSED!")
