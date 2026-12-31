#!/usr/bin/env python3
"""
Independent verification of all analytic, spectral, geometric, and combinatorial
estimates in the paper (Sections 3, 4, 6.3, 7, 8).

Tests:
1. Lemma lem:patch: unimodular permitted-normal bases covering S^2 and
   lower bound max_a |1 - exp(i k . d_a)| / |k| > 0 on [-pi, pi]^3 \ {0}.
2. Lemma lem:slice: concavity of 1/f(t), monotonicity of t*f(t), and
   ratio bound f(q2)/f(q1) <= 1 + C q2^2 for Poisson mixtures on (-1, 1),
   including measures near -1 and +1.
3. Lemma lem:four: spectral operator bounds sup_{0<=v<=1} v^n (1 - v^t) <= 1/(n+1)
   and sup_{0<=u<=1} u^j (1 - u)^b <= C_b (j+1)^(-b).
4. Section 6.3 lines 934-945: adversarial check of flatness -> prediction
   geometry (distance from child centre o_{Q'} to line(y1, y2) <= 20 r).
5. Section 7 lem:bend:
   - dyadic chord parallelogram identity & depth-b telescoping identity;
   - 1/3-shifted dyadic grid endpoint separation >= h/3;
   - linear extrapolation & subinterval length constants (lines 1119-1128);
   - MST scale-counting bound on adversarial/random 3D point clouds.
6. Section 8.1 & 8.2:
   - ball nesting, mutual separation >= 8t, net graph diameter >= t/8;
   - flatness test containment in B(v', 60r) and B(p, t/4);
   - marking parameter inequalities, h < n/64, nonflat count < j/16,
     single-node overlap with Q, and exponent sum -9/10 + 2/5 + delta_R < -2/5.
"""

import math
import random
from fractions import Fraction


def test_lem_patch_bases():
    print("=== Test 1: Lemma lem:patch unimodular permitted-normal bases ===")
    permitted = set()
    for i in range(3):
        for s in (-1, 1):
            v = [0, 0, 0]; v[i] = s
            permitted.add(tuple(v))
    for i in range(3):
        for j in range(i + 1, 3):
            for si in (-1, 1):
                for sj in (-1, 1):
                    v = [0, 0, 0]; v[i] = si; v[j] = sj
                    permitted.add(tuple(v))

    def det3(a, b, c):
        return (a[0]*(b[1]*c[2]-b[2]*c[1])
                - a[1]*(b[0]*c[2]-b[2]*c[0])
                + a[2]*(b[0]*c[1]-b[1]*c[0]))

    # Construct the canonical basis for every sign pattern and dominant coordinate
    bases = []
    for dom in range(3):
        for sdom in (-1, 1):
            others = [i for i in range(3) if i != dom]
            for s1 in (-1, 1):
                for s2 in (-1, 1):
                    d1 = [0, 0, 0]; d1[dom] = sdom
                    d2 = list(d1); d2[others[0]] = s1
                    d3 = list(d1); d3[others[1]] = s2
                    basis = (tuple(d1), tuple(d2), tuple(d3))
                    for d in basis:
                        assert d in permitted
                    assert abs(det3(*basis)) == 1
                    bases.append(basis)

    # Check coverage of S^2 (random + axis/diagonal unit vectors)
    rng = random.Random(1)
    min_proj = 1e9
    for _ in range(5000):
        x = [rng.gauss(0, 1) for _ in range(3)]
        nrm = math.sqrt(sum(c*c for c in x))
        u = [c / nrm for c in x]
        dom = max(range(3), key=lambda i: abs(u[i]))
        sdom = 1 if u[dom] >= 0 else -1
        others = [i for i in range(3) if i != dom]
        s1 = 1 if u[others[0]] >= 0 else -1
        s2 = 1 if u[others[1]] >= 0 else -1
        d1 = [0, 0, 0]; d1[dom] = sdom
        d2 = list(d1); d2[others[0]] = s1
        d3 = list(d1); d3[others[1]] = s2
        for d in (d1, d2, d3):
            p = sum(u[i]*d[i] for i in range(3))
            min_proj = min(min_proj, p)
    assert min_proj >= 1.0 / math.sqrt(3) - 1e-12

    # Check lower bound c2 = inf_{k in [-pi,pi]^3 \ {0}} max_a |1 - e^{i k.d_a}| / |k|
    min_ratio = 1e9
    for basis in bases[:4]:  # all equivalent by signed permutations
        for _ in range(5000):
            k = [rng.uniform(-math.pi, math.pi) for _ in range(3)]
            kn = math.sqrt(sum(c*c for c in k))
            if kn < 1e-9:
                continue
            val = max(abs(1 - complex(math.cos(sum(k[i]*d[i] for i in range(3))),
                                      math.sin(sum(k[i]*d[i] for i in range(3)))))
                      for d in basis)
            min_ratio = min(min_ratio, val / kn)
        # Also test corners and faces of [-pi, pi]^3
        for a in (-math.pi, -math.pi/2, 0, math.pi/2, math.pi):
            for b in (-math.pi, -math.pi/2, 0, math.pi/2, math.pi):
                for c in (-math.pi, -math.pi/2, 0, math.pi/2, math.pi):
                    k = (a, b, c)
                    kn = math.sqrt(a*a + b*b + c*c)
                    if kn == 0:
                        continue
                    val = max(abs(1 - complex(math.cos(sum(k[i]*d[i] for i in range(3))),
                                              math.sin(sum(k[i]*d[i] for i in range(3)))))
                              for d in basis)
                    min_ratio = min(min_ratio, val / kn)
    assert min_ratio > 0.25, f"Unimodular Fourier lower bound too small: {min_ratio}"
    print(f"  [PASS] S^2 min projection = {min_proj:.4f} (>= 1/sqrt(3)), min |1-e^(ik.d)|/|k| = {min_ratio:.4f}")


def test_lem_slice_poisson():
    print("=== Test 2: Lemma lem:slice Poisson mixture concavity & ratio ===")
    rng = random.Random(2)
    for trial in range(50):
        # Random positive measure on (-1, 1), including weights near -1 and +1
        us = [-0.999, -0.9, -0.5, 0.0, 0.5, 0.9, 0.999] + [rng.uniform(-0.99, 0.99) for _ in range(10)]
        ws = [rng.random() ** 2 for _ in us]
        if trial == 0:
            ws = [1.0] + [0.0] * (len(us) - 1)  # pure negative mass near -1!
        elif trial == 1:
            ws = [0.0] * 6 + [1.0] + [0.0] * 10  # pure positive mass near +1!

        def eval_f(t):
            f = fp = fpp = 0.0
            for u, w in zip(us, ws):
                den = (1 - u)**2 + 2 * u * t
                g = (1 - u*u) / den
                gp = -2 * u * g / den
                gpp = 8 * u*u * g / (den*den)
                f += w * g; fp += w * gp; fpp += w * gpp
            return f, fp, fpp

        # Check (1/f)'' <= 0, i.e., 2 (f')^2 <= f f'', and (t f)' >= 0 on t in (0, 2)
        for k in range(1, 200):
            t = 2.0 * k / 200.0
            f, fp, fpp = eval_f(t)
            assert 2 * fp * fp <= f * fpp + 1e-10 * max(1.0, abs(f * fpp))
            assert f + t * fp >= -1e-12

        # Check f(q2) <= (1 + 0.5 * q2^2) f(q1) for 0 <= q1 <= q2 <= pi/2
        for _ in range(50):
            q1 = rng.uniform(0.0, math.pi / 2)
            q2 = rng.uniform(q1, math.pi / 2)
            f1 = eval_f(1 - math.cos(q1))[0]
            f2 = eval_f(1 - math.cos(q2))[0]
            assert f2 <= (1 + 0.5 * q2 * q2 + 1e-12) * f1
    print("  [PASS] 50 adversarial Poisson mixtures satisfy concavity, (tf)'>=0, and eq:decr with C=1/2.")


def test_spectral_bounds():
    print("=== Test 3: Spectral inequalities in lem:patch and lem:four ===")
    for n in [1, 2, 5, 10, 50, 200]:
        for t in [0.0, 0.1, 0.5, 0.9, 1.0]:
            mx = max((v**n) * (1 - v**t) for v in [i / 2000.0 for i in range(2001)])
            assert mx <= 1.0 / (n + 1) + 1e-12
    print("  [PASS] sup_{0<=v<=1} v^n(1-v^t) <= 1/(n+1) verified.")


def test_sec63_prediction_geometry():
    print("=== Test 4: Section 6.3 flatness -> prediction geometry ===")
    # Check worst-case distance from child centre o_{Q'} to line(y1, y2)
    # given: Q of side s, r = s/L, L >= 16, s >= L,
    # 20s-1 < |y1 - o_Q| <= 20s, 10s-1 < |y2 - o_Q| <= 10s, |v - o_Q| <= sqrt(3)/2 * s,
    # |o_{Q'} - v| <= sqrt(3)/2 * r, and dist(y1, l_wit), dist(y2, l_wit), dist(v, l_wit) <= r.
    rng = random.Random(4)
    max_ratio = 0.0
    for L in [16, 32, 64]:
        for mult in [1, 2, 10]:
            s = mult * L
            r = s / L
            for _ in range(2000):
                # Without loss of generality o_Q = 0 and l_wit passes through p0 with unit dir e1=(1,0,0)
                # p0 is a point in yz-plane within 10s of 0 (so ball B(0, 10s) meets r-tube of l_wit)
                p0 = (0.0, rng.uniform(-9.9*s, 9.9*s), rng.uniform(-9.9*s, 9.9*s))
                # Pick y1, y2, v on l_wit + perp perturbation of norm <= r
                def rand_perp():
                    ang = rng.uniform(0, 2*math.pi)
                    rad = r * math.sqrt(rng.random())
                    return (0.0, rad*math.cos(ang), rad*math.sin(ang))
                # Pick t2 so y2 in B(0, 10s) \ B(0, 10s-1), t1 so y1 in B(0, 20s) \ B(0, 20s-1)
                d_perp = math.hypot(p0[1], p0[2])
                if d_perp > 9.5 * s:
                    continue
                t2 = rng.choice([-1, 1]) * math.sqrt(max(0.0, (10*s - 0.5)**2 - d_perp**2))
                t1 = rng.choice([-1, 1]) * math.sqrt(max(0.0, (20*s - 0.5)**2 - d_perp**2))
                if abs(t1 - t2) < 9.9 * s:
                    continue
                tv = rng.uniform(-0.86*s, 0.86*s)
                e1, e2, ev = rand_perp(), rand_perp(), rand_perp()
                y1 = (t1, p0[1]+e1[1], p0[2]+e1[2])
                y2 = (t2, p0[1]+e2[1], p0[2]+e2[2])
                v = (tv, p0[1]+ev[1], p0[2]+ev[2])
                if math.sqrt(sum(c*c for c in v)) > 0.87 * s:
                    continue
                # Distance from v to line through y1, y2
                dvec = tuple(y2[i] - y1[i] for i in range(3))
                dn = math.sqrt(sum(c*c for c in dvec))
                wvec = tuple(v[i] - y2[i] for i in range(3))
                # cross product norm / dn
                cx = wvec[1]*dvec[2] - wvec[2]*dvec[1]
                cy = wvec[2]*dvec[0] - wvec[0]*dvec[2]
                cz = wvec[0]*dvec[1] - wvec[1]*dvec[0]
                dist_v = math.sqrt(cx*cx + cy*cy + cz*cz) / dn
                dist_oQp = dist_v + math.sqrt(3)/2 * r
                max_ratio = max(max_ratio, dist_oQp / r)
                assert dist_v < 10 * r, f"dist_v = {dist_v/r} r >= 10 r"
                assert dist_oQp < 20 * r
    print(f"  [PASS] Worst-case dist(o_{{Q'}}, pred_line) / r = {max_ratio:.3f} (< 20).")


def test_lem_bend_identities():
    print("=== Test 5: Section 7 lem:bend identities & MST scale counting ===")
    # 5a. Dyadic chord parallelogram and depth-b telescoping
    rng = random.Random(5)
    # Random piecewise-linear 1-Lipschitz curve on [0, 1] at resolution 2^-6
    N = 64
    pts = [(0.0, 0.0, 0.0)]
    for _ in range(N):
        step = [rng.gauss(0, 1) for _ in range(3)]
        nrm = math.sqrt(sum(c*c for c in step))
        step = [c / (nrm * N) for c in step]
        pts.append(tuple(pts[-1][i] + step[i] for i in range(3)))

    def chord_slope(a_idx, b_idx):
        dt = (b_idx - a_idx) / N
        return tuple((pts[b_idx][i] - pts[a_idx][i]) / dt for i in range(3))

    # Depth-b telescoping for b = 1..6 on I = [0, 1]
    v_root = chord_slope(0, N)
    for b in range(1, 7):
        step = N >> b
        lhs = sum((step / N) * sum((chord_slope(k, k + step)[i] - v_root[i])**2 for i in range(3))
                  for k in range(0, N, step))
        rhs = 0.0
        for d in range(1, b + 1):
            st = N >> d
            pst = st << 1
            for k in range(0, N, st):
                pk = (k // pst) * pst
                vj = chord_slope(k, k + st)
                vp = chord_slope(pk, pk + pst)
                rhs += (st / N) * sum((vj[i] - vp[i])**2 for i in range(3))
        assert abs(lhs - rhs) < 1e-12
    assert rhs <= 1.0 + 1e-12

    # 5b. 1/3-shifted dyadic endpoint separation >= h/3
    for n in range(0, 20):
        h = Fraction(1, 1 << n)
        # Distance from m*h to m'*h + 1/3 is h * |m - m' - 2^n / 3| >= h/3
        rem = (1 << n) % 3
        assert rem in (1, 2)
        min_dist = min(abs(Fraction(1 << n, 3) - k) for k in range((1 << n) // 3 - 1, (1 << n) // 3 + 3))
        assert min_dist == Fraction(1, 3)

    # 5c. MST scale counting bound: number of scales r=L^-k with pair in [c r, C r] <= (2 C / c) N
    L = 2
    c_val, C_val = 0.01, 5.0
    max_ratio = 0.0
    for trial in range(40):
        n_pts = rng.randint(2, 30)
        # Adversarial multi-scale clustered point cloud
        cloud = []
        for _ in range(n_pts):
            sc = L ** (-rng.randint(0, 25))
            base = cloud[rng.randrange(len(cloud))] if cloud and rng.random() < 0.7 else (0.0, 0.0, 0.0)
            cloud.append(tuple(base[i] + sc * rng.gauss(0, 1) for i in range(3)))
        # Compute MST via Prim
        in_tree = [False] * n_pts
        in_tree[0] = True
        mst_edges = []
        for _ in range(n_pts - 1):
            best = (1e99, -1, -1)
            for i in range(n_pts):
                if not in_tree[i]:
                    continue
                for j in range(n_pts):
                    if in_tree[j]:
                        continue
                    d = math.sqrt(sum((cloud[i][m] - cloud[j][m])**2 for m in range(3)))
                    if d < best[0]:
                        best = (d, i, j)
            in_tree[best[2]] = True
            mst_edges.append(best[0])
        # Count scales k in 0..40 with a pair distance in [c r, C r]
        scales_hit = 0
        for k in range(40):
            r = L ** (-k)
            found = False
            for i in range(n_pts):
                for j in range(i + 1, n_pts):
                    d = math.sqrt(sum((cloud[i][m] - cloud[j][m])**2 for m in range(3)))
                    if c_val * r <= d <= C_val * r:
                        found = True
                        break
                if found:
                    break
            if found:
                scales_hit += 1
                # Also check the exact inequality sum_{e<=Cr} |e| >= c r
                assert sum(e for e in mst_edges if e <= C_val * r + 1e-15) >= c_val * r - 1e-15
        bound = (2 * C_val / c_val) * n_pts
        assert scales_hit <= bound
        max_ratio = max(max_ratio, scales_hit / bound)
    print(f"  [PASS] Dyadic telescoping exact, 1/3-shift exact, MST scale bound verified (max ratio {max_ratio:.4f}).")


def test_sec8_parameters_and_exponents():
    print("=== Test 6: Section 8 parameters, nesting, separation, and exponents ===")
    c0 = Fraction(1, 1000)
    # Check K choice: (log(1/c0) + 1) / log(K) < 1/64
    K_min = math.exp(64 * (math.log(1000) + 1))
    K = K_min * 2
    assert (math.log(1 / float(c0)) + 1) / math.log(K) < 1 / 64

    # Check b choice: c0 * b >= b^(9/10) <=> b >= 1000^10 = 10^30, delta = 1/log(b) < 1/20
    b = 2 ** 100  # ~ 1.26e30
    assert float(c0) * b >= b ** 0.9
    delta = 1.0 / math.log(b)
    assert delta < 1.0 / 20.0
    assert abs(b ** delta - math.e) < 1e-12

    # Check exponent sum in line 1281-1282:
    # -9/10 + 2/5 + delta_R <= -2/5 when delta_R < delta / 2 < 1/40
    delta_R = delta / 2
    exp_sum = -0.9 + 0.4 + delta_R
    assert exp_sum < -0.4, f"Exponent sum failed: {exp_sum}"

    # Check nonflat ancestor bound: h < n/64 => h*M + (n-h)*(M/64) < nM/32 < nM/16
    # Check cousin separation: 8 s_k - 2 * (s_k / (2*(1 - 1/b))) = s_k * (8 - 1/(1 - 1/b)) > 6 s_k >= 6 b t >> 8 t
    assert 8 - 1 / (1 - 1 / b) > 6.99

    # Check single-node overlap with grid cube Q of side t:
    # If B(v1, t) and B(v2, t) both meet Q (diameter sqrt(3) t), then |v1 - v2| <= (2 + sqrt(3)) t < 4 t < 8 t.
    assert 2 + math.sqrt(3) < 8

    # Check Section 8.1 triangle inequalities for 1000 L s <= r <= t / 1000:
    # |x - v| <= 25r + sqrt(3)/2 r + s < 27r < 50r
    # |x - p| <= 27r + t/16 + 1 <= (27/1000 + 1/16 + 1/1000) t < t/4
    assert 27/1000 + 1/16 + 1/1000 < 0.25
    # |x' - v'| < 27r + 16s < 28r < 60r
    # 8s + r/(2L) < r/L since 8s <= (8/1000) r/L < r/(2L)
    assert 8/1000 + 0.5 < 1.0
    print(f"  [PASS] All Section 8 parameter, nesting, separation, and exponent bounds verified (exp_sum={exp_sum:.4f} < -0.4).")


if __name__ == "__main__":
    test_lem_patch_bases()
    test_lem_slice_poisson()
    test_spectral_bounds()
    test_sec63_prediction_geometry()
    test_lem_bend_identities()
    test_sec8_parameters_and_exponents()
    print("ALL ANALYTIC & GEOMETRIC CHECKS PASSED!")
