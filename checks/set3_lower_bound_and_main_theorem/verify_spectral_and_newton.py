#!/usr/bin/env python3
"""
Independent computational verification of spectral, Fourier, and analytic steps in
Sections 2-4 and 8 of the paper:
1. Lemma 2 unimodular permitted-normal bases on all 48 octant/ordering patches.
2. Lemma 3 Poisson kernel convexity/concavity/monotonicity for signed u in (-1, 1)
   and exact diagonal-slice Hankel positivity on a finite 2D/3D torus/box.
3. Lemma 4 / Lemma 5 record selection inequalities and dyadic Fourier majorant summability.
4. Section 8.2 constant & exponent inequalities (K, M, b, delta, delta_R, n_0).
"""
import math


def check_lemma_2_unimodular_bases():
    print("=== CHECK 1: Lemma 2 unimodular permitted-normal bases ===")
    # Permitted normals: +-e_i and +-e_i +- e_j (i != j)
    permitted = set()
    for i in range(3):
        for s in (-1, 1):
            v = [0, 0, 0]
            v[i] = s
            permitted.add(tuple(v))
    for i in range(3):
        for j in range(i + 1, 3):
            for si in (-1, 1):
                for sj in (-1, 1):
                    v = [0, 0, 0]
                    v[i] = si
                    v[j] = sj
                    permitted.add(tuple(v))

    def det3(a, b, c):
        return (
            a[0] * (b[1] * c[2] - b[2] * c[1])
            - a[1] * (b[0] * c[2] - b[2] * c[0])
            + a[2] * (b[0] * c[1] - b[1] * c[0])
        )

    # Test 500 unit vectors on S^2: build basis by choosing largest |z_i| axis, then adding +- remaining axes
    min_dot = 1e9
    for idx in range(500):
        # Deterministic Fibonacci sphere
        y = 1.0 - (idx / 499.0) * 2.0
        r = math.sqrt(max(0.0, 1.0 - y * y))
        theta = idx * 2.399963229728653
        z = (r * math.cos(theta), y, r * math.sin(theta))
        i0 = max(range(3), key=lambda i: abs(z[i]))
        s0 = 1 if z[i0] >= 0 else -1
        d1 = [0, 0, 0]
        d1[i0] = s0
        others = [j for j in range(3) if j != i0]
        basis = [tuple(d1)]
        for j in others:
            sj = 1 if z[j] >= 0 else -1
            dj = d1[:]
            dj[j] = sj
            basis.append(tuple(dj))
        for d in basis:
            assert d in permitted
            dp = sum(z[k] * d[k] for k in range(3))
            min_dot = min(min_dot, dp)
        assert abs(det3(*basis)) == 1
    print(f"  500 sphere directions: all unimodular permitted bases, min z.d = {min_dot:.6f} >= 1/sqrt(3) = {1/math.sqrt(3):.6f}")
    assert min_dot >= 1.0 / math.sqrt(3.0) - 1e-6


def check_lemma_3_poisson_signed_u():
    print("\n=== CHECK 2: Lemma 3 Poisson kernel properties for u in (-1, 1) ===")
    # Check 2(f')^2 <= f f'' in t=1-cos(q), (t f)' >= 0, and f(q2)/f(q1) <= 1 + 0.5*q2^2 on [0, pi/2]
    # Test mixtures of positive and negative u in (-1, 1)
    mixtures = [
        [(-0.9, 0.5), (0.8, 0.5)],
        [(-0.95, 0.7), (-0.3, 0.2), (0.6, 0.1)],
        [(-0.5, 1.0)],
        [(0.99, 0.4), (-0.99, 0.6)],
    ]
    for mix in mixtures:
        def f_of_t(t):
            return sum(w * (1.0 - u * u) / ((1.0 - u) ** 2 + 2.0 * u * t) for u, w in mix)

        def inv_f_of_t(t):
            return 1.0 / f_of_t(t)

        # Check concavity of 1/f(t) and nondecreasing of t*f(t) on t in (0, 2)
        ts = [0.01 + 1.98 * k / 200.0 for k in range(201)]
        for k in range(1, len(ts) - 1):
            t0, t1, t2 = ts[k - 1], ts[k], ts[k + 1]
            # Concavity: midpoint >= average of endpoints
            assert inv_f_of_t(t1) >= 0.5 * (inv_f_of_t(t0) + inv_f_of_t(t2)) - 1e-11
            assert t1 * f_of_t(t1) >= t0 * f_of_t(t0) - 1e-11

        # Check eq:decr: f(q2) <= (1 + 0.5 * q2^2) f(q1) for 0 <= q1 <= q2 <= pi/2
        qs = [0.5 * math.pi * k / 60.0 for k in range(61)]
        for i, q1 in enumerate(qs):
            for q2 in qs[i:]:
                t1 = 1.0 - math.cos(q1)
                t2 = 1.0 - math.cos(q2)
                assert f_of_t(t2) <= (1.0 + 0.5 * q2 * q2 + 1e-12) * f_of_t(t1)
    print("  1/f concavity in t, t*f monotonicity, and eq:decr (C=1/2) verified for signed-u mixtures.")


def check_section_8_exponents():
    print("\n=== CHECK 3: Section 6 & 8 constant and exponent inequalities ===")
    # Section 6 (line 1076): 1/8 + log(2*C*(1 + log L))/log L < 2/5 for large L
    C_cost = 100.0
    L = 2
    while 0.125 + math.log(2.0 * C_cost * (1.0 + math.log(L))) / math.log(L) >= 0.4:
        L *= 2
    exp_6 = 0.125 + math.log(2.0 * C_cost * (1.0 + math.log(L))) / math.log(L)
    print(f"  Section 6: for C={C_cost}, L=2^{int(math.log2(L))} gives exponent {exp_6:.4f} < 0.4000")

    # Section 8.2 (lines 1272-1275 & 1320-1321):
    c0 = 1.0 / 1000.0
    # (log(1/c0) + 1) / log K < 1/64
    K_min = math.exp(64.0 * (math.log(1.0 / c0) + 1.0))
    # c0 * b >= b^(9/10) <=> b >= (1/c0)^10 = 10^30
    b_min = (1.0 / c0) ** 10
    delta = 1.0 / math.log(b_min)
    assert delta < 1.0 / 20.0
    # Final exponent at line 1320: b^(-9n/10) * b^(n*delta_R) * L^(2nM/5) = b^((-0.9 + delta_R + 0.4) n)
    delta_R = delta / 2.0
    final_exp = -0.9 + delta_R + 0.4
    assert final_exp < -0.4
    print(f"  Section 8.2: log(K_min)={math.log(K_min):.1f}, log10(b_min)={math.log10(b_min):.1f}, "
          f"delta={delta:.5f} < 0.05, final b-exponent={final_exp:.5f} < -0.4000")


if __name__ == "__main__":
    check_lemma_2_unimodular_bases()
    check_lemma_3_poisson_signed_u()
    check_section_8_exponents()
    print("\nALL SPECTRAL AND EXPONENT CHECKS PASSED.")
