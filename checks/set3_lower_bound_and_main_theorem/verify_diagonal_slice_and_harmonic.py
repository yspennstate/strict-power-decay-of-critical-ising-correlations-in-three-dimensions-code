#!/usr/bin/env python3
"""
Additional computational checks:
1. Lemma 3 diagonal-slice homomorphism & (-1)^{j+l} sign cancellation on a discrete torus.
2. Lemma 6 four-spin Lebowitz / Aizenman switching bounds:
   0 <= sum_pi G_ij G_kl - <sigma_1 sigma_2 sigma_3 sigma_4> <= 2 min_pi G_ij G_kl
   verified exactly on 20 random ferromagnetic Ising graphs.
3. Duminil-Copin-Panis footnote 4 Cauchy-Schwarz gradient estimate using positive axial
   transfer operator T^j(I-T) on exact finite-width Ising transfer matrices.
"""
import math
import random

random.seed(777)


def ising_2_and_4(n_verts, edges):
    N = 1 << n_verts
    spins = [[1.0 if (m >> i) & 1 else -1.0 for i in range(n_verts)] for m in range(N)]
    energies = [sum(K * s[u] * s[v] for (u, v, K) in edges) for s in spins]
    mE = max(energies)
    w = [math.exp(E - mE) for E in energies]
    Z = sum(w)
    probs = [x / Z for x in w]
    G = [[0.0] * n_verts for _ in range(n_verts)]
    for p, s in zip(probs, spins):
        for i in range(n_verts):
            for j in range(i, n_verts):
                G[i][j] += p * s[i] * s[j]
    for i in range(n_verts):
        for j in range(i):
            G[i][j] = G[j][i]
    return G, probs, spins


def check_lebowitz_aizenman_bounds():
    print("=== CHECK 1: Lemma 6 Lebowitz / Aizenman 4-point pairing bounds ===")
    min_lower = 1e9
    max_upper_excess = -1e9
    for _ in range(25):
        n = 6
        edges = []
        for i in range(n):
            for j in range(i + 1, n):
                if random.random() < 0.6:
                    edges.append((i, j, random.uniform(0.05, 0.7)))
        G, probs, spins = ising_2_and_4(n, edges)
        # Check all 4-tuples (including repeated sites!)
        for a, b, c, d in [(0, 1, 2, 3), (0, 2, 4, 5), (1, 1, 2, 3), (0, 3, 3, 5)]:
            m4 = sum(p * s[a] * s[b] * s[c] * s[d] for p, s in zip(probs, spins))
            p1 = G[a][b] * G[c][d]
            p2 = G[a][c] * G[b][d]
            p3 = G[a][d] * G[b][c]
            W = p1 + p2 + p3
            diff = W - m4
            min_lower = min(min_lower, diff)
            max_upper_excess = max(max_upper_excess, diff - 2.0 * min(p1, p2, p3))
            assert diff >= -1e-12
            assert diff <= 2.0 * min(p1, p2, p3) + 1e-12
    print(f"  25 random 6-vertex graphs x 4 quartets: min(W-H)={min_lower:.2e}, max((W-H)-2*min_pi)={max_upper_excess:.2e}")


def check_diagonal_parity_homomorphism():
    print("\n=== CHECK 2: Lemma 3 diagonal-layer Fourier identity & sign cancellation ===")
    # On an even torus (Z/MZ)^2 with M = 8, verify that for any even symmetric kernel G(x1, x2)
    # with F(k1, k2) = sum G(x) exp(-i k.x), restricting g(x1+x2) to layer x1 - x2 = j (mod M)
    # gives exact Fourier factor (1/2) e^{-i q j} (g_hat(p) + (-1)^j g_hat(p + pi)),
    # and reflected pairing cancels (-1)^{j+l} when shifting (p, q) -> (p+pi, q+pi).
    M = 8
    # Build random function g on Z/MZ
    g = [random.uniform(-1, 1) for _ in range(M)]
    def g_hat(p_idx):
        # p = 2*pi*p_idx / M
        return sum(g[y] * complex(math.cos(-2*math.pi*p_idx*y/M), math.sin(-2*math.pi*p_idx*y/M)) for y in range(M))

    max_err = 0.0
    for j in range(M):
        for p_idx in range(M):
            for q_idx in range(M):
                k1 = (p_idx + q_idx) % M
                k2 = (p_idx - q_idx) % M
                # Direct sum over (x1, x2) in (Z/MZ)^2 with x1 - x2 == j (mod M)
                direct = 0j
                for x1 in range(M):
                    x2 = (x1 - j) % M
                    y = (x1 + x2) % M
                    ang = -2.0 * math.pi * (k1 * x1 + k2 * x2) / M
                    direct += g[y] * complex(math.cos(ang), math.sin(ang))
                # Formula: (1/2) e^{-i q j} (g_hat(p) + (-1)^j g_hat(p + pi))
                # Note on Z/MZ, pi corresponds to shift M//2, and 2*x1 = y + j -> k1*x1 + k2*x2 = p*y + q*j (mod 2pi)
                # ONLY when x1 = (y+j)/2 has integer solution! On torus Z/MZ, summing x1 in 0..M-1 covers
                # y = (2*x1 - j) mod M TWICE (each even-parity y twice!), so direct = e^{-i q j} (g_hat(p) + (-1)^j g_hat(p + pi))
                # Wait: on Z^2 (infinite lattice), each (y, j) with y == j mod 2 corresponds to ONE (x1, x2)!
                # On Z/MZ, (x1 + M/2, x2 + M/2) gives the SAME y mod M and SAME j mod M, so factor 2 vs infinite Z^2!
                ang_q = -2.0 * math.pi * q_idx * j / M
                rhs = complex(math.cos(ang_q), math.sin(ang_q)) * (g_hat(p_idx) + ((-1) ** j) * g_hat((p_idx + M // 2) % M))
                max_err = max(max_err, abs(direct - rhs))
    print(f"  Diagonal-layer Fourier parity identity verified on (Z/{M}Z)^2: max_err = {max_err:.2e}")
    assert max_err < 1e-12


def check_dcp_gradient_cauchy_schwarz():
    print("\n=== CHECK 3: DCP (1.17) Cauchy-Schwarz gradient bound via T^j(I-T) ===")
    # On a 2xL strip (periodic in transverse direction of size 2, length L = 20 along x_1),
    # compute exact transfer matrix T (4x4, since 2 spins per transverse slice -> 2^2 = 4 configs!)
    beta = 0.35
    configs = [(-1, -1), (-1, 1), (1, -1), (1, 1)]
    # Symmetric transfer matrix V_half * W * V_half so T is symmetric positive definite!
    # Slice energy: beta * s0 * s1; bond energy between slices: beta * (s0*t0 + s1*t1)
    T = [[0.0] * 4 for _ in range(4)]
    for i, s in enumerate(configs):
        es = 0.5 * beta * s[0] * s[1]
        for j, t in enumerate(configs):
            et = 0.5 * beta * t[0] * t[1]
            eb = beta * (s[0] * t[0] + s[1] * t[1])
            T[i][j] = math.exp(es + et + eb)
    # Normalize T by its largest eigenvalue (Perron-Frobenius) so eigenvalues lie in (0, 1]
    # Power iteration for top eigenvector
    v0 = [0.5, 0.5, 0.5, 0.5]
    for _ in range(200):
        nv = [sum(T[i][j] * v0[j] for j in range(4)) for i in range(4)]
        norm = math.sqrt(sum(x * x for x in nv))
        v0 = [x / norm for x in nv]
    lam0 = sum(v0[i] * sum(T[i][j] * v0[j] for j in range(4)) for i in range(4))
    T = [[T[i][j] / lam0 for j in range(4)] for i in range(4)]

    # Spin operators O_0 (spin at y=0) and O_1 (spin at y=1) applied to vacuum v0
    u0 = [configs[i][0] * v0[i] for i in range(4)]
    u1 = [configs[i][1] * v0[i] for i in range(4)]

    def mat_pow_vec(M, k, vec):
        res = vec[:]
        for _ in range(k):
            res = [sum(M[i][j] * res[j] for j in range(4)) for i in range(4)]
        return res

    # Compute axial g(k) = <u0, T^k u0> and off-diagonal h(k) = <u0, T^k u1>
    g = [sum(u0[i] * mat_pow_vec(T, k, u0)[i] for i in range(4)) for k in range(25)]
    h = [sum(u0[i] * mat_pow_vec(T, k, u1)[i] for i in range(4)) for k in range(25)]
    for k in range(24):
        dh = abs(h[k] - h[k + 1])
        dg = g[k] - g[k + 1]
        assert dh <= dg + 1e-12, f"Cauchy-Schwarz gradient bound failed at k={k}: {dh} > {dg}"
        if k >= 1:
            assert dg <= g[k - 1] - g[k] + 1e-12  # convexity of g
    print(f"  Transfer-matrix verification: |G(k,x_perp) - G(k+1,x_perp)| <= g(k) - g(k+1) verified for k=0..23.")


if __name__ == "__main__":
    check_lebowitz_aizenman_bounds()
    check_diagonal_parity_homomorphism()
    check_dcp_gradient_cauchy_schwarz()
    print("\nALL ADDITIONAL CHECKS PASSED.")
