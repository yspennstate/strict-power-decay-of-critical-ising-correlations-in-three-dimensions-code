#!/usr/bin/env python3
"""
Independent pure-Python brute-force verification of Lemma 15 (lem:cut),
the envelope/derivative identity dP/dK_{uv} = U_4(u,v,W,W) <= 0,
and Ding-Song-Sun Cor. 1.3 on finite ferromagnetic Ising graphs
(including signed external fields W = f + h - b*).
"""
import math
import random


def solve_linear(A, b):
    """Gaussian elimination with partial pivoting for small dense systems."""
    m = len(b)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for col in range(m):
        piv = max(range(col, m), key=lambda r: abs(M[r][col]))
        assert abs(M[piv][col]) > 1e-14, "Singular matrix"
        M[col], M[piv] = M[piv], M[col]
        diag = M[col][col]
        for r in range(col + 1, m):
            fac = M[r][col] / diag
            if fac != 0.0:
                for c in range(col, m + 1):
                    M[r][c] -= fac * M[col][c]
    x = [0.0] * m
    for r in range(m - 1, -1, -1):
        s = M[r][m] - sum(M[r][c] * x[c] for c in range(r + 1, m))
        x[r] = s / M[r][r]
    return x


def matvec(G, v):
    return [sum(G[i][j] * v[j] for j in range(len(v))) for i in range(len(G))]


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def quad(G, a, b):
    return dot(a, matvec(G, b))


def exact_ising_moments(n, edges, h_field=None):
    """Exact brute-force enumeration of all 2^n Ising spin states in {-1, +1}^n."""
    if h_field is None:
        h_field = [0.0] * n
    N_states = 1 << n
    energies = [0.0] * N_states
    max_e = -1e300
    for mask in range(N_states):
        # spin_i = +1 if bit i is 1 else -1
        e = 0.0
        for i in range(n):
            if h_field[i] != 0.0:
                e += h_field[i] if ((mask >> i) & 1) else -h_field[i]
        for u, v, K in edges:
            same = (((mask >> u) ^ (mask >> v)) & 1) == 0
            e += K if same else -K
        energies[mask] = e
        if e > max_e:
            max_e = e

    weights = [math.exp(e - max_e) for e in energies]
    Z = sum(weights)
    probs = [w / Z for w in weights]

    mean = [0.0] * n
    raw2 = [[0.0] * n for _ in range(n)]
    for mask, p in enumerate(probs):
        spins = [1.0 if ((mask >> i) & 1) else -1.0 for i in range(n)]
        for i in range(n):
            si = spins[i]
            mean[i] += p * si
            raw2[i][i] += p
            for j in range(i + 1, n):
                val = p * si * spins[j]
                raw2[i][j] += val
                raw2[j][i] += val

    cov = [[raw2[i][j] - mean[i] * mean[j] for j in range(n)] for i in range(n)]
    return probs, mean, raw2, cov


def exact_U4_uvWW(n, probs, G, u, v, W):
    """Exact U_4(sigma_u, sigma_v, sigma(W), sigma(W)) at zero external field."""
    E_uvXX = 0.0
    for mask, p in enumerate(probs):
        su = 1.0 if ((mask >> u) & 1) else -1.0
        sv = 1.0 if ((mask >> v) & 1) else -1.0
        X = 0.0
        for i in range(n):
            wi = W[i]
            if wi != 0.0:
                X += wi if ((mask >> i) & 1) else -wi
        E_uvXX += p * su * sv * X * X
    E_uv = G[u][v]
    GW = matvec(G, W)
    E_XX = dot(W, GW)
    E_uX = GW[u]
    E_vX = GW[v]
    return E_uvXX - E_uv * E_XX - 2.0 * E_uX * E_vX


def solve_P(G, D, fh):
    """Compute P = min_{supp b subset D} G(fh-b, fh-b) and optimal b, W."""
    G_DD = [[G[i][j] for j in D] for i in D]
    Gfh = matvec(G, fh)
    rhs = [Gfh[i] for i in D]
    b_D = solve_linear(G_DD, rhs)
    b = [0.0] * len(fh)
    for idx, val in zip(D, b_D):
        b[idx] = val
    W = [a - c for a, c in zip(fh, b)]
    P = quad(G, W, W)
    proj_energy = dot(rhs, b_D)
    return P, b, W, proj_energy


def cholesky_is_pd(A):
    """Verify A is strictly positive definite via Cholesky; return min diag pivot."""
    m = len(A)
    L = [[0.0] * m for _ in range(m)]
    min_piv = 1e300
    for i in range(m):
        for j in range(i + 1):
            s = sum(L[i][k] * L[j][k] for k in range(j))
            if i == j:
                val = A[i][i] - s
                if val <= 0.0:
                    return False, val
                L[i][i] = math.sqrt(val)
                min_piv = min(min_piv, val)
            else:
                L[i][j] = (A[i][j] - s) / L[j][j]
    return True, min_piv


def test_single_graph(n, edges, D, f, h, label=""):
    probs, mean, G, cov = exact_ising_moments(n, edges)
    assert max(abs(x) for x in mean) < 1e-13, "Zero-field mean must vanish"

    G_DD = [[G[i][j] for j in D] for i in D]
    ok_pd, min_piv = cholesky_is_pd(G_DD)
    assert ok_pd, f"[{label}] G_DD not PD: {min_piv}"

    fh = [a + b for a, b in zip(f, h)]
    P_full, b_opt, W_opt, proj_energy = solve_P(G, D, fh)

    # Normal equation G(W, u) = 0 for u in D
    GW = matvec(G, W_opt)
    assert max(abs(GW[u]) for u in D) < 1e-12, f"[{label}] Normal eq failed"

    # Pythagorean identity
    G_fh = quad(G, fh, fh)
    assert abs((G_fh - P_full) - proj_energy) < 1e-12

    # Lemma 15: 2 G(f, h) <= proj_energy
    G_cross = quad(G, f, h)
    gap_lem15 = proj_energy - 2.0 * G_cross
    assert gap_lem15 >= -1e-12, f"[{label}] Lemma 15 VIOLATED: gap={gap_lem15}"

    # Cut graph
    D_set = set(D)
    cut_edges = [(u, v, K) for (u, v, K) in edges if (u not in D_set and v not in D_set)]
    _, _, G_cut, _ = exact_ising_moments(n, cut_edges)
    assert abs(quad(G_cut, f, h)) < 1e-13, f"[{label}] f and h not disconnected in cut graph"
    P_cut, _, _, _ = solve_P(G_cut, D, fh)
    assert P_full <= P_cut + 1e-12, f"[{label}] P did not decrease"
    assert P_cut <= quad(G_cut, f, f) + quad(G_cut, h, h) + 1e-12
    assert quad(G_cut, f, f) + quad(G_cut, h, h) <= quad(G, f, f) + quad(G, h, h) + 1e-12

    # Check dP/dK_{uv} == U_4(u,v,W,W) <= 0 and DSS Cor. 1.3 for signed field t*W
    incident = [(idx, u, v, K) for idx, (u, v, K) in enumerate(edges) if (u in D_set or v in D_set)]
    max_U4 = -1e300
    max_deriv_err = 0.0
    max_dss_diff = -1e300
    signed_W = (min(W_opt) < -1e-9 and max(W_opt) > 1e-9)

    for idx, u, v, K in incident[:4]:
        U4 = exact_U4_uvWW(n, probs, G, u, v, W_opt)
        max_U4 = max(max_U4, U4)
        assert U4 <= 1e-12, f"[{label}] U4 > 0: {U4}"

        # Finite-difference check of dP/dK_{uv}
        eps = 1e-5
        ep = list(edges); ep[idx] = (u, v, K + eps)
        em = list(edges); em[idx] = (u, v, max(0.0, K - eps))
        step = ep[idx][2] - em[idx][2]
        _, _, Gp, _ = exact_ising_moments(n, ep)
        _, _, Gm, _ = exact_ising_moments(n, em)
        Pp, _, _, _ = solve_P(Gp, D, fh)
        Pm, _, _, _ = solve_P(Gm, D, fh)
        dP_num = (Pp - Pm) / step
        max_deriv_err = max(max_deriv_err, abs(dP_num - U4))
        assert abs(dP_num - U4) < 1e-5, f"[{label}] dP/dK mismatch: {dP_num} vs {U4}"

        # DSS Cor. 1.3 along signed field t * W_opt
        phi0 = G[u][v]
        for t in [-1.5, -0.4, 0.4, 1.5]:
            h_t = [t * w for w in W_opt]
            _, _, _, cov_t = exact_ising_moments(n, edges, h_field=h_t)
            diff = cov_t[u][v] - phi0
            max_dss_diff = max(max_dss_diff, diff)
            assert diff <= 1e-12, f"[{label}] DSS Cor. 1.3 violated at t={t}: diff={diff}"
            h_mt = [-t * w for w in W_opt]
            _, _, _, cov_mt = exact_ising_moments(n, edges, h_field=h_mt)
            assert abs(cov_t[u][v] - cov_mt[u][v]) < 1e-12

        dt = 1e-3
        _, _, _, cov_dt = exact_ising_moments(n, edges, h_field=[dt * w for w in W_opt])
        phi_dd = 2.0 * (cov_dt[u][v] - phi0) / (dt * dt)
        assert abs(phi_dd - U4) < 1e-4, f"[{label}] phi''(0) mismatch: {phi_dd} vs {U4}"

    return gap_lem15, max_U4, max_deriv_err, max_dss_diff, signed_W


def main():
    rng = random.Random(20261214)

    print("=== Test 1: 3x3 grid (n=9) with middle column D={1,4,7} ===")
    n = 9
    grid_edges = []
    for r in range(3):
        for c in range(3):
            u = 3 * r + c
            if c + 1 < 3:
                grid_edges.append((u, u + 1, 0.45))
            if r + 1 < 3:
                grid_edges.append((u, u + 3, 0.45))
    D = [1, 4, 7]
    f = [0.2, 0.0, 0.0, 0.5, 0.0, 0.0, 0.3, 0.0, 0.0]
    h = [0.0, 0.0, 0.4, 0.0, 0.0, 0.1, 0.0, 0.0, 0.5]
    res = test_single_graph(n, grid_edges, D, f, h, "3x3-grid")
    print(f"  PASS: gap={res[0]:.6e}, max_U4={res[1]:.6e}, deriv_err={res[2]:.2e}, max_dss={res[3]:.2e}, signed_W={res[4]}")

    print("=== Test 2: 2x2x3 3D prism (n=12) at 3D critical-like beta=0.22165 ===")
    n = 12
    prism_edges = []
    def idx3(x, y, z): return 4 * z + 2 * y + x
    for z in range(3):
        for y in range(2):
            for x in range(2):
                u = idx3(x, y, z)
                if x + 1 < 2: prism_edges.append((u, idx3(x + 1, y, z), 0.22165))
                if y + 1 < 2: prism_edges.append((u, idx3(x, y + 1, z), 0.22165))
                if z + 1 < 3: prism_edges.append((u, idx3(x, y, z + 1), 0.22165))
    D = [4, 5, 6, 7]
    f = [0.25, 0.25, 0.25, 0.25] + [0.0] * 8
    h = [0.0] * 8 + [0.1, 0.2, 0.3, 0.4]
    res = test_single_graph(n, prism_edges, D, f, h, "2x2x3-prism")
    print(f"  PASS: gap={res[0]:.6e}, max_U4={res[1]:.6e}, deriv_err={res[2]:.2e}, max_dss={res[3]:.2e}, signed_W={res[4]}")

    print("=== Test 3: 40 random separated ferromagnetic graphs (high/crit/low temp) ===")
    min_gap = 1e300
    worst_U4 = -1e300
    worst_derr = 0.0
    n_signed = 0
    for trial in range(40):
        n = rng.randint(5, 9)
        nD = rng.randint(1, max(1, n - 3))
        nA = rng.randint(1, n - nD - 1)
        A = list(range(0, nA))
        D = list(range(nA, nA + nD))
        B = list(range(nA + nD, n))
        scale = rng.choice([0.05, 0.25, 0.8, 2.0])
        edges = []
        for u in range(n):
            for v in range(u + 1, n):
                if (u in A and v in B) or (u in B and v in A):
                    continue
                if rng.random() < 0.65:
                    edges.append((u, v, rng.uniform(0.05, 1.0) * scale))
        if not any((u in D or v in D) for u, v, _ in edges):
            edges.append((A[0], D[0], 0.3 * scale))
            edges.append((D[0], B[0], 0.3 * scale))
        f = [0.0] * n
        for u in A: f[u] = rng.uniform(0.1, 1.0)
        sf = sum(f); f = [x / sf for x in f]
        h = [0.0] * n
        for u in B: h[u] = rng.uniform(0.1, 1.0)
        sh = sum(h); h = [x / sh for x in h]
        gap, mU4, derr, mdss, sW = test_single_graph(n, edges, D, f, h, f"rand-{trial}")
        min_gap = min(min_gap, gap)
        worst_U4 = max(worst_U4, mU4)
        worst_derr = max(worst_derr, derr)
        if sW:
            n_signed += 1
    print(f"  PASS 40/40: min_gap={min_gap:.6e}, max_U4={worst_U4:.6e}, max_deriv_err={worst_derr:.2e}, signed_W={n_signed}/40")

    print("=== Test 4: Degenerate case where supp(f) is singleton inside D ===")
    n = 6
    edges = [(0, 1, 0.5), (1, 2, 0.4), (2, 3, 0.6), (1, 4, 0.3), (4, 5, 0.7), (0, 2, 0.2)]
    D = [0, 1]
    f = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    h = [0.0, 0.0, 0.6, 0.4, 0.0, 0.0]
    res = test_single_graph(n, edges, D, f, h, "deg-supp-in-D")
    print(f"  PASS degenerate: gap={res[0]:.6e}, max_U4={res[1]:.6e}, deriv_err={res[2]:.2e}")

    print("=== Test 5: Checkerboard spectral floor G >= 0.5 * sech^2(6*beta) * I ===")
    for beta in [0.1, 0.22165, 0.5]:
        e_grid = [(u, v, beta) for (u, v, _) in grid_edges]
        _, _, Gg, _ = exact_ising_moments(9, e_grid)
        floor_4 = 0.5 / (math.cosh(4 * beta) ** 2)
        floor_6 = 0.5 / (math.cosh(6 * beta) ** 2)
        # Check Gg - floor_4 * I is PD
        shifted = [[Gg[i][j] - (floor_4 if i == j else 0.0) for j in range(9)] for i in range(9)]
        ok_pd, piv = cholesky_is_pd(shifted)
        assert ok_pd, f"Spectral floor failed at beta={beta}"
        print(f"  3x3 grid beta={beta}: G - 0.5*sech^2(4*beta)*I is PD (min chol pivot={piv:.6f}), floor_6={floor_6:.6f}")

    print("ALL LEMMA 15 + DSS COR 1.3 CHECKS PASSED!")


if __name__ == "__main__":
    main()
