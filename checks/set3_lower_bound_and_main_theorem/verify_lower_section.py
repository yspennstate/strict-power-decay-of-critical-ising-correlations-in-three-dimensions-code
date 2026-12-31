#!/usr/bin/env python3
"""
Independent computational verification of Section 10 ("A lower bound at the critical point")
of the paper: Lemma 14 (axial Fourier lower bound), Lemma 15 (exact cut via
Ding-Song-Sun Cor. 1.3), and Theorem 16 (cutoff/Laplacian estimate, weight sums,
and denominator matching with Duminil-Copin-Panis Theorem 1.3).

Uses pure Python standard library only.
"""
import math
import random

random.seed(20261214)


# ---------------------------------------------------------------------------
# Exact linear algebra helpers (pure Python)
# ---------------------------------------------------------------------------
def mat_vec(A, x):
    return [sum(A[i][j] * x[j] for j in range(len(x))) for i in range(len(A))]


def dot(x, y):
    return sum(a * b for a, b in zip(x, y))


def solve_linear(A, b):
    """Gaussian elimination with partial pivoting."""
    n = len(b)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(M[r][col]))
        assert abs(M[piv][col]) > 1e-13, "Singular matrix"
        M[col], M[piv] = M[piv], M[col]
        for r in range(col + 1, n):
            fac = M[r][col] / M[col][col]
            for c in range(col, n + 1):
                M[r][c] -= fac * M[col][c]
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        s = M[r][n] - sum(M[r][c] * x[c] for c in range(r + 1, n))
        x[r] = s / M[r][r]
    return x


def min_eigenvalue_symmetric(A):
    """Verify PSD / smallest eigenvalue via Gershgorin / power / Jacobi."""
    n = len(A)
    B = [row[:] for row in A]
    for _ in range(100 * n * n):
        p, q, mx = 0, 1, 0.0
        for i in range(n):
            for j in range(i + 1, n):
                if abs(B[i][j]) > mx:
                    mx = abs(B[i][j])
                    p, q = i, j
        if mx < 1e-12:
            break
        diff = B[q][q] - B[p][p]
        if abs(diff) < 1e-15:
            t = 1.0
        else:
            phi = diff / (2.0 * B[p][q])
            t = (1.0 if phi >= 0 else -1.0) / (abs(phi) + math.sqrt(phi * phi + 1.0))
        c = 1.0 / math.sqrt(1.0 + t * t)
        s = t * c
        tau = s / (1.0 + c)
        h = t * B[p][q]
        B[p][p] -= h
        B[q][q] += h
        B[p][q] = B[q][p] = 0.0
        for r in range(n):
            if r != p and r != q:
                arp, arq = B[r][p], B[r][q]
                B[r][p] = B[p][r] = arp - s * (arq + tau * arp)
                B[r][q] = B[q][r] = arq + s * (arp - tau * arq)
    return min(B[i][i] for i in range(n))


# ---------------------------------------------------------------------------
# Exact Ising partition function on finite graphs (up to ~12 vertices)
# ---------------------------------------------------------------------------
def ising_moments(n_verts, edges, field=None):
    """
    edges: list of (u, v, K_uv) with K_uv >= 0.
    field: optional list h of length n_verts (real signed field).
    Returns (mean_vec, cov_mat, pair_mat, all_configs_weights).
    """
    if field is None:
        field = [0.0] * n_verts
    N = 1 << n_verts
    spins = [[1.0 if (mask >> i) & 1 else -1.0 for i in range(n_verts)] for mask in range(N)]
    energies = []
    for mask in range(N):
        s = spins[mask]
        E = 0.0
        for u, v, K in edges:
            E += K * s[u] * s[v]
        for i in range(n_verts):
            E += field[i] * s[i]
        energies.append(E)
    mE = max(energies)
    weights = [math.exp(E - mE) for E in energies]
    Z = sum(weights)
    probs = [w / Z for w in weights]

    mean = [0.0] * n_verts
    pair = [[0.0] * n_verts for _ in range(n_verts)]
    for mask in range(N):
        p = probs[mask]
        s = spins[mask]
        for i in range(n_verts):
            mean[i] += p * s[i]
            si = p * s[i]
            for j in range(i, n_verts):
                pair[i][j] += si * s[j]
    for i in range(n_verts):
        for j in range(i):
            pair[i][j] = pair[j][i]
    cov = [[pair[i][j] - mean[i] * mean[j] for j in range(n_verts)] for i in range(n_verts)]
    return mean, cov, pair, probs, spins


def u4_exact(n_verts, edges, u, v, W):
    """Exact U_4(u, v, W, W) at zero field."""
    _, _, G, probs, spins = ising_moments(n_verts, edges)
    e_uvWW = 0.0
    e_WW = 0.0
    for p, s in zip(probs, spins):
        sW = sum(W[i] * s[i] for i in range(n_verts))
        sW2 = sW * sW
        e_WW += p * sW2
        e_uvWW += p * s[u] * s[v] * sW2
    G_uW = sum(G[u][i] * W[i] for i in range(n_verts))
    G_vW = sum(G[v][i] * W[i] for i in range(n_verts))
    return e_uvWW - G[u][v] * e_WW - 2.0 * G_uW * G_vW


def exact_projection_residual(G, D_idx, target):
    """Compute P = min_{supp b subset D} G(target - b, target - b) and optimizer b."""
    k = len(D_idx)
    G_DD = [[G[D_idx[i]][D_idx[j]] for j in range(k)] for i in range(k)]
    G_Dt = [sum(G[D_idx[i]][j] * target[j] for j in range(len(target))) for i in range(k)]
    b_D = solve_linear(G_DD, G_Dt)
    b = [0.0] * len(target)
    for i, idx in enumerate(D_idx):
        b[idx] = b_D[i]
    W = [target[i] - b[i] for i in range(len(target))]
    P = dot(W, mat_vec(G, W))
    proj_energy = dot(b_D, G_Dt)
    return P, b, W, proj_energy


# ---------------------------------------------------------------------------
# CHECK 1: Lemma 15 (Exact cut via Ding-Song-Sun Cor. 1.3)
# ---------------------------------------------------------------------------
def check_lemma_15():
    print("=== CHECK 1: Lemma 15 (Exact cut, envelope derivative, DSS Cor. 1.3) ===")
    # Test across 40 random finite ferromagnetic graphs with a vertex cut D
    # separating two nonempty sets A (left) and B (right).
    max_env_err = 0.0
    max_u4 = -1e9
    max_dss_excess = -1e9
    min_cut_slack = 1e9
    signed_W_count = 0

    for trial in range(40):
        # 9 vertices: A = {0, 1, 2}, D = {3, 4, 5}, B = {6, 7, 8}
        n = 9
        A_set = [0, 1, 2]
        D_set = [3, 4, 5]
        B_set = [6, 7, 8]
        # Build random edges: internal in A, internal in B, A-D, D-B, and D-D (NO A-B edges!)
        edges = []
        # Ensure connectivity inside A, B, and across D
        for grp in (A_set, B_set, D_set):
            for i in range(len(grp)):
                for j in range(i + 1, len(grp)):
                    if random.random() < 0.7:
                        edges.append((grp[i], grp[j], random.uniform(0.1, 0.9)))
        for u in A_set:
            for v in D_set:
                if random.random() < 0.65:
                    edges.append((u, v, random.uniform(0.1, 0.9)))
        for u in D_set:
            for v in B_set:
                if random.random() < 0.65:
                    edges.append((u, v, random.uniform(0.1, 0.9)))

        # Nonnegative f on A, h on B
        f = [random.uniform(0.0, 2.0) if i in A_set else 0.0 for i in range(n)]
        h = [random.uniform(0.0, 2.0) if i in B_set else 0.0 for i in range(n)]
        if sum(f) < 1e-6:
            f[0] = 1.0
        if sum(h) < 1e-6:
            h[6] = 1.0
        fh = [f[i] + h[i] for i in range(n)]

        # Full graph
        _, _, G_full, _, _ = ising_moments(n, edges)
        P_full, b_full, W_full, proj_energy = exact_projection_residual(G_full, D_set, fh)
        G_fh = dot(f, mat_vec(G_full, h))
        slack = proj_energy - 2.0 * G_fh
        min_cut_slack = min(min_cut_slack, slack)
        assert slack >= -1e-11, f"Cut inequality violated: slack={slack}"

        # Check W_full has mixed signs (confirming signed external field is truly exercised!)
        if min(W_full) < -1e-6 and max(W_full) > 1e-6:
            signed_W_count += 1

        # Verify normal equations G(W, u) = 0 for u in D
        GW = mat_vec(G_full, W_full)
        for u in D_set:
            assert abs(GW[u]) < 1e-11, f"Normal equation failed: {GW[u]}"

        # Verify envelope derivative, U_4 <= 0, and DSS Cor 1.3 for a random edge incident to D
        incident_idx = [idx for idx, (u, v, K) in enumerate(edges) if (u in D_set or v in D_set)]
        if incident_idx:
            e_idx = random.choice(incident_idx)
            u, v, K0 = edges[e_idx]
            eps = 1e-5
            edges_p = edges[:]
            edges_p[e_idx] = (u, v, K0 + eps)
            edges_m = edges[:]
            edges_m[e_idx] = (u, v, max(0.0, K0 - eps))
            h_step = edges_p[e_idx][2] - edges_m[e_idx][2]
            _, _, Gp, _, _ = ising_moments(n, edges_p)
            _, _, Gm, _, _ = ising_moments(n, edges_m)
            Pp, _, _, _ = exact_projection_residual(Gp, D_set, fh)
            Pm, _, _, _ = exact_projection_residual(Gm, D_set, fh)
            dP_num = (Pp - Pm) / h_step
            u4_val = u4_exact(n, edges, u, v, W_full)
            err = abs(dP_num - u4_val)
            max_env_err = max(max_env_err, err)
            max_u4 = max(max_u4, u4_val)
            assert err < 1e-6, f"Envelope derivative mismatch: num={dP_num}, u4={u4_val}"
            assert u4_val <= 1e-11, f"U_4 > 0! {u4_val}"

            # Verify DSS Cor 1.3 directly for signed field t * W_full across t in [-2, 2]
            C0 = G_full[u][v]
            for t in (-2.0, -0.5, -0.1, 0.1, 0.5, 2.0):
                field = [t * w for w in W_full]
                _, cov_t, _, _, _ = ising_moments(n, edges, field=field)
                excess = cov_t[u][v] - C0
                max_dss_excess = max(max_dss_excess, excess)
                assert excess <= 1e-12, f"DSS Cor 1.3 violated! excess={excess}"

            # Also verify C''(0) == u4_val by finite difference in t
            dt = 1e-3
            _, cov_p, _, _, _ = ising_moments(n, edges, field=[dt * w for w in W_full])
            _, cov_m, _, _, _ = ising_moments(n, edges, field=[-dt * w for w in W_full])
            C_dd = (cov_p[u][v] - 2.0 * C0 + cov_m[u][v]) / (dt * dt)
            assert abs(C_dd - u4_val) < 1e-4, f"C''(0) mismatch: {C_dd} vs {u4_val}"

        # Also verify restoration monotonicity step-by-step from cut graph to full graph
        cut_edges = [(u, v, K) for (u, v, K) in edges if not (u in D_set or v in D_set)]
        restored = [(u, v, K) for (u, v, K) in edges if (u in D_set or v in D_set)]
        cur_edges = cut_edges[:]
        _, _, G_cur, _, _ = ising_moments(n, cur_edges)
        P_prev, _, _, _ = exact_projection_residual(G_cur, D_set, fh)
        # Check initial cut bound P_cut <= G'(f,f) + G'(h,h) <= G_full(f,f) + G_full(h,h)
        cut_sum = dot(f, mat_vec(G_cur, f)) + dot(h, mat_vec(G_cur, h))
        full_sum = dot(f, mat_vec(G_full, f)) + dot(h, mat_vec(G_full, h))
        assert P_prev <= cut_sum + 1e-11
        assert cut_sum <= full_sum + 1e-11
        for u, v, K in restored:
            cur_edges.append((u, v, K))
            _, _, G_cur, _, _ = ising_moments(n, cur_edges)
            P_next, _, _, _ = exact_projection_residual(G_cur, D_set, fh)
            assert P_next <= P_prev + 1e-11, f"P increased upon restoring edge: {P_prev} -> {P_next}"
            P_prev = P_next

    print(f"  40 random 9-vertex cut graphs passed.")
    print(f"  Mixed-sign W_full exercised in {signed_W_count}/40 trials.")
    print(f"  Max |dP/dK - U4(u,v,W,W)| = {max_env_err:.2e}")
    print(f"  Max U4(u,v,W,W)           = {max_u4:.2e} (<= 0 required)")
    print(f"  Max DSS excess C(t)-C(0)  = {max_dss_excess:.2e} (<= 0 required)")
    print(f"  Min cut slack (sup - 2G(f,h)) = {min_cut_slack:.6f} (>= 0 required)")


# ---------------------------------------------------------------------------
# CHECK 2: Lemma 14 (Fejer kernel & Poisson kernel monotonicity & spectral floor)
# ---------------------------------------------------------------------------
def check_lemma_14():
    print("\n=== CHECK 2: Lemma 14 (Fejer bound, Poisson monotonicity, spectral floor) ===")
    # 2a. Fejer kernel bound: D_{2R}(t) <= C * D_{AR}(t) / A for |t| <= 1/(A*R)
    def fejer(m, t):
        if abs(t) < 1e-14:
            return float(m)
        return (math.sin(0.5 * m * t) / math.sin(0.5 * t)) ** 2 / m

    max_ratio = 0.0
    for R in (1, 2, 5, 20, 100):
        for A in (4, 8, 20, 100):
            for j in range(101):
                t = (j / 100.0) / (A * R)
                ratio = A * fejer(2 * R, t) / fejer(A * R, t)
                max_ratio = max(max_ratio, ratio)
    print(f"  Max A * D_{{2R}}(t) / D_{{AR}}(t) on |t| <= 1/(AR): {max_ratio:.6f} (bound <= 3)")
    assert max_ratio < 2.25

    # 2b. Poisson kernel monotonicity for u in [0, 1)
    for u in (0.0, 0.1, 0.5, 0.9, 0.99):
        prev_K = 1e18
        prev_tK = -1.0
        for j in range(1, 200):
            q = math.pi * j / 200.0
            t = 1.0 - math.cos(q)
            K = (1.0 - u * u) / ((1.0 - u) ** 2 + 2.0 * u * t)
            assert K <= prev_K + 1e-12
            assert t * K >= prev_tK - 1e-12
            prev_K = K
            prev_tK = t * K
    print("  Poisson kernel monotonicity (K decreasing, (1-cos q)K increasing) verified.")

    # 2c. Ratio (1 - cos(1/(AR))) / (1 - cos(1/R)) >= c / A^2
    min_scaled = 1e9
    for R in (1, 2, 5, 20, 100):
        for A in (4, 10, 50):
            val = (A * A) * (1.0 - math.cos(1.0 / (A * R))) / (1.0 - math.cos(1.0 / R))
            min_scaled = min(min_scaled, val)
    print(f"  Min A^2 * (1-cos(1/(AR)))/(1-cos(1/R)) = {min_scaled:.6f} (uniform > 0.9)")
    assert min_scaled > 0.9

    # 2d. Bipartite spectral floor G >= (1/2) sech^2(6 beta) I on 2x2x2 cube
    beta = 0.22165
    verts = [(x, y, z) for x in range(2) for y in range(2) for z in range(2)]
    edges = []
    for i, a in enumerate(verts):
        for j, b in enumerate(verts):
            if j > i and sum(abs(a[d] - b[d]) for d in range(3)) == 1:
                edges.append((i, j, beta))
    _, _, G, _, _ = ising_moments(8, edges)
    lam_min = min_eigenvalue_symmetric(G)
    floor_val = 0.5 / (math.cosh(6.0 * beta) ** 2)
    print(f"  2x2x2 cube at beta={beta}: lambda_min(G) = {lam_min:.6f} >= 0.5*sech^2(6*beta) = {floor_val:.6f}")
    assert lam_min >= floor_val


# ---------------------------------------------------------------------------
# CHECK 3: Theorem 16 (cutoff theta_s, ||(1-s^2 Delta)(theta_s psi)||_2^2,
#                      weight sum d_s/s >= (1/4) S_R, and DCP matching)
# ---------------------------------------------------------------------------
def check_theorem_16_estimates():
    print("\n=== CHECK 3: Theorem 16 (Cutoff Laplacian bound, weights d_s, DCP matching) ===")
    # 3a. Verify l1 sphere cardinality and sum d_s / s >= (1/4) S_R for arbitrary decreasing g >= 0
    for R in (5, 10, 16, 25, 32):
        # Build S_set = powers of 2 <= R, plus R
        S_set = []
        p = 1
        while p <= R:
            S_set.append(p)
            p *= 2
        if S_set[-1] != R:
            S_set.append(R)

        for alpha in (1.0, 1.25, 1.5, 2.0):
            g = [1.0 / ((1.0 + j) ** alpha) for j in range(3 * R + 5)]
            # Model G(x) = g(|x|_1) (worst-case lower bound by MMS eq:axis!)
            chi_vals = {}
            for s in S_set:
                tot = 0.0
                for x in range(-s, s + 1):
                    for y in range(-s, s + 1):
                        for z in range(-s, s + 1):
                            tot += g[abs(x) + abs(y) + abs(z)]
                chi_vals[s] = tot
            d_sum = 0.0
            prev = 0.0
            for s in S_set:
                ds = chi_vals[s] - prev
                prev = chi_vals[s]
                d_sum += ds / s
            S_R = sum((j + 2) * g[j] for j in range(R + 1))
            ratio = d_sum / S_R
            assert ratio >= 0.25 - 1e-12, f"d_sum/S_R={ratio} < 0.25 at R={R}, alpha={alpha}"
    print("  Weight lower bound sum(d_s/s) >= (1/4) S_R verified on 3D grids for R in {5..32}.")

    # 3b. Verify DCP denominator matching inequalities:
    #     chi_{80R} <= 2080 * R * S_{80R} and S_{80R} <= 12957 * S_R
    for R in (5, 20, 100):
        for alpha in (0.5, 1.0, 1.2, 1.5, 2.0):
            g = [1.0 / ((1.0 + j) ** alpha) for j in range(80 * R + 2)]
            # Upper bound on chi_{80R} using MMS G(x) <= g(|x|_inf)
            chi_80R = g[0] + sum(((2 * k + 1) ** 3 - (2 * k - 1) ** 3) * g[k] for k in range(1, 80 * R + 1))
            S_80R = sum((j + 2) * g[j] for j in range(80 * R + 1))
            S_R = sum((j + 2) * g[j] for j in range(R + 1))
            assert chi_80R <= 2080.0 * R * S_80R + 1e-9
            assert S_80R <= 12957.0 * S_R + 1e-9
    print("  DCP matching bounds chi_{80R} <= 2080*R*S_{80R} and S_{80R} <= 12957*S_R verified.")

    # 3c. Explicit 3D cutoff theta_s and ||(1 - s^2 Delta)(theta_s psi)||_2^2 / (R^2 s g(R)^2)
    def bump1d(u):
        # C^inf bump supported on (-1, 1) with bump1d(0) = 1
        if abs(u) >= 1.0:
            return 0.0
        return math.exp(1.0 - 1.0 / (1.0 - u * u))

    def chi0_1d(u):
        # Smooth cutoff: 1 on [-4, 4], 0 outside (-5, 5)
        au = abs(u)
        if au <= 4.0:
            return 1.0
        if au >= 5.0:
            return 0.0
        t = au - 4.0
        a = math.exp(-1.0 / t)
        b = math.exp(-1.0 / (1.0 - t))
        return b / (a + b)

    def theta_s_val(x, y, z, R, s):
        c0 = chi0_1d(x / R) * chi0_1d(y / R) * chi0_1d(z / R)
        if c0 == 0.0:
            return 0.0
        prod = 1.0
        for coord in (x, y, z):
            for sign in (-1, 1):
                prod *= (1.0 - bump1d((coord - 4 * sign * R) / s))
        return c0 * (1.0 - prod)

    # Test on R=4, 6 with synthetic kernel G(x) = (1 + |x|_2)^(-1.3)
    ratios = []
    for R in (4, 6):
        alpha = 1.3
        def G_syn(dx, dy, dz):
            return (1.0 + math.sqrt(dx * dx + dy * dy + dz * dz)) ** (-alpha)
        gR = G_syn(R, 0, 0)
        # Normalized smooth bump f on [-R, R]^3, h shifted by 8R e_1
        f_pts = {}
        for x in range(-R, R + 1):
            for y in range(-R, R + 1):
                for z in range(-R, R + 1):
                    v = bump1d(x / R) * bump1d(y / R) * bump1d(z / R)
                    if v > 0.0:
                        f_pts[(x, y, z)] = v
        Z_f = sum(f_pts.values())
        for k in f_pts:
            f_pts[k] /= Z_f

        def psi_val(x, y, z):
            val = 0.0
            for (ux, uy, uz), w in f_pts.items():
                val += w * G_syn(x - ux, y - uy, z - uz)
                val += w * G_syn(x - (ux + 8 * R), y - uy, z - uz)
            return val

        for s in (1, 2, R):
            # Evaluate u = theta_s * psi on the 1-step enlarged support
            u_map = {}
            lim = 5 * R + 2
            for x in range(-lim, lim + 1):
                for y in range(-lim, lim + 1):
                    for z in range(-lim, lim + 1):
                        # Only need points where theta_s could be nonzero or neighbour is nonzero
                        if max(abs(x), abs(y), abs(z)) <= 5 * R + 1 and (
                            abs(abs(x) - 4 * R) <= s + 1
                            or abs(abs(y) - 4 * R) <= s + 1
                            or abs(abs(z) - 4 * R) <= s + 1
                        ):
                            th = theta_s_val(x, y, z, R, s)
                            if th != 0.0:
                                u_map[(x, y, z)] = th * psi_val(x, y, z)
                            # Check theta_s == 1 on D = {|x|_inf == 4R}
                            if max(abs(x), abs(y), abs(z)) == 4 * R:
                                assert abs(th - 1.0) < 1e-12
            # Compute ||(1 - s^2 Delta) u||_2^2
            eval_sites = set(u_map.keys())
            for (x, y, z) in list(u_map.keys()):
                for dx, dy, dz in ((1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(0,0,1),(0,0,-1)):
                    eval_sites.add((x + dx, y + dy, z + dz))
            norm2 = 0.0
            for (x, y, z) in eval_sites:
                u0 = u_map.get((x, y, z), 0.0)
                lap = -6.0 * u0
                for dx, dy, dz in ((1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(0,0,1),(0,0,-1)):
                    lap += u_map.get((x + dx, y + dy, z + dz), 0.0)
                val = u0 - (s * s) * lap
                norm2 += val * val
            ratio = norm2 / (R * R * s * gR * gR)
            ratios.append((R, s, ratio))
            print(f"  3D cutoff test R={R}, s={s}: ||(1-s^2 Delta)(theta_s psi)||_2^2 / (R^2 s g(R)^2) = {ratio:.2f}")
    assert max(r for _, _, r in ratios) < 1e4
    print("  All Theorem 16 finite-grid estimates verified!")


if __name__ == "__main__":
    check_lemma_15()
    check_lemma_14()
    check_theorem_16_estimates()
    print("\nALL SECTION 10 CHECKS PASSED.")
