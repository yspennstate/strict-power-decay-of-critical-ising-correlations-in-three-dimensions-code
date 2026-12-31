#!/usr/bin/env python3
"""
Independent pure-Python verification of the Fourier, geometric, cutoff,
discrete-Laplacian, Plancherel, dyadic-shell, and DCP denominator-matching
estimates in Lemma 14 and Theorem 16.
"""
import cmath
import math
import random


def fejer(m, t):
    if abs(t) < 1e-12:
        return float(m)
    return (math.sin(0.5 * m * t) / math.sin(0.5 * t)) ** 2 / m


def fft1d(a, invert=False):
    """Radix-2 Cooley-Tukey 1D FFT in pure Python."""
    n = len(a)
    a = list(a)
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j ^= bit
        if i < j:
            a[i], a[j] = a[j], a[i]
    length = 2
    while length <= n:
        ang = (2.0 * math.pi / length) * (1.0 if invert else -1.0)
        wlen = cmath.exp(1j * ang)
        for i in range(0, n, length):
            w = 1.0 + 0.0j
            half = length >> 1
            for k in range(half):
                u = a[i + k]
                v = a[i + k + half] * w
                a[i + k] = u + v
                a[i + k + half] = u - v
                w *= wlen
        length <<= 1
    if invert:
        inv_n = 1.0 / n
        a = [x * inv_n for x in a]
    return a


def fft3d(arr, invert=False):
    """3D FFT on N x N x N nested list."""
    N = len(arr)
    # axis 2
    out = [[[None] * N for _ in range(N)] for _ in range(N)]
    for i in range(N):
        for j in range(N):
            out[i][j] = fft1d(arr[i][j], invert=invert)
    # axis 1
    for i in range(N):
        for k in range(N):
            col = fft1d([out[i][j][k] for j in range(N)], invert=invert)
            for j in range(N):
                out[i][j][k] = col[j]
    # axis 0
    for j in range(N):
        for k in range(N):
            col = fft1d([out[i][j][k] for i in range(N)], invert=invert)
            for i in range(N):
                out[i][j][k] = col[i]
    return out


def verify_lemma14():
    print("=== Lemma 14: Fejer ratio, trig ratio, Poisson kernel, and 3D RP GFF check ===")
    C_theory = 2.0 / (4.0 * math.sin(0.5) ** 2)
    worst = 0.0
    for R in [1, 2, 5, 17, 100]:
        for A in [4, 5, 10, 50]:
            for step in range(201):
                t = (step / 200.0) / (A * R)
                val = A * fejer(2 * R, t) / fejer(A * R, t)
                worst = max(worst, val)
                assert val <= C_theory + 1e-12
    print(f"  Fejer ratio max A*D_2R/D_AR = {worst:.6f} <= theory {C_theory:.6f}")

    min_scaled = 1e300
    for R in [1, 2, 5, 50, 1000]:
        for A in [4, 10, 100]:
            r = (1.0 - math.cos(1.0 / (A * R))) / (1.0 - math.cos(1.0 / R))
            min_scaled = min(min_scaled, r * A * A)
            assert r * A * A >= 1.0 - 1e-12
    print(f"  Trig ratio min A^2*(1-cos(1/AR))/(1-cos(1/R)) = {min_scaled:.6f} >= 1.0")

    # Poisson kernel monotonicity
    for u in [0.0, 0.01, 0.3, 0.7, 0.99, 0.999]:
        prev_P = 1e300
        prev_tP = -1e300
        for s in range(201):
            t = 2.0 * s / 200.0
            P = (1.0 - u * u) / ((1.0 - u) ** 2 + 2.0 * u * t)
            tP = t * P
            assert P <= prev_P + 1e-12
            assert tP >= prev_tP - 1e-12
            prev_P, prev_tP = P, tP
    print("  Poisson kernel P_u(t) nonincreasing & t*P_u(t) nondecreasing: PASS")

    # 3D reflection-positive massive lattice free field on N=32 torus
    N = 32
    ks = [2.0 * math.pi * (i if i <= N // 2 else i - N) / N for i in range(N)]
    xs = [i if i <= N // 2 else i - N for i in range(N)]
    for mass in [0.25, 0.08]:
        F_grid = [
            [
                [1.0 / (mass * mass + 2.0 * ((1.0 - math.cos(ks[i])) + (1.0 - math.cos(ks[j])) + (1.0 - math.cos(ks[l]))))
                 for l in range(N)]
                for j in range(N)
            ]
            for i in range(N)
        ]
        G_grid = fft3d(F_grid, invert=True)
        # Check Fejer Fourier identity at R=3: int F * prod D_{2R} == sum G * prod (1-|x_i|/(2R))_+ >= chi_R/8
        R_chk = 3
        lhs_fejer = 0.0
        for i in range(N):
            di = fejer(2 * R_chk, ks[i])
            for j in range(N):
                dij = di * fejer(2 * R_chk, ks[j])
                for l in range(N):
                    lhs_fejer += F_grid[i][j][l] * dij * fejer(2 * R_chk, ks[l])
        lhs_fejer /= (N ** 3)
        rhs_fejer = 0.0
        chi_chk = 0.0
        for i in range(N):
            wi = max(0.0, 1.0 - abs(xs[i]) / (2.0 * R_chk))
            for j in range(N):
                wj = max(0.0, 1.0 - abs(xs[j]) / (2.0 * R_chk))
                for l in range(N):
                    wl = max(0.0, 1.0 - abs(xs[l]) / (2.0 * R_chk))
                    gval = G_grid[i][j][l].real
                    rhs_fejer += gval * wi * wj * wl
                    if max(abs(xs[i]), abs(xs[j]), abs(xs[l])) <= R_chk:
                        chi_chk += gval
        assert abs(lhs_fejer - rhs_fejer) < 1e-11, f"Fejer identity mismatch: {lhs_fejer} vs {rhs_fejer}"
        assert rhs_fejer >= chi_chk / 8.0 - 1e-12

        # Check Lemma 14 ratio F(k)/chi_R for R=1,2,4
        min_ratio = 1e300
        for R in [1, 2, 4]:
            chi_R = sum(
                G_grid[i][j][l].real
                for i in range(N) for j in range(N) for l in range(N)
                if max(abs(xs[i]), abs(xs[j]), abs(xs[l])) <= R
            )
            min_F = min(
                F_grid[i][j][l]
                for i in range(N) for j in range(N) for l in range(N)
                if max(abs(ks[i]), abs(ks[j]), abs(ks[l])) <= 1.0 / R + 1e-12
            )
            min_ratio = min(min_ratio, min_F / chi_R)

        # Also check Claim B of Theorem 16 on this 3D RP GFF (R=6, S=[1,2,4,6])
        S_seq = [1, 2, 4, 6]
        d_s = []
        prev = 0
        for s_cur in S_seq:
            tot = 0.0
            for i in range(N):
                for j in range(N):
                    for l in range(N):
                        r = max(abs(xs[i]), abs(xs[j]), abs(xs[l]))
                        if (prev == 0 and r <= s_cur) or (prev > 0 and prev < r <= s_cur):
                            tot += G_grid[i][j][l].real
            d_s.append(tot)
            prev = s_cur
        max_B = 0.0
        for i in range(N):
            for j in range(N):
                for l in range(N):
                    om = 2.0 * ((1.0 - math.cos(ks[i])) + (1.0 - math.cos(ks[j])) + (1.0 - math.cos(ks[l])))
                    lhs_B = sum(d / ((1.0 + s_cur * s_cur * om) ** 2) for d, s_cur in zip(d_s, S_seq))
                    max_B = max(max_B, lhs_B / F_grid[i][j][l])
        print(f"  3D RP GFF (mass={mass}): Fejer err={abs(lhs_fejer-rhs_fejer):.2e}, min F/chi_R={min_ratio:.4f}, Claim B max ratio={max_B:.4f}")


def smooth_bump(u):
    if abs(u) >= 1.0:
        return 0.0
    return math.exp(-1.0 / (1.0 - u * u) + 1.0)


def smooth_plateau(u, r_in=4.2, r_out=5.0):
    au = abs(u)
    if au <= r_in:
        return 1.0
    if au >= r_out:
        return 0.0
    t = (au - r_in) / (r_out - r_in)
    a = math.exp(-1.0 / t)
    b = math.exp(-1.0 / (1.0 - t))
    return b / (a + b)


def verify_cutoff_laplacian_and_plancherel():
    print("=== Theorem 16: Explicit cutoff theta_s, discrete product rule, ||(1-s^2 Delta)(theta_s psi)||_2^2, Plancherel ===")
    p = 1.25
    for R in [4, 6]:
        # Build f on [-R, R]^3 and h = translate by 8Re_1
        src_f = []
        wf = []
        for x in range(-R, R + 1):
            bx = smooth_bump(x / R)
            if bx == 0.0: continue
            for y in range(-R, R + 1):
                by = smooth_bump(y / R)
                if by == 0.0: continue
                for z in range(-R, R + 1):
                    bz = smooth_bump(z / R)
                    if bz == 0.0: continue
                    src_f.append((x, y, z))
                    wf.append(bx * by * bz)
        sf = sum(wf)
        wf = [w / sf for w in wf]
        src_h = [(x + 8 * R, y, z) for (x, y, z) in src_f]
        all_src = src_f + src_h
        all_w = wf + wf

        # Verify max l1 distance between supp(f) and supp(h) <= 14R <= 20R
        max_l1 = max(abs(x2 - x1) + abs(y2 - y1) + abs(z2 - z1)
                     for (x1, y1, z1) in src_f[:1] + src_f[-1:]
                     for (x2, y2, z2) in src_h[:1] + src_h[-1:])
        assert max_l1 <= 14 * R <= 20 * R

        gR = (1.0 + R) ** (-p)
        L = 5 * R + 2

        for s in sorted(set([1, 2, R])):
            # Evaluate theta_s only on [-5R, 5R]^3 where some ||x_i|-4R| <= s
            theta_dict = {}
            D_pts = []
            for x in range(-5 * R, 5 * R + 1):
                ex = smooth_plateau(x / R)
                if ex == 0.0: continue
                mx = (1.0 - smooth_bump((x - 4 * R) / s)) * (1.0 - smooth_bump((x + 4 * R) / s))
                for y in range(-5 * R, 5 * R + 1):
                    ey = smooth_plateau(y / R)
                    if ey == 0.0: continue
                    my = (1.0 - smooth_bump((y - 4 * R) / s)) * (1.0 - smooth_bump((y + 4 * R) / s))
                    for z in range(-5 * R, 5 * R + 1):
                        if max(abs(x), abs(y), abs(z)) == 4 * R:
                            D_pts.append((x, y, z))
                        ez = smooth_plateau(z / R)
                        if ez == 0.0: continue
                        mz = (1.0 - smooth_bump((z - 4 * R) / s)) * (1.0 - smooth_bump((z + 4 * R) / s))
                        val = ex * ey * ez * (1.0 - mx * my * mz)
                        if val != 0.0:
                            theta_dict[(x, y, z)] = val
                            # Check support lies in Omega_s
                            assert max(abs(x), abs(y), abs(z)) <= 5 * R
                            assert min(abs(abs(x) - 4 * R), abs(abs(y) - 4 * R), abs(abs(z) - 4 * R)) <= s

            # Check theta_s == 1 on D
            for pt in D_pts:
                assert abs(theta_dict.get(pt, 0.0) - 1.0) < 1e-12

            # Compute u = theta_s * psi on supp(theta_s)
            u_dict = {}
            for pt, th in theta_dict.items():
                x, y, z = pt
                # Verify distance to supp(f) and supp(h) >= R
                psi_val = 0.0
                for (sx, sy, sz), w in zip(all_src, all_w):
                    dx = x - sx; dy = y - sy; dz = z - sz
                    assert max(abs(dx), abs(dy), abs(dz)) >= R
                    psi_val += w * ((1.0 + math.sqrt(dx * dx + dy * dy + dz * dz)) ** (-p))
                u_dict[pt] = th * psi_val

            # Compute (1 - s^2 Delta) u on 1-step neighborhood of supp(theta_s)
            active = set(u_dict.keys())
            dirs = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
            for (x, y, z) in list(u_dict.keys()):
                for dx, dy, dz in dirs:
                    active.add((x + dx, y + dy, z + dz))

            norm2 = 0.0
            for (x, y, z) in active:
                ux = u_dict.get((x, y, z), 0.0)
                lap = sum(u_dict.get((x + dx, y + dy, z + dz), 0.0) for dx, dy, dz in dirs) - 6.0 * ux
                val = ux - (s * s) * lap
                norm2 += val * val
            ratio = norm2 / (R * R * s * gR * gR)
            print(f"  R={R}, s={s}: |supp(theta_s)|={len(theta_dict):5d}, ||(1-s^2 Delta)(theta_s psi)||_2^2 / (R^2 s g(R)^2) = {ratio:.4f}")

            # Verify exact Plancherel & Fourier Cauchy-Schwarz on M=32 torus for R=3?
            # For R=4, 5R+1 = 21 > 16, so test exact 3D FFT Plancherel on M=32 for R=2, s=2 below.

    # Exact 3D FFT Plancherel + Cauchy-Schwarz check on M=32 with R=2, s=2 (supp <= 10 < 15)
    R, s, M = 2, 2, 32
    rng = random.Random(7)
    u_arr = [[[0.0j] * M for _ in range(M)] for _ in range(M)]
    b_arr = [[[0.0j] * M for _ in range(M)] for _ in range(M)]
    # Fill u on [-10, 10]^3 and b on {|x|_inf == 8}
    ip_bu = 0.0
    u_map = {}
    for x in range(-10, 11):
        for y in range(-10, 11):
            for z in range(-10, 11):
                val = math.exp(-0.02 * (x * x + y * y + z * z))
                u_map[(x, y, z)] = val
                u_arr[x % M][y % M][z % M] = val
                if max(abs(x), abs(y), abs(z)) == 4 * R:
                    bv = rng.gauss(0.0, 1.0)
                    b_arr[x % M][y % M][z % M] = bv
                    ip_bu += bv * val
    # Direct ||(1 - s^2 Delta) u||_2^2 in physical space
    dirs = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
    norm2_phys = 0.0
    for x in range(-11, 12):
        for y in range(-11, 12):
            for z in range(-11, 12):
                ux = u_map.get((x, y, z), 0.0)
                lap = sum(u_map.get((x + dx, y + dy, z + dz), 0.0) for dx, dy, dz in dirs) - 6.0 * ux
                v = ux - (s * s) * lap
                norm2_phys += v * v
    U_hat = fft3d(u_arr)
    B_hat = fft3d(b_arr)
    ks = [2.0 * math.pi * (i if i <= M // 2 else i - M) / M for i in range(M)]
    norm2_fft = 0.0
    b_int = 0.0
    for i in range(M):
        ci = 1.0 - math.cos(ks[i])
        for j in range(M):
            cij = ci + (1.0 - math.cos(ks[j]))
            for l in range(M):
                om = 2.0 * (cij + (1.0 - math.cos(ks[l])))
                mult = 1.0 + s * s * om
                norm2_fft += (mult * abs(U_hat[i][j][l])) ** 2
                b_int += (abs(B_hat[i][j][l]) / mult) ** 2
    norm2_fft /= (M ** 3)
    b_int /= (M ** 3)
    assert abs(norm2_fft - norm2_phys) < 1e-9 * norm2_phys
    assert ip_bu * ip_bu <= norm2_phys * b_int + 1e-10
    print(f"  Exact 3D Plancherel + Fourier CS check: norm2_err={abs(norm2_fft-norm2_phys):.2e}, <b,u>^2={ip_bu**2:.4e} <= RHS={norm2_phys*b_int:.4e}: PASS")


def verify_dyadic_shells_and_dcp():
    print("=== Theorem 16: Dyadic shell Claim A & DCP denominator matching ===")
    def M3(k):
        return 1 if k == 0 else (2 * k + 1) ** 3 - (2 * k - 1) ** 3

    R = 25
    S_seq = []
    s = 1
    while s <= R:
        S_seq.append(s)
        s *= 2
    if S_seq[-1] != R:
        S_seq.append(R)

    # Precompute shell buckets by (l1, s_enter)
    # Count how many sites x in [-R,R]^3 have |x|_1 = j and enter at s_cur
    bucket_counts = {}  # (s_cur, j) -> count
    for x in range(-R, R + 1):
        ax = abs(x)
        for y in range(-R, R + 1):
            ay = abs(y)
            for z in range(-R, R + 1):
                az = abs(z)
                linf = max(ax, ay, az)
                l1 = ax + ay + az
                # find s_cur
                for sc in S_seq:
                    if linf <= sc:
                        key = (sc, l1)
                        bucket_counts[key] = bucket_counts.get(key, 0) + 1
                        break

    profiles = [
        ("p=1.0", lambda j: (1.0 + j) ** (-1.0)),
        ("p=1.036", lambda j: (1.0 + j) ** (-1.036)),
        ("p=1.5", lambda j: (1.0 + j) ** (-1.5)),
        ("p=2.0", lambda j: (1.0 + j) ** (-2.0)),
        ("step-drop", lambda j: 1.0 if j <= 5 else (0.1 if j <= 15 else 0.002)),
    ]
    for name, g_fn in profiles:
        g_arr = [g_fn(j) for j in range(80 * R + 1)]
        S_R = sum((j + 2) * g_arr[j] for j in range(R + 1))
        lhs_A = sum(cnt * g_arr[j] / sc for (sc, j), cnt in bucket_counts.items())
        ratio_A = lhs_A / S_R
        assert ratio_A >= 0.5 - 1e-12, f"Claim A ratio < 0.5: {ratio_A}"

        chi_80R_ub = sum(M3(k) * g_arr[k] for k in range(80 * R + 1))
        S_80R = sum((j + 2) * g_arr[j] for j in range(80 * R + 1))
        assert chi_80R_ub <= 1921.0 * R * S_80R + 1e-9
        assert S_80R - S_R <= 6560.0 * R * R * g_arr[R] + 1e-9
        assert 0.5 * R * R * g_arr[R] <= S_R + 1e-9
        assert S_80R <= 13121.0 * S_R + 1e-9
        print(f"  Profile {name:9s}: (sum d_s/s)/S_R={ratio_A:.4f} (>=0.5), S_80R/S_R={S_80R/S_R:.2f} (<=13121), chi_80R/(R*S_80R)={chi_80R_ub/(R*S_80R):.2f} (<=1921)")

    print("ALL LEMMA 14 + THEOREM 16 CHECKS PASSED!")


if __name__ == "__main__":
    verify_lemma14()
    verify_cutoff_laplacian_and_plancherel()
    verify_dyadic_shells_and_dcp()
