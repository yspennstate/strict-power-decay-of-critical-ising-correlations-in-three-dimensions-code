"""
Audit 2 independent verification script 1 (pure Python stdlib, zero external deps):
Exact random-current identities and inequalities (Lemmas 7, 8, 9, and Lemma 10 folding)
on finite graphs with arbitrary positive couplings (including non-planar graphs like K5, K3,3,
a 2x2x2 3D Ising cube, a disconnected graph, and symmetric 3x3 & 5x2 grids for folding).

Uses exact 3-state edge decomposition for currents:
  state 0: n_e = 0           (weight 1,        parity 0, open=False)
  state 1: n_e odd (>= 1)    (weight sinh J_e, parity 1, open=True)
  state 2: n_e even (>= 2)   (weight cosh J_e - 1, parity 0, open=True)
This sums all n_e in {0, 1, 2, ...} EXACTLY with zero truncation error!
"""

import itertools
import math
import random


def jacobi_min_eigenvalue(A, tol=1e-13, max_iter=500):
    """Pure-Python Jacobi eigenvalue solver for real symmetric matrix A."""
    n = len(A)
    M = [row[:] for row in A]
    for _ in range(max_iter * n * n):
        p, q, max_off = 0, 1, 0.0
        for i in range(n):
            for j in range(i + 1, n):
                val = abs(M[i][j])
                if val > max_off:
                    max_off = val
                    p, q = i, j
        if max_off < tol:
            break
        diff = M[q][q] - M[p][p]
        if abs(diff) < 1e-15:
            theta = math.pi / 4.0
        else:
            theta = 0.5 * math.atan2(2.0 * M[p][q], diff)
        c = math.cos(theta)
        s = math.sin(theta)
        app, aqq, apq = M[p][p], M[q][q], M[p][q]
        M[p][p] = c * c * app - 2.0 * s * c * apq + s * s * aqq
        M[q][q] = s * s * app + 2.0 * s * c * apq + c * c * aqq
        M[p][q] = M[q][p] = 0.0
        for r in range(n):
            if r != p and r != q:
                arp, arq = M[r][p], M[r][q]
                M[r][p] = M[p][r] = c * arp - s * arq
                M[r][q] = M[q][r] = s * arp + c * arq
    return min(M[i][i] for i in range(n))


def exact_spin_matrix(n_verts, edges):
    """Exact Ising spin correlations F_H(u,v) and partition function Z_H (divided by 2^n)."""
    n_states = 1 << n_verts
    F = [[0.0] * n_verts for _ in range(n_verts)]
    Z_spin = 0.0
    for s in range(n_states):
        spins = [1 if (s & (1 << v)) else -1 for v in range(n_verts)]
        e = 0.0
        for u, v, J in edges:
            e += J * spins[u] * spins[v]
        w = math.exp(e)
        Z_spin += w
        for u in range(n_verts):
            su = spins[u] * w
            for v in range(u, n_verts):
                F[u][v] += su * spins[v]
    for u in range(n_verts):
        for v in range(u, n_verts):
            val = F[u][v] / Z_spin
            F[u][v] = val
            F[v][u] = val
    Z_curr = Z_spin / (2.0 ** n_verts)
    return F, Z_curr


def enumerate_single_currents(n_verts, edges):
    """
    Enumerate all 3^m exact current classes (0, odd, pos-even) on graph.
    Returns dict {(boundary_mask, open_edge_mask): weight}.
    Uses DP over edges (collapsing identical (bm, om) on the fly? Actually (bm, om)
    is uniquely determined by which edges are 0, odd, or pos-even -> only 2^m open masks
    times parity masks; direct DP over edges is exact and fast!).
    Even faster: each edge has 3 states; open_mask determines connectivity, and for a
    fixed open_mask of k open edges there are 2^k parity assignments. Wait: total
    (bm, om) pairs <= 2^{V-1} * 2^m, and grouping directly by vertex-partition of open edges
    collapses identical connectivity! Let's group by (bm, om) directly via fast loop.
    """
    m = len(edges)
    ew = [(1.0, math.sinh(J), math.cosh(J) - 1.0) for (_, _, J) in edges]
    edge_bms = [(1 << u) ^ (1 << v) for (u, v, _) in edges]
    grouped = {}
    # Iterative DP over edges: map (bm, om) -> weight
    dp = {(0, 0): 1.0}
    for idx in range(m):
        w0, w1, w2 = ew[idx]
        ebm = edge_bms[idx]
        bit = 1 << idx
        ndp = {}
        for (bm, om), w in dp.items():
            # state 0
            k0 = (bm, om)
            ndp[k0] = ndp.get(k0, 0.0) + w * w0
            # state 1 (odd, open)
            k1 = (bm ^ ebm, om | bit)
            ndp[k1] = ndp.get(k1, 0.0) + w * w1
            # state 2 (even >= 2, open)
            k2 = (bm, om | bit)
            ndp[k2] = ndp.get(k2, 0.0) + w * w2
        dp = ndp
    return dp


def partitions_of_graph(n_verts, edges, omask):
    """Return canonical tuple of connected component bitmasks for open edge set omask."""
    adj = [0] * n_verts
    for idx, (u, v, _) in enumerate(edges):
        if omask & (1 << idx):
            adj[u] |= (1 << v)
            adj[v] |= (1 << u)
    seen = 0
    comps = []
    for v in range(n_verts):
        if not (seen & (1 << v)):
            vis = 1 << v
            stack = [v]
            while stack:
                x = stack.pop()
                nbrs = adj[x] & ~vis
                while nbrs:
                    lsb = nbrs & -nbrs
                    y = lsb.bit_length() - 1
                    vis |= lsb
                    stack.append(y)
                    nbrs ^= lsb
            seen |= vis
            comps.append(vis)
    return tuple(comps)


def component_of(n_verts, edges, omask, start):
    """Return bitmask of connected component of start in open edge set omask."""
    adj = [0] * n_verts
    for idx, (u, v, _) in enumerate(edges):
        if omask & (1 << idx):
            adj[u] |= (1 << v)
            adj[v] |= (1 << u)
    vis = 1 << start
    stack = [start]
    while stack:
        x = stack.pop()
        nbrs = adj[x] & ~vis
        while nbrs:
            lsb = nbrs & -nbrs
            y = lsb.bit_length() - 1
            vis |= lsb
            stack.append(y)
            nbrs ^= lsb
    return vis


def merge_partitions(p1, p2):
    """
    Merge two vertex partitions (tuples of disjoint component bitmasks covering all vertices)
    into the connected-component partition of their union!
    Completely exact: union of two graphs has the same connected components as merging their partitions.
    """
    comps = list(p1)
    for mask in p2:
        merged = mask
        new_comps = []
        for c in comps:
            if c & merged:
                merged |= c
            else:
                new_comps.append(c)
        new_comps.append(merged)
        comps = new_comps
    comps.sort()
    return tuple(comps)


def group_by_partition(n_verts, edges, om_weight_list):
    """Collapse (omask, weight) list into (partition_tuple, total_weight) list."""
    acc = {}
    for om, w in om_weight_list:
        part = partitions_of_graph(n_verts, edges, om)
        acc[part] = acc.get(part, 0.0) + w
    return list(acc.items())


def comp_in_partition(part, v):
    bit = 1 << v
    for c in part:
        if c & bit:
            return c
    raise AssertionError("vertex missing from partition")


def induced_subgraph_edges(edges, removed_mask):
    return [(u, v, J) for (u, v, J) in edges
            if not ((removed_mask & (1 << u)) or (removed_mask & (1 << v)))]


def spin_matrix_with_deleted(n_verts, edges, removed_mask):
    sub_edges = induced_subgraph_edges(edges, removed_mask)
    F_sub, _ = exact_spin_matrix(n_verts, sub_edges)
    for v in range(n_verts):
        if removed_mask & (1 << v):
            for w in range(n_verts):
                F_sub[v][w] = 0.0
                F_sub[w][v] = 0.0
    return F_sub


def test_lemmas_7_8_9(name, n_verts, edges):
    print(f"\n=== Testing Lemmas 7, 8, 9 on {name} (V={n_verts}, E={len(edges)}) ===")
    F, Z_H = exact_spin_matrix(n_verts, edges)
    grouped = enumerate_single_currents(n_verts, edges)

    by_bmask = {}
    for (bm, om), w in grouped.items():
        by_bmask.setdefault(bm, []).append((om, w))

    # Collapse each boundary class by vertex partition (massive speedup, 100% exact!)
    part_by_bm = {bm: group_by_partition(n_verts, edges, lst) for bm, lst in by_bmask.items()}
    Z_check = sum(w for _, w in part_by_bm[0])
    assert abs(Z_H - Z_check) < 1e-11 * Z_H, f"Z mismatch: {Z_H} vs {Z_check}"

    F_del_cache = {}
    def get_F_del(mask):
        if mask not in F_del_cache:
            F_del_cache[mask] = spin_matrix_with_deleted(n_verts, edges, mask)
        return F_del_cache[mask]

    max_err_one = 0.0
    max_err_two_exact = 0.0
    max_err_rank = 0.0

    # Precompute distribution of union partitions for (0, 0) once
    p0_list = part_by_bm[0]
    union_00 = {}
    tot0 = Z_H * Z_H
    for p1, w1 in p0_list:
        for p2, w2 in p0_list:
            pu = merge_partitions(p1, p2)
            union_00[pu] = union_00.get(pu, 0.0) + (w1 * w2) / tot0

    comp_dist_cache = {}
    for u in range(n_verts):
        for v in range(u, n_verts):
            if F[u][v] == 0.0:
                continue
            bm_uv = (1 << u) ^ (1 << v)
            if bm_uv == 0:
                union_dist = union_00
            else:
                p1_list = part_by_bm[bm_uv]
                tot = Z_H * Z_H * F[u][v]
                union_dist = {}
                for p1, w1 in p1_list:
                    for p2, w2 in p0_list:
                        pu = merge_partitions(p1, p2)
                        union_dist[pu] = union_dist.get(pu, 0.0) + (w1 * w2) / tot

            comp_dist = {}
            for pu, prob in union_dist.items():
                c = comp_in_partition(pu, u)
                comp_dist[c] = comp_dist.get(c, 0.0) + prob
            comp_dist_cache[(u, v)] = comp_dist
            comp_dist_cache[(v, u)] = comp_dist

            for z in range(n_verts):
                p_z = sum(p for c, p in comp_dist.items() if c & (1 << z))
                rhs = F[u][z] * F[v][z] / F[u][v]
                max_err_one = max(max_err_one, abs(p_z - rhs))

            for z in range(n_verts):
                for k in range(z, n_verts):
                    p_zk = sum(p for c, p in comp_dist.items() if (c & (1 << z)) and (c & (1 << k)))
                    rhs_bound = (F[z][k] / F[u][v]) * (F[u][z] * F[v][k] + F[u][k] * F[v][z])
                    err_sq = sum(p * (F[z][k] - get_F_del(c)[z][k]) ** 2 for c, p in comp_dist.items())
                    max_err_two_exact = max(max_err_two_exact, abs(p_zk - (rhs_bound - err_sq)))
                    assert p_zk <= rhs_bound + 1e-12

            if u == v:
                E_F_del = [[0.0] * n_verts for _ in range(n_verts)]
                for c, p in comp_dist.items():
                    Fc = get_F_del(c)
                    for i in range(n_verts):
                        for j in range(n_verts):
                            E_F_del[i][j] += p * Fc[i][j]
                for i in range(n_verts):
                    for j in range(n_verts):
                        diff = (F[i][j] - E_F_del[i][j]) - F[i][u] * F[u][j]
                        max_err_rank = max(max_err_rank, abs(diff))

    print(f"  Lemma 7 eq:one max error:             {max_err_one:.3e}")
    print(f"  Lemma 7 eq:two exact-id max error:    {max_err_two_exact:.3e}")
    print(f"  Lemma 7 eq:rank max error:            {max_err_rank:.3e}")
    assert max_err_one < 1e-12
    assert max_err_two_exact < 1e-12
    assert max_err_rank < 1e-12

    # --- Test Lemma 8 (lem:mixed) ---
    max_ratio_mixed = 0.0
    rng = random.Random(42)
    for _ in range(10):
        d0_verts = rng.sample(range(n_verts), k=rng.randint(1, max(1, n_verts - 2)))
        D0_mask = sum(1 << x for x in d0_verts)
        J_edges = induced_subgraph_edges(edges, D0_mask)
        _, Z_J = exact_spin_matrix(n_verts, J_edges)
        grouped_J = enumerate_single_currents(n_verts, J_edges)
        list0_J = [(om, w) for (bm, om), w in grouped_J.items() if bm == 0]
        part0_J = group_by_partition(n_verts, J_edges, list0_J)

        for u in range(n_verts):
            for v in (u, (u + 1) % n_verts):
                if F[u][v] == 0.0:
                    continue
                bm_uv = (1 << u) ^ (1 << v)
                p1_list = part_by_bm[bm_uv]
                tot_mix = Z_H * F[u][v] * Z_J

                p_miss_H = sum(
                    prob for c, prob in comp_dist_cache[(u, v)].items()
                    if (c & D0_mask) == 0
                )

                p_miss_mix = 0.0
                for p1, w1 in p1_list:
                    for p2, w2 in part0_J:
                        pu = merge_partitions(p1, p2)
                        if (comp_in_partition(pu, u) & D0_mask) == 0:
                            p_miss_mix += (w1 * w2) / tot_mix

                rhs = math.sqrt(max(0.0, p_miss_H))
                assert p_miss_mix <= rhs + 1e-12, f"Lemma 8 failed: {p_miss_mix} > {rhs}"
                if rhs > 1e-12:
                    max_ratio_mixed = max(max_ratio_mixed, p_miss_mix / rhs)

    print(f"  Lemma 8 (mixed pair) max ratio LHS/RHS: {max_ratio_mixed:.6f} (must be <= 1)")

    # --- Test Lemma 9 (lem:projection) ---
    min_eig_M = float("inf")
    max_diag_err = 0.0
    max_row_err = 0.0
    min_proj_slack = float("inf")

    for _ in range(12):
        S_verts = rng.sample(range(n_verts), k=rng.randint(1, n_verts - 1))
        E_F_final = [[0.0] * n_verts for _ in range(n_verts)]
        q_H = [0.0] * n_verts
        for pu, p in union_00.items():
            union_mask = 0
            for s in S_verts:
                union_mask |= comp_in_partition(pu, s)
            Fc = get_F_del(union_mask)
            for i in range(n_verts):
                for j in range(n_verts):
                    E_F_final[i][j] += p * Fc[i][j]
            for z in range(n_verts):
                if union_mask & (1 << z):
                    q_H[z] += p

        M = [[F[i][j] - E_F_final[i][j] for j in range(n_verts)] for i in range(n_verts)]
        min_eig_M = min(min_eig_M, jacobi_min_eigenvalue(M))
        for z in range(n_verts):
            max_diag_err = max(max_diag_err, abs(M[z][z] - q_H[z]))
        for s in S_verts:
            for j in range(n_verts):
                max_row_err = max(max_row_err, abs(M[s][j] - F[s][j]))

        for _ in range(5):
            raw = [rng.random() + 0.01 for _ in S_verts]
            tot_raw = sum(raw)
            nu = [0.0] * n_verts
            for s, val in zip(S_verts, raw):
                nu[s] = val / tot_raw
            denom = sum(nu[i] * F[i][j] * nu[j] for i in range(n_verts) for j in range(n_verts))
            for z in range(n_verts):
                num = sum(F[z][j] * nu[j] for j in range(n_verts)) ** 2
                slack = q_H[z] - num / denom
                min_proj_slack = min(min_proj_slack, slack)
                assert slack >= -1e-12

    print(f"  Lemma 9 min eigenvalue of M:          {min_eig_M:.3e} (must be >= 0)")
    print(f"  Lemma 9 diag vs q_H max error:        {max_diag_err:.3e}")
    print(f"  Lemma 9 S-row vs F_H max error:       {max_row_err:.3e}")
    print(f"  Lemma 9 min projection slack:         {min_proj_slack:.3e} (must be >= 0)")
    assert min_eig_M >= -1e-11
    assert max_diag_err < 1e-12
    assert max_row_err < 1e-12


def test_folding_lemma10():
    for label, coords, plane_x, d0_max_x in [
        ("3x3 symmetric grid (plane x=1)", [(x, y) for x in range(3) for y in range(3)], 1, 1),
        ("5x2 symmetric ladder (plane x=2, 2-step deep D0)", [(x, y) for x in range(5) for y in range(2)], 2, 2),
    ]:
        print(f"\n=== Testing Lemma 10 Folding Identity on {label} ===")
        idx_of = {c: i for i, c in enumerate(coords)}
        n_verts = len(coords)
        beta = 0.35
        coord_set = set(coords)
        edges = []
        for x, y in coords:
            if (x + 1, y) in coord_set:
                edges.append((idx_of[(x, y)], idx_of[(x + 1, y)], beta))
            if (x, y + 1) in coord_set:
                if label.startswith("5x2") and x in (0, 4):
                    continue
                edges.append((idx_of[(x, y)], idx_of[(x, y + 1)], beta))

        F_lam, Z_lam = exact_spin_matrix(n_verts, edges)
        D0_verts = {idx_of[(x, y)] for (x, y) in coords if x <= d0_max_x}
        Pi_mask = sum(1 << idx_of[(x, y)] for (x, y) in coords if x == plane_x)
        D0_edge_mask = 0
        D0_edges = []
        for idx, (a, b, J) in enumerate(edges):
            if a in D0_verts and b in D0_verts:
                D0_edge_mask |= (1 << idx)
                D0_edges.append((a, b, J))

        F_D0, Z_D0 = exact_spin_matrix(n_verts, D0_edges)
        grouped_lam = enumerate_single_currents(n_verts, edges)
        grouped_D0 = enumerate_single_currents(n_verts, D0_edges)
        part0_D0 = group_by_partition(n_verts, D0_edges, [(om, w) for (bm, om), w in grouped_D0.items() if bm == 0])

        strict_left = [(x, y) for (x, y) in coords if x < plane_x]
        # Precompute mirror edge map for folding m(e) = n(e) + n(theta e)
        edge_lookup = {}
        for idx, (a, b, _) in enumerate(edges):
            edge_lookup[(min(a, b), max(a, b))] = idx
        mirror_edge = []
        for idx, (a, b, _) in enumerate(edges):
            ca, cb = coords[a], coords[b]
            ma = idx_of[(2 * plane_x - ca[0], ca[1])]
            mb = idx_of[(2 * plane_x - cb[0], cb[1])]
            mirror_edge.append(edge_lookup[(min(ma, mb), max(ma, mb))])

        def folded_omask(om):
            fm = om
            for idx in range(len(edges)):
                if om & (1 << idx):
                    fm |= (1 << mirror_edge[idx])
            return fm

        max_switch_err = 0.0
        max_fold_bijection_err = 0.0
        max_unfold_excess = -1.0
        for zc in strict_left:
            for uc in strict_left:
                if zc == uc:
                    continue
                z = idx_of[zc]
                u = idx_of[uc]
                tz = idx_of[(2 * plane_x - zc[0], zc[1])]

                bm_zu = (1 << z) ^ (1 << u)
                list1 = [(om, w) for (bm, om), w in grouped_lam.items() if bm == bm_zu]

                part1_d0 = {}
                mass_hit_d0 = 0.0
                mass_hit_full = 0.0
                mass_hit_fold = 0.0
                for om1, w1 in list1:
                    c_d0 = component_of(n_verts, edges, om1 & D0_edge_mask, z)
                    if c_d0 & Pi_mask:
                        mass_hit_d0 += w1
                    if component_of(n_verts, edges, om1, z) & Pi_mask:
                        mass_hit_full += w1
                    if component_of(n_verts, edges, folded_omask(om1), z) & Pi_mask:
                        mass_hit_fold += w1
                    pd = partitions_of_graph(n_verts, edges, om1 & D0_edge_mask)
                    part1_d0[pd] = part1_d0.get(pd, 0.0) + w1

                mass_A = 0.0
                mass_B = 0.0
                for p1, w1 in part1_d0.items():
                    for p2, w2 in part0_D0:
                        pu = merge_partitions(p1, p2)
                        if comp_in_partition(pu, z) & (1 << u):
                            mass_A += w1 * w2
                        else:
                            mass_B += w1 * w2

                val_A = mass_A / (Z_lam * Z_D0)
                val_B = mass_B / (Z_lam * Z_D0)
                max_switch_err = max(max_switch_err, abs(val_A - F_D0[z][u]))
                assert abs((val_A + val_B) - F_lam[z][u]) < 1e-12

                val_hit_d0 = mass_hit_d0 / Z_lam
                val_hit_full = mass_hit_full / Z_lam
                val_hit_fold = mass_hit_fold / Z_lam
                val_mirror = F_lam[tz][u]
                assert val_B <= val_hit_d0 + 1e-12
                assert val_hit_d0 <= val_hit_full + 1e-12
                assert val_hit_full <= val_hit_fold + 1e-12
                max_unfold_excess = max(max_unfold_excess, val_hit_full - val_mirror)
                max_fold_bijection_err = max(max_fold_bijection_err, abs(val_hit_fold - val_mirror))

        print(f"  Switch inside D0 max error vs F_D0:              {max_switch_err:.3e}")
        print(f"  Unfolded hit-Pi <= F(theta z, u) max (LHS-RHS):  {max_unfold_excess:.3e} (must be <= 0)")
        print(f"  FOLDED hit-Pi exact bijection vs F(theta z, u):  {max_fold_bijection_err:.3e}")
        assert max_switch_err < 1e-12
        assert max_unfold_excess <= 1e-12
        assert max_fold_bijection_err < 1e-12


if __name__ == "__main__":
    rng = random.Random(2026)

    # 1. K5 with random positive couplings (non-planar, treewidth 4, 10 edges)
    k5_edges = [(u, v, rng.uniform(0.1, 0.7)) for u in range(5) for v in range(u + 1, 5)]
    test_lemmas_7_8_9("K5 (random couplings)", 5, k5_edges)

    # 2. K_{3,3} with random positive couplings (non-planar bipartite, treewidth 3, 9 edges)
    k33_edges = [(u, 3 + v, rng.uniform(0.15, 0.8)) for u in range(3) for v in range(3)]
    test_lemmas_7_8_9("K3,3 (random couplings)", 6, k33_edges)

    # 3. 2x2x2 cube (3D Ising cell, 8 vertices, 12 edges)
    cube_edges = []
    for x in range(2):
        for y in range(2):
            for z in range(2):
                u = 4 * x + 2 * y + z
                if x == 0:
                    cube_edges.append((u, u + 4, 0.22165))
                if y == 0:
                    cube_edges.append((u, u + 2, 0.22165))
                if z == 0:
                    cube_edges.append((u, u + 1, 0.22165))
    test_lemmas_7_8_9("2x2x2 cube (beta = 0.22165)", 8, cube_edges)

    # 4. Disconnected graph (tests zero correlation edge cases)
    disc_edges = [(0, 1, 0.4), (1, 2, 0.5), (0, 2, 0.3), (3, 4, 0.6), (4, 5, 0.2)]
    test_lemmas_7_8_9("Disconnected (K3 + P3)", 6, disc_edges)

    # 5. Folding identity in Lemma 10
    test_folding_lemma10()

    print("\nALL AUDIT 2 CURRENTS & FOLDING CHECKS PASSED!")
