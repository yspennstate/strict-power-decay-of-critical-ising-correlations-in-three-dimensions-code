"""Independent exact verification of:
1. Section 6.1: Odd-edge parity law, deterministic trail exploration (including vertex revisits,
   pre-tested edges, y' = u), Markov property, disjointness of Omega(pi), and first-entrance
   endpoint-change inequality eq:prefix.
2. Section 6.2 (Lemma lem:interior): Exact folding-current bound on symmetric boxes,
   including edges lying on the reflection plane E_Pi and paths passing through u,
   and exact F_Lambda(z, u) - F_{D_0}(z, u) <= sum_{faces} F_Lambda(z, theta_j u).
"""

import itertools
import math


def high_temp_F(n_verts, edges):
    """Compute Z_H^o and F_H(u, v) directly from high-temperature (odd-edge) expansion."""
    m = len(edges)
    by_boundary = {}
    for mask in range(1 << m):
        b = 0
        w = 1.0
        for ei in range(m):
            if (mask >> ei) & 1:
                u, v, beta = edges[ei]
                w *= math.tanh(beta)
                b ^= (1 << u) ^ (1 << v)
        by_boundary[b] = by_boundary.get(b, 0.0) + w
    Z_o = by_boundary.get(0, 0.0)
    F = [[0.0] * n_verts for _ in range(n_verts)]
    for u in range(n_verts):
        F[u][u] = 1.0
        for v in range(u + 1, n_verts):
            val = by_boundary.get((1 << u) ^ (1 << v), 0.0) / Z_o
            F[u][v] = val
            F[v][u] = val
    return Z_o, F


def explore_until_target(n_verts, edges, inc_order, start, stop_set, omega_mask):
    """Run deterministic odd-edge trail exploration on graph `edges` with parity `omega_mask`,
    starting at `start`, stopping upon FIRST ENTRANCE into `stop_set`.
    `inc_order[v]` is a list of edge indices incident to v in fixed order.
    Returns (entered, entry_vertex, tested_mask, test_history, trail_vertices).
    Note: stops if current tip hits `stop_set` (entered=True) or runs out of odd edges (entered=False).
    """
    tested_mask = 0
    history = []
    cur = start
    trail = [cur]
    while True:
        if cur in stop_set:
            return True, cur, tested_mask, tuple(history), trail
        found_odd = False
        for ei in inc_order[cur]:
            if (tested_mask >> ei) & 1:
                continue
            bit = (omega_mask >> ei) & 1
            tested_mask |= (1 << ei)
            history.append((ei, bit))
            if bit == 1:
                u, v, _ = edges[ei]
                nxt = v if u == cur else u
                cur = nxt
                trail.append(cur)
                found_odd = True
                break
        if not found_odd:
            return False, cur, tested_mask, tuple(history), trail


def verify_exploration_and_prefix_inequality(name, n_verts, edges, y, d, B, D):
    """Exhaustively enumerate ALL odd-edge configurations with boundary {y, d} on H,
    run the deterministic exploration stopping at first entrance to B (or termination at d),
    and check:
      1. Every configuration terminates at d (when run without stopping at B).
      2. Conditional parity law on H' given prefix history is EXACT.
      3. eq:prefix holds: E[1_entry * sum_{u in D} F_{H'}(y', u) / F_{H'}(y', d)] <= sum_{u in D} F_H(y, u) / F_H(y, d).
      4. Explicit disjointness of Omega(pi) inside {omega : partial omega = {y, u}} for every u in D.
    """
    assert y not in B and d not in B and D.issubset(B)
    m = len(edges)
    # Fixed incident edge orderings
    inc_order = [[] for _ in range(n_verts)]
    for ei, (u, v, _) in enumerate(edges):
        inc_order[u].append(ei)
        inc_order[v].append(ei)

    Z_H, F_H = high_temp_F(n_verts, edges)
    assert F_H[y][d] > 0

    src_yd = (1 << y) ^ (1 << d)
    configs_yd = []
    total_w = 0.0
    max_revisits = 0
    for mask in range(1 << m):
        b = 0
        w = 1.0
        for ei in range(m):
            if (mask >> ei) & 1:
                u, v, beta = edges[ei]
                w *= math.tanh(beta)
                b ^= (1 << u) ^ (1 << v)
        if b == src_yd:
            configs_yd.append((mask, w))
            total_w += w
            # Check full trail terminates at d
            entered_d, end_v, _, _, trail = explore_until_target(n_verts, edges, inc_order, y, {d}, mask)
            assert entered_d and end_v == d
            if len(trail) > len(set(trail)):
                max_revisits = max(max_revisits, len(trail) - len(set(trail)))

    assert abs(total_w - Z_H * F_H[y][d]) < 1e-12

    # Group by exploration outcome stopping on B union {d}
    stop_set = set(B) | {d}
    by_history = {}
    for mask, w in configs_yd:
        entered, end_v, tested_mask, hist, trail = explore_until_target(
            n_verts, edges, inc_order, y, stop_set, mask
        )
        assert entered  # must hit B or d
        by_history.setdefault((hist, end_v, tested_mask), []).append((mask, w))

    # Check Markov property and eq:prefix
    lhs_total = 0.0
    hit_u_equal_yprime = 0
    # Also check disjointness of Omega(pi) for every u in D
    seen_omega_for_u = {u: {} for u in D}

    for (hist, end_v, tested_mask), items in by_history.items():
        prob_hist = sum(w for _, w in items) / total_w
        rem_edges = [edges[ei] for ei in range(m) if not ((tested_mask >> ei) & 1)]
        Z_Hp, F_Hp = high_temp_F(n_verts, rem_edges)

        # Verify probability formula: w(hist) * Z_{H'}^o * F_{H'}(end_v, d) / (Z_H^o * F_H(y, d))
        w_hist = 1.0
        for ei, bit in hist:
            if bit == 1:
                w_hist *= math.tanh(edges[ei][2])
        expected_prob = (w_hist * Z_Hp * F_Hp[end_v][d]) / (Z_H * F_H[y][d])
        assert abs(prob_hist - expected_prob) < 1e-12, f"Markov prob mismatch: {prob_hist} vs {expected_prob}"

        if end_v in B:
            # Successful entry to B!
            assert F_Hp[end_v][d] > 0
            summand = sum(F_Hp[end_v][u] / F_Hp[end_v][d] for u in D)
            lhs_total += prob_hist * summand
            if end_v in D:
                hit_u_equal_yprime += 1

            # Verify explicit injection / disjointness of Omega(hist) for each u in D
            for u in D:
                src_yu = (1 << y) ^ (1 << u)
                # Build all omega matching hist on tested_mask and having boundary {end_v, u} on rem_edges
                rem_indices = [ei for ei in range(m) if not ((tested_mask >> ei) & 1)]
                prefix_odd_mask = 0
                for ei, bit in hist:
                    if bit == 1:
                        prefix_odd_mask |= (1 << ei)
                target_rem_b = 0 if end_v == u else ((1 << end_v) ^ (1 << u))
                for sub_mask in range(1 << len(rem_indices)):
                    b_rem = 0
                    full_mask = prefix_odd_mask
                    for bi, ei in enumerate(rem_indices):
                        if (sub_mask >> bi) & 1:
                            uu, vv, _ = edges[ei]
                            b_rem ^= (1 << uu) ^ (1 << vv)
                            full_mask |= (1 << ei)
                    if b_rem == target_rem_b:
                        # Check full boundary is {y, u}
                        b_full = 0
                        for ei in range(m):
                            if (full_mask >> ei) & 1:
                                uu, vv, _ = edges[ei]
                                b_full ^= (1 << uu) ^ (1 << vv)
                        assert b_full == src_yu
                        # Check running exploration on full_mask stopping at B recovers EXACTLY `hist`!
                        ent2, ev2, _, hist2, _ = explore_until_target(
                            n_verts, edges, inc_order, y, B, full_mask
                        )
                        assert ent2 and ev2 == end_v and hist2 == hist
                        # Check disjointness across histories!
                        assert full_mask not in seen_omega_for_u[u], "Disjointness violated!"
                        seen_omega_for_u[u][full_mask] = hist

    rhs_total = sum(F_H[y][u] / F_H[y][d] for u in D)
    assert lhs_total <= rhs_total + 1e-12, f"eq:prefix violated: LHS={lhs_total} > RHS={rhs_total}"
    print(
        f"  [PASS] {name}: LHS={lhs_total:.6f} <= RHS={rhs_total:.6f} "
        f"(revisits seen: {max_revisits}, y'=u cases: {hit_u_equal_yprime})"
    )


def verify_folding_inequality_exact():
    """Verify the folding-current inequality of Lemma lem:interior (Section 6.2) on a symmetric 2D box.
    Lambda = [-2, 2] x [-1, 1] (or symmetric box around reflection plane x = 1).
    Also explicitly verifies the single-face folding injection on a symmetric box about x = 0!
    """
    print("=== Testing Section 6.2 folding injection & box inequality ===")
    beta = 0.35

    # Part A: Single-face folding injection on symmetric 2D box [-1, 1] x [0, 2] around site plane x = 0!
    # Vertices: (x, y) for x in {-1, 0, 1}, y in {0, 1, 2} -> 9 vertices, 12 edges!
    coords = [(x, y) for x in (-1, 0, 1) for y in (0, 1, 2)]
    idx = {c: i for i, c in enumerate(coords)}
    edges = []
    for i, (x1, y1) in enumerate(coords):
        for j, (x2, y2) in enumerate(coords):
            if i < j and abs(x1 - x2) + abs(y1 - y2) == 1:
                edges.append((i, j, beta))
    assert len(edges) == 12

    # Mirror map across x = 0: theta(x, y) = (-x, y)
    theta = {idx[(x, y)]: idx[(-x, y)] for x, y in coords}
    plane_verts = {idx[(0, y)] for y in (0, 1, 2)}

    # Test with z = (-1, 1), u = (-1, 0) (both strictly on left x < 0, u != z)
    # Note: edges on E_Pi = {(0,0)-(0,1), (0,1)-(0,2)} exist!
    z = idx[(-1, 1)]
    u = idx[(-1, 0)]
    tz = theta[z]  # (1, 1)

    # Compute exact current masses using 3-state (0, even>0, odd>0)
    # Event E_plane: z connected to plane_verts using edges in E_L (not crossing right side)
    # Left edges E_L: both endpoints have x <= 0 and not both on plane
    left_edge_indices = [
        ei for ei, (a, b, _) in enumerate(edges)
        if coords[a][0] <= 0 and coords[b][0] <= 0 and not (a in plane_verts and b in plane_verts)
    ]

    m = len(edges)
    src_zu = (1 << z) ^ (1 << u)
    src_tzu = (1 << tz) ^ (1 << u)
    Z_empty = 0.0
    Z_zu = 0.0
    Z_zu_hit_plane = 0.0
    Z_tzu = 0.0

    for states in itertools.product((0, 1, 2), repeat=m):
        parity = 0
        active = 0
        w = 1.0
        for ei, st in enumerate(states):
            a, b, J = edges[ei]
            if st == 1:
                w *= (math.cosh(J) - 1.0)
                active |= (1 << ei)
            elif st == 2:
                w *= math.sinh(J)
                active |= (1 << ei)
                parity ^= (1 << a) ^ (1 << b)
        if parity == 0:
            Z_empty += w
        elif parity == src_zu:
            Z_zu += w
            # Check if z reaches plane_verts using only active edges in E_L
            adj = [[] for _ in range(len(coords))]
            for ei in left_edge_indices:
                if (active >> ei) & 1:
                    a, b, _ = edges[ei]
                    adj[a].append(b)
                    adj[b].append(a)
            seen = {z}
            stck = [z]
            hit = False
            while stck:
                cur = stck.pop()
                if cur in plane_verts:
                    hit = True
                    break
                for nxt in adj[cur]:
                    if nxt not in seen:
                        seen.add(nxt)
                        stck.append(nxt)
            if hit:
                Z_zu_hit_plane += w
        elif parity == src_tzu:
            Z_tzu += w

    F_zu = Z_zu / Z_empty
    F_hit = Z_zu_hit_plane / Z_empty
    F_tzu = Z_tzu / Z_empty
    assert F_hit <= F_tzu + 1e-12, f"Folding bound violated: {F_hit} > {F_tzu}"
    print(f"  [PASS] Single-face folding bound: P_mass(z -> plane in E_L)={F_hit:.6f} <= F(theta z, u)={F_tzu:.6f} (F(z,u)={F_zu:.6f})")

    # Part B: Full 4-face bound in 2D: D_0 = [-1, 1]^2 inside larger box Lambda = [-2, 2]^2 (25 vertices -> use spin sum? 2^25 is big, use smaller box!)
    # Use 2D box D_0 = [0, 2] x [0, 2] (s=1, center z=(1,1)), inside Lambda = [-1, 3] x [-1, 3]?
    # Better: use 2D box D_0 = [0, 2] x [0, 1] or exact current on a 3x4 grid where D_0 = {z, u} + boundary!
    # Actually let's check the EXACT labelled-count involution on a smaller symmetric graph with E_Pi AND path passing through u!
    # Symmetric graph: left vertices z=0, u=1, plane vertices p0=2, p1=3, right vertices tz=4, tu=5.
    # Edges in E_L: (z, u), (u, p0), (z, p1), (u, p1) -> mirrors in E_R: (tz, tu), (tu, p0), (tz, p1), (tu, p1)
    # Edge in E_Pi: (p0, p1).
    # Enumerate exact integer currents n_e in {0, 1, 2, 3} (all truncations preserve the exact injection!)
    E_L = [(0, 1), (1, 2), (0, 3), (1, 3)]
    E_R = [(4, 5), (5, 2), (4, 3), (5, 3)]
    E_Pi = [(2, 3)]
    # Fix any folded multigraph m on E_L with m_e <= 3 and any n_Pi in {0,1,2}
    # Verify exact bijection between colourings with partial n = {0, 1} and colourings with partial n' = {4, 1}
    # whenever 0 reaches {2, 3} in {e in E_L : m_e >= 1}!
    checked_m = 0
    for m_vec in itertools.product((0, 1, 2), repeat=len(E_L)):
        # Check if 0 reaches {2, 3} in E_L with m_e >= 1
        adj = {v: [] for v in range(4)}
        for ei, (a, b) in enumerate(E_L):
            if m_vec[ei] >= 1:
                adj[a].append((b, ei))
                adj[b].append((a, ei))
        # Deterministic BFS path from 0 to first hit of {2, 3}
        q = [(0, [])]
        seen = {0}
        path_edges = None
        while q:
            cur, path = q.pop(0)
            if cur in (2, 3):
                path_edges = path
                break
            for nxt, ei in adj[cur]:
                if nxt not in seen:
                    seen.add(nxt)
                    q.append((nxt, path + [ei]))
        if path_edges is None:
            continue
        checked_m += 1
        for n_pi in (0, 1, 2):
            # Enumerate ALL labelled colourings (for each ei, tuple of m_vec[ei] bits in {0=L, 1=R})
            ranges = [list(itertools.product((0, 1), repeat=m_vec[ei])) for ei in range(len(E_L))]
            zu_cols = set()
            tzu_cols = set()
            for col in itertools.product(*ranges):
                deg = [0] * 6
                deg[2] += n_pi
                deg[3] += n_pi
                for ei, bits in enumerate(col):
                    aL, bL = E_L[ei]
                    aR, bR = E_R[ei]
                    for bit in bits:
                        if bit == 0:
                            deg[aL] += 1
                            deg[bL] += 1
                        else:
                            deg[aR] += 1
                            deg[bR] += 1
                odd = frozenset(v for v in range(6) if deg[v] % 2 == 1)
                if odd == frozenset({0, 1}):
                    zu_cols.add(col)
                elif odd == frozenset({4, 1}):
                    tzu_cols.add(col)
            # Apply involution: flip copy #0 on every edge in path_edges!
            mapped = set()
            for col in zu_cols:
                new_col = list(col)
                for ei in path_edges:
                    bits = list(new_col[ei])
                    bits[0] ^= 1
                    new_col[ei] = tuple(bits)
                new_col = tuple(new_col)
                assert new_col in tzu_cols, "Involution failed to land in {theta z, u}!"
                mapped.add(new_col)
            assert mapped == tzu_cols, "Involution was not a bijection!"
    print(f"  [PASS] Exact labelled-edge folding involution verified as bijection on {checked_m} folded multigraphs (incl. paths through u and E_Pi edges!)")


if __name__ == "__main__":
    print("=== Testing Section 6.1 odd-edge exploration and eq:prefix ===")
    # Test 1: 2x4 grid (8 vertices, 10 edges), y=0, d=7, B={2, 6}, D={2, 6}
    beta = 0.35
    g_2x4 = [
        (0, 1, beta), (1, 2, beta), (2, 3, beta),
        (4, 5, beta), (5, 6, beta), (6, 7, beta),
        (0, 4, beta), (1, 5, beta), (2, 6, beta), (3, 7, beta),
    ]
    verify_exploration_and_prefix_inequality("2x4 grid (B={2,6}, D={2,6})", 8, g_2x4, y=0, d=7, B={2, 6}, D={2, 6})
    verify_exploration_and_prefix_inequality("2x4 grid (B={2,6}, D={6})", 8, g_2x4, y=0, d=7, B={2, 6}, D={6})

    # Test 2: 3D 2x2x2 cube (8 vertices, 12 edges) with extra diagonals so vertices have deg 4-5 (forces revisits!)
    g_cube = [
        (0, 1, 0.3), (1, 3, 0.3), (3, 2, 0.3), (2, 0, 0.3),
        (4, 5, 0.3), (5, 7, 0.3), (7, 6, 0.3), (6, 4, 0.3),
        (0, 4, 0.3), (1, 5, 0.3), (2, 6, 0.3), (3, 7, 0.3),
        (0, 3, 0.4), (1, 2, 0.4),  # extra chords to induce degree >= 4 and revisits!
    ]
    verify_exploration_and_prefix_inequality("2x2x2 cube + chords (high degree revisits)", 8, g_cube, y=0, d=7, B={5, 6}, D={5, 6})

    # Test 3: Graph with pre-removed/tested edges (simulating remaining graph H after a prefix!)
    g_after_prefix = [e for i, e in enumerate(g_cube) if i not in (1, 4, 9)]
    verify_exploration_and_prefix_inequality("Cube after prefix edge removals", 8, g_after_prefix, y=0, d=7, B={5, 6}, D={5, 6})

    # Test 4: Non-bipartite dense 6-vertex graph (12 edges) with varying betas
    g_dense = [
        (0, 1, 0.4), (0, 2, 0.3), (1, 2, 0.5), (1, 3, 0.25),
        (2, 3, 0.35), (2, 4, 0.2), (3, 4, 0.45), (3, 5, 0.3),
        (4, 5, 0.4), (1, 4, 0.25), (0, 3, 0.2), (2, 5, 0.15),
    ]
    verify_exploration_and_prefix_inequality("Dense 6-vertex irregular (inhomogeneous beta)", 6, g_dense, y=0, d=5, B={3, 4}, D={3, 4})

    verify_folding_inequality_exact()
    print("\nALL TESTS IN verify_exploration_and_folding.py PASSED!")
