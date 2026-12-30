"""Numeric check of the identities in specs/galois-collapsed-packing.md.

Small parameters only, one group and one claim. E is realised as the subfield
K[Y^m + Y^-m] of S = K[Y]/(Y^s + 1), so an element of E is the vector of its k
coordinates in the basis theta_0..theta_{k-1} and iota maps coordinates to a
polynomial. Run: python3 specs/evidence/galois-collapsed-packing/collapse_check.py
"""
import itertools
import random
import sys


def run(q, k, s, rho, n_pos, n_blk, seed, basis):
    rnd = random.Random(seed)
    assert q % 8 == 5 and s % (2 * k) == 0
    m = s // (2 * k)
    inv = lambda a: pow(a % q, q - 2, q)

    # ---- S = K[Y]/(Y^s+1): lists of length s ---------------------------------
    def s_add(a, b):
        return [(x + y) % q for x, y in zip(a, b)]

    def s_scale(c, a):
        return [(c * x) % q for x in a]

    def poly_mul(a, b):  # unreduced product, length len(a)+len(b)-1
        out = [0] * (len(a) + len(b) - 1)
        for i, x in enumerate(a):
            if x:
                for j, y in enumerate(b):
                    out[i + j] = (out[i + j] + x * y) % q
        return out

    def s_reduce(p):
        out = [0] * s
        for i, x in enumerate(p):
            sign = -1 if (i // s) % 2 else 1
            out[i % s] = (out[i % s] + sign * x) % q
        return out

    def s_mul(a, b):
        return s_reduce(poly_mul(a, b))

    def monomial(e):  # Y^e for any integer e
        e %= 2 * s
        out = [0] * s
        out[e % s] = (q - 1) if e >= s else 1
        return out

    # ---- E in theta coordinates ---------------------------------------------
    theta = [monomial(0)] + [s_add(monomial(b * m), monomial(-b * m)) for b in range(1, k)]

    def iota(x):  # E -> S
        out = [0] * s
        for b in range(k):
            out = s_add(out, s_scale(x[b], theta[b]))
        return out

    def coords(y):  # inverse of iota on F_S
        x = [y[0]] + [y[b * m] for b in range(1, k)]
        assert iota(x) == y, "element is not in the subfield"
        return x

    def e_mul(a, b):
        return coords(s_mul(iota(a), iota(b)))

    def e_add(a, b):
        return [(x + y) % q for x, y in zip(a, b)]

    def e_sub(a, b):
        return [(x - y) % q for x, y in zip(a, b)]

    def e_scale(c, a):
        return [(c * x) % q for x in a]

    E0 = [0] * k
    E1 = [1] + [0] * (k - 1)

    def e_pow(a, n):
        r, base = E1, a
        while n:
            if n & 1:
                r = e_mul(r, base)
            base = e_mul(base, base)
            n >>= 1
        return r

    def frob(a, r=1):  # sigma^r, r may be negative
        r %= k
        for _ in range(r):
            a = e_pow(a, q)
        return a

    def e_rand():
        return [rnd.randrange(q) for _ in range(k)]

    def e_sum(xs):
        out = E0
        for x in xs:
            out = e_add(out, x)
        return out

    def e_inv(a):
        return e_pow(a, q ** k - 2)

    theta_e = [[1 if i == b else 0 for i in range(k)] for b in range(k)]
    # field sanity: Frobenius has order exactly k on theta_1 (so F_S is a field of degree k)
    if k > 1:
        orbit = [frob(theta_e[1], r) for r in range(k)]
        assert len({tuple(o) for o in orbit}) == k, "F_S is not a degree-k field"
    assert frob(theta_e[1 % k], k) == theta_e[1 % k]

    def trace(a):
        t = e_sum(frob(a, r) for r in range(k))
        assert t[1:] == [0] * (k - 1)
        return t[0]

    # Gram matrix diag(k, 2k, ..., 2k)
    for a, b in itertools.product(range(k), repeat=2):
        expect = 0 if a != b else (k if a == 0 else 2 * k)
        assert trace(e_mul(theta_e[a], theta_e[b])) == expect % q
    dual = [e_scale(inv(k), theta_e[0])] + [e_scale(inv(2 * k), theta_e[b]) for b in range(1, k)]

    # ---- P : S -> E ----------------------------------------------------------
    def P(y):
        out = E0
        for b in range(k):
            out = e_add(out, e_scale(s_mul(theta[b], y)[0], dual[b]))
        return out

    # closed form of P on monomials
    for j in range(s):
        expect = E0
        if j == 0:
            expect = dual[0]
        for b in range(1, k):
            if j == b * m:
                expect = dual[b]
            if j == s - b * m:
                expect = e_scale(q - 1, dual[b])
        assert P(monomial(j)) == expect
    # E-linearity and trace identity
    for _ in range(5):
        y = [rnd.randrange(q) for _ in range(s)]
        x = e_rand()
        assert P(s_mul(iota(x), y)) == e_mul(x, P(y))
        assert trace(P(y)) == y[0]

    # ---- evaluation: polynomials in E[Y], coefficient lists of E -------------
    def ev_poly_K(p, alpha):  # K-coefficient poly at alpha in E
        out, pw = E0, E1
        for c in p:
            out = e_add(out, e_scale(c, pw))
            pw = e_mul(pw, alpha)
        return out

    # ---- basis weights -------------------------------------------------------
    def eq_table(point):
        tab = [E1]
        for r in point:  # little-endian bits
            one_minus = e_sub(E1, r)
            tab = [e_mul(t, one_minus) for t in tab] + [e_mul(t, r) for t in tab]
        return tab

    def mono_table(point):
        tab = [E1]
        for r in point:
            tab = tab + [e_mul(t, r) for t in tab]
        return tab

    def conj_point(point, r):
        return [frob(x, r) for x in point]

    tbl = eq_table if basis == "lagrange" else mono_table
    log = lambda n: n.bit_length() - 1
    r_M = [e_rand() for _ in range(log(n_pos))]
    r_pack = [e_rand() for _ in range(log(rho))]
    r_tail = [e_rand() for _ in range(log(s))]
    r_B = [e_rand() for _ in range(log(n_blk))]

    # witness f[i][x][a][j] in K
    f = [[[[rnd.randrange(q) for _ in range(s)] for _ in range(rho)] for _ in range(n_pos)] for _ in range(n_blk)]

    wM, wP, wT, wB = tbl(r_M), tbl(r_pack), tbl(r_tail), tbl(r_B)

    # existing partial p_i in C = E[Y]/(Y^s+1): list of s elements of E
    def L_existing(block):
        out = [E0] * s
        for x in range(n_pos):
            for a in range(rho):
                w = e_mul(wM[x], wP[a])
                for j in range(s):
                    out[j] = e_add(out[j], e_scale(block[x][a][j], w))
        return out

    p = [L_existing(f[i]) for i in range(n_blk)]
    u = wB  # single claim, batching weight 1
    v = e_sum(e_mul(u[i], e_mul(wT[j], p[i][j])) for i in range(n_blk) for j in range(s))

    # ---- branch tail functionals omega_r(j) = P(V_r Y^j) ---------------------
    def omega(r):
        wt = tbl(conj_point(r_tail, -r))
        V = [0] * s
        for j in range(s):
            V = s_add(V, s_mul(iota(wt[j]), monomial(-j)))
        direct = [P(s_mul(V, monomial(j))) for j in range(s)]
        # closed form with negacyclic taps
        def tap(idx):
            sign = 1
            while idx < 0:
                idx += s
                sign = -sign
            while idx >= s:
                idx -= s
                sign = -sign
            return e_scale(sign % q, wt[idx])
        closed = []
        for j in range(s):
            acc = e_mul(dual[0], wt[j])
            for b in range(1, k):
                acc = e_add(acc, e_mul(dual[b], e_add(tap(j - b * m), tap(j + b * m))))
            closed.append(acc)
        assert direct == closed
        return direct

    om = [omega(r) for r in range(k)]

    # ---- table G[a][b] --------------------------------------------------------
    G = [[e_sum(e_mul(frob(u[i], -b), e_mul(om[b][j], frob(p[i][j], -a)))
                for i in range(n_blk) for j in range(s)) for b in range(k)] for a in range(k)]
    assert e_sum(frob(G[r][r], r) for r in range(k)) == v, "trace split fails"

    # ---- binary-tree collapse -------------------------------------------------
    rounds = log(k)
    A = [G[r][r] for r in range(k)]
    sent = A[:-1]
    # verifier reconstructs the last diagonal value
    last = frob(e_sub(v, e_sum(frob(sent[r], r) for r in range(k - 1))), -(k - 1))
    assert last == A[-1]
    claims = sent + [last]
    gamma = [E1] * k  # gamma_r, built up per round
    # node j at a round is a linear combination of branches; track its coefficient vector
    nodes = [[E1 if r == j else E0 for r in range(k)] for j in range(k)]

    def bil(na, nb):  # B(functional node na, weight node nb)
        return e_sum(e_mul(e_mul(na[a], nb[b]), G[a][b]) for a in range(k) for b in range(k))

    n_msgs = k - 1
    for ell in range(rounds):
        cross = [e_add(bil(nodes[2 * j], nodes[2 * j + 1]), bil(nodes[2 * j + 1], nodes[2 * j]))
                 for j in range(len(nodes) // 2)]
        n_msgs += len(cross)
        t = e_rand()
        claims = [e_add(claims[2 * j], e_add(e_mul(t, cross[j]), e_mul(e_mul(t, t), claims[2 * j + 1])))
                  for j in range(len(nodes) // 2)]
        nodes = [[e_add(x, e_mul(t, y)) for x, y in zip(nodes[2 * j], nodes[2 * j + 1])]
                 for j in range(len(nodes) // 2)]
    assert n_msgs == 2 * (k - 1)
    gamma = nodes[0]
    v_star = claims[0]
    assert v_star == bil(gamma, gamma)

    def T_gamma(x):
        return e_sum(e_mul(gamma[r], frob(x, -r)) for r in range(k))

    # ---- collapsed partial e_i in S and scalar row ----------------------------
    def collapse_C(pc):  # C -> S
        out = [0] * s
        for j in range(s):
            out = s_add(out, s_mul(iota(T_gamma(pc[j])), monomial(j)))
        return out

    e = [collapse_C(p[i]) for i in range(n_blk)]
    lam = [[T_gamma(e_mul(wM[x], wP[a])) for a in range(rho)] for x in range(n_pos)]
    # the same partial computed from the witness with subfield-embedded weights
    for i in range(n_blk):
        acc = [0] * s
        for x in range(n_pos):
            for a in range(rho):
                acc = s_add(acc, s_mul(iota(lam[x][a]), f[i][x][a]))
        assert acc == e[i]
    # scalar opening row: k rank-one terms over (block) x (j)
    lhs = e_sum(e_scale(e[i][j], e_mul(e_mul(gamma[r], frob(u[i], -r)), om[r][j]))
                for i in range(n_blk) for j in range(s) for r in range(k))
    assert lhs == v_star, "scalar opening row fails"

    # ---- fold: subring challenges, S-linearity, quotient, ring switch ---------
    c = [[rnd.choice([0, 0, 1, q - 1, 2, q - 2]) for _ in range(s)] for _ in range(n_blk)]
    Z = [[[0] * s for _ in range(rho)] for _ in range(n_pos)]
    for i in range(n_blk):
        for x in range(n_pos):
            for a in range(rho):
                Z[x][a] = s_add(Z[x][a], s_mul(c[i], f[i][x][a]))
    # check against direct multiplication in R = K[X]/(X^d+1) with Y -> X^rho
    d = rho * s
    def r_mul(a, b):
        out = [0] * d
        for i2, x2 in enumerate(a):
            if x2:
                for j2, y2 in enumerate(b):
                    idx = i2 + j2
                    sign = 1
                    if idx >= d:
                        idx -= d
                        sign = -1
                    out[idx] = (out[idx] + sign * x2 * y2) % q
        return out
    for x in range(n_pos):
        acc = [0] * d
        for i in range(n_blk):
            Fx = [0] * d
            for a in range(rho):
                for j in range(s):
                    Fx[a + rho * j] = f[i][x][a][j]
            cemb = [0] * d
            for j in range(s):
                cemb[rho * j] = c[i][j]
            acc = [(p1 + p2) % q for p1, p2 in zip(acc, r_mul(cemb, Fx))]
        for a in range(rho):
            assert [acc[a + rho * j] for j in range(s)] == Z[x][a]

    # consistency in S
    lhs_S = [0] * s
    for x in range(n_pos):
        for a in range(rho):
            lhs_S = s_add(lhs_S, s_mul(iota(lam[x][a]), Z[x][a]))
    rhs_S = [0] * s
    for i in range(n_blk):
        rhs_S = s_add(rhs_S, s_mul(c[i], e[i]))
    assert lhs_S == rhs_S, "consistency in S fails"

    # quotient over K[Y]: N = sum c_i e_i - sum iota(lam) Z = (Y^s+1) Q
    N = [0] * (2 * s - 1)
    for i in range(n_blk):
        N = [(x1 + y1) % q for x1, y1 in zip(N, poly_mul(c[i], e[i]))]
    for x in range(n_pos):
        for a in range(rho):
            N = [(x1 - y1) % q for x1, y1 in zip(N, poly_mul(iota(lam[x][a]), Z[x][a]))]
    Q = N[s:] + [0]
    assert len(Q) == s
    assert [(Q[i] if i < s else 0) + (Q[i - s] if i >= s else 0) for i in range(2 * s - 1)] == \
           [n % q for n in N] or all(
               (N[i] - (Q[i] if i < s else 0) - (Q[i - s] if i >= s else 0)) % q == 0 for i in range(2 * s - 1))
    # cheap construction of the second quotient term from the existing contraction L(Z)
    LZ = [E0] * s
    for x in range(n_pos):
        for a in range(rho):
            w = e_mul(wM[x], wP[a])
            for j in range(s):
                LZ[j] = e_add(LZ[j], e_scale(Z[x][a][j], w))
    TLZ = [T_gamma(LZ[j]) for j in range(s)]
    second = [0] * (2 * s - 1)
    for b in range(k):
        pib = [TLZ[j][b] for j in range(s)]
        second = [(x1 + y1) % q for x1, y1 in zip(second, poly_mul(theta[b], pib))]
    direct_second = [0] * (2 * s - 1)
    for x in range(n_pos):
        for a in range(rho):
            direct_second = [(x1 + y1) % q for x1, y1 in zip(direct_second, poly_mul(iota(lam[x][a]), Z[x][a]))]
    assert second == direct_second

    # ring switch at alpha in E with k structured z terms
    alpha = e_rand()
    apow = [E1]
    for _ in range(2 * s):
        apow.append(e_mul(apow[-1], alpha))
    theta_at = [ev_poly_K(theta[b], alpha) for b in range(k)]

    def Psi(x):  # x in E -> iota(x)(alpha)
        return e_sum(e_scale(x[b], theta_at[b]) for b in range(k))

    # coefficients C_qq with Psi(T_gamma(x)) = sum_qq C_qq sigma^qq(x)
    Cq = [e_sum(e_mul(Psi(T_gamma(theta_e[n])), frob(dual[n], qq)) for n in range(k)) for qq in range(k)]
    for _ in range(4):
        x = e_rand()
        assert Psi(T_gamma(x)) == e_sum(e_mul(Cq[qq], frob(x, qq)) for qq in range(k))
    # second closed form: C_qq = sum_r psi_{qq+r} sigma^{qq+r}(gamma_r)
    psi = [e_sum(e_mul(theta_at[b], frob(dual[b], qq)) for b in range(k)) for qq in range(k)]
    Cq2 = [e_sum(e_mul(psi[(qq + r) % k], frob(gamma[r], qq + r)) for r in range(k)) for qq in range(k)]
    assert Cq == Cq2

    z_term = E0
    for qq in range(k):
        wMq, wPq = tbl(conj_point(r_M, qq)), tbl(conj_point(r_pack, qq))
        inner = E0
        for x in range(n_pos):
            for a in range(rho):
                w = e_mul(wMq[x], wPq[a])
                zx = ev_poly_K(Z[x][a], alpha)
                inner = e_add(inner, e_mul(w, zx))
        z_term = e_add(z_term, e_mul(Cq[qq], inner))
    ce_term = e_sum(e_mul(ev_poly_K(c[i], alpha), ev_poly_K(e[i], alpha)) for i in range(n_blk))
    q_term = e_mul(e_add(apow[s], E1), ev_poly_K(Q, alpha))
    assert e_sub(e_sub(ce_term, z_term), q_term) == E0, "ring-switch identity fails"
    return True


if __name__ == "__main__":
    cases = [
        (13, 2, 8, 1, 2, 2), (13, 2, 8, 2, 2, 4), (29, 2, 16, 4, 2, 2),
        (13, 4, 8, 1, 2, 2), (13, 4, 16, 2, 2, 2), (37, 4, 16, 1, 4, 2),
        (13, 8, 16, 2, 2, 2), (5, 2, 8, 2, 2, 2),
    ]
    for idx, (q, k, s, rho, n_pos, n_blk) in enumerate(cases):
        for basis in ("lagrange", "monomial"):
            for seed in range(2):
                run(q, k, s, rho, n_pos, n_blk, 1000 * idx + seed, basis)
        print(f"ok q={q} k={k} s={s} stride={rho} positions={n_pos} blocks={n_blk}")
    print("all identities hold")
