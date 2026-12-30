"""Numeric check of the identities in specs/galois-collapsed-packing.md.

Small parameters only, one group. E is realised as the subfield
K[Y^m + Y^-m] of S = K[Y]/(Y^s + 1), so an element of E is the vector of its k
coordinates in the basis theta_0..theta_{k-1} and iota maps coordinates to a
polynomial. Run: python3 specs/evidence/galois-collapsed-packing/collapse_check.py
"""
import itertools
import random


def run(q, k, s, rho, n_pos, n_blk, n_claims, seed, basis):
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

    def poly_add(a, b, sign=1):
        return [(x + sign * y) % q for x, y in zip(a, b)]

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

    def coords(y):  # inverse of iota on its image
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
    # multiplication by a basis element has at most two nonzero entries per column
    for b1 in range(k):
        for b2 in range(k):
            unit1 = [1 if i == b1 else 0 for i in range(k)]
            unit2 = [1 if i == b2 else 0 for i in range(k)]
            assert sum(1 for c in e_mul(unit1, unit2) if c) <= 2

    def e_pow(a, n):
        r, base = E1, a
        while n:
            if n & 1:
                r = e_mul(r, base)
            base = e_mul(base, base)
            n >>= 1
        return r

    def e_rand():
        return [rnd.randrange(q) for _ in range(k)]

    def e_sum(xs):
        out = E0
        for x in xs:
            out = e_add(out, x)
        return out

    theta_e = [[1 if i == b else 0 for i in range(k)] for b in range(k)]

    # The image of iota is a field of degree exactly k. The check uses plain
    # q-th powers, with no reduction of the exponent count modulo k.
    def frob_raw(a, n):
        for _ in range(n):
            a = e_pow(a, q)
        return a

    for x in [e_rand() for _ in range(3)] + theta_e:
        assert frob_raw(x, k) == x, "sigma^k is not the identity"
    if k > 1:
        orbit = [frob_raw(theta_e[1], r) for r in range(k)]
        assert len({tuple(o) for o in orbit}) == k, "sigma has order below k"
        # sigma is a signed permutation of the theta basis that fixes theta_0
        for b in range(k):
            img = frob_raw(theta_e[b], 1)
            assert sorted(img) in ([0] * (k - 1) + [1], [0] * (k - 1) + [q - 1])
        assert frob_raw(theta_e[0], 1) == theta_e[0]

    def frob(a, r=1):  # sigma^r, r may be negative; valid because sigma^k = id
        return frob_raw(a, r % k)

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
    # E-linearity, trace identity, and the normalization P(iota(x)) = x / k
    for _ in range(5):
        y = [rnd.randrange(q) for _ in range(s)]
        x = e_rand()
        assert P(s_mul(iota(x), y)) == e_mul(x, P(y))
        assert trace(P(y)) == y[0]
        assert P(iota(x)) == e_scale(inv(k), x)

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

    # pairs i = claim * n_blk + block; witness f[i][x][a][j] in K
    n_pairs = n_claims * n_blk
    f = [[[[rnd.randrange(q) for _ in range(s)] for _ in range(rho)] for _ in range(n_pos)]
         for _ in range(n_pairs)]

    wM, wP, wT, wB = tbl(r_M), tbl(r_pack), tbl(r_tail), tbl(r_B)

    # uncollapsed partial p_i in E[Y]/(Y^s+1): list of s elements of E
    def L_existing(block):
        out = [E0] * s
        for x in range(n_pos):
            for a in range(rho):
                w = e_mul(wM[x], wP[a])
                for j in range(s):
                    out[j] = e_add(out[j], e_scale(block[x][a][j], w))
        return out

    p = [L_existing(f[i]) for i in range(n_pairs)]
    # claim batching coefficients gamma_claim, drawn before the collapse
    # a fold with a single claim draws nothing and uses the coefficient 1
    g_claim = [E1] if n_claims == 1 else [e_rand() for _ in range(n_claims)]
    u = [e_mul(g_claim[i // n_blk], wB[i % n_blk]) for i in range(n_pairs)]
    v_claims = [e_sum(e_mul(wB[blk], e_mul(wT[j], p[cl * n_blk + blk][j]))
                      for blk in range(n_blk) for j in range(s)) for cl in range(n_claims)]
    v = e_sum(e_mul(g_claim[cl], v_claims[cl]) for cl in range(n_claims))

    # ---- branch tail functionals omega_r(j) = P(V_r Y^j) ---------------------
    def omega(r):
        wt = tbl(conj_point(r_tail, -r))
        V = [0] * s
        for j in range(s):
            V = s_add(V, s_mul(iota(wt[j]), monomial(-j)))
        direct = [P(s_mul(V, monomial(j))) for j in range(s)]

        def tap(idx):  # negacyclic extension of the tail weights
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

    # ---- branch table M[a][b] = <lambda^(a), U^(b)> ---------------------------
    # by definition, through the form P( sum_i U_i * sum_(x,a) iota(lambda) F )
    def form(branch_l, branch_u):
        wMl, wPl = tbl(conj_point(r_M, -branch_l)), tbl(conj_point(r_pack, -branch_l))
        wtu = tbl(conj_point(r_tail, -branch_u))
        V = [0] * s
        for j in range(s):
            V = s_add(V, s_mul(iota(wtu[j]), monomial(-j)))
        acc = [0] * s
        for i in range(n_pairs):
            inner = [0] * s
            for x in range(n_pos):
                for a in range(rho):
                    inner = s_add(inner, s_mul(iota(e_mul(wMl[x], wPl[a])), f[i][x][a]))
            acc = s_add(acc, s_mul(s_mul(iota(frob(u[i], -branch_u)), V), inner))
        return P(acc)

    M = [[form(a, b) for b in range(k)] for a in range(k)]
    # the same table from the block contractions D_d of the uncollapsed partials
    D = [[e_sum(e_mul(frob(u[i], d), p[i][j]) for i in range(n_pairs)) for j in range(s)]
         for d in range(k)]
    for a in range(k):
        for b in range(k):
            assert M[a][b] == e_sum(e_mul(om[b][j], frob(D[(a - b) % k][j], -a)) for j in range(s))
    assert e_sum(frob(M[r][r], r) for r in range(k)) == v, "trace split fails"

    # ---- one-round collapse ---------------------------------------------------
    # Nodes t_n = n in the prime field, 0 <= n <= 2k - 2. L_r is the Lagrange
    # basis over t_0..t_(k-1). H(T) = <sum_r L_r(T) lambda^(r), sum_r L_r(T) U^(r)>
    # has degree at most 2k - 2 and H(t_r) = M[r][r].
    assert q > 2 * k - 2

    def const(c):
        return e_scale(c % q, E1)

    def lagrange(count, n, t):  # basis polynomial n over nodes 0..count-1, at t in E
        num, den = E1, 1
        for other in range(count):
            if other != n:
                num = e_mul(num, e_sub(t, const(other)))
                den = den * (n - other) % q
        return e_scale(pow(den, q - 2, q), num)

    def branch_coefficients(t):
        return [lagrange(k, r, t) for r in range(k)]

    def bil(na, nb):  # form of (functional node na, weight node nb)
        return e_sum(e_mul(e_mul(na[a], nb[b]), M[a][b]) for a in range(k) for b in range(k))

    def H(t):
        node = branch_coefficients(t)
        return bil(node, node)

    A = [M[r][r] for r in range(k)]
    assert all(H(const(r)) == A[r] for r in range(k))
    diagonal = A[:-1]                                   # sent
    extra = [H(const(n)) for n in range(k, 2 * k - 1)]  # sent
    assert len(diagonal) + len(extra) == 2 * (k - 1)
    # the prover's formula for the extra evaluations, with prime-field constants
    for n in range(k, 2 * k - 1):
        consts = [coords(iota(lagrange(k, r, const(n))))[0] for r in range(k)]
        assert all(lagrange(k, r, const(n)) == const(consts[r]) for r in range(k))
        assert extra[n - k] == e_sum(e_scale(consts[a] * consts[b] % q, M[a][b])
                                     for a in range(k) for b in range(k))
    # verifier: derive the last diagonal value, then interpolate at tau
    last = frob(e_sub(v, e_sum(frob(diagonal[r], r) for r in range(k - 1))), -(k - 1))
    assert last == A[-1]
    values = diagonal + [last] + extra
    tau = e_rand()
    v_star = e_sum(e_mul(lagrange(2 * k - 1, n, tau), values[n]) for n in range(2 * k - 1))
    kappa = branch_coefficients(tau)
    assert v_star == bil(kappa, kappa), "collapse interpolation fails"
    # a challenge that equals a node needs no special case
    for n in range(2 * k - 1):
        at_node = e_sum(e_mul(lagrange(2 * k - 1, i, const(n)), values[i]) for i in range(2 * k - 1))
        assert at_node == values[n]
    # a wrong value a_0 + 1: the difference of the interpolants is the basis
    # polynomial of node 0 over all 2k - 1 nodes, which has degree 2k - 2 and
    # vanishes exactly at the other 2k - 2 nodes. So the wrong interpolant
    # agrees with H at a challenge if and only if the challenge is one of them.
    wrong = list(values)
    wrong[0] = e_add(wrong[0], E1)
    other_nodes = [const(n) for n in range(1, 2 * k - 1)]
    for t in other_nodes + [const(0)] + [e_rand() for _ in range(4 * k)]:
        lhs = e_sum(e_mul(lagrange(2 * k - 1, n, t), wrong[n]) for n in range(2 * k - 1))
        assert (lhs == H(t)) == (t in other_nodes)

    def T_kappa(x):
        return e_sum(e_mul(kappa[r], frob(x, -r)) for r in range(k))

    # ---- collapsed partial e_i in S and scalar row ----------------------------
    def collapse_C(pc):  # E[Y]/(Y^s+1) -> S
        out = [0] * s
        for j in range(s):
            out = s_add(out, s_mul(iota(T_kappa(pc[j])), monomial(j)))
        return out

    e = [collapse_C(p[i]) for i in range(n_pairs)]
    lam = [[T_kappa(e_mul(wM[x], wP[a])) for a in range(rho)] for x in range(n_pos)]
    # the same partial computed from the witness with subfield-embedded weights
    for i in range(n_pairs):
        acc = [0] * s
        for x in range(n_pos):
            for a in range(rho):
                acc = s_add(acc, s_mul(iota(lam[x][a]), f[i][x][a]))
        assert acc == e[i]
    # scalar opening row with the weight Omega(i, j) of the spec
    wB_conj = [tbl(conj_point(r_B, -r)) for r in range(k)]

    def Omega(i, j):
        return e_sum(e_mul(e_mul(kappa[r], frob(g_claim[i // n_blk], -r)),
                           e_mul(wB_conj[r][i % n_blk], om[r][j])) for r in range(k))

    lhs = e_sum(e_scale(e[i][j], Omega(i, j)) for i in range(n_pairs) for j in range(s))
    assert lhs == v_star, "scalar opening row fails"

    # ---- fold: subring challenges, S-linearity, quotient, ring switch ---------
    c = [[rnd.choice([0, 0, 1, q - 1, 2, q - 2]) for _ in range(s)] for _ in range(n_pairs)]
    Z = [[[0] * s for _ in range(rho)] for _ in range(n_pos)]
    for i in range(n_pairs):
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
        for i in range(n_pairs):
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
    for i in range(n_pairs):
        rhs_S = s_add(rhs_S, s_mul(c[i], e[i]))
    assert lhs_S == rhs_S, "consistency in S fails"

    # quotient over K[Y]: N = sum c_i e_i - sum iota(lam) Z = (Y^s+1) Q
    first = [0] * (2 * s - 1)
    for i in range(n_pairs):
        first = poly_add(first, poly_mul(c[i], e[i]))
    direct_second = [0] * (2 * s - 1)
    for x in range(n_pos):
        for a in range(rho):
            direct_second = poly_add(direct_second, poly_mul(iota(lam[x][a]), Z[x][a]))
    N = poly_add(first, direct_second, -1)
    Q = N[s:] + [0]  # degree at most s - 2, stored in s coordinates
    assert len(Q) == s and Q[s - 1] == 0
    assert N == poly_mul(Q, [1] + [0] * (s - 1) + [1])[: 2 * s - 1]
    assert Q == poly_add(first[s:] + [0], direct_second[s:] + [0], -1)

    # second quotient term from the reduced uncollapsed fold product
    # p_Z = sum_i c_i p_i in E[Y]/(Y^s+1), with no pass over the witness
    pZ = [E0] * s
    for i in range(n_pairs):
        for j1, cj in enumerate(c[i]):
            if cj:
                for j2 in range(s):
                    idx, sign = j1 + j2, 1
                    if idx >= s:
                        idx, sign = idx - s, -1
                    pZ[idx] = e_add(pZ[idx], e_scale(sign * cj, p[i][j2]))
    LZ = [E0] * s  # the same contraction computed from the folded witness
    for x in range(n_pos):
        for a in range(rho):
            w = e_mul(wM[x], wP[a])
            for j in range(s):
                LZ[j] = e_add(LZ[j], e_scale(Z[x][a][j], w))
    assert pZ == LZ
    TpZ = [T_kappa(pZ[j]) for j in range(s)]
    second = [0] * (2 * s - 1)
    for b in range(k):
        pib = [TpZ[j][b] for j in range(s)]
        second = poly_add(second, poly_mul(theta[b], pib))
    assert second == direct_second

    # ring switch at alpha in E with k structured z terms
    alpha = e_rand()
    apow = [E1]
    for _ in range(2 * s):
        apow.append(e_mul(apow[-1], alpha))
    # theta_0(alpha) = 1; theta_b(alpha) = alpha^(b m) - alpha^(s - b m) for b >= 1
    theta_at = [E1] + [e_sub(apow[b * m], apow[s - b * m]) for b in range(1, k)]
    assert theta_at == [ev_poly_K(theta[b], alpha) for b in range(k)]

    def Psi(x):  # x in E -> iota(x)(alpha)
        return e_sum(e_scale(x[b], theta_at[b]) for b in range(k))

    for _ in range(3):
        x = e_rand()
        assert Psi(x) == ev_poly_K(iota(x), alpha)

    # coefficients C_d with Psi(T_kappa(x)) = sum_d C_d sigma^d(x)
    C = [e_sum(e_mul(Psi(T_kappa(theta_e[n])), frob(dual[n], dd)) for n in range(k)) for dd in range(k)]
    for _ in range(4):
        x = e_rand()
        assert Psi(T_kappa(x)) == e_sum(e_mul(C[dd], frob(x, dd)) for dd in range(k))
    # closed form: C_d = sum_r psi_{d+r} sigma^{d+r}(kappa_r)
    psi = [e_sum(e_mul(theta_at[b], frob(dual[b], dd)) for b in range(k)) for dd in range(k)]
    C2 = [e_sum(e_mul(psi[(dd + r) % k], frob(kappa[r], dd + r)) for r in range(k)) for dd in range(k)]
    assert C == C2

    # the signed consistency row: partial openings - z term - quotient term = 0
    z_term = E0
    for dd in range(k):
        wMd, wPd = tbl(conj_point(r_M, dd)), tbl(conj_point(r_pack, dd))
        inner = E0
        for x in range(n_pos):
            for a in range(rho):
                w = e_mul(wMd[x], wPd[a])
                zx = ev_poly_K(Z[x][a], alpha)
                inner = e_add(inner, e_mul(w, zx))
        z_term = e_add(z_term, e_mul(C[dd], inner))
    ce_term = e_sum(e_mul(ev_poly_K(c[i], alpha), ev_poly_K(e[i], alpha)) for i in range(n_pairs))
    q_term = e_mul(e_add(apow[s], E1), ev_poly_K(Q, alpha))
    assert e_sub(e_sub(ce_term, z_term), q_term) == E0, "ring-switch identity fails"

    # ---- reduced evaluation: the consistency row without a quotient -----------
    def mu(tt):  # (Y^t mod (Y^s + 1))(alpha) for 0 <= t < 2s
        return apow[tt] if tt < s else e_scale(q - 1, apow[tt - s])

    def kernel(A, j):  # residue kernel of A in S at alpha, from its definition
        return ev_poly_K(s_mul(A, monomial(j)), alpha)

    for j in range(s):
        assert kernel(monomial(0), j) == apow[j]
    # Theta_b(j) is the residue kernel of iota(theta_b)
    Theta = [[apow[j] for j in range(s)]]
    for b in range(1, k):
        Theta.append([e_sub(mu(b * m + j), mu(s - b * m + j)) for j in range(s)])
    for b in range(k):
        for j in range(s):
            assert Theta[b][j] == kernel(theta[b], j)
    # C_d(j) = sum_r psi_(d+r)(j) sigma^(d+r)(kappa_r), psi_d(j) = sum_b Theta_b(j) sigma^d(dual_b)
    psi_j = [[e_sum(e_mul(Theta[b][j], frob(dual[b], dd)) for b in range(k)) for j in range(s)]
             for dd in range(k)]
    C_j = [[e_sum(e_mul(psi_j[(dd + r) % k][j], frob(kappa[r], dd + r)) for r in range(k))
            for j in range(s)] for dd in range(k)]
    # where nothing wraps the weight is the quotient-lift one
    assert [C_j[dd][0] for dd in range(k)] == C
    # C_d(j) = alpha^(j_lo) Gamma_d[j_hi] with j = j_lo + m j_hi
    for dd in range(k):
        for j in range(s):
            assert C_j[dd][j] == e_mul(apow[j % m], C_j[dd][j - j % m])
    # W_z^red(x, a, j) is the residue kernel of iota(lambda*_(x,a))
    conj_tables = [(tbl(conj_point(r_M, dd)), tbl(conj_point(r_pack, dd))) for dd in range(k)]

    def W_red(x, a, j):
        return e_sum(e_mul(C_j[dd][j], e_mul(conj_tables[dd][0][x], conj_tables[dd][1][a]))
                     for dd in range(k))

    for x in range(n_pos):
        for a in range(rho):
            for j in range(s):
                assert W_red(x, a, j) == kernel(iota(lam[x][a]), j)
    # the reduced consistency row: partial openings - z term = 0, no quotient
    red_e = e_sum(e_scale(e[i][j], kernel(c[i], j)) for i in range(n_pairs) for j in range(s))
    red_z = e_sum(e_scale(Z[x][a][j], W_red(x, a, j))
                  for x in range(n_pos) for a in range(rho) for j in range(s))
    assert red_e == red_z, "reduced consistency row fails"
    # an altered partial-opening coordinate breaks it for this alpha
    bad = e_add(red_e, kernel(c[0], 0))
    assert (bad == red_z) == (kernel(c[0], 0) == E0)
    # kernel of the embedded challenge c(X^rho) at dimension d = rho s:
    # kappa(a + rho j) = alpha^a * (kernel of c in S at alpha^rho)(j)
    alpha_rho = e_pow(alpha, rho)

    def ev_at(pp, point):
        out, pw = E0, E1
        for coeff in pp:
            out = e_add(out, e_scale(coeff, pw))
            pw = e_mul(pw, point)
        return out

    cemb0 = [0] * d
    for j in range(s):
        cemb0[rho * j] = c[0][j]
    for a in range(rho):
        for j in (0, 1, s - 1):
            shift = [0] * d
            shift[a + rho * j] = 1
            direct = ev_at(r_mul(cemb0, shift), alpha)
            in_S = ev_at(s_mul(c[0], monomial(j)), alpha_rho)
            assert direct == e_mul(apow[a], in_S)
    return True


if __name__ == "__main__":
    # (q, k, s, stride, positions per block, blocks per claim, claims)
    cases = [
        (13, 2, 8, 1, 2, 2, 1), (13, 2, 8, 2, 2, 4, 1), (29, 2, 16, 4, 2, 2, 2),
        (13, 4, 8, 1, 2, 2, 2), (13, 4, 16, 2, 2, 2, 1), (37, 4, 16, 1, 4, 2, 1),
        (29, 8, 16, 2, 2, 2, 1), (5, 2, 8, 2, 2, 2, 2),
    ]
    for idx, (q, k, s, rho, n_pos, n_blk, n_claims) in enumerate(cases):
        for basis in ("lagrange", "monomial"):
            for seed in range(2):
                run(q, k, s, rho, n_pos, n_blk, n_claims, 1000 * idx + seed, basis)
        print(f"ok q={q} k={k} s={s} stride={rho} positions={n_pos} blocks={n_blk} claims={n_claims}")
    print("all identities hold")
