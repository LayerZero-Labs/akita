# Terminal verification

The final fold ends the chain of recursive openings. Its input is the
preceding fold's witness-opening claim and a binding to that witness's inner
A images. The prover sends a small folded response and the verifier checks the
remaining relations directly.

The terminal reveals that response, the ring opening partials, and the inner
images. It does not send the complete original application table. These are
still witness-derived values, so this path provides no zero-knowledge
guarantee.

## Opening method and wire layout

The instance descriptor binds the terminal's `opening_method`. The method
determines how the predecessor encodes the witness, how the verifier
prepares its single opening claim, and how many coordinates the prover
sends per partial opening. Let $D=d_A$ be the A-ring dimension and $k$
the degree of the claim field over the base field.

| Method | Source at $k>1$ | Preparation at $k>1$ | Partial width |
| --- | --- | --- | --- |
| `EvaluationTrace` | Tensor | Extension-opening reduction | $D$ |
| `SubringCoefficientPacking` | Canonical coefficients | Galois collapse | $s$ |

For $k=1$ both methods use canonical coefficients and skip preparation.
For example, with three live blocks, $D=128$ and $s=64$, the packing
terminal sends 128 base-field coordinates for the first two partials
and a 32-byte digest of the third. Evaluation trace sends 256 coordinates
and a digest. Both methods use the same layout for the inner images.

## Evaluation trace

Start with one polynomial in one source group, one response chunk, and a
base-field opening over $R=F[X]/(X^D+1)$. Block $b$ has digit vector
$\mathbf s_b$, with positions $p$
and inner digits $a$. The public inner matrix is
$\mathbf A\in R^{n_A\times Lk_{\mathrm{in}}}$, where $L$ is the number
of positions and $k_{\mathrm{in}}$ the inner digit count. Its images are

$$
\mathbf t_b=\mathbf A\mathbf s_b.
\tag{1}
$$

The predecessor binds the canonical coefficients of every $\mathbf t_b$
but the last, and a digest of the last, before its ring-switch and sumcheck
challenges. The verifier retains that binding for the terminal. Thus the
prover cannot choose a new collection of inner images after seeing the
opening point handed to the terminal.

Let $Q_p$ be the position weights derived from that opening point, and
$G_a^{\mathrm{in}}$ the inner digit recomposition weights. The honest
prover computes one ring partial per block,

$$
E_b=\sum_{p,a}Q_pG_a^{\mathrm{in}}s_{b,p,a},
\tag{2}
$$

and binds the partials before sampling the terminal sparse challenges
$c_b\in R$. Its folded response is

$$
z_{p,a}=\sum_b c_b s_{b,p,a}.
\tag{3}
$$

The terminal response contains $\mathbf z$ and every $E_b$ and
$\mathbf t_b$ except those of the last live block, which the verifier
recomputes (see [Recompute the last block](#recompute-the-last-block)).
For $m$ live blocks, there are $m-1$ opening rings, $(m-1)n_A$
inner-image rings, and $Lk_{\mathrm{in}}$ response rings, all with $D$
coefficients, plus two 32-byte digests. The schedule fixes these counts,
including the convention for a partial final block.

The response uses recomposed ring values for $E_b$ and $\mathbf t_b$.
There is no need to commit their digits through another B or D matrix,
because the verifier reads them here.

### The two ring checks

The terminal physical relation contains

```text
consistency | A
```

The consistency check is

$$
\boxed{
\sum_b c_b E_b
=
\sum_{p,a}Q_pG_a^{\mathrm{in}}z_{p,a}.
}
\tag{4}
$$

Substituting (2) and (3) shows why it holds for an honest response. Both sides
are the same weighted sum of source digits. The A check is

$$
\boxed{
\mathbf A\mathbf z=\sum_b c_b\mathbf t_b.
}
\tag{5}
$$

For two blocks, the right side is
$c_0\mathbf t_0+c_1\mathbf t_1$. By (1), it equals
$\mathbf A(c_0\mathbf s_0+c_1\mathbf s_1)$, which is the left side by
(3). The same response $\mathbf z$ appears in both checks. Checking only
(4) would leave its connection to the inner commitment unverified; checking
only (5) would leave the opening partials unverified.

The verifier checks (4) and (5) in the native ring. There is no outer
commitment value, B block, D block, polynomial-modulus quotient sumcheck, or
Stage 1, Stage 2, or Stage 3 at this level.

### Scalar opening

The ring checks connect the response to the opening partials, but they have
not yet compared those partials with the incoming scalar claim. Let $B_b$
be the opening point's block weights and $I_\ell$ its coefficient weights.
These weights come from the query. They are different from the random fold
challenges $c_b$.

Writing $E_{b,\ell}$ for coefficient $\ell$ of $E_b$, the remaining
base-field check is

$$
v=\sum_b B_b\sum_{\ell=0}^{D-1}I_\ell E_{b,\ell}.
\tag{6}
$$

For a two-block example, first compute the coefficient pairings
$e_0=\sum_\ell I_\ell E_{0,\ell}$ and
$e_1=\sum_\ell I_\ell E_{1,\ell}$. The verifier checks
$B_0e_0+B_1e_1=v$. This is the original table evaluation regrouped by
block, as derived in
[field to ring reduction](../proving/field-ring-reduction.md).

For openings over a proper extension $E/F$, the terminal first replays
[extension-opening reduction](../proving/extension-opening-reduction.md).
It obtains a transformed opening point, a terminal claim $h$, and a known
factor $\theta$. The direct trace check then has the form

$$
h=\theta\sum_b B_b\,\operatorname{TraceOpen}(E_b).
\tag{7}
$$

Here $\operatorname{TraceOpen}$ recovers the extension-valued coefficient
pairing from the canonical subfield representation at the transformed point.
It is the extension version of the inner sum in (6). Position multiplication
in (4) uses the corresponding canonical ring multipliers.

The verifier computes these pairings in compact subfield coordinates. The
inverse subfield map checks the complete canonical image, so malformed
coordinates cannot be silently projected into a valid value. The preparation
also supports the scheduled opening basis.

## Subring coefficient packing

Write $S=F[Y]/(Y^s+1)$ and $\rho=D/s$. A coefficient at index
$u+\rho j$ in an A-ring element becomes coefficient $j$ in component
$u$ over $S$. Let $G$ recompose the inner digits at each position.
The prover and verifier derive each sparse challenge $c_b$ in $S$ from
the transcript. Both embed it as $\widehat c_b=c_b(X^\rho)$ in $R$.
The prover folds the raw digit vectors $\mathbf s_b$ into
$\mathbf z=\sum_b\widehat c_b\mathbf s_b$.

For $k>1$ the prover sends $2(k-1)$ extension elements. The verifier
uses the claimed value to complete the interpolation and samples one
collapse challenge. The [Galois collapse](../proving/root-fold-ring-switch.md)
gives a target $v^*$, position and component weights $\lambda^*_{p,u}$,
and scalar weights $\Omega(b,j)$. There is one claim, with coefficient
one and no batching challenge. The map $\iota$ embeds an extension
element into $S$.

The verifier checks three identities directly, using the same response
in the first two.

$$
\begin{aligned}
\mathbf A\mathbf z &= \sum_b \widehat c_b\mathbf t_b &&\text{in }R^{n_A},\\
\sum_{p,u}\iota(\lambda^*_{p,u})(G\mathbf z)_{p,u}
  &= \sum_b c_b E_b &&\text{in }S,\\
v^* &= \sum_b\sum_{j=0}^{s-1}\Omega(b,j)E_{b,j} &&\text{in the claim field}.
\end{aligned}
$$

Only the consistency check uses $G\mathbf z$. With two inner digits
per position, A takes $2L$ ring elements and $G\mathbf z$ has just $L$.
For $k=1$ the target is the original value, the position and component
weights are ordinary basis weights, and $\Omega(b,j)$ is the product of
the block and tail weights. The verifier includes the recovered partial
in the scalar sum. This method requires no ring switch, quotient,
sumcheck, or commitment to the partials.

## Response bounds and canonical decoding

Both opening methods require a short raw digit response. The schedule
selects one of two mutually exclusive admission routes:

- A Linf route carries a coefficient cap $B_z$. The verifier checks integer
  representatives with $\lVert\mathbf z\rVert_\infty\le B_z$.
- An L2 route carries no independent Linf cap. After checking the signed
  16 bit representation, canonical Golomb Rice encoding, and scheduled
  payload budget, the verifier checks the exact integer square sum

$$
\sum_{p,a,\ell}z_{p,a,\ell}^2\le B_{2,z}^2.
\tag{8}
$$

The right side is the schedule's squared-norm cap. This sum is not computed
modulo the base field.

Response coefficients use the schedule-selected Golomb Rice encoding. The
decoder checks the exact coordinate count, a bounded maximum quotient,
canonical zero padding in the final byte, and the absence of trailing bytes.
The maximum quotient is derived from $B_z$ on a Linf route and from the
signed 16 bit wire bound on an L2 route. Both routes enforce the scheduled
payload budget and reject values outside `[-32768,32767]` before ring
arithmetic. The signed 16 bit representation is not an independent
schedule-selected Linf security cap on an L2 route.

The prover may search over the bounded fold-response nonces to find a
response that satisfies these bounds. The verifier reconstructs the selected
challenge and checks the bounds itself. It does not trust the prover's
acceptance decision.

## Replay order

The verifier performs the terminal handoff in this order:

1. Check that the scheduled terminal geometry matches the remaining witness
   and that there is no deferred setup-prefix opening.
2. Absorb the incoming inner-image binding and check that the response's
   $\mathbf t_b$ coefficients match it exactly. The last block's digest was
   already absorbed by the predecessor.
3. Replay extension-opening reduction if required. Always absorb
   `TerminalPoint` and `TerminalOpening`. For packing at $k>1$, read
   `CollapseMessage` and derive `CollapseChallenge`.
4. Absorb `TerminalEFields` and `TerminalEDigest`, consume the
   fold-response nonce, and derive the sparse challenges. If the L2
   filter runs out of candidates, the prover counts a failed nonce attempt
   and the verifier rejects. Neither uses an unfiltered draw.
5. Absorb the remaining response bytes, decode $\mathbf z$, and check
   its bounds.
6. Recover the last $E_b$ and $\mathbf t_b$ from the ring relations,
   compare them with their digests, and check the scalar opening.

The predecessor's binding fixes $\mathbf t_b$ before the terminal query
is known, and step 4 fixes $E_b$ before $c_b$ is known. Both ordering
constraints matter to the reduction. Once these direct checks pass, there is
no further witness-opening claim.

## Sparse products and the A matrix

To evaluate the sums involving $c_b$, the verifier uses checked negacyclic
shifts. A challenge monomial $X^j$ shifts coefficients and changes the sign
of coefficients that wrap past $X^{D-1}$. It does not require a dense
quadratic ring product.

Challenge coefficients `1`, `-1`, `2`, and `-2` use addition,
subtraction, and doubling. Other admitted coefficients use exact field
scaling. These sparse products multiply the opening partials and inner images
on the left of (4) and right of (5).

The A relation multiplies the decoded response by the prepared public
matrix. The schedule audit selects an exact CRT and NTT capability before
proof replay. It uses the base prime profile when the signed accumulation
bound fits and adds the signed 16 bit tail only when required. A schedule
whose bound exceeds every supported exact profile is invalid.

Prepared matrix views are derived from the coefficient setup and are never
serialized. These execution choices compute the same relation (5).

## Recompute the last block

The verifier first checks that the last challenge is a unit in each
required ring. Let $C$ denote the consistency target computed from
$G\mathbf z$. For packing it solves

$$
E_{m-1}
=c_{m-1}^{-1}\Bigl(C-\sum_{b<m-1}c_bE_b\Bigr)\quad\text{in }S,
\qquad
\mathbf t_{m-1}
=\widehat c_{m-1}^{-1}\Bigl(
\mathbf A\mathbf z-\sum_{b<m-1}\widehat c_b\mathbf t_b
\Bigr)\quad\text{in }R^{n_A}.
\tag{10}
$$

For evaluation trace both equations use $R$, the same challenge, and
the consistency target from (4). Omitting the last blocks replaces
$s+n_A D$ base-field elements for packing, or $(1+n_A)D$ for evaluation
trace, with two 32-byte digests. With one live block both sums over
earlier blocks are empty. Both digests are still required.

The omitted values still have to be fixed before the challenges that test
them. An honest prover knows $\mathbf t_{m-1}$ before the predecessor's
challenges and $E_{m-1}$ before the $c_b$. The digests enforce this order:

- The predecessor sends the coefficients of every $\mathbf t_b$ but the
  last, followed by a digest of the last block's coefficients.
- The terminal prover sends every $E_b$ but the last, followed by a digest
  of the last, before the $c_b$ are sampled.

The verifier multiplies each candidate by its sparse challenge to recheck
the corresponding equation. It hashes each block's canonical coefficients
and compares the result with that block's own digest. It then checks the
scalar opening over all partials.

<a id="why-omitting-the-block-is-sound"></a>

### Soundness of the digest checks

Solving (10) alone would satisfy the two relations by construction.
The digest comparison carries the argument. It reduces
soundness to that of the *full-response protocol*, which sends the last
block as fields in place of each digest, in the classical random-oracle
model.

Model the digest as a random oracle $H$ with 256-bit output. The encoding of
a block is injective, since the field encoding is canonical and the schedule
fixes the block length. Take a prover that makes at most
$Q$ digest queries, counting the verifier's. When it sends a digest $d$,
one of two cases holds.

- It has already queried some block $x$ with $H(x)=d$. A reduction sends
  $x$ as the full message of the full-response protocol, at the same
  position. If the verifier later recovers $x'$ and accepts, then
  $H(x')=d=H(x)$. Thus $x'=x$ unless $H$ collides. The earlier block
  then satisfies the same checks as the recovered one.
- It has queried no preimage of $d$. To be accepted, a later query must
  hit $d$, and each fresh query does so with probability $2^{-256}$. This
  case covers a prover that sends a digest without knowing any opening.

There are two digests. A union bound over collisions and over hits on an
unopened digest gives

$$
\epsilon_{\text{digest}}
\le
\epsilon+\frac{\binom{Q}{2}+2Q}{2^{256}},
\tag{11}
$$

where $\epsilon$ is the soundness error of the full-response protocol with
the same parameters. Outside the bad event the reduction supplies the
same blocks at the same positions and sees the same challenge distribution.

Three points keep the argument exact:

- Each digest is absorbed where the full block was. The $\mathbf t$ digest
  precedes the predecessor's ring-switch and sumcheck challenges. The $E$
  digest precedes the terminal fold-response nonce and the $c_b$. The
  terminal does not absorb $\mathbf t_{m-1}$ again after recovering it,
  because the earlier digest already binds it in the same transcript.
- Statement (11) compares the two interactive protocols. A digest absorbs
  different bytes than a block does, so the Fiat-Shamir challenges differ
  from those of a full-response proof. Expanding a proof does not yield a
  full-response proof.
- The argument records the prover's oracle queries, so it is a classical
  one. This page makes no claim for a prover with quantum access to $H$.

Akita's security claim is about the Fiat-Shamir protocol, whose extractor
builds a tree of accepting transcripts that fork after shared prefixes
([security](../security.md)). Forks that share a prefix share its digests,
but each fork recovers its own block from its own challenges and response.
Two such forks recover the same block unless $H$ collides among the queries
made while the tree is built. Outside that event, the extractor for the
full-response protocol applies unchanged. The digest therefore adds a
collision term over all $H$ queries to the Fiat-Shamir bound. Bound (11) does
not carry over as written. A prover that restores state can expose a fresh
digest in every prefix it queries, so the hit term grows with the number of
$H$ queries times the number of digests exposed, not with $2Q$. Both terms
remain negligible at 256 bits.

### Invertibility of the last challenge

Every permitted terminal challenge is a unit. Recovery needs this fact
for a single challenge. The fold argument separately requires differences
of challenges to be units.

Let $n=s$ for packing and $n=D$ for evaluation trace. Every challenge
in the production Linf families and both filtered L2 families is a
nonzero polynomial $c$ of degree below $n$ with integer coefficients
of magnitude at most 2.

Write $h=2^{v_2(q-1)-1}$, where $v_2(q-1)$ counts the factors of two
in $q-1$. Each supported $n$ is a power of two divisible by $h$.

| Field | Modulus $q$ | $v_2(q-1)$ | $h$ | $(4h)^{h/2}$ |
| --- | --- | ---: | ---: | ---: |
| `fp32` | $2^{32}-99$ | 2 | 2 | $8$ |
| `fp64` | $2^{64}-59$ | 2 | 2 | $8$ |
| `fp128` | $2^{128}-1780711455$ | 5 | 16 | $2^{48}$ |
| test field | $2^{128}-275$ | 2 | 2 | $8$ |

Since $q\equiv 2h+1\pmod{4h}$, the
[ring factorization](../../foundations/rings-and-fields.md)
gives $h$ irreducible factors $Y^{n/h}-\omega$ of $Y^n+1$, one for
each root $\omega$ of $T^h+1$ in the base field. Write

$$
c(Y)=\sum_{j=0}^{n/h-1}Y^j p_j(Y^{n/h}),\qquad \deg p_j<h.
$$

If one factor divided $c$, every $p_j$ would vanish at its $\omega$.
Choose $p_j\ne 0$. Its integer resultant with $T^h+1$ is nonzero because
$\deg p_j<h$ and $T^h+1$ is irreducible over the rationals. The common
root modulo $q$ would make the resultant divisible by $q$.

Up to sign, the resultant is the determinant of multiplication by $p_j$
modulo $T^h+1$ in the power basis. Each column is a signed permutation
of its coefficient vector, with norm at most $2\sqrt h$. Hadamard's
inequality bounds the absolute determinant by $(4h)^{h/2}$. The table
shows that $(4h)^{h/2}<q$ for all four moduli. This rules out a common
factor.

For packing, $R$ is free over $S$ with basis $1,X,\ldots,X^{\rho-1}$.
An inverse in $S$ embeds into $R$. Conversely, if $c(X^\rho)$ has an
inverse in $R$, the coefficient of $1$ in that basis gives an inverse
of $c$ in $S$. Thus both recoveries have a unit challenge.

The verifier checks invertibility before either recovery and rejects a
missing inverse without retry. It computes the inverse recursively using
the product with the conjugate at $-X$, halving the degree at each step.
The sparse product check prevents a wrong inverse from justifying an
incorrect block.

In the code, `terminal_sent_blocks` in
`crates/akita-params/src/layout/tail_segments.rs` sets the layout,
`crates/akita-verifier/src/terminal/direct.rs` recovers the block, and
`crates/akita-algebra/src/ring/cyclotomic/inverse.rs` inverts the challenge.

## No-panic boundary and code map

The verifier validates payload lengths, ring dimensions, coordinate counts,
sparse support, NTT capability, and matrix ranges before the hot kernels index
prepared state. Malformed terminal bytes return `AkitaError` or
`SerializationError`.

- `crates/akita-verifier/src/fold/terminal.rs` checks the predecessor
  binding and replays the terminal transcript.
- `crates/akita-verifier/src/terminal/direct.rs` checks the
  decoded response norm, ring relations, and opening trace.
- `crates/akita-verifier/src/terminal/packing.rs` evaluates the packing
  consistency target and the scalar opening.
- `crates/akita-verifier/src/terminal/ntt.rs` evaluates the
  exact A product.
- `crates/akita-params/src/golomb_rice.rs` implements the codec and its
  canonical-decoding tests.
- `crates/akita-params/src/layout/tail_segments.rs` defines the response
  layout and transcript segments, and
  `crates/akita-types/src/proof/tail_segments.rs` defines the wire response.
- `crates/akita-types/src/field_reduction.rs` implements subfield recovery.
  `crates/akita-pcs/tests/transcript_hardening.rs` supplies end-to-end
  regression coverage for terminal binding and proof tampering.
