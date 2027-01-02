# Root fold and ring switching

One folding step builds a batched relation and switches it into the next ring
witness. The schedule also selects how each commitment group is opened.

## Subring coefficient packing

Each packing fold commits one partial opening per claim and live block.
Each partial and each group's consistency quotient have $s$ base-field
coordinates, where $s$ is the challenge subring dimension. For an extension
of degree $k>1$, a single interpolation challenge lets the prover reduce
the width before commitment. All groups in the fold share that challenge.

### Native geometry

Let $F$ be the base field and $E$ the opening field. For every extension
degree $k$, the schedule may use any registered challenge dimension $s$
that divides the A ring dimension $d_A$. The D ring dimension $d_D$ affects
the [layout of partials](#d-layout) without restricting the choice of $s$.

Put $\rho=d_A/s$ and $S=F[Y]/(Y^s+1)$. The map $Y\mapsto X^\rho$ embeds
$S$ in the A ring. For example, on fp32 with $k=4$, $d_A=128$ and $s=64$,
the stride is $2$ and the embedding sends $Y$ to $X^2$.
For a claim and block pair $i$ and position $x$, write

$$
F_{i,x}(X)=\sum_{a<\rho}X^a F_{i,x,a}(X^\rho),\qquad
F_{i,x,a}(Y)=\sum_{j<s} f_{i,x,a,j}Y^j.
$$

The physical index is $a+\rho j$. The opening point splits into packing,
tail, position, and block coordinates, in that order. With the selected
basis weights $w$, the prover computes

$$
\lambda_{x,a}=w(r_M,x)w(r_{\rm pack},a),\qquad
p_{i,j}=\sum_{x,a}\lambda_{x,a} f_{i,x,a,j}.
$$

### One packing fold in transcript order

For $k>1$ the prover and verifier first bind all commitments, points and
claimed values. They draw the evaluation batching coefficients $\gamma$
and form the batched target $v$. Write $u_i=\gamma_{\rm claim(i)}
w(r_B,{\rm block}(i))$.

Let $\sigma$ be Frobenius on $E$, $\iota:E\to S$ the subfield embedding
and $P:S\to E$ its trace adjoint. The two properties we need are
$P(\iota(x)y)=xP(y)$ and $\mathrm{Tr}(P(y))=y_0$.
For the Lagrange basis $L_r$ on $0,\ldots,k-1$, put

$$
T_t(x)=\sum_{r<k} L_r(t)\sigma^{-r}(x),\qquad
e_i(t)=\sum_j\iota(T_t(p_{i,j}))Y^j.
$$

The prover combines these partials with the tail weights to form

$$
V_r=\sum_j\iota(\sigma^{-r}(w(r_{\rm tail},j)))Y^{-j},\qquad
H(t)=\sum_{i,r}L_r(t)\sigma^{-r}(u_i)P(V_r e_i(t)).
$$

Each factor has degree at most $k-1$ in $t$. The identity
$v=\sum_{r<k}\sigma^r(H(r))$ determines the missing value $H(k-1)$.
The prover sends $H(0),\ldots,H(k-2)$ followed by
$H(k),\ldots,H(2k-2)$ as one private message. Both roles draw $\tau$
with proof of work and interpolate $v^*=H(\tau)$.

The prover commits the digits of $e_i=e_i(\tau)$. The temporary $p_i$
never enters the transcript. The scalar row checks the committed
coefficients against $v^*$ with weights

$$
\Omega(i,j)=\sum_{r<k}L_r(\tau)\sigma^{-r}(u_i)P(V_rY^j).
$$

For $k=1$, the prover commits $e_i=p_i$ before the batching draw. There
is no collapse message or challenge. The target is $v$ and the weight is
$u_i w(r_{\rm tail},j)$. In both cases the roles sample the fold
challenges $c_i$ after binding the payload.

### D layout

A D source unit holds $\max(s,d_D)$ coordinates per digit. It contains
$\max(s,d_D)/s$ block slots and spans $\max(s,d_D)/d_D$ ring elements.
Start a fresh unit at each claim and witness chunk boundary. For example,
with $s=64$ and $d_D=128$, two chunks of three blocks each need four
units per claim. The last slot of each chunk holds zeros. These slots
have zero scalar and consistency weights. The D rows and range check
still include them.

### The packing consistency quotient

Let $Z=G\hat{\mathbf z}$ denote the recomposed folded source and
$\lambda^*_{x,a}=T_\tau(\lambda_{x,a})$. For $k=1$ both $T_\tau$ and
$\iota$ are identities. Multiplying by $c_i(X^\rho)$ preserves the low
index $a$. Thus the two sums below agree in $S$. Using ordinary
polynomial representatives before reduction gives

$$
\sum_i c_i(Y)e_i(Y) -
\sum_{x,a}\iota(\lambda^*_{x,a})(Y) Z_{x,a}(Y)
=(Y^s+1)Q_{\rm pack}(Y).
\tag{1}
$$

In quotient-lift mode, the prover subtracts the high half of the second sum from the high
half of the first. The quotient occupies one plane of $s$ coefficients in
$F$. The second sum can have a nonzero high half because the embedded
weights are polynomials.

### Evaluate the native relations at one challenge

In quotient-lift mode, at $Y=\alpha$ the verifier checks

$$
\sum_i c_i(\alpha)e_i(\alpha) -
\sum_{x,a} W_z(x,a) Z_{x,a}(\alpha)
=(\alpha^s+1)Q_{\rm pack}(\alpha).
\tag{2}
$$

Here $W_z(x,a)=\iota(\lambda^*_{x,a})(\alpha)$. The verifier uses $k$
tensor products of the position and packing weights at conjugate points.
The prover adds all terms that address the same Stage 2 lane. Both roles
evaluate the same sparse challenge twice,

$$
c_i(\alpha)\quad\text{for consistency},\qquad
c_i(\alpha^\rho)\quad\text{for A}.
\tag{3}
$$

### Worked production geometry

For $d_A=1024$, $k=4$ and $s=128$, the A index is $a+8j$. Each temporary
partial has 128 extension elements. Both the committed partial and the
quotient have 128 base-field coordinates. The challenge embeds at exponents
$0,8,16,\ldots,1016$. Choosing $s=64$ halves the width again but changes
the sparse challenge family and can increase the response bound. The planner
prices the entire schedule.

### Scope and schedule placement

Packing gives two direct savings at an eligible fold: it removes EOR for a
proper extension-field opening, and it reduces each partial and packing
quotient from $d_A$ to $s$ base-field coordinates before digit decomposition.
It does not shrink every proof component by $\rho$. Gadget depths, matrix
ranks, compression payloads, response bounds, and later folds can change.

Current generated schedules require packing at levels 0 and 1 and every
multi-chunk nonterminal fold. Every group in such a fold
must have a feasible packing assignment, and one fold cannot mix packing with
`EvaluationTrace`. Single-chunk folds at level 2 or later may choose either
method when their source encoding supports it. All roots retain packing over
canonical coefficients. The terminal uses `EvaluationTrace`; packing adds neither
an EOR payload nor a packing terminal.

This chapter documents the implemented relation and schedule boundary. The
active design record gives the planner and algebraic soundness requirements.
Each group's challenges come from one transcript message with one slot per
pair, which supplies the fork structure for the accepting-tree extractor; the
[fold message bound](../../../../specs/transcript-grinding.md#fold-message-bound)
prices each fold with one proof of work.

## The root fold

`OpeningClaimsLayout` routes polynomial groups to claims. Each group keeps its
own public point, commitment profile, and opening geometry. The relation order
is final group followed by precommitted groups. A recursive fold uses the same
group rules for its folded witness and an incoming setup prefix.

## Ring switching

The schedule selects how each fold turns its native-ring relations into field
relations for Stage 2. In `QuotientLift` mode, the prover supplies a unique
polynomial-modulus quotient for every physical relation row. The derivation
below describes this mode.

`ReducedEvaluation` instead moves negacyclic reduction into public coefficient
weights and creates no polynomial-modulus quotient rows or quotient digits.
Production schedules admit it only as a monotone, setup-direct
single-chunk suffix beginning at level 2 or later. Both opening methods
support this suffix. For packing, the prover and verifier evaluate the
reduced difference on the left of Equation (1) with kernels at dimension
$s$. The A rows use the embedded challenge at dimension $d_A$. [Checking ring relations over a
field](./ring-relation-checking.md) derives both methods and their schedule
restrictions. This section explains how the prover computes the quotients.

This operation is distinct from EOR. EOR changes an extension-valued opening
claim before the lattice relation is formed. In `QuotientLift` mode, ring
switching lifts the resulting lattice relation out of its quotient ring so
that sumcheck can prove it over a field.

### Recover the quotient from two convolutions

Let `a(X)` and `s(X)` have degree less than `D`, and write their ordinary
product as

$$
a(X)s(X)=L(X)+X^D H(X),
$$

where both `L` and `H` have degree less than `D`. Reducing this product modulo
the cyclic and negacyclic moduli gives

$$
\begin{aligned}
[as]_{X^D-1} &= L+H,\\
[as]_{X^D+1} &= L-H.
\end{aligned}
$$

The field has odd characteristic, so division by two is defined. The high half
of the ordinary convolution is therefore

$$
H=\frac{[as]_{X^D-1}-[as]_{X^D+1}}{2}.
\tag{4}
$$

Equation (4) is exactly the quotient in

$$
a(X)s(X)-[as]_{X^D+1}=(X^D+1)H(X).
$$

For a complete row of the relation, let

$$
P_i(X)=\sum_j M_{i,j}(X)w_j(X).
$$

The quotient-ring equation says that `[P_i]_(X^D+1) = h_i`. Consequently, the
ordinary-polynomial identity used by Stage 2 is

$$
P_i(X)-h_i(X)=(X^D+1)r_i(X),
$$

with

$$
r_i=\frac{[P_i]_{X^D-1}-[P_i]_{X^D+1}}{2}
   =\frac{[P_i]_{X^D-1}-h_i}{2}.
\tag{5}
$$

The prover digit-decomposes each `r_i` and appends those digits to the recursive
witness. After the verifier substitutes `X = alpha`, the factor `X^D + 1`
becomes the public scalar `alpha^D + 1`. This turns every lifted row into a
field relation suitable for the fused Stage-2 sumcheck.

### Preserve each row's native ring

A, B and D rows have dimensions $d_A$, $d_B$ and $d_D$, respectively.
The evaluation-trace consistency row also uses $d_A$. Packing consistency
uses $s$ and the factor $\alpha^s+1$ in Equation (2). Each quotient has
the same dimension as its row.

### Compute only the coefficients that survive

The matrix rows use paired cyclic and negacyclic transforms to obtain Equation
(5). Akita performs both convolutions through the same CRT profiles used for
ring multiplication, then converts their difference back to the base field and
multiplies by `1/2`.

Sparse challenge products need less work. If a nonzero challenge coefficient
is at position `p`, only source coefficients `D-p` through `D-1` can reach the
high half of the ordinary convolution. The quotient kernel visits only those
coefficients and accumulates directly into `r`; it does not form the low half
that negacyclic reduction would discard. The same rule applies when the
consistency row combines folded opening material with sparse challenges.

Compressed commitments introduce additional F and H relation rows. Their
quotients use the same cyclic-versus-negacyclic identity and remain attached to
the compression layer that owns them. Compression changes the row layout, not
the algebra of Equation (5).

### Cached and streamed execution are equivalent

The CPU backend chooses between two execution plans after the complete row
geometry has been validated:

- A retained operation reuses the exact transformed setup prefix held by the
  prepared setup.
- A large operation transforms CRT-safe chunks of the same logical prefix as
  it proceeds and releases each chunk afterward.

Both plans cover the same rows, columns, transform domains, and quotient
coordinates. The CRT capacity bound limits how many products may be accumulated
before reconstruction in either plan. This choice affects time and memory only;
it does not change setup identity, proof bytes, transcript order, or the
quotient checked by the verifier.

## Implementation map

- `crates/akita-types/src/fold_sites.rs` handles the collapse exchange and
  derives the scalar target and interpolation weights for both roles.
- `crates/akita-cpu-backend/src/arithmetic/galois_collapse.rs` computes the
  collapse message and collapsed partials.
- `crates/akita-prover/src/protocol/ring_relation.rs` assembles ordinary
  relation terms.
- `crates/akita-cpu-backend/src/opaque/witness_build/relation_quotient.rs` computes
  the role-native ordinary quotients and sparse high-half contributions.
- `crates/akita-cpu-backend/src/arithmetic/ring_switch.rs` selects the retained or
  streamed CPU kernels.
- `crates/akita-prover/src/protocol/ring_switch.rs` assembles the ring-switch
  witness and proof state.
- `crates/akita-cpu-backend/src/opaque/witness_build/coefficient_packing.rs` forms packed
  partials and, for quotient lifting, the packing quotient.
- `crates/akita-cpu-backend/src/arithmetic/coefficient_packing_fold.rs` holds
  the packing map, the direct partial and scalar-opening formulas, and the
  subring-challenge fold products.
- `crates/akita-params/src/layout/subring_packing_geometry.rs` defines and validates
  the packing geometry.
- `crates/akita-types/src/proof/coefficient_packing_relation.rs` validates the
  packing groups and exposes their checked Stage 2 semantics. The CPU backend
  expands those semantics into local Stage 2 term tables.
- `crates/akita-verifier/src/coefficient_packing_relation/` builds the
  verifier's compact factors from the same validated groups.
- `crates/akita-verifier/src/fold/` replays the relation and
  rejects a proof whose dimensions or quotient structure do not match the
  selected schedule.
