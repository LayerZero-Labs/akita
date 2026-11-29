# Selected native root arithmetic

BASE is Akita `3142877ff1f26e0b0c92f9af04916f0ed5c8a3bd`,
which was both canonical and the downstream pin at the selected root claim time. The immutable
BASE worktree is measured separately; this owned implementation remains one
normal optimized path, without a reference/runtime/environment selector.

The unchanged mathematical oracle is
`akita-types/src/native_root_relation/selected.rs` over
`Prime128Offset275`. Write the round as

```text
F(x) = Qfree(x) + beta * eq_prefix * eq(tau, x) * S(x)
Qfree = sum (linear(x)*w(x) + negative(x)*w(x)*(w(x)+1))
S = sum eq_tail * ((1-other(x))*R16(w(x)) + other(x)*R8(w(x)))
R16(w) = product[k=0..7] (w*(w+1)-k*(k+1))
R8(w)  = product[k=0..3] (w*(w+1)-k*(k+1))
```

Only the range portion has the common equality factor. Qfree has degree at
most3. Paired roots give the two displayed range identities without a new
field implementation. For each affine witness pair, its range image is a
quadratic in x; exact finite differences can advance its evaluation grid by
addition. It is **not** the multilinear extension of Boolean range images.

The first digit round can aggregate exact class weights before evaluating
range polynomials. All class indices are checked; inputs outside a table's
range follow an exact generic path rather than a truncated/unchecked lookup.
After challenge binding, arbitrary field values use the generic arithmetic.
Only when both selector endpoints equal the same Boolean0 or1 may one radix
product be evaluated. The final mixed-selector round retains both products
and the full degree18 polynomial. Actual zero witness pairs can contribute
zero without changing the domain or any proof obligation.

At logical round0, evaluate both endpoints directly and compare their sum
with the incoming claim. Later, the previous validated message at its bound
challenge supplies the incoming claim, permitting F(1)=claim-F(0). This uses
no inverse and therefore includes zero/one challenges and zero factors. The
wire continues to contain all19 canonical coefficients, including zeros.

Reuse/adaptation sources:

- Existing `akita_algebra::eq_poly` split equality tables and low-bit ordering.
- Existing Jolt/Akita field, polynomial interpolation/folding and conditional
  parallel reduction facilities; no modular arithmetic or field type is added.
- The private legacy `opaque/sumcheck/digit_range` paired-root products and
  class-indexed aggregation (`RangePoly::eval` and
  `round_accumulation::accumulate_equality_weighted_class_values`). Its staged
  range-image MLE and omitted-message
  choreography differ, so its storage/transcript cannot replace this root.

All challenge-dependent buffers belong to the leased session/copy and are
dropped with it. Constant tables are pure functions of the frozen roots; no
process-global mutable cache is introduced. The outer live-binding validation,
public session signatures, terminal witness and successor authentication stay
unchanged. Oracle, malformed-input, lifetime and thread-determinism tests plus
actual full-opening measurements are required before claiming parity/speedup.

`measurements.rs` is an explicitly ignored, test-only matched arithmetic
measurement. It retains the BASE314 round loop, computes both algorithms from
the same session state, compares all coefficients, and records three passes
with alternating execution order. It is not a normal backend selector or a
PCS proof. The unchanged full-opening fixture is measured separately at BASE
and HEAD with identical features, flags and worker count.

The historical sampling diagnostic describes main-thread leaf samples only.
It is not a BASE benchmark, an exact opening-time fraction, VM admission or a
paper-throughput claim. Actual exported fixture proof/response/Header/root
files are compared only after successful runs; full-VM byte equality belongs
to a later revision. Classical128 and the modeled quantum169 floor are unchanged.
