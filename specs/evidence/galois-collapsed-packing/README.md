# Galois-collapsed packing evidence

Evidence for [`specs/galois-collapsed-packing.md`](../../galois-collapsed-packing.md).

## Identity check

`collapse_check.py` is a slow model of the collapse on small parameters. It
needs only the Python standard library:

```text
python3 specs/evidence/galois-collapsed-packing/collapse_check.py
```

It realises `E` as the degree-`k` subfield of `S = K[Y]/(Y^s + 1)` generated
by `Y^m + Y^-m` with `m = s / (2k)`, and asserts, for random witnesses,
points, and challenges:

- the trace-form Gram matrix of the `theta` basis, the closed form of `P` on
  monomials, `P(iota(x) y) = x P(y)`, and `Tr(P(y)) = y_0`;
- the closed form of the tail functionals `omega_r`;
- the trace split of the claimed value and the verifier's collapse recursion;
- that the collapsed partial opening computed from the uncollapsed partial
  opening equals the one computed from the witness;
- the scalar opening row;
- that the embedded challenge acts on the A ring as the subring challenge
  acts on each residue class;
- the consistency identity in `S`, the quotient over `K[Y]`, and the
  quotient's second term computed from the uncollapsed fold product;
- the ring-switch identity with the `k` Frobenius-conjugate terms, and both
  formulas for the coefficients `C_q`.

Covered parameters: `q in {5, 13, 29, 37}`, `k in {2, 4, 8}`, `s in {8, 16}`,
strides 1, 2, and 4, both basis modes, one group and one claim. The model does
not cover production field sizes, several claims or groups, digits, or the
transcript.

## Catalog comparison

The cutover PR adds `base.tsv`, `head.tsv`, and `comparison.tsv` here, in the
format of [`../subring-coefficient-packing/`](../subring-coefficient-packing/README.md).
