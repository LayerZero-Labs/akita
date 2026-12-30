# Projection soundness certificates

Exact checkers for the soundness of the structured ternary projections that
`akita-projection` pins (`CertifiedTopology` in
`crates/akita-projection/src/plan/topologies.rs`). They back
`CERTIFIED_SOUNDNESS_BITS` through the published proof route: Whiteout's
per-group bound (ePrint 2026/3534, Lemma B.1) built on Aerie's comparison
lemmas (ePrint 2026/2501, Lemmas A.1, A.2 and A.4).

- `scalar_bound.py [T K]` proves `sup_{0<w<=1} h_t(w) <= K`, the constant of
  Aerie's Lemma A.2, by the method of Aerie's Lemma A.3. The default pair
  `t = 25123/10000`, `K = 681/1250` is the scalar FastBool's certifier used to
  pin every topology; `3 21/40` reproduces Aerie's own Lemma A.3.
- `topology_bound.py [TOPOLOGIES_RS]` reads every pinned topology from
  `crates/akita-projection/src/plan/topologies.rs`, or from the file it is
  given in that format, and proves, for each, that the bound over all groups
  with the collapse term is at most `2^-136` under one of the two scalars,
  that `rho_lb_num` is at most `2^64 rho`, and that every honest tier leaves
  `Q_z > H_z`. It also recomputes FastBool's grid exponent, to tie each row
  to FastBool's certificate.

The primary topologies `4×(43,43,40)` and `4×(43,40)` reach `2^-143.06` and
`2^-143.21` at `K = 21/40`, `t = 3`; the five fallbacks reach `2^-136.14` to
`2^-145.10` at `K = 681/1250`, `t = 25123/10000`. The module documentation of
each script states its theorem and maps every step to the check that supplies
it. Every load-bearing inequality uses integer or rational arithmetic.

```bash
python3 -m unittest scripts.tests.test_projection_certificates
```

The proofs that use these bounds are in
[`specs/projected-l2-norm-check-proofs.md`](../../specs/projected-l2-norm-check-proofs.md).
