# Handoff: pl2-opnorm (operator-norm certificate table + d256/d512 filters)

Worktree `/home/user/wt/pl2-opnorm`, branch `quang/pl2-operator-norm-certs`, base `b7a5e0053`
(`origin/quang/projection-evaluators-dev`). Local commits only; nothing pushed. Do not rebase
(the lead will). Cargo: `CARGO_TARGET_DIR=/home/user/targets/pl2-opnorm`, `-j 2`, no nextest.
All background processes I started are stopped. Working tree is clean.

## Commits

1. `04f87d0f1 refactor(challenges): read operator-norm filters from a certificate table`
   (seam S6, intended byte-neutral, FINISHED).
   - New `crates/akita-challenges/src/operator_norm.rs`: `OperatorNormRejection` and the D64/D128
     constants moved from `config.rs`; `OPERATOR_NORM_CERTIFICATES` table (`OperatorNormCertificate`
     rows: ring dimension, config, rejection, `OperatorNormSelection`, `PoolRates`,
     `accepted_set_bits`); `OperatorNormRejection::certificate(ring_d, &config)` replaces `validate`;
     `selective_l2_challenge_config` / `selective_l2_operator_norm_rejection` read the table.
     `OperatorNormSelection` is marked `Extension seam: projected L2 norm check.`
   - `FoldChallengeFamily::collision_operator_bound()` in `fold_draw.rs` (threshold under a filter,
     else the l1 norm).
   - `sampler/mod.rs`: `op_norm_table(certificate)` with one `OnceLock` per row replaces the two
     `LazyLock` statics; `sampler/stream.rs` shell holds `certificate: Option<&'static ...>` and
     reads pool rates / set bits from the row.
   - Docs: `specs/transcript-grinding.md`, `specs/selective-l2-fold-security-sizing.md`,
     `book/src/how/transcript.md` name the new file.
   - Did NOT edit `akita-schedules/src/candidate.rs` or `audit.rs` (as instructed). Call sites that
     should switch to `collision_operator_bound`: `crates/akita-schedules/src/candidate.rs` ~63-69
     (`challenge_mass`, and its test ~294), `audit.rs:503`; `artifact.rs:844-875` restates the
     selection rule; `akita-pcs/examples/profile/report.rs:357`.

2. `843354611 wip: certified operator-norm filters for ring dimensions 256 and 512`
   (extension, UNFINISHED: code + certificates in, docs and final evidence owed; must be
   re-subjected, e.g. `feat(challenges): certify operator-norm filters for ring dimensions 256 and 512`).
   - `crates/akita-challenges/src/operator_norm/projected_l2.rs` (new): consts
     `OperatorNormRejection::D256_PROJECTED_L2` (threshold 11, q=48, eps 4, margin 261) and
     `D512_PROJECTED_L2` (11, 48, 4, 215); rows `D256_CERTIFICATE` (shell (23,0), pool accept
     2955/10000, fail_bits 50/100, `accepted_set_bits` 129) and `D512_CERTIFICATE` (shell (19,0),
     6252/10000, 141/100, 132); a test that no dimension selects them.
   - `operator_norm.rs`: `mod projected_l2;`, appended `OperatorNormSelection::ProjectedL2`, new
     enum `RootRounding { SignedEnclosure, Reflected }` + row field `root_rounding` (D64/D128 keep
     `SignedEnclosure`), two table entries, two certificate paths in the row-vs-JSON test.
   - `sampler/op_norm/reflected.rs` (new): root tables rounded in the first octant, then reflected
     as integers. `sampler/op_norm.rs`: `OpNormTable::new` split into `from_base_tables` +
     `new_reflected`; `first_octant_enclosures` extracted. `sampler/mod.rs` picks the constructor
     from the row.
   - `sampler/stream/tests.rs`: D256/D512 pool rows in `operator_norm_pools_match_the_specification`;
     `operator_norm_draws_stay_below_the_threshold_under_independent_enclosures`;
     `measured_acceptance_is_above_the_sizing_and_certified_rates`.
   - `scripts/operator_norm/{check_cert.py,make_cert.py,gen_moments.py}` (shared, new);
     `scripts/operator_norm/d256/` (cert + 14 residue files), `d512/` (cert + 13 residue files).
   - `scripts/tests/test_operator_norm_certificates.py`: shared-checker tests added (NOT yet run).
   - No large generated outputs left out: d256 is 92K, d512 84K, all committed.

## Certificates

| | d=256, w=23, T=11 | d=512, w=19, T=11 |
|---|---|---|
| dual degree | 74 | 70 |
| containment margin h | 261 (r = 92) | 215 (r = 76) |
| primes (CRT + check) | 13 + 1 | 12 + 1 |
| p0 | 0.250515082540 | 0.595893689810 |
| log2(N_raw * p0) | 129.080777 | 132.009923 |
| certified exponent (`lambda_bits`) | 129 | 132 |
| make_cert / check_cert time | 61 s / 20 s | 58 s / 13 s (loaded 4-core box) |

Method: exact moments of X=|c(zeta)|^2 from `d128/moments_mod.cpp` residues + CRT; dual = Hermite
interpolant at rounded quadrature nodes (derivation in the `make_cert.py` docstring), coefficients
rounded to 2^-256 and shifted by 2^-64; union bound over d/2 frequencies.
Checker: `scripts/operator_norm/check_cert.py CERT.json` (generalised d128 checker, stdlib only,
integer Sturm). Commands run from `scripts/operator_norm/`:
- `python3 gen_moments.py 256 23 74 d256 1`, `python3 gen_moments.py 512 19 70 d512 1`
- `python3 make_cert.py 256 23 74 11 129 d256`, `python3 make_cert.py 512 19 70 11 132 d512`
- `python3 check_cert.py d256/cert_d256_w23_gamma11.json` -> RESULT: ALL CHECKS PASS
- `python3 check_cert.py d512/cert_d512_w19_gamma11.json` -> RESULT: ALL CHECKS PASS
- `python3 check_cert.py d128/cert_d128_w31_gamma13.json` -> ALL CHECKS PASS, p0=0.480273907309,
  128.563317131141 bits (same as the shipped d128 checker; shipped cert unchanged).

Checked in Python (exact): everything the checker prints (shell/params, M0/M1/M2 closed form,
margin formula, CRT primality and modulus bound, residues, Hankel admissibility, q, p0, Sturm
positivity on [0,B] and on the tail, support >= 2^lambda).
Checked in Rust: the row equals the JSON (`certificate_rows_match_the_shipped_certificates`: d,
shell counts, `lambda_bits`, containment fields); `eps_root <= 4` and `8 r^2 < h^2` against the
actual table at construction (`strict_threshold_contains_shrunken_subset` in `op_norm_table`,
release-checked, exercised by the stream tests at d=256 and 512).
Scratch-only evidence (not committed, not certificates): integer Sturm vs the shipped Fraction Sturm
vs known root counts on 3000 random polynomials, 0 mismatches
(`/tmp/claude-0/s/069108245065/scratchpad/opnorm/sturm_xcheck.py`); Monte Carlo sample moments
m=1..8 at two roots agree with the certificate moments (|z| <= 2.1). Predicate rates 0.5714 (d256)
and 0.7548 (d512) are Monte Carlo on the floating-point norm, used only for pool sizing.
Trust assumption that remains: the residue files are honest outputs of `moments_mod.cpp`
(regenerable; `d128/validate_moment_generator.py` checks the generator on a small shell).

## Verified

- Commit 1: `cargo test -p akita-challenges -j 2` -> lib 94 passed, 0 failed, 1 ignored, plus
  integration 1/1/3 passed (frozen-vector tests unchanged = D64/D128 sample the same challenges).
  `cargo fmt --all --check` clean. `cargo clippy -p akita-challenges --all-targets --release
  --no-default-features --features parallel,transcript-keccak -j 2 -- -D warnings` exit 0 (also with
  `transcript-keccak` alone and with `transcript-keccak,binary,prover,ont-static-base,parallel`).
  Workspace `cargo clippy --all --all-targets --release --no-default-features --features
  parallel,disk-persistence,transcript-keccak -j 2 -- -D warnings` exit 0. (The clippy runs predate
  a small test-helper amend of commit 1.)
- Commit 2 (wip): `cargo fmt --all --check` clean;
  `cargo test -p akita-challenges -j 2 --lib -- reflected operator_norm:: operator_norm_draws
  measured_acceptance operator_norm_pools --test-threads 2` -> 8 passed, 0 failed (12.4 s).
  This confirms in Rust the pool sizes D256 W=8: 455 (7512 B), W=64: 1151 (18992 B), K=132;
  D512 W=8: 161 (2680 B), W=64: 544 (9048 B), K=133.

## NOT verified

- `python3 -m unittest scripts.tests.test_operator_norm_certificates` with the new tests: started,
  then stopped on the hand-off order before any result. The four tamper cases
  (`larger_support`, `smaller_margin`, `altered_moment`, `negative_dual`) have never run; one may
  need adjusting (e.g. whether flipping r0's sign yields exit 1 rather than an exception).
- Full `cargo test -p akita-challenges` on the wip head; clippy in any mode on the wip head;
  `scripts/check-rust-file-lines.sh --no-baseline`; `./scripts/check-doc-guardrails.sh`; typos.
- Schedule artifact drift (`scripts/generate-schedule-artifacts.sh`, diff of `artifacts/schedules/`
  must be empty) and `cargo test --release -p akita-pcs --test integration golden_proof_digests`
  were never run, for either commit. Byte neutrality of commit 1 rests so far on the sampler tests.

## Known problems / decisions to report

- Global reflection fix NOT applied to D64/D128: `build_tables` rounds the signed enclosure, so
  opposite angles differ by one unit; fixing it changes table entries and therefore possibly the
  accepted set near the threshold. Only the new rows use `RootRounding::Reflected`. With it the
  predicate is exactly invariant under x -> x^j (j odd); it is NOT exactly shift invariant
  (report 17's shift claim does not hold in fixed point).
- `RootRounding` and its row field were added in the wip commit to a file that commit 1 created;
  that is slightly more than a registration under `docs/branches.md`.
- Planned but not done: move the two row-generic tests (independent enclosures, measured
  acceptance) from the wip commit into commit 1, since they also cover D64/D128.
- d512's filtered exponent (132) equals the unfiltered K; d256 costs two bits (129 vs 131).
- `book/src/how/transcript.md:268` and `book/src/foundations/pcs-and-binding.md:269` still say
  operator-norm families are priced at 128; false for the new rows.

## Next steps

1. Run the Python unit tests (allow ~5 min under load); fix tamper cases if needed.
2. Docs: `scripts/operator_norm/README.md` (add d256/d512 and the shared scripts);
   `d256/README.md`, `d512/README.md` (exact statement, method, exact-rational dual derivation,
   reproduce commands, run times, Monte Carlo rates marked as non-certificates);
   `specs/sparse-challenge-stream.md` family and pool tables (~lines 207, 239);
   `specs/selective-l2-fold-security-sizing.md`; `specs/transcript-grinding.md` (~263-276);
   the two book sentences above; module doc of `sampler/stream.rs` (lines 23-29). State that no
   schedule selects the rows.
3. Reword the wip commit (and optionally move the two generic tests into commit 1), keeping the
   two trailer lines.
4. Evidence on the final head: fmt, clippy `-D warnings` in CI's feature modes, full
   `cargo test -p akita-challenges`, Python unit tests, file-line and doc guardrails, schedule
   artifact drift, and last the golden digest test.
5. PR description draft per `/home/user/akita/.github/pull_request_template.md` at
   `/tmp/claude-0/s/069108245065/scratchpad/pr/pl2-opnorm.md` (not written yet).
