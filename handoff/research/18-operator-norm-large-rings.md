# 18. Operator-norm filters for large rings (d = 256 … 2048): what is available and what it takes to certify it

Date: 2026-12-25. Work directory: `/tmp/claude-0/s/069108245065/scratchpad/opnorm/` (repository `/home/user/akita` read only, untouched; no cargo was run).

Tags used below: **[read]** taken from repo/paper text; **[computed]** produced by a script run for this report (exact unless a standard error is shown); **[MC]** Monte Carlo estimate, never a certificate; **[est]** extrapolation or judgement.

## 0. Bottom line

| d | shell | today Γ = κ₁ | proposed Γ | gain in Γ² = 2·log2(κ₁/Γ) | certified accepted set (exact, checked) | MC acceptance of the predicate |
|---|---|---|---|---|---|---|
| 256 | 23 × ±1 (unchanged) | 23 | **11** | **2.13 bits** | ≥ 2^129.366 (degree 100) or ≥ 2^128.774 (degree 60) | 0.5714 ± 0.0002 |
| 256 | same | 23 | 12 (conservative) | 1.88 bits | ≥ 2^129.796 with the repo's own degree-30 LP pipeline, unmodified method | 0.8415 ± 0.0002 |
| 512 | 19 × ±1 (unchanged) | 19 | **11** | **1.58 bits** | ≥ 2^131.960 (degree 60) | 0.7548 ± 0.0002 |
| 512 | same | 19 | 10.5 (needs a non-integer threshold) | 1.71 bits | ≥ 2^130.775 (degree 80) | 0.5721 ± 0.0002 |
| 1024 | 16 × ±1 | 16 | 10 | 1.36 bits | ≥ 2^128.655 (degree 60) | 0.5546 ± 0.0002 |
| 2048 | 14 × ±1 | 14 | 10 (9.75 with a non-integer threshold) | 0.97 (1.04) bits | ≥ 2^130.648 (degree 60); at 9.75: ≥ 2^129.482 | 0.7263 ± 0.0002 (0.5952 at 9.75) |

* The shipped weights are the **smallest** weights whose unfiltered set clears 128 bits, but they clear it with 3.1 / 4.8 / 3.6 / 3.6 bits to spare (d = 256 / 512 / 1024 / 2048). That spare entropy is enough for a filter: **no weight increase is needed**, κ₂² is unchanged, and the whole gain is in Γ². A larger weight never helps a certifiable design (§3).
* A d = 256 certificate **was produced and passes an exact checker** (§4). The repo's degree-30 method, adapted literally, certifies Γ = 12. Γ = 11 is out of reach of *any* degree-30 polynomial; it needs degree ≥ ~50, which the floating-point LP cannot find. Replacing the LP by a closed-form dual polynomial (exact rational arithmetic, no LP, no Bernstein shift) removes that obstacle. Total cost for the degree-60 Γ = 11 certificate: about 2.5 minutes of single-core CPU (moments ≈ 90 s **[est]**, emit 27 s, check 35 s); degree 100: 22 minutes (674 + 384 + 275 s, measured).
* What is *not* certifiable cheaply: anything below Γ ≈ 10.75 at d = 256 (Γ ≈ 10.5 at d = 512). The obstacle is the first-order union bound over d/2 frequencies, not the moments. The true distribution would allow Γ = 10 (19 % acceptance, 128.7 bits **[MC]**) or Γ = 9.75 (12 %, 128.0 bits **[MC]**), i.e. at most another 0.28 – 0.35 bits of Γ². So Γ = 11 already captures 2.13 of the roughly 2.4 – 2.5 bits that exist at 128 bits of support.
* The L2 collision norm is bucketed to a power of two (`ceil_supported_l2_collision_sq`, **[read]**), so 2.13 bits means two buckets always and a third bucket for about 13 % of response caps **[est]**; the last 0.1 – 0.3 bits (Γ = 11 → 10.5 → 10) only matter when they cross a bucket edge.
* Side finding: the same closed-form dual improves the *shipped* d = 128 certificate at the same degree and threshold from p0 = 0.4803 to 0.5507, and **the unmodified shipped checker accepts it**. At degree 60 it certifies 2^129.002 at Γ = 13, or Γ = 12.5 at 2^128.502.

## 1. How the existing certificates work

### 1.1 Statement **[read: `scripts/operator_norm/d64/README.md`, `d128/README.md`, paper App. H, Thm H.1/H.2]**

For the base family C0 (exactly `a` coefficients ±1 and `b` coefficients ±2 in Z[x]/(x^d+1), |C0| = C(d,w)·C(w,b)·2^w, w = a+b) and the runtime predicate "for one frequency of each conjugate pair, the fixed-point upper enclosure U_k of 2^96·|c(ζ_k)|² is ≤ T²·2^96":

1. **Soundness of the filter (Thm H.1, right inclusion).** Every accepted c has ρ(c) = max_k |c(ζ_k)| ≤ T. This is a property of the integer predicate (48-bit root tables with a certified per-entry error ε ≤ 4); it does not involve the certificate.
2. **Size of the accepted set (Thm H.2).** `Pr_{c←C0}[ρ(c) < T − h/2^48] ≥ p0`, where h is the least integer with h² > 8(‖c‖₁·ε)², so that this true-norm subset is contained in the runtime-accepted set (Thm H.1, left inclusion). Hence |C_acc| ≥ |C0|·p0, and the certificate asserts `|C0|·p0 ≥ 2^128`.

Shipped values **[read, re-checked by running both checkers: PASS]**:

| d | (a, b) | T | h | q1* (marginal tail bound) | p0 | log2(\|C0\|·p0) | log2\|C0\| |
|---|---|---|---|---|---|---|---|
| 64 | (31, 11) | 18 | 600 | 0.02390904 | 0.23491065 | 128.062439 | 130.152 |
| 128 | (31, 0) | 13 | 351 | 0.00812072 | 0.48027391 | 128.563317 | 129.621 |

### 1.2 Method **[read from the scripts; every step re-run]**

1. **Exact moments of one frequency.** X = |c(ζ)|² for one primitive 2d-th root. For power-of-two d all d/2 representative frequencies have the same marginal law (changing the odd frequency is a signed permutation of positions). M_m = E[X^m], m = 0..30, are exact rationals: `moments_mod.cpp` evaluates the truncated bivariate exponential generating function `[s^m t^m u^a v^b] Π_j (1 + u·cosh(sα^j + tα^-j) + v·cosh(2sα^j + 2tα^-j))` modulo 61-bit primes p ≡ 1 (mod 2d) with α an exact primitive 2d-th root in F_p; the integer numerators N_m = N_supp·M_m ≤ N_supp·B^m (B = ‖c‖₁²) are recovered by CRT (7–8 primes) and compared against one more prime.
2. **Dual polynomial.** A rational polynomial Q of degree ≤ 30 with Q ≥ 0 on [0, B] and Q ≥ 1 on [τ², B] gives `Pr[X ≥ τ²] ≤ q1* = E[Q(X)] = Σ q_i M_i`, an exact rational. Found by a floating-point LP (`d128/solve_dual.py`: scipy/HiGHS, Chebyshev basis, exchange iterations, coefficients boxed to ±100), rounded to denominators 2^60, then shifted up by the exact Bernstein gap so that it is provably valid.
3. **Exact positivity.** d64: Bernstein coefficients on 80 rational subintervals. d128: rational Sturm sequence (Q and Q − 1 have no root on the interval and are positive at an endpoint); a 4096-subinterval Bernstein replay is optional.
4. **Union bound.** `p0 = 1 − (d/2)·q1*`.

Floating point is used only in step 2's search. Load-bearing arithmetic is exact rationals (Python `fractions`, stdlib only in the checkers). It is a moment/LP-dual method, not an SDP.

### 1.3 Inputs and running time **[computed on this shared 4-core machine, one core]**

| step | d = 64 (31,11) | d = 128 (31,0) |
|---|---|---|
| modular moments, per prime (n = 30) | 7.9 s (mixed-shell generator), 9 primes | 0.53 s, 8 primes |
| CRT reconstruction | < 1 s | < 1 s |
| dual search + exact Bernstein shift (`solve_dual.py`) | script not shipped | 130 s (almost all in the exact 4096-interval Bernstein evaluation) |
| `check_cert.py` | 2.9 s | 0.5 s |
| `validate_moment_generator.py` (needs clang++) | 3.6 s | 3.5 s |

Inputs: (d, a, b), threshold T, table parameters (q = 48, ε = 4), degree n, a list of primes ≡ 1 mod 2d each with a generator. Re-running the generators reproduces the shipped residue file of the one prime I tried in each directory bit for bit, and regenerating the d128 moments with a disjoint set of primes reproduces the certificate's 31 rationals exactly **[computed]**.

### 1.4 What depends on d and on the weight

* **Generator cost** is O(d · w · n³) modular multiplications per prime and the number of primes is ⌈(log2 C(d,w) + 2n·log2‖c‖₁)/61⌉ + 1. d = 256, w = 23, n = 100: 18 primes, 674 s. d = 512, w = 19, n = 80: 15 primes, 696 s. d = 1024, w = 16, n = 60: 11 primes, 382 s. d = 2048, w = 14, n = 60: 11 primes, 703 s wall (includes pauses). **Nothing here scales badly.**
* **Primes.** They must be ≡ 1 mod 2d. Of the nine shipped primes, six have 2-adic valuation 8 (usable only up to d = 128) **[computed]**. New primes are required for d ≥ 256; `gen/find_primes.py` lists 40 primes ≡ 1 mod 4096 just below 2^61.
* **The union factor d/2** is the real d-dependence. The marginal tail must be below 1/(d/2), so Γ² has to grow by about w·ln 2 per doubling of d; and the first-order bound can never certify a threshold where the expected number of exceeding frequencies is ≥ 1 (§3, §4.4).
* **B = ‖c‖₁²** fixes the interval; h depends on ‖c‖₁·ε (h = 261 / 215 / 182 / 159 for w = 23 / 19 / 16 / 14).
* **Root tables.** `OpNormTable::new(d, q, max_l1, max_t)` is generic in d (any multiple of 4). A line-for-line Python port of `build_tables` (`root_table_port.py`) gives eps_root = 1 for d = 64 … 2048 at q = 48 and an actual maximum error below one unit against mpmath, so the policy constant ε = 4 holds with margin **[computed with a port, not with the Rust code]**.
* **Hard-coded constants.** `d128/solve_dual.py`, `make_cert.py`, `reconstruct_moments.py` and `check_cert.py` hard-code D, W, B, Γ, degree 30, the prime list and the "production dimensions" assertions; d64 has its own mixed-shell generator. The degree 30 is not a parameter anywhere.

### 1.5 Where the accepted fraction enters the soundness accounting

* **Paper [read].** Coordinate-wise special soundness error of a fold is `ε_cw,h = Σ_g W_{h,g} / |C_acc_{h,g}|` (eq. 188); "with an operator-norm filter, the denominator uses the accepted family". Extraction condition (E1) asks for a certified lower bound on each accepted family, (E2) for a certified accepted-fraction bound α and the sampler success bound 1 − (1 − α)^L.
* **Code [read].**
  * `crates/akita-challenges/src/config.rs`: `MIN_FOLD_CHALLENGE_ENTROPY_BITS = 128` gates every *raw* family (`validate_for_ring_dim`).
  * `crates/akita-challenges/src/sampler/stream.rs`: `SparseChallengeShell::set_bits` is `floor(log2 C(d,w)) + w` for an unfiltered family (a power-of-two subset by unranking, no rejection) and the **certified exponent** returned by `operator_norm_rates` for a filtered one, hard-coded to 128 for both shipped families.
  * `crates/akita-params/src/transcript_grinding/plan.rs` → `GrindingRun::fold_challenge_work(level, challenges, family.set_bits())` → `jolt_transcript::grind_bits_for_loss`: the fold proof-of-work difficulty is the least b with `|C|·2^b ≥ L·2^128`, i.e. `b = max(0, ⌈log2 L⌉ + 128 − set_bits)`.
  * So the requirement is not a cliff: one bit less certified support costs one more grinding bit on the fold proof of work. Convention in the certificates and specs is nevertheless "≥ 128 certified bits" (`lambda_bits = 128`), and I size against that.
  * Completeness: the filtered sampler reads a fixed pool of candidates sized from a *measured* rate (`PoolRates`), fails closed, and charges no soundness term for the pool (`specs/sparse-challenge-stream.md`).
* **Current margins [computed].**

| d | shell | log2\|C0\| | certified accepted bits | true accepted bits [MC] | priced at |
|---|---|---|---|---|---|
| 64 | (31,11), T = 18 | 130.152 | 128.062 | 129.56 (acceptance 0.6629 ± 0.0002) | 128 |
| 128 | (31,0), T = 13 | 129.621 | 128.563 | 129.28 (acceptance 0.7914 ± 0.0002) | 128 |

* **Unfiltered sets for the large rings [computed]** (target 128):

| d | w (shipped) | log2(C(d,w)·2^w) | K priced today | same with w − 1 | spare bits over 128 | smallest accepted fraction that keeps 128 bits |
|---|---|---|---|---|---|---|
| 256 | 23 | 131.078 | 131 | 126.731 | 3.08 | 0.118 |
| 512 | 19 | 132.757 | 132 | 127.056 | 4.76 | 0.037 |
| 1024 | 16 | 131.580 | 131 | 124.601 | 3.58 | 0.084 |
| 2048 | 14 | 131.593 | 131 | 123.409 | 3.59 | 0.083 |

  The weights are the minimum that clears 128 bits unfiltered, but each step of weight is worth 4.3 – 8.2 bits, so the minimum overshoots by 3 – 5 bits. A filter that keeps ≥ 12 % (d = 256) or ≥ 4 % (d = 512) of the family needs **no larger weight**. Cost on the accounting side: d = 256 certified at 129 bits is priced 2 bits below today's unfiltered K = 131, and d = 512 at Γ = 11 certified at 131 bits is priced 1 bit below K = 132; that many extra fold proof-of-work bits.

## 2. Monte Carlo

`mc_opnorm.py` **[computed]**: 2^22 = 4,194,304 uniform challenges per family (uniform w-subsets, independent signs), ρ(c) from a twisted length-d complex FFT in float64, fixed seeds 20261226…20261240 (listed in the tables). The reported fraction is `Pr[ρ < Γ]`; SE = sqrt(p(1−p)/N). "E[#freq ≥ Γ]" is the mean number of the d/2 conjugacy-distinct frequencies at or above Γ (from the first 2^18 samples): it is the exact quantity a first-order union bound sums, so `1 − E[#]` is the best any marginal-plus-union certificate can reach.

**Validation against the shipped families.**

| family | Γ | MC acceptance | repo's own measurement [read] | certified lower bound [read] |
|---|---|---|---|---|
| d = 64, (31,11) | 18 | 0.66289 ± 0.00023 | 0.6623 (20,000 draws, `stream.rs`) | 0.2349 |
| d = 128, (31,0) | 11 / 12 / 13 / 14 | 0.24009 / 0.55237 / 0.79143 / 0.91754 (± 0.0002) | 0.24010 / 0.55498 / 0.79173 / 0.91811 (100,000 draws, `d128/README.md`) | 0.4803 at 13 |

The sampler's low moments also agree with the exact rationals: M₂ equals my own closed form 2w² − w − w(w−1)/(d−1) exactly for (128, 31) and (256, 23), and Monte Carlo means of X², X³, X⁴ over 2^19 samples × 4 seeds sit within 1.5 σ of the exact values.

### 2.1 Shipped weights
**d = 256 (a,b)=(23,0) w=23 kappa1=23 kappa2^2=23 raw=131.078 bits  N=4194304 seed=20261226  mean rho=10.9426 sd=1.0882**

Quantiles of ρ: 1%: 8.984, 10%: 9.672, 25%: 10.172, 50%: 10.812, 75%: 11.578, 90%: 12.406, 99%: 14.078

| Γ | Pr[ρ < Γ] | SE | accepted bits = log2\|C0\| + log2 p | retries 1/p | E[#freq ≥ Γ] | Γ²·κ₂² | 2·log2(κ₁/Γ) |
|---|---|---|---|---|---|---|---|
| 8.75 | 0.00321 | 0.00003 | 122.80 | 311.17 | 4.3323 | 1761 | 2.79 |
| 9.00 | 0.01114 | 0.00005 | 124.59 | 89.74 | 3.5284 | 1863 | 2.71 |
| 9.25 | 0.02986 | 0.00008 | 126.01 | 33.49 | 2.8552 | 1968 | 2.63 |
| 9.50 | 0.06474 | 0.00012 | 127.13 | 15.45 | 2.2934 | 2076 | 2.55 |
| 9.75 | 0.11945 | 0.00016 | 128.01 | 8.37 | 1.8301 | 2186 | 2.48 |
| 10.00 | 0.19323 | 0.00019 | 128.71 | 5.18 | 1.4484 | 2300 | 2.40 |
| 10.25 | 0.28196 | 0.00022 | 129.25 | 3.55 | 1.1390 | 2416 | 2.33 |
| 10.50 | 0.37917 | 0.00024 | 129.68 | 2.64 | 0.8882 | 2536 | 2.26 |
| 10.75 | 0.47759 | 0.00024 | 130.01 | 2.09 | 0.6881 | 2658 | 2.19 |
| 11.00 | 0.57142 | 0.00024 | 130.27 | 1.75 | 0.5285 | 2783 | 2.13 |
| 11.25 | 0.65622 | 0.00023 | 130.47 | 1.52 | 0.4013 | 2911 | 2.06 |
| 11.50 | 0.72962 | 0.00022 | 130.62 | 1.37 | 0.3032 | 3042 | 2.00 |
| 11.75 | 0.79122 | 0.00020 | 130.74 | 1.26 | 0.2268 | 3175 | 1.94 |
| 12.00 | 0.84146 | 0.00018 | 130.83 | 1.19 | 0.1683 | 3312 | 1.88 |
| 12.25 | 0.88109 | 0.00016 | 130.90 | 1.13 | 0.1234 | 3451 | 1.82 |
| 12.50 | 0.91218 | 0.00014 | 130.95 | 1.10 | 0.0898 | 3594 | 1.76 |
| 12.75 | 0.93597 | 0.00012 | 130.98 | 1.07 | 0.0645 | 3739 | 1.70 |
| 13.00 | 0.95382 | 0.00010 | 131.01 | 1.05 | 0.0463 | 3887 | 1.65 |

**d = 512 (a,b)=(19,0) w=19 kappa1=19 kappa2^2=19 raw=132.757 bits  N=4194304 seed=20261227  mean rho=10.4456 sd=0.9159**

Quantiles of ρ: 1%: 8.781, 10%: 9.375, 25%: 9.797, 50%: 10.344, 75%: 10.984, 90%: 11.672, 99%: 13.062

| Γ | Pr[ρ < Γ] | SE | accepted bits = log2\|C0\| + log2 p | retries 1/p | E[#freq ≥ Γ] | Γ²·κ₂² | 2·log2(κ₁/Γ) |
|---|---|---|---|---|---|---|---|
| 8.50 | 0.00201 | 0.00002 | 123.80 | 498.31 | 5.1445 | 1373 | 2.32 |
| 8.75 | 0.00898 | 0.00005 | 125.96 | 111.38 | 4.0161 | 1455 | 2.24 |
| 9.00 | 0.02879 | 0.00008 | 127.64 | 34.73 | 3.1090 | 1539 | 2.16 |
| 9.25 | 0.07025 | 0.00012 | 128.93 | 14.24 | 2.3831 | 1626 | 2.08 |
| 9.50 | 0.13877 | 0.00017 | 129.91 | 7.21 | 1.8083 | 1715 | 2.00 |
| 9.75 | 0.23294 | 0.00021 | 130.65 | 4.29 | 1.3571 | 1806 | 1.93 |
| 10.00 | 0.34387 | 0.00023 | 131.22 | 2.91 | 1.0089 | 1900 | 1.85 |
| 10.25 | 0.46050 | 0.00024 | 131.64 | 2.17 | 0.7428 | 1996 | 1.78 |
| 10.50 | 0.57206 | 0.00024 | 131.95 | 1.75 | 0.5418 | 2095 | 1.71 |
| 10.75 | 0.67132 | 0.00023 | 132.18 | 1.49 | 0.3897 | 2196 | 1.64 |
| 11.00 | 0.75480 | 0.00021 | 132.35 | 1.32 | 0.2763 | 2299 | 1.58 |
| 11.25 | 0.82163 | 0.00019 | 132.47 | 1.22 | 0.1937 | 2405 | 1.51 |
| 11.50 | 0.87312 | 0.00016 | 132.56 | 1.15 | 0.1340 | 2513 | 1.45 |
| 11.75 | 0.91158 | 0.00014 | 132.62 | 1.10 | 0.0916 | 2623 | 1.39 |
| 12.00 | 0.93951 | 0.00012 | 132.67 | 1.06 | 0.0615 | 2736 | 1.33 |
| 12.25 | 0.95935 | 0.00010 | 132.70 | 1.04 | 0.0411 | 2851 | 1.27 |

**d = 1024 (a,b)=(16,0) w=16 kappa1=16 kappa2^2=16 raw=131.580 bits  N=4194304 seed=20261230  mean rho=9.9841 sd=0.7667**

Quantiles of ρ: 1%: 8.562, 10%: 9.094, 25%: 9.438, 50%: 9.906, 75%: 10.453, 90%: 11.016, 99%: 12.156

| Γ | Pr[ρ < Γ] | SE | accepted bits = log2\|C0\| + log2 p | retries 1/p | E[#freq ≥ Γ] | Γ²·κ₂² | 2·log2(κ₁/Γ) |
|---|---|---|---|---|---|---|---|
| 8.25 | 0.00106 | 0.00002 | 121.69 | 945.94 | 6.0994 | 1089 | 1.91 |
| 8.50 | 0.00675 | 0.00004 | 124.37 | 148.08 | 4.5330 | 1156 | 1.83 |
| 8.75 | 0.02727 | 0.00008 | 126.38 | 36.68 | 3.3278 | 1225 | 1.74 |
| 9.00 | 0.07655 | 0.00013 | 127.87 | 13.06 | 2.4122 | 1296 | 1.66 |
| 9.25 | 0.16326 | 0.00018 | 128.97 | 6.13 | 1.7229 | 1369 | 1.58 |
| 9.50 | 0.28267 | 0.00022 | 129.76 | 3.54 | 1.2147 | 1444 | 1.50 |
| 9.75 | 0.41960 | 0.00024 | 130.33 | 2.38 | 0.8425 | 1521 | 1.43 |
| 10.00 | 0.55462 | 0.00024 | 130.73 | 1.80 | 0.5757 | 1600 | 1.36 |
| 10.25 | 0.67427 | 0.00023 | 131.01 | 1.48 | 0.3875 | 1681 | 1.28 |
| 10.50 | 0.77147 | 0.00021 | 131.21 | 1.30 | 0.2573 | 1764 | 1.22 |
| 10.75 | 0.84550 | 0.00018 | 131.34 | 1.18 | 0.1669 | 1849 | 1.15 |
| 11.00 | 0.89886 | 0.00015 | 131.43 | 1.11 | 0.1065 | 1936 | 1.08 |
| 11.25 | 0.93567 | 0.00012 | 131.48 | 1.07 | 0.0662 | 2025 | 1.02 |
| 11.50 | 0.96031 | 0.00010 | 131.52 | 1.04 | 0.0406 | 2116 | 0.95 |

**d = 2048 (a,b)=(14,0) w=14 kappa1=14 kappa2^2=14 raw=131.593 bits  N=4194304 seed=20261231  mean rho=9.6639 sd=0.6471**

Quantiles of ρ: 1%: 8.453, 10%: 8.906, 25%: 9.203, 50%: 9.609, 75%: 10.062, 90%: 10.531, 99%: 11.469

| Γ | Pr[ρ < Γ] | SE | accepted bits = log2\|C0\| + log2 p | retries 1/p | E[#freq ≥ Γ] | Γ²·κ₂² | 2·log2(κ₁/Γ) |
|---|---|---|---|---|---|---|---|
| 8.25 | 0.00230 | 0.00002 | 122.83 | 434.78 | 5.8355 | 953 | 1.53 |
| 8.50 | 0.01445 | 0.00006 | 125.48 | 69.21 | 4.0750 | 1012 | 1.44 |
| 8.75 | 0.05523 | 0.00011 | 127.41 | 18.11 | 2.8017 | 1072 | 1.36 |
| 9.00 | 0.14333 | 0.00017 | 128.79 | 6.98 | 1.8881 | 1134 | 1.27 |
| 9.25 | 0.27882 | 0.00022 | 129.75 | 3.59 | 1.2500 | 1198 | 1.20 |
| 9.50 | 0.43914 | 0.00024 | 130.41 | 2.28 | 0.8095 | 1264 | 1.12 |
| 9.75 | 0.59523 | 0.00024 | 130.84 | 1.68 | 0.5118 | 1331 | 1.04 |
| 10.00 | 0.72627 | 0.00022 | 131.13 | 1.38 | 0.3170 | 1400 | 0.97 |
| 10.25 | 0.82532 | 0.00019 | 131.32 | 1.21 | 0.1912 | 1471 | 0.90 |
| 10.50 | 0.89389 | 0.00015 | 131.43 | 1.12 | 0.1125 | 1544 | 0.83 |
| 10.75 | 0.93852 | 0.00012 | 131.50 | 1.07 | 0.0636 | 1618 | 0.76 |
| 11.00 | 0.96592 | 0.00009 | 131.54 | 1.04 | 0.0346 | 1694 | 0.70 |

### 2.2 Heavier weights (quantiles only; full tables in `mc/tables_heavier.md`)

| d | w | log2\|C0\| | 1 % | 10 % | 25 % | 50 % | 75 % | 90 % |
|---|---|---|---|---|---|---|---|---|
| 256 | 24 | 135.357 | 9.188 | 9.891 | 10.391 | 11.062 | 11.844 | 12.688 |
| 256 | 25 | 139.571 | 9.375 | 10.109 | 10.625 | 11.297 | 12.094 | 12.953 |
| 512 | 20 | 138.380 | 9.016 | 9.625 | 10.062 | 10.625 | 11.297 | 12.000 |
| 1024 | 17 | 138.470 | 8.844 | 9.391 | 9.750 | 10.234 | 10.797 | 11.391 |
| 2048 | 15 | 139.676 | 8.766 | 9.250 | 9.562 | 9.984 | 10.469 | 10.969 |

Each extra unit of weight moves the whole distribution up by about 0.25 (d = 256), 0.29 (d = 512), 0.34 (d = 1024), 0.38 (d = 2048).

## 3. Trade-off

Figure of merit: Γ²·κ₂² (collision norm² at a fixed source), compared with the unfiltered κ₁²·κ₂² = w³. "Retries" is 1/p for the predicate alone; a filtered stream also rejects out-of-range ranks (in-range rate 0.528 / 0.845 / 0.747 / 0.754 for d = 256 / 512 / 1024 / 2048 **[computed]**), so expected candidates per challenge = 1/(in-range · p).

### 3.1 Candidates (acceptance, accepted bits and retries are **[MC]**; "certifiable" refers to §4)

| d | w | Γ | acceptance | accepted bits | retries 1/p | candidates per challenge | Γ²·κ₂² | vs unfiltered w³ | status |
|---|---|---|---|---|---|---|---|---|---|
| 256 | 23 | 23 (none) | 1 | 131.08 | 1 | 1 | 12167 | 0 | shipped |
| 256 | 23 | 12 | 0.8415 | 130.83 | 1.19 | 2.25 | 3312 | −1.88 bits | **certified** (repo method, 129.80 bits) |
| 256 | 23 | 11.5 | 0.7296 | 130.62 | 1.37 | 2.60 | 3042 | −2.00 | certifiable (degree 30: p0 ≈ 0.39) but non-integer |
| 256 | 23 | **11** | 0.5714 | 130.27 | 1.75 | 3.32 | **2783** | **−2.13** | **certified** (129.37 bits) |
| 256 | 23 | 10.75 | 0.4776 | 130.01 | 2.09 | 3.97 | 2658 | −2.19 | not reached at degree ≤ 100 (§4.4) |
| 256 | 23 | 10.5 | 0.3792 | 129.68 | 2.64 | 5.00 | 2536 | −2.26 | first-order bound cannot (E[#] = 0.888 ± 0.002 against the 0.882 needed) |
| 256 | 23 | 10 | 0.1932 | 128.71 | 5.2 | 9.8 | 2300 | −2.40 | not certifiable by this method |
| 256 | 23 | 9.75 | 0.1195 | 128.01 | 8.4 | 15.9 | 2186 | −2.48 | at the 128-bit edge even in truth |
| 256 | 24 | 9.25 | 0.0138 | 129.18 | 72 | — | 2054 | −2.57 | not certifiable; 72 retries |
| 256 | 25 | 9.0 | 0.0016 | 130.2 | 640 | — | 2025 | −2.59 | not certifiable; 640 retries |
| 512 | 19 | 19 (none) | 1 | 132.76 | 1 | 1 | 6859 | 0 | shipped |
| 512 | 19 | **11** | 0.7548 | 132.35 | 1.32 | 1.57 | **2299** | **−1.58** | **certified** (131.96 bits) |
| 512 | 19 | 10.5 | 0.5721 | 131.95 | 1.75 | 2.07 | 2095 | −1.71 | **certified** (130.78 bits); non-integer |
| 512 | 19 | 10.25 | 0.4605 | 131.64 | 2.17 | 2.57 | 1996 | −1.78 | infeasible at degree 80 ((d/2)q = 1.019) |
| 512 | 19 | 10 | 0.3439 | 131.22 | 2.9 | 3.4 | 1900 | −1.85 | first-order bound cannot (E[#] = 1.009) |
| 512 | 19 | 9.5 | 0.1388 | 129.91 | 7.2 | 8.5 | 1715 | −2.00 | not certifiable |
| 512 | 19 | 9.25 | 0.0702 | 128.93 | 14 | 17 | 1626 | −2.08 | not certifiable |
| 1024 | 16 | **10** | 0.5546 | 130.73 | 1.80 | 2.41 | 1600 | −1.36 | **certified** (128.65 bits) |
| 1024 | 16 | 9.25 | 0.1633 | 128.97 | 6.1 | 8.2 | 1369 | −1.58 | not certifiable |
| 2048 | 14 | **10** | 0.7263 | 131.13 | 1.38 | 1.83 | 1400 | −0.97 | **certified** (130.65 bits) |
| 2048 | 14 | 9.75 | 0.5952 | 130.84 | 1.68 | 2.23 | 1331 | −1.04 | **certified** (129.48 bits); non-integer |
| 2048 | 14 | 9.0 | 0.1433 | 128.79 | 7.0 | 9.3 | 1134 | −1.27 | not certifiable |

Reading of the table:

* **Weight.** Under a certifiable (first-order) design, raising the weight is a pure loss: the constraint is E[#freq ≥ Γ] < 1 whatever the entropy slack, Γ² at a fixed tail scales with w, and so Γ²·κ₂² ∝ w². d = 256: the smallest Γ on the 0.25 grid with a feasible union bound (exact marginals) is 10.75 / 10.75 / 11.00 / 11.25 for w = 23 / 24 / 25 / 26, giving 2658 / 2774 / 3025 / 3291 **[MC]**. Only an (unavailable) certificate for acceptance rates of 1 % and below would make w = 24, 25 attractive, and then for 0.1 – 0.2 bits at 70 – 640 retries per challenge.
* **Mixed ±1/±2 shells** are dominated at d ≥ 128: (22, 1) at d = 256 has 135.6 bits with κ₂² = 26, against 135.4 bits with κ₂² = 24 for (24, 0) **[computed]**.
* **Retries** only lengthen the XOF message the challenges are decoded from (not the proof). With the repo's pool rule (2^-161 run-out at a sizing rate one point below the measured one; `pool_len_port.py`, which reproduces the spec's D64/D128 pool table) **[computed]**:

| family | sizing rate | W = 1 | W = 8 | W = 64 | W = 256 |
|---|---|---|---|---|---|
| d = 256, T = 11 (K = 132) | 0.2955 | 322 cand. / 5.3 KB | 455 / 7.5 KB | 1151 / 19.0 KB | 2140 / 35.3 KB |
| d = 256, T = 12 | 0.4379 | 194 / 3.2 KB | 277 / 4.6 KB | 777 / 12.8 KB | 1445 / 23.8 KB |
| d = 512, T = 11 (K = 133) | 0.6252 | 115 / 1.9 KB | 161 / 2.7 KB | 544 / 9.0 KB | 1012 / 16.8 KB |
| d = 512, T = 10.5 | 0.4731 | 175 / 2.9 KB | 243 / 4.0 KB | 719 / 12.0 KB | 1337 / 22.2 KB |
| (shipped) d = 128, T = 13 (K = 130) | 0.5999 | — | 172 / 2.8 KB | 567 / 9.2 KB | — |

  The d = 256 in-range rate is unluckily low (C(256,23) = 0.528·2^109), which is why its pools are about twice those of d = 512.

### 3.2 Across ring dimensions

| d | shell | Γ | κ₂² | Γ²·κ₂² | log2 | unfiltered κ₁²·κ₂² (log2) | gain |
|---|---|---|---|---|---|---|---|
| 64 | (31, 11) | 18 (shipped) | 75 | 24300 | 14.57 | 53²·75 = 210675 (17.68) | 3.12 bits |
| 128 | (31, 0) | 13 (shipped) | 31 | 5239 | 12.36 | 29791 (14.86) | 2.51 |
| 128 | (31, 0) | 12.5 (certifiable, §4.5) | 31 | 4844 | 12.24 | | 2.62 |
| 256 | (23, 0) | 11 (proposed) | 23 | 2783 | 11.44 | 12167 (13.57) | 2.13 |
| 512 | (19, 0) | 11 (proposed) | 19 | 2299 | 11.17 | 6859 (12.74) | 1.58 |
| 512 | (19, 0) | 10.5 | 19 | 2095 | 11.03 | | 1.71 |
| 1024 | (16, 0) | 10 | 16 | 1600 | 10.64 | 4096 (12.00) | 1.36 |
| 2048 | (14, 0) | 10 | 14 | 1400 | 10.45 | 2744 (11.42) | 0.97 |

The gain shrinks with d because κ₁ = w falls while Γ is pinned near sqrt(w·ln d): the filter is worth most where the L1 bound is worst. The generated L2 SIS tables cover ring dimensions 32 … 512 only (`crates/akita-params/src/sis/generated_l2_sis_table/{q32,q64,q128}.rs` **[read]**), so d = 1024 and 2048 are informational.

## 4. Certificates for d = 256 (and 512, 1024, 2048)

Everything in this section is **[computed]** and exact unless marked. Files are listed in §7.

### 4.1 The repo's method, adapted literally (`d256_shipped_method/`)

The four d128 scripts with only the constants changed (D = 256, W = 23, Γ = 12, B = 529, eight new primes ≡ 1 mod 4096), degree 30, floating-point LP, 4096-interval Bernstein shift, shipped Sturm checker:

```
numerical optimum: 0.002968453610
shift: 1.631738318659e-03
q: 0.004600191929   p0: 0.411175433078
RESULT: ALL CHECKS PASS
Pr[Gamma(c) < 12 - 261/2^48] >= 0.411175433078      log2(N_raw*p0) = 129.795633980452
```

Moments 8 s (8 primes), `solve_dual.py` 187 s, checker 1 s. **This is a complete, exact certificate for (d, w, T) = (256, 23, 12)**: certified accepted fraction ≥ 0.4112 against 0.8415 ± 0.0002 by Monte Carlo.

The same method cannot reach T = 11. Two losses are visible in the log: the Bernstein-derived shift (0.00163) is more than half of the final q, and the LP is boxed to coefficients in ±100. But the real limit is the degree: the *optimal* degree-30 majorant gives (d/2)·q = 1.034 at T = 11, a vacuous bound.

### 4.2 Closed-form dual polynomial (`gen/cms_dual.py`, `gen/make_cert.py`)

For the tail [t, B] the optimal degree-n majorant is known in closed form (Chebyshev–Markov–Stieltjes / Karlin–Studden canonical representation): it is the Hermite interpolant with Q = 0, Q' = 0 at the quadrature nodes below t, Q(t) = 1, and Q = 1, Q' = 0 at the nodes above t, optionally with simple conditions Q(0) = 0 and Q(B) = 1 that use 0 ≤ X ≤ B. The nodes are the zeros of the kernel polynomial `v(x)ᵀ H⁻¹ v(t)` of the (weighted) Hankel matrix.

* The Hankel system is solved in exact rationals; the nodes are found with mpmath and **rounded to rationals**. For *any* ordered real nodes the interpolant satisfies the two inequalities (Rolle: Q' has exactly its forced zeros), so the rounding does not affect validity, only optimality by a negligible amount.
* The polynomial is converted exactly to the repo's shifted-Chebyshev basis, rounded to multiples of 2^-256 and shifted up by 2^-64 (more than the rounding can move it), so that the strict Sturm test passes. The shift costs 2^-64 instead of 3·10^-4 … 1.6·10^-3.
* Its Chebyshev coefficients reach 5·10^15 (degree 60) and 1.7·10^22 (degree 100). No double-precision LP with boxed coefficients can find such a polynomial; this is why the shipped search stalls at a suboptimal one.
* Soundness does not rest on any of this: `gen/check_cert.py` (the shipped d128 checker with the constants read from the certificate, plus a check that the CRT modulus exceeds the a-priori numerator bound) re-derives q from the exact moments and re-proves both inequalities by rational Sturm sequences.

Cross-checks: (i) the degree-30 polynomial for the shipped d = 128, T = 13 instance, written into the shipped certificate schema, is accepted by the **unmodified** `scripts/operator_norm/d128/check_cert.py` with p0 = 0.5507 (`d128/cert_d128_w31_gamma13_cms.json` in the work directory); (ii) tampering with the threshold or with one moment makes the checker fail; (iii) evaluating the d = 256 polynomials at 20,001 points per interval with 150-digit arithmetic gives minima 5.4·10^-20 = 2^-64 for both Q on [0, B] and Q − 1 on the tail; (iv) every certified q is above the Monte Carlo marginal tail (0.00543 > 0.5285/128 = 0.00413 at d = 256, T = 11).

### 4.3 Results

`h` is the fixed-point margin, `(d/2)q` the union-bound sum, "MC" the Monte Carlo acceptance of the predicate (± 0.0002).

| d | w | T | h | degree | (d/2)·q | certified p0 | certified log2(\|C0\|·p0) | MC acceptance | MC bits | make / check time |
|---|---|---|---|---|---|---|---|---|---|---|
| 256 | 23 | 12 | 261 | 30, repo LP | 0.5888 | 0.4112 | 129.796 | 0.8415 | 130.83 | 187 s / 1 s |
| 256 | 23 | 11 | 261 | 30, optimal | 1.0336 | — | vacuous | 0.5714 | 130.27 | |
| 256 | 23 | **11** | 261 | 60 | 0.7975 | **0.2025** | **128.774** | 0.5714 | 130.27 | 27 s / 35 s |
| 256 | 23 | **11** | 261 | 100 | 0.6946 | **0.3054** | **129.366** | 0.5714 | 130.27 | 384 s / 275 s |
| 512 | 19 | **11** | 215 | 60 | 0.4244 | **0.5756** | **131.960** | 0.7548 | 132.35 | 23 s / 27 s |
| 512 | 19 | 10.5 | 215 | 60 | 0.8137 | 0.1863 | 130.333 | 0.5721 | 131.95 | 35 s / 36 s |
| 512 | 19 | 10.5 | 215 | 80 | 0.7468 | 0.2532 | 130.775 | 0.5721 | 131.95 | 132 s / 117 s |
| 512 | 19 | 10.25 | 215 | 80 | 1.0186 | — | vacuous | 0.4605 | 131.64 | |
| 1024 | 16 | 10 | 182 | 60 | 0.8683 | 0.1317 | 128.655 | 0.5546 | 130.73 | 25 s / 24 s |
| 2048 | 14 | 10 | 159 | 60 | 0.4805 | 0.5195 | 130.648 | 0.7263 | 131.13 | 27 s / 29 s |
| 2048 | 14 | 9.75 | 159 | 60 | 0.7684 | 0.2316 | 129.482 | 0.5952 | 130.84 | 28 s / 26 s |

Every row with a certified p0 ended in `RESULT: ALL CHECKS PASS`. Moment generation (single core): d = 256, n = 100: 674 s (n = 60 would be about 90 s **[est]** from the n³ law); d = 512, n = 80: 696 s; d = 1024, n = 60: 382 s; d = 2048, n = 60: 703 s wall including pauses.

**So the d = 256 answer to "certified versus Monte Carlo" is: threshold 11, certified accepted fraction ≥ 0.3054 (≥ 0.2025 at degree 60) against 0.5714 ± 0.0002 measured.** The certificate is a statement about the true-norm subset ρ(c) < 11 − 261/2^48; the Monte Carlo number estimates the same probability and is not part of any proof.

### 4.4 What blocks a lower threshold

Decompose the gap at (256, 23, 11): true acceptance 0.571 **[MC]**; best possible first-order bound 1 − E[#] = 0.471 **[MC]**; certified 0.305 (degree 100), 0.203 (degree 60).

1. **The union bound (hard wall for this method).** `p0 = 1 − (d/2)q` needs E[#freq ≥ Γ] < 1 − 2^-(spare bits). At d = 256 that is E[#] < 0.882, and E[#] = 0.888 at Γ = 10.5, 1.14 at 10.25, 1.45 at 10 **[MC]**. No improvement of the marginal bound can pass Γ ≈ 10.5 – 10.75. The frequencies behave almost independently (acceptance ≈ exp(−E[#])), so a second-order Hunter–Worsley correction gains almost nothing; one would need third-order Bonferroni with certified *lower* bounds on all pairwise and upper bounds on all triple joint exceedances, i.e. multivariate exact moments and multivariate positivity certificates. That is a research project, not an adaptation, and it buys at most 0.28 bits (Γ = 10) to 0.35 bits (Γ = 9.75).
2. **The moment bound converges slowly.** Ratio of certified q to the true marginal tail at T = 11: 1.96 (degree 30), 1.74 (40), 1.51 (60), 1.31 (100). Γ = 10.75 would need a ratio ≤ 1.28, i.e. degree ≈ 120 or more **[est]**, for about 128.0 certified bits and 0.07 bits of Γ². Not worth it.
3. **Nothing in the pipeline scales badly with d.** The generator is O(d·w·n³); the exact Sturm check is the slowest step at high degree (275 s at degree 100, pure Python fractions).

### 4.5 Side results for the shipped dimensions

| d | T | degree | certified p0 | certified bits | note |
|---|---|---|---|---|---|
| 128 | 13 | 30 (shipped LP) | 0.4803 | 128.563 | shipped |
| 128 | 13 | 30 (closed form) | 0.5507 | 128.761 | accepted by the unmodified shipped checker |
| 128 | 13 | 60 | 0.6511 | 129.002 | would let `operator_norm_rates` price D128 at 129 instead of 128 |
| 128 | 12.5 | 60 | 0.4604 | 128.502 | lower threshold, −0.11 bits of Γ²; non-integer |
| 128 | 12.25 | 60 | 0.3324 **[not emitted, float evaluation of the exact rational]** | 128.03 | too thin |

For d = 64 the same treatment needs the mixed-shell generator at higher degree; from the Monte Carlo union terms (0.475 at 17.5, 0.610 at 17) Γ = 17.5 should be certifiable at degree ≈ 50 and Γ = 17 not **[est]**, a gain of 0.08 bits.

## 5. What a production change needs

Recommended parameters: **d = 256: shell (23, 0), threshold 11, margin 261; d = 512: shell (19, 0), threshold 11, margin 215.** Both keep the production shell, so the unfiltered L∞ route is unaffected.

1. **`crates/akita-challenges/src/config.rs`**
   * constants `D256_L2_OP_NORM_PM1_COUNT = 23`, `D512_L2_OP_NORM_PM1_COUNT = 19` (pm2 = 0);
   * `OperatorNormRejection::D256_SELECTIVE_L2 { threshold: 11, fractional_bits: 48, root_coordinate_error_units: 4, rounding_margin_units: 261 }` and `D512_SELECTIVE_L2 { threshold: 11, …, rounding_margin_units: 215 }`;
   * new arms in `OperatorNormRejection::validate`, `selective_l2_challenge_config`, `selective_l2_operator_norm_rejection`, plus `D256/D512_SELECTIVE_L2_CHALLENGE_CONFIG`;
   * the test `selective_l2_operator_norm_policies_are_dimension_and_family_typed` asserts `selective_l2_challenge_config(256) == None` and must change.
   * `threshold` is a `u32`. Threshold 10.5 at d = 512 would need a rational or squared threshold through `OpNormTable::decide_parts`; integer 11 costs 0.13 bits and avoids the type change.
2. **`crates/akita-challenges/src/sampler/mod.rs`**: two more `LazyLock<OpNormTable>` statics (`OpNormTable::new(256, 48, 23, 11)`, `OpNormTable::new(512, 48, 19, 11)`) with the `strict_threshold_contains_shrunken_subset` check, and the match arms in `ChallengePolicy::new`. `op_norm.rs` needs no change (generic in d; `ont-static-base` stays D64-only). Table memory is `2 · d · d/2 · 8` bytes: 0.5 MB at d = 256 and 2.1 MB at d = 512 against 131 KB at d = 128; predicate cost per candidate is w·d/2 multiply-adds: 2944 (d = 256) and 4864 (d = 512) against 1984 (d = 128). Worth a look for the zkVM guest verifier.
3. **`crates/akita-challenges/src/sampler/stream.rs`, `operator_norm_rates`**: one arm per policy with the pool sizing rate and the certified exponent. Suggested: D256 `accept: (2955, 10_000)`, `fail_bits: (50, 100)` (in-range 0.52771 × sizing 0.56; measured 0.5714 ± 0.0002), certified bits 129 with the degree-100 certificate or 128 with degree 60; D512 `accept: (6252, 10_000)`, `fail_bits: (141, 100)` (0.84487 × 0.74; measured 0.7548), certified bits 131. Update the pool tables in `sampler/stream/tests.rs` (`operator_norm_pools_match_the_specification`) with the values of §3.1, and the family lists in `sampler/stream/hint_tests.rs`, `sampler/indexed.rs`, `sampler/constant_time.rs`, `tests/indexed_preview.rs`, `fuzz/src/targets/challenges.rs`.
4. **Certificates**: `scripts/operator_norm/d256/` and `d512/` with the certificate JSON, the residue files, the checker and the generator scripts (ready in the work directory, §7); extend `scripts/operator_norm/README.md` and `scripts/tests/test_operator_norm_certificates.py` (its subprocess timeout is 180 s: the degree-60 checks take about 35 s, the degree-100 check 275 s, so either ship degree 60 – 80 or raise the timeout). New prime list (the shipped primes mostly stop at d = 128). Decide whether to keep the LP emitter or switch to the closed-form one; the checker is common.
5. **Planner / schedules**: nothing structural. `akita_schedules::candidate::selective_l2_inner_matrix` already takes `operator_norm_rejection(ring_dimension).threshold` as the challenge mass and falls back to κ₁, and the planner picks the L2 challenge through `selective_l2_challenge_config(d)` (`crates/akita-planner/src/schedule_params/candidate/recursive.rs:686`, `recursive/oracle.rs:67`, `suffix_dp/terminal.rs:84`, `crates/akita-schedules/src/artifact.rs:863`, `audit.rs:503`). The generated schedule catalogs, their digests and the fixtures change wherever a D256/D512 L2 route is selected, and D256/D512 L2 proofs change on the wire (the transcript binds shell and threshold; the fold proof of work is priced at the certified exponent, 2 – 3 bits below today's K = 131/132). The L2 SIS tables already cover D256 and D512; D1024/D2048 would also need table rows.
6. **Honest-response model**: `specs/selective-l2-fold-security-sizing.md` ("Measured challenge covariance") records an orbit/covariance measurement for D64 and D128 that the planner's 3 % source envelope relies on. It has to be repeated for the D256/D512 accepted distributions (not done here). Soundness does not depend on it.
7. **Docs**: `specs/selective-l2-fold-security-sizing.md` (the "Production certified families" table and the sentences "Other ring dimensions use … `gamma` = L1 norm", "does not add operator norm rejection outside D64 and D128"), `specs/sparse-challenge-stream.md` (family and pool tables), `specs/transcript-grinding.md`, `book/src/foundations/pcs-and-binding.md` (lines 194, 269), `docs/verifier-contract.md`, `fuzz/COVERAGE.md`, and the paper's Table 12 / §H.3.

## 6. Caveats

* Monte Carlo acceptance rates and "accepted bits [MC]" are estimates. Only the rows of §4.3 and §4.5 marked certified are proved, and they are proved for the true-norm subset under the table contract q = 48, ε ≤ 4. That ε ≤ 4 holds at d = 256 … 2048 was checked with a Python port of the table builder, not by running the Rust code; the runtime `strict_threshold_contains_shrunken_subset` check fails closed if it did not.
* The new checker is the shipped d128 checker generalised by me; it has not been reviewed. The moment generator is the shipped `d128/moments_mod.cpp`, unchanged, validated by the shipped exhaustive d = 8 test, by the closed form for M₂, by reproducing the shipped d128 moments with other primes, and by Monte Carlo.
* The figure of merit Γ²·κ₂² ignores bucketing of the collision norm to powers of two and everything else in the planner; it says how much norm² is available, not how many bytes.
* I used 3 cores for a few minutes while jobs overlapped; otherwise at most 2.

## 7. Files (all under `/tmp/claude-0/s/069108245065/scratchpad/opnorm/`)

* `d256/` — ready-to-move directory: `cert_d256_w23_gamma11_deg100.json`, `cert_d256_w23_gamma11_deg60.json`, `check_cert.py`, `make_cert.py`, `cms_dual.py`, `gen_moments.py`, `moments_mod.cpp`, `find_primes.py`, `primes4096.json`, `moments_n100.json`, 18 residue files. Run `python3 check_cert.py cert_d256_w23_gamma11_deg60.json`.
* `d512/` — same layout: `cert_d512_w19_gamma11_deg60.json`, `cert_d512_w19_gamma10p5_deg60.json`, `cert_d512_w19_gamma10p5_deg80.json`, 15 residue files.
* `d256_shipped_method/` — the literal adaptation of the d128 scripts for (256, 23, 12): `cert_d256_w23_gamma12.json`, `run.log`.
* `gen/` — generator and exploration: `certs/` (all certificates, including d128, d1024, d2048), `d{128,256,512,1024,2048}_w*/` moments and residues, `explore_*.log`, `cert_*.log`.
* `mc_opnorm.py`, `mc_tables.py`, `mc/*.npz`, `mc/run.log`, `mc/tables_shipped.md`, `mc/tables_heavier.md` — Monte Carlo.
* `root_table_port.py`, `pool_len_port.py` — ports of the Rust table builder and pool sizing.
* `d64/`, `d128/` — copies of the shipped directories (plus `d128/cert_d128_w31_gamma13_cms.json`); `d128_rerun/` — timing run of the shipped d128 pipeline.
