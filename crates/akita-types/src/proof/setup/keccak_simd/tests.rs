#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use shake::Shake128 as SetupShake;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
const RATE_WORDS: usize = 21;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
const RATE_BYTES: usize = 8 * RATE_WORDS;
use super::*;
use crate::proof::setup::{
    derive_public_matrix_prefix, range, sample_akita_setup_seed, AkitaSetupSeed, SmallModulusMatrix,
};
use akita_params::sis::{SmallCommitPrime, SmallModulusMatrixKey};
use jolt_field::{Fp32, Prime64Offset59, Zero};
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use shake::digest::{ExtendableOutput, Update, XofReader};

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn squeeze_one_page_scalar_reference(prefix: &[u8], page_idx: u64, num_blocks: usize) -> Vec<u8> {
    let mut xof = SetupShake::default();
    xof.update(prefix);
    xof.update(&page_idx.to_le_bytes());
    let mut reader = xof.finalize_xof();
    let mut out = vec![0u8; num_blocks * RATE_BYTES];
    XofReader::read(&mut reader, &mut out);
    out
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn squeeze_one_page_local_scalar(prefix: &[u8], page_idx: u64, num_blocks: usize) -> Vec<u8> {
    let (base_state, tail) = absorb_common_prefix(prefix, RATE_WORDS);
    let mut state = finalize_lane_before_squeeze(RATE_WORDS, &base_state, tail, page_idx);
    let mut out = vec![0u8; num_blocks * RATE_BYTES];
    for blk in 0..num_blocks {
        keccak_f1600_scalar(&mut state);
        let off = blk * RATE_BYTES;
        for (chunk, &w) in out[off..off + RATE_BYTES]
            .chunks_exact_mut(8)
            .zip(&state[..RATE_WORDS])
        {
            chunk.copy_from_slice(&w.to_le_bytes());
        }
    }
    out
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn setup_shake_kat_matches_fips202_and_shake_crate() {
    // FIPS 202 vectors from Python hashlib, independent of the Rust XOF.
    let empty128: [u8; 32] = [
        0x7f, 0x9c, 0x2b, 0xa4, 0xe8, 0x8f, 0x82, 0x7d, 0x61, 0x60, 0x45, 0x50, 0x76, 0x05, 0x85,
        0x3e, 0xd7, 0x3b, 0x80, 0x93, 0xf6, 0xef, 0xbc, 0x88, 0xeb, 0x1a, 0x6e, 0xac, 0xfa, 0x66,
        0xef, 0x26,
    ];
    let empty_expected: [u8; 32] = [
        0x46, 0xb9, 0xdd, 0x2b, 0x0b, 0xa8, 0x8d, 0x13, 0x23, 0x3b, 0x3f, 0xeb, 0x74, 0x3e, 0xeb,
        0x24, 0x3f, 0xcd, 0x52, 0xea, 0x62, 0xb8, 0x1b, 0x82, 0xb5, 0x0c, 0x27, 0x64, 0x6e, 0xd5,
        0x76, 0x2f,
    ];
    let kat128: [u8; 32] = [
        0xcd, 0x4d, 0x19, 0xc6, 0x6e, 0x7b, 0x65, 0xdd, 0x53, 0x8b, 0x3a, 0xa5, 0xc1, 0x62, 0xb8,
        0x43, 0x10, 0x14, 0x3c, 0x7a, 0xfc, 0x99, 0x0a, 0x10, 0xab, 0x7b, 0x59, 0x57, 0x4e, 0xb6,
        0x50, 0x78,
    ];
    let kat_expected: [u8; 32] = [
        0x9a, 0x31, 0xef, 0x9a, 0x92, 0x05, 0xaa, 0x9c, 0xfd, 0x81, 0x5a, 0xfb, 0xfd, 0x08, 0x43,
        0x6c, 0x4e, 0xe8, 0x15, 0xe3, 0x36, 0xef, 0xa3, 0x6d, 0x76, 0x92, 0x2d, 0x49, 0x94, 0xba,
        0xfd, 0x66,
    ];

    for (msg, expected, words) in [
        (&b""[..], empty_expected, 17),
        (&b"akita-setup-kat"[..], kat_expected, 17),
        (&b""[..], empty128, 21),
        (&b"akita-setup-kat"[..], kat128, 21),
    ] {
        let (mut state, tail) = absorb_common_prefix(msg, words);
        let mut buf = [0u8; RATE_BYTES];
        buf[..tail.len()].copy_from_slice(tail);
        buf[tail.len()] ^= SHAKE_SUFFIX;
        buf[words * 8 - 1] ^= PAD_END;
        for (w, bytes) in state[..words].iter_mut().zip(buf.chunks_exact(8)) {
            *w ^= u64::from_le_bytes(bytes.try_into().expect("8 bytes"));
        }
        keccak_f1600_scalar(&mut state);
        let mut got = [0u8; 32];
        for (chunk, &w) in got.chunks_exact_mut(8).zip(&state[..4]) {
            chunk.copy_from_slice(&w.to_le_bytes());
        }
        assert_eq!(got, expected);

        let mut ref_out = [0u8; 32];
        if words == 21 {
            let mut xof = SetupShake::default();
            xof.update(msg);
            XofReader::read(&mut xof.finalize_xof(), &mut ref_out);
        } else {
            let mut xof = shake::Shake256::default();
            xof.update(msg);
            XofReader::read(&mut xof.finalize_xof(), &mut ref_out);
        }
        assert_eq!(got, ref_out);
    }
}

#[cfg(target_arch = "aarch64")]
#[test]
fn aarch64_sha3_permutations_match_scalar() {
    if !std::arch::is_aarch64_feature_detected!("sha3") {
        return;
    }
    let mut x = 0x9e37_79b9_7f4a_7c15_u64;
    let mut next = || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    };
    for _ in 0..64 {
        let s0: [u64; 25] = std::array::from_fn(|_| next());
        let s1: [u64; 25] = std::array::from_fn(|_| next());
        let s2: [u64; 25] = std::array::from_fn(|_| next());

        let (mut e0, mut e1, mut e2) = (s0, s1, s2);
        keccak_f1600_scalar(&mut e0);
        keccak_f1600_scalar(&mut e1);
        keccak_f1600_scalar(&mut e2);

        // SAFETY: `sha3` feature is verified at the start of this test.
        unsafe {
            let mut v2 = aarch64_sha3::pack_pair(&s0, &s1);
            aarch64_sha3::keccak_f1600_x2(&mut v2);
            let (g0, g1) = aarch64_sha3::unpack_pair(&v2);
            assert_eq!(g0, e0);
            assert_eq!(g1, e1);

            let mut v3 = aarch64_sha3::pack_pair(&s0, &s1);
            let mut g2 = s2;
            aarch64_sha3::keccak_f1600_x3(&mut v3, &mut g2);
            let (h0, h1) = aarch64_sha3::unpack_pair(&v3);
            assert_eq!(h0, e0);
            assert_eq!(h1, e1);
            assert_eq!(g2, e2);
        }
    }
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn batched_squeezed_bytes_match_scalar_across_seeds_labels_and_page_counts() {
    let seeds: [[u8; 32]; 3] = [[0u8; 32], [0x5a; 32], sample_akita_setup_seed().seed];
    let labels: [&[u8]; 3] = [
        PublicMatrixDerivation::Shake128PagedV1.field_domain(),
        PublicMatrixDerivation::Shake128PagedV1.residue_domain(),
        // 94 framing bytes leave four index bytes on each side of the boundary.
        &[0x42; RATE_BYTES - 98],
    ];
    let num_blocks = 5;

    for seed in seeds {
        for label in labels {
            let mut prefix = Vec::new();
            push_len_prefixed(&mut prefix, b"domain", label);
            push_len_prefixed(&mut prefix, b"seed", &seed);
            push_page_prefix(&mut prefix);

            for page_count in [1usize, 2, 3, 4, 5, 7, 9, 10] {
                let expected: Vec<Vec<u8>> = (0..page_count)
                    .map(|p| squeeze_one_page_scalar_reference(&prefix, p as u64, num_blocks))
                    .collect();

                let width = simd_batch_width();
                let mut actual = Vec::with_capacity(page_count);
                let mut start = 0;
                while start < page_count {
                    let lanes = (page_count - start).min(width);
                    #[cfg(target_arch = "aarch64")]
                    if lanes >= 2 && std::arch::is_aarch64_feature_detected!("sha3") {
                        // SAFETY: `sha3` feature is verified above and `2 <= lanes <= 3`.
                        let batch = unsafe {
                            aarch64_sha3::squeeze_pages_x3::<RATE_WORDS>(
                                &prefix, start, lanes, num_blocks,
                            )
                        };
                        actual.extend(batch);
                        start += lanes;
                        continue;
                    }
                    for p in start..start + lanes {
                        actual.push(squeeze_one_page_local_scalar(&prefix, p as u64, num_blocks));
                    }
                    start += lanes;
                }
                assert_eq!(
                    actual,
                    expected,
                    "squeezed bytes mismatch label_len={} page_count={page_count}",
                    label.len()
                );
            }
        }
    }
}

#[test]
fn batched_field_pages_match_scalar_prime64_and_fp32() {
    let seeds = [
        sample_akita_setup_seed(),
        AkitaSetupSeed::shake256_paged_v1([0x11; 32]),
        AkitaSetupSeed::shake128_paged_v1([0xfe; 32]),
    ];
    for seed in &seeds {
        for n in [
            1usize,
            4096,
            4097,
            4096 * 2 + 17,
            4096 * 3 + 17,
            4096 * 4 + 5,
            4096 * 5 + 11,
            4096 * 8,
            4096 * 9 + 5,
            4096 * 17 + 13,
        ] {
            let batched = derive_public_matrix_prefix::<Prime64Offset59>(n, seed);
            let mut scalar = vec![Prime64Offset59::zero(); n];
            let page_size = seed.derivation.page_field_elements();
            for (p, chunk) in scalar.chunks_mut(page_size).enumerate() {
                range::fill_page(seed, p, 0, chunk);
            }
            assert_eq!(
                batched.as_field_slice(),
                scalar.as_slice(),
                "Prime64Offset59 n={n}"
            );
        }
    }
    let seed = sample_akita_setup_seed();
    type SmallF = Fp32<251>;
    for n in [1usize, 4096 * 2 + 11, 4096 * 4 + 7, 4096 * 9 + 3] {
        let batched = derive_public_matrix_prefix::<SmallF>(n, &seed);
        let mut scalar = vec![SmallF::zero(); n];
        let page_size = seed.derivation.page_field_elements();
        for (p, chunk) in scalar.chunks_mut(page_size).enumerate() {
            range::fill_page(&seed, p, 0, chunk);
        }
        assert_eq!(
            batched.as_field_slice(),
            scalar.as_slice(),
            "Fp32<251> n={n}"
        );
    }
}

#[test]
fn batched_small_modulus_pages_match_scalar() {
    let seeds = [
        sample_akita_setup_seed(),
        AkitaSetupSeed::shake128_paged_v1([0x27; 32]),
    ];
    for seed in &seeds {
        for prime in [12_289u32, 65_521u32, 8_404_993u32, 1_073_741_789u32] {
            // Covers 1 page, 2 pages, 3 pages, 4 pages, 5 pages, and 9 pages
            // (both multiples and non-multiples of lane widths 2, 3, 4, 8).
            for (rows, cols, ring_dim) in [
                (1, 1, 64),
                (3, 17, 128),
                (4, 32, 128),
                (5, 32, 128),
                (9, 32, 128),
            ] {
                let key = SmallModulusMatrixKey {
                    prime: SmallCommitPrime::try_new(prime).expect("prime"),
                    ring_dimension: ring_dim,
                    rows,
                    cols,
                };
                let matrix =
                    SmallModulusMatrix::<Prime64Offset59>::derive(seed, key).expect("derive");
                let page_size = seed.derivation.page_field_elements();
                let mut expected = vec![0i32; rows * cols * ring_dim];
                for (p, chunk) in expected.chunks_mut(page_size).enumerate() {
                    super::super::small_modulus::fill_residue_page_scalar(
                        seed,
                        seed.derivation.residue_domain(),
                        &key,
                        p,
                        chunk,
                    );
                }
                assert_eq!(
                    matrix.centered(),
                    expected.as_slice(),
                    "prime={prime} shape=({rows},{cols},{ring_dim})"
                );
                let field_only =
                    SmallModulusMatrix::<Prime64Offset59>::derive_field_only(seed, key)
                        .expect("derive_field_only");
                assert!(!field_only.has_centered());
                assert_eq!(
                    field_only.field().as_field_slice(),
                    matrix.field().as_field_slice(),
                    "field_only prime={prime} shape=({rows},{cols},{ring_dim})"
                );
            }
        }
    }
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn compaction_matches_branching_oracle_across_masks_and_primes() {
    fn oracle(words: &[u64; RATE_WORDS], modulus: u64, mask: u64, half: u64) -> Vec<i32> {
        let mut out = Vec::new();
        for &w in words {
            for raw in [w & 0xffff_ffff, w >> 32] {
                let c = raw & mask;
                if c < modulus {
                    out.push(if c > half {
                        -((modulus - c) as i32)
                    } else {
                        c as i32
                    });
                }
            }
        }
        out
    }

    for modulus in [3u64, 12_289u64, 8_404_993u64, 1_073_741_789u64] {
        let mask = (1u64 << (u64::BITS - modulus.leading_zeros())) - 1;
        let half = (modulus - 1) / 2;
        let reject_val = modulus;
        let accept_vals = [0u64, 1, half, half + 1, modulus - 1];

        // Exhaustively cover all 16 4-bit acceptance patterns per NEON vector,
        // plus all 4 patterns on the 2-candidate tail word.
        for pattern in 0u32..16 {
            let mut words = [0u64; RATE_WORDS];
            for (w_idx, slot) in words.iter_mut().enumerate() {
                let lo_idx = (w_idx * 2) % 4;
                let hi_idx = (w_idx * 2 + 1) % 4;
                let lo_acc = (pattern & (1 << lo_idx)) != 0;
                let hi_acc = (pattern & (1 << hi_idx)) != 0;
                let lo = if lo_acc {
                    accept_vals[(w_idx + pattern as usize) % accept_vals.len()]
                } else {
                    reject_val
                };
                let hi = if hi_acc {
                    accept_vals[(w_idx + 1 + pattern as usize) % accept_vals.len()]
                } else {
                    reject_val
                };
                // Set high masked-off bits to ensure masking is exact.
                let garbage_hi = (!mask) & 0xffff_ffff;
                *slot = (lo | garbage_hi) | ((hi | garbage_hi) << 32);
            }
            let expected = oracle(&words, modulus, mask, half);
            let sampler = ResidueSampler::new(modulus, false);

            #[cfg(target_arch = "aarch64")]
            {
                let mut buf = [0i32; 2 * RATE_WORDS + 4];
                let count = compact_residue_block(&words, sampler, &mut buf);
                assert_eq!(
                    &buf[..count],
                    expected.as_slice(),
                    "compact_residue_block modulus={modulus} pattern={pattern:04b}"
                );
            }

            let mut buf_portable = [0i32; 2 * RATE_WORDS + 4];
            let count_portable =
                compact_residue_block_branchless(&words, sampler, &mut buf_portable);
            assert_eq!(
                &buf_portable[..count_portable],
                expected.as_slice(),
                "branchless modulus={modulus} pattern={pattern:04b}"
            );
        }
    }
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn wide_compaction_matches_remainder_for_every_mask() {
    for q in [3u64, 12_289, 8_404_993, 1_073_741_789] {
        let sampler = ResidueSampler::new(q, true);
        let limit = (1u64 << 32) - (1u64 << 32) % q;
        let last = limit - q;
        let accepted = [0, q, last, last + q / 2, last + q / 2 + 1, limit - 1];
        for pattern in 0..16 {
            let mut words = [0u64; RATE_WORDS];
            let mut expected = Vec::new();
            for i in 0..2 * RATE_WORDS {
                let x = if pattern & (1 << (i % 4)) != 0 {
                    accepted[(i + i / 4) % accepted.len()]
                } else if i % 2 == 0 {
                    limit
                } else {
                    u64::from(u32::MAX)
                };
                words[i / 2] |= x << (32 * (i % 2));
                if x < limit {
                    expected.push(((x + q / 2) % q) as i32 - (q / 2) as i32);
                }
            }
            let mut buf = [0; 2 * RATE_WORDS + 4];
            let count = compact_residue_block_branchless(&words, sampler, &mut buf);
            assert_eq!(&buf[..count], expected.as_slice());
            let mut actual = [0; 2 * RATE_WORDS + 4];
            #[cfg(target_arch = "aarch64")]
            let n = compact_residue_block(&words, sampler, &mut actual);
            #[cfg(target_arch = "x86_64")]
            let n = consume_residue_block(&words, sampler, &mut actual, 0);
            assert_eq!(&actual[..n], expected.as_slice(), "q={q}, mask={pattern}");
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn avx2_batched_pages_match_scalar() {
    if !std::arch::is_x86_feature_detected!("avx2") {
        return;
    }
    let seed = sample_akita_setup_seed();
    let page_size = seed.derivation.page_field_elements();

    // Field pages via x86_avx2::fill_field_pages_x4 (2, 3, and 4 lanes, with short tail).
    let modulus_be = super::super::field_modulus_bytes::<Prime64Offset59>();
    let leading_zero_bytes = modulus_be.iter().take_while(|&&b| b == 0).count();
    let canonical_bytes = (32 - leading_zero_bytes).max(4);
    let mut field_prefix = Vec::with_capacity(288);
    push_len_prefixed(&mut field_prefix, b"domain", seed.derivation.field_domain());
    push_len_prefixed(
        &mut field_prefix,
        b"derivation",
        seed.derivation.field_tag(),
    );
    push_len_prefixed(
        &mut field_prefix,
        b"page_field_elements",
        &(page_size as u64).to_le_bytes(),
    );
    push_len_prefixed(&mut field_prefix, b"seed", &seed.seed);
    push_len_prefixed(&mut field_prefix, b"field", &modulus_be);
    push_page_prefix(&mut field_prefix);

    for n in [page_size * 2, page_size * 3 + 17, page_size * 4] {
        let num_lanes = n.div_ceil(page_size);
        let mut got = vec![Prime64Offset59::zero(); n];
        // SAFETY: AVX2 availability checked at entry; `num_lanes <= 4`.
        unsafe {
            x86_avx2::fill_field_pages_x4::<17, _>(
                &field_prefix,
                page_size,
                canonical_bytes,
                0,
                &mut got,
                num_lanes,
            );
        }
        let mut expected = vec![Prime64Offset59::zero(); n];
        for (p, chunk) in expected.chunks_mut(page_size).enumerate() {
            range::fill_page(&seed, p, 0, chunk);
        }
        assert_eq!(got, expected, "avx2 field pages n={n}");
    }

    // Small-modulus residue pages via x86_avx2::fill_residue_pages_x4 across bit widths.
    for prime in [65_521u32, 8_404_993u32, 1_073_741_789u32] {
        let key = SmallModulusMatrixKey {
            prime: SmallCommitPrime::try_new(prime).expect("prime"),
            ring_dimension: 128,
            rows: 4,
            cols: 31,
        };
        let modulus = u64::from(prime);
        let mut res_prefix = Vec::with_capacity(384);
        push_len_prefixed(&mut res_prefix, b"domain", seed.derivation.residue_domain());
        push_len_prefixed(
            &mut res_prefix,
            b"derivation",
            seed.derivation.residue_tag(),
        );
        push_len_prefixed(
            &mut res_prefix,
            b"page_field_elements",
            &(page_size as u64).to_le_bytes(),
        );
        push_len_prefixed(&mut res_prefix, b"seed", &seed.seed);
        push_len_prefixed(&mut res_prefix, b"modulus", &modulus.to_le_bytes());
        push_len_prefixed(
            &mut res_prefix,
            b"ring_dimension",
            &(key.ring_dimension as u64).to_le_bytes(),
        );
        push_len_prefixed(&mut res_prefix, b"rows", &(key.rows as u64).to_le_bytes());
        push_len_prefixed(&mut res_prefix, b"cols", &(key.cols as u64).to_le_bytes());
        push_page_prefix(&mut res_prefix);

        let entries = key.rows * key.cols * key.ring_dimension;
        let num_lanes = entries.div_ceil(page_size);
        assert!((2..=4).contains(&num_lanes));
        let mut got = vec![0i32; entries];
        // SAFETY: AVX2 availability checked at entry; `num_lanes <= 4`.
        unsafe {
            x86_avx2::fill_residue_pages_x4::<17>(
                &res_prefix,
                page_size,
                modulus,
                0,
                &mut got,
                num_lanes,
            );
        }
        let mut expected = vec![0i32; entries];
        for (p, chunk) in expected.chunks_mut(page_size).enumerate() {
            super::super::small_modulus::fill_residue_page_scalar(
                &seed,
                seed.derivation.residue_domain(),
                &key,
                p,
                chunk,
            );
        }
        assert_eq!(got, expected, "avx2 residue pages prime={prime}");
    }
}
