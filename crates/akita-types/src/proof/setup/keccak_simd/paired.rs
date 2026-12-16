//! Two SHAKE pages with independent rejection cursors.

mod permutation;

use super::{absorb_common_prefix, finalize_lane_before_squeeze, RC};
use crate::proof::setup::{field_modulus_bytes, public_matrix_prefix_bytes, AkitaSetupSeed};
use jolt_field::{CanonicalEncoding, Field, Prime64Offset59};
use std::any::TypeId;
use std::marker::PhantomData;

/// Shared SHAKE framing for a pair of public field pages. Construction
/// checks the CPU and the exact field whose random sampler reads LE u64s.
pub struct PairedFieldPages<F> {
    base: [u64; 25],
    tail: Vec<u8>,
    rate_words: usize,
    page_size: usize,
    field: PhantomData<F>,
}

impl<F: Field + CanonicalEncoding> PairedFieldPages<F> {
    /// Prepare the common absorb once for a sequence of page pairs.
    #[must_use]
    pub fn new(seed: &AkitaSetupSeed) -> Option<Self> {
        if TypeId::of::<F>() != TypeId::of::<Prime64Offset59>()
            || !std::arch::is_aarch64_feature_detected!("sha3")
        {
            return None;
        }
        let prefix = public_matrix_prefix_bytes(seed, &field_modulus_bytes::<F>());
        let rate_words = if seed.derivation.wide() { 21 } else { 17 };
        let (base, tail) = absorb_common_prefix(&prefix, rate_words);
        Some(Self {
            base,
            rate_words,
            tail: tail.to_vec(),
            page_size: seed.derivation.page_field_elements(),
            field: PhantomData,
        })
    }

    /// Visit a prefix of each page. Each pair is (page index, requested
    /// length), capped at the page boundary. The callback receives the lane,
    /// its accepted coefficient offset, and its value. Each lane is ordered.
    pub fn visit(&self, pages: [(usize, usize); 2], emit: impl FnMut(usize, usize, F)) {
        let states = pages.map(|(page, _)| {
            finalize_lane_before_squeeze(self.rate_words, &self.base, &self.tail, page as u64)
        });
        let lengths = pages.map(|(_, n)| n.min(self.page_size));
        self.visit_states(states, lengths, emit);
    }

    fn visit_states(
        &self,
        mut states: [[u64; 25]; 2],
        lengths: [usize; 2],
        mut emit: impl FnMut(usize, usize, F),
    ) {
        let mut positions = [0; 2];
        while positions != lengths {
            // SAFETY: construction requires AArch64 SHA3. The extern routine
            // operates on two adjacent 25-word arrays and 24 round constants.
            unsafe { permutation::permute(&mut states, &RC) }
            for (lane, state) in states.iter().enumerate() {
                consume_words(
                    &state[..self.rate_words],
                    lengths[lane],
                    &mut positions[lane],
                    |i, w| {
                        emit(lane, i, F::from_u64(w));
                    },
                );
            }
        }
    }

    pub(in crate::proof::setup) fn fill_pair(&self, first_page: usize, output: &mut [F]) {
        let (a, b) = output.split_at_mut(output.len().min(self.page_size));
        let pages = [
            (first_page, a.len()),
            (first_page.saturating_add(1), b.len()),
        ];
        self.visit(pages, |lane, i, value| {
            if lane == 0 {
                a[i] = value;
            } else {
                b[i] = value;
            }
        });
    }
}

#[inline]
fn consume_words(
    words: &[u64],
    length: usize,
    position: &mut usize,
    mut emit: impl FnMut(usize, u64),
) {
    for &word in words {
        if *position == length {
            break;
        }
        if word < u64::MAX - 58 {
            emit(*position, word);
            *position += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    const RATE_WORDS: usize = 21;
    use super::*;
    use crate::proof::setup::keccak_simd::keccak_f1600_scalar;
    use jolt_field::Ring;

    fn detect_sha3_with_env_contract() -> bool {
        let detected = std::arch::is_aarch64_feature_detected!("sha3");
        if std::env::var_os("AKITA_REQUIRE_AARCH64_SHA3").is_some() {
            assert!(
                detected,
                "AArch64 SHA3 feature is required by AKITA_REQUIRE_AARCH64_SHA3"
            );
        }
        if std::env::var_os("AKITA_REQUIRE_NO_AARCH64_SHA3").is_some() {
            assert!(
                !detected,
                "AArch64 SHA3 feature must be absent under AKITA_REQUIRE_NO_AARCH64_SHA3"
            );
        }
        detected
    }

    /// Exact algebraic inverse of `keccak_f1600_scalar`, used to craft pre-images
    /// whose first squeezed rate block hits rejected words `>= p` through the
    /// live paired assembly permutation.
    fn keccak_f1600_inverse(a: &mut [u64; 25]) {
        // Inverse of the circulant column-parity operator `1 + x + z*x^4` over
        // `GF(2)[x, z] / (x^5 - 1, z^64 - 1)`.
        const THETA_INV: [u64; 5] = [
            0xde26_bc4d_789a_f135,
            0x09af_135e_26bc_4d78,
            0xebc4_d789_af13_5e26,
            0x7135_e26b_c4d7_89af,
            0xcd78_9af1_35e2_6bc4,
        ];
        // Inverse (destination -> source) pi mapping and forward rho rotations.
        const PI_DST_TO_SRC: [usize; 25] = [
            0, 6, 12, 18, 24, 3, 9, 10, 16, 22, 1, 7, 13, 19, 20, 4, 5, 11, 17, 23, 2, 8, 14, 15,
            21,
        ];
        const RHO: [u32; 25] = [
            0, 1, 62, 28, 27, 36, 44, 6, 55, 20, 3, 10, 43, 25, 39, 41, 45, 15, 21, 8, 18, 2, 61,
            56, 14,
        ];

        for &rc in RC.iter().rev() {
            // Inverse iota.
            a[0] ^= rc;

            // Inverse chi on each 5-lane row.
            for y in 0..5 {
                let r = 5 * y;
                let yrow = [a[r], a[r + 1], a[r + 2], a[r + 3], a[r + 4]];
                for x in 0..5 {
                    a[r + x] = yrow[x]
                        ^ (!yrow[(x + 1) % 5]
                            & (yrow[(x + 2) % 5] ^ (!yrow[(x + 3) % 5] & yrow[(x + 4) % 5])));
                }
            }

            // Inverse pi and rho.
            let mut prev = [0u64; 25];
            for (dst, &src) in PI_DST_TO_SRC.iter().enumerate() {
                prev[src] = a[dst].rotate_right(RHO[src]);
            }
            *a = prev;

            // Inverse theta.
            let mut c_prime = [0u64; 5];
            for x in 0..5 {
                c_prime[x] = a[x] ^ a[x + 5] ^ a[x + 10] ^ a[x + 15] ^ a[x + 20];
            }
            let mut c = [0u64; 5];
            for i in 0..5 {
                for j in 0..5 {
                    let mut mask = THETA_INV[j];
                    let mut prod = 0u64;
                    while mask != 0 {
                        let k = mask.trailing_zeros();
                        prod ^= c_prime[i].rotate_left(k);
                        mask &= mask - 1;
                    }
                    c[(i + j) % 5] ^= prod;
                }
            }
            for x in 0..5 {
                let d = c[(x + 4) % 5] ^ c[(x + 1) % 5].rotate_left(1);
                a[x] ^= d;
                a[x + 5] ^= d;
                a[x + 10] ^= d;
                a[x + 15] ^= d;
                a[x + 20] ^= d;
            }
        }
    }

    fn scalar_lane_oracle(mut state: [u64; 25], length: usize) -> Vec<(usize, Prime64Offset59)> {
        let mut out = Vec::with_capacity(length);
        let mut pos = 0;
        while pos < length {
            keccak_f1600_scalar(&mut state);
            for &word in &state[..RATE_WORDS] {
                if pos == length {
                    break;
                }
                if word < u64::MAX - 58 {
                    out.push((pos, Prime64Offset59::from_u64(word)));
                    pos += 1;
                }
            }
        }
        out
    }

    enum LaneRejectionBehavior {
        Production,
        /// Named mutation: a rejected word in one lane also discards the next
        /// candidate position in the sibling lane, coupling the two cursors.
        CoupledSiblingShift,
    }

    fn check_crafted_lane_rejection_isolation(
        generator: &PairedFieldPages<Prime64Offset59>,
        behavior: LaneRejectionBehavior,
    ) -> Result<(), String> {
        let modulus = u64::MAX - 58;
        let mut target_rej = [0u64; 25];
        for (i, slot) in target_rej.iter_mut().enumerate() {
            *slot = 100 + i as u64;
        }
        // Inject three rejected words into the first squeezed rate block so this
        // lane must squeeze an extra block for one or two full rates.
        target_rej[1] = modulus;
        target_rej[4] = u64::MAX;
        target_rej[9] = modulus + 17;

        let mut target_clean = [0u64; 25];
        for (i, slot) in target_clean.iter_mut().enumerate() {
            *slot = 1000 + i as u64;
        }

        let mut init_rej = target_rej;
        keccak_f1600_inverse(&mut init_rej);
        let mut roundtrip = init_rej;
        keccak_f1600_scalar(&mut roundtrip);
        if roundtrip != target_rej {
            return Err("inverse permutation failed to recover rejected target state".into());
        }

        let mut init_clean = target_clean;
        keccak_f1600_inverse(&mut init_clean);
        let mut roundtrip_clean = init_clean;
        keccak_f1600_scalar(&mut roundtrip_clean);
        if roundtrip_clean != target_clean {
            return Err("inverse permutation failed to recover clean target state".into());
        }

        for (states, lengths) in [
            ([init_rej, init_clean], [RATE_WORDS, RATE_WORDS]),
            ([init_clean, init_rej], [RATE_WORDS, RATE_WORDS]),
            ([init_rej, init_clean], [2 * RATE_WORDS, 2 * RATE_WORDS]),
            ([init_clean, init_rej], [RATE_WORDS + 3, RATE_WORDS]),
        ] {
            let expected = [
                scalar_lane_oracle(states[0], lengths[0]),
                scalar_lane_oracle(states[1], lengths[1]),
            ];
            let mut actual = [Vec::new(), Vec::new()];
            match behavior {
                LaneRejectionBehavior::Production => {
                    generator.visit_states(states, lengths, |lane, i, value| {
                        actual[lane].push((i, value));
                    });
                }
                LaneRejectionBehavior::CoupledSiblingShift => {
                    let mut st = states;
                    let mut positions = [0usize; 2];
                    let mut skip_word = [0usize; 2];
                    while positions != lengths {
                        // SAFETY: caller already constructed `PairedFieldPages`.
                        unsafe { permutation::permute(&mut st, &RC) }
                        for (lane, state) in st.iter().enumerate() {
                            for &word in &state[..RATE_WORDS] {
                                if positions[lane] == lengths[lane] {
                                    break;
                                }
                                if skip_word[lane] > 0 {
                                    skip_word[lane] -= 1;
                                    continue;
                                }
                                if word < modulus {
                                    actual[lane]
                                        .push((positions[lane], Prime64Offset59::from_u64(word)));
                                    positions[lane] += 1;
                                } else {
                                    skip_word[1 - lane] += 1;
                                }
                            }
                        }
                    }
                }
            }
            for lane in 0..2 {
                if actual[lane] != expected[lane] {
                    return Err(format!(
                        "lane {lane} shifted under lengths {lengths:?}: mismatch against independent scalar oracle"
                    ));
                }
            }
        }
        Ok(())
    }

    #[test]
    fn rejection_keeps_accepted_offsets_across_rate_blocks() {
        let modulus = u64::MAX - 58;
        let mut position = 0;
        let mut accepted = Vec::new();
        for block in [&[modulus - 1, modulus, u64::MAX][..], &[0, 17, 23]] {
            consume_words(block, 3, &mut position, |i, x| accepted.push((i, x)));
        }
        assert_eq!(accepted, [(0, modulus - 1), (1, 0), (2, 17)]);
    }

    #[test]
    fn crafted_lane_rejection_does_not_shift_other_lane() {
        if !detect_sha3_with_env_contract() {
            return;
        }
        let seed = AkitaSetupSeed::shake128_paged_v1([0x41; 32]);
        let generator =
            PairedFieldPages::<Prime64Offset59>::new(&seed).expect("paired generator on sha3");
        check_crafted_lane_rejection_isolation(&generator, LaneRejectionBehavior::Production)
            .expect("crafted rejection in one lane must not shift the sibling lane");
    }

    #[test]
    fn crafted_lane_rejection_fails_under_coupled_sibling_shift_mutation() {
        if !detect_sha3_with_env_contract() {
            return;
        }
        let seed = AkitaSetupSeed::shake128_paged_v1([0x41; 32]);
        let generator =
            PairedFieldPages::<Prime64Offset59>::new(&seed).expect("paired generator on sha3");
        let err = check_crafted_lane_rejection_isolation(
            &generator,
            LaneRejectionBehavior::CoupledSiblingShift,
        )
        .expect_err("CoupledSiblingShift mutation must be caught by the lane isolation test");
        assert!(
            err.contains("shifted"),
            "expected shifted-lane failure diagnostic, got: {err}"
        );
    }
}
