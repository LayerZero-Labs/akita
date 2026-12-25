//! Operator-norm-filtered coefficient-packing draws for the projected L2 norm
//! check (#538).
//!
//! A packed fold draws each challenge `c(Y)` in the subring `Z[Y]/(Y^s + 1)`
//! and embeds it by `Y -> X^(d_A / s)`. After a coefficient permutation,
//! multiplication by the embedded challenge is `d_A / s` copies of
//! multiplication by `c(Y)`, so both have the same operator norm
//! (`specs/subring-coefficient-packing.md`, "L2 norm under the subring
//! embedding"). The subring's certified filter therefore bounds the embedded
//! challenge by the same threshold, and a packed fold whose A collision is
//! priced by the operator norm may draw under it. The draw itself is the
//! subring family's draw: [`FoldChallengeFamily`](crate::FoldChallengeFamily)
//! decodes a packing family with the same shell, pool and predicate as an
//! evaluation-trace family of dimension `s`. Its symmetry, when it has one,
//! acts in the subring before the embedding, and the block structure above
//! carries the subring's response-mean identity to the A ring.

use crate::operator_norm::OPERATOR_NORM_CERTIFICATES;
use crate::{FoldChallengeDistribution, OperatorNormRejection};

impl FoldChallengeDistribution {
    /// Certified filter a projected-L2 level draws this family under at
    /// `ring_d`, if the certificate table has a row for exactly this family.
    ///
    /// Unlike [`Self::operator_norm_rejection`], this reads every row,
    /// whatever route selects it: each row's certificate bounds the operator
    /// norm of every challenge its predicate accepts, which is all the norm
    /// check's A price needs.
    #[must_use]
    pub fn projected_l2_operator_norm_rejection(
        &self,
        ring_d: usize,
    ) -> Option<OperatorNormRejection> {
        let config = self.signed_sparse()?;
        OPERATOR_NORM_CERTIFICATES
            .iter()
            .find(|row| row.ring_dimension == ring_d && row.config == *config)
            .map(|row| row.rejection)
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "test code")]
mod tests {
    use super::*;
    use crate::operator_norm::OperatorNormCertificate;
    use crate::{
        Challenges, FoldChallengeDrawDomain, FoldChallengeFamily, FoldChallengeSymmetry, FoldDraw,
        ProverFoldDraw, SparseChallenge, SparseChallengeConfig, VerifierFoldDraw,
        D128_SELECTIVE_L2_CHALLENGE_CONFIG, D64_SELECTIVE_L2_CHALLENGE_CONFIG,
    };
    use akita_error::AkitaError;

    /// Embedding stride `d_A / s` of the A ring the tests embed into.
    const STRIDE: usize = 2;

    /// Serves every message from one fixed-seed SplitMix64 stream.
    struct SeededDraw(u64);

    impl FoldDraw for SeededDraw {
        fn draw_message<T>(
            &mut self,
            len: usize,
            decode: impl FnOnce(&[u8]) -> Result<Option<T>, AkitaError>,
        ) -> Result<Option<T>, AkitaError> {
            let mut message = Vec::with_capacity(len);
            while message.len() < len {
                self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
                let mut z = self.0;
                z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
                message.extend_from_slice(&(z ^ (z >> 31)).to_le_bytes());
            }
            message.truncate(len);
            decode(&message)
        }
    }

    fn packing(row: &OperatorNormCertificate, filtered: bool) -> FoldChallengeFamily {
        FoldChallengeFamily::new(
            FoldChallengeDrawDomain::SubringCoefficientPacking {
                challenge_subring_dimension: row.ring_dimension,
            },
            row.ring_dimension,
            row.config,
            filtered.then_some(row.rejection),
        )
        .unwrap()
    }

    fn draw(family: &FoldChallengeFamily, seed: u64) -> Challenges {
        SeededDraw(seed)
            .draw_fold_challenges(family, 16, 4)
            .unwrap()
            .expect("a pool sized at 2^-161 does not run out on these seeds")
    }

    /// Largest `|c(ζ)|` over the roots `ζ` of `X^d + 1`, in floating point.
    /// Multiplication by `c` in `R[X]/(X^d + 1)` is a normal operator with
    /// these eigenvalues, so this is its operator norm.
    fn operator_norm(challenge: &SparseChallenge, d: usize) -> f64 {
        (0..d)
            .map(|k| {
                let (re, im) = challenge.positions.iter().zip(&challenge.coeffs).fold(
                    (0.0, 0.0),
                    |(re, im), (&position, &coeff)| {
                        // `ζ^p = exp(iπ m / d)` with `m = (2k + 1) p mod 2d`.
                        let m = ((2 * k + 1) * position as usize) % (2 * d);
                        let angle = std::f64::consts::PI * m as f64 / d as f64;
                        let coeff = f64::from(coeff);
                        (re + coeff * angle.cos(), im + coeff * angle.sin())
                    },
                );
                re.hypot(im)
            })
            .fold(0.0, f64::max)
    }

    #[test]
    fn filtered_packing_draw_is_the_filtered_subring_draw_embedded() {
        for row in OPERATOR_NORM_CERTIFICATES {
            let s = row.ring_dimension;
            let packed = packing(row, true);
            let subring = FoldChallengeFamily::new(
                FoldChallengeDrawDomain::EvaluationTrace,
                s,
                row.config,
                Some(row.rejection),
            )
            .unwrap();
            assert_eq!(packed.message_len(64), subring.message_len(64));
            assert_eq!(packed.set_bits(), row.accepted_set_bits);
            let drawn = draw(&packed, 1);
            let expected = draw(&subring, 1);
            assert_eq!(drawn.as_slice(), expected.as_slice(), "D{s}");

            let embedded = drawn
                .embed_subring_positions(s, STRIDE, s * STRIDE)
                .unwrap();
            assert_eq!(embedded.len(), expected.len());
            for (ambient, challenge) in embedded.as_slice().iter().zip(expected.as_slice()) {
                assert_eq!(ambient.coeffs, challenge.coeffs);
                let positions: Vec<u32> = challenge
                    .positions
                    .iter()
                    .map(|&position| position * STRIDE as u32)
                    .collect();
                assert_eq!(ambient.positions.as_slice(), positions.as_slice());
            }
        }
    }

    #[test]
    fn filtered_packing_draws_meet_the_certified_operator_bound() {
        for row in OPERATOR_NORM_CERTIFICATES {
            let s = row.ring_dimension;
            let threshold = f64::from(row.rejection.threshold);
            let mut unfiltered_above = 0;
            for seed in 0..3 {
                let filtered = draw(&packing(row, true), seed);
                let embedded = filtered
                    .embed_subring_positions(s, STRIDE, s * STRIDE)
                    .unwrap();
                for (challenge, ambient) in filtered.as_slice().iter().zip(embedded.as_slice()) {
                    let norm = operator_norm(challenge, s);
                    assert!(norm < threshold, "D{s}: accepted norm {norm}");
                    let ambient_norm = operator_norm(ambient, s * STRIDE);
                    assert!((ambient_norm - norm).abs() < 1e-9, "D{s}: embedding");
                }
                unfiltered_above += draw(&packing(row, false), seed)
                    .as_slice()
                    .iter()
                    .filter(|challenge| operator_norm(challenge, s) >= threshold)
                    .count();
            }
            // The unfiltered shell exceeds the threshold, so the bound above
            // is the filter's doing.
            assert!(unfiltered_above > 0, "D{s}");
        }
    }

    #[test]
    fn prover_and_verifier_draw_the_same_symmetrized_challenges() {
        const SESSION: &[u8] = b"symmetrized-fold-draw";
        for row in OPERATOR_NORM_CERTIFICATES {
            let family = packing(row, true)
                .with_symmetry(FoldChallengeSymmetry::SignedAutomorphism)
                .unwrap();
            assert_eq!(family.symmetry(), FoldChallengeSymmetry::SignedAutomorphism);
            assert_eq!(family.set_bits(), row.accepted_set_bits);
            assert_eq!(
                family.collision_operator_bound(),
                u128::from(row.rejection.threshold)
            );
            let mut prover = akita_transcript::new_prover_channel(SESSION);
            let drawn = ProverFoldDraw::new(&mut prover, 1, 0)
                .draw_fold_challenges(&family, 16, 2)
                .unwrap()
                .expect("a pool sized at 2^-161 does not run out on this transcript");
            let proof = prover.narg_string().to_vec();
            let mut verifier = akita_transcript::new_verifier_channel(SESSION, &proof);
            let replayed = VerifierFoldDraw::new(&mut verifier, 1, 0)
                .draw_fold_challenges(&family, 16, 2)
                .unwrap()
                .unwrap();
            assert_eq!(
                drawn.as_slice(),
                replayed.as_slice(),
                "D{}",
                row.ring_dimension
            );
        }
    }

    #[test]
    fn only_a_filtered_family_is_symmetrized() {
        let row = &OPERATOR_NORM_CERTIFICATES[0];
        let filtered = packing(row, true);
        assert_eq!(filtered.symmetry(), FoldChallengeSymmetry::Identity);
        assert_eq!(
            filtered.with_symmetry(FoldChallengeSymmetry::Identity),
            Ok(filtered)
        );
        assert!(matches!(
            packing(row, false).with_symmetry(FoldChallengeSymmetry::SignedAutomorphism),
            Err(AkitaError::InvalidSetup(_))
        ));
    }

    #[test]
    fn projected_l2_filter_is_the_one_certified_row_of_the_family() {
        let lookup = |s: usize, config: SparseChallengeConfig| {
            FoldChallengeDistribution::SignedSparse(config).projected_l2_operator_norm_rejection(s)
        };
        let d64 = D64_SELECTIVE_L2_CHALLENGE_CONFIG;
        let d128 = D128_SELECTIVE_L2_CHALLENGE_CONFIG;
        assert_eq!(
            lookup(64, d64),
            Some(OperatorNormRejection::D64_SELECTIVE_L2)
        );
        assert_eq!(
            lookup(128, d128),
            Some(OperatorNormRejection::D128_SELECTIVE_L2)
        );
        assert_eq!(
            lookup(
                64,
                SparseChallengeConfig::production_for_ring_dim(64).unwrap()
            ),
            None
        );
        assert_eq!(lookup(64, d128), None);
    }

    #[test]
    fn packing_filter_outside_the_certificate_table_is_a_typed_error() {
        let packing_64 = FoldChallengeDrawDomain::SubringCoefficientPacking {
            challenge_subring_dimension: 64,
        };
        let production_64 = SparseChallengeConfig::production_for_ring_dim(64).unwrap();
        for (config, rejection) in [
            (production_64, OperatorNormRejection::D64_SELECTIVE_L2),
            (
                D64_SELECTIVE_L2_CHALLENGE_CONFIG,
                OperatorNormRejection::D128_SELECTIVE_L2,
            ),
        ] {
            assert!(matches!(
                FoldChallengeFamily::new(packing_64, 64, config, Some(rejection)),
                Err(AkitaError::InvalidSetup(_))
            ));
        }
        assert!(matches!(
            FoldChallengeFamily::new(
                packing_64,
                128,
                D128_SELECTIVE_L2_CHALLENGE_CONFIG,
                Some(OperatorNormRejection::D128_SELECTIVE_L2),
            ),
            Err(AkitaError::InvalidInput(_))
        ));
    }
}
