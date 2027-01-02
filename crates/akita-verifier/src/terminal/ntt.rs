//! Exact negacyclic NTT kernels for terminal verifier matrix relations.

use akita_algebra::CyclotomicRing;
use akita_error::AkitaError;
use jolt_field::{CanonicalEncoding, Field};

use crate::prepared_cache::{TerminalNttCache, TERMINAL_I16_LOG_BASIS};

/// Compute the terminal prepared negacyclic matrix product for signed-i16 rings.
pub(super) fn centered_rows<F, const D: usize>(
    terminal_ntt: &TerminalNttCache,
    num_rows: usize,
    rhs: &[[i16; D]],
) -> Result<Vec<CyclotomicRing<F, D>>, AkitaError>
where
    F: Field + CanonicalEncoding + akita_serialization::AkitaSerialize,
{
    let _span = tracing::info_span!(
        "terminal_ntt_a_product",
        ring_d = D,
        num_rows,
        num_cols = rhs.len()
    )
    .entered();
    if num_rows == 0 || rhs.is_empty() {
        return Ok(vec![CyclotomicRing::zero(); num_rows]);
    }
    terminal_ntt
        .get::<D>()?
        .mat_vec_i16(TERMINAL_I16_LOG_BASIS, num_rows, rhs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prepared_cache::{
        terminal_ntt_cache_requirement, TerminalNttCacheRequirement, TERMINAL_I16_ABS_BOUND,
    };
    use akita_algebra::ntt::ifma52::ifma52_enabled;
    use akita_algebra::ntt::tables::{Q128_NUM_PRIMES, Q32_NUM_PRIMES};
    use akita_config::proof_optimized::fp128::OneHot;
    use akita_params::{FlatMatrix, PolynomialGroupLayout, ScheduleLookupKey};
    use akita_types::{
        ntt_cache_requires_exactness_tail, prepare_ntt_cache, AkitaExpandedSetup,
        AkitaSetupDescriptor, AkitaVerifierSetup, NttCacheMode, SetupPrefixVerifierRegistry,
    };
    use jolt_field::Ring;
    use jolt_field::{Prime128Offset275 as F, Prime32Offset99 as F32, Prime64Offset59 as F64};
    use std::sync::Arc;

    const D: usize = 64;

    fn centered_inner_product<F, const D: usize>(
        lhs: &[CyclotomicRing<F, D>],
        rhs: &[[i16; D]],
    ) -> Result<CyclotomicRing<F, D>, AkitaError>
    where
        F: Field + CanonicalEncoding + akita_serialization::AkitaSerialize,
    {
        if lhs.len() != rhs.len() {
            return Err(AkitaError::InvalidProof);
        }
        if lhs.is_empty() {
            return Ok(CyclotomicRing::zero());
        }
        let rhs_abs_bound = 1u64
            .checked_shl(TERMINAL_I16_LOG_BASIS - 1)
            .ok_or(AkitaError::InvalidProof)?;
        let flat = FlatMatrix::from_ring_slice(lhs);
        let matrix = flat.ring_view::<D>(1, lhs.len())?;
        let prepared = prepare_ntt_cache(
            matrix,
            NttCacheMode::ExactNegacyclic {
                width: lhs.len(),
                rhs_abs_bound,
            },
        )?;
        prepared
            .mat_vec_i16::<F>(TERMINAL_I16_LOG_BASIS, 1, rhs)?
            .pop()
            .ok_or(AkitaError::InvalidProof)
    }

    fn q128_base_cache_bytes(entries: usize) -> usize {
        let bytes_per_coefficient = if ifma52_enabled() {
            3 * core::mem::size_of::<u64>()
        } else {
            Q128_NUM_PRIMES * core::mem::size_of::<i32>()
        };
        entries * D * bytes_per_coefficient
    }

    fn matrix() -> Vec<CyclotomicRing<F, D>> {
        (0..10)
            .map(|entry| {
                CyclotomicRing::from_coefficients(std::array::from_fn(|coefficient| {
                    F::from_i64(((entry * 17 + coefficient * 5) % 31) as i64 - 15)
                }))
            })
            .collect()
    }

    fn expected(
        matrix: &[CyclotomicRing<F, D>],
        rhs: &[CyclotomicRing<F, D>],
    ) -> Vec<CyclotomicRing<F, D>> {
        matrix
            .chunks_exact(rhs.len())
            .map(|row| {
                row.iter()
                    .zip(rhs)
                    .fold(CyclotomicRing::zero(), |sum, (lhs, rhs)| {
                        sum + (*lhs * *rhs)
                    })
            })
            .collect()
    }

    fn verifier_setup<const R: usize>(matrix: &[CyclotomicRing<F, R>]) -> AkitaVerifierSetup<F> {
        AkitaVerifierSetup::from_parts(
            Arc::new(
                AkitaExpandedSetup::from_trusted_seed_derived_parts_unchecked(
                    AkitaSetupDescriptor {
                        max_num_vars: 1,
                        max_num_batched_polys: 1,
                        num_field_elements: matrix.len(),
                        setup_seed: [9; 32].into(),
                    },
                    FlatMatrix::from_ring_slice(matrix),
                ),
            ),
            SetupPrefixVerifierRegistry::new([9; 32].into()),
        )
        .expect("matching public-matrix identity")
    }

    fn centered_rings(values: &[[i16; D]]) -> Vec<CyclotomicRing<F, D>> {
        values
            .iter()
            .map(|ring| {
                CyclotomicRing::from_coefficients(ring.map(|value| F::from_i64(i64::from(value))))
            })
            .collect()
    }

    fn terminal_cache<F: Field + CanonicalEncoding>(
        setup: &AkitaVerifierSetup<F>,
        prefix_len: usize,
        width: usize,
    ) -> Result<TerminalNttCache, AkitaError> {
        TerminalNttCache::prepare(
            setup,
            [TerminalNttCacheRequirement {
                ring_dimension: D,
                prefix_len,
                width,
            }],
        )
    }

    /// With A = [1, X], a block of raw digits [u, 1] X^(D-1) has
    /// t = u X^(D-1) - 1. Its recomposition (u + 8) X^(D-1) gives
    /// e = (u + 8) Y^(S-1) at packing point one.
    #[test]
    fn packing_terminal_checks_raw_a_rows_and_recomposed_consistency() {
        use crate::terminal::direct::{
            verify_terminal_ring_relations, verify_terminal_rows, LastBlockDigests,
            TerminalChallenges, TerminalClaim, TerminalFields,
        };
        use akita_challenges::{Challenges, SparseChallenge, SparseChallengeConfig};
        use akita_params::golomb_rice::{golomb_rice_encode_vec, golomb_rice_zigzag_width};
        use akita_params::{
            BasisMode, CommittedGroupParams, OpeningMethod, SisModulusProfileId,
            SubringCoefficientPackingGeometry, TerminalFoldParams, TerminalResponseShape,
        };
        use akita_transcript::field_digest;
        use akita_types::{
            GroupFoldChallenges, PreparedSubringCoefficientPackingPoint, RingVec,
            SubringCoefficientPackingTables,
        };
        use jolt_field::{One, Zero};
        const A: usize = 128;
        const S: usize = 64;
        let config = SparseChallengeConfig::production_for_ring_dim(S).unwrap();
        let matrix = [CyclotomicRing::<F, A>::one(), CyclotomicRing::x()];
        let setup = verifier_setup(&matrix);
        let cache = TerminalNttCache::prepare(
            &setup,
            [TerminalNttCacheRequirement {
                ring_dimension: A,
                prefix_len: 2,
                width: 2,
            }],
        )
        .unwrap();
        for (blocks, zero_witness) in [(1usize, false), (3, false), (1, true)] {
            let group = CommittedGroupParams::params_only(
                SisModulusProfileId::Q128Offset6A23801F,
                A,
                3,
                1,
                1,
                1,
                config,
            )
            .with_decomp(1, blocks, 2, 1, 1)
            .unwrap();
            let mut params = TerminalFoldParams::from_expanded_group(group);
            params.opening_method = OpeningMethod::SubringCoefficientPacking {
                challenge_subring_dimension: S,
            };
            let cap = 128;
            params.response_shape = TerminalResponseShape::derive(&params, cap).unwrap();
            let geometry = SubringCoefficientPackingGeometry::try_new(1, A, S).unwrap();
            // Select the last live block and its last coefficient.
            let point: Vec<F> = (0..params.recursive_opening_num_vars().unwrap())
                .map(|bit| F::from_bool(((blocks * A - 1) >> bit) & 1 != 0))
                .collect();
            let tables = SubringCoefficientPackingTables::new(
                PreparedSubringCoefficientPackingPoint::new(
                    geometry,
                    BasisMode::Lagrange,
                    blocks,
                    1,
                    point.len(),
                    &point,
                )
                .unwrap(),
            )
            .unwrap();
            let mut z = [0i64; 2 * A];
            let mut e = vec![F::zero(); blocks * S];
            let mut t = vec![F::zero(); blocks * A];
            let mut draws = Vec::new();
            for block in 0..blocks {
                let u = block as i64 + 1;
                e[(block + 1) * S - 1] = F::from_i64(u + 8);
                t[block * A] = -F::one();
                t[(block + 1) * A - 1] = F::from_i64(u);
                let challenge = SparseChallenge {
                    positions: (0..config.weight()).map(|j| j as u32).collect(),
                    coeffs: (0..config.weight())
                        .map(|j| if j < config.count_pm1 { 1 } else { 2 })
                        .collect(),
                };
                // Multiply the two raw digits by c(X^2) independently of the verifier.
                for (&j, &c) in challenge.positions.iter().zip(&challenge.coeffs) {
                    let index = A - 1 + 2 * j as usize;
                    let signed = if index < A {
                        i64::from(c)
                    } else {
                        -i64::from(c)
                    };
                    z[index % A] += u * signed;
                    z[A + index % A] += signed;
                }
                draws.push(challenge);
            }
            let challenges = GroupFoldChallenges::from_sample(
                params.fold_challenge_family().unwrap(),
                &params.inner.matrix,
                1,
                Challenges::from_sparse(draws, blocks, 1).unwrap(),
            )
            .unwrap();
            // With a zero witness even a bogus inverse would give the right
            // blocks and digests. Only the unit checks can reject a zero draw.
            let mut target = F::from_u64(blocks as u64 + 8);
            if zero_witness {
                z.fill(0);
                e.fill(F::zero());
                t.fill(F::zero());
                target = F::zero();
            }
            let (e, last_e) = params.split_last_e_block(&e).unwrap();
            let (t, last_t) = params.split_last_t_block(&t).unwrap();
            let digests = LastBlockDigests {
                e: field_digest(last_e),
                t: field_digest(last_t),
            };
            let payload = golomb_rice_encode_vec(
                &z,
                params.response_shape.layout.groups[0].z_rice_low_bits,
                golomb_rice_zigzag_width(cap),
            )
            .unwrap();
            let z = z.map(|value| i16::try_from(value).unwrap());
            let claim = TerminalClaim::Packing {
                tables,
                kappa: Vec::new(),
                target,
            };
            verify_terminal_ring_relations(
                &cache,
                &challenges,
                &claim,
                &params,
                TerminalFields {
                    e: &RingVec::from_coeffs(e.to_vec()),
                    t: &RingVec::from_coeffs(t.to_vec()),
                    z_payload: &payload,
                },
                &digests,
            )
            .unwrap();

            // Hold the transcript fixed and mutate only one input per call.
            let edits: &[&str] = if zero_witness {
                &["zero S", "zero A"]
            } else if blocks == 1 {
                &["target"]
            } else {
                &["e digest", "t digest", "sent e", "sent t"]
            };
            for &edit in edits {
                let mut claim = claim.clone();
                let (mut e, mut t) = (e.to_vec(), t.to_vec());
                let mut hashes = LastBlockDigests {
                    e: digests.e,
                    t: digests.t,
                };
                let mut subring = challenges.canonical().as_slice().to_vec();
                let mut ambient = challenges.ambient_a().as_slice().to_vec();
                let zero = SparseChallenge {
                    positions: Default::default(),
                    coeffs: Default::default(),
                };
                match edit {
                    "e digest" => hashes.e[0] ^= 1,
                    "t digest" => hashes.t[0] ^= 1,
                    "sent e" => e[0] += F::one(),
                    "sent t" => t[0] += F::one(),
                    "zero S" => subring[blocks - 1] = zero,
                    "zero A" => ambient[blocks - 1] = zero,
                    "target" => {
                        let TerminalClaim::Packing { target, .. } = &mut claim else {
                            unreachable!()
                        };
                        *target += F::one();
                    }
                    _ => unreachable!(),
                }
                assert_eq!(
                    verify_terminal_rows::<F, F, A>(
                        &cache,
                        TerminalChallenges {
                            ambient_a: &ambient,
                            subring: Some(&subring)
                        },
                        &claim,
                        &params,
                        TerminalFields {
                            e: &RingVec::from_coeffs(e),
                            t: &RingVec::from_coeffs(t),
                            z_payload: &payload,
                        },
                        &hashes,
                        &z,
                    ),
                    Err(AkitaError::InvalidProof),
                    "{edit}",
                );
            }
        }
    }

    #[test]
    fn terminal_i16_path_materializes_the_selected_exact_profile() {
        let matrix = matrix();
        let setup = verifier_setup(&matrix);
        let centered = (0..5)
            .map(|column| {
                std::array::from_fn(|coefficient| match (column + coefficient) % 5 {
                    0 => i16::MIN,
                    1 => -1024,
                    2 => -1,
                    3 => 1023,
                    _ => i16::MAX,
                })
            })
            .collect::<Vec<_>>();
        let needs_tail =
            ntt_cache_requires_exactness_tail::<F, D>(centered.len(), TERMINAL_I16_ABS_BOUND)
                .expect("tail capability");
        let cache = terminal_cache(&setup, 10, centered.len()).expect("terminal cache");
        assert_eq!(
            centered_rows(&cache, 2, &centered).expect("mixed i16 terminal matvec"),
            expected(&matrix, &centered_rings(&centered))
        );
        // Both the IFMA52 and scalar profiles cover this shape with the
        // 14-bit tail.
        assert_eq!(
            cache.cache_bytes(),
            q128_base_cache_bytes(10)
                + usize::from(needs_tail) * 10 * D * core::mem::size_of::<i16>()
        );
    }

    #[test]
    fn terminal_cache_rejects_an_undersized_setup_without_panicking() {
        let matrix = matrix();
        let setup = verifier_setup(&matrix[..1]);
        assert!(matches!(
            terminal_cache(&setup, 10, 5),
            Err(AkitaError::InvalidSetup(_))
        ));
    }

    #[test]
    fn q32_terminal_i16_width_uses_the_selected_exact_layout() {
        let matrix = (0..10)
            .map(|entry| {
                CyclotomicRing::<F32, D>::from_coefficients(std::array::from_fn(|coefficient| {
                    F32::from_i64(((entry * 17 + coefficient * 5) % 31) as i64 - 15)
                }))
            })
            .collect::<Vec<_>>();
        let setup = AkitaVerifierSetup::from_parts(
            Arc::new(
                AkitaExpandedSetup::from_trusted_seed_derived_parts_unchecked(
                    AkitaSetupDescriptor {
                        max_num_vars: 1,
                        max_num_batched_polys: 1,
                        num_field_elements: matrix.len(),
                        setup_seed: [8; 32].into(),
                    },
                    FlatMatrix::from_ring_slice(&matrix),
                ),
            ),
            SetupPrefixVerifierRegistry::new([8; 32].into()),
        )
        .expect("matching public-matrix identity");
        let rhs = vec![[i16::MAX; D]; 5];
        let needs_tail =
            ntt_cache_requires_exactness_tail::<F32, D>(rhs.len(), TERMINAL_I16_ABS_BOUND)
                .expect("q32 terminal capability");
        let cache = terminal_cache(&setup, 10, rhs.len()).expect("q32 terminal cache");
        let actual = centered_rows(&cache, 2, &rhs).expect("q32 i16 terminal matvec");
        let centered_rhs = rhs
            .iter()
            .map(|ring| {
                CyclotomicRing::from_coefficients(ring.map(|value| F32::from_i64(i64::from(value))))
            })
            .collect::<Vec<_>>();
        let expected = matrix
            .chunks_exact(rhs.len())
            .map(|row| {
                row.iter()
                    .zip(&centered_rhs)
                    .fold(CyclotomicRing::zero(), |sum, (lhs, rhs)| {
                        sum + (*lhs * *rhs)
                    })
            })
            .collect::<Vec<_>>();
        assert_eq!(actual, expected);
        let base_bytes_per_coefficient = if ifma52_enabled() {
            core::mem::size_of::<u64>()
        } else {
            Q32_NUM_PRIMES * core::mem::size_of::<i32>()
        };
        let tail_bytes_per_coefficient = usize::from(needs_tail) * core::mem::size_of::<i16>();
        assert_eq!(
            cache.cache_bytes(),
            10 * D * (base_bytes_per_coefficient + tail_bytes_per_coefficient)
        );
    }

    #[test]
    fn dynamic_d128_inner_product_matches_schoolbook() {
        const D128: usize = 128;
        const WIDTH: usize = 17;
        let lhs = (0..WIDTH)
            .map(|column| {
                CyclotomicRing::<F64, D128>::from_coefficients(std::array::from_fn(|index| {
                    F64::from_i64(((column * 11 + index * 7) % 29) as i64 - 14)
                }))
            })
            .collect::<Vec<_>>();
        let rhs = (0..WIDTH)
            .map(|column| std::array::from_fn(|index| ((column * 5 + index * 3) % 31) as i16 - 15))
            .collect::<Vec<_>>();
        let expected =
            lhs.iter()
                .zip(&rhs)
                .fold(CyclotomicRing::<F64, D128>::zero(), |sum, (lhs, rhs)| {
                    let rhs = CyclotomicRing::from_coefficients(
                        rhs.map(|coefficient| F64::from_i64(i64::from(coefficient))),
                    );
                    sum + *lhs * rhs
                });
        assert_eq!(
            centered_inner_product(&lhs, &rhs).expect("exact dynamic terminal inner product"),
            expected
        );
    }

    #[test]
    fn schedule_requirement_prepares_one_terminal_entry() {
        let catalog = akita_config::test_support::workspace_schedule_catalog::<OneHot>(
            akita_params::ChunkedWitnessCfg::default_non_chunked(),
        )
        .expect("workspace schedule catalog");
        let group = PolynomialGroupLayout::new(15, 1);
        let schedule = catalog
            .resolve_key(&ScheduleLookupKey::single(group))
            .expect("adaptive schedule")
            .schedule()
            .clone();
        let requirement = terminal_ntt_cache_requirement(&schedule).expect("requirement");
        let field_len = requirement
            .prefix_len
            .checked_mul(requirement.ring_dimension)
            .expect("terminal setup field length");
        let setup = AkitaVerifierSetup::from_parts(
            Arc::new(
                AkitaExpandedSetup::from_trusted_seed_derived_parts_unchecked(
                    AkitaSetupDescriptor {
                        max_num_vars: 1,
                        max_num_batched_polys: 1,
                        num_field_elements: field_len,
                        setup_seed: [9; 32].into(),
                    },
                    FlatMatrix::from_flat_data(vec![F::from_i64(0); field_len]),
                ),
            ),
            SetupPrefixVerifierRegistry::new([9; 32].into()),
        )
        .expect("matching public-matrix identity");

        let cache =
            TerminalNttCache::prepare(&setup, [requirement, requirement]).expect("terminal cache");
        assert!(cache.cache_bytes() > 0);
        assert!(TerminalNttCache::default().cache_bytes() == 0);
    }

    #[test]
    fn wide_entry_serves_a_shorter_narrower_product() {
        let matrix = matrix();
        let setup = verifier_setup(&matrix);
        let wide_rhs = (0..5)
            .map(|column| {
                std::array::from_fn(|coefficient| ((column * 7 + coefficient) % 17) as i16 - 8)
            })
            .collect::<Vec<_>>();
        let narrow = TerminalNttCacheRequirement {
            ring_dimension: D,
            prefix_len: 6,
            width: 3,
        };
        let wide = TerminalNttCacheRequirement {
            prefix_len: 10,
            width: 5,
            ..narrow
        };
        let cache = TerminalNttCache::prepare(&setup, [narrow, wide]).expect("joined cache");
        assert_eq!(
            cache.cache_bytes(),
            terminal_cache(&setup, 10, 5).unwrap().cache_bytes()
        );

        assert_eq!(
            centered_rows(&cache, 2, &wide_rhs).expect("wide product"),
            expected(&matrix, &centered_rings(&wide_rhs)),
        );
        let narrow_rhs = &wide_rhs[..3];
        assert_eq!(
            centered_rows(&cache, 2, narrow_rhs).expect("narrow product"),
            expected(&matrix[..6], &centered_rings(narrow_rhs)),
        );
    }

    #[test]
    fn missing_ring_dimension_is_an_invalid_setup() {
        let setup = verifier_setup(&matrix());
        let cache = terminal_cache(&setup, 10, 5).expect("terminal cache");
        let rhs = vec![[1i16; 32]; 5];
        assert!(matches!(
            centered_rows::<F, 32>(&cache, 2, &rhs),
            Err(AkitaError::InvalidSetup(_))
        ));
        assert!(matches!(
            centered_rows::<F, D>(&TerminalNttCache::default(), 2, &[[1i16; D]; 5]),
            Err(AkitaError::InvalidSetup(_))
        ));
    }
}
