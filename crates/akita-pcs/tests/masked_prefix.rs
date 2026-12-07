//! End-to-end tests for the masked prefix of a zero-knowledge opening:
//! pad-layout derivation (`count_masked_prefix`), masked proving
//! (`prove_masked_prefix`), masked verification (`verify_masked_prefix`),
//! residual witness export (`ResidualExportKernel`), and clear-opening
//! rejection for `IS_ZK = true` configurations.

use crate::common;
use akita_config::proof_optimized::fp128::OneHot;
use akita_config::{policy_of, CommitmentConfig, TrustedScheduleCatalog};
use akita_cpu_backend::{CpuBackend, GroupContext, OneHotPoly};
use akita_error::AkitaError;
use akita_params::sis::CommittedSourceClass;
use akita_params::whiteout::{WhiteoutConfig, ZkOpeningSchedule};
use akita_params::{
    BasisMode, ChunkedWitnessCfg, CommittedGroupBatchProfile, PolynomialGroupLayout,
    ScheduleLookupKey,
};
use akita_pcs::AkitaCommitmentScheme;
use akita_planner::find_zk_schedule;
use akita_prover::{
    batched_prove_embedded, prove_masked_prefix, BackendRegistry, FixedFoldRoute,
    SelectedProverOpeningData,
};
use akita_transcript::{check_channel, new_prover_channel, new_verifier_channel, ProtocolSiteId};
use akita_types::zk::{CompressedImage, ImageCompression, ImageCompressor};
use akita_types::{GroupBatchStatement, MaskedOpeningClaims, OpeningClaims, PolynomialGroupClaims};
use akita_verifier::SetupPolicy;
use jolt_field::{CanonicalEncoding, One, Ring, Zero};
use jolt_zk::masking::{
    AffineRow, CommittedPads, CommittedPadsView, OperandShapeDomain, PadIndex, ResidualRelation,
    ResidualRows,
};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

type F = <OneHot as CommitmentConfig>::Field;
type E = <OneHot as CommitmentConfig>::ExtField;

#[derive(Clone, Copy, Debug)]
struct TestZkOneHot;

impl CommitmentConfig for TestZkOneHot {
    type Field = F;
    type ExtField = E;

    const RING_DIMENSION_SCHEDULE: akita_config::RingDimensionSchedule =
        OneHot::RING_DIMENSION_SCHEDULE;
    const EXT_DEGREE: usize = OneHot::EXT_DEGREE;
    const IS_ZK: bool = true;

    fn schedule_family_name() -> &'static str {
        "test_zk_onehot_masked_prefix"
    }

    fn decomposition() -> akita_params::DecompositionParams {
        OneHot::decomposition()
    }

    fn ring_challenge_config(
        d: usize,
    ) -> Result<akita_challenges::SparseChallengeConfig, AkitaError> {
        OneHot::ring_challenge_config(d)
    }

    fn sis_modulus_profile() -> akita_params::SisModulusProfileId {
        OneHot::sis_modulus_profile()
    }

    fn opening_basis_range() -> (u32, u32) {
        OneHot::opening_basis_range()
    }

    fn inner_basis_range() -> (u32, u32) {
        OneHot::inner_basis_range()
    }

    fn committed_source_class() -> CommittedSourceClass {
        OneHot::committed_source_class()
    }

    fn recursive_setup_planning() -> bool {
        OneHot::recursive_setup_planning()
    }
}

/// Deterministic linear stub compressor with a distinct payload length so the
/// test proves both `CutPayload` and `MaskedReplay::successor_payload_len`
/// route the cut level's `u_a` through `akita_types::zk::ImageCompressor`.
struct LinearCutStub {
    expected_image_len: usize,
    payload_len: usize,
}

impl LinearCutStub {
    fn check_len(&self, image_len: usize) -> Result<(), AkitaError> {
        if image_len != self.expected_image_len {
            return Err(AkitaError::InvalidSize {
                expected: self.expected_image_len,
                actual: image_len,
            });
        }
        Ok(())
    }
}

impl ImageCompression<F> for LinearCutStub {
    fn payload_len(&self, image_len: usize) -> Result<usize, AkitaError> {
        self.check_len(image_len)?;
        Ok(self.payload_len)
    }

    fn witness_len(&self, image_len: usize) -> Result<usize, AkitaError> {
        self.check_len(image_len)?;
        Ok(image_len)
    }

    fn reconstruct(&self, image_len: usize, witness: &[i8]) -> Result<Vec<F>, AkitaError> {
        self.check_len(image_len)?;
        if witness.len() != image_len {
            return Err(AkitaError::InvalidSize {
                expected: image_len,
                actual: witness.len(),
            });
        }
        Ok(witness.iter().map(|&d| F::from_i64(i64::from(d))).collect())
    }

    fn reconstruct_transpose(&self, image_len: usize, weights: &[F]) -> Result<Vec<F>, AkitaError> {
        self.check_len(image_len)?;
        if weights.len() != image_len {
            return Err(AkitaError::InvalidSize {
                expected: image_len,
                actual: weights.len(),
            });
        }
        Ok(weights.to_vec())
    }

    fn check(&self, image_len: usize, payload: &[F], witness: &[i8]) -> Result<(), AkitaError> {
        self.check_len(image_len)?;
        if payload.len() != self.payload_len || witness.len() != image_len {
            return Err(AkitaError::InvalidProof);
        }
        Ok(())
    }
}

impl ImageCompressor<F> for LinearCutStub {
    fn compress(&self, image: &[F]) -> Result<CompressedImage<F>, AkitaError> {
        self.check_len(image.len())?;
        let mut payload = vec![F::zero(); self.payload_len];
        for (idx, &coeff) in image.iter().enumerate() {
            let slot = idx % self.payload_len;
            payload[slot] += coeff * F::from_u64((idx as u64) + 1);
        }
        Ok(CompressedImage {
            payload,
            witness: vec![0i8; image.len()],
        })
    }
}

/// Evaluate the multilinear extension of `digits` at a `HIGH_TO_LOW` point.
fn evaluate_mle_high_to_low(digits: &[i8], point: &[F]) -> F {
    let mut layer = vec![F::zero(); 1usize << point.len()];
    for (dst, &digit) in layer.iter_mut().zip(digits.iter()) {
        *dst = F::from_i64(i64::from(digit));
    }
    for &coord in point {
        let half = layer.len() / 2;
        let mut next = Vec::with_capacity(half);
        for i in 0..half {
            let lo = layer[i];
            let hi = layer[i + half];
            next.push(lo + coord * (hi - lo));
        }
        layer = next;
    }
    layer[0]
}

#[test]
fn masked_prefix_prove_verify_count_and_residual_roundtrip() {
    common::init_rayon_pool();
    common::run_on_large_stack(|| {
        const NUM_VARS: usize = 16;
        const NUM_POLYS: usize = 2;
        const DOMAIN: &[u8] = b"akita-masked-prefix-e2e";

        let chunking = ChunkedWitnessCfg::default_non_chunked();
        let policy = policy_of::<TestZkOneHot>(chunking);
        let source_contract = TestZkOneHot::committed_source_contract().unwrap();
        let zk_cfg = WhiteoutConfig::new(2, 7, 80, 128).unwrap();
        let zk_schedule = ZkOpeningSchedule::from_config(zk_cfg);
        let key = ScheduleLookupKey::single(PolynomialGroupLayout::new(NUM_VARS, NUM_POLYS));
        let planned = find_zk_schedule(
            &key,
            source_contract,
            &[],
            &policy,
            TestZkOneHot::ring_challenge_config,
            zk_schedule,
        )
        .expect("plan ZK schedule");
        let schedule = planned.schedule;
        let profiles = CommittedGroupBatchProfile::from_profiles(vec![
            schedule.root.params.own_group().profile,
        ])
        .unwrap();
        let catalog = TrustedScheduleCatalog::<TestZkOneHot>::try_from_rows(
            [(profiles, schedule.clone())],
            chunking,
        )
        .expect("admit ZK catalog");
        let scheme = AkitaCommitmentScheme::<TestZkOneHot>::new(catalog.clone());
        let setup = scheme.setup_prover(NUM_VARS, NUM_POLYS).unwrap();

        let backend = CpuBackend::<F, E>::new(setup.expanded.clone()).unwrap();
        let chunk_size = akita_config::unit_onehot_source_chunk_size::<TestZkOneHot>().unwrap();
        let chunks_per_poly = (1usize << NUM_VARS) / chunk_size;
        let polys = (0..NUM_POLYS)
            .map(|p| OneHotPoly::<F, u8>::new(chunk_size, vec![Some(p as u8); chunks_per_poly]))
            .collect::<Result<Vec<_>, _>>()
            .unwrap();
        let source = backend.import_source(polys).unwrap();
        let commit_out = backend
            .commit(
                &catalog,
                &source,
                GroupContext::scheduler_without_precommitted_groups(),
            )
            .unwrap();
        let committed_group = commit_out.committed_group;
        let commitment_handle = commit_out.private_handle;

        let point: Vec<F> = (0..NUM_VARS)
            .map(|i| F::from_u128_reduced(i as u128 + 3))
            .collect();
        let low_vars = chunk_size.trailing_zeros() as usize;
        let low_weights = akita_params::lagrange_weights(&point[..low_vars]).unwrap();
        let evaluations = low_weights[..NUM_POLYS].to_vec();

        let make_opening = || {
            SelectedProverOpeningData::from_committed_claims::<TestZkOneHot>(
                OpeningClaims::from_groups(vec![PolynomialGroupClaims::new(
                    point.clone(),
                    evaluations.clone(),
                    committed_group.clone(),
                )
                .unwrap()])
                .unwrap(),
                vec![commitment_handle.clone()],
                &catalog,
            )
            .unwrap()
        };
        let opening_data = make_opening();
        let selection = opening_data.selection();
        let resolved = catalog.resolve_selection(selection).unwrap();
        let prefix_ids = akita_config::required_setup_prefix_slot_ids_for_schedule(
            resolved.schedule(),
            opening_data.opening_layout(),
        )
        .unwrap();
        let prefixes = backend
            .import_setup_prefixes(&setup.prefix_slots, &prefix_ids)
            .unwrap();
        let verifier = scheme
            .verifier(scheme.setup_verifier(&setup).unwrap())
            .unwrap();

        // Clear entry points must refuse `IS_ZK = true` configurations.
        assert!(matches!(
            akita_config::require_clear_opening::<TestZkOneHot>(),
            Err(AkitaError::UnsupportedSchedule(_))
        ));
        {
            let mut registry = BackendRegistry::<TestZkOneHot>::new().unwrap();
            let id = registry.register(&backend, &prefixes).unwrap();
            let mut route = FixedFoldRoute::new(vec![id; resolved.schedule().num_fold_levels()]);
            let mut ch = new_prover_channel(DOMAIN);
            let err = batched_prove_embedded(
                setup.expanded.descriptor(),
                &catalog,
                &registry,
                make_opening(),
                &mut ch,
                BasisMode::Lagrange,
                &mut route,
            )
            .unwrap_err();
            assert!(matches!(err, AkitaError::UnsupportedSchedule(_)), "{err}");

            let mut vch = new_verifier_channel(DOMAIN, &[]);
            let statement = GroupBatchStatement::new(
                selection,
                OpeningClaims::from_groups(vec![PolynomialGroupClaims::new(
                    point.clone(),
                    evaluations.clone(),
                    &committed_group,
                )
                .unwrap()])
                .unwrap(),
            )
            .unwrap();
            let err = verifier
                .batched_verify_embedded(
                    &mut vch,
                    statement,
                    BasisMode::Lagrange,
                    SetupPolicy::Check(None),
                )
                .unwrap_err();
            assert!(matches!(err, AkitaError::UnsupportedSchedule(_)), "{err}");
        }

        // Compute the residual commitment image length to build the cut compressor.
        let admitted = akita_params::whiteout::AdmittedZkSchedule::new(
            resolved.schedule(),
            source_contract,
            TestZkOneHot::EXT_DEGREE,
        )
        .unwrap();
        let geometry = akita_params::whiteout::ResidualGeometry::new(
            admitted,
            <F as akita_pcs::CanonicalEncoding>::MODULUS_BITS,
        )
        .unwrap();
        let image_len = geometry.commitment_len().unwrap();
        let compressor = LinearCutStub {
            expected_image_len: image_len,
            payload_len: 17,
        };
        assert_ne!(image_len, compressor.payload_len);

        // 1. Pad-layout derivation via `count_masked_prefix` over zero bytes.
        let zero_bytes = vec![0u8; 1 << 18];
        let mut count_state = new_verifier_channel(DOMAIN, &zero_bytes);
        let mut count_view = CommittedPadsView::counting();
        let claim_slots = count_view.take(NUM_POLYS).unwrap();
        assert_eq!((claim_slots.start, claim_slots.len), (0, NUM_POLYS));
        let placeholder_openings: MaskedOpeningClaims<F> = (0..NUM_POLYS)
            .map(|idx| AffineRow::masked(F::zero(), PadIndex(idx)))
            .collect();
        let count_statement = GroupBatchStatement::new(
            selection,
            OpeningClaims::from_groups(vec![PolynomialGroupClaims::new(
                point.clone(),
                vec![F::zero(); NUM_POLYS],
                &committed_group,
            )
            .unwrap()])
            .unwrap(),
        )
        .unwrap();
        let count_prefix = verifier
            .count_masked_prefix(
                &mut count_state,
                &mut count_view,
                count_statement,
                placeholder_openings,
                &compressor,
                BasisMode::Lagrange,
            )
            .expect("count_masked_prefix");
        let mut shape = OperandShapeDomain::new(count_view.used());
        count_prefix.shape(&mut shape).expect("shape");
        let layout = shape.layout().expect("pad layout");
        assert_eq!(layout.auxiliary.len(), (zk_cfg.cut_level() + 1) as usize);

        // 2. Sample pads and run `prove_masked_prefix`.
        let mut rng = StdRng::seed_from_u64(0x5eed_cafe_1234_5678);
        let pad_values: Vec<F> = (0..layout.num_pads)
            .map(|_| F::from_u128_reduced(rng.gen::<u128>()))
            .collect();
        let mut pads = CommittedPads::uncommitted(layout.clone(), pad_values).unwrap();
        let (prover_claim_slots, masked_evals) = pads.mask(&evaluations).unwrap();
        assert_eq!(prover_claim_slots, claim_slots);
        let masked_openings: MaskedOpeningClaims<F> = masked_evals
            .iter()
            .enumerate()
            .map(|(i, &m)| AffineRow::masked(m, PadIndex(prover_claim_slots.start + i)))
            .collect();

        let mut prover_state = new_prover_channel(DOMAIN);
        // Caller binds the masked statement claims before `prove_masked_prefix`.
        akita_transcript::public_extensions::<F, F, _>(
            &mut prover_state,
            ProtocolSiteId::default(),
            &masked_evals,
        )
        .unwrap();
        let (residual, auxiliary) = prove_masked_prefix::<TestZkOneHot, _, _>(
            setup.expanded.descriptor(),
            &catalog,
            &backend,
            &prefixes,
            opening_data,
            &masked_openings,
            &mut pads,
            &mut prover_state,
            &compressor,
            BasisMode::Lagrange,
        )
        .expect("prove_masked_prefix");
        assert_eq!(residual.cut_level, zk_cfg.cut_level());
        assert_eq!(auxiliary.len(), layout.auxiliary.len());
        assert_eq!(residual.residual_commitment.len(), image_len);
        assert_eq!(residual.residual_payload.len(), compressor.payload_len);
        assert_eq!(
            residual.residual_payload,
            compressor
                .compress(&residual.residual_commitment)
                .unwrap()
                .payload
        );

        let (_aux_slots, masked_auxiliary) = pads.mask(&auxiliary).unwrap();
        pads.finish()
            .expect("every scheduled pad consumed by prover");
        let proof_bytes = prover_state.narg_string().to_vec();

        // 3. Replay on the verifier with `verify_masked_prefix`.
        let mut verifier_state = new_verifier_channel(DOMAIN, &proof_bytes);
        let mut dummy_pad_transcript = new_verifier_channel(b"pad-commit", &[]);
        let mut pads_view =
            CommittedPadsView::receive(layout.clone(), [0u8; 32], &mut dummy_pad_transcript);
        let verifier_claim_slots = pads_view.take(NUM_POLYS).unwrap();
        assert_eq!(verifier_claim_slots, prover_claim_slots);
        akita_transcript::public_extensions::<F, F, _>(
            &mut verifier_state,
            ProtocolSiteId::default(),
            &masked_evals,
        )
        .unwrap();
        let verify_statement = GroupBatchStatement::new(
            selection,
            OpeningClaims::from_groups(vec![PolynomialGroupClaims::new(
                point.clone(),
                vec![F::zero(); NUM_POLYS],
                &committed_group,
            )
            .unwrap()])
            .unwrap(),
        )
        .unwrap();
        let verified_prefix = verifier
            .verify_masked_prefix(
                &mut verifier_state,
                &mut pads_view,
                verify_statement,
                masked_openings,
                &compressor,
                BasisMode::Lagrange,
            )
            .expect("verify_masked_prefix");
        let verifier_aux_slots = pads_view.take(auxiliary.len()).unwrap();
        assert_eq!(
            verifier_aux_slots.start..verifier_aux_slots.start + verifier_aux_slots.len,
            layout.auxiliary
        );
        pads_view
            .finish()
            .expect("every scheduled pad consumed by verifier");
        check_channel(&mut verifier_state).expect("no trailing bytes after masked prefix");

        // 4. Cross-check ResidualClaim, auxiliary values, ResidualRelation, and MLE of w_k.
        let claim = verified_prefix.residual_claim();
        assert_eq!(claim.cut_level(), residual.cut_level);
        assert_eq!(claim.point(), &residual.point);
        assert_eq!(claim.commitment(), residual.residual_payload.as_slice());

        let verifier_aux = verified_prefix.auxiliary_values(pads.pads()).unwrap();
        assert_eq!(verifier_aux, auxiliary);

        let mut relation = ResidualRelation::new(layout.clone(), 1);
        verified_prefix
            .rows(&masked_auxiliary, verifier_aux_slots)
            .append_rows(&mut relation)
            .expect("lower masked prefix rows");
        assert_eq!(
            relation.products.len(),
            3 * (zk_cfg.cut_level() as usize + 1),
            "3 products per masked level"
        );
        assert_eq!(
            relation.affine.len(),
            1,
            "cut row equates Witness(0) to w_k(r_2)"
        );
        assert_eq!(
            relation
                .first_violation(pads.pads(), &[residual.witness_eval])
                .unwrap(),
            None,
            "all lowered stage checks and the cut row hold"
        );
        assert!(
            relation
                .first_violation(pads.pads(), &[residual.witness_eval + F::one()])
                .unwrap()
                .is_some(),
            "perturbing Witness(0) must violate the cut row"
        );

        let direct_mle = evaluate_mle_high_to_low(&residual.w_k, residual.point.as_slice());
        assert_eq!(
            direct_mle, residual.witness_eval,
            "exported residual witness w_k must evaluate to witness_eval at residual.point"
        );

        // Verify balanced digit alphabet bounds on w_k, t_hat_a, and r_a.
        let check_bounds = |digits: &[i8], log_basis: u32, label: &str| {
            let half = 1i16 << (log_basis - 1);
            assert!(!digits.is_empty(), "{label} must be non-empty");
            for &d in digits {
                assert!(
                    (-half..half).contains(&i16::from(d)),
                    "{label} digit {d} outside [-{half}, {half})"
                );
            }
        };
        check_bounds(&residual.w_k, residual.w_k_log_basis, "w_k");
        check_bounds(&residual.t_hat_a, residual.t_hat_log_basis, "t_hat_a");
        check_bounds(&residual.r_a, residual.r_a_log_basis, "r_a");
    });
}
