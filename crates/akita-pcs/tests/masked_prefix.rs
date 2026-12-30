//! End-to-end tests for the masked prefix of a zero-knowledge opening:
//! pad-layout derivation (`count_masked_prefix`), masked proving
//! (`prove_masked_prefix`), masked verification (`verify_masked_prefix`),
//! residual witness export (`ResidualExportKernel`), and clear-opening
//! rejection for `IS_ZK = true` configurations.

use crate::common;
mod secret_checking_backend;
use akita_config::proof_optimized::fp128::OneHot;
use akita_config::{policy_of, CommitmentConfig, TrustedScheduleCatalog};
use akita_cpu_backend::{CpuBackend, GroupContext, OneHotPoly};
use akita_error::AkitaError;
use akita_params::sis::CommittedSourceClass;
use akita_params::zk::{AkitaZkConfig, ResidualGeometry, ZkOpeningSchedule};
use akita_params::{
    BasisMode, ChunkedWitnessCfg, CommittedGroupBatchProfile, OpeningScheduleSelection,
    PolynomialGroupLayout, ScheduleLookupKey,
};
use akita_pcs::AkitaCommitmentScheme;
use akita_planner::find_zk_schedule;
use akita_prover::{
    batched_prove_embedded, prove_masked_prefix, BackendRegistry, FixedFoldRoute,
    FoldResponseError, ResidualOpening, SelectedProverOpeningData,
};
use akita_transcript::{
    new_prover_channel, new_verifier_channel, PadSlots, ProtocolSiteId, ProverChannel,
    VerifierChannel,
};
use akita_types::opening_claims::wiped_evaluations;
use akita_types::zk::{CompressedImage, ImageCompression, ImageCompressor, Secret, Wipe};
use akita_types::{
    bind_masked_claims, mask_and_bind_claims, BoundMaskedClaims, CommittedGroup,
    FoldedStage2Weights, GroupBatchStatement, MaskedOpeningClaims, OpeningClaims,
    PolynomialGroupClaims,
};
use akita_verifier::{MaskedPrefix, MaskedPrefixLayout, SetupPolicy};
use jolt_field::{CanonicalEncoding, One, Ring, Zero};
use jolt_transcript::Transcript as JoltTranscript;
use jolt_zk::masking::{
    AffineRow, CommittedPads, CommittedPadsView, OperandShapeDomain, PadIndex, PadLayout,
    ResidualRelation, ResidualRows, ValuesDomain, ZkError,
};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use secret_checking_backend::SecretCheckingBackend;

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

/// Deterministic linear stub compressor with a distinct payload length and a
/// genuine balanced radix-16 signed-digit witness (`33` digits per 128-bit
/// field element, digits in `[-8, 8)`).
///
/// `reconstruct` recomposes each field element from its 33 digits, and `check`
/// verifies digit bounds and the linear checksum between `(payload, witness)`.
struct LinearCutStub {
    expected_image_len: usize,
    payload_len: usize,
}

impl LinearCutStub {
    const DIGITS_PER_ELEM: usize = 33;

    fn check_len(&self, image_len: usize) -> Result<(), AkitaError> {
        if image_len != self.expected_image_len {
            return Err(AkitaError::InvalidSize {
                expected: self.expected_image_len,
                actual: image_len,
            });
        }
        Ok(())
    }

    fn payload_for_image(&self, image: &[F]) -> Vec<F> {
        let mut payload = vec![F::zero(); self.payload_len];
        for (idx, &coeff) in image.iter().enumerate() {
            let slot = idx % self.payload_len;
            payload[slot] += coeff * F::from_u64((idx as u64) + 1);
        }
        payload
    }

    fn decompose_field(value: F) -> Result<[i8; Self::DIGITS_PER_ELEM], AkitaError> {
        let mut raw = value.to_u128_checked().ok_or(AkitaError::InvalidProof)?;
        let mut out = [0i8; Self::DIGITS_PER_ELEM];
        let mut carry = 0i128;
        for slot in &mut out {
            let low = ((raw & 0xF) as i128) + carry;
            raw >>= 4;
            let rem = low.rem_euclid(16);
            let (digit, next_carry) = if rem >= 8 {
                (rem - 16, (low - (rem - 16)) / 16)
            } else {
                (rem, (low - rem) / 16)
            };
            *slot = digit as i8;
            carry = next_carry;
        }
        if raw != 0 || carry != 0 {
            return Err(AkitaError::InvalidProof);
        }
        Ok(out)
    }

    fn recompose_chunk(chunk: &[i8]) -> F {
        let mut acc = F::zero();
        let mut power = F::one();
        let radix = F::from_u64(16);
        for &digit in chunk {
            acc += F::from_i64(i64::from(digit)) * power;
            power *= radix;
        }
        acc
    }

    fn reconstruct(&self, image_len: usize, witness: &[i8]) -> Result<Vec<F>, AkitaError> {
        self.check_len(image_len)?;
        let expected = image_len * Self::DIGITS_PER_ELEM;
        if witness.len() != expected {
            return Err(AkitaError::InvalidSize {
                expected,
                actual: witness.len(),
            });
        }
        Ok(witness
            .chunks_exact(Self::DIGITS_PER_ELEM)
            .map(Self::recompose_chunk)
            .collect())
    }

    fn check(&self, image_len: usize, payload: &[F], witness: &[i8]) -> Result<(), AkitaError> {
        self.check_len(image_len)?;
        if payload.len() != self.payload_len || witness.len() != image_len * Self::DIGITS_PER_ELEM {
            return Err(AkitaError::InvalidProof);
        }
        if witness.iter().any(|&d| !(-8..8).contains(&d)) {
            return Err(AkitaError::InvalidProof);
        }
        let reconstructed = self.reconstruct(image_len, witness)?;
        if payload != self.payload_for_image(&reconstructed) {
            return Err(AkitaError::InvalidProof);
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
        Ok(image_len * Self::DIGITS_PER_ELEM)
    }
}

impl ImageCompressor<F> for LinearCutStub {
    fn compress(&self, image: &[F]) -> Result<CompressedImage<F>, AkitaError> {
        self.check_len(image.len())?;
        let mut witness = Vec::with_capacity(image.len() * Self::DIGITS_PER_ELEM);
        for &coeff in image {
            witness.extend_from_slice(&Self::decompose_field(coeff)?);
        }
        let payload = self.payload_for_image(image);
        Ok(CompressedImage { payload, witness })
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

type Rq<const D: usize> = akita_algebra::CyclotomicRing<F, D>;

/// Checks that the exported residual opens `u_res` with schoolbook ring
/// products over the setup matrix, without the backend's kernels:
/// `A·w_k = G·t_hat_res` for every block and
/// `[B | B′](t_hat_res, r_res) = u_res`. The digit orders are
/// `ResidualWitness`'s.
fn assert_residual_opens_commitment<const D: usize>(
    setup: &akita_types::AkitaExpandedSetup<F>,
    profile: &akita_params::GroupCommitPhaseParams,
    residual: &ResidualOpening<F, E>,
) {
    let rings = |digits: &[i8]| -> Vec<Rq<D>> {
        digits
            .chunks(D)
            .map(|chunk| {
                Rq::<D>::from_coefficients(std::array::from_fn(|k| {
                    chunk
                        .get(k)
                        .map_or_else(F::zero, |&digit| F::from_i64(i64::from(digit)))
                }))
            })
            .collect()
    };
    let mat_vec = |rows: usize, cols: usize, input: &[Rq<D>]| -> Vec<Rq<D>> {
        let matrix = setup.shared_matrix().ring_view::<D>(rows, cols).unwrap();
        let matrix = matrix.as_slice();
        (0..rows)
            .map(|row| {
                let mut out = Rq::<D>::zero();
                for (col, value) in input.iter().enumerate().take(cols) {
                    out += matrix[row * cols + col] * *value;
                }
                out
            })
            .collect()
    };
    let n_a = profile.inner.matrix.output_rank();
    let block_width = profile.inner.matrix.input_width();
    let live_blocks = profile.blocks.live_blocks;
    let digits = profile.outer.digits.num_digits;
    let gadget = F::from_u64(1u64 << profile.outer.digits.log_basis);
    assert_eq!(residual.t_hat_log_basis, profile.outer.digits.log_basis);

    let w_k = rings(&residual.w_k);
    let t_hat = rings(&residual.t_hat_res);
    assert!(w_k.len() <= live_blocks * block_width);
    assert_eq!(residual.t_hat_res.len(), live_blocks * n_a * digits * D);
    for block in 0..live_blocks {
        let start = (block * block_width).min(w_k.len());
        let end = ((block + 1) * block_width).min(w_k.len());
        let t = mat_vec(n_a, block_width, &w_k[start..end]);
        for (row, t_row) in t.iter().enumerate() {
            let planes = &t_hat[(block * n_a + row) * digits..][..digits];
            let recomposed = planes
                .iter()
                .rev()
                .fold(Rq::<D>::zero(), |acc, plane| acc.scale(&gadget) + *plane);
            assert_eq!(
                &recomposed, t_row,
                "t_hat_res must decompose A·w_k at block {block}, row {row}"
            );
        }
    }

    let mut outer_input = t_hat;
    outer_input.extend(rings(&residual.r_res));
    let cols = profile.outer.matrix.input_width();
    assert_eq!(residual.r_res.len() % D, 0);
    assert_eq!(outer_input.len(), cols);
    let u_res: Vec<F> = mat_vec(profile.outer.matrix.output_rank(), cols, &outer_input)
        .iter()
        .flat_map(|ring| ring.coefficients().iter().copied())
        .collect();
    assert_eq!(
        u_res, residual.residual_commitment,
        "[B | B'](t_hat_res, r_res) must equal u_res"
    );
}

const NUM_VARS: usize = 16;
const NUM_POLYS: usize = 2;
const DOMAIN: &[u8] = b"akita-masked-prefix-e2e";
const RUN_SALT: [u8; 32] = [0x35; 32];
const PAD_COMMITMENT: [u8; 32] = [0x42; 32];

type Handle = akita_cpu_backend::CommitmentHandle<F, E>;
type PadView = CommittedPadsView<[u8; 32]>;
type Prefix = MaskedPrefix<E, F>;
/// The residual opening and the auxiliary values that a masked proof returns.
type Proved = (ResidualOpening<F, E>, Secret<Vec<F>>);

/// One honest masked prefix proof and the values that the tests below check it
/// against.
struct Fixture {
    zk_cfg: AkitaZkConfig,
    catalog: TrustedScheduleCatalog<TestZkOneHot>,
    setup: akita_pcs::AkitaProverSetup<F>,
    backend: SecretCheckingBackend,
    prefixes: akita_prover::SetupPrefixProverRegistry<F, Handle>,
    verifier: akita_pcs::AkitaVerifier<TestZkOneHot>,
    committed_group: CommittedGroup<F>,
    commitment_handle: Handle,
    point: Vec<F>,
    evaluations: Vec<F>,
    selection: OpeningScheduleSelection,
    num_fold_levels: usize,
    geometry: ResidualGeometry,
    image_len: usize,
    compressor: LinearCutStub,
    layout: PadLayout,
    /// The proof's pads, all used.
    pads: CommittedPads<F, ()>,
    masked_claims: BoundMaskedClaims<F>,
    masked_evals: Vec<F>,
    masked_openings: MaskedOpeningClaims<F>,
    /// Energy diagnostics that the proof emitted.
    energy_events: usize,
    /// Claim evaluations that the proof wiped.
    proof_wipes: usize,
    residual: ResidualOpening<F, E>,
    auxiliary: Secret<Vec<F>>,
    /// Proof length before the auxiliary block.
    prefix_len: usize,
    aux_slots: PadSlots,
    sent_auxiliary: Vec<F>,
    proof_bytes: Vec<u8>,
}

impl Fixture {
    /// Plans and admits a one-group ZK catalog, commits two one-hot
    /// polynomials, derives the pad layout with `count_masked_prefix`, proves
    /// the masked prefix on a [`SecretCheckingBackend`], and sends the
    /// auxiliary block after the cut, as the enclosing protocol does.
    fn new() -> Self {
        let chunking = ChunkedWitnessCfg::default_non_chunked();
        let policy = policy_of::<TestZkOneHot>(chunking);
        let source_contract = TestZkOneHot::committed_source_contract().unwrap();
        let zk_cfg = AkitaZkConfig::new(2, 7, 128).unwrap();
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

        let opening_data = SelectedProverOpeningData::from_committed_claims::<TestZkOneHot>(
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
        .unwrap();
        let selection = opening_data.selection();
        let resolved = catalog.resolve_selection(selection).unwrap();
        let num_fold_levels = resolved.schedule().num_fold_levels();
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

        // Compute the residual commitment image length to build the cut compressor.
        let admitted = akita_params::zk::AdmittedZkSchedule::new(
            resolved.schedule(),
            source_contract,
            TestZkOneHot::EXT_DEGREE,
        )
        .unwrap();
        let geometry = ResidualGeometry::new(admitted).unwrap();
        let image_len = geometry.commitment_len().unwrap();
        let compressor = LinearCutStub {
            expected_image_len: image_len,
            payload_len: 17,
        };
        assert_ne!(image_len, compressor.payload_len);

        // 1. Pad-layout derivation via `count_masked_prefix` (schedule-driven
        // internal zero reader; returns layout-only `MaskedPrefixLayout`).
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
        let count_layout: MaskedPrefixLayout<F> = verifier
            .count_masked_prefix(
                &mut count_view,
                count_statement,
                placeholder_openings,
                &compressor,
                BasisMode::Lagrange,
            )
            .expect("count_masked_prefix");
        assert_eq!(NUM_POLYS + count_layout.prefix_pads(), count_view.used());
        let mut shape = OperandShapeDomain::new(count_view.used());
        count_layout.shape(&mut shape).expect("shape");
        let layout = shape.layout().expect("pad layout");
        assert_eq!(layout.auxiliary.len(), (zk_cfg.cut_level() + 1) as usize);

        // 2. Sample pads, bind the pad commitment and masked claims on the SAME
        // transcript, and run `prove_masked_prefix`.
        let mut rng = StdRng::seed_from_u64(0x5eed_cafe_1234_5678);
        let pad_values: Vec<F> = (0..layout.num_pads)
            .map(|_| F::from_u128_reduced(rng.gen::<u128>()))
            .collect();
        let mut prover_state = new_prover_channel(DOMAIN);
        JoltTranscript::append(&mut prover_state, &RUN_SALT);
        let mut pads = CommittedPads::commit(
            layout.clone(),
            pad_values,
            (),
            &PAD_COMMITMENT,
            &mut prover_state,
        )
        .unwrap();
        let (masked_claims, masked_evals) =
            mask_and_bind_claims::<F, F, _, _>(&mut prover_state, &mut pads, &evaluations).unwrap();
        let masked_openings: MaskedOpeningClaims<F> = masked_evals
            .iter()
            .enumerate()
            .map(|(i, &m)| AffineRow::masked(m, PadIndex(claim_slots.start + i)))
            .collect();
        assert_eq!(masked_claims.openings(), &masked_openings);
        // Count witness-energy and response-model diagnostics under an INFO
        // subscriber. Masked proving must emit none.
        let energy_events = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        struct EnergyLeakGuard(std::sync::Arc<std::sync::atomic::AtomicUsize>);
        impl<S: tracing::Subscriber> tracing_subscriber::Layer<S> for EnergyLeakGuard {
            fn on_event(
                &self,
                event: &tracing::Event<'_>,
                _ctx: tracing_subscriber::layer::Context<'_, S>,
            ) {
                let meta = event.metadata();
                if meta.target() == "akita_prover::protocol::fold_response_model"
                    || meta
                        .fields()
                        .iter()
                        .any(|f| matches!(f.name(), "response_l2_sq" | "source_l2_sq"))
                {
                    self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                }
            }
        }
        use tracing_subscriber::layer::SubscriberExt;
        let subscriber =
            tracing_subscriber::registry().with(EnergyLeakGuard(energy_events.clone()));
        let backend = SecretCheckingBackend::new(backend);
        let wiped_before = wiped_evaluations();
        let (residual, auxiliary) = tracing::subscriber::with_default(subscriber, || {
            prove_masked_prefix::<TestZkOneHot, _, _>(
                setup.expanded.descriptor(),
                &catalog,
                &backend,
                &prefixes,
                opening_data,
                &masked_claims,
                &mut pads,
                &mut prover_state,
                &compressor,
                BasisMode::Lagrange,
            )
        })
        .expect("prove_masked_prefix");
        let proof_wipes = wiped_evaluations() - wiped_before;
        let energy_events = energy_events.load(std::sync::atomic::Ordering::SeqCst);

        // The enclosing protocol transports the auxiliary block after the cut.
        let prefix_len = prover_state.narg_string().len();
        let (aux_slots, sent_auxiliary) = pads.mask(&auxiliary).unwrap();
        akita_transcript::send_field_group(
            &mut prover_state,
            ProtocolSiteId::default(),
            &sent_auxiliary,
        )
        .unwrap();
        pads.finish()
            .expect("every scheduled pad consumed by prover");
        let proof_bytes = prover_state.narg_string().to_vec();

        Self {
            zk_cfg,
            catalog,
            setup,
            backend,
            prefixes,
            verifier,
            committed_group,
            commitment_handle,
            point,
            evaluations,
            selection,
            num_fold_levels,
            geometry,
            image_len,
            compressor,
            layout,
            pads,
            masked_claims,
            masked_evals,
            masked_openings,
            energy_events,
            proof_wipes,
            residual,
            auxiliary,
            prefix_len,
            aux_slots,
            sent_auxiliary,
            proof_bytes,
        }
    }

    /// The honest claim group, which owns a copy of the commitment.
    fn group(&self) -> PolynomialGroupClaims<'_, F, CommittedGroup<F>> {
        PolynomialGroupClaims::new(
            self.point.clone(),
            self.evaluations.clone(),
            self.committed_group.clone(),
        )
        .unwrap()
    }

    /// A new prover opening of the honest claims.
    fn opening(&self) -> SelectedProverOpeningData<'_, E, Handle, F> {
        SelectedProverOpeningData::from_committed_claims::<TestZkOneHot>(
            OpeningClaims::from_groups(vec![self.group()]).unwrap(),
            vec![self.commitment_handle.clone()],
            &self.catalog,
        )
        .unwrap()
    }

    /// The verifier statement for the committed group with `evaluations`.
    fn statement(&self, evaluations: Vec<F>) -> GroupBatchStatement<'_, E, F> {
        GroupBatchStatement::new(
            self.selection,
            OpeningClaims::from_groups(vec![PolynomialGroupClaims::new(
                self.point.clone(),
                evaluations,
                &self.committed_group,
            )
            .unwrap()])
            .unwrap(),
        )
        .unwrap()
    }

    /// The masked verifier's statement. The masked claims carry the values,
    /// so its clear evaluations are zero.
    fn verify_statement(&self) -> GroupBatchStatement<'_, E, F> {
        self.statement(vec![F::zero(); NUM_POLYS])
    }

    /// Replays the salt, pad commitment and masked claims, and checks that the
    /// verifier binds the prover's claims.
    fn read_statement(
        &self,
        state: &mut VerifierChannel<'_>,
        layout: PadLayout,
    ) -> (PadView, BoundMaskedClaims<F>) {
        JoltTranscript::append(state, &RUN_SALT);
        let mut view = CommittedPadsView::receive(layout, PAD_COMMITMENT, state);
        let masked =
            bind_masked_claims::<F, F, _, _>(state, &mut view, &self.masked_evals).unwrap();
        assert_eq!(masked, self.masked_claims);
        (view, masked)
    }

    /// Reads the auxiliary block that follows the cut.
    fn read_auxiliary(&self, state: &mut VerifierChannel<'_>) -> Result<Vec<F>, AkitaError> {
        akita_transcript::receive_field_group::<F>(
            state,
            ProtocolSiteId::default(),
            self.layout.auxiliary.len(),
        )
    }

    /// Verifies the masked prefix in `state` with `compression`.
    fn verify(
        &self,
        state: &mut VerifierChannel<'_>,
        view: &mut PadView,
        masked: BoundMaskedClaims<F>,
        compression: &dyn ImageCompression<F>,
    ) -> Result<Prefix, AkitaError> {
        self.verifier.verify_masked_prefix(
            state,
            view,
            self.verify_statement(),
            masked,
            compression,
            BasisMode::Lagrange,
        )
    }

    /// Replays the statement, the masked prefix and the auxiliary block.
    fn replay(
        &self,
        state: &mut VerifierChannel<'_>,
    ) -> Result<(Prefix, Vec<F>, PadSlots), AkitaError> {
        let (mut view, masked) = self.read_statement(state, self.layout.clone());
        let prefix = self
            .verify(state, &mut view, masked, &self.compressor)
            .expect("verify_masked_prefix");
        let values = self.read_auxiliary(state)?;
        let slots = view.take(self.layout.auxiliary.len()).unwrap();
        view.finish()
            .expect("every scheduled pad consumed by verifier");
        Ok((prefix, values, slots))
    }

    /// Replays the honest proof to its exact end.
    fn verified(&self) -> (Prefix, Vec<F>, PadSlots) {
        let mut state = new_verifier_channel(DOMAIN, &self.proof_bytes);
        let replayed = self.replay(&mut state).unwrap();
        state
            .check_eof()
            .expect("exact EOF after the auxiliary block");
        replayed
    }

    /// Lowers the honest proof with the prover's Stage 2 `weights`.
    fn lower(&self, weights: &FoldedStage2Weights<E>) -> Result<Prefix, AkitaError> {
        let mut state = new_verifier_channel(DOMAIN, &self.proof_bytes);
        let (mut view, masked) = self.read_statement(&mut state, self.layout.clone());
        let prefix = self.verifier.lower_proved_masked_prefix(
            &mut state,
            &mut view,
            self.verify_statement(),
            masked,
            &self.compressor,
            BasisMode::Lagrange,
            weights,
        )?;
        assert_eq!(self.read_auxiliary(&mut state)?, self.sent_auxiliary);
        assert_eq!(
            view.take(self.layout.auxiliary.len()).unwrap(),
            self.aux_slots
        );
        view.finish().unwrap();
        state.check_eof().unwrap();
        Ok(prefix)
    }

    /// Prover pads with the proof's values and none used.
    fn fresh_pads(&self) -> CommittedPads<F, ()> {
        CommittedPads::uncommitted(self.layout.clone(), self.pads.pads().to_vec()).unwrap()
    }

    /// Proves a new opening of the honest claims with `masked` on `pads`.
    fn prove(
        &self,
        masked: &BoundMaskedClaims<F>,
        pads: &mut CommittedPads<F, ()>,
        state: &mut ProverChannel,
        compression: &dyn ImageCompressor<F>,
    ) -> Result<Proved, FoldResponseError> {
        prove_masked_prefix::<TestZkOneHot, _, _>(
            self.setup.expanded.descriptor(),
            &self.catalog,
            &self.backend,
            &self.prefixes,
            self.opening(),
            masked,
            pads,
            state,
            compression,
            BasisMode::Lagrange,
        )
    }
}

/// Runs `test` on a new [`Fixture`] on a large stack. Each test builds its own
/// fixture, so the thread-local wipe counter sees only that test's work.
fn with_fixture(test: impl FnOnce(&Fixture) + Send + 'static) {
    common::init_rayon_pool();
    common::run_on_large_stack(move || test(&Fixture::new()));
}

#[test]
fn masked_prefix_openings_wipe_claims_on_every_exit() {
    with_fixture(|fx| {
        // The first handle-count check can fail before catalog lookup.
        let before = wiped_evaluations();
        let missing_handle = SelectedProverOpeningData::from_committed_claims::<TestZkOneHot>(
            OpeningClaims::from_groups(vec![fx.group()]).unwrap(),
            Vec::<Handle>::new(),
            &fx.catalog,
        );
        assert!(matches!(missing_handle, Err(AkitaError::InvalidInput(_))));
        assert_eq!(wiped_evaluations() - before, NUM_POLYS);

        // The catalog has no row for two groups. Wipe both groups on rejection.
        let before = wiped_evaluations();
        let rejected = SelectedProverOpeningData::from_committed_claims::<TestZkOneHot>(
            OpeningClaims::from_groups(vec![fx.group(), fx.group()]).unwrap(),
            vec![fx.commitment_handle.clone(), fx.commitment_handle.clone()],
            &fx.catalog,
        );
        assert!(matches!(rejected, Err(AkitaError::UnsupportedSchedule(_))));
        assert_eq!(wiped_evaluations() - before, 2 * NUM_POLYS);

        let before = wiped_evaluations();
        let abandoned = fx.opening();
        assert_eq!(wiped_evaluations(), before);
        drop(abandoned);
        assert_eq!(wiped_evaluations() - before, NUM_POLYS);
    });
}

#[test]
fn clear_entry_points_refuse_zk_configurations() {
    with_fixture(|fx| {
        assert!(matches!(
            akita_config::require_clear_opening::<TestZkOneHot>(),
            Err(AkitaError::UnsupportedSchedule(_))
        ));
        let mut registry = BackendRegistry::<TestZkOneHot>::new().unwrap();
        let id = registry.register(fx.backend.inner(), &fx.prefixes).unwrap();
        let mut route = FixedFoldRoute::new(vec![id; fx.num_fold_levels]);
        let mut ch = new_prover_channel(DOMAIN);
        let err = batched_prove_embedded(
            fx.setup.expanded.descriptor(),
            &fx.catalog,
            &registry,
            fx.opening(),
            &mut ch,
            BasisMode::Lagrange,
            &mut route,
        )
        .unwrap_err();
        assert!(matches!(err, AkitaError::UnsupportedSchedule(_)), "{err}");

        let mut vch = new_verifier_channel(DOMAIN, &[]);
        let err = fx
            .verifier
            .batched_verify_embedded(
                &mut vch,
                fx.statement(fx.evaluations.clone()),
                BasisMode::Lagrange,
                SetupPolicy::Check(None),
            )
            .unwrap_err();
        assert!(matches!(err, AkitaError::UnsupportedSchedule(_)), "{err}");
    });
}

#[test]
fn masked_prefix_prover_hides_energy_and_compresses_the_cut() {
    with_fixture(|fx| {
        let residual = &fx.residual;
        let compressor = &fx.compressor;
        let image_len = fx.image_len;
        assert_eq!(
            fx.energy_events, 0,
            "masked proving must never emit response or witness energy diagnostics"
        );
        assert!(
            fx.backend.secret_openings_seen() >= (fx.zk_cfg.cut_level() as usize + 1),
            "prepare_openings must preserve secret wiping storage at every masked prefix level"
        );
        assert!(
            fx.backend.commitment_mid_batch_checked(),
            "prepare_openings mid-batch failure on commitment openings must be exercised"
        );
        assert!(
            fx.backend.witness_mid_batch_checked(),
            "prepare_openings mid-batch failure on witness openings must be exercised"
        );
        assert_eq!(residual.cut_level, fx.zk_cfg.cut_level());
        assert_eq!(fx.auxiliary.len(), fx.layout.auxiliary.len());
        assert_eq!(residual.residual_commitment.len(), image_len);
        assert_eq!(residual.residual_payload.len(), compressor.payload_len);
        assert_eq!(
            residual.u_res_compression_witness.len(),
            compressor.witness_len(image_len).unwrap()
        );
        compressor
            .check(
                image_len,
                &residual.residual_payload,
                &residual.u_res_compression_witness,
            )
            .expect("cut compression witness must verify against sent payload");
        assert_eq!(
            compressor
                .reconstruct(image_len, &residual.u_res_compression_witness)
                .unwrap(),
            residual.residual_commitment,
            "cut compression witness must reconstruct u_res"
        );
        // Perturbing the witness or the payload must fail the stub's check.
        let mut perturbed_witness = residual.u_res_compression_witness.to_vec();
        perturbed_witness[0] = if perturbed_witness[0] == 7 {
            -8
        } else {
            perturbed_witness[0] + 1
        };
        assert_eq!(
            compressor.check(image_len, &residual.residual_payload, &perturbed_witness),
            Err(AkitaError::InvalidProof),
            "perturbed compression witness must be rejected"
        );
        let mut perturbed_payload = residual.residual_payload.clone();
        perturbed_payload[0] += F::one();
        assert_eq!(
            compressor.check(
                image_len,
                &perturbed_payload,
                &residual.u_res_compression_witness
            ),
            Err(AkitaError::InvalidProof),
            "perturbed compression payload must be rejected"
        );
    });
}

#[test]
fn masked_prefix_replay_matches_local_lowering() {
    with_fixture(|fx| {
        let layout = &fx.layout;
        let mut verifier_state = new_verifier_channel(DOMAIN, &fx.proof_bytes);
        let (verified_prefix, masked_auxiliary, verifier_aux_slots) =
            fx.replay(&mut verifier_state).unwrap();
        assert_eq!(masked_auxiliary, fx.sent_auxiliary);
        assert_eq!(verifier_aux_slots, fx.aux_slots);
        assert_eq!(verified_prefix.layout(), layout);
        assert_eq!(verified_prefix.consumed_base_pads(), layout.auxiliary.start);
        assert_eq!(
            verifier_aux_slots.start..verifier_aux_slots.start + verifier_aux_slots.len,
            layout.auxiliary
        );
        verifier_state
            .check_eof()
            .expect("exact EOF after the auxiliary block");

        // Local lowering uses the CPU backend's folded weights. Independent
        // verification scans the setup. Both must record identical checks.
        let weights = fx
            .residual
            .stage2_oracle_weights
            .as_ref()
            .expect("CPU weights");
        assert_eq!(weights.levels().len(), fx.zk_cfg.cut_level() as usize + 1);
        assert_eq!(fx.lower(weights).unwrap(), verified_prefix);
        assert!(matches!(
            fx.lower(&FoldedStage2Weights::from_folded_tables(
                weights.levels()[1..].to_vec()
            )),
            Err(AkitaError::InvalidInput(_))
        ));
        // The lowering trusts the weights it is given. Perturbed weights
        // record a Stage 2 check that the honest pads and auxiliary values
        // fail, so only the prover's own folded tables may supply them.
        let mut perturbed = weights.levels().to_vec();
        perturbed[0].linear += E::one();
        let prefix = fx
            .lower(&FoldedStage2Weights::from_folded_tables(perturbed))
            .unwrap();
        assert_ne!(prefix, verified_prefix);
        let mut values = ValuesDomain::default();
        let lowered = prefix.lower(&mut values, |form| form.evaluate(fx.pads.pads(), &[]));
        values.auxiliary.wipe();
        assert!(
            lowered.is_err(),
            "perturbed Stage 2 weights must fail the honest values"
        );
    });
}

#[test]
fn masked_prefix_residual_holds_for_the_honest_witness() {
    with_fixture(|fx| {
        let residual = &fx.residual;
        let layout = &fx.layout;
        let (verified_prefix, masked_auxiliary, verifier_aux_slots) = fx.verified();

        // Cross-check ResidualClaim, auxiliary values, ResidualRelation, and MLE of w_k.
        let claim = verified_prefix.residual_claim();
        assert_eq!(claim.cut_level(), residual.cut_level);
        assert_eq!(claim.point(), &residual.point);
        assert_eq!(claim.commitment(), residual.residual_payload.as_slice());

        // Independently evaluate the recorded checks with the real pads.
        // Reserve one slot per level and wipe even on a failed comparison.
        {
            struct CheckedValues(ValuesDomain<F>);
            impl Drop for CheckedValues {
                fn drop(&mut self) {
                    self.0.auxiliary.wipe();
                }
            }
            let mut values = CheckedValues(ValuesDomain::default());
            values.0.auxiliary.reserve_exact(layout.auxiliary.len());
            verified_prefix
                .lower(&mut values.0, |form| form.evaluate(fx.pads.pads(), &[]))
                .unwrap();
            assert!(
                values.0.auxiliary[..] == fx.auxiliary[..],
                "replayed auxiliary values differ"
            );
        }

        let mut relation = ResidualRelation::new(layout.clone(), 1);
        verified_prefix
            .rows(&masked_auxiliary, verifier_aux_slots)
            .append_rows(&mut relation)
            .expect("lower masked prefix rows");
        assert_eq!(
            relation.products.len(),
            3 * (fx.zk_cfg.cut_level() as usize + 1),
            "3 products per masked level"
        );
        assert_eq!(
            relation.affine.len(),
            1,
            "cut row equates Witness(0) to w_k(r_2)"
        );
        assert_eq!(
            relation
                .first_violation(fx.pads.pads(), &residual.witness_eval[..])
                .unwrap(),
            None,
            "all lowered stage checks and the cut row hold"
        );
        assert!(
            relation
                .first_violation(fx.pads.pads(), &[residual.witness_eval[0] + F::one()])
                .unwrap()
                .is_some(),
            "perturbing Witness(0) must violate the cut row"
        );

        let profile = &fx.geometry.profile;
        akita_params::dispatch_for_field!(
            akita_params::ProtocolDispatchSlot::Role(akita_params::RingRole::Inner),
            F,
            profile.inner.matrix.ring_dimension(),
            |D| {
                assert_residual_opens_commitment::<D>(&fx.setup.expanded, profile, residual);
                Ok::<(), AkitaError>(())
            }
        )
        .unwrap();

        let direct_mle = evaluate_mle_high_to_low(&residual.w_k, residual.point.as_slice());
        assert_eq!(
            direct_mle, residual.witness_eval[0],
            "exported residual witness w_k must evaluate to witness_eval at residual.point"
        );

        // Verify balanced digit alphabet bounds on w_k, t_hat_res, and r_res.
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
        check_bounds(&residual.t_hat_res, residual.t_hat_log_basis, "t_hat_res");
        check_bounds(&residual.r_res, residual.r_res_log_basis, "r_res");
    });
}

#[test]
fn masked_prefix_rejects_layouts_that_reach_the_auxiliary_pads() {
    with_fixture(|fx| {
        let layout = &fx.layout;
        // (a) Shifting `auxiliary.start` one slot earlier while preserving
        //     `num_pads` must reject inside `verify_masked_prefix` rather than
        //     letting the final masked evaluation borrow an auxiliary pad.
        {
            let mut shifted_layout = layout.clone();
            shifted_layout.auxiliary.start -= 1;
            let mut bad_state = new_verifier_channel(DOMAIN, &fx.proof_bytes);
            let (mut bad_pads, masked) = fx.read_statement(&mut bad_state, shifted_layout);
            let err = fx
                .verify(&mut bad_state, &mut bad_pads, masked, &fx.compressor)
                .unwrap_err();
            assert!(
                matches!(err, AkitaError::InvalidSetup(_)),
                "expected InvalidSetup when auxiliary.start overlaps prefix pads, got {err}"
            );
        }

        // (b) `MaskedPrefix::rows` must reject a mismatched `PadLayout` or an
        //     auxiliary slot range overlapping the consumed base pads.
        let (verified_prefix, masked_auxiliary, verifier_aux_slots) = fx.verified();
        let wrong_layout = PadLayout::new(layout.auxiliary.start + 1, layout.auxiliary.len())
            .expect("wrong layout");
        let mut wrong_relation = ResidualRelation::new(wrong_layout, 1);
        let err = verified_prefix
            .rows(&masked_auxiliary, verifier_aux_slots)
            .append_rows(&mut wrong_relation)
            .unwrap_err();
        assert!(
            matches!(err, ZkError::InvalidLayout { .. }),
            "expected InvalidLayout on mismatched relation layout, got {err}"
        );

        let mut overlap_relation = ResidualRelation::new(layout.clone(), 1);
        let bad_aux_slots = PadSlots {
            start: verified_prefix.consumed_base_pads() - 1,
            len: masked_auxiliary.len(),
        };
        let err = verified_prefix
            .rows(&masked_auxiliary, bad_aux_slots)
            .append_rows(&mut overlap_relation)
            .unwrap_err();
        assert!(
            matches!(err, ZkError::InvalidLayout { .. }),
            "expected InvalidLayout on overlapping auxiliary slots, got {err}"
        );
    });
}

#[test]
fn masked_prefix_rejects_changed_proof_bytes_and_claims() {
    with_fixture(|fx| {
        let layout = &fx.layout;
        let proof_bytes = &fx.proof_bytes;
        let prefix_len = fx.prefix_len;
        let witness_eval = &fx.residual.witness_eval[..];

        // Missing and partial auxiliary blocks fail after successful prefix replay.
        for end in [prefix_len, proof_bytes.len() - 1] {
            let mut state = new_verifier_channel(DOMAIN, &proof_bytes[..end]);
            assert!(fx.replay(&mut state).is_err());
            assert!(state.check_eof().is_err());
        }

        // Encode a different canonical value, so decoding succeeds and the
        // residual rows must detect the change.
        {
            let mut changed = fx.sent_auxiliary.clone();
            changed[0] += F::one();
            let mut block = new_prover_channel(DOMAIN);
            akita_transcript::send_field_group(&mut block, ProtocolSiteId::default(), &changed)
                .unwrap();
            let mut bytes = proof_bytes[..prefix_len].to_vec();
            bytes.extend_from_slice(block.narg_string());
            let mut state = new_verifier_channel(DOMAIN, &bytes);
            let (prefix, received, slots) = fx.replay(&mut state).unwrap();
            state.check_eof().unwrap();
            assert_eq!(received, changed);
            let mut changed_relation = ResidualRelation::new(layout.clone(), 1);
            prefix
                .rows(&received, slots)
                .append_rows(&mut changed_relation)
                .unwrap();
            assert!(changed_relation
                .first_violation(fx.pads.pads(), witness_eval)
                .unwrap()
                .is_some());
        }

        // A short final fold message must fail during replay and poison the channel.
        {
            let truncated = &proof_bytes[..prefix_len - 1];
            let mut state = new_verifier_channel(DOMAIN, truncated);
            let (mut view, masked) = fx.read_statement(&mut state, layout.clone());
            assert!(fx
                .verify(&mut state, &mut view, masked, &fx.compressor)
                .is_err());
            assert!(state.check_eof().is_err());
        }

        // (c) Mutating a masked wire byte must cause either prefix replay or
        //     the lowered residual relation to reject.
        {
            let mut mutated = proof_bytes.clone();
            let last = prefix_len - 1;
            mutated[last] ^= 0x01;
            let mut mut_state = new_verifier_channel(DOMAIN, &mutated);
            let (mut mut_pads, masked) = fx.read_statement(&mut mut_state, layout.clone());
            match fx.verify(&mut mut_state, &mut mut_pads, masked, &fx.compressor) {
                Err(_) => {}
                Ok(mut_prefix) => {
                    let received = fx.read_auxiliary(&mut mut_state).unwrap();
                    let mut_aux_slots = mut_pads.take(layout.auxiliary.len()).unwrap();
                    mut_pads.finish().unwrap();
                    mut_state.check_eof().unwrap();
                    let mut mut_relation = ResidualRelation::new(layout.clone(), 1);
                    mut_prefix
                        .rows(&received, mut_aux_slots)
                        .append_rows(&mut mut_relation)
                        .expect("lower mutated prefix rows");
                    assert!(
                        mut_relation
                            .first_violation(fx.pads.pads(), witness_eval)
                            .unwrap()
                            .is_some(),
                        "mutated masked wire must violate the residual relation"
                    );
                }
            }
        }

        // A verifier that binds other masked evaluations must reject: the
        // claims and the challenges both change.
        {
            let mut other_evals = fx.masked_evals.clone();
            other_evals[0] += F::one();
            let mut state = new_verifier_channel(DOMAIN, proof_bytes);
            JoltTranscript::append(&mut state, &RUN_SALT);
            let mut view = CommittedPadsView::receive(layout.clone(), PAD_COMMITMENT, &mut state);
            let masked =
                bind_masked_claims::<F, F, _, _>(&mut state, &mut view, &other_evals).unwrap();
            if let Ok(prefix) = fx.verify(&mut state, &mut view, masked, &fx.compressor) {
                let received = fx.read_auxiliary(&mut state).unwrap();
                let slots = view.take(layout.auxiliary.len()).unwrap();
                let mut relation = ResidualRelation::new(layout.clone(), 1);
                prefix
                    .rows(&received, slots)
                    .append_rows(&mut relation)
                    .unwrap();
                assert!(
                    relation
                        .first_violation(fx.pads.pads(), witness_eval)
                        .unwrap()
                        .is_some(),
                    "other masked evaluations must violate the residual relation"
                );
            }
        }
    });
}

#[test]
fn masked_prefix_rejects_statement_claims_on_unused_pads() {
    with_fixture(|fx| {
        // Statement-to-prefix pad reuse must be rejected on both prover and
        // verifier (and counting) when a statement form references
        // `PadIndex(cursor)` (the next unconsumed pad) or beyond.
        //
        // Prover: only advance cursor by 1 while the bound claims reference
        // PadIndex(0) and PadIndex(1); prover must reject before emitting any byte.
        let mut reuse_pads = fx.fresh_pads();
        let _ = reuse_pads.mask(&fx.evaluations[..1]).unwrap();
        let mut reuse_prover_state = new_prover_channel(DOMAIN);
        let err = fx
            .prove(
                &fx.masked_claims,
                &mut reuse_pads,
                &mut reuse_prover_state,
                &fx.compressor,
            )
            .err()
            .expect("prover must reject statement form referencing unconsumed pad");
        assert!(
            matches!(err, FoldResponseError::Akita(AkitaError::InvalidSetup(_))),
            "expected InvalidSetup on prover pad reuse, got {err}"
        );
        assert!(
            reuse_prover_state.narg_string().is_empty(),
            "prover must not emit any proof bytes on pad-reuse rejection"
        );

        // Verifier: only consume 1 pad while the bound claims reference PadIndex(1).
        let mut reuse_verifier_state = new_verifier_channel(DOMAIN, &fx.proof_bytes);
        JoltTranscript::append(&mut reuse_verifier_state, &RUN_SALT);
        let mut reuse_view = CommittedPadsView::receive(
            fx.layout.clone(),
            PAD_COMMITMENT,
            &mut reuse_verifier_state,
        );
        reuse_view.take(1).unwrap();
        let err = fx
            .verify(
                &mut reuse_verifier_state,
                &mut reuse_view,
                fx.masked_claims.clone(),
                &fx.compressor,
            )
            .unwrap_err();
        assert!(
            matches!(err, AkitaError::InvalidSetup(_)),
            "expected InvalidSetup on verifier pad reuse, got {err}"
        );

        // Counting: only consume 1 pad while `masked_openings` references PadIndex(1).
        let mut reuse_count_view = CommittedPadsView::counting();
        reuse_count_view.take(1).unwrap();
        let err = fx
            .verifier
            .count_masked_prefix(
                &mut reuse_count_view,
                fx.verify_statement(),
                fx.masked_openings.clone(),
                &fx.compressor,
                BasisMode::Lagrange,
            )
            .unwrap_err();
        assert!(
            matches!(err, AkitaError::InvalidSetup(_)),
            "expected InvalidSetup on counting pad reuse, got {err}"
        );
    });
}

#[test]
fn masked_prefix_rejects_an_oversized_payload_len() {
    with_fixture(|fx| {
        // An oversized `ImageCompression::payload_len` must return a clean
        // `InvalidSetup` error and never panic, allocate, emit bytes, or call
        // `compress` in `count_masked_prefix`, `verify_masked_prefix`, or
        // `prove_masked_prefix`.
        struct OversizedPayloadCodec {
            reported_len: usize,
            compress_calls: std::sync::atomic::AtomicUsize,
        }
        impl ImageCompression<F> for OversizedPayloadCodec {
            fn payload_len(&self, _: usize) -> Result<usize, AkitaError> {
                Ok(self.reported_len)
            }
            fn witness_len(&self, _: usize) -> Result<usize, AkitaError> {
                Ok(0)
            }
        }
        impl ImageCompressor<F> for OversizedPayloadCodec {
            fn compress(&self, _: &[F]) -> Result<CompressedImage<F>, AkitaError> {
                self.compress_calls
                    .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                panic!("compress must not be called when payload_len exceeds maximum bound");
            }
        }
        for huge_len in [
            akita_types::MAX_UNTRUSTED_COMMITMENT_COEFFICIENTS + 1,
            (isize::MAX as usize / 16) + 1,
            (usize::MAX / 16) + 1,
        ] {
            let codec = OversizedPayloadCodec {
                reported_len: huge_len,
                compress_calls: std::sync::atomic::AtomicUsize::new(0),
            };
            let mut huge_count_view = CommittedPadsView::counting();
            huge_count_view.take(NUM_POLYS).unwrap();
            let err = fx
                .verifier
                .count_masked_prefix(
                    &mut huge_count_view,
                    fx.verify_statement(),
                    fx.masked_openings.clone(),
                    &codec,
                    BasisMode::Lagrange,
                )
                .unwrap_err();
            assert!(
                matches!(err, AkitaError::InvalidSetup(_)),
                "expected InvalidSetup for oversized payload_len={huge_len}, got {err}"
            );

            let mut huge_vstate = new_verifier_channel(DOMAIN, &fx.proof_bytes);
            let (mut huge_vpads, masked) = fx.read_statement(&mut huge_vstate, fx.layout.clone());
            let err = fx
                .verify(&mut huge_vstate, &mut huge_vpads, masked, &codec)
                .unwrap_err();
            assert!(
                matches!(err, AkitaError::InvalidSetup(_)),
                "expected InvalidSetup for oversized verify payload_len={huge_len}, got {err}"
            );

            let mut huge_ppads = fx.fresh_pads();
            let _ = huge_ppads.mask(&fx.evaluations).unwrap();
            let mut huge_pstate = new_prover_channel(DOMAIN);
            let err = fx
                .prove(&fx.masked_claims, &mut huge_ppads, &mut huge_pstate, &codec)
                .err()
                .expect("prover must reject oversized payload_len before compress");
            assert!(
                matches!(err, FoldResponseError::Akita(AkitaError::InvalidSetup(_))),
                "expected InvalidSetup for oversized prover payload_len={huge_len}, got {err}"
            );
            assert_eq!(
                codec
                    .compress_calls
                    .load(std::sync::atomic::Ordering::SeqCst),
                0,
                "prover must reject oversized payload_len before invoking compress"
            );
            assert!(
                huge_pstate.narg_string().is_empty(),
                "prover must emit zero proof bytes when preflight rejects oversized payload_len"
            );
        }
    });
}

#[test]
fn masked_prefix_fold_overflow_wipes_claims_and_spends_the_pads() {
    with_fixture(|fx| {
        // The backend rejects the one-shot fold response at the cut. The
        // prover ends with FoldOverflow and wipes the claims and the prepared
        // openings. The pads and the transcript are spent: a retry on them
        // runs out of base pads instead of reusing one, so the caller must
        // restart with new pads and a new transcript.
        let cut = fx.zk_cfg.cut_level();
        let mut spent_pads = fx.fresh_pads();
        let mut spent_state = new_prover_channel(DOMAIN);
        let (spent_claims, _) =
            mask_and_bind_claims::<F, F, _, _>(&mut spent_state, &mut spent_pads, &fx.evaluations)
                .unwrap();
        let wiped_before = wiped_evaluations();
        let secret_before = fx.backend.secret_openings_seen();
        fx.backend.reject_next_fold_at(cut);
        let err = fx
            .prove(
                &spent_claims,
                &mut spent_pads,
                &mut spent_state,
                &fx.compressor,
            )
            .err()
            .expect("a rejected one-shot fold response must fail the proof");
        assert!(
            matches!(err, FoldResponseError::FoldOverflow { level } if level == cut),
            "expected FoldOverflow at the cut, got {err}"
        );
        assert!(!fx.backend.fold_rejection_pending());
        // The failed proof wipes the root claims and the claim of every
        // recursive level up to the cut, as the honest proof does.
        let failed_wipes = wiped_evaluations() - wiped_before;
        assert_eq!(failed_wipes, fx.proof_wipes);
        assert_eq!(failed_wipes, NUM_POLYS + cut as usize);
        assert!(
            fx.backend.secret_openings_seen() - secret_before > cut as usize,
            "every masked level up to the cut must prepare secret openings"
        );
        let spent = spent_pads.mask(&[]).unwrap().0.start;
        assert!(
            spent > NUM_POLYS && spent <= fx.layout.auxiliary.start,
            "the levels before the cut must have used base pads"
        );
        let err = fx
            .prove(
                &spent_claims,
                &mut spent_pads,
                &mut spent_state,
                &fx.compressor,
            )
            .err()
            .expect("a retry on spent pads must fail");
        assert!(
            matches!(err, FoldResponseError::Akita(AkitaError::InvalidSetup(_))),
            "expected InvalidSetup on a retry with spent pads, got {err}"
        );
    });
}
