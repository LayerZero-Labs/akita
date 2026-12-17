//! The zero-knowledge sumcheck under Whiteout's masking.
//!
//! The prover masks every round message and the twenty evaluations with
//! committed one-time pads. The verifier keeps each running claim as an
//! affine form in the pads and lowers the final check into one product row,
//! `sum_f quad_f e_f^2 = claim - sum_f lin_f e_f`, whose operands are the
//! masked evaluations `e_f`.

use akita_error::AkitaError;
use akita_transcript::{
    exchange_extension_group, ext_challenge, ext_challenges, ProverChannel, VerifierChannel,
};
use jolt_field::{One, Ring, Zero};
use jolt_transcript::ClaimDomain;
use jolt_zk::masking::{
    AffineRow, CommittedPads, CommittedPadsView, OperandShapeDomain, PadIndex, ProductOperand,
    ProductPair, ProductRow, ZkError,
};

use super::sumcheck::{
    site, Challenges, Clear, FinalWeights, Transcript, STAGE_EVALS, STAGE_ROUND,
    STAGE_ROUND_CHALLENGE,
};
use super::witness::{DECOMPOSITION_OFFSET, LOG_RING_DEGREE, NUM_POLYS};
use super::{B, E};

pub fn zk_err(e: AkitaError) -> ZkError {
    ZkError::Whiteout(Box::new(e))
}

/// The prover's transcript: round messages go out masked.
pub struct MaskedProver<'a, O> {
    pub channel: &'a mut ProverChannel,
    pub pads: &'a mut CommittedPads<E, O>,
}

impl<O> Transcript for MaskedProver<'_, O> {
    fn challenges(&mut self, stage: u32, count: usize) -> Result<Vec<E>, AkitaError> {
        ext_challenges::<E, _>(self.channel, site(stage, 0), count)
    }

    fn round(&mut self, round: u32, values: &mut [E; 3]) -> Result<(), AkitaError> {
        let (_, masked) = self
            .pads
            .mask(values)
            .map_err(|e| AkitaError::InvalidInput(format!("masking a round: {e:?}")))?;
        let mut message = [masked[0], masked[1], masked[2]];
        exchange_extension_group::<B, E, _>(self.channel, site(STAGE_ROUND, round), &mut message)
    }

    fn round_challenge(&mut self, round: u32) -> Result<E, AkitaError> {
        ext_challenge::<E, _>(self.channel, site(STAGE_ROUND_CHALLENGE, round))
    }
}

/// Send the masked evaluations; returns them as masked opening claims.
pub fn send_evaluations<O>(
    channel: &mut ProverChannel,
    pads: &mut CommittedPads<E, O>,
    evals: &[E],
) -> Result<Vec<AffineRow<E>>, ZkError> {
    let (slots, masked) = pads.mask(evals)?;
    let mut sent = masked.clone();
    exchange_extension_group::<B, E, _>(channel, site(STAGE_EVALS, 0), &mut sent).map_err(zk_err)?;
    Ok(masked
        .iter()
        .enumerate()
        .map(|(f, &m)| AffineRow::masked(m, PadIndex(slots.start + f)))
        .collect())
}

/// What the verifier knows after the masked sumcheck.
pub struct MaskedSumcheck {
    pub point: Vec<E>,
    /// The masked evaluations as affine forms `e_hat_f - p_f`.
    pub evals: Vec<AffineRow<E>>,
    /// The check `sum_f quad_f e_f^2 + sum_f lin_f e_f = claim`.
    pub row: ProductRow<E>,
}

/// Replay the masked rounds and read the masked evaluations.
pub fn replay<C>(
    channel: &mut VerifierChannel<'_>,
    pads: &mut CommittedPadsView<C>,
    steps: usize,
) -> Result<MaskedSumcheck, ZkError> {
    if !steps.is_power_of_two() || steps < 2 {
        return Err(ZkError::InvalidRelation {
            reason: "the step count is not a power of two",
        });
    }
    let n = LOG_RING_DEGREE + steps.trailing_zeros() as usize;
    let ch = Challenges::draw(&mut Clear(&mut *channel), n - LOG_RING_DEGREE).map_err(zk_err)?;
    let mut claim = AffineRow::constant(E::from_i64(-DECOMPOSITION_OFFSET));
    let mut point = Vec::with_capacity(n);
    for round in 0..n as u32 {
        let slots = pads.take(3)?;
        let mut message = [E::zero(); 3];
        exchange_extension_group::<B, E, _>(channel, site(STAGE_ROUND, round), &mut message)
            .map_err(zk_err)?;
        let c: Vec<AffineRow<E>> = (0..3)
            .map(|j| AffineRow::masked(message[j], PadIndex(slots.start + j)))
            .collect();
        let (c0, c2, c3) = (&c[0], &c[1], &c[2]);
        // c1 = claim - 2 c0 - c2 - c3.
        let c1 = claim
            .add_scaled(c0, -E::from_i64(2))
            .add_scaled(c2, -E::one())
            .add_scaled(c3, -E::one());
        let x = ext_challenge::<E, _>(channel, site(STAGE_ROUND_CHALLENGE, round)).map_err(zk_err)?;
        let x2 = x * x;
        claim = c0
            .add_scaled(&c1, x)
            .add_scaled(c2, x2)
            .add_scaled(c3, x2 * x);
        point.push(x);
    }
    let slots = pads.take(NUM_POLYS)?;
    let mut masked = vec![E::zero(); NUM_POLYS];
    exchange_extension_group::<B, E, _>(channel, site(STAGE_EVALS, 0), &mut masked)
        .map_err(zk_err)?;
    let evals: Vec<AffineRow<E>> = masked
        .iter()
        .enumerate()
        .map(|(f, &m)| AffineRow::masked(m, PadIndex(slots.start + f)))
        .collect();
    let weights = FinalWeights::new(&ch, &point);
    let mut z = claim;
    for (e, &l) in evals.iter().zip(&weights.lin) {
        z = z.add_scaled(e, -l);
    }
    let mut pairs = evals
        .iter()
        .zip(&weights.quad)
        .map(|(e, &q)| {
            let x = e.as_masked_operand().ok_or(ZkError::InvalidRelation {
                reason: "an evaluation is not a single masked slot",
            })?;
            Ok(ProductPair {
                x: ProductOperand::Masked(x),
                y: e.scale(q),
            })
        })
        .collect::<Result<Vec<_>, ZkError>>()?;
    let first = pairs.remove(0);
    Ok(MaskedSumcheck {
        point,
        evals,
        row: ProductRow {
            first,
            rest: pairs,
            z,
        },
    })
}

/// Record the product row's operand pads (the evaluation slots starting at
/// `start`) in the pad layout, as `replay` emits them.
pub fn record_operands(shape: &mut OperandShapeDomain, start: usize) -> Result<(), ZkError> {
    let pair = |f: usize| (Some(PadIndex(start + f)), None);
    <OperandShapeDomain as ClaimDomain<E>>::products_into(
        shape,
        pair(0),
        (1..NUM_POLYS).map(pair).collect(),
        None,
    )
}

// ---------------------------------------------------------------------------
// The zero-knowledge proof: setup, prover, verifier and measurement.
// ---------------------------------------------------------------------------

use std::sync::Arc;
use std::time::Instant;

use akita_config::{policy_of, CommitmentConfig, TrustedScheduleCatalog};
use akita_cpu_backend::{CpuBackend, GroupContext};
use akita_params::zk::{AdmittedZkSchedule, AkitaZkConfig, ResidualGeometry, ZkOpeningSchedule};
use akita_params::{
    BasisMode, ChunkedWitnessCfg, CommittedGroupBatchProfile, OpeningClaimsLayout,
    OpeningScheduleSelection, PolynomialGroupLayout, ScheduleLookupKey,
};
use akita_pcs::AkitaCommitmentScheme;
use akita_planner::find_zk_schedule;
use akita_prover::{prove_masked_prefix, FoldResponseError, SelectedProverOpeningData};
use akita_serialization::{AkitaSerialize, Compress};
use akita_transcript::{new_prover_channel, new_verifier_channel, public_bytes, public_extensions, ProtocolSiteId};
use akita_types::zk::ImageCompression;
use akita_types::{
    AkitaExpandedSetup, CommittedGroup, GroupBatchStatement, MaskedOpeningClaims, OpeningClaims,
    PolynomialGroupClaims, Stage2OracleWeights,
};
use akita_verifier::{AkitaVerifier, SetupMode};
use akita_zk::backend::{prepare_prover, residual_commitment_from_opening, ResidualWitness};
use akita_zk::completion::{AkitaCompletionCommitment, AkitaCompletionProof, CompletionFp64Aux2};
use akita_zk::sigma::{FirstMessageCommitSetup, ResidualCommitmentSetup, SigmaParams, SigmaWitnessLayout};
use akita_zk::{
    required_zk_shared_matrix_elements, AkitaZkPadCommitment, AkitaZkProfile, AkitaZkProof,
    PadCommitmentParams, PadCommitmentSetup, ProfileSetup, Q64Ext2Profile, ResidualCommitment,
    TwoLevelBinaryCompression,
};
use akita_zk_prover::{commit_pads, PreparedCompression};
use akita_zk_verifier::{receive_pad_commitment, residual_commitment_from_claim, VerifierBackend};
use jolt_field::CanonicalEncoding;
use jolt_zk::masking::{PadLayout, ResidualRelation, ResidualRows};
use rand_chacha::ChaCha20Rng;
use rand_core::SeedableRng;

use super::completion_fixture::{plan_aux_catalog, plan_z_catalog, RealAkitaCompletionHarness};
use super::sumcheck::STAGE_DIGEST;
use super::{median, ms, reps, PrgZk, Witness, SESSION};

const D: usize = 64;
const D1: usize = 64;
const D2: usize = 32;
const NP: usize = <Q64Ext2Profile as AkitaZkProfile>::CRT_NUM_PRIMES;
const NS: usize = <Q64Ext2Profile as AkitaZkProfile>::FIRST_MSG_SLICES;
/// Whiteout's fp64 settings: cut after two folds, ring dimension 256.
const CUT_LEVEL: u32 = 2;
const TAIL_RING_DIM: usize = 256;

type Proof = AkitaZkProof<B, AkitaCompletionCommitment, AkitaCompletionProof, E>;

/// Everything the prover sends after committing to the witness.
pub struct ZkProof {
    pub pad_commitment: AkitaZkPadCommitment<B>,
    /// Masked round messages, masked evaluations and the masked Akita prefix.
    pub narg: Vec<u8>,
    pub masked_auxiliary: Vec<E>,
    pub tail: Proof,
}

impl ZkProof {
    /// Wire bytes, counted as Akita's standalone ZK benchmark counts them.
    pub fn wire_bytes(&self) -> (usize, usize, usize) {
        let f = (B::MODULUS_BITS as usize).div_ceil(8);
        let e = f * 2;
        let pads = self.pad_commitment.run_salt.len() + self.pad_commitment.payload.len() * f;
        let prefix = self.narg.len() + self.masked_auxiliary.len() * e;
        let s = &self.tail.sigma;
        let sigma = s.cm_t_fm.len() * f
            + s.attempt_nonce.len()
            + s.lift.len()
            + usize::from(s.rho_pow_nonce.is_some()) * 8;
        let c = &self.tail.completion;
        let product = c.product_sumcheck.as_ref().map_or(0, |(_, sc)| {
            e + sc.round_polys.len() * 2 * e
                + sc.round_nonces.iter().filter(|n| n.is_some()).count() * 8
                + 2 * e
        });
        let fused = c.fused_sumcheck.round_polys.len() * 3 * e
            + c.fused_sumcheck.round_nonces.iter().filter(|n| n.is_some()).count() * 8
            + 2 * e;
        let nonces = [
            c.alpha_eval_nonce,
            c.lambda_nonce,
            c.eta_tau_pad_nonce,
            c.tau_aux_nonce,
            c.gamma_zeta_nonce,
        ]
        .iter()
        .filter(|n| n.is_some())
        .count()
            * 8;
        let completion = c.packed_projection.len()
            + product
            + fused
            + nonces
            + c.root_commitment.cm_z_bytes.len()
            + c.root_commitment.cm_aux_bytes.len()
            + c.opening_proof.proof_bytes.len();
        let tail = sigma + completion;
        (pads + prefix + tail, pads + prefix, tail)
    }
}

/// The verifier's replay up to the cut: pads, digest, masked sumcheck, masked
/// Akita prefix and masked auxiliary values. Returns the residual relation,
/// with the sumcheck's final check as its first product row, and the cut
/// commitment. The prover runs it on its own transcript to build the same
/// relation.
#[allow(clippy::too_many_arguments)]
fn replay_prefix(
    channel: &mut VerifierChannel<'_>,
    verifier: &AkitaVerifier<PrgZk>,
    selection: OpeningScheduleSelection,
    pad_setup: &PadCommitmentSetup<B, E, D1, D2, NP>,
    compression: &dyn ImageCompression<B>,
    pad_layout: &PadLayout,
    group: &CommittedGroup<B>,
    steps: usize,
    pad_commitment: &AkitaZkPadCommitment<B>,
    masked_auxiliary: &[E],
    proved_stage2: &[Stage2OracleWeights<E>],
) -> Result<(ResidualRelation<E>, ResidualCommitment<B, E>), ZkError> {
    let mut pads =
        receive_pad_commitment(pad_setup, pad_layout, pad_commitment.clone(), &mut *channel)?;
    public_bytes(channel, site(STAGE_DIGEST, 0), group.digest().as_bytes()).map_err(zk_err)?;
    let sumcheck = replay(channel, &mut pads, steps)?;
    let statement = GroupBatchStatement::new(
        selection,
        OpeningClaims::from_groups(vec![PolynomialGroupClaims::new(
            sumcheck.point.clone(),
            vec![E::zero(); NUM_POLYS],
            group,
        )
        .map_err(zk_err)?])
        .map_err(zk_err)?,
    )
    .map_err(zk_err)?;
    let prefix = verifier
        .lower_proved_masked_prefix(
            channel,
            &mut pads,
            statement,
            sumcheck.evals,
            compression,
            BasisMode::Lagrange,
            proved_stage2,
        )
        .map_err(zk_err)?;
    if prefix.residual_claim().cut_level() != CUT_LEVEL {
        return Err(ZkError::InvalidRelation {
            reason: "the masked prefix stops at another cut",
        });
    }
    let aux_slots = pads.take(masked_auxiliary.len())?;
    public_extensions::<B, E, _>(channel, ProtocolSiteId::default(), masked_auxiliary)
        .map_err(zk_err)?;
    pads.finish()?;
    let mut relation = ResidualRelation::new(pad_layout.clone(), 1);
    relation.products.push(sumcheck.row);
    prefix
        .rows(masked_auxiliary, aux_slots)
        .append_rows(&mut relation)?;
    Ok((relation, residual_commitment_from_claim(prefix.residual_claim())))
}

/// Prove and verify with zero knowledge; print the numbers as one JSON line.
pub fn run(outputs: usize, witness: &Witness, tampered: Option<&Witness>) {
    let (steps, n) = (witness.steps, witness.num_vars);
    let chunking = ChunkedWitnessCfg::default_non_chunked();
    let t_setup = Instant::now();
    let layout = PolynomialGroupLayout::new(n, NUM_POLYS);
    let key = ScheduleLookupKey::single(layout);
    let contract = PrgZk::committed_source_contract().unwrap();
    let planned = find_zk_schedule(
        &key,
        contract,
        &[],
        &policy_of::<PrgZk>(chunking),
        PrgZk::ring_challenge_config,
        ZkOpeningSchedule::from_config(AkitaZkConfig::new(CUT_LEVEL, 7, TAIL_RING_DIM).unwrap()),
    )
    .expect("plan the ZK schedule");
    let schedule = planned.schedule;
    let profiles =
        CommittedGroupBatchProfile::from_profiles(vec![schedule.root.params.own_group().profile])
            .unwrap();
    let catalog =
        TrustedScheduleCatalog::<PrgZk>::try_from_rows([(profiles, schedule.clone())], chunking)
            .unwrap();
    let scheme = AkitaCommitmentScheme::<PrgZk>::new(catalog.clone());
    let setup = scheme.setup_prover(n, NUM_POLYS).unwrap();
    let backend = CpuBackend::<B, E>::new(setup.expanded.clone()).unwrap();
    let row = catalog.resolve_key(&key).expect("resolve the ZK schedule");
    let selection = row.selection();
    let opening_layout = OpeningClaimsLayout::from_groups(vec![layout]).unwrap();
    let prefix_ids =
        akita_config::required_setup_prefix_slot_ids_for_schedule(row.schedule(), &opening_layout)
            .unwrap();
    let prefixes = backend
        .import_setup_prefixes(&setup.prefix_slots, &prefix_ids)
        .unwrap();
    let verifier = AkitaVerifier::for_selection(
        scheme.setup_verifier(&setup).unwrap(),
        catalog.clone(),
        selection,
        None,
        SetupMode::Check,
    )
    .unwrap();

    let admitted = AdmittedZkSchedule::new(row.schedule(), contract, PrgZk::EXT_DEGREE).unwrap();
    let geometry = ResidualGeometry::new(admitted, <B as CanonicalEncoding>::MODULUS_BITS).unwrap();
    let w_k_len = row.schedule().recursive_folds[CUT_LEVEL as usize - 1].output_witness_len;
    let count_compression = TwoLevelBinaryCompression::<B, D1, D2, NP>::from_expanded(
        Arc::clone(&setup.expanded),
        geometry.commitment_len().unwrap(),
    )
    .unwrap();

    // Pad layout: the round messages, the evaluations, the Akita prefix,
    // then the operand of each square in the final check.
    let sample_group = {
        let src = backend.import_source(witness.polys()).unwrap();
        backend
            .commit(&catalog, &src, GroupContext::scheduler_without_precommitted_groups())
            .unwrap()
            .committed_group
    };
    let mut view = CommittedPadsView::counting();
    view.take(3 * n).unwrap();
    let eval_slots = view.take(NUM_POLYS).unwrap();
    let placeholder: MaskedOpeningClaims<E> = (0..NUM_POLYS)
        .map(|f| AffineRow::masked(E::zero(), PadIndex(eval_slots.start + f)))
        .collect();
    let count_statement = GroupBatchStatement::new(
        selection,
        OpeningClaims::from_groups(vec![PolynomialGroupClaims::new(
            vec![E::zero(); n],
            vec![E::zero(); NUM_POLYS],
            &sample_group,
        )
        .unwrap()])
        .unwrap(),
    )
    .unwrap();
    let count_layout = verifier
        .count_masked_prefix(
            &mut view,
            count_statement,
            placeholder,
            &count_compression,
            BasisMode::Lagrange,
        )
        .unwrap();
    let mut shape = OperandShapeDomain::new(view.used());
    record_operands(&mut shape, eval_slots.start).unwrap();
    count_layout.shape(&mut shape).unwrap();
    let pad_layout = shape.layout().unwrap();

    let (l2_plan, pad_params) =
        PadCommitmentParams::plan_for_residual(&geometry, w_k_len, &pad_layout).unwrap();
    let first_msg_len = SigmaWitnessLayout::required_v_len(Some(&geometry), &pad_params).unwrap();
    let required =
        required_zk_shared_matrix_elements(Some(&geometry), &pad_params, first_msg_len).unwrap();
    let expanded = if setup.expanded.shared_matrix().num_field_elements() >= required {
        Arc::clone(&setup.expanded)
    } else {
        Arc::new(
            AkitaExpandedSetup::derive_stream(setup.expanded.descriptor().setup_seed.clone(), required)
                .unwrap(),
        )
    };
    let residual_p =
        ResidualCommitmentSetup::new(geometry.clone(), Arc::clone(&expanded), w_k_len).unwrap();
    let pad_setup_p = PadCommitmentSetup::from_expanded(
        Arc::clone(&expanded),
        pad_params,
        pad_layout.operand_pads.clone(),
    )
    .unwrap();
    let first_msg =
        FirstMessageCommitSetup::<B, D, D1, D2, NP, NS>::from_expanded(expanded, first_msg_len)
            .unwrap();
    let wit_layout =
        SigmaWitnessLayout::compute(Some(&residual_p), &pad_setup_p, &first_msg).unwrap();
    assert_eq!(l2_plan.n_z, wit_layout.n_z);
    let sigma_params = SigmaParams::from_l2_plan(&l2_plan).unwrap();
    let nu_z = sigma_params.projection_plan.nu_z() as usize;
    let nu_aux = wit_layout.nu_aux;
    let completion = completion_harness(sigma_params.z_linf_bound, nu_z, nu_aux, chunking);
    let setup_p = ProfileSetup::<B, E, _, D, D1, D2, NP, NS>::new(
        pad_setup_p,
        Some(residual_p),
        sigma_params.clone(),
        completion.prover_pcs(),
    )
    .unwrap();
    let setup_v = ProfileSetup::<B, E, _, D, D1, D2, NP, NS>::new_verifier_only(
        setup.expanded.descriptor().setup_seed.clone(),
        pad_params,
        &pad_layout,
        Some((geometry, w_k_len)),
        sigma_params,
        completion.verifier_pcs(),
    )
    .unwrap();
    prepare_prover(&setup_p);
    let residual_p = setup_p.residual_setup().unwrap();
    let setup_ms = ms(t_setup);
    println!(
        "  zk setup: pads={} operands={} n_z={} nu_z={nu_z} nu_aux={nu_aux} ({setup_ms:.0} ms)",
        pad_layout.num_pads,
        pad_layout.operand_pads.len(),
        wit_layout.n_z
    );

    // Returns the proof, the commitment and [total, commit, pads, sumcheck,
    // prefix, lowering, tail] in milliseconds.
    let prove = |w: &Witness, seed: u8| -> Result<(ZkProof, CommittedGroup<B>, [f64; 7]), ZkError> {
        let polys = w.polys();
        let mut rng = ChaCha20Rng::from_seed([seed; 32]);
        let start = Instant::now();
        let src = backend.import_source(polys).unwrap();
        let commit = backend
            .commit(&catalog, &src, GroupContext::scheduler_without_precommitted_groups())
            .unwrap();
        let commit_ms = ms(start);
        let t = Instant::now();
        let mut ch = new_prover_channel(SESSION);
        let (mut pads, pad_commitment) =
            commit_pads(setup_p.pad_setup(), &pad_layout, &mut ch, &mut rng)?;
        let pads_ms = ms(t);
        let t = Instant::now();
        public_bytes(&mut ch, site(STAGE_DIGEST, 0), commit.committed_group.digest().as_bytes())
            .map_err(zk_err)?;
        let (point, evals) = super::sumcheck::prove(
            &mut MaskedProver {
                channel: &mut ch,
                pads: &mut pads,
            },
            &w.bits,
            steps,
        )
        .map_err(zk_err)?;
        let masked_openings = send_evaluations(&mut ch, &mut pads, &evals)?;
        let sumcheck_ms = ms(t);
        let t = Instant::now();
        let opening = SelectedProverOpeningData::from_committed_claims::<PrgZk>(
            OpeningClaims::from_groups(vec![PolynomialGroupClaims::new(
                point,
                evals,
                commit.committed_group.clone(),
            )
            .map_err(zk_err)?])
            .map_err(zk_err)?,
            vec![commit.private_handle.clone()],
            &catalog,
        )
        .map_err(zk_err)?;
        assert_eq!(opening.selection(), selection);
        let (residual_opening, auxiliary) = prove_masked_prefix::<PrgZk, _, _>(
            setup.expanded.descriptor(),
            &catalog,
            &backend,
            &prefixes,
            opening,
            &masked_openings,
            &mut pads,
            &mut ch,
            &PreparedCompression(residual_p.u_res_compression()),
            BasisMode::Lagrange,
        )
        .map_err(|err| match err {
            FoldResponseError::FoldOverflow { level } => ZkError::FoldOverflow { level },
            FoldResponseError::Akita(e) => zk_err(e),
        })?;
        let (_, masked_auxiliary) = pads.mask(&auxiliary)?;
        public_extensions::<B, E, _>(&mut ch, ProtocolSiteId::default(), &masked_auxiliary)
            .map_err(zk_err)?;
        let narg = ch.narg_string().to_vec();
        let prefix_ms = ms(t);
        let t = Instant::now();
        let (relation, lowered) = {
            let mut tr = new_verifier_channel(SESSION, &narg);
            let lowered = replay_prefix(
                &mut tr,
                &verifier,
                selection,
                setup_p.pad_setup(),
                residual_p.u_res_compression(),
                &pad_layout,
                &commit.committed_group,
                steps,
                &pad_commitment,
                &masked_auxiliary,
                residual_opening
                    .stage2_oracle_weights
                    .as_deref()
                    .unwrap_or_default(),
            )?;
            tr.check_eof().map_err(|_| ZkError::TranscriptRejected)?;
            lowered
        };
        let residual_cm = residual_commitment_from_opening(&residual_opening);
        if residual_cm != lowered {
            return Err(ZkError::InvalidRelation {
                reason: "prover commitment differs from the lowered cut commitment",
            });
        }
        let residual_wit = ResidualWitness::from_residual_opening(residual_opening);
        let lower_ms = ms(t);
        let t = Instant::now();
        let (tail, _) = akita_zk_prover::prove_with_timings(
            &setup_p,
            &relation,
            pads,
            Some(&residual_cm),
            Some(&residual_wit),
            &mut ch,
            &mut rng,
        )?;
        let tail_ms = ms(t);
        let total_ms = ms(start);
        Ok((
            ZkProof {
                pad_commitment,
                narg,
                masked_auxiliary,
                tail,
            },
            commit.committed_group,
            [total_ms, commit_ms, pads_ms, sumcheck_ms, prefix_ms, lower_ms, tail_ms],
        ))
    };

    let verify = |proof: &ZkProof, group: &CommittedGroup<B>| -> Result<(), ZkError> {
        let mut tr = new_verifier_channel(SESSION, &proof.narg);
        let (relation, cut) = replay_prefix(
            &mut tr,
            &verifier,
            selection,
            setup_v.pad_setup(),
            setup_v.residual_setup().unwrap().u_res_compression(),
            &pad_layout,
            group,
            steps,
            &proof.pad_commitment,
            &proof.masked_auxiliary,
            &[],
        )?;
        VerifierBackend::verify_residual_inner(
            &setup_v,
            &relation,
            &pad_layout,
            &proof.pad_commitment.payload,
            Some(&cut),
            &proof.tail,
            &mut tr,
        )?;
        tr.check_eof().map_err(|_| ZkError::TranscriptRejected)
    };

    if let Some(bad) = tampered {
        let outcome = match prove(bad, 0x5a) {
            Err(e) => format!("prover refuses ({e})"),
            Ok((proof, group, _)) => match verify(&proof, &group) {
                Err(e) => format!("verifier rejects ({e})"),
                Ok(()) => panic!("the ZK verifier accepted a false statement"),
            },
        };
        println!("  tampered witness: {outcome}");
        let bad_group = {
            let src = backend.import_source(bad.polys()).unwrap();
            backend
                .commit(&catalog, &src, GroupContext::scheduler_without_precommitted_groups())
                .unwrap()
                .committed_group
        };
        let (proof, _, _) = prove(witness, 0x5b).expect("ZK prove");
        let result = verify(&proof, &bad_group);
        println!(
            "  honest proof against the tampered commitment: verifier {}",
            if result.is_err() { "rejects" } else { "ACCEPTS" }
        );
        assert!(result.is_err(), "the ZK verifier accepted a proof for another commitment");
    }

    let (proof, group, _) = prove(witness, 0x63).expect("ZK prove");
    verify(&proof, &group).expect("ZK proof verifies");
    let mut runs = Vec::new();
    for rep in 0..reps() {
        runs.push(prove(witness, 0x64 + rep as u8).expect("ZK prove"));
    }
    let mut verify_ms = Vec::new();
    for (proof, group, _) in &runs {
        let start = Instant::now();
        verify(proof, group).expect("ZK proof verifies");
        verify_ms.push(ms(start));
    }
    let column = |i: usize| median(runs.iter().map(|r| r.2[i]).collect());
    let (proof_bytes, prefix_bytes, tail_bytes) = runs[0].0.wire_bytes();
    let commitment_bytes = runs[0].1.commitment().serialized_size(Compress::Yes);
    println!(
        "  zk: prove {:.1} ms (commit {:.1}, pads {:.1}, sumcheck {:.1}, prefix {:.1}, lowering {:.1}, tail {:.1}) | verify {:.2} ms | proof {} B (prefix {}, tail {}) + commitment {} B = {:.1} KiB",
        column(0),
        column(1),
        column(2),
        column(3),
        column(4),
        column(5),
        column(6),
        median(verify_ms.clone()),
        proof_bytes,
        prefix_bytes,
        tail_bytes,
        commitment_bytes,
        (proof_bytes + commitment_bytes) as f64 / 1024.0,
    );
    println!(
        "BENCH_JSON {{\"mode\":\"zk\",\"outputs\":{outputs},\"steps\":{steps},\"num_vars\":{n},\"prove_ms\":{:.3},\"commit_ms\":{:.3},\"pads_ms\":{:.3},\"sumcheck_ms\":{:.3},\"prefix_ms\":{:.3},\"lowering_ms\":{:.3},\"tail_ms\":{:.3},\"verify_ms\":{:.3},\"proof_bytes\":{proof_bytes},\"commitment_bytes\":{commitment_bytes},\"setup_ms\":{setup_ms:.1},\"reps\":{}}}",
        column(0),
        column(1),
        column(2),
        column(3),
        column(4),
        column(5),
        column(6),
        median(verify_ms),
        runs.len(),
    );
}

/// Akita's completion setup for the Σ-protocol's response, as in Akita's
/// standalone ZK benchmark: the narrowest fp64 response width covering the box.
fn completion_harness(
    l_box: u32,
    nu_z: usize,
    nu_aux: usize,
    chunking: ChunkedWitnessCfg,
) -> RealAkitaCompletionHarness<CompletionFp64Aux2> {
    use akita_zk::completion::{
        completion_fp64_z_width, CompletionFp64Z18, CompletionFp64Z19, CompletionFp64Z20,
        CompletionFp64Z26,
    };
    let bits = completion_fp64_z_width(l_box).expect("a completion width covers the response");
    macro_rules! with_width {
        ($($z:ty),+) => {
            $(
                if bits == <$z>::decomposition().log_commit_bound {
                    let z = plan_z_catalog::<$z>(nu_z, chunking);
                    let aux = plan_aux_catalog::<_, CompletionFp64Aux2>(nu_z, nu_aux, chunking, &z);
                    return RealAkitaCompletionHarness::new(nu_z, nu_aux, z, aux);
                }
            )+
        };
    }
    with_width!(CompletionFp64Z18, CompletionFp64Z19, CompletionFp64Z20, CompletionFp64Z26);
    panic!("no fp64 completion preset has {bits}-bit responses");
}
