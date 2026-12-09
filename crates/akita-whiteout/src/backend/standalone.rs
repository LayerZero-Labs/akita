use super::*;

/// Complete serialized proof for a standalone Akita ZK polynomial opening
/// (`commit_pads` -> `prove_masked_prefix` -> `WhiteoutBackend::prove`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StandaloneZkOpeningProof<F, C, P> {
    /// 16-element compressed hiding pad commitment `cm(t_p)`.
    pub pad_commitment: WhiteoutPadCommitment<F>,
    /// Masked polynomial evaluation claims `m_hat = evals + p[0..num_polys]`.
    pub masked_evals: Vec<F>,
    /// Raw Spongefish NARG bytes emitted by `prove_masked_prefix`.
    pub masked_prefix_narg: Vec<u8>,
    /// Masked auxiliary stage-check values `aux_hat = aux + p[aux_slots]`.
    pub masked_auxiliary: Vec<F>,
    /// Whiteout Σ-protocol + two-group completion proof.
    pub whiteout_proof: WhiteoutProof<F, C, P>,
}

/// Per-stage prover timings for [`prove_standalone_zk_opening`].
#[cfg(feature = "prover")]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StandaloneZkOpeningTimingsNs {
    /// Statistically hiding pad sampling, commitment, and 2-level compression.
    pub pad_commit_ns: u64,
    /// Masked Akita prefix (`0..=cut_level`).
    pub masked_prefix_ns: u64,
    /// Whiteout Σ-protocol + completion breakdown.
    pub whiteout: WhiteoutProveTimingsNs,
}

/// Prove a standalone Akita ZK polynomial opening end-to-end:
///
/// 1. Commit one-time pads via [`WhiteoutBackend::commit_pads`].
/// 2. Mask the opening evaluation claims and absorb them into the transcript.
/// 3. Run [`prove_masked_prefix`] through cut level `k` using the anchor setup's
///    certified 2-level binary compressor for `cm(u_a)`.
/// 4. Mask the auxiliary values, absorb them, finish the pad cursor, build the
///    lowered [`ResidualRelation`], and run [`WhiteoutBackend::prove_with_timings`].
#[cfg(feature = "prover")]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn prove_standalone_zk_opening<Cfg, B, Pcs, R>(
    domain: &[u8],
    expanded_descriptor: &AkitaSetupDescriptor,
    schedules: &akita_config::TrustedScheduleCatalog<Cfg>,
    verifier_for_rows: &AkitaVerifier<Cfg>,
    backend: &B,
    prefixes: &SetupPrefixProverRegistry<WhiteoutField, B::CommitmentHandle>,
    opening: SelectedProverOpeningData<'_, WhiteoutField, B::CommitmentHandle, WhiteoutField>,
    verify_statement_for_rows: GroupBatchStatement<'_, WhiteoutField, WhiteoutField>,
    evaluations: &[WhiteoutField],
    pad_layout: &PadLayout,
    whiteout_setup: &WhiteoutSetup<WhiteoutField, Pcs>,
    basis: BasisMode,
    rng: &mut R,
) -> Result<
    (
        StandaloneZkOpeningProof<WhiteoutField, Pcs::Commitment, Pcs::OpeningProof>,
        StandaloneZkOpeningTimingsNs,
    ),
    ZkError,
>
where
    Cfg: CommitmentConfig<Field = WhiteoutField, ExtField = WhiteoutField>,
    WhiteoutField: CanonicalEncoding
        + AkitaSerialize
        + Unreduced
        + PseudoMersenne
        + Ring
        + ExtField<WhiteoutField>
        + Fold
        + MulBaseUnreduced<WhiteoutField>
        + 'static,
    <WhiteoutField as Unreduced>::Wide: From<WhiteoutField> + AdditiveGroup,
    B: ProverBackend<WhiteoutField, WhiteoutField>
        + ResidualExportKernel<WhiteoutField, WhiteoutField>
        + 'static,
    B::CommitmentHandle: CommitmentHandleMetadata,
    Pcs: CompletionPcsProver<WhiteoutField>,
    R: RngCore + CryptoRng,
{
    use std::time::Instant;

    let anchor_setup = whiteout_setup
        .anchor_setup()
        .ok_or(ZkError::InvalidRelation {
            reason: "standalone ZK opening requires an Akita residual anchor setup",
        })?;
    if anchor_setup.expanded().descriptor().setup_seed != expanded_descriptor.setup_seed
        || anchor_setup.expanded().descriptor().setup_seed
            != verifier_for_rows.setup().expanded().descriptor().setup_seed
    {
        return Err(ZkError::InvalidRelation {
            reason: "Akita ZK tail and masked prefix use different public setup seeds",
        });
    }
    whiteout_setup.prepare_prover();
    let compressor = anchor_setup.u_a_compression();
    let mut timings = StandaloneZkOpeningTimingsNs::default();

    // 1. Commit pads on the shared transcript.
    let mut p_tr = new_prover_channel(domain);
    let t0 = Instant::now();
    let (mut pads, pad_commitment) =
        WhiteoutBackend::<Pcs>::commit_pads(whiteout_setup, pad_layout, &mut p_tr, rng)?;
    timings.pad_commit_ns = t0.elapsed().as_nanos() as u64;

    // 2. Mask polynomial evaluations and bind on the same transcript.
    let (claim_slots, masked_evals) = pads.mask(evaluations)?;
    let masked_openings: MaskedOpeningClaims<WhiteoutField> = masked_evals
        .iter()
        .enumerate()
        .map(|(i, &m)| AffineRow::masked(m, PadIndex(claim_slots.start + i)))
        .collect();
    akita_transcript::public_extensions::<WhiteoutField, WhiteoutField, _>(
        &mut p_tr,
        ProtocolSiteId::default(),
        &masked_evals,
    )
    .map_err(|e| ZkError::Whiteout(Box::new(e)))?;

    // 3. Run masked Akita prefix through cut level k.
    let t1 = Instant::now();
    let (residual_opening, auxiliary) = prove_masked_prefix::<Cfg, _, _>(
        expanded_descriptor,
        schedules,
        backend,
        prefixes,
        opening,
        &masked_openings,
        &mut pads,
        &mut p_tr,
        compressor,
        basis,
    )
    .map_err(|err| match err {
        FoldResponseError::FoldOverflow { level } => ZkError::FoldOverflow { level },
        FoldResponseError::Akita(e) => ZkError::Whiteout(Box::new(e)),
    })?;
    timings.masked_prefix_ns = t1.elapsed().as_nanos() as u64;

    // 4. Mask auxiliary values, absorb them, and snapshot prefix NARG bytes.
    let (aux_slots, masked_auxiliary) = pads.mask(&auxiliary)?;
    akita_transcript::public_extensions::<WhiteoutField, WhiteoutField, _>(
        &mut p_tr,
        ProtocolSiteId::default(),
        &masked_auxiliary,
    )
    .map_err(|e| ZkError::Whiteout(Box::new(e)))?;
    let masked_prefix_narg = p_tr.narg_string().to_vec();

    // Replay masked prefix on the verifier side to derive the exact canonical ResidualRelation!
    let mut replay_tr = new_verifier_channel(domain, &masked_prefix_narg);
    let mut replay_pads = WhiteoutBackend::<Pcs>::receive_pad_commitment(
        whiteout_setup,
        pad_layout,
        pad_commitment.clone(),
        &mut replay_tr,
    )?;
    let _ = replay_pads.take(masked_evals.len())?;
    akita_transcript::public_extensions::<WhiteoutField, WhiteoutField, _>(
        &mut replay_tr,
        ProtocolSiteId::default(),
        &masked_evals,
    )
    .map_err(|e| ZkError::Whiteout(Box::new(e)))?;
    let verified_prefix = verifier_for_rows
        .verify_masked_prefix(
            &mut replay_tr,
            &mut replay_pads,
            verify_statement_for_rows,
            masked_openings,
            compressor,
            basis,
        )
        .map_err(|e| ZkError::Whiteout(Box::new(e)))?;
    let replay_aux_slots = replay_pads.take(masked_auxiliary.len())?;
    debug_assert_eq!(replay_aux_slots, aux_slots);
    akita_transcript::public_extensions::<WhiteoutField, WhiteoutField, _>(
        &mut replay_tr,
        ProtocolSiteId::default(),
        &masked_auxiliary,
    )
    .map_err(|e| ZkError::Whiteout(Box::new(e)))?;
    replay_pads.finish()?;
    replay_tr
        .check_eof()
        .map_err(|_| ZkError::TranscriptRejected)?;

    let mut relation = ResidualRelation::new(pad_layout.clone(), 1);
    verified_prefix
        .rows(&masked_auxiliary, replay_aux_slots)
        .append_rows(&mut relation)?;
    let residual_cm =
        WhiteoutResidualCommitment::from_residual_claim(verified_prefix.residual_claim());
    let residual_wit = WhiteoutResidualWitness::from_residual_opening(residual_opening);

    // 5. Run Whiteout Σ-protocol + two-group completion on the SAME live transcript `p_tr`!
    let (whiteout_proof, wo_timings) = WhiteoutBackend::<Pcs>::prove_with_timings(
        whiteout_setup,
        &relation,
        pads,
        &residual_cm,
        &residual_wit,
        &mut p_tr,
        rng,
    )?;
    timings.whiteout = wo_timings;

    Ok((
        StandaloneZkOpeningProof {
            pad_commitment,
            masked_evals,
            masked_prefix_narg,
            masked_auxiliary,
            whiteout_proof,
        },
        timings,
    ))
}

/// Verify a standalone Akita ZK polynomial opening end-to-end:
///
/// Replays `receive_pad_commitment` -> masked claims -> `verify_masked_prefix`
/// -> masked auxiliary -> `check_eof` on the prefix NARG -> lowers the exact
/// [`ResidualRelation`] -> verifies the Whiteout Σ-protocol + two-group clear
/// completion on the same live [`akita_transcript::VerifierChannel`].
#[allow(clippy::too_many_arguments)]
pub fn verify_standalone_zk_opening<Cfg, Pcs>(
    domain: &[u8],
    verifier: &AkitaVerifier<Cfg>,
    statement: GroupBatchStatement<'_, WhiteoutField, WhiteoutField>,
    num_polys: usize,
    pad_layout: &PadLayout,
    whiteout_setup: &WhiteoutSetup<WhiteoutField, Pcs>,
    proof: &StandaloneZkOpeningProof<WhiteoutField, Pcs::Commitment, Pcs::OpeningProof>,
    basis: BasisMode,
) -> Result<(), ZkError>
where
    Cfg: CommitmentConfig<Field = WhiteoutField, ExtField = WhiteoutField>,
    Pcs: CompletionPcsVerifier<WhiteoutField>,
{
    let anchor_setup = whiteout_setup
        .anchor_setup()
        .ok_or(ZkError::InvalidRelation {
            reason: "standalone ZK opening requires an Akita residual anchor setup",
        })?;
    if anchor_setup.expanded().descriptor().setup_seed
        != verifier.setup().expanded().descriptor().setup_seed
    {
        return Err(ZkError::InvalidRelation {
            reason: "Akita ZK tail and masked prefix use different public setup seeds",
        });
    }
    let compressor = anchor_setup.u_a_compression();
    if proof.masked_evals.len() != num_polys {
        return Err(ZkError::InvalidLayout {
            reason: "masked evaluation count differs from num_polys",
        });
    }

    let mut v_tr = new_verifier_channel(domain, &proof.masked_prefix_narg);
    let pad_timer = telemetry::VerifyTimer::start(|t| &mut t.pad_check);
    let mut pads_view = WhiteoutBackend::<Pcs>::receive_pad_commitment(
        whiteout_setup,
        pad_layout,
        proof.pad_commitment.clone(),
        &mut v_tr,
    )?;
    drop(pad_timer);
    let claim_slots = pads_view.take(num_polys)?;
    let masked_openings: MaskedOpeningClaims<WhiteoutField> = proof
        .masked_evals
        .iter()
        .enumerate()
        .map(|(i, &m)| AffineRow::masked(m, PadIndex(claim_slots.start + i)))
        .collect();
    akita_transcript::public_extensions::<WhiteoutField, WhiteoutField, _>(
        &mut v_tr,
        ProtocolSiteId::default(),
        &proof.masked_evals,
    )
    .map_err(|e| ZkError::Whiteout(Box::new(e)))?;

    let prefix_timer = telemetry::VerifyTimer::start(|t| &mut t.masked_prefix);
    let verified_prefix = verifier
        .verify_masked_prefix(
            &mut v_tr,
            &mut pads_view,
            statement,
            masked_openings,
            compressor,
            basis,
        )
        .map_err(|e| ZkError::Whiteout(Box::new(e)))?;
    drop(prefix_timer);

    let aux_slots = pads_view.take(proof.masked_auxiliary.len())?;
    akita_transcript::public_extensions::<WhiteoutField, WhiteoutField, _>(
        &mut v_tr,
        ProtocolSiteId::default(),
        &proof.masked_auxiliary,
    )
    .map_err(|e| ZkError::Whiteout(Box::new(e)))?;
    pads_view.finish()?;

    let mut relation = ResidualRelation::new(pad_layout.clone(), 1);
    verified_prefix
        .rows(&proof.masked_auxiliary, aux_slots)
        .append_rows(&mut relation)?;
    let residual_cm =
        WhiteoutResidualCommitment::from_residual_claim(verified_prefix.residual_claim());

    WhiteoutBackend::<Pcs>::verify_residual_inner(
        whiteout_setup,
        &relation,
        pads_view.layout(),
        pads_view.commitment(),
        &residual_cm,
        &proof.whiteout_proof,
        &mut v_tr,
    )?;

    v_tr.check_eof().map_err(|_| ZkError::TranscriptRejected)
}
