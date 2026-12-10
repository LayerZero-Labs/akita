use super::*;
use akita_challenges::{
    FoldChallengeDrawDomain, FoldChallengeFamily, FoldDraw, PreviewFoldDraw, ProverFoldDraw,
    SparseChallengeConfig, VerifierFoldDraw,
};
use akita_params::{ChallengeFieldOrder, GrindingRun};
use akita_transcript::{
    new_prover_channel, new_verifier_channel, FoldPreview, NonceAtom, ProverTranscript,
};
use jolt_field::Prime128Offset275 as F;

/// The fold proof of work at `level`, priced for `loss` challenges against a
/// `2^128` set.
fn fold_work(level: u32, loss: u64) -> GrindingRun {
    GrindingRun::fold_challenge_work(level, loss, 128).unwrap()
}

fn plan() -> GrindingPlan {
    GrindingPlan::new(
        vec![
            GrindingRun::proof_of_work(
                GrindingSite::EvaluationBatch { level: 0 },
                3,
                ChallengeFieldOrder::from_full_capacity(128).unwrap(),
            )
            .unwrap(),
            GrindingRun::fold_response(0),
            fold_work(0, 2),
            GrindingRun::fold_challenge_group(0, 0, 2).unwrap(),
        ],
        ChallengeFieldOrder::from_full_capacity(128).unwrap(),
    )
    .unwrap()
}

#[test]
fn grinding_roundtrip_uses_inline_canonical_nonces_and_eof() {
    let plan = plan();
    let mut state = new_prover_channel(b"native-grinding");
    let mut prover = ProverGrinding::new(&mut state, &plan);
    let prover_challenge = prover
        .grinded_ext_challenge::<F>(GrindingSite::EvaluationBatch { level: 0 })
        .unwrap();
    let work = prover
        .preview_fold_response(GrindingSite::FoldResponse { level: 0 }, 7)
        .unwrap()
        .take_work()
        .unwrap();
    prover
        .commit_fold_response(GrindingSite::FoldResponse { level: 0 }, work)
        .unwrap();
    prover.record_fold_challenges(0, 0, 2).unwrap();
    prover.finish().unwrap();
    let proof = state.narg_string().to_vec();

    // Two PoW nonces and one response nonce; public context records occupy
    // no argument bytes.
    assert!(proof.len() <= plan.nonce_max_bytes());
    let mut state = new_verifier_channel(b"native-grinding", &proof);
    let mut verifier = VerifierGrinding::new(&mut state, &plan);
    let verifier_challenge = verifier
        .grinded_ext_challenge::<F>(GrindingSite::EvaluationBatch { level: 0 })
        .unwrap();
    assert_eq!(verifier_challenge, prover_challenge);
    assert_eq!(
        verifier
            .read_fold_response(GrindingSite::FoldResponse { level: 0 })
            .unwrap(),
        7
    );
    verifier.record_fold_challenges(0, 0, 2).unwrap();
    verifier.finish().unwrap().check_eof(state).unwrap();
}

#[test]
fn verifier_accepts_a_valid_nonminimal_two_byte_pow_nonce() {
    let order = ChallengeFieldOrder::from_full_capacity(128).unwrap();
    let site = GrindingSite::EvaluationBatch { level: 0 };
    let plan = GrindingPlan::new(
        vec![GrindingRun::proof_of_work(site, 2, order).unwrap()],
        order,
    )
    .unwrap();
    let mut state = new_prover_channel(b"native-long-nonce");
    let oracle = state.verifier_message_oracle();
    let nonce = (128..=u8::MAX as u32)
        .find(|&candidate| {
            let mut check = [0u8; GRINDING_CHECK_BYTES as usize];
            oracle(&NonceAtom::new(candidate).word(), &mut check);
            check[0] & 1 == 0
        })
        .expect("the two-byte half of an 8-bit nonce domain must contain a winner");
    send_nonce(&mut state, nonce);
    let _: [u8; GRINDING_CHECK_BYTES as usize] = state.verifier_message();
    let proof = state.narg_string().to_vec();
    assert_eq!(proof.len(), 2);

    let mut state = new_verifier_channel(b"native-long-nonce", &proof);
    let mut verifier = VerifierGrinding::new(&mut state, &plan);
    verifier.grinded_ext_challenge::<F>(site).unwrap();
    verifier.finish().unwrap().check_eof(state).unwrap();
}

#[test]
fn one_grinding_query_can_protect_multiple_draws() {
    let order = ChallengeFieldOrder::from_full_capacity(128).unwrap();
    let plan = GrindingPlan::new(
        vec![GrindingRun::proof_of_work(
            GrindingSite::ExtensionOpeningPoint { level: 4 },
            2,
            order,
        )
        .unwrap()],
        order,
    )
    .unwrap();
    let mut state = new_prover_channel(b"native-vector-grinding");
    let mut prover = ProverGrinding::new(&mut state, &plan);
    let prover_challenges = prover
        .grinded_ext_challenges::<F>(GrindingSite::ExtensionOpeningPoint { level: 4 }, 3)
        .unwrap();
    prover.finish().unwrap();
    let proof = state.narg_string().to_vec();
    assert!(proof.len() <= plan.nonce_max_bytes());

    let mut state = new_verifier_channel(b"native-vector-grinding", &proof);
    let mut verifier = VerifierGrinding::new(&mut state, &plan);
    let verifier_challenges = verifier
        .grinded_ext_challenges::<F>(GrindingSite::ExtensionOpeningPoint { level: 4 }, 3)
        .unwrap();
    assert_eq!(verifier_challenges, prover_challenges);
    verifier.finish().unwrap().check_eof(state).unwrap();
}

#[test]
fn query_cursor_errors_poison_both_replay_roles() {
    let order = ChallengeFieldOrder::from_full_capacity(128).unwrap();
    let site = GrindingSite::EvaluationBatch { level: 0 };
    let wrong_site = GrindingSite::EvaluationBatch { level: 1 };
    let wrong_kind = GrindingSite::FoldResponse { level: 0 };
    for (runs, requested) in [
        (vec![], site),
        (
            vec![GrindingRun::proof_of_work(site, 1, order).unwrap()],
            wrong_site,
        ),
        (vec![GrindingRun::fold_response(0)], wrong_kind),
    ] {
        let plan = GrindingPlan::new(runs, order).unwrap();
        let mut state = new_prover_channel(b"cursor-query");
        let mut prover = ProverGrinding::new(&mut state, &plan);
        assert!(matches!(
            prover.grind_query(requested),
            Err(AkitaError::InvalidInput(_))
        ));
        assert!(matches!(prover.finish(), Err(AkitaError::InvalidInput(_))));

        let mut state = new_verifier_channel(b"cursor-query", &[]);
        let mut verifier = VerifierGrinding::new(&mut state, &plan);
        assert!(matches!(
            verifier.grind_query(requested),
            Err(AkitaError::InvalidInput(_))
        ));
        assert!(matches!(
            spongefish::Transcript::check(verifier.state_mut(), || true),
            Err(spongefish::VerificationError)
        ));
        assert!(matches!(verifier.finish(), Err(AkitaError::InvalidProof)));
    }
}

#[test]
fn fold_run_cursor_errors_poison_both_replay_roles() {
    let order = ChallengeFieldOrder::from_full_capacity(128).unwrap();
    for runs in [
        vec![],
        vec![GrindingRun::fold_challenge_group(1, 0, 2).unwrap()],
        vec![GrindingRun::fold_challenge_group(0, 1, 2).unwrap()],
        vec![GrindingRun::fold_challenge_group(0, 0, 1).unwrap()],
        vec![GrindingRun::fold_response(0)],
    ] {
        let plan = GrindingPlan::new(runs, order).unwrap();
        let mut state = new_prover_channel(b"cursor-run");
        let mut prover = ProverGrinding::new(&mut state, &plan);
        assert!(matches!(
            prover.record_fold_challenges(0, 0, 2),
            Err(AkitaError::InvalidInput(_))
        ));
        assert!(matches!(prover.finish(), Err(AkitaError::InvalidInput(_))));

        let mut state = new_verifier_channel(b"cursor-run", &[]);
        let mut verifier = VerifierGrinding::new(&mut state, &plan);
        assert!(matches!(
            verifier.record_fold_challenges(0, 0, 2),
            Err(AkitaError::InvalidInput(_))
        ));
        assert!(matches!(
            spongefish::Transcript::check(verifier.state_mut(), || true),
            Err(spongefish::VerificationError)
        ));
        assert!(matches!(verifier.finish(), Err(AkitaError::InvalidProof)));
    }
}

#[test]
fn grinding_sumcheck_rejects_unscheduled_invocation() {
    let plan = plan();
    let mut state = new_verifier_channel(b"sumcheck-invocation", &[]);
    let mut verifier = VerifierGrinding::new(&mut state, &plan);
    let mut channel = GrindingSumcheckVerifier::<F, F, _>::new(
        &mut verifier,
        akita_params::SumcheckProtocol::Stage1,
        0,
        0,
    );
    assert!(matches!(
        channel.round_challenge(1, 0),
        Err(AkitaError::InvalidInput(_))
    ));
}

#[test]
fn grinding_rejects_out_of_range_response_and_incomplete_plan() {
    // A one-challenge fold against a 2^128 set needs no work.
    let plan = GrindingPlan::new(
        vec![GrindingRun::fold_response(0), fold_work(0, 1)],
        ChallengeFieldOrder::from_full_capacity(128).unwrap(),
    )
    .unwrap();
    let mut state = new_prover_channel(b"native-grinding");
    let mut preview_prover = ProverGrinding::new(&mut state, &plan);
    assert!(matches!(
        preview_prover.preview_fold_response(
            GrindingSite::FoldResponse { level: 0 },
            akita_params::FOLD_RESPONSE_ATTEMPTS,
        ),
        Err(AkitaError::InvalidInput(_))
    ));
    assert!(matches!(
        preview_prover.preview_fold_response(GrindingSite::FoldResponse { level: 1 }, 0),
        Err(AkitaError::InvalidInput(_))
    ));
    let mut preview = preview_prover
        .preview_fold_response(GrindingSite::FoldResponse { level: 0 }, 0)
        .unwrap();
    let work = preview.take_work().unwrap();
    assert!(matches!(preview.take_work(), Err(AkitaError::Internal(_))));
    preview_prover
        .commit_fold_response(GrindingSite::FoldResponse { level: 0 }, work)
        .unwrap();
    preview_prover.finish().unwrap();

    // Work committed at a site the plan does not expect is rejected and
    // poisons the replay.
    let mut state = new_prover_channel(b"native-grinding");
    let mut prover = ProverGrinding::new(&mut state, &plan);
    let work = prover
        .preview_fold_response(GrindingSite::FoldResponse { level: 0 }, 0)
        .unwrap()
        .take_work()
        .unwrap();
    assert!(matches!(
        prover.commit_fold_response(GrindingSite::FoldResponse { level: 1 }, work),
        Err(AkitaError::InvalidInput(_))
    ));
    assert!(matches!(prover.finish(), Err(AkitaError::InvalidInput(_))));

    // Work whose response nonce exceeds the scheduled width is rejected and
    // poisons the replay. The preview refuses such a nonce, so the work is
    // built on a bare preview.
    let mut state = new_prover_channel(b"native-grinding");
    let mut prover = ProverGrinding::new(&mut state, &plan);
    let mut preview = FoldPreview::new(
        &new_prover_channel(b"native-grinding"),
        akita_params::FOLD_RESPONSE_ATTEMPTS,
    );
    preview.grind(0).unwrap();
    assert!(matches!(
        prover.commit_fold_response(
            GrindingSite::FoldResponse { level: 0 },
            preview.take_work().unwrap(),
        ),
        Err(AkitaError::InvalidInput(_))
    ));
    assert!(matches!(prover.finish(), Err(AkitaError::InvalidInput(_))));

    for (proof, expected) in [
        (&[0xff, 0x1f][..], Ok(4095)),
        (&[0x80, 0x20][..], Err(AkitaError::InvalidProof)),
    ] {
        let should_accept = expected.is_ok();
        let mut state = new_verifier_channel(b"native-grinding", proof);
        let mut verifier = VerifierGrinding::new(&mut state, &plan);
        assert_eq!(
            verifier.read_fold_response(GrindingSite::FoldResponse { level: 0 }),
            expected
        );
        if should_accept {
            verifier.finish().unwrap().check_eof(state).unwrap();
        } else {
            assert!(verifier.state_mut().prover_message::<u8>().is_err());
            assert!(matches!(verifier.finish(), Err(AkitaError::InvalidProof)));
        }
    }
}

#[test]
fn grinding_preview_requires_the_fold_proof_of_work_next() {
    let order = ChallengeFieldOrder::from_full_capacity(128).unwrap();
    for runs in [
        vec![GrindingRun::fold_response(0)],
        vec![GrindingRun::fold_response(0), fold_work(1, 2)],
        vec![
            GrindingRun::fold_response(0),
            GrindingRun::fold_challenge_group(0, 0, 2).unwrap(),
        ],
    ] {
        let plan = GrindingPlan::new(runs, order).unwrap();
        let mut state = new_prover_channel(b"native-grinding");
        let prover = ProverGrinding::new(&mut state, &plan);
        assert!(matches!(
            prover.preview_fold_response(GrindingSite::FoldResponse { level: 0 }, 0),
            Err(AkitaError::InvalidInput(_))
        ));
    }
}

#[test]
fn pending_eof_rejects_trailing_bytes() {
    let plan = GrindingPlan::new(
        vec![GrindingRun::fold_response(0), fold_work(0, 1)],
        ChallengeFieldOrder::from_full_capacity(128).unwrap(),
    )
    .unwrap();
    let mut state = new_verifier_channel(b"native-grinding", &[0x05, 0x00]);
    let mut verifier = VerifierGrinding::new(&mut state, &plan);
    assert_eq!(
        verifier.read_fold_response(GrindingSite::FoldResponse { level: 0 }),
        Ok(5)
    );
    let pending = verifier.finish().unwrap();
    assert!(matches!(
        pending.check_eof(state),
        Err(AkitaError::InvalidProof)
    ));
}

/// A failed replay rejects the borrowed state itself, so a caller that owns
/// the state cannot accept it afterwards.
#[test]
fn replay_rejection_poisons_the_borrowed_state() {
    let plan = GrindingPlan::new(
        vec![GrindingRun::fold_response(0), fold_work(0, 1)],
        ChallengeFieldOrder::from_full_capacity(128).unwrap(),
    )
    .unwrap();
    let mut state = new_verifier_channel(b"native-grinding", &[0x80, 0x20]);
    let mut verifier = VerifierGrinding::new(&mut state, &plan);
    assert!(verifier
        .read_fold_response(GrindingSite::FoldResponse { level: 0 })
        .is_err());
    assert!(state.prover_message::<u8>().is_err());
    assert!(state.check_eof().is_err());
}

#[test]
fn grinding_preview_rejects_non_fold_response_query_kind() {
    let plan = plan();
    let mut state = new_prover_channel(b"native-grinding");
    let prover = ProverGrinding::new(&mut state, &plan);
    assert!(matches!(
        prover.preview_fold_response(GrindingSite::EvaluationBatch { level: 0 }, 0),
        Err(AkitaError::InvalidInput(_))
    ));
}

#[test]
fn grinding_preview_rejects_exhausted_plan_without_mutating_replay() {
    let plan = GrindingPlan::new(
        vec![],
        ChallengeFieldOrder::from_full_capacity(128).unwrap(),
    )
    .unwrap();
    let mut state = new_prover_channel(b"native-grinding");
    let prover = ProverGrinding::new(&mut state, &plan);
    assert!(matches!(
        prover.preview_fold_response(GrindingSite::FoldResponse { level: 0 }, 0),
        Err(AkitaError::InvalidInput(_))
    ));
    prover.finish().unwrap();
}

/// A replay stopped after level 0 of a two-level plan ends at a cut at level 0,
/// but not at a cut at level 1, not before it consumed level 0, not after it
/// already consumed level 1, and not when poisoned by an earlier error.
#[test]
fn finish_through_requires_exactly_the_levels_up_to_the_cut() {
    let order = ChallengeFieldOrder::from_full_capacity(128).unwrap();
    let batch = |level| {
        GrindingRun::proof_of_work(GrindingSite::EvaluationBatch { level }, 3, order).unwrap()
    };
    let plan = GrindingPlan::new(vec![batch(0), batch(1)], order).unwrap();
    let replay_level_0 = |cut_level| {
        let mut state = new_prover_channel(b"finish-through");
        let mut prover = ProverGrinding::new(&mut state, &plan);
        prover
            .grinded_ext_challenge::<F>(GrindingSite::EvaluationBatch { level: 0 })
            .unwrap();
        prover.finish_through(cut_level)
    };
    assert!(replay_level_0(0).is_ok());
    assert!(matches!(
        replay_level_0(1),
        Err(AkitaError::InvalidInput(_))
    ));

    // Already past level 0: consuming level 1 must be rejected for cut_level = 0
    // and accepted for cut_level = 1.
    let replay_both_levels = |cut_level| {
        let mut state = new_prover_channel(b"finish-through-both");
        let mut prover = ProverGrinding::new(&mut state, &plan);
        prover
            .grinded_ext_challenge::<F>(GrindingSite::EvaluationBatch { level: 0 })
            .unwrap();
        prover
            .grinded_ext_challenge::<F>(GrindingSite::EvaluationBatch { level: 1 })
            .unwrap();
        prover.finish_through(cut_level)
    };
    assert!(matches!(
        replay_both_levels(0),
        Err(AkitaError::InvalidInput(_))
    ));
    assert!(replay_both_levels(1).is_ok());

    // Poisoned prover replay is rejected even when cursor sits at the cut boundary.
    {
        let mut state = new_prover_channel(b"finish-through-poison");
        let mut prover = ProverGrinding::new(&mut state, &plan);
        prover
            .grinded_ext_challenge::<F>(GrindingSite::EvaluationBatch { level: 0 })
            .unwrap();
        prover.poison();
        assert!(matches!(
            prover.finish_through(0),
            Err(AkitaError::InvalidInput(_))
        ));
    }

    let mut state = new_prover_channel(b"finish-through");
    let proof_level_0 = {
        let mut prover = ProverGrinding::new(&mut state, &plan);
        prover
            .grinded_ext_challenge::<F>(GrindingSite::EvaluationBatch { level: 0 })
            .unwrap();
        prover.finish_through(0).unwrap();
        state.narg_string().to_vec()
    };
    let mut state = new_verifier_channel(b"finish-through", &proof_level_0);
    assert!(matches!(
        VerifierGrinding::new(&mut state, &plan).finish_through(0),
        Err(AkitaError::InvalidProof)
    ));
    assert!(state.check_eof().is_err());

    let mut state = new_verifier_channel(b"finish-through", &proof_level_0);
    let mut verifier = VerifierGrinding::new(&mut state, &plan);
    verifier
        .grinded_ext_challenge::<F>(GrindingSite::EvaluationBatch { level: 0 })
        .unwrap();
    verifier.finish_through(0).unwrap();

    // Verifier already past cut_level = 0 must reject and poison the channel.
    let mut state = new_prover_channel(b"finish-through-full");
    let proof_full = {
        let mut prover = ProverGrinding::new(&mut state, &plan);
        prover
            .grinded_ext_challenge::<F>(GrindingSite::EvaluationBatch { level: 0 })
            .unwrap();
        prover
            .grinded_ext_challenge::<F>(GrindingSite::EvaluationBatch { level: 1 })
            .unwrap();
        prover.finish_through(1).unwrap();
        state.narg_string().to_vec()
    };
    let mut state = new_verifier_channel(b"finish-through-full", &proof_full);
    let mut verifier = VerifierGrinding::new(&mut state, &plan);
    verifier
        .grinded_ext_challenge::<F>(GrindingSite::EvaluationBatch { level: 0 })
        .unwrap();
    verifier
        .grinded_ext_challenge::<F>(GrindingSite::EvaluationBatch { level: 1 })
        .unwrap();
    assert!(matches!(
        verifier.finish_through(0),
        Err(AkitaError::InvalidProof)
    ));
    assert!(state.check_eof().is_err());

    // Poisoned verifier replay at the cut boundary must reject and stay poisoned.
    let mut state = new_verifier_channel(b"finish-through", &proof_level_0);
    let mut verifier = VerifierGrinding::new(&mut state, &plan);
    verifier
        .grinded_ext_challenge::<F>(GrindingSite::EvaluationBatch { level: 0 })
        .unwrap();
    verifier.poison();
    assert!(matches!(
        verifier.finish_through(0),
        Err(AkitaError::InvalidProof)
    ));
    assert!(state.check_eof().is_err());

    // A channel rejected directly via `state_mut()` (without calling `poison`)
    // must also be rejected by `finish_through`.
    let mut state = new_verifier_channel(b"finish-through", &proof_level_0);
    let mut verifier = VerifierGrinding::new(&mut state, &plan);
    verifier
        .grinded_ext_challenge::<F>(GrindingSite::EvaluationBatch { level: 0 })
        .unwrap();
    let _ = reject(verifier.state_mut());
    assert!(matches!(
        verifier.finish_through(0),
        Err(AkitaError::InvalidProof)
    ));
    assert!(state.check_eof().is_err());
}

#[test]
fn grinding_finish_rejects_unconsumed_plan() {
    let plan = plan();
    let mut state = new_prover_channel(b"native-grinding");
    let prover = ProverGrinding::new(&mut state, &plan);
    assert!(matches!(prover.finish(), Err(AkitaError::InvalidInput(_))));
}

#[test]
fn grinding_rejects_fold_challenge_coordinate_count_overflow() {
    let plan = plan();
    let mut state = new_prover_channel(b"native-grinding");
    let mut prover = ProverGrinding::new(&mut state, &plan);
    assert!(matches!(
        prover.record_fold_challenges(0, 0, usize::MAX),
        Err(AkitaError::InvalidInput(_))
    ));
    assert!(matches!(prover.finish(), Err(AkitaError::InvalidInput(_))));
}

#[test]
fn grinding_sumcheck_prover_rejects_nonzero_invocation() {
    let plan = plan();
    let mut state = new_prover_channel(b"native-grinding");
    let mut prover = ProverGrinding::new(&mut state, &plan);
    let mut channel = GrindingSumcheckProver::<F, F>::new(
        &mut prover,
        akita_params::SumcheckProtocol::Stage1,
        0,
        0,
    );
    assert!(matches!(
        channel.round_challenge(1, 0),
        Err(AkitaError::InvalidInput(_))
    ));
}

#[test]
fn replay_poison_survives_post_advance_allocation_failure() {
    let order = ChallengeFieldOrder::from_full_capacity(128).unwrap();
    let site = GrindingSite::ExtensionOpeningPoint { level: 9 };
    let plan = GrindingPlan::new(
        vec![GrindingRun::proof_of_work(site, 1, order).unwrap()],
        order,
    )
    .unwrap();

    let mut state = new_prover_channel(b"native-poison");
    let mut prover = ProverGrinding::new(&mut state, &plan);
    assert!(matches!(
        prover.grinded_ext_challenges::<F>(site, usize::MAX),
        Err(AkitaError::InvalidSetup(_))
    ));
    assert!(matches!(prover.finish(), Err(AkitaError::InvalidInput(_))));

    let mut state = new_verifier_channel(b"native-poison", &[]);
    let mut verifier = VerifierGrinding::new(&mut state, &plan);
    assert_eq!(
        verifier.grinded_ext_challenges::<F>(site, usize::MAX),
        Err(AkitaError::InvalidProof)
    );
    assert!(matches!(verifier.finish(), Err(AkitaError::InvalidProof)));
}

#[test]
fn nonce_width_membership_is_total() {
    assert!(value_fits(0, 0));
    assert!(!value_fits(1, 0));
    assert!(value_fits((1 << 31) - 1, 31));
    assert!(!value_fits(1 << 31, 31));
    assert!(value_fits(u32::MAX, 32));
    assert!(!value_fits(0, 33));
    assert!(!value_fits(u32::MAX, u8::MAX));
}

#[test]
fn fold_candidate_replays_all_groups_as_one_transaction() {
    let plan = GrindingPlan::new(
        vec![
            GrindingRun::fold_response(3),
            fold_work(3, 4),
            GrindingRun::fold_challenge_group(3, 0, 2).unwrap(),
            GrindingRun::fold_challenge_group(3, 1, 2).unwrap(),
        ],
        ChallengeFieldOrder::from_full_capacity(128).unwrap(),
    )
    .unwrap();
    assert_eq!(plan.runs()[1].grind_bits(), 2);
    let config = SparseChallengeConfig::production_for_ring_dim(64).unwrap();
    let family =
        FoldChallengeFamily::new(FoldChallengeDrawDomain::EvaluationTrace, 64, config, None)
            .unwrap();
    // Group 0 has two blocks and one claim; group 1 one block and two claims.
    let draw = |draw: &mut dyn FnMut(usize, usize, usize) -> akita_challenges::Challenges| {
        (draw(0, 2, 1), draw(1, 1, 2))
    };
    let site = GrindingSite::FoldResponse { level: 3 };
    let nonce = 7;
    let mut state = new_prover_channel(b"native-fold-transaction");
    let mut prover = ProverGrinding::new(&mut state, &plan);
    let (work, preview) = {
        let mut preview_state = prover.preview_fold_response(site, nonce).unwrap();
        let work = preview_state.take_work().unwrap();
        let preview = draw(&mut |_, blocks, claims| {
            PreviewFoldDraw::new(&mut preview_state)
                .draw_fold_challenges(&family, blocks, claims)
                .unwrap()
                .unwrap()
        });
        (work, preview)
    };
    prover.commit_fold_response(site, work).unwrap();
    let live = draw(&mut |group, blocks, claims| {
        let challenges = ProverFoldDraw::new(prover.state_mut(), 3, group as u32)
            .draw_fold_challenges(&family, blocks, claims)
            .unwrap()
            .unwrap();
        prover.record_fold_challenges(3, group as u32, 2).unwrap();
        challenges
    });
    assert_eq!(preview, live);
    prover.finish().unwrap();
    let proof = state.narg_string().to_vec();
    assert!(proof.len() <= plan.nonce_max_bytes());

    let mut state = new_verifier_channel(b"native-fold-transaction", &proof);
    let mut verifier = VerifierGrinding::new(&mut state, &plan);
    assert_eq!(verifier.read_fold_response(site).unwrap(), nonce);
    let verified = draw(&mut |group, blocks, claims| {
        let challenges = VerifierFoldDraw::new(verifier.state_mut(), 3, group as u32)
            .draw_fold_challenges(&family, blocks, claims)
            .unwrap()
            .unwrap();
        verifier.record_fold_challenges(3, group as u32, 2).unwrap();
        challenges
    });
    assert_eq!(verified, live);
    verifier.finish().unwrap().check_eof(state).unwrap();
}

/// A public check rejects in the verifier's replay and is skipped by the
/// counting replay, which runs over arbitrary bytes and gives no verdict.
#[test]
fn public_checks_reject_unless_counting() {
    let plan = plan();
    let mut state = new_verifier_channel(b"public-check", &[]);
    let mut verifier = VerifierGrinding::new(&mut state, &plan);
    assert_eq!(verifier.check_public(true), Ok(()));
    assert_eq!(verifier.check_public(false), Err(AkitaError::InvalidProof));

    let mut state = new_verifier_channel(b"public-check", &[]);
    let mut counting = CountingGrinding::new(&mut state, &plan);
    assert_eq!(counting.check_public(false), Ok(()));
}

/// A dense multilinear table summed by a degree-1 sumcheck, binding its top
/// variable first.
struct DenseSum(Vec<F>);

impl DenseSum {
    fn bind(&mut self, challenge: F) {
        let half = self.0.len() / 2;
        let (low, high) = self.0.split_at(half);
        self.0 = low
            .iter()
            .zip(high)
            .map(|(&low, &high)| low + challenge * (high - low))
            .collect();
    }
}

impl akita_sumcheck::SumcheckInstanceProver<F> for DenseSum {
    fn num_rounds(&self) -> usize {
        self.0.len().trailing_zeros() as usize
    }

    fn degree_bound(&self) -> usize {
        1
    }

    fn input_claim(&self) -> F {
        self.0.iter().copied().sum()
    }

    fn compute_round_univariate(
        &mut self,
        _round: usize,
        _previous_claim: F,
    ) -> jolt_poly::UnivariatePoly<F> {
        let half = self.0.len() / 2;
        let low: F = self.0[..half].iter().copied().sum();
        let high: F = self.0[half..].iter().copied().sum();
        jolt_poly::UnivariatePoly::new(vec![low, high - low])
    }

    fn ingest_challenge(&mut self, _round: usize, challenge: F) {
        self.bind(challenge);
    }
}

/// Over the clear transcript, a sumcheck proved through
/// [`GrindingSumcheckProver::new_public`] sends exactly the bytes it sends
/// through [`GrindingSumcheckProver::new`], so moving Stage 3 onto public
/// rounds leaves clear proofs unchanged.
#[test]
fn public_rounds_send_the_clear_bytes() {
    const ROUNDS: u32 = 3;
    let protocol = akita_params::SumcheckProtocol::Stage3;
    let order = ChallengeFieldOrder::from_full_capacity(128).unwrap();
    let plan = GrindingPlan::new(
        (0..ROUNDS)
            .map(|round| {
                GrindingRun::proof_of_work(
                    GrindingSite::SumcheckRound {
                        protocol,
                        level: 0,
                        stage: 0,
                        round,
                    },
                    2,
                    order,
                )
                .unwrap()
            })
            .collect(),
        order,
    )
    .unwrap();
    use jolt_field::Ring;
    let table: Vec<F> = (0..1u64 << ROUNDS)
        .map(|value| F::from_u64(3 * value + 1))
        .collect();
    let shape = akita_sumcheck::SumcheckShape::new(ROUNDS as usize, 1).unwrap();
    let prove = |public: bool| {
        let mut transcript = new_prover_channel(b"public-rounds");
        let mut grinding = ProverGrinding::new(&mut transcript, &plan);
        let mut member = DenseSum(table.clone());
        let mut channel = if public {
            GrindingSumcheckProver::<F, F>::new_public(&mut grinding, protocol, 0, 0)
        } else {
            GrindingSumcheckProver::<F, F>::new(&mut grinding, protocol, 0, 0)
        };
        let (challenges, _) = akita_sumcheck::prove_sumcheck::<F, F, _, _>(
            &mut akita_sumcheck::InfallibleSumcheck(&mut member),
            &mut channel,
            shape,
            0,
        )
        .unwrap();
        grinding.finish().unwrap();
        (transcript.narg_string().to_vec(), challenges)
    };
    let (clear, clear_challenges) = prove(false);
    let (public, public_challenges) = prove(true);
    assert!(!clear.is_empty());
    assert_eq!(public, clear);
    assert_eq!(public_challenges, clear_challenges);
}
