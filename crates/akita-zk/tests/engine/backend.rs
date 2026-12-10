use akita_transcript::{new_prover_channel, new_verifier_channel};
use akita_zk::sigma::{aggregation_rho_pow_bits, compute_aggregation_ell, SIGMA_TRANSCRIPT_DOMAIN};
use akita_zk::PadCommitmentSetup;
use akita_zk::*;
use akita_zk_common::backend::absorb_sigma_statement;
use jolt_field::{One, Zero};
use jolt_transcript::{FieldTranscript, ProverTranscript, Transcript};
use jolt_zk::masking::{AffineRow, PadIndex, PadLayout, ResidualRelation};
use spongefish::Encoding;

#[test]
fn standalone_sigma_transcript_rejects_residual_mutations() {
    type F = AkitaZkField;
    let domain = b"akita-zk-residual-binding";
    let layout = PadLayout::new(1, 0).unwrap();
    let pad_setup = PadCommitmentSetup::<F>::for_layout([0; 32], 128, 3, &layout).unwrap();
    let mut relation = ResidualRelation::new(layout, 1);
    relation
        .affine
        .push(AffineRow::masked(F::one(), PadIndex(0)));

    let pad_payload = [F::one(); COMPRESSED_PAYLOAD_LEN];
    let residual = ResidualCommitment {
        cm_u_res: vec![F::one(); COMPRESSED_PAYLOAD_LEN],
        eval_point_htl: vec![F::zero()],
    };
    let mut bad_cm = residual.clone();
    bad_cm.cm_u_res[0] += F::one();
    let mut bad_point = residual.clone();
    bad_point.eval_point_htl[0] += F::one();

    let ell = compute_aggregation_ell(&relation, 0).unwrap();
    let mut prover = new_prover_channel(domain);
    absorb_sigma_statement(
        &mut prover,
        &pad_setup.seed(),
        16.0,
        &pad_payload,
        Some(&residual),
    );
    prover.append_bytes(SIGMA_TRANSCRIPT_DOMAIN);
    let rho_pow_nonce = prover.public_grind(aggregation_rho_pow_bits(ell)).unwrap();
    let _: Vec<F> = prover.challenge_vector(ell).unwrap();
    let cm_t_fm = vec![F::zero(); COMPRESSED_PAYLOAD_LEN];
    prover.append_values(&cm_t_fm);

    let verify = |residual, message: &SigmaProofMessage<F>| {
        let mut verifier = new_verifier_channel(domain, &[]);
        absorb_sigma_statement(
            &mut verifier,
            &pad_setup.seed(),
            16.0,
            &pad_payload,
            Some(residual),
        );
        verify_sigma_transcript(&relation, &pad_setup, true, message, &mut verifier)
    };

    // Use the accepted nonce of an honest transcript and check both
    // authenticated residual components independently.
    let oracle = prover.verifier_message_oracle();
    let tape_size = <F as jolt_transcript::ChallengeCodec>::challenge_bytes(3).unwrap();
    let mut tape = vec![0; tape_size];
    let found = (0u64..256).any(|n| {
        let mut attempt_nonce = [0; 32];
        attempt_nonce[..8].copy_from_slice(&n.to_le_bytes());
        oracle(&attempt_nonce, &mut tape);
        let Some(raw) = <F as jolt_transcript::ChallengeCodec>::decode_challenges(&tape, 3) else {
            return false;
        };
        if raw[0].encode().as_ref()[0] & 1 != 0 {
            return false;
        }
        let message = SigmaProofMessage {
            rho_pow_nonce,
            cm_t_fm: cm_t_fm.clone(),
            attempt_nonce,
        };
        assert!(verify(&residual, &message).is_ok());
        verify(&bad_cm, &message).is_err() && verify(&bad_point, &message).is_err()
    });
    assert!(
        found,
        "both modified statements must fail sigma verification"
    );
}
