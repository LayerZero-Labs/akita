use super::*;
use crate::backend::SourceMetadata;
use akita_config::{proof_optimized::fp128, test_support::workspace_schedule_catalog};
use akita_params::{ChunkedWitnessCfg, ScheduleLookupKey};
use akita_transcript::{new_prover_channel, send_byte_group, ProtocolSiteId};
use akita_types::opening_claims::wiped_evaluations;
use akita_types::setup_claims::{SetupBatchStatement, SetupClaim, SetupPolynomialId, SetupQuery};
use akita_types::{
    AkitaExpandedSetup, CommittedGroup, OpeningClaims, PolynomialGroupClaims, RingVec,
};
use jolt_field::Zero;

type Cfg = fp128::Dense;
type F = fp128::Field;
const NUM_VARS: usize = 14;

struct TestCommitmentHandle;

impl CommitmentHandleMetadata for TestCommitmentHandle {
    fn metadata(&self) -> SourceMetadata {
        SourceMetadata::try_new(1, NUM_VARS).unwrap()
    }

    fn producer_contract(&self) -> akita_params::sis::CommittedSourceContract {
        Cfg::committed_source_contract().unwrap()
    }
}

#[test]
fn masked_opening_rejects_setup_claims_before_the_proof_writes_bytes() {
    let catalog =
        workspace_schedule_catalog::<Cfg>(ChunkedWitnessCfg::default_non_chunked()).unwrap();
    let row = catalog
        .resolve_key(&ScheduleLookupKey::single(
            PolynomialGroupLayout::singleton(NUM_VARS),
        ))
        .unwrap();
    let profile = row.profiles().final_group;
    let commitment_len = profile
        .outer_compression_plan()
        .unwrap()
        .terminal_coefficients();
    let committed = CommittedGroup::new(
        profile,
        Commitment::new(RingVec::from_coeffs(vec![F::zero(); commitment_len])),
    )
    .unwrap();
    let descriptor = AkitaSetupDescriptor {
        max_num_vars: NUM_VARS,
        max_num_batched_polys: 1,
        num_field_elements: 2,
        setup_seed: [0; 32].into(),
    };
    let matrix = akita_types::derive_public_matrix_prefix(2, &descriptor.setup_seed);
    let setup = AkitaExpandedSetup::from_trusted_seed_derived_parts_unchecked(descriptor, matrix);
    let polynomial = SetupPolynomialId::new::<F, F>(&setup, 2).unwrap();
    let query = SetupQuery::evaluation(vec![F::zero()]).unwrap();
    let claim = SetupClaim::new(polynomial.clone(), query, F::zero()).unwrap();
    let nonempty = SetupBatchStatement::new(polynomial.clone(), 2, vec![claim]).unwrap();
    let empty = SetupBatchStatement::new(polynomial, 2, vec![]).unwrap();

    let make_opening = || {
        let claims = OpeningClaims::from_groups(vec![PolynomialGroupClaims::new(
            vec![F::zero(); NUM_VARS],
            vec![F::zero()],
            committed.clone(),
        )
        .unwrap()])
        .unwrap();
        SelectedProverOpeningData::from_committed_claims::<Cfg>(
            claims,
            vec![TestCommitmentHandle],
            &catalog,
        )
        .unwrap()
    };

    // Clear selection alone needs no wipe. Entering the masked prover must
    // still protect these evaluations, including on setup rejection.
    let before = wiped_evaluations();
    drop(make_opening());
    assert_eq!(wiped_evaluations(), before);
    for batch in [&nonempty, &empty] {
        let before = wiped_evaluations();
        let opening = make_opening()
            .with_setup_batch::<Cfg>(1, batch, &catalog)
            .unwrap();
        let mut state = new_prover_channel(b"masked opening setup batch rejection");
        let result = with_masked_opening(opening, |_, _, _| {
            send_byte_group(&mut state, ProtocolSiteId::default(), b"proof message")
        });
        assert_eq!(wiped_evaluations() - before, 1);
        if batch.claims().is_empty() {
            result.unwrap();
            assert!(!state.narg_string().is_empty());
        } else {
            assert!(matches!(result, Err(AkitaError::InvalidInput(_))));
            assert!(state.narg_string().is_empty());
        }
    }
}
