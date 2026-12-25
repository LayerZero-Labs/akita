//! End-to-end openings of a root whose one group commits modulo a small prime.
//!
//! The group sits on the admitted cell of input width 1,024: ring dimension
//! 512, prime 8,404,993, rank 4. No shipped preset reaches that cell, so the
//! tests declare their own config over the 64-bit field: balanced signed
//! digits of three bits, which the signed-block commitment kernel accepts,
//! and an inner ring domain that holds 512.
//!
//! The schedule row is stored beside this file as the artifact bytes of a
//! one-row catalog. Loading it runs the row audit again. The ignored test
//! `stored_row_is_the_planned_row` plans the row with the public planner
//! entries and compares the bytes, so the stored row cannot drift from them.
#![cfg(not(feature = "dev-protocol"))]

use akita_config::proof_optimized::fp64;
use akita_config::{policy_of, CommitmentConfig};
use akita_cpu_backend::custom_source::SignedBlockPoly;
use akita_cpu_backend::{AkitaProverSetup, CommitOutput, CpuBackend, GroupContext};
use akita_params::sis::SmallCommitPrime;
use akita_params::{
    lagrange_weights, small_modulus_outer_depth, BasisMode, ChunkedWitnessCfg,
    CommitmentSliceGeometry, CommittedGroupBatchProfile, CommittedGroupParams, FoldSchedule,
    GadgetDigits, GroupCommitPhaseParams, InnerCommitMatrixParams, OpeningScheduleSelection,
    OuterCommitMatrixParams, PolynomialGroupLayout, ScheduleLookupKey, SetupContributionMode,
};
use akita_pcs::{AkitaCommitmentScheme, AkitaError};
use akita_prover::SelectedProverOpeningData;
use akita_schedules::ValidatedScheduleCatalog;
use akita_types::{
    AkitaSetupSeed, CommittedGroup, GroupBatchStatement, OpeningClaims, PolynomialGroupClaims,
    SmallModulusMatrix,
};
use akita_verifier::{AkitaVerifier, SetupPolicy};
use jolt_field::{ExtField, One, Ring};
use std::sync::Arc;

type F = fp64::Field;
type E = fp64::ExtensionField;

/// Variables of the opened polynomial. At this size the planner's root for
/// [`SmallRootCfg`] has inner ring dimension 512 and input width 1,024.
const NUM_VARS: usize = 26;
/// The first `2^LIVE_LOG` coefficients are nonzero digits; the rest are zero.
const LIVE_LOG: usize = 22;
const PRIME: u32 = 8_404_993;
const RANK: usize = 4;
const SESSION: &[u8] = b"small-modulus-root";
const STORED_ROW: &[u8] = include_bytes!("small_modulus_root/schedule_row.json");

/// Balanced signed digits of three bits over the 64-bit field, with an inner
/// ring domain that holds 512.
#[derive(Clone, Copy, Debug, Default)]
struct SmallRootCfg;

impl CommitmentConfig for SmallRootCfg {
    type Field = F;
    type ExtField = E;

    const RING_DIMENSION_SCHEDULE: akita_schedules::RingDimensionSchedule =
        akita_schedules::RingDimensionSchedule {
            potential_a_dimensions: &[64, 128, 512],
            ..<fp64::Dense as CommitmentConfig>::RING_DIMENSION_SCHEDULE
        };

    fn decomposition() -> akita_params::DecompositionParams {
        akita_params::DecompositionParams {
            log_basis: 3,
            log_commit_bound: 3,
            log_open_bound: Some(64),
        }
    }

    fn ring_challenge_config(
        d: usize,
    ) -> Result<akita_challenges::FoldChallengeDistribution, AkitaError> {
        fp64::Dense::ring_challenge_config(d)
    }

    fn sis_modulus_profile() -> akita_params::SisModulusProfileId {
        fp64::Dense::sis_modulus_profile()
    }

    fn opening_basis_range() -> (u32, u32) {
        fp64::Dense::opening_basis_range()
    }

    fn inner_basis_range() -> (u32, u32) {
        fp64::Dense::inner_basis_range()
    }

    fn committed_source_class() -> akita_params::sis::CommittedSourceClass {
        akita_params::sis::CommittedSourceClass::BalancedSignedDigit
    }

    fn schedule_family_name() -> &'static str {
        "test_fp64_small_modulus_root"
    }
}

fn lookup_key() -> ScheduleLookupKey {
    ScheduleLookupKey::single(PolynomialGroupLayout::singleton(NUM_VARS))
}

/// The root of `field_root` with its own group's inner matrix taken modulo
/// the small prime at rank [`RANK`]: the outer depth becomes the depth of the
/// prime at the outer basis and the outer matrix is derived again for the new
/// rank and depth. These are the steps of the planner's own rebuild of a
/// constrained root, so the planner finds this root among its candidates.
fn small_modulus_root(field_root: &CommittedGroupParams) -> CommittedGroupParams {
    let prime = SmallCommitPrime::try_new(PRIME).expect("prime");
    let mut root = field_root.clone();
    let mut own = *root.own_group();
    let field = own.profile.inner.matrix;
    let key = field.sis_table_key().expect("infinity-norm route");
    let inner =
        InnerCommitMatrixParams::try_new_small_modulus(key, field.input_width(), prime, RANK)
            .expect("admitted cell");
    let log_basis_outer = own.profile.outer.digits.log_basis;
    let depth = small_modulus_outer_depth(prime, log_basis_outer);
    let slices = CommitmentSliceGeometry::try_new(
        own.profile.outer_slice_count,
        own.profile.blocks.live_blocks,
        own.profile.group.num_polynomials(),
        RANK,
        depth,
        inner.ring_dimension(),
        own.profile.outer.matrix.ring_dimension(),
    )
    .expect("slice geometry");
    own.profile.outer.matrix = OuterCommitMatrixParams::try_new_with_min_rank(
        own.profile.outer.matrix.sis_table_key().unwrap(),
        slices.physical_input_width(),
    )
    .expect("outer matrix");
    own.profile.outer.digits = GadgetDigits::new(log_basis_outer, depth);
    own.profile.inner.matrix = inner;
    *root.own_group_mut() = own;
    root
}

/// Plan the row with the public planner entries: the unconstrained search
/// gives the root over the field, and the search constrained to that root
/// rebuilt around the small prime gives the row and its tail.
fn planned_schedule() -> FoldSchedule {
    let policy = policy_of::<SmallRootCfg>(ChunkedWitnessCfg::default_non_chunked());
    let contract = SmallRootCfg::committed_source_contract().expect("source contract");
    let field = akita_planner::find_schedule(
        &lookup_key(),
        contract,
        &[],
        &policy,
        SmallRootCfg::ring_challenge_config,
    )
    .expect("schedule over the field")
    .schedule;
    akita_planner::find_schedule_with_root_setup_mode(
        &lookup_key(),
        contract,
        &[],
        &policy,
        SmallRootCfg::ring_challenge_config,
        SetupContributionMode::Direct,
        Some(&small_modulus_root(&field.root.params)),
    )
    .expect("schedule with the small-modulus root")
    .schedule
}

/// Artifact bytes of the catalog whose one row is `schedule`. Building the
/// catalog audits the row.
fn catalog_bytes(schedule: FoldSchedule) -> Vec<u8> {
    let key = lookup_key();
    let profiles = CommittedGroupBatchProfile {
        final_group: GroupCommitPhaseParams::try_from_params(
            key.final_group,
            &schedule.root.params,
        )
        .expect("root profile"),
        precommitteds: Vec::new(),
    };
    ValidatedScheduleCatalog::try_new(
        SmallRootCfg::schedule_family_name(),
        [(profiles, schedule)],
        &policy_of::<SmallRootCfg>(ChunkedWitnessCfg::default_non_chunked()),
        SmallRootCfg::ring_challenge_config,
    )
    .expect("the catalog admits the row")
    .to_artifact_bytes()
    .expect("artifact bytes")
}

fn digit(state: &mut u64) -> i8 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    ((*state >> 33) % 8) as i8 - 4
}

fn lift(value: i8) -> E {
    let magnitude = E::lift_base(F::from_u64(u64::from(value.unsigned_abs())));
    if value < 0 {
        -magnitude
    } else {
        magnitude
    }
}

/// One proof with the commitment and the schedule selection it opens.
struct Opening {
    commitment: CommittedGroup<F>,
    selection: OpeningScheduleSelection,
    proof: Vec<u8>,
}

/// The stored row with its setups, one polynomial, a point and the value of
/// the polynomial there.
struct Fixture {
    scheme: AkitaCommitmentScheme<SmallRootCfg>,
    setup: AkitaProverSetup<F>,
    backend: CpuBackend<F, E>,
    verifier: AkitaVerifier<SmallRootCfg>,
    values: Vec<i8>,
    point: Vec<E>,
    value: E,
}

impl Fixture {
    fn new() -> Self {
        let scheme = AkitaCommitmentScheme::<SmallRootCfg>::from_schedule_artifact(
            STORED_ROW,
            ChunkedWitnessCfg::default_non_chunked(),
        )
        .expect("the stored row passes the audit");
        let key = lookup_key();
        let root = &scheme
            .schedules()
            .catalog()
            .resolve_key(&key)
            .expect("stored row")
            .schedule()
            .clone();
        let own = root.root.params.own_group();
        let matrix = own.inner_commit_matrix_params();
        assert_eq!(
            matrix
                .commit_modulus()
                .small_prime()
                .map(SmallCommitPrime::modulus),
            Some(PRIME)
        );
        assert_eq!(matrix.ring_dimension(), 512);
        assert_eq!(matrix.input_width(), 1_024);
        assert_eq!(matrix.output_rank(), RANK);
        let keys = AkitaCommitmentScheme::<SmallRootCfg>::root_small_modulus_matrix_keys(
            root,
            &key.opening_layout().expect("opening layout"),
        )
        .expect("matrix keys");
        assert_eq!(keys.len(), 1);

        let mut setup = scheme.setup_prover(NUM_VARS, 1).expect("prover setup");
        scheme
            .attach_small_modulus_matrices(&mut setup, &keys)
            .expect("prover matrices");
        let backend = CpuBackend::<F, E>::new(setup.expanded.clone()).expect("backend");
        let verifier_setup = scheme
            .setup_verifier_small_modulus_matrices(
                scheme.setup_verifier(&setup).expect("verifier setup"),
                &keys,
            )
            .expect("verifier matrices");
        let verifier = scheme.verifier(verifier_setup).expect("verifier");

        let mut state = 0x5eed_u64;
        let values: Vec<i8> = (0..1usize << LIVE_LOG).map(|_| digit(&mut state)).collect();
        let point: Vec<E> = (0..NUM_VARS)
            .map(|index| E::from_u64((index as u64).wrapping_mul(3).wrapping_add(2)))
            .collect();
        // The value is computed here from the coefficients, not by a prover
        // kernel: coefficient `i` has the Lagrange weight of the low
        // `LIVE_LOG` variables at `i` times the weight of zero in every
        // higher variable.
        let low = lagrange_weights::<E>(&point[..LIVE_LOG]).expect("weights");
        let high = point[LIVE_LOG..]
            .iter()
            .fold(E::one(), |product, x| product * (E::one() - *x));
        let value = values
            .iter()
            .zip(&low)
            .fold(E::from_u64(0), |sum, (digit, weight)| {
                sum + *weight * lift(*digit)
            })
            * high;
        Self {
            scheme,
            setup,
            backend,
            verifier,
            values,
            point,
            value,
        }
    }

    fn commit(&self) -> Result<CommitOutput<F, E>, AkitaError> {
        let poly = SignedBlockPoly::i8(self.values.clone(), NUM_VARS)?;
        self.backend.commit(
            self.scheme.schedules(),
            &self.backend.import_source(vec![poly])?,
            GroupContext::scheduler_without_precommitted_groups(),
        )
    }

    fn prove(&self, committed: CommitOutput<F, E>) -> Result<Opening, AkitaError> {
        let commitment = committed.committed_group;
        let claims = OpeningClaims::from_groups(vec![PolynomialGroupClaims::new(
            self.point.clone(),
            vec![self.value],
            commitment.clone(),
        )?])?;
        let opening = SelectedProverOpeningData::from_committed_claims::<SmallRootCfg>(
            claims,
            vec![committed.private_handle],
            self.scheme.schedules(),
        )?;
        let selection = opening.selection();
        let proof = self.scheme.batched_prove(
            &self.setup,
            opening,
            &self.backend,
            SESSION,
            BasisMode::Lagrange,
        )?;
        Ok(Opening {
            commitment,
            selection,
            proof,
        })
    }

    fn verify(&self, opening: &Opening) -> Result<(), AkitaError> {
        let claims = OpeningClaims::from_groups(vec![PolynomialGroupClaims::new(
            self.point.clone(),
            vec![self.value],
            &opening.commitment,
        )?])?;
        self.verifier.batched_verify(
            &opening.proof,
            SESSION,
            GroupBatchStatement::new(opening.selection, claims)?,
            BasisMode::Lagrange,
            SetupPolicy::Check(None),
        )
    }
}

fn on_large_stack(test: impl FnOnce() + Send + 'static) {
    std::thread::Builder::new()
        .stack_size(256 * 1024 * 1024)
        .spawn(test)
        .expect("test thread")
        .join()
        .expect("test thread panicked");
}

#[test]
#[ignore = "proves an opening at 26 variables; run by name with --ignored --release"]
fn small_modulus_root_group_proves_and_verifies() {
    on_large_stack(|| {
        let fixture = Fixture::new();
        let opening = fixture
            .prove(fixture.commit().expect("commitment"))
            .expect("proof");
        fixture.verify(&opening).expect("the verifier accepts");
    });
}

/// Plans the row again and compares it with the stored one.
#[test]
#[ignore = "plans the row: two planner searches at 26 variables; run with --ignored --release"]
fn stored_row_is_the_planned_row() {
    on_large_stack(|| {
        let bytes = catalog_bytes(planned_schedule());
        assert!(
            bytes == STORED_ROW,
            "the planned row differs from the stored row"
        );
    });
}

/// A matrix of the key of the fixture's group derived from another seed: the
/// prime, ring dimension, rows and columns of the setup's own matrix, and
/// other entries.
fn foreign_matrix(fixture: &Fixture) -> SmallModulusMatrix<F> {
    let own = &fixture.setup.expanded.small_modulus_matrices[0];
    let foreign =
        SmallModulusMatrix::<F>::derive(&AkitaSetupSeed::shake256_paged_v1([0x5a; 32]), own.key())
            .expect("foreign matrix");
    assert_eq!(foreign.key(), own.key());
    assert!(foreign.centered() != own.centered());
    foreign
}

/// A matrix of the group's key derived from another seed and placed in the
/// prover's setup is passed over: the setup answers that it holds no matrix
/// of the key, and the prover refuses to commit.
#[test]
#[ignore = "builds a setup at 26 variables; run by name with --ignored --release"]
fn foreign_small_modulus_matrix_in_the_prover_setup_is_inert() {
    on_large_stack(|| {
        let mut fixture = Fixture::new();
        let foreign = foreign_matrix(&fixture);
        let key = foreign.key();
        assert!(fixture.setup.expanded.small_modulus_matrix(&key).is_some());
        Arc::make_mut(&mut fixture.setup.expanded).small_modulus_matrices = vec![Arc::new(foreign)];
        assert!(fixture.setup.expanded.small_modulus_matrix(&key).is_none());
        fixture.backend = CpuBackend::<F, E>::new(fixture.setup.expanded.clone()).expect("backend");
        let error = fixture.commit().map(|_| ()).expect_err("no commitment");
        assert!(matches!(error, AkitaError::InvalidSetup(_)), "{error:?}");
    });
}

#[cfg(feature = "false-claim-test-seam")]
mod false_claims {
    use super::*;
    use akita_params::InnerCommitModulus;
    use akita_pcs::false_claim_test_seam::{
        with_false_quotient_digit, with_false_quotient_digit_past_prover_check,
        with_foreign_commit_matrix, with_foreign_commit_matrix_past_prover_check,
        with_other_commit_matrix, with_other_commit_matrix_past_prover_check, QuotientDigitFault,
    };

    const WITHIN_RANGE: QuotientDigitFault = QuotientDigitFault::WithinRange {
        row: 0,
        digit: 0,
        coefficient: 0,
    };

    /// The error of the prover's own comparison of the relation sum-check's
    /// final claim with its folded oracle.
    fn is_final_claim_refusal(error: &AkitaError) -> bool {
        matches!(error, AkitaError::InvalidInput(message) if message.contains("final claim"))
    }

    fn honest_opening(fixture: &Fixture) -> Opening {
        let opening = fixture
            .prove(fixture.commit().expect("commitment"))
            .expect("honest proof");
        fixture.verify(&opening).expect("the honest proof verifies");
        opening
    }

    fn assert_within_range(taken: Option<[i8; 2]>) {
        let [honest_digit, written] = taken.expect("the witness took the fault");
        assert_eq!((i16::from(honest_digit) - i16::from(written)).abs(), 1);
        assert!((-4..4).contains(&written));
    }

    /// One quotient digit of the group moved by one inside its balanced
    /// range: every digit is still in range and the lifted inner row is
    /// false. With its own comparison of the final claim left on, the prover
    /// refuses and yields no proof.
    #[test]
    #[ignore = "proves an opening at 26 variables; run by name with --ignored --release"]
    fn false_quotient_digit_within_range_is_refused_by_the_prover() {
        on_large_stack(|| {
            let fixture = Fixture::new();
            let committed = fixture.commit().expect("commitment");
            let (opening, taken) =
                with_false_quotient_digit(WITHIN_RANGE, || fixture.prove(committed));
            assert_within_range(taken);
            let error = opening.map(|opening| opening.proof).expect_err("no proof");
            assert!(is_final_claim_refusal(&error), "{error:?}");
        });
    }

    /// The same false digit with the prover's own comparison passed: the
    /// prover yields a proof and the verifier, which accepts the proof made
    /// without the fault, refuses it.
    #[test]
    #[ignore = "proves an opening at 26 variables; run by name with --ignored --release"]
    fn false_quotient_digit_within_range_is_refused_by_the_verifier() {
        on_large_stack(|| {
            let fixture = Fixture::new();
            let honest = honest_opening(&fixture);
            let committed = fixture.commit().expect("commitment");
            let (opening, taken) =
                with_false_quotient_digit_past_prover_check(WITHIN_RANGE, || {
                    fixture.prove(committed)
                });
            assert_within_range(taken);
            let opening = opening.expect("the prover yields a proof of the false row");
            assert!(opening.commitment == honest.commitment);
            assert_ne!(opening.proof, honest.proof);
            assert!(matches!(
                fixture.verify(&opening),
                Err(AkitaError::InvalidProof)
            ));
        });
    }

    /// One quotient digit raised by the basis with the next digit lowered by
    /// one: the recomposed quotient is the honest one and only the digit
    /// range is violated. The packed witness store refuses the digit, so the
    /// prover yields no proof, also with its comparison of the final claim
    /// passed.
    #[test]
    #[ignore = "proves an opening at 26 variables; run by name with --ignored --release"]
    fn quotient_digit_raised_by_the_basis_is_refused_by_the_witness_store() {
        on_large_stack(|| {
            let fixture = Fixture::new();
            let committed = fixture.commit().expect("commitment");
            let fault = QuotientDigitFault::OutOfRange {
                row: 0,
                digit: 0,
                coefficient: 0,
            };
            let (opening, taken) =
                with_false_quotient_digit_past_prover_check(fault, || fixture.prove(committed));
            let [honest_digit, written] = taken.expect("the witness took the fault");
            assert_eq!(i16::from(written) - i16::from(honest_digit), 8);
            assert!(!(-4..4).contains(&written));
            let error = opening.map(|opening| opening.proof).expect_err("no proof");
            assert!(
                matches!(&error, AkitaError::InvalidInput(message) if message.contains("digit bounds")),
                "{error:?}"
            );
        });
    }

    /// The group committed under the field's matrix in place of the matrix
    /// derived for its small-modulus key. With its own comparison of the
    /// final claim left on, the prover refuses to open the commitment.
    #[test]
    #[ignore = "proves an opening at 26 variables; run by name with --ignored --release"]
    fn commitment_under_a_field_matrix_is_refused_by_the_prover() {
        on_large_stack(|| {
            let fixture = Fixture::new();
            let (opening, substituted) =
                with_other_commit_matrix(InnerCommitModulus::Field, || {
                    fixture
                        .commit()
                        .and_then(|committed| fixture.prove(committed))
                });
            assert!(
                substituted,
                "the commitment was made under the other matrix"
            );
            let error = opening.map(|opening| opening.proof).expect_err("no proof");
            assert!(is_final_claim_refusal(&error), "{error:?}");
        });
    }

    /// The same commitment opened with the prover's own comparison passed.
    /// The verifier, which scans the derived matrix and accepts the proof of
    /// the commitment made under it, refuses the proof.
    #[test]
    #[ignore = "proves an opening at 26 variables; run by name with --ignored --release"]
    fn commitment_under_a_field_matrix_is_refused_by_the_verifier() {
        on_large_stack(|| {
            let fixture = Fixture::new();
            let honest = honest_opening(&fixture);
            let (opening, substituted) =
                with_other_commit_matrix_past_prover_check(InnerCommitModulus::Field, || {
                    fixture
                        .commit()
                        .and_then(|committed| fixture.prove(committed))
                });
            assert!(
                substituted,
                "the commitment was made under the other matrix"
            );
            let opening = opening.expect("the prover yields a proof");
            assert!(opening.commitment != honest.commitment);
            assert!(matches!(
                fixture.verify(&opening),
                Err(AkitaError::InvalidProof)
            ));
        });
    }

    /// The group committed under a small-modulus matrix of its own key with
    /// the entries of another seed, and opened by the protocol's prover,
    /// which reads the matrix of its setup everywhere else. With its own
    /// comparison of the final claim left on, the prover refuses to open
    /// the commitment.
    #[test]
    #[ignore = "proves an opening at 26 variables; run by name with --ignored --release"]
    fn commitment_under_a_foreign_small_modulus_matrix_is_refused_by_the_prover() {
        on_large_stack(|| {
            let fixture = Fixture::new();
            let foreign = foreign_matrix(&fixture);
            let (opening, substituted) = with_foreign_commit_matrix(&foreign, || {
                fixture
                    .commit()
                    .and_then(|committed| fixture.prove(committed))
            });
            assert!(substituted, "the commitment read the foreign entries");
            let error = opening.map(|opening| opening.proof).expect_err("no proof");
            assert!(is_final_claim_refusal(&error), "{error:?}");
        });
    }

    /// The same commitment opened with the prover's own comparison passed.
    /// The verifier, which scans the matrix its setup derives and accepts
    /// the proof of the commitment made under it, refuses the proof.
    #[test]
    #[ignore = "proves an opening at 26 variables; run by name with --ignored --release"]
    fn commitment_under_a_foreign_small_modulus_matrix_is_refused_by_the_verifier() {
        on_large_stack(|| {
            let fixture = Fixture::new();
            let honest = honest_opening(&fixture);
            let foreign = foreign_matrix(&fixture);
            let (opening, substituted) =
                with_foreign_commit_matrix_past_prover_check(&foreign, || {
                    fixture
                        .commit()
                        .and_then(|committed| fixture.prove(committed))
                });
            assert!(substituted, "the commitment read the foreign entries");
            let opening = opening.expect("the prover yields a proof");
            assert!(opening.commitment != honest.commitment);
            assert!(matches!(
                fixture.verify(&opening),
                Err(AkitaError::InvalidProof)
            ));
        });
    }
}
