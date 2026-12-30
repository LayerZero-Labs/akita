use std::sync::Arc;

use akita_config::{policy_of, CommitmentConfig, TrustedScheduleCatalog};
use akita_cpu_backend::custom_source::SignedBlockPoly;
use akita_cpu_backend::{CommitOutput, CpuBackend, GroupContext, SourceHandle};
use akita_error::AkitaError;
use akita_params::{
    ChunkedWitnessCfg, CommittedGroupBatchProfile, GroupCommitPhaseParams, PolynomialGroupLayout,
    PrecommittedGroupProfiles, ScheduleLookupKey,
};
use akita_pcs::AkitaCommitmentScheme;
use akita_planner::find_schedule;
use akita_zk::{
    AkitaCompletionHint, AkitaCompletionProver, AkitaCompletionVerifier, CompletionAux2,
    CompletionPcsProver, SharedCompletionCoordinates,
};

// Keep the selected Z catalog's concrete type inside the commitment call.
// Every width shares the same backend and joint opening implementation.
type CommitZ<F, E> = dyn Fn(&CpuBackend<F, E>, &SourceHandle<F, E>) -> Result<CommitOutput<F, E>, AkitaError>
    + Send
    + Sync;

/// Real clear Akita multi-group completion PCS fixture for `(nu_z, nu_aux)`.
pub(super) struct RealAkitaCompletionHarness<A: CommitmentConfig = CompletionAux2> {
    commit_z: Box<CommitZ<A::Field, A::ExtField>>,
    cat_aux: TrustedScheduleCatalog<A>,
    setup: akita_cpu_backend::AkitaProverSetup<A::Field>,
    backend: CpuBackend<A::Field, A::ExtField>,
    prefixes: akita_prover::SetupPrefixProverRegistry<
        A::Field,
        akita_cpu_backend::CommitmentHandle<A::Field, A::ExtField>,
    >,
    verifier: Arc<akita_verifier::AkitaVerifier<A>>,
    selection: akita_params::OpeningScheduleSelection,
    z_width: u32,
}

impl<F, E, A> RealAkitaCompletionHarness<A>
where
    A: CommitmentConfig<Field = F, ExtField = E>,
    F: jolt_field::Field
        + jolt_field::CanonicalEncoding
        + jolt_field::PseudoMersenne
        + jolt_field::Fold
        + jolt_field::Unreduced
        + jolt_field::WithCommitAccumulator
        + akita_serialization::AkitaSerialize
        + akita_serialization::AkitaDeserialize<Context = ()>
        + akita_serialization::Valid,
    F::Wide: From<F> + jolt_field::AdditiveGroup,
    E: akita_types::FpExtEncoding<F>
        + jolt_field::MulBaseUnreduced<F>
        + jolt_field::Unreduced
        + jolt_field::Fold
        + akita_serialization::AkitaSerialize
        + akita_serialization::Valid
        + 'static,
{
    pub(super) fn new<Z: CommitmentConfig<Field = F, ExtField = E>>(
        nu_z: usize,
        nu_aux: usize,
        cat_z: TrustedScheduleCatalog<Z>,
        cat_aux: TrustedScheduleCatalog<A>,
    ) -> Self {
        let pre_layout = PolynomialGroupLayout::new(nu_z, 1);
        let final_layout = PolynomialGroupLayout::new(nu_aux, 1);
        let pre_profile = z_profile(&cat_z, pre_layout);
        let joint_row = cat_aux
            .resolve_key(&ScheduleLookupKey {
                precommitteds: vec![pre_profile],
                ..ScheduleLookupKey::single(final_layout)
            })
            .expect("joint completion schedule");

        let scheme = AkitaCommitmentScheme::<A>::new(cat_aux.clone());
        let setup = scheme
            .setup_prover(nu_z.max(nu_aux), 2)
            .expect("completion prover setup");
        let backend = CpuBackend::<F, E>::new(setup.expanded.clone()).expect("completion backend");

        let joint_opening_layout =
            akita_params::OpeningClaimsLayout::from_groups(vec![pre_layout, final_layout]).unwrap();
        let prefix_ids = akita_config::required_setup_prefix_slot_ids_for_schedule(
            joint_row.schedule(),
            &joint_opening_layout,
        )
        .unwrap();
        let prefixes = backend
            .import_setup_prefixes(&setup.prefix_slots, &prefix_ids)
            .unwrap();
        let verifier = Arc::new(
            akita_verifier::AkitaVerifier::for_selection(
                scheme
                    .setup_verifier_for_schedule(
                        &setup,
                        joint_row.schedule(),
                        &joint_opening_layout,
                    )
                    .unwrap(),
                cat_aux.clone(),
                joint_row.selection(),
                None,
                akita_verifier::SetupMode::Check,
            )
            .unwrap(),
        );
        let selection = joint_row.selection();
        let prefix = joint_row
            .schedule()
            .recursive_folds
            .first()
            .and_then(|fold| fold.params.setup_prefix())
            .map_or(0, |slot| slot.n_prefix().unwrap());
        let local = akita_params::active_setup_field_len(
            &joint_row.schedule().root.params,
            &joint_opening_layout,
        )
        .unwrap();
        println!(
            "Completion root setup={local}, combined prefix={prefix}, verifier setup={}",
            verifier
                .setup()
                .expanded()
                .shared_matrix()
                .num_field_elements()
        );
        Self {
            commit_z: Box::new(move |backend, source| {
                backend.commit(
                    &cat_z,
                    source,
                    GroupContext::scheduler_without_precommitted_groups(),
                )
            }),
            cat_aux,
            setup,
            backend,
            prefixes,
            selection,
            verifier,
            z_width: Z::decomposition().log_commit_bound,
        }
    }

    pub(super) fn prover_pcs(
        &self,
    ) -> impl CompletionPcsProver<F, E, Verifier = AkitaCompletionVerifier<A>> + '_ {
        let commit_z = &self.commit_z;
        let cat_aux = &self.cat_aux;
        let backend = &self.backend;
        AkitaCompletionProver::new(
            self.verifier_pcs(),
            self.setup.expanded.descriptor().clone(),
            self.cat_aux.clone(),
            &self.backend,
            &self.prefixes,
            move |z: SharedCompletionCoordinates<i32>,
                  aux: SharedCompletionCoordinates<i8>,
                  nu_z,
                  nu_aux| {
                let src_z = backend
                    .import_source(vec![SignedBlockPoly::shared_i32(z.into_shared(), nu_z)?])?;
                let out_z = commit_z(backend, &src_z)?;
                let pre_profiles = PrecommittedGroupProfiles::from_profiles(vec![*out_z
                    .committed_group
                    .profile()])?;
                let p_aux = SignedBlockPoly::shared_i8(aux.into_shared(), nu_aux)?;
                let src_aux = backend.import_source(vec![p_aux])?;
                let out_aux = backend.commit(
                    cat_aux,
                    &src_aux,
                    GroupContext::scheduler_with_precommitted_groups(&pre_profiles),
                )?;
                Ok(AkitaCompletionHint {
                    cm_z: out_z.committed_group,
                    handle_z: out_z.private_handle,
                    cm_aux: out_aux.committed_group,
                    handle_aux: out_aux.private_handle,
                })
            },
        )
    }

    /// The completion verifier for this fixture's row, offloaded when the
    /// row was planned for it.
    pub(super) fn verifier_pcs(&self) -> AkitaCompletionVerifier<A> {
        let pcs = self.direct_verifier_pcs();
        if A::recursive_setup_planning() {
            pcs.with_tail_offload().unwrap()
        } else {
            pcs
        }
    }

    /// The completion verifier for this fixture's row in direct mode.
    pub(super) fn direct_verifier_pcs(&self) -> AkitaCompletionVerifier<A> {
        AkitaCompletionVerifier::new(Arc::clone(&self.verifier), self.selection, self.z_width)
            .unwrap()
    }
}

fn z_profile<Z: CommitmentConfig>(
    catalog: &TrustedScheduleCatalog<Z>,
    layout: PolynomialGroupLayout,
) -> GroupCommitPhaseParams {
    catalog
        .resolve_key(&ScheduleLookupKey::single(layout))
        .expect("response commitment schedule")
        .profiles()
        .final_group
}

pub(super) fn plan_z_catalog<Z: CommitmentConfig>(
    nu_z: usize,
    chunking: ChunkedWitnessCfg,
) -> TrustedScheduleCatalog<Z> {
    let pre = find_schedule(
        &ScheduleLookupKey::single(PolynomialGroupLayout::new(nu_z, 1)),
        Z::committed_source_contract().unwrap(),
        &[],
        &policy_of::<Z>(chunking),
        Z::ring_challenge_config,
    )
    .expect("plan response commitment schedule");
    let profile = pre.schedule.root.params.own_group().profile;
    let profiles = CommittedGroupBatchProfile::from_profiles(vec![profile]).unwrap();
    TrustedScheduleCatalog::try_from_rows([(profiles, pre.schedule)], chunking)
        .expect("admit response commitment catalog")
}

pub(super) fn plan_aux_catalog<
    Z: CommitmentConfig,
    A: CommitmentConfig<Field = Z::Field, ExtField = Z::ExtField>,
>(
    nu_z: usize,
    nu_aux: usize,
    chunking: ChunkedWitnessCfg,
    cat_z: &TrustedScheduleCatalog<Z>,
) -> TrustedScheduleCatalog<A> {
    let pre_profile = z_profile(cat_z, PolynomialGroupLayout::new(nu_z, 1));
    let joint = find_schedule(
        &ScheduleLookupKey {
            precommitteds: vec![pre_profile],
            ..ScheduleLookupKey::single(PolynomialGroupLayout::new(nu_aux, 1))
        },
        A::committed_source_contract().unwrap(),
        &[Z::committed_source_contract().unwrap()],
        &policy_of::<A>(chunking),
        A::ring_challenge_config,
    )
    .expect("plan joint completion schedule");
    let final_profile = joint.schedule.root.params.own_group().profile;
    let profiles =
        CommittedGroupBatchProfile::from_profiles(vec![pre_profile, final_profile]).unwrap();
    TrustedScheduleCatalog::try_from_rows([(profiles, joint.schedule)], chunking)
        .expect("admit joint completion catalog")
}

pub(super) fn plan_offloaded_aux<
    Z: CommitmentConfig,
    A: CommitmentConfig<Field = Z::Field, ExtField = Z::ExtField>,
>(
    nu_z: usize,
    nu_aux: usize,
    chunking: ChunkedWitnessCfg,
    cat_z: &TrustedScheduleCatalog<Z>,
    required: usize,
) -> TrustedScheduleCatalog<A> {
    let pre = z_profile(cat_z, PolynomialGroupLayout::new(nu_z, 1));
    let key = ScheduleLookupKey {
        precommitteds: vec![pre],
        ..ScheduleLookupKey::single(PolynomialGroupLayout::new(nu_aux, 1))
    };
    let row = akita_planner::find_root_setup_batch_schedule(
        &key,
        required,
        A::committed_source_contract().unwrap(),
        &[Z::committed_source_contract().unwrap()],
        &policy_of::<A>(chunking),
        A::ring_challenge_config,
    )
    .unwrap();
    let profiles = CommittedGroupBatchProfile::from_profiles(vec![
        pre,
        row.schedule.root.params.own_group().profile,
    ])
    .unwrap();
    TrustedScheduleCatalog::try_from_rows([(profiles, row.schedule)], chunking).unwrap()
}
