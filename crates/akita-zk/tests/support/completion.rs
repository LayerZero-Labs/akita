use std::sync::Arc;

use akita_config::{policy_of, CommitmentConfig, TrustedScheduleCatalog};
use akita_cpu_backend::custom_source::SignedBlockPoly;
use akita_cpu_backend::{CpuBackend, GroupContext};
use akita_params::{
    ChunkedWitnessCfg, CommittedGroupBatchProfile, GroupCommitPhaseParams, PolynomialGroupLayout,
    PrecommittedGroupProfiles, ScheduleLookupKey,
};
use akita_pcs::AkitaCommitmentScheme;
use akita_planner::find_schedule;
use akita_zk::completion::{
    AkitaCompletionCommitment, AkitaCompletionHint, AkitaCompletionProof, AkitaCompletionProver,
    AkitaCompletionVerifier, CompletionAux2, CompletionPcsProver, CompletionZ30, CompletionZ31,
};
use jolt_field::Prime128Offset6A23801F as F;

pub(super) enum ResponseCatalog {
    Z30(TrustedScheduleCatalog<CompletionZ30>),
    Z31(TrustedScheduleCatalog<CompletionZ31>),
}

impl From<TrustedScheduleCatalog<CompletionZ30>> for ResponseCatalog {
    fn from(catalog: TrustedScheduleCatalog<CompletionZ30>) -> Self {
        Self::Z30(catalog)
    }
}

impl From<TrustedScheduleCatalog<CompletionZ31>> for ResponseCatalog {
    fn from(catalog: TrustedScheduleCatalog<CompletionZ31>) -> Self {
        Self::Z31(catalog)
    }
}

/// Real clear Akita multi-group completion PCS fixture for `(nu_z, nu_aux)`.
pub(super) struct RealAkitaCompletionHarness {
    cat_z: ResponseCatalog,
    cat_aux: TrustedScheduleCatalog<CompletionAux2>,
    setup: akita_cpu_backend::AkitaProverSetup<F>,
    backend: CpuBackend<F, F>,
    prefixes: akita_prover::SetupPrefixProverRegistry<F, akita_cpu_backend::CommitmentHandle<F, F>>,
    verifier: Arc<akita_verifier::AkitaVerifier<CompletionAux2>>,
}

impl RealAkitaCompletionHarness {
    pub(super) fn new(
        nu_z: usize,
        nu_aux: usize,
        cat_z: impl Into<ResponseCatalog>,
        cat_aux: TrustedScheduleCatalog<CompletionAux2>,
    ) -> Self {
        let pre_layout = PolynomialGroupLayout::new(nu_z, 1);
        let final_layout = PolynomialGroupLayout::new(nu_aux, 1);
        let cat_z = cat_z.into();
        let pre_profile = match &cat_z {
            ResponseCatalog::Z30(catalog) => z_profile(catalog, pre_layout),
            ResponseCatalog::Z31(catalog) => z_profile(catalog, pre_layout),
        };
        let joint_row = cat_aux
            .resolve_key(&ScheduleLookupKey {
                precommitteds: vec![pre_profile],
                ..ScheduleLookupKey::single(final_layout)
            })
            .expect("joint completion schedule");

        let scheme = AkitaCommitmentScheme::<CompletionAux2>::new(cat_aux.clone());
        let setup = scheme
            .setup_prover(nu_z.max(nu_aux), 2)
            .expect("completion prover setup");
        let backend = CpuBackend::<F, F>::new(setup.expanded.clone()).expect("completion backend");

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
                scheme.setup_verifier(&setup).unwrap(),
                cat_aux.clone(),
                joint_row.selection(),
                None,
                akita_verifier::SetupMode::Check,
            )
            .unwrap(),
        );
        Self {
            cat_z,
            cat_aux,
            setup,
            backend,
            prefixes,
            verifier,
        }
    }

    pub(super) fn prover_pcs(
        &self,
    ) -> impl CompletionPcsProver<
        F,
        Commitment = AkitaCompletionCommitment,
        OpeningProof = AkitaCompletionProof,
    > + '_ {
        let cat_z = &self.cat_z;
        let cat_aux = &self.cat_aux;
        let backend = &self.backend;
        AkitaCompletionProver::new(
            AkitaCompletionVerifier::new(Arc::clone(&self.verifier)),
            self.setup.expanded.descriptor().clone(),
            self.cat_aux.clone(),
            &self.backend,
            &self.prefixes,
            move |z, aux, nu_z, nu_aux| {
                let src_z = backend.import_source(vec![SignedBlockPoly::i32(z, nu_z)?])?;
                let context = GroupContext::scheduler_without_precommitted_groups();
                let out_z = match cat_z {
                    ResponseCatalog::Z30(catalog) => backend.commit(catalog, &src_z, context),
                    ResponseCatalog::Z31(catalog) => backend.commit(catalog, &src_z, context),
                }?;
                let pre_profiles = PrecommittedGroupProfiles::from_profiles(vec![*out_z
                    .committed_group
                    .profile()])?;
                let p_aux = SignedBlockPoly::i8(aux, nu_aux)?;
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

    pub(super) fn verifier_pcs(&self) -> AkitaCompletionVerifier<CompletionAux2> {
        AkitaCompletionVerifier::new(Arc::clone(&self.verifier))
    }
}

fn z_profile<Z: CommitmentConfig<Field = F, ExtField = F>>(
    catalog: &TrustedScheduleCatalog<Z>,
    layout: PolynomialGroupLayout,
) -> GroupCommitPhaseParams {
    catalog
        .resolve_key(&ScheduleLookupKey::single(layout))
        .expect("response commitment schedule")
        .profiles()
        .final_group
}

pub(super) fn plan_z_catalog<Z: CommitmentConfig<Field = F, ExtField = F>>(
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

pub(super) fn plan_aux_catalog<Z: CommitmentConfig<Field = F, ExtField = F>>(
    nu_z: usize,
    nu_aux: usize,
    chunking: ChunkedWitnessCfg,
    cat_z: &TrustedScheduleCatalog<Z>,
) -> TrustedScheduleCatalog<CompletionAux2> {
    let pre_profile = z_profile(cat_z, PolynomialGroupLayout::new(nu_z, 1));
    let joint = find_schedule(
        &ScheduleLookupKey {
            precommitteds: vec![pre_profile],
            ..ScheduleLookupKey::single(PolynomialGroupLayout::new(nu_aux, 1))
        },
        CompletionAux2::committed_source_contract().unwrap(),
        &[Z::committed_source_contract().unwrap()],
        &policy_of::<CompletionAux2>(chunking),
        CompletionAux2::ring_challenge_config,
    )
    .expect("plan joint completion schedule");
    let final_profile = joint.schedule.root.params.own_group().profile;
    let profiles =
        CommittedGroupBatchProfile::from_profiles(vec![pre_profile, final_profile]).unwrap();
    TrustedScheduleCatalog::try_from_rows([(profiles, joint.schedule)], chunking)
        .expect("admit joint completion catalog")
}
