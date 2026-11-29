//! Validated inputs for the actual selected ordinary continuation.
//!
//! This private, consumed-once input is not a proof lease or admission. Only a
//! separately authorized lifecycle factory may create the real proof lifetime.

use super::super::owned::CommittedSource;
use crate::native_root::{CpuSelectedSetup, CpuSelectedSource};
use akita_error::AkitaError;
use akita_params::{
    layout::selected_response::{
        continuation_resource_plan, typed_prefix_commitment_profile, TYPED_PREFIX_DOMAIN_CELLS,
    },
    selected_magnetar::SELECTED_SOURCE_GEOMETRY,
    FoldSchedule, OpeningClaimsLayout,
};
use akita_transcript::full_prefix::BorrowedPcsChannel;
use akita_types::binary_source::{SelectedContextSnapshot, SelectedSetupMaterial};
use jolt_field::Prime128Offset275 as P;
use std::sync::Arc;

// Intentionally no Clone, Copy, Default, serialization or caller-supplied plan.
pub(in crate::opaque) struct SelectedContinuation<'a, C: BorrowedPcsChannel> {
    setup: &'a CpuSelectedSetup,
    source: &'a CpuSelectedSource,
    channel: &'a C,
    backend_id: u64,
    material: SelectedSetupMaterial,
    typed_prefix: Arc<CommittedSource<P, P>>,
    prefix_id: u128,
    carriers: Arc<[u128]>,
    context: SelectedContextSnapshot,
    plan: FoldSchedule,
    layout: OpeningClaimsLayout,
}

impl<'a, C: BorrowedPcsChannel> SelectedContinuation<'a, C> {
    fn new(
        setup: &'a CpuSelectedSetup,
        source: &'a CpuSelectedSource,
        channel: &'a C,
    ) -> Result<Self, AkitaError> {
        let context = setup.bind_context(channel)?;
        let handle = &setup.prefix.commitment_handle;
        let count = usize::try_from(SELECTED_SOURCE_GEOMETRY.carriers)
            .map_err(|_| AkitaError::InvalidProof)?;
        // Both source and prefix are privately constructed from the admitted
        // material. Their immutable allocations are retained, not reconstructed
        // from a matching seed, commitment ID or setup digest.
        if !setup.material.same_material(&source.material)
            || context.root_commitment() != &source.commitment_bytes()
            || source.carriers.len() != count
            || source.kernel_carriers.len() != count
            || handle.owner != setup.backend.owner_id()
            || handle.committed.parameters != typed_prefix_commitment_profile()?
            || handle.committed.retained.is_none()
            || handle
                .committed
                .source
                .retained_coefficients()
                .is_none_or(|v| v.len() != TYPED_PREFIX_DOMAIN_CELLS)
        {
            return Err(AkitaError::InvalidInput(
                "selected continuation source/prefix association".into(),
            ));
        }
        let (plan, layout) = continuation_resource_plan()?;
        let token = Self {
            setup,
            source,
            channel,
            backend_id: setup.backend.owner_id(),
            material: setup.material.clone(),
            typed_prefix: Arc::clone(&handle.committed),
            prefix_id: handle.committed.commitment_id,
            carriers: Arc::clone(&source.carriers),
            context,
            plan,
            layout,
        };
        token.validate_association(setup, source, channel)?;
        Ok(token)
    }

    /// Recheck the actual immutable owners and complete context before a future
    /// lifecycle consumer takes this token. A common setup digest is not an
    /// instance identity, and equal coefficients do not replace Arc identity.
    fn validate_association(
        &self,
        setup: &CpuSelectedSetup,
        source: &CpuSelectedSource,
        channel: &impl BorrowedPcsChannel,
    ) -> Result<(), AkitaError> {
        self.context.require_same(channel)?;
        setup.bind_context(channel)?;
        let (expected, layout) = continuation_resource_plan()?;
        if channel.next_role()? != 493
            || self.backend_id != setup.backend.owner_id()
            || !self.material.same_material(&setup.material)
            || !self.material.same_material(&source.material)
            || self.prefix_id != setup.prefix.commitment_handle.committed.commitment_id
            || !Arc::ptr_eq(
                &self.typed_prefix,
                &setup.prefix.commitment_handle.committed,
            )
            || !Arc::ptr_eq(&self.carriers, &source.carriers)
            || self.context.root_commitment() != &source.commitment_bytes()
            || self.plan != expected
            || self.layout != layout
        {
            return Err(AkitaError::InvalidInput(
                "selected continuation owner/context/resource plan".into(),
            ));
        }
        Ok(())
    }

    /// Called by the one real lifecycle factory immediately before allocation.
    /// Its receiver is the actual backend instance, not the common zero-seed
    /// digest. The borrow keeps all checked owner/context inputs immutable.
    pub(in crate::opaque) fn into_resource_plan(
        self,
        backend_id: u64,
    ) -> Result<(FoldSchedule, OpeningClaimsLayout), AkitaError> {
        if backend_id != self.backend_id {
            return Err(AkitaError::InvalidInput(
                "selected continuation belongs to another backend instance".into(),
            ));
        }
        self.validate_association(self.setup, self.source, self.channel)?;
        super::selected_resource0::validate(
            self.setup,
            &self.material,
            &self.plan,
            &self.layout,
            self.channel.copy_id(),
        )?;
        Ok((self.plan, self.layout))
    }
}

impl CpuSelectedSetup {
    /// Start one actual proof lifetime over this common setup and source. Both
    /// copies reuse immutable material but receive distinct owning scopes.
    /// Scope creation alone is not a completed opening or security admission.
    pub fn begin_opening<'a>(
        &'a self,
        source: &'a CpuSelectedSource,
        channel: &impl BorrowedPcsChannel,
    ) -> Result<crate::native_root::CpuSelectedProof<'a>, AkitaError> {
        use akita_prover::backend::ProofAdmission;
        let token = SelectedContinuation::new(self, source, channel)?;
        let context = token.context.clone();
        let session = self.backend.owner().begin_selected_continuation(token)?;
        let (stored, stored_layout) = session.scope_lease().proof_plan()?;
        let (canonical, canonical_layout) = continuation_resource_plan()?;
        if stored.as_ref() != &canonical || stored_layout != canonical_layout {
            return Err(AkitaError::InvalidProof);
        }
        session.scope_lease().require_prepared(0)?;
        let group = self.backend.proof_context(&session, 0)?.for_group(0);
        let prefix = &self.prefix.commitment_handle;
        let prefix_material = self.backend.validate_commitment(
            &session,
            &group,
            prefix,
            &prefix.committed.parameters,
            &prefix.committed.public,
        )?;
        Ok(crate::native_root::CpuSelectedProof {
            setup: self,
            source,
            context,
            session,
            prefix_material,
            root: None,
        })
    }
}

impl crate::native_root::CpuSelectedProof<'_> {
    /// Check full immutable context and current owner/group admission, including
    /// calls that perform no setup reads. Source/cache Arcs do not extend a
    /// dropped, aborted or finished mutable proof lifetime.
    pub fn validate_context(&self, channel: &impl BorrowedPcsChannel) -> Result<(), AkitaError> {
        use akita_prover::backend::ProofAdmission;
        self.context.require_same(channel)?;
        self.setup.bind_context(channel)?;
        if !self.setup.material.same_material(&self.source.material)
            || channel.root_commitment() != self.source.commitment_bytes()
        {
            return Err(AkitaError::InvalidInput(
                "selected live source/material context".into(),
            ));
        }
        let group = self
            .setup
            .backend
            .proof_context(&self.session, 0)?
            .for_group(0);
        self.setup
            .backend
            .validate_binding(&self.prefix_material.binding())?;
        self.prefix_material
            .validate_public_commitment(&self.setup.prefix.commitment_handle.committed.public.0)?;
        if self.prefix_material.commitment_id()
            != Some(self.setup.prefix.commitment_handle.committed.commitment_id)
        {
            return Err(AkitaError::InvalidProof);
        }
        self.session.scope_lease().validate_commitment(
            &group,
            self.setup.prefix.commitment_handle.committed.commitment_id,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::opaque::binary_source::selected::prefix_tests::Context;
    use akita_params::selected_magnetar::{
        SelectedSetupContext, NORMATIVE_DESCRIPTOR_BYTES, SELECTED_SETUP_SUITE,
    };
    use akita_prover::backend::{ProofAdmission, ProofScopeConsumer};

    #[test]
    fn actual_selected_scope_checks_consumed_owner_token_and_eager_prefix_admission() {
        let material = SelectedSetupMaterial::new(
            SelectedSetupContext::new(SELECTED_SETUP_SUITE, NORMATIVE_DESCRIPTOR_BYTES, [0; 32])
                .unwrap()
                .register()
                .unwrap(),
        );
        let setup = CpuSelectedSetup::prepare(material.clone()).unwrap();
        let source = CpuSelectedSource::commit(material.clone(), vec![0; 1 << 22]).unwrap();
        let mut header = include_bytes!(
            "../../../../../specs/magnetar-selected/transcript-vectors/trusted-headers/header-0.bin"
        )
        .to_vec();
        let end = header.len();
        header[end - 4096..].copy_from_slice(setup.setup_commitment_bytes());
        let context = Context {
            header,
            root: source.commitment_bytes(),
            role: 493,
            copy: 1,
        };
        let foreign =
            crate::CpuBackend::<P, P>::new(Arc::clone(&setup.backend.prepared().unwrap().expanded))
                .unwrap();
        assert_eq!(
            foreign.owner().setup_digest(),
            setup.backend.owner().setup_digest()
        );
        assert_ne!(foreign.owner_id(), setup.backend.owner_id());
        assert!(foreign
            .owner()
            .begin_selected_continuation(
                SelectedContinuation::new(&setup, &source, &context).unwrap(),
            )
            .is_err());
        let foreign_source = CpuSelectedSource::commit(material.clone(), vec![0; 1 << 22]).unwrap();
        let copy_context = Context {
            header: context.header.clone(),
            root: context.root,
            role: 493,
            copy: 2,
        };
        let mut header_context = Context {
            header: context.header.clone(),
            root: context.root,
            role: 493,
            copy: 1,
        };
        header_context.header[8 + NORMATIVE_DESCRIPTOR_BYTES.len()] ^= 1;
        for mutation in 0..21 {
            let mut token = SelectedContinuation::new(&setup, &source, &context).unwrap();
            match mutation {
                0 => token.material = SelectedSetupMaterial::new(material.registration().clone()),
                1 => {
                    token.typed_prefix = Arc::new(CommittedSource {
                        source: Arc::clone(&token.typed_prefix.source),
                        metadata: token.typed_prefix.metadata,
                        commitment_id: token.typed_prefix.commitment_id,
                        parameters: token.typed_prefix.parameters,
                        producer_contract: token.typed_prefix.producer_contract,
                        public: token.typed_prefix.public.clone(),
                        retained: token.typed_prefix.retained.clone(),
                    })
                }
                2 => token.carriers = Arc::from(source.carriers.to_vec()),
                3 => token.plan.root_accumulated_setup_prefix_len = 0,
                4 => {
                    token.layout = OpeningClaimsLayout::from_groups(vec![
                        akita_params::PolynomialGroupLayout::new(25, 1),
                        akita_params::PolynomialGroupLayout::new(26, 1),
                    ])
                    .unwrap()
                }
                5 => token.plan.terminal.response_shape.layout.groups[0].z_linf_cap = Some(32768),
                6 => token.plan.terminal.response_shape.layout.groups[0].z_coords -= 1,
                7 => token.plan.root.input_witness_len += 1,
                8 => token.plan.root.output_witness_len += 1,
                9..=13 => token.plan.recursive_folds[mutation - 9].output_witness_len += 1,
                14 => token.plan.recursive_folds.pop().map(|_| ()).unwrap(),
                15 => token.plan.terminal.input_witness_len += 1,
                16 => token.backend_id += 1,
                17 => token.context = material.bind_context(&copy_context).unwrap(),
                18 => token.source = &foreign_source,
                19 => token.context = material.bind_context(&header_context).unwrap(),
                20 => token.prefix_id += 1,
                _ => unreachable!(),
            }
            assert!(
                setup
                    .backend
                    .owner()
                    .begin_selected_continuation(token)
                    .is_err(),
                "{mutation}"
            );
        }
        let first = setup.begin_opening(&source, &context).unwrap();
        first.validate_context(&context).unwrap();
        // Every rejected token failed before allocating a scope.
        assert_eq!(first.session.scope_id().raw() as u64, 1);
        let lease = first.session.scope_lease();
        let group = setup
            .backend
            .proof_context(&first.session, 0)
            .unwrap()
            .for_group(0);
        let id = setup.prefix.commitment_handle.committed.commitment_id;
        lease.validate_commitment(&group, id).unwrap();
        assert!(lease.validate_commitment(&group, id + 1).is_err());
        assert!(lease.validate_commitment(&group.for_group(1), id).is_err());
        assert!(lease.validate(lease.scope_id(), 0, Some(2)).is_err());
        lease.validate(lease.scope_id(), 6, Some(0)).unwrap();
        assert!(lease.validate(lease.scope_id(), 7, None).is_err());
        let (plan, layout) = lease.proof_plan().unwrap();
        let (expected_plan, expected_layout) = continuation_resource_plan().unwrap();
        assert_eq!(plan.as_ref(), &expected_plan);
        assert_eq!(layout, expected_layout);
        let second_context = Context { copy: 2, ..context };
        assert!(first.validate_context(&second_context).is_err());
        let second = setup.begin_opening(&source, &second_context).unwrap();
        assert_ne!(first.session.scope_id(), second.session.scope_id());
        let second_lease = second.session.scope_lease();
        drop(first);
        assert!(!lease.is_active());
        assert!(second_lease.is_active());
        setup.backend.finish_scope(&second.session).unwrap();
        assert!(!second_lease.is_active());
        assert!(second.validate_context(&second_context).is_err());
    }
}

#[cfg(test)]
#[path = "selected_resource0_tests.rs"]
mod resource0_tests;
