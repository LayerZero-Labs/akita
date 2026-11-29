//! CPU compilation of mixed native root rows into the ordinary Stage 2 domain.

use akita_error::AkitaError;
use akita_prover::backend::{NativeRootRelationRequest, RelationCompiler};
use akita_types::native_root_relation::NativeRootWeights;
use jolt_field::Field;

use crate::CpuBackend;

/// Backend-owned committed selected witness and its actual setup material.
/// Its private construction boundary is the selected CPU source/commit path.
pub struct CpuSelectedRootWitness {
    pub(crate) inner:
        crate::CommitmentHandle<jolt_field::Prime128Offset275, jolt_field::Prime128Offset275>,
    pub(crate) binding: SelectedLiveBinding,
    pub(crate) material_handle:
        crate::opaque::CpuCommitmentMaterialHandle<jolt_field::Prime128Offset275>,
}

/// Non-owning operation lease over one actually admitted immutable commitment.
/// Cloning this binding cannot keep a finished/aborted proof scope active.
#[derive(Clone)]
pub(crate) struct SelectedLiveBinding {
    pub(crate) owner: std::sync::Arc<crate::opaque::BackendIdentity>,
    pub(crate) operation: crate::opaque::OperationBinding,
    pub(crate) material: akita_types::binary_source::SelectedSetupMaterial,
    pub(crate) context: akita_types::binary_source::SelectedContextSnapshot,
    pub(crate) commitment:
        crate::CommitmentHandle<jolt_field::Prime128Offset275, jolt_field::Prime128Offset275>,
}

/// Actual selected q28 source, image hint and initial commitment under admitted
/// A/B material. Private immutable storage is retained across both copies.
pub struct CpuSelectedSource {
    pub(crate) material: akita_types::binary_source::SelectedSetupMaterial,
    pub(crate) carriers: std::sync::Arc<[u128]>,
    pub(crate) kernel_carriers: std::sync::Arc<[u128]>,
    pub(crate) a_coefficients: std::sync::Arc<[u32]>,
    pub(crate) images: std::sync::Arc<[akita_algebra::ring::trinomial::q28::Q28Polynomial]>,
    pub(crate) image_digits: std::sync::Arc<[i8]>,
    pub(crate) commitment: [jolt_field::Prime128Offset275; 128],
}
/// Honest root construction fixed before C0. Its U bytes are committed by D;
/// private retained source/material/context cannot be replaced by digest labels.
pub struct CpuSelectedRootPreparation<'a> {
    pub(crate) binding: SelectedLiveBinding,
    pub(crate) source: &'a CpuSelectedSource,
    pub(crate) terminal: akita_types::binary_source::SelectedCarrierTerminalClaim,
    pub(crate) context: akita_types::binary_source::SelectedContextSnapshot,
    pub(crate) partials: Vec<i8>,
    pub(crate) d: [jolt_field::Prime128Offset275; 128],
}
impl CpuSelectedRootPreparation<'_> {
    pub fn opening_payload_bytes(&self) -> Result<[u8; 2048], AkitaError> {
        self.binding.validate()?;
        use jolt_field::CanonicalBytes;
        let mut out = [0; 2048];
        for (value, slot) in self.d.iter().zip(out.chunks_exact_mut(16)) {
            value.to_bytes_le(slot);
        }
        Ok(out)
    }
}
/// Actual characteristic-zero source fold and authenticated successor digits.
/// This is construction data, not a PCS verification result.
pub struct CpuSelectedRootRelation {
    pub(crate) binding: SelectedLiveBinding,
    pub(crate) layout: akita_types::binary_source::SelectedRootLayout,
    pub(crate) response: Vec<[i128; 648]>,
    pub(crate) witness: Vec<i8>,
    pub(crate) a_coefficients: std::sync::Arc<[u32]>,
    pub(crate) images: std::sync::Arc<[akita_algebra::ring::trinomial::q28::Q28Polynomial]>,
    pub(crate) challenges: akita_challenges::Challenges,
}

/// Pure canonical Stage3 arithmetic over this setup's actual committed prefix.
/// The privately retained capability/source association admits selected use;
/// the underlying product constructor conveys neither admission nor a lease.
pub struct CpuSelectedPrefixSession {
    pub(crate) binding: SelectedLiveBinding,
    pub(crate) material: akita_types::binary_source::SelectedSetupMaterial,
    pub(crate) kernel: crate::opaque::sumcheck::stage3::SetupProductSumcheck<
        jolt_field::Prime128Offset275,
        jolt_field::Prime128Offset275,
    >,
}
impl CpuSelectedPrefixSession {
    /// A deferred opening obligation. It must be authenticated against the
    /// actual setupB by the first Raw receiver even if its weight is zero.
    pub fn setup_prefix_evaluation(&self) -> Result<jolt_field::Prime128Offset275, AkitaError> {
        self.binding.validate()?;
        self.kernel.folded_table_value()
    }
    pub fn material(&self) -> &akita_types::binary_source::SelectedSetupMaterial {
        &self.material
    }
}
impl akita_sumcheck::SumcheckKernel<jolt_field::Prime128Offset275> for CpuSelectedPrefixSession {
    fn num_rounds(&self) -> usize {
        self.kernel.num_rounds()
    }
    fn degree_bound(&self) -> usize {
        self.kernel.degree_bound()
    }
    fn input_claim(&self) -> jolt_field::Prime128Offset275 {
        self.kernel.input_claim()
    }
    fn round_polynomial(
        &mut self,
        round: usize,
        claim: jolt_field::Prime128Offset275,
    ) -> Result<jolt_poly::UnivariatePoly<jolt_field::Prime128Offset275>, AkitaError> {
        self.binding.validate()?;
        self.kernel.round_polynomial(round, claim)
    }
    fn bind_challenge(
        &mut self,
        round: usize,
        challenge: jolt_field::Prime128Offset275,
    ) -> Result<(), AkitaError> {
        self.binding.validate()?;
        self.kernel.bind_challenge(round, challenge)
    }
    fn finish(&mut self) -> Result<(), AkitaError> {
        self.binding.validate()?;
        self.kernel.finish()
    }
}
impl CpuSelectedRootRelation {
    pub fn layout(&self) -> Result<&akita_types::binary_source::SelectedRootLayout, AkitaError> {
        self.binding.validate()?;
        Ok(&self.layout)
    }
    pub fn witness_digits(&self) -> Result<&[i8], AkitaError> {
        self.binding.validate()?;
        if self.witness.len() != akita_params::layout::selected_response::ROOT_PHYSICAL_CELLS {
            return Err(AkitaError::InvalidInput(
                "selected root digits already consumed".into(),
            ));
        }
        Ok(&self.witness)
    }
}
impl CpuSelectedSource {
    pub fn material(&self) -> &akita_types::binary_source::SelectedSetupMaterial {
        &self.material
    }
    pub fn commitment_bytes(&self) -> [u8; 2048] {
        use jolt_field::CanonicalBytes;
        let mut bytes = [0u8; 2048];
        for (value, slot) in self.commitment.iter().zip(bytes.chunks_exact_mut(16)) {
            value.to_bytes_le(slot);
        }
        bytes
    }
    /// The carrier primitive uses this exact retained source/root. The returned
    /// terminal still requires the complete native root and suffix proof.
    pub fn prove_carrier<C: akita_transcript::full_prefix::BorrowedPcsChannel>(
        &self,
        claim: &akita_types::binary_source::SelectedCarrierClaim,
        channel: &mut C,
    ) -> Result<
        (
            akita_types::binary_source::SelectedCarrierProof,
            akita_types::binary_source::SelectedCarrierTerminalClaim,
        ),
        AkitaError,
    > {
        if !self.material.same_material(claim.material())
            || channel.root_commitment() != self.commitment_bytes()
        {
            return Err(AkitaError::InvalidInput(
                "selected retained source/root/material mismatch".into(),
            ));
        }
        akita_prover::RingRelationProver::prove_selected_carrier(claim, &self.carriers, channel)
    }
}

/// Setup preparation for the one selected path. Every derived cache and prefix
/// privately retains the actual common cap/material owner; nothing is installed
/// from a serialized cache or from a legacy seed/digest association.
///
/// The ordinary setup held by `backend` and `terminal_ntt` are the immutable
/// values prepared at most once by `material` itself. They never refer back to
/// their owner, so the last setup/material handle frees them (no cycle).
pub struct CpuSelectedSetup {
    pub(crate) material: akita_types::binary_source::SelectedSetupMaterial,
    pub(crate) backend: CpuBackend<jolt_field::Prime128Offset275, jolt_field::Prime128Offset275>,
    pub(crate) prefix: akita_prover::PreparedSetupPrefix<
        jolt_field::Prime128Offset275,
        crate::CommitmentHandle<jolt_field::Prime128Offset275, jolt_field::Prime128Offset275>,
    >,
    pub(crate) terminal_ntt: std::sync::Arc<akita_types::PreparedNttCache<64>>,
    setup_b: [u8; 4096],
}

/// One selected proof's existing owning CPU scope. Immutable source/setup data
/// may be shared; this owner is not Clone and drop aborts its mutable lifetime.
pub struct CpuSelectedProof<'a> {
    pub(crate) setup: &'a CpuSelectedSetup,
    pub(crate) source: &'a CpuSelectedSource,
    pub(crate) context: akita_types::binary_source::SelectedContextSnapshot,
    pub(crate) session: crate::opaque::CpuProofSessionHandle,
    pub(crate) prefix_material:
        crate::opaque::CpuCommitmentMaterialHandle<jolt_field::Prime128Offset275>,
    pub(crate) root: Option<CpuSelectedRootWitness>,
}
impl CpuSelectedSetup {
    /// Bind the actual owner's admitted ordinary material and terminal cache,
    /// then derive the actual typed-prefix B once. This is setup work shared
    /// by both copies, not a per-proof seed path.
    pub fn prepare(
        material: akita_types::binary_source::SelectedSetupMaterial,
    ) -> Result<Self, AkitaError> {
        use jolt_field::{CanonicalBytes, Prime128Offset275 as P};
        // Prepared at most once by this exact owner from its admitted
        // SetupPrefixB reader. The legacy-shaped container is arithmetic
        // storage only: its seed label is NEVER used to derive selected bytes
        // or admit a cache; the retained full namespace1 material is the
        // authority at this boundary.
        let expanded = material.selected_ordinary_setup()?;
        if expanded.descriptor.num_field_elements != 40_370_176
            || expanded.shared_matrix().num_field_elements() != 40_370_176
        {
            return Err(AkitaError::InvalidSetup(
                "selected common setup extent".into(),
            ));
        }
        // The same owner's fixed 17x1024 degree-64 terminal A cache, exact for
        // the full signed-i16 interval, derived from that same ordinary setup.
        let terminal_ntt = material.selected_terminal_ntt_cache()?;
        let backend = CpuBackend::<P, P>::new(expanded)?;
        let prefix = backend.prepare_selected_typed_prefix(&material)?;
        if prefix.public.commitment.rows.len() != 1 {
            return Err(AkitaError::InvalidSetup("selected setupB row shape".into()));
        }
        let payload = prefix
            .public
            .commitment
            .rows
            .first()
            .ok_or(AkitaError::InvalidProof)?
            .coeffs();
        if payload.len() != 256 {
            return Err(AkitaError::InvalidSetup(
                "selected setupB coefficient count".into(),
            ));
        }
        let mut setup_b = [0; 4096];
        for (value, slot) in payload.iter().zip(setup_b.chunks_exact_mut(16)) {
            value.to_bytes_le(slot);
        }
        Ok(Self {
            material,
            backend,
            prefix,
            terminal_ntt,
            setup_b,
        })
    }
    pub fn material(&self) -> &akita_types::binary_source::SelectedSetupMaterial {
        &self.material
    }
    pub const fn setup_commitment_bytes(&self) -> &[u8; 4096] {
        &self.setup_b
    }
    /// Full trusted Header/root bytes are checked before any complete selected
    /// entry. Actual setupB came from the admitted coefficients above, not an ID.
    pub fn bind_context(
        &self,
        channel: &impl akita_transcript::full_prefix::BorrowedPcsChannel,
    ) -> Result<akita_types::binary_source::SelectedContextSnapshot, AkitaError> {
        let context = self.material.bind_context(channel)?;
        if context.setup_commitment() != self.setup_b {
            return Err(AkitaError::InvalidInput(
                "selected Header/setupB material mismatch".into(),
            ));
        }
        Ok(context)
    }
    /// Existing exact negacyclic cache product, borrowed through the owner's
    /// shared cache. Cache arithmetic supports the full signed-i16 interval;
    /// the selected wire separately enforces abs32767.
    pub fn terminal_product(
        &self,
        z: &[[i16; 64]],
    ) -> Result<Vec<akita_algebra::CyclotomicRing<jolt_field::Prime128Offset275, 64>>, AkitaError>
    {
        if z.len() != 1024 {
            return Err(AkitaError::InvalidProof);
        }
        self.terminal_ntt.mat_vec_i16(16, 17, z)
    }
}

/// Dense public coefficients and the scalar claim consumed by Stage 2.
/// Coefficient addresses are exactly those of the ordinary successor witness.
pub struct CompiledNativeRoot<E: Field> {
    pub weights: NativeRootWeights<E>,
    pub evaluations: Vec<E>,
}

impl<F: Field, E: Field> RelationCompiler<NativeRootRelationRequest<'_, E>> for CpuBackend<F, E> {
    type Output = CompiledNativeRoot<E>;

    fn compile_relation(
        &self,
        request: NativeRootRelationRequest<'_, E>,
    ) -> Result<Self::Output, AkitaError> {
        let weights = request.relation.ring_switch(
            request.alpha,
            request.row_weights,
            request.padding_weights,
        )?;
        let evaluations = weights.materialize()?;
        Ok(CompiledNativeRoot {
            weights,
            evaluations,
        })
    }
}

impl<E: Field + jolt_field::Unreduced + jolt_field::Fold + 'static> CompiledNativeRoot<E> {
    /// Consume these public weights in the ordinary fused relation/range-image
    /// sumcheck. Stage 1 authenticates `range_image_evaluation`; the successor
    /// opening authenticates the returned session's final witness evaluation.
    pub fn begin_stage2(
        self,
        witness: Vec<i8>,
        stage1_point: &[E],
        range_image_evaluation: E,
        batching: E,
    ) -> Result<crate::CpuStage2SessionHandle<E>, AkitaError> {
        crate::CpuStage2SessionHandle::from_dense_relation(
            witness,
            self.evaluations,
            self.weights.claim(),
            stage1_point,
            range_image_evaluation,
            batching,
        )
    }
}

#[cfg(test)]
mod selected_setup_material_tests {
    use super::CpuSelectedSetup;
    use akita_params::selected_magnetar::{
        SelectedSetupContext, NORMATIVE_DESCRIPTOR_BYTES, SELECTED_SETUP_SUITE,
    };
    use akita_types::{binary_source::SelectedSetupMaterial, AkitaSetupDescriptor};
    use std::sync::Arc;

    /// Real fixed geometry: ignored by default because it performs its own
    /// full registration and 40,370,176-element ordinary materialization.
    #[test]
    #[ignore = "full selected registration and ordinary materialization; run with --ignored"]
    fn selected_setup_shares_material_owned_ordinary_and_terminal_arcs_until_last_owner() {
        let material = SelectedSetupMaterial::new(
            SelectedSetupContext::new(SELECTED_SETUP_SUITE, NORMATIVE_DESCRIPTOR_BYTES, [0; 32])
                .unwrap()
                .register()
                .unwrap(),
        );
        assert_eq!(material.prepared_ordinary_field_elements(), None);
        assert_eq!(material.prepared_terminal_cache_bytes(), None);

        let first = CpuSelectedSetup::prepare(material.clone()).unwrap();
        assert!(first.material().same_material(&material));
        let expanded = material.selected_ordinary_setup().unwrap();
        let terminal = material.selected_terminal_ntt_cache().unwrap();
        assert!(Arc::ptr_eq(
            &first.backend.prepared().unwrap().expanded,
            &expanded
        ));
        assert!(Arc::ptr_eq(&first.terminal_ntt, &terminal));
        assert_eq!(
            material.prepared_ordinary_field_elements(),
            Some(40_370_176)
        );
        assert_eq!(
            material.prepared_terminal_cache_bytes(),
            Some(terminal.cache_bytes())
        );
        // The arithmetic-only legacy descriptor/seed label is unchanged.
        assert_eq!(
            expanded.descriptor,
            AkitaSetupDescriptor {
                max_num_vars: 26,
                max_num_batched_polys: 2,
                num_field_elements: 40_370_176,
                setup_seed: [0; 32].into(),
            }
        );

        // A second setup of the same owner reuses both values; its backend
        // identity and prepared prefix remain its own.
        let second = CpuSelectedSetup::prepare(material.clone()).unwrap();
        assert!(Arc::ptr_eq(
            &second.backend.prepared().unwrap().expanded,
            &expanded
        ));
        assert!(Arc::ptr_eq(&second.terminal_ntt, &terminal));
        assert_ne!(second.backend.owner_id(), first.backend.owner_id());
        assert_eq!(
            second.setup_commitment_bytes(),
            first.setup_commitment_bytes()
        );
        let mut z = vec![[0i16; 64]; 1024];
        z[0][0] = i16::MIN;
        z[1023][63] = i16::MAX;
        let product = first.terminal_product(&z).unwrap();
        assert_eq!(product.len(), 17);
        assert_eq!(second.terminal_product(&z).unwrap(), product);

        // No global cache: a distinct owner of the same registration starts
        // empty.
        let other = SelectedSetupMaterial::new(material.registration().clone());
        assert_eq!(other.prepared_ordinary_field_elements(), None);
        assert_eq!(other.prepared_terminal_cache_bytes(), None);
        drop(other);

        // The surviving setup alone retains its owner and both derived values.
        let weak_expanded = Arc::downgrade(&expanded);
        let weak_terminal = Arc::downgrade(&terminal);
        drop(expanded);
        drop(terminal);
        drop(first);
        drop(material);
        assert!(weak_expanded.upgrade().is_some());
        assert!(weak_terminal.upgrade().is_some());
        assert_eq!(
            second.material().prepared_ordinary_field_elements(),
            Some(40_370_176)
        );
        assert_eq!(second.terminal_product(&z).unwrap(), product);
        drop(second);
        assert!(weak_expanded.upgrade().is_none());
        assert!(weak_terminal.upgrade().is_none());
    }
}
