use jolt_field::Field;

type RecursiveWitnessBuildParts<F, E, BuildHandle> = (
    Vec<crate::backend::PreparedRelationGroupPublic<F, E>>,
    akita_types::RingVec<F>,
    usize,
    BuildHandle,
);

/// Aggregate fold diagnostics that cross the backend boundary without exposing
/// private response coefficients.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FoldProbeDiagnostics {
    observed_l2_sq: Option<u128>,
    #[cfg(feature = "response-model-diagnostics")]
    source_l2_sq: Option<u128>,
}

impl FoldProbeDiagnostics {
    pub const fn new(observed_l2_sq: Option<u128>) -> Self {
        Self {
            observed_l2_sq,
            #[cfg(feature = "response-model-diagnostics")]
            source_l2_sq: None,
        }
    }

    pub const fn observed_l2_sq(self) -> Option<u128> {
        self.observed_l2_sq
    }

    #[cfg(feature = "response-model-diagnostics")]
    pub const fn with_source_l2_sq(mut self, source_l2_sq: Option<u128>) -> Self {
        self.source_l2_sq = source_l2_sq;
        self
    }

    #[cfg(feature = "response-model-diagnostics")]
    pub const fn source_l2_sq(self) -> Option<u128> {
        self.source_l2_sq
    }
}

/// Result of probing a private fold response.
pub enum FoldProbeOutcome<FoldHandle> {
    /// Candidate response failed its public admission bounds.
    Rejected,
    /// Candidate response was accepted and retained by the consumer.
    Accepted {
        /// Linear handle for the accepted private response.
        fold_handle: FoldHandle,
        /// Coefficient-free aggregates used by response-model calibration.
        diagnostics: FoldProbeDiagnostics,
    },
}

/// Storage for per-group scalar openings: plain `Vec` on clear proofs (zero
/// wipe overhead) and a wiping [`akita_types::SecretFieldVec`] on masked/ZK
/// proofs.
pub(crate) enum ScalarOpeningsBuf<E: Copy> {
    Clear(Vec<E>),
    Secret(akita_types::SecretFieldVec<E>),
}

impl<E: Copy> Clone for ScalarOpeningsBuf<E> {
    fn clone(&self) -> Self {
        match self {
            Self::Clear(values) => Self::Clear(values.clone()),
            Self::Secret(values) => {
                Self::Secret(akita_types::SecretFieldVec::from_vec(values.to_vec()))
            }
        }
    }
}

impl<E: Copy> ScalarOpeningsBuf<E> {
    pub(crate) fn clear(values: Vec<E>) -> Self {
        Self::Clear(values)
    }

    pub(crate) fn secret(values: Vec<E>) -> Self {
        Self::Secret(akita_types::SecretFieldVec::from_vec(values))
    }

    pub(crate) fn as_slice(&self) -> &[E] {
        match self {
            Self::Clear(values) => values.as_slice(),
            Self::Secret(values) => values.as_slice(),
        }
    }

    pub(crate) fn mark_secret(&mut self) {
        if let Self::Clear(values) = self {
            let owned = std::mem::take(values);
            *self = Self::Secret(akita_types::SecretFieldVec::from_vec(owned));
        }
    }

    pub(crate) fn zeroize(&mut self) {
        match self {
            Self::Clear(values) => {
                use zeroize::Zeroize;
                values.clear();
                values.spare_capacity_mut().zeroize();
            }
            Self::Secret(values) => {
                *values = akita_types::SecretFieldVec::with_capacity(0);
            }
        }
    }
}

/// Scalar openings paired with a private prepared-opening handle.
pub struct PreparedGroupOpening<E: Field, OpeningHandle> {
    scalar_openings: ScalarOpeningsBuf<E>,
    opening_handle: OpeningHandle,
}

impl<E: Field, OpeningHandle> PreparedGroupOpening<E, OpeningHandle> {
    pub fn new(scalar_openings: Vec<E>, opening_handle: OpeningHandle) -> Self {
        Self {
            scalar_openings: ScalarOpeningsBuf::clear(scalar_openings),
            opening_handle,
        }
    }

    /// Construct a prepared opening whose scalar openings wipe on drop.
    pub fn new_secret(scalar_openings: Vec<E>, opening_handle: OpeningHandle) -> Self {
        Self {
            scalar_openings: ScalarOpeningsBuf::secret(scalar_openings),
            opening_handle,
        }
    }

    /// Borrow the scalar openings without changing their storage policy.
    pub fn scalar_openings(&self) -> &[E] {
        self.scalar_openings.as_slice()
    }

    /// Whether the scalar openings use wiping secret storage.
    pub const fn is_secret(&self) -> bool {
        matches!(self.scalar_openings, ScalarOpeningsBuf::Secret(_))
    }

    /// Borrow the private opening handle mutably without taking apart or
    /// cloning the scalar openings buffer.
    pub fn opening_handle_mut(&mut self) -> &mut OpeningHandle {
        &mut self.opening_handle
    }

    /// Map the private opening handle while keeping scalar opening storage
    /// (clear or wiping secret) intact without cloning.
    pub fn map_opening_handle<T>(
        self,
        f: impl FnOnce(OpeningHandle) -> T,
    ) -> PreparedGroupOpening<E, T> {
        PreparedGroupOpening {
            scalar_openings: self.scalar_openings,
            opening_handle: f(self.opening_handle),
        }
    }

    /// Consume the message and return its private handle.
    pub fn into_opening_handle(self) -> OpeningHandle {
        self.opening_handle
    }

    /// Overwrite and clear the scalar opening evaluations across their full
    /// capacity.
    pub(crate) fn zeroize_scalar_openings(&mut self) {
        self.scalar_openings.zeroize();
    }

    /// Consume the message after wiping its scalar openings, returning its
    /// private handle.
    pub(crate) fn into_opening_handle_zeroizing(mut self) -> OpeningHandle {
        self.zeroize_scalar_openings();
        self.opening_handle
    }
}

/// Public artifacts emitted before transcript-owned fold grinding.
pub struct RecursiveWitnessBuildStart<F: Field, E: Field, BuildHandle> {
    public_groups: Vec<crate::backend::PreparedRelationGroupPublic<F, E>>,
    opening_payload: akita_types::RingVec<F>,
    opening_payload_ring_dimension: usize,
    build_handle: BuildHandle,
}

impl<F: Field, E: Field, BuildHandle> RecursiveWitnessBuildStart<F, E, BuildHandle> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        public_groups: Vec<crate::backend::PreparedRelationGroupPublic<F, E>>,
        opening_payload: akita_types::RingVec<F>,
        opening_payload_ring_dimension: usize,
        build_handle: BuildHandle,
    ) -> Self {
        Self {
            public_groups,
            opening_payload,
            opening_payload_ring_dimension,
            build_handle,
        }
    }

    /// Public relation-group descriptions.
    pub fn public_groups(&self) -> &[crate::backend::PreparedRelationGroupPublic<F, E>] {
        &self.public_groups
    }

    /// Public opening payload absorbed before challenges are drawn.
    pub fn opening_payload(&self) -> &akita_types::RingVec<F> {
        &self.opening_payload
    }

    /// Ring dimension used to encode the opening payload.
    pub const fn opening_payload_ring_dimension(&self) -> usize {
        self.opening_payload_ring_dimension
    }

    pub fn into_parts(self) -> RecursiveWitnessBuildParts<F, E, BuildHandle> {
        (
            self.public_groups,
            self.opening_payload,
            self.opening_payload_ring_dimension,
            self.build_handle,
        )
    }
}

/// One accepted fold handle and the public challenges that produced it.
pub struct RecursiveWitnessFoldInput<FoldHandle> {
    fold_handle: FoldHandle,
    challenges: akita_types::GroupFoldChallenges,
}

impl<FoldHandle> RecursiveWitnessFoldInput<FoldHandle> {
    pub fn new(fold_handle: FoldHandle, challenges: akita_types::GroupFoldChallenges) -> Self {
        Self {
            fold_handle,
            challenges,
        }
    }

    /// Consume into the private fold handle and public challenges.
    pub fn into_fold_handle_and_challenges(self) -> (FoldHandle, akita_types::GroupFoldChallenges) {
        (self.fold_handle, self.challenges)
    }

    pub const fn challenges(&self) -> &akita_types::GroupFoldChallenges {
        &self.challenges
    }

    pub const fn fold_handle(&self) -> &FoldHandle {
        &self.fold_handle
    }
}

/// Public commitment and replacement private handles after commitment.
pub enum NextWitnessBindingMessage<F: Field> {
    OuterPayload(akita_types::RingVec<F>),
    TerminalInnerState(TerminalTFieldsMessage<F>),
}

/// Replacement handles and the message scheduled at the commitment transition.
pub struct WitnessCommitmentOutput<F: Field, WitnessHandle, MaterialHandle> {
    binding: NextWitnessBindingMessage<F>,
    witness_handle: WitnessHandle,
    commitment_material_handle: MaterialHandle,
}

impl<F: Field, WitnessHandle, MaterialHandle>
    WitnessCommitmentOutput<F, WitnessHandle, MaterialHandle>
{
    /// Construct a commitment lifecycle output.
    pub fn new(
        binding: NextWitnessBindingMessage<F>,
        witness_handle: WitnessHandle,
        commitment_material_handle: MaterialHandle,
    ) -> Self {
        Self {
            binding,
            witness_handle,
            commitment_material_handle,
        }
    }

    /// Scheduled outgoing binding; terminal state is released before challenges.
    pub fn binding(&self) -> &NextWitnessBindingMessage<F> {
        &self.binding
    }

    /// Consume into the public commitment and replacement private handles.
    pub fn into_commitment_parts(
        self,
    ) -> (NextWitnessBindingMessage<F>, WitnessHandle, MaterialHandle) {
        (
            self.binding,
            self.witness_handle,
            self.commitment_material_handle,
        )
    }
}

/// Consumer-owned relation handle paired with public geometry.
pub struct PreparedRelationHandle<RelationHandle> {
    relation_handle: RelationHandle,
    metadata: super::RelationWitnessMetadata,
}

impl<RelationHandle> PreparedRelationHandle<RelationHandle> {
    pub const fn new(
        relation_handle: RelationHandle,
        metadata: super::RelationWitnessMetadata,
    ) -> Self {
        Self {
            relation_handle,
            metadata,
        }
    }

    /// Public relation-witness geometry.
    pub const fn metadata(&self) -> super::RelationWitnessMetadata {
        self.metadata
    }

    /// Consume into the private relation handle.
    pub fn into_relation_handle(self) -> RelationHandle {
        self.relation_handle
    }

    pub fn into_parts(self) -> (RelationHandle, super::RelationWitnessMetadata) {
        (self.relation_handle, self.metadata)
    }
}

/// Canonical scheduled terminal commitment message.
pub struct TerminalTFieldsMessage<F: Field> {
    fields: akita_types::RingVec<F>,
}
impl<F: Field> TerminalTFieldsMessage<F> {
    pub fn from_row(row: &akita_types::RingVec<F>) -> Self {
        Self {
            fields: row.clone(),
        }
    }
    pub fn fields(&self) -> &[F] {
        self.fields.coeffs()
    }
}
