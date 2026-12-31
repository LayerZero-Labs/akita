//! Owning CPU execution backend for the Akita PCS.
//!
//! This crate owns prover-side polynomial backends, setup artifacts, recursive
//! witness construction, ring-switch handoff, and Akita-specific sumcheck
//! provers. Config and schedule policy live in `akita-config`.

pub(crate) mod arithmetic;
mod cache;
pub(crate) mod commitment;
#[cfg(feature = "projected-l2")]
pub(crate) mod huge_pages;
#[doc(hidden)]
pub mod kernels;
pub(crate) mod opaque;
mod portable_witness;
#[cfg(feature = "projected-l2")]
#[doc(hidden)]
pub mod projected_l2;
pub(crate) mod setup;
pub(crate) mod sources;
mod validation;
pub use portable_witness::{CompressionWitnessFragment, PortableWitnessPatch};

use akita_algebra::CyclotomicRing;
use akita_error::{checked, AkitaError};
use akita_types::RingVec;
use jolt_field::Field;

pub(crate) use akita_prover::protocol;
pub use commitment::{
    GroupContext, PortableCompressionOutput, PortableCompressionState, SetupPrefixProverRegistry,
    SetupPrefixSlot,
};
pub use opaque::standalone;
pub use opaque::{
    evaluate_root_polynomial, CpuBackend, CpuExportPacket, CpuImportPacket, CpuPacketDescriptor,
    CpuPacketSections, CpuStage2SessionHandle, PreparedCrtNttProfile, PreparedNttCacheMetric,
    RootPolyMeta, RootPolyShape, RootPolynomialEvaluator, SuccessorEncoding, SuccessorSection,
    SuccessorSectionDescriptor,
};
pub use opaque::{CommitOutput, CommitmentHandle, CpuSource, SourceHandle};
pub use setup::AkitaProverSetup;
pub use sources::{DensePoly, OneHotIndex, OneHotPoly, OneHotSource};

/// Extension contracts for application-owned CPU polynomial sources.
///
/// Sources imported through this module are still consumed and retained behind
/// the owning backend's opaque handles; only their source-specific streaming
/// kernels remain application-defined.
#[doc(hidden)]
#[allow(missing_docs)]
pub mod custom_source {
    pub use crate::arithmetic::{ComputeBackendSetup, CpuPreparedSetup};
    pub use crate::commitment::{
        cpu_external_inner_commitment_capability, cpu_external_inner_prepared_setup,
        AvailablePolynomialTypes, BackendKindId, CommitSourceClass, CommitSourceDescriptor,
        CommitmentSource, ExternalInnerCommitmentCapability, ExternalInnerCommitmentInput,
        ExternalInnerCommitmentOperation, ExternalOperationIdentity, PolynomialRepresentation,
        PolynomialTypeSelection, PreparedExternalInnerCommitment, SignedBlockDecoder, SignedBlocks,
    };
    pub use crate::opaque::{
        aggregate_decompose_fold_witnesses, CommitInnerPlan, CpuFoldResponses,
        DecomposeFoldBatchPlan, DecomposeFoldPlan, DecomposeFoldWitness, OpeningBatchKernel,
        OpeningFoldKernel, OpeningFoldOutput, OpeningFoldPlan,
        SubringCoefficientPackingBatchKernel, SubringCoefficientPackingPartials,
        SubringCoefficientPackingPlan,
    };
    pub use crate::sources::onehot::OneHotBatchView;
    pub use crate::sources::poly::{
        RootOpeningSource, RootPolyMeta, RootPolyShape, SourceCoefficients,
    };
    pub use crate::sources::poly_helpers::fill_rotated_challenge;
    pub use crate::sources::signed_blocks::SignedBlockPoly;
}

/// Arithmetic and sumcheck entry points for the crate's standalone benchmarks.
///
/// These exports are available with default features disabled, including in
/// the serial and parallel release Clippy lanes.
#[doc(hidden)]
pub mod benchmark_support {
    pub use crate::arithmetic::extension_opening_reduction::tensor_column_partials_from_base_evals;
    pub use crate::kernels::linear::{
        centered_quotient_rows_with_i16_tail, decompose_rows_i8_into,
        fused_split_eq_quotients_prover_bounds, mat_vec_mul_ntt_digits_i8,
        negate_binary_plane_or_zero, negate_binary_plane_or_zero_scalar, FusedQuotientRows,
    };
    #[cfg(feature = "binary")]
    pub use crate::kernels::trinomial_relation::TrinomialRelationQuotientBuilder;
    pub use crate::opaque::sumcheck::digit_range::LowBasisRangeCheckProver;
    pub use crate::opaque::sumcheck::relation_range_image::{
        DenseRelationWeights, PreparedProverLinearTerms, RelationRangeImageProver,
        RelationWeightOracle,
    };
    pub use crate::sources::onehot::column_sweep_ajtai_onehot_multi;
    pub use crate::sources::packed_digits::PackedSignedDigits;
    pub use crate::sources::poly_helpers::balanced_ring_decompose_fold_partitioned;
    pub use crate::sources::signed_blocks::{negate_binary_slice, negate_binary_slice_scalar};
    pub use crate::sources::witness_coeffs::WitnessCoeffs;
    pub use akita_algebra::ntt::{MontCoeff, NttPrime};
    pub use akita_algebra::{CrtNttParamSet, CyclotomicCrtNtt};
}

/// Prover faults for tests that show a false claim is refused.
///
/// With no fault set the prover is the honest one. Each fault has two scopes:
/// one leaves the prover's own comparison of the final claim on, and the one
/// whose name ends in `past_prover_check` passes it so that the proof reaches
/// a verifier. A build without the `false-claim-test-seam` feature holds none
/// of this outside the crate's own tests.
#[cfg(any(test, feature = "false-claim-test-seam"))]
#[doc(hidden)]
pub mod false_claim_test_seam {
    pub use crate::arithmetic::small_modulus_relation::commit_matrix_fault::{
        with_foreign_commit_matrix, with_foreign_commit_matrix_past_prover_check,
        with_other_commit_matrix, with_other_commit_matrix_past_prover_check,
    };
    pub use crate::arithmetic::small_modulus_relation::quotient_digit_fault::{
        with_false_quotient_digit, with_false_quotient_digit_past_prover_check, QuotientDigitFault,
    };
    pub use crate::sources::signed_blocks::signed_bound_fault::with_relaxed_signed_bound;
}

/// Prover-side output of the inner Ajtai commit step.
///
/// Ring dimension is stored by the single flat A-ring buffer. Public commit
/// parameters own the source-block and row boundaries.
pub(crate) fn typed_inner_rows<F: Field, const D: usize>(
    recomposed_inner_rows: Vec<Vec<CyclotomicRing<F, D>>>,
) -> Result<RingVec<F>, AkitaError> {
    let row_count = checked::sum(recomposed_inner_rows.iter().map(Vec::len))
        .ok_or_else(|| AkitaError::Internal("inner commitment row count overflow".into()))?;
    let coefficient_count = checked::product([row_count, D]).ok_or_else(|| {
        AkitaError::Internal("inner commitment coefficient count overflow".into())
    })?;
    let mut coefficients = Vec::with_capacity(coefficient_count);
    for block in recomposed_inner_rows {
        for row in block {
            coefficients.extend_from_slice(row.coefficients());
        }
    }
    RingVec::from_coeffs_with_ring_dim(coefficients, D)
}

#[cfg(test)]
mod tests;

#[cfg(feature = "binary")]
pub mod native_root;

#[cfg(feature = "binary")]
pub mod binary_root;
