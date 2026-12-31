use super::exact_i16::commit_rows_i16;
use super::{CpuBackend, CpuPreparedSetup};
use crate::commitment::{
    AcceptedReach, CommitSourceDescriptor, DenseCoefficientSource, DenseRepresentation, DenseType,
    OneHotIndexWidth, PolynomialRepresentation, PolynomialType, ResolvedCommitSource, SignedBlocks,
    SignedValues, UnitPositionSlice,
};
use crate::kernels::linear::{mat_vec_mul_ntt_blocks_i8, I8CommitPolicy};
use crate::opaque::CommitInnerPlan;
use crate::opaque::{commit_onehot_sources, OneHotSource};
use crate::sources::block_digits::{DigitShape, I16Rows, I8Rows, LiveRings};
use crate::sources::poly_helpers::SignedDigitBasis;
use crate::sources::signed_blocks::{Decoded, I16Slice, I32Slice, I8Slice, SignedBlockDigits};
use crate::sources::witness_coeffs::{CoeffKernel, CoeffView};
use crate::validation::signed_digit_kernel_for_setup;
use akita_algebra::ring::cyclotomic::BalancedDecomposePow2Params;
use akita_algebra::CyclotomicRing;
use akita_error::AkitaError;
use akita_params::{
    balanced_signed_digit_abs_bound, field_modulus, SignedDigitKernel, MAX_I16_LOG_BASIS,
};
use akita_types::RingVec;
use akita_types::{dense_i8_commit_prefers_exact, NttCacheKey, NttTransformDomain};
use jolt_field::solinas::parallel::*;
use jolt_field::{CanonicalEncoding, Field, Unreduced, WithCommitAccumulator};
use std::ops::Range;

/// Values, accepted interval and extrema of one signed-block source.
type SignedGroupSource<'a> = (SignedBlocks<'a>, AcceptedReach, (i64, i64));

/// Row scratch, in bytes, that the concurrently committed signed-block sources
/// of one group may hold.
const SIGNED_GROUP_SCRATCH_BYTES: usize = 1 << 30;

/// Signed-block sources of one group committed at a time. A source holds at
/// most one row scratch per live block: a carrier of at most two bytes and
/// two bytes per digit row, for every coefficient of the block.
fn concurrent_signed_sources(plan: CommitInnerPlan) -> usize {
    let coefficients = plan
        .num_live_blocks
        .saturating_mul(plan.num_positions_per_block)
        .saturating_mul(plan.ring_dimension);
    let coefficient_bytes = plan.num_digits_inner.saturating_mul(2).saturating_add(2);
    let source_bytes = coefficients.saturating_mul(coefficient_bytes).max(1);
    (SIGNED_GROUP_SCRATCH_BYTES / source_bytes).max(1)
}

#[allow(
    clippy::type_complexity,
    reason = "the returned tuple is taken apart by its callers"
)]
fn prepare_signed_block_geometry<const D: usize>(
    blocks: SignedBlocks<'_>,
    plan: CommitInnerPlan,
) -> Result<(Vec<Range<usize>>, DigitShape, usize, SignedDigitKernel), AkitaError> {
    if plan.ring_dimension != D || plan.num_positions_per_block == 0 {
        return Err(AkitaError::InvalidInput(
            "signed-block commitment geometry is invalid".into(),
        ));
    }
    let domain = akita_error::checked::pow2(blocks.num_vars())
        .ok_or_else(|| AkitaError::InvalidInput("signed-block ring extent is invalid".into()))?;
    let live_len = blocks.live_len();
    if live_len == 0 || live_len > domain {
        return Err(AkitaError::InvalidInput(
            "signed-block live prefix is invalid".into(),
        ));
    }
    let block_cells = D
        .checked_mul(plan.num_positions_per_block)
        .ok_or_else(|| AkitaError::InvalidInput("signed-block cell extent overflow".into()))?;
    if live_len < domain && !live_len.is_multiple_of(block_cells) {
        return Err(AkitaError::InvalidInput(format!(
            "signed-block live prefix must end on a whole block boundary: live={live_len}, block_cells={block_cells}"
        )));
    }
    let ring_count = akita_error::checked::div_ceil(live_len, D)
        .ok_or_else(|| AkitaError::InvalidInput("signed-block ring extent is invalid".into()))?;
    let block_ranges = (0..ring_count)
        .step_by(plan.num_positions_per_block)
        .map(|start| start..(start + plan.num_positions_per_block).min(ring_count))
        .collect::<Vec<_>>();
    if block_ranges.len() != plan.num_live_blocks {
        return Err(AkitaError::InvalidInput(
            "signed-block live block count disagrees with plan".into(),
        ));
    }
    let shape = DigitShape {
        num_digits: plan.num_digits_inner,
        log_basis: plan.log_basis_inner,
    };
    let row_width = akita_error::checked::product([
        ring_count.min(plan.num_positions_per_block),
        shape.num_digits,
    ])
    .ok_or_else(|| AkitaError::InvalidSetup("signed-block row width overflow".into()))?;
    let kernel = signed_digit_kernel_for_setup(shape.log_basis, "for dense commitment")?;
    Ok((block_ranges, shape, row_width, kernel))
}

impl<F: Field, E> CpuBackend<F, E> {
    /// Execute the standard CPU inner stage over request-compiled sources.
    ///
    /// Every source has the same request-compiled representation. Results
    /// remain in source order.
    pub(crate) fn commit_resolved_inner_host<const D: usize>(
        &self,
        prepared: &CpuPreparedSetup<F>,
        sources: &[ResolvedCommitSource<'_, F>],
        plan: CommitInnerPlan,
    ) -> Result<Vec<RingVec<F>>, AkitaError>
    where
        F: Field + CanonicalEncoding + Unreduced + WithCommitAccumulator,
    {
        if plan.ring_dimension != D || sources.is_empty() {
            return Err(AkitaError::Internal(
                "resolved CPU inner stage has invalid ring dispatch or an empty source group"
                    .into(),
            ));
        }

        for source in sources {
            source.validate_plan(&plan)?;
            if source.selected_type() != sources[0].selected_type() {
                return Err(AkitaError::Internal(
                    "CPU inner source group is not representation-homogeneous".into(),
                ));
            }
        }
        // Only signed-block sources have a small-modulus inner stage; every
        // other representation would commit under the field's matrix.
        if plan.inner_modulus != akita_params::InnerCommitModulus::Field
            && sources[0].selected_type() != Some(PolynomialType::Dense(DenseType::SignedBlocks))
        {
            return Err(AkitaError::InvalidInput(
                "small-modulus commitment requires signed-block sources".into(),
            ));
        }

        macro_rules! commit_onehot_group {
            ($variant:ident) => {{
                let group = sources
                    .iter()
                    .map(|source| {
                        let Some(PolynomialRepresentation::OneHot(onehot)) =
                            source.representation()
                        else {
                            return Err(AkitaError::Internal(
                                "compiled one-hot group contains another representation".into(),
                            ));
                        };
                        let UnitPositionSlice::$variant(positions) = onehot.positions else {
                            return Err(AkitaError::Internal(
                                "compiled one-hot group contains another index width".into(),
                            ));
                        };
                        Ok(OneHotSource {
                            indices: positions,
                            chunk_size: onehot.chunk_size,
                            num_vars: onehot.num_vars,
                        })
                    })
                    .collect::<Result<Vec<_>, AkitaError>>()?;
                commit_onehot_sources::<F, D, _, E>(self, prepared, &group, plan)
            }};
        }

        match sources[0].selected_type() {
            Some(PolynomialType::Dense(DenseType::Coefficients)) => sources
                .iter()
                .map(|source| {
                    let Some(PolynomialRepresentation::Dense(DenseRepresentation::Coefficients(
                        dense,
                    ))) = source.representation()
                    else {
                        return Err(AkitaError::Internal(
                            "compiled dense group contains another representation".into(),
                        ));
                    };
                    crate::typed_inner_rows(self.dense_coefficient_commit_rows::<D>(
                        prepared,
                        *dense,
                        source.descriptor(),
                        plan,
                    )?)
                })
                .collect(),
            Some(PolynomialType::Dense(DenseType::SignedBlocks)) => {
                self.commit_signed_block_group::<D>(prepared, sources, plan)
            }
            Some(PolynomialType::ShortNorm(_)) => sources
                .iter()
                .map(|source| {
                    let Some(PolynomialRepresentation::ShortNorm(short)) = source.representation()
                    else {
                        return Err(AkitaError::Internal(
                            "compiled short-norm group contains another representation".into(),
                        ));
                    };
                    crate::typed_inner_rows(short.coeffs().dispatch(
                        RecursiveWitnessCommitRows::<F, E, D> {
                            backend: self,
                            prepared,
                            physical_len: short.physical_coefficient_len(),
                            plan,
                        },
                    )?)
                })
                .collect(),
            Some(PolynomialType::OneHot(kind)) => match kind.index_width() {
                OneHotIndexWidth::U8 => commit_onehot_group!(U8),
                OneHotIndexWidth::U16 => commit_onehot_group!(U16),
                OneHotIndexWidth::U32 => commit_onehot_group!(U32),
                OneHotIndexWidth::Usize => commit_onehot_group!(Usize),
            },
            None => Err(AkitaError::Internal(
                "CPU standard inner stage cannot execute an external source path".into(),
            )),
        }
    }

    pub(crate) fn dense_coefficient_commit_rows<const D: usize>(
        &self,
        prepared: &CpuPreparedSetup<F>,
        source: &dyn DenseCoefficientSource<F>,
        descriptor: &CommitSourceDescriptor,
        plan: CommitInnerPlan,
    ) -> Result<Vec<Vec<CyclotomicRing<F, D>>>, AkitaError>
    where
        F: Field + CanonicalEncoding,
    {
        if plan.ring_dimension != D {
            return Err(AkitaError::Internal(
                "dense commitment plan disagrees with ring dispatch".into(),
            ));
        }
        let logical_len = akita_error::checked::pow2(descriptor.num_vars())
            .ok_or_else(|| AkitaError::InvalidInput("dense logical extent overflow".into()))?;
        let ring_count = akita_error::checked::div_ceil(logical_len, D)
            .ok_or_else(|| AkitaError::InvalidInput("dense ring extent is invalid".into()))?;
        let nonzero_rings = source.nonzero_coefficient_len().div_ceil(D).min(ring_count);
        let physical_len = akita_error::checked::product([nonzero_rings, D])
            .ok_or_else(|| AkitaError::InvalidInput("dense physical extent overflow".into()))?;
        let coefficients =
            source
                .coefficients()
                .get(..physical_len)
                .ok_or_else(|| AkitaError::InvalidSize {
                    expected: physical_len,
                    actual: source.coefficients().len(),
                })?;
        // SAFETY: `CyclotomicRing<F, D>` is transparent over `[F; D]`, and the
        // checked source prefix contains an integral number of D-sized rings.
        let rings = unsafe {
            std::slice::from_raw_parts(
                coefficients.as_ptr() as *const CyclotomicRing<F, D>,
                nonzero_rings,
            )
        };
        let block_ranges = (0..ring_count)
            .step_by(plan.num_positions_per_block)
            .map(|start| {
                start.min(nonzero_rings)..(start + plan.num_positions_per_block).min(nonzero_rings)
            })
            .collect::<Vec<_>>();
        if block_ranges.len() != plan.num_live_blocks {
            return Err(AkitaError::Internal(format!(
                "dense source produced {} live blocks, expected {}",
                block_ranges.len(),
                plan.num_live_blocks
            )));
        }
        let shape = DigitShape {
            num_digits: plan.num_digits_inner,
            log_basis: plan.log_basis_inner,
        };
        // The matrix's full input width, as the NTT cache planner keys it; a
        // source shorter than one block fills the rest with zero digits.
        let row_width = plan
            .num_positions_per_block
            .checked_mul(shape.num_digits)
            .ok_or_else(|| {
                AkitaError::InvalidSetup("dense coefficient row width overflow".into())
            })?;
        let signed_digit_kernel =
            signed_digit_kernel_for_setup(shape.log_basis, "for dense commitment")?;
        let params = BalancedDecomposePow2Params::new(shape.num_digits, shape.log_basis);
        let source = LiveRings {
            coeffs: &rings[..nonzero_rings],
            params: &params,
            basis: SignedDigitBasis::new(shape.log_basis)?,
        };
        self.commit_rows(
            prepared,
            plan.n_a,
            row_width,
            &source,
            &block_ranges,
            shape,
            signed_digit_kernel,
            false,
            I8CommitPolicy::Dense,
        )
    }

    /// Commit the signed-block sources of one group, in source order.
    ///
    /// The first source runs alone and builds the shared transform slot. The
    /// others run concurrently, in runs of [`concurrent_signed_sources`].
    fn commit_signed_block_group<const D: usize>(
        &self,
        prepared: &CpuPreparedSetup<F>,
        sources: &[ResolvedCommitSource<'_, F>],
        plan: CommitInnerPlan,
    ) -> Result<Vec<RingVec<F>>, AkitaError>
    where
        F: Field + CanonicalEncoding,
    {
        #[cfg(any(test, feature = "false-claim-test-seam"))]
        let plan =
            crate::arithmetic::small_modulus_relation::commit_matrix_fault::commit_plan(plan);
        // Extrema are read here: a source may fill its extrema cache with a
        // parallel scan, which must not start inside another source's task.
        let group = sources
            .iter()
            .map(|source| {
                let Some(PolynomialRepresentation::Dense(DenseRepresentation::SignedBlocks(
                    blocks,
                ))) = source.representation()
                else {
                    return Err(AkitaError::Internal(
                        "compiled signed-block group contains another representation".into(),
                    ));
                };
                let accepted = source.accepted.ok_or_else(|| {
                    AkitaError::InvalidInput(
                        "signed blocks require accepted coefficient bounds".into(),
                    )
                })?;
                Ok((*blocks, accepted, blocks.extrema()))
            })
            .collect::<Result<Vec<_>, AkitaError>>()?;
        let commit = |&(blocks, accepted, extrema): &SignedGroupSource<'_>| {
            self.signed_block_commit_ring_vec::<D>(prepared, blocks, accepted, extrema, plan)
        };
        let Some((first, rest)) = group.split_first() else {
            return Ok(Vec::new());
        };
        let mut images = Vec::with_capacity(group.len());
        images.push(commit(first)?);
        for run in rest.chunks(concurrent_signed_sources(plan)) {
            let committed = cfg_iter!(run)
                .map(commit)
                .collect::<Result<Vec<_>, AkitaError>>()?;
            images.extend(committed);
        }
        Ok(images)
    }

    fn signed_block_commit_ring_vec<const D: usize>(
        &self,
        prepared: &CpuPreparedSetup<F>,
        blocks: SignedBlocks<'_>,
        accepted: AcceptedReach,
        extrema: (i64, i64),
        plan: CommitInnerPlan,
    ) -> Result<RingVec<F>, AkitaError>
    where
        F: Field + CanonicalEncoding,
    {
        if let akita_params::InnerCommitModulus::SmallPrime(prime) = plan.inner_modulus {
            let (block_ranges, shape, _, kernel) =
                prepare_signed_block_geometry::<D>(blocks, plan)?;
            if kernel != SignedDigitKernel::I8 {
                return Err(AkitaError::InvalidSetup(
                    "small-modulus commitment requires the i8 digit kernel".into(),
                ));
            }
            let cols =
                akita_error::checked::product([plan.num_positions_per_block, shape.num_digits])
                    .ok_or_else(|| {
                        AkitaError::InvalidSetup("small-modulus matrix width overflow".into())
                    })?;
            let key = akita_params::SmallModulusMatrixKey {
                prime,
                ring_dimension: D,
                rows: plan.n_a,
                cols,
            };
            macro_rules! commit_small_modulus_ring_vec {
                ($storage:expr) => {{
                    let source = SignedBlockDigits::<F, _, D>::new_with_live_len(
                        $storage,
                        blocks.num_vars(),
                        blocks.len(),
                        blocks.live_len(),
                        Some(accepted),
                        Some(extrema),
                    )?;
                    prepared.with_single_prime_matrix::<D, _>(key, |matrix| {
                        crate::kernels::linear::single_prime_mat_vec_blocks_i8_ring_vec::<F, _, D>(
                            matrix,
                            &source,
                            &block_ranges,
                            shape,
                            I8CommitPolicy::Dense,
                        )
                    })
                }};
            }
            return match blocks.values {
                SignedValues::I8(values) => commit_small_modulus_ring_vec!(I8Slice(values)),
                SignedValues::I16(_) | SignedValues::I32(_) => Err(AkitaError::InvalidInput(
                    "small-modulus commitment does not support 16-bit or 32-bit signed blocks"
                        .into(),
                )),
                SignedValues::DecodedI8(decoder) => {
                    commit_small_modulus_ring_vec!(Decoded(decoder))
                }
            };
        }
        crate::typed_inner_rows(
            self.signed_block_commit_rows::<D>(prepared, blocks, accepted, extrema, plan)?,
        )
    }

    pub(crate) fn signed_block_commit_rows<const D: usize>(
        &self,
        prepared: &CpuPreparedSetup<F>,
        blocks: SignedBlocks<'_>,
        accepted: AcceptedReach,
        extrema: (i64, i64),
        plan: CommitInnerPlan,
    ) -> Result<Vec<Vec<CyclotomicRing<F, D>>>, AkitaError>
    where
        F: Field + CanonicalEncoding,
    {
        let (block_ranges, shape, row_width, kernel) =
            prepare_signed_block_geometry::<D>(blocks, plan)?;
        if let akita_params::InnerCommitModulus::SmallPrime(prime) = plan.inner_modulus {
            if kernel != SignedDigitKernel::I8 {
                return Err(AkitaError::InvalidSetup(
                    "small-modulus commitment requires the i8 digit kernel".into(),
                ));
            }
            // The matrix has the full inner width of the group, which may
            // exceed the row width of a source shorter than one block.
            let cols =
                akita_error::checked::product([plan.num_positions_per_block, shape.num_digits])
                    .ok_or_else(|| {
                        AkitaError::InvalidSetup("small-modulus matrix width overflow".into())
                    })?;
            let key = akita_params::SmallModulusMatrixKey {
                prime,
                ring_dimension: D,
                rows: plan.n_a,
                cols,
            };
            macro_rules! commit_small_modulus {
                ($storage:expr) => {{
                    let source = SignedBlockDigits::<F, _, D>::new_with_live_len(
                        $storage,
                        blocks.num_vars(),
                        blocks.len(),
                        blocks.live_len(),
                        Some(accepted),
                        Some(extrema),
                    )?;
                    prepared.with_single_prime_matrix::<D, _>(key, |matrix| {
                        crate::kernels::linear::single_prime_mat_vec_blocks_i8::<F, _, D>(
                            matrix,
                            &source,
                            &block_ranges,
                            shape,
                            I8CommitPolicy::Dense,
                        )
                    })
                }};
            }
            return match blocks.values {
                SignedValues::I8(values) => commit_small_modulus!(I8Slice(values)),
                SignedValues::I16(_) | SignedValues::I32(_) => Err(AkitaError::InvalidInput(
                    "small-modulus commitment does not support 16-bit or 32-bit signed blocks"
                        .into(),
                )),
                SignedValues::DecodedI8(decoder) => commit_small_modulus!(Decoded(decoder)),
            };
        }
        macro_rules! commit {
            ($storage:expr) => {{
                let source = SignedBlockDigits::<F, _, D>::new_with_live_len(
                    $storage,
                    blocks.num_vars(),
                    blocks.len(),
                    blocks.live_len(),
                    Some(accepted),
                    Some(extrema),
                )?;
                self.commit_rows(
                    prepared,
                    plan.n_a,
                    row_width,
                    &source,
                    &block_ranges,
                    shape,
                    kernel,
                    true,
                    I8CommitPolicy::Dense,
                )
            }};
        }
        match blocks.values {
            SignedValues::I8(values) => commit!(I8Slice(values)),
            SignedValues::I16(values) => commit!(I16Slice(values)),
            SignedValues::I32(values) => commit!(I32Slice(values)),
            SignedValues::DecodedI8(decoder) => commit!(Decoded(decoder)),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn commit_rows<S, const D: usize>(
        &self,
        prepared: &CpuPreparedSetup<F>,
        n_a: usize,
        row_width: usize,
        source: &S,
        block_ranges: &[Range<usize>],
        shape: DigitShape,
        signed_digit_kernel: SignedDigitKernel,
        check_zero: bool,
        policy: I8CommitPolicy,
    ) -> Result<Vec<Vec<CyclotomicRing<F, D>>>, AkitaError>
    where
        F: Field + CanonicalEncoding,
        S: I8Rows<D> + I16Rows<D>,
    {
        let use_exact = matches!(policy, I8CommitPolicy::Dense)
            && signed_digit_kernel == SignedDigitKernel::I8
            && dense_i8_exact_preferred::<F, D>(n_a, row_width, shape.log_basis)?;
        if signed_digit_kernel == SignedDigitKernel::I16 || use_exact {
            commit_rows_i16(prepared, n_a, row_width, source, block_ranges, shape)
        } else {
            prepared.with_shared_ntt::<D, _>(
                NttCacheKey::from_matrix_shape(D, n_a, row_width, NttTransformDomain::Negacyclic)?,
                |ntt| {
                    mat_vec_mul_ntt_blocks_i8::<F, S, D>(
                        ntt,
                        n_a,
                        row_width,
                        source,
                        block_ranges,
                        shape,
                        check_zero,
                        policy,
                    )
                },
            )
        }
    }

    /// The inner commitment rows of a recursive witness whose `coeffs` are
    /// zero-padded to `physical_len` coefficients.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn recursive_witness_commit_rows<const D: usize>(
        &self,
        prepared: &CpuPreparedSetup<F>,
        coeffs: impl CoeffView,
        physical_len: usize,
        n_rows: usize,
        num_positions_per_block: usize,
        num_live_blocks: usize,
        num_digits_inner: usize,
        log_basis_inner: u32,
    ) -> Result<Vec<Vec<CyclotomicRing<F, D>>>, AkitaError>
    where
        F: Field + CanonicalEncoding,
    {
        let row_width = num_positions_per_block
            .checked_mul(num_digits_inner)
            .ok_or_else(|| AkitaError::InvalidSetup("recursive A width overflow".into()))?;
        let minimum_ring_elems = num_live_blocks
            .saturating_sub(1)
            .checked_mul(num_positions_per_block)
            .and_then(|prefix| prefix.checked_add(1))
            .ok_or_else(|| {
                AkitaError::InvalidSetup("recursive witness block extent overflow".into())
            })?;
        let ring_elems = physical_len / D;
        if num_live_blocks == 0 || ring_elems < minimum_ring_elems {
            return Err(AkitaError::InvalidSetup(
                "recursive witness does not cover its live blocks".into(),
            ));
        }
        let signed_digit_kernel =
            signed_digit_kernel_for_setup(log_basis_inner, "for recursive witness commitment")?;
        let block_ranges = (0..num_live_blocks)
            .map(|block| {
                let start = block * num_positions_per_block;
                let live = (ring_elems - start).min(num_positions_per_block);
                start..start + live
            })
            .collect::<Vec<_>>();
        let shape = DigitShape {
            num_digits: num_digits_inner,
            log_basis: log_basis_inner,
        };
        let _span = tracing::info_span!(
            "recursive_witness_commit_rows",
            ring_dimension = D,
            n_rows,
            row_width,
            ring_elems,
            num_digits_inner,
            log_basis_inner,
        )
        .entered();
        if num_digits_inner == 1 {
            let extrema = coeffs.extrema();
            let raw = !extrema.fits_balanced_log_basis(log_basis_inner);
            // One inner digit commits each cell as it is. Cells past both the
            // inner basis and a signed byte take the exact 16-bit product at
            // the basis whose balanced range is all of `i16`; the prover
            // admission bounds that product by `WitnessCoeffBound::raw_commit_abs`.
            let (shape, signed_digit_kernel) = if raw && !extrema.fits_packed() {
                let shape = DigitShape {
                    num_digits: 1,
                    log_basis: MAX_I16_LOG_BASIS,
                };
                (shape, SignedDigitKernel::I16)
            } else {
                (shape, signed_digit_kernel)
            };
            self.commit_rows(
                prepared,
                n_rows,
                row_width,
                &coeffs.block_digits::<D>(ring_elems)?,
                &block_ranges,
                shape,
                signed_digit_kernel,
                true,
                I8CommitPolicy::Recursive { raw },
            )
        } else {
            if !coeffs
                .extrema()
                .fits_balanced_digits(log_basis_inner, num_digits_inner)
            {
                return Err(AkitaError::UnsupportedSchedule(format!(
                    "recursive witness cells leave the range of {num_digits_inner} balanced \
                     inner digits of radix 2^{log_basis_inner}"
                )));
            }
            let source = coeffs.decomposed_digits::<F, D>(
                ring_elems,
                BalancedDecomposePow2Params::new(num_digits_inner, log_basis_inner),
            )?;
            self.commit_rows(
                prepared,
                n_rows,
                row_width,
                &source,
                &block_ranges,
                shape,
                signed_digit_kernel,
                true,
                I8CommitPolicy::Recursive { raw: false },
            )
        }
    }
}

/// [`CpuBackend::recursive_witness_commit_rows`] over a short-norm source's
/// store.
pub(crate) struct RecursiveWitnessCommitRows<'a, F: Field, E, const D: usize> {
    pub(crate) backend: &'a CpuBackend<F, E>,
    pub(crate) prepared: &'a CpuPreparedSetup<F>,
    pub(crate) physical_len: usize,
    pub(crate) plan: CommitInnerPlan,
}

impl<F: Field + CanonicalEncoding, E, const D: usize> CoeffKernel
    for RecursiveWitnessCommitRows<'_, F, E, D>
{
    type Output = Result<Vec<Vec<CyclotomicRing<F, D>>>, AkitaError>;

    fn run<S: CoeffView>(self, view: S) -> Self::Output {
        self.backend.recursive_witness_commit_rows::<D>(
            self.prepared,
            view,
            self.physical_len,
            self.plan.n_a,
            self.plan.num_positions_per_block,
            self.plan.num_live_blocks,
            self.plan.num_digits_inner,
            self.plan.log_basis_inner,
        )
    }
}

fn dense_i8_exact_preferred<F: Field + CanonicalEncoding, const D: usize>(
    rows: usize,
    row_width: usize,
    log_basis: u32,
) -> Result<bool, AkitaError> {
    let rhs_abs_bound = balanced_signed_digit_abs_bound(log_basis)
        .ok_or_else(|| AkitaError::InvalidSetup("invalid signed digit basis".into()))?;
    Ok(dense_i8_commit_prefers_exact(
        field_modulus::<F>()?,
        D,
        rows,
        row_width,
        rhs_abs_bound,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::commitment::SignedBlockDecoder;
    use akita_params::sis::{SmallCommitPrime, SmallModulusMatrixKey};
    use akita_params::{InnerCommitModulus, SetupMatrixCapacity};
    use akita_serialization::AkitaSerialize;
    use jolt_field::{Ext2, Prime64Offset59};

    type F = Prime64Offset59;
    type E = Ext2<F>;

    struct SliceDecoder<'a>(&'a [i8]);

    impl SignedBlockDecoder for SliceDecoder<'_> {
        fn decode_i8(&self, start: usize, out: &mut [i8]) {
            out.copy_from_slice(&self.0[start..start + out.len()]);
        }
    }

    fn serialize_blocks<const D: usize>(blocks: &[Vec<CyclotomicRing<F, D>>]) -> Vec<u8> {
        let mut bytes = Vec::new();
        for block in blocks {
            for ring in block {
                for coeff in ring.coefficients() {
                    coeff.serialize_compressed(&mut bytes).unwrap();
                }
            }
        }
        bytes
    }

    #[test]
    fn live_prefix_kernel_matches_zero_padded_twin_for_i8_i16_and_decoder() {
        const D: usize = 64;
        let num_vars = 10; // 1024 coeffs = 16 rings = 4 blocks of 4 rings
        let positions_per_block = 4;
        let live_blocks = 3;
        let live_len = live_blocks * positions_per_block * D; // 768
        let full_len = 1usize << num_vars; // 1024

        let prime = SmallCommitPrime::try_new(8_404_993).unwrap();
        let sm_key = SmallModulusMatrixKey::new(prime, D, 4, positions_per_block);
        let mut setup = crate::AkitaProverSetup::<F>::generate_with_capacity(
            num_vars,
            4,
            SetupMatrixCapacity {
                num_field_elements: 4 * positions_per_block * D * 4,
            },
        )
        .unwrap();
        std::sync::Arc::make_mut(&mut setup.expanded)
            .set_small_modulus_matrices(&[sm_key])
            .unwrap();
        let backend = CpuBackend::<F, E>::new(setup.expanded.clone()).unwrap();
        let prepared = backend.prepared().unwrap();

        let live_i8: Vec<i8> = (0..live_len).map(|i| ((i * 7) % 5) as i8 - 2).collect();
        let mut padded_i8 = vec![0_i8; full_len];
        padded_i8[..live_len].copy_from_slice(&live_i8);

        let live_i16: Vec<i16> = (0..live_len).map(|i| ((i * 11) % 7) as i16 - 3).collect();
        let mut padded_i16 = vec![0_i16; full_len];
        padded_i16[..live_len].copy_from_slice(&live_i16);

        let modulus = field_modulus::<F>().unwrap();
        let accepted = AcceptedReach {
            modulus,
            centering_threshold: modulus / 2,
            negative_abs: Some(4),
            positive: Some(3),
        };

        for inner_modulus in [
            InnerCommitModulus::Field,
            InnerCommitModulus::SmallPrime(prime),
        ] {
            let live_plan = CommitInnerPlan {
                ring_dimension: D,
                num_live_blocks: live_blocks,
                n_a: 4,
                num_positions_per_block: positions_per_block,
                num_digits_inner: 1,
                log_basis_inner: 3,
                inner_modulus,
            };
            let full_plan = CommitInnerPlan {
                num_live_blocks: 4,
                ..live_plan
            };

            // i8 carrier
            let live_blocks_i8 =
                SignedBlocks::i8_live_prefix(&live_i8, live_len, num_vars).unwrap();
            let full_blocks_i8 = SignedBlocks::i8(&padded_i8, num_vars).unwrap();
            let live_out = backend
                .signed_block_commit_rows::<D>(
                    prepared,
                    live_blocks_i8,
                    accepted,
                    (-2, 2),
                    live_plan,
                )
                .unwrap();
            let full_out = backend
                .signed_block_commit_rows::<D>(
                    prepared,
                    full_blocks_i8,
                    accepted,
                    (-2, 2),
                    full_plan,
                )
                .unwrap();
            assert_eq!(live_out.len(), live_blocks);
            assert_eq!(
                serialize_blocks(&live_out),
                serialize_blocks(&full_out[..live_blocks]),
                "i8 live-prefix commitment bytes must equal zero-padded full-domain twin ({inner_modulus:?})"
            );
            assert!(
                full_out[live_blocks..]
                    .iter()
                    .flatten()
                    .all(|ring| *ring == CyclotomicRing::<F, D>::zero()),
                "absent blocks in zero-padded twin must commit to zero"
            );

            // decoded_i8 carrier
            let dec_live = SliceDecoder(&live_i8);
            let dec_full = SliceDecoder(&padded_i8);
            let live_dec =
                SignedBlocks::decoded_i8_live_prefix(&dec_live, live_len, live_len, num_vars)
                    .unwrap();
            let full_dec = SignedBlocks::decoded_i8(&dec_full, full_len, num_vars).unwrap();
            let live_dec_out = backend
                .signed_block_commit_rows::<D>(prepared, live_dec, accepted, (-2, 2), live_plan)
                .unwrap();
            let full_dec_out = backend
                .signed_block_commit_rows::<D>(prepared, full_dec, accepted, (-2, 2), full_plan)
                .unwrap();
            assert_eq!(
                serialize_blocks(&live_dec_out),
                serialize_blocks(&full_dec_out[..live_blocks]),
                "decoded_i8 live-prefix commitment bytes must equal zero-padded twin ({inner_modulus:?})"
            );
            assert_eq!(serialize_blocks(&live_dec_out), serialize_blocks(&live_out));

            // i16 carrier (field modulus)
            if matches!(inner_modulus, InnerCommitModulus::Field) {
                let live_i16_blocks =
                    SignedBlocks::i16_live_prefix(&live_i16, live_len, num_vars).unwrap();
                let full_i16_blocks = SignedBlocks::i16(&padded_i16, num_vars).unwrap();
                let live_i16_out = backend
                    .signed_block_commit_rows::<D>(
                        prepared,
                        live_i16_blocks,
                        accepted,
                        (-3, 3),
                        live_plan,
                    )
                    .unwrap();
                let full_i16_out = backend
                    .signed_block_commit_rows::<D>(
                        prepared,
                        full_i16_blocks,
                        accepted,
                        (-3, 3),
                        full_plan,
                    )
                    .unwrap();
                assert_eq!(
                    serialize_blocks(&live_i16_out),
                    serialize_blocks(&full_i16_out[..live_blocks]),
                    "i16 live-prefix commitment bytes must equal zero-padded twin"
                );
                assert!(full_i16_out[live_blocks..]
                    .iter()
                    .flatten()
                    .all(|ring| *ring == CyclotomicRing::<F, D>::zero()));
            }
        }

        // Partial blocks (ragged last block, non-ring-multiple, single partial block) are refused.
        let ragged_plan = CommitInnerPlan {
            ring_dimension: D,
            num_live_blocks: 4,
            n_a: 4,
            num_positions_per_block: positions_per_block,
            num_digits_inner: 1,
            log_basis_inner: 3,
            inner_modulus: InnerCommitModulus::Field,
        };
        let ragged_blocks = SignedBlocks::i8_live_prefix(&padded_i8, 13 * D, num_vars).unwrap();
        let err = backend
            .signed_block_commit_rows::<D>(prepared, ragged_blocks, accepted, (-2, 2), ragged_plan)
            .unwrap_err();
        assert!(
            matches!(err, AkitaError::InvalidInput(ref msg) if msg.contains("whole block boundary")),
            "unexpected error for ragged last block: {err:?}"
        );

        let unaligned_blocks =
            SignedBlocks::i8_live_prefix(&padded_i8, 12 * D + 17, num_vars).unwrap();
        let err = backend
            .signed_block_commit_rows::<D>(
                prepared,
                unaligned_blocks,
                accepted,
                (-2, 2),
                ragged_plan,
            )
            .unwrap_err();
        assert!(
            matches!(err, AkitaError::InvalidInput(ref msg) if msg.contains("whole block boundary")),
            "unexpected error for non-ring-multiple live_len: {err:?}"
        );
        let digits_err = SignedBlockDigits::<F, _, D>::new_with_live_len(
            I8Slice(&padded_i8[..12 * D + 17]),
            num_vars,
            12 * D + 17,
            12 * D + 17,
            Some(accepted),
            Some((-2, 2)),
        )
        .err()
        .expect("SignedBlockDigits must refuse non-ring-multiple partial live_len");
        assert!(
            matches!(digits_err, AkitaError::InvalidInput(ref msg) if msg.contains("ring dimension")),
            "unexpected SignedBlockDigits error: {digits_err:?}"
        );

        let single_partial_plan = CommitInnerPlan {
            ring_dimension: D,
            num_live_blocks: 1,
            n_a: 4,
            num_positions_per_block: 16,
            num_digits_inner: 1,
            log_basis_inner: 3,
            inner_modulus: InnerCommitModulus::Field,
        };
        let single_partial =
            SignedBlocks::i8_live_prefix(&padded_i8[..9 * D], 9 * D, num_vars).unwrap();
        let err = backend
            .signed_block_commit_rows::<D>(
                prepared,
                single_partial,
                accepted,
                (-2, 2),
                single_partial_plan,
            )
            .unwrap_err();
        assert!(
            matches!(err, AkitaError::InvalidInput(ref msg) if msg.contains("whole block boundary")),
            "unexpected error for single partial block: {err:?}"
        );
    }
}
