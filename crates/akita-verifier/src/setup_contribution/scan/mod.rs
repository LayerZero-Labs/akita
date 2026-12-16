mod group;
#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
mod paired;
mod reduced;
#[path = "../small_modulus_scan.rs"]
mod small_modulus_scan;

use super::*;
use akita_algebra::cfg_try_fold_reduce;
use akita_algebra::ring::scalar_powers;
use akita_algebra::row_batch::WeightedRowBatch;
use group::evaluate_base_ring_direct;
use reduced::evaluate_groups_reduced;

enum DirectScanKernel<'a, E: Field> {
    LiftedPower {
        base_powers: &'a [E],
        projections: &'a [[RoleProjection<E>; 3]],
        weights: &'a [DirectScanWeights<E>],
    },
    ReducedEvaluation {
        weights: &'a [ReducedDirectScanWeights<E>],
    },
}

impl<E: Field> DirectScan<E> {
    /// Evaluate the setup contribution by scanning the packed setup with the
    /// weights and partition prepared in this scan.
    ///
    /// # Errors
    ///
    /// Returns an error if the shared setup matrix is too small for this
    /// scan's plan.
    pub fn evaluate_direct<F>(&self, setup: &AkitaExpandedSetup<F>) -> Result<E, AkitaError>
    where
        F: Field + CanonicalEncoding,
        E: ExtField<F> + MulBaseUnreduced<F>,
    {
        if self.has_small_modulus_group() {
            return self.evaluate_direct_with_small_modulus::<F>(setup);
        }
        let plan = &self.plan;
        match &self.mode {
            DirectScanMode::Lifted { alpha, groups } => {
                let geometry = plan.projection_geometry();
                let alpha_pows_a = scalar_powers(*alpha, geometry.role_dims().d_a());
                let alpha_pows_b = scalar_powers(*alpha, geometry.role_dims().d_b());
                let alpha_pows_d = scalar_powers(*alpha, geometry.role_dims().d_d());
                evaluate_role_dims_direct(
                    plan,
                    setup,
                    &alpha_pows_a,
                    &alpha_pows_b,
                    &alpha_pows_d,
                    groups,
                    &self.partitions,
                )
            }
            DirectScanMode::Reduced { groups, .. } => {
                evaluate_reduced_direct(plan, setup, groups, &self.partitions)
            }
        }
    }
    /// Shared-matrix base-ring footprint read by this direct scan. Excludes
    /// small-modulus inner A matrices, which live in separate
    /// `SmallModulusMatrix` instances.
    #[cfg(test)]
    pub(crate) fn shared_required_field_len(&self) -> Result<usize, AkitaError> {
        shared_direct_required_rings(&self.plan)?
            .checked_mul(self.plan.projection_geometry().base_ring_dim())
            .ok_or_else(|| AkitaError::InvalidSetup("setup extent overflow".into()))
    }
}

pub(super) fn shared_direct_required_rings<E: Field>(
    plan: &SetupContributionPlan<E>,
) -> Result<usize, AkitaError> {
    let mut required = 0usize;
    for group in plan.groups() {
        let d_req = checked::product([plan.d_rows(), plan.d_physical_cols(), group.d_ratio()])
            .ok_or_else(|| AkitaError::InvalidSetup("setup D footprint overflow".into()))?;
        let b_req = group
            .physical_b()
            .physical_footprint()?
            .checked_mul(group.b_ratio())
            .ok_or_else(|| AkitaError::InvalidSetup("setup B footprint overflow".into()))?;
        let a_req = if group.small_modulus().is_some() {
            0
        } else {
            checked::product([group.n_a(), group.z_cols(), group.a_ratio()])
                .ok_or_else(|| AkitaError::InvalidSetup("setup A footprint overflow".into()))?
        };
        required = required.max(d_req).max(b_req).max(a_req);
    }
    if required == 0 {
        return Err(AkitaError::InvalidSetup(
            "setup projection requires a non-empty footprint".into(),
        ));
    }
    Ok(required)
}

pub(super) fn ensure_partitions_fit_required<E>(
    partitions: &[GroupScanPartition<E>],
    required: usize,
) -> Result<(), AkitaError> {
    for partition in partitions {
        if partition.required > required
            || partition
                .segments
                .iter()
                .any(|segment| segment.lo > segment.hi || segment.hi > required)
        {
            return Err(AkitaError::InvalidSetup(
                "setup scan segment exceeds shared matrix footprint".into(),
            ));
        }
    }
    Ok(())
}

fn evaluate_reduced_direct<F, E>(
    plan: &SetupContributionPlan<E>,
    setup: &AkitaExpandedSetup<F>,
    weights: &[ReducedDirectScanWeights<E>],
    partitions: &[GroupScanPartition<E>],
) -> Result<E, AkitaError>
where
    F: Field + CanonicalEncoding,
    E: ExtField<F> + MulBaseUnreduced<F>,
{
    let base_d = plan.projection_geometry().base_ring_dim();
    dispatch_for_field!(
        ProtocolDispatchSlot::Role(RingRole::Opening),
        F,
        base_d,
        |BASE_D| {
            evaluate_direct_typed::<F, _, BASE_D>(
                plan,
                setup,
                DirectScanKernel::ReducedEvaluation { weights },
                partitions,
            )
        }
    )
}

fn evaluate_role_dims_direct<F, E>(
    plan: &SetupContributionPlan<E>,
    setup: &AkitaExpandedSetup<F>,
    alpha_pows_a: &[E],
    alpha_pows_b: &[E],
    alpha_pows_d: &[E],
    weights: &[DirectScanWeights<E>],
    partitions: &[GroupScanPartition<E>],
) -> Result<E, AkitaError>
where
    F: Field + CanonicalEncoding,
    E: ExtField<F> + MulBaseUnreduced<F>,
{
    let geometry = plan.projection_geometry();
    geometry.validate_alpha_power_lengths(
        alpha_pows_a.len(),
        alpha_pows_b.len(),
        alpha_pows_d.len(),
    )?;
    let base_d = geometry.base_ring_dim();
    let alpha = *alpha_pows_a.get(1).ok_or(AkitaError::InvalidProof)?;
    let base_pows_storage;
    let base_pows = if alpha_pows_a.len() == base_d {
        alpha_pows_a
    } else if alpha_pows_b.len() == base_d {
        alpha_pows_b
    } else if alpha_pows_d.len() == base_d {
        alpha_pows_d
    } else {
        base_pows_storage = scalar_powers(alpha, base_d);
        &base_pows_storage
    };
    let build_root_projection = |role: &'static str, powers: &[E], ratio: usize| {
        role_projection(powers, base_pows, ratio).ok_or_else(|| {
            AkitaError::InvalidSetup(format!(
                "{role} alpha powers do not decompose over the shared setup base"
            ))
        })
    };
    let root_projections = [
        build_root_projection("A", alpha_pows_a, geometry.a_ratio())?,
        build_root_projection("B", alpha_pows_b, geometry.b_ratio())?,
        build_root_projection("D", alpha_pows_d, geometry.d_ratio())?,
    ];
    let projections = if matches!(plan.groups(), [only] if only.role_dims() == geometry.role_dims())
    {
        vec![root_projections]
    } else {
        plan.groups()
            .iter()
            .map(|group| {
                let build = |role: &'static str, dimension: usize, ratio: usize| {
                    let powers = scalar_powers(alpha, dimension);
                    role_projection(&powers, base_pows, ratio).ok_or_else(|| {
                        AkitaError::InvalidSetup(format!(
                            "{role} alpha powers do not decompose over the shared setup base"
                        ))
                    })
                };
                Ok([
                    build("A", group.role_dims().d_a(), group.a_ratio())?,
                    build("B", group.role_dims().d_b(), group.b_ratio())?,
                    build("D", group.role_dims().d_d(), group.d_ratio())?,
                ])
            })
            .collect::<Result<Vec<_>, AkitaError>>()?
    };

    dispatch_for_field!(
        ProtocolDispatchSlot::Role(RingRole::Opening),
        F,
        base_d,
        |BASE_D| {
            evaluate_direct_typed::<F, _, BASE_D>(
                plan,
                setup,
                DirectScanKernel::LiftedPower {
                    base_powers: base_pows,
                    projections: &projections,
                    weights,
                },
                partitions,
            )
        }
    )
}

fn evaluate_direct_typed<F, E, const BASE_D: usize>(
    plan: &SetupContributionPlan<E>,
    setup: &AkitaExpandedSetup<F>,
    kernel: DirectScanKernel<'_, E>,
    partitions: &[GroupScanPartition<E>],
) -> Result<E, AkitaError>
where
    F: Field + CanonicalEncoding,
    E: ExtField<F> + MulBaseUnreduced<F>,
{
    let required = shared_direct_required_rings(plan)?;
    ensure_partitions_fit_required(partitions, required)?;
    let fused_groups = plan.groups().len() > 1;
    let reduced_evaluation = matches!(&kernel, DirectScanKernel::ReducedEvaluation { .. });
    let logical_group_rings = partitions.iter().fold(0usize, |sum, partition| {
        sum.saturating_add(partition.required)
    });
    let physical_ring_evaluations = if fused_groups || reduced_evaluation {
        required
    } else {
        logical_group_rings
    };
    let jobs = if fused_groups || reduced_evaluation {
        required.div_ceil(super::segments::SETUP_SCAN_JOB_RINGS)
    } else {
        partitions
            .iter()
            .map(|partition| partition.segments.len())
            .sum::<usize>()
    };
    let _span = tracing::info_span!(
        "setup_contribution_scan",
        required,
        groups = plan.groups().len(),
        logical_group_rings,
        physical_ring_evaluations,
        jobs,
        fused_groups,
        reduced_evaluation,
        base_d = BASE_D,
        final_a_ratio = plan.projection_geometry().a_ratio(),
        final_b_ratio = plan.projection_geometry().b_ratio(),
        final_d_ratio = plan.projection_geometry().d_ratio()
    )
    .entered();
    let materialized_rings = setup.shared_matrix().num_field_elements() / BASE_D;
    let capacity_rings = setup.shared_matrix_capacity() / BASE_D;
    if plan.projection_geometry().base_ring_dim() != BASE_D || required > capacity_rings {
        return Err(AkitaError::InvalidSetup(
            "shared matrix is too small for selected verifier layout".into(),
        ));
    }
    if required > materialized_rings {
        return match kernel {
            DirectScanKernel::LiftedPower {
                base_powers,
                projections,
                weights,
            } => {
                if base_powers.len() != BASE_D {
                    return Err(AkitaError::InvalidSize {
                        expected: BASE_D,
                        actual: base_powers.len(),
                    });
                }
                evaluate_groups_fused_streaming::<F, _, BASE_D>(
                    plan,
                    setup,
                    materialized_rings,
                    required,
                    base_powers,
                    projections,
                    weights,
                    partitions,
                )
            }
            DirectScanKernel::ReducedEvaluation { weights } => {
                let required_fields = required
                    .checked_mul(BASE_D)
                    .ok_or_else(|| AkitaError::InvalidSetup("setup extent overflow".into()))?;
                let derived = akita_types::derive_public_matrix_prefix::<F>(
                    required_fields,
                    &setup.descriptor().setup_seed,
                );
                let setup_view = derived.ring_view::<BASE_D>(1, required)?;
                evaluate_groups_reduced(plan, &setup_view, required, weights, partitions)
            }
        };
    }
    // The scan reads only the `required` leading rings.
    let setup_view = setup.shared_matrix().ring_view::<BASE_D>(1, required)?;
    let (base_powers, projections, weights) = match kernel {
        DirectScanKernel::LiftedPower {
            base_powers,
            projections,
            weights,
        } => (base_powers, projections, weights),
        DirectScanKernel::ReducedEvaluation { weights } => {
            return evaluate_groups_reduced(plan, &setup_view, required, weights, partitions);
        }
    };
    if base_powers.len() != BASE_D {
        return Err(AkitaError::InvalidSize {
            expected: BASE_D,
            actual: base_powers.len(),
        });
    }
    if fused_groups {
        return evaluate_groups_fused::<F, _, BASE_D>(
            plan,
            &setup_view,
            required,
            base_powers,
            projections,
            weights,
            partitions,
        );
    }
    if partitions.len() != plan.groups().len() || weights.len() != plan.groups().len() {
        return Err(AkitaError::InvalidSetup(
            "cached setup scan geometry is malformed".into(),
        ));
    }
    let mut acc = E::zero();
    for (((group, projection), weights), partition) in plan
        .groups()
        .iter()
        .zip(projections)
        .zip(weights)
        .zip(partitions)
    {
        acc += evaluate_base_ring_direct::<F, _, BASE_D>(
            group,
            &setup_view,
            weights,
            partition,
            base_powers,
            plan.d_weights(),
            &projection[0],
            &projection[1],
            &projection[2],
            plan.d_rows(),
            plan.d_physical_cols(),
        )?;
    }
    Ok(acc)
}

#[allow(clippy::too_many_arguments)]
fn evaluate_groups_fused<F, E, const BASE_D: usize>(
    plan: &SetupContributionPlan<E>,
    setup_view: &RingMatrixView<'_, F, BASE_D>,
    required: usize,
    base_pows: &[E],
    projections: &[[RoleProjection<E>; 3]],
    direct_weights: &[DirectScanWeights<E>],
    partitions: &[GroupScanPartition<E>],
) -> Result<E, AkitaError>
where
    F: Field,
    E: ExtField<F> + MulBaseUnreduced<F>,
{
    let setup_flat = setup_view.as_slice();
    if plan.d_weights().len() != plan.d_rows()
        || direct_weights.len() != plan.groups().len()
        || partitions.len() != plan.groups().len()
    {
        return Err(AkitaError::InvalidSetup(
            "cached setup scan geometry is malformed".into(),
        ));
    }
    ensure_partitions_fit_required(partitions, required)?;
    let job_rings = super::segments::SETUP_SCAN_JOB_RINGS;
    let num_jobs = required.div_ceil(job_rings);
    cfg_try_fold_reduce!(
        0..num_jobs,
        E::zero,
        |acc, job| {
            let lo = job.checked_mul(job_rings).ok_or(AkitaError::InvalidProof)?;
            let hi = lo.saturating_add(job_rings).min(required);
            let setup = setup_flat.get(lo..hi).ok_or(AkitaError::InvalidProof)?;
            let mut weights = vec![E::zero(); setup.len()];
            for ((projection, direct), partition) in
                projections.iter().zip(direct_weights).zip(partitions)
            {
                let (e_eq_slice, t_eq_slice, z_eq_slice) =
                    (&direct.e[..], &direct.t[..], &direct.z[..]);
                let segments = &partition.segments;
                let first = segments.partition_point(|segment| segment.hi <= lo);
                for segment in segments.iter().skip(first) {
                    if segment.lo >= hi {
                        break;
                    }
                    let overlap = segment.lo.max(lo)..segment.hi.min(hi);
                    let weight_start = overlap
                        .start
                        .checked_sub(lo)
                        .ok_or(AkitaError::InvalidProof)?;
                    dispatch_segment_roles!(segment, Ok(()), |HAS_D, HAS_B, HAS_A| {
                        for_each_base_ring_segment_weight_typed::<E, HAS_D, HAS_B, HAS_A>(
                            overlap,
                            segment,
                            e_eq_slice,
                            t_eq_slice,
                            z_eq_slice,
                            &projection[2],
                            &projection[1],
                            &projection[0],
                            |offset, weight| {
                                let slot = weight_start
                                    .checked_add(offset)
                                    .and_then(|index| weights.get_mut(index))
                                    .ok_or(AkitaError::InvalidProof)?;
                                *slot += weight;
                                Ok(())
                            },
                        )
                    })?;
                }
            }
            // Rows with a zero weight contribute nothing; the rest go
            // through the shared-powers kernel in bounded batches.
            let mut batch = WeightedRowBatch::new(base_pows);
            for (ring, weight) in setup.iter().zip(weights) {
                if !weight.is_zero() {
                    batch.push(ring.coefficients(), weight);
                }
            }
            Ok(acc + batch.finish())
        },
        |lhs, rhs| Ok(lhs + rhs)
    )
}

fn compute_fused_window_weights<E: Field>(
    lo: usize,
    hi: usize,
    projections: &[[RoleProjection<E>; 3]],
    direct_weights: &[DirectScanWeights<E>],
    partitions: &[GroupScanPartition<E>],
) -> Result<Vec<E>, AkitaError> {
    let count = hi.checked_sub(lo).ok_or(AkitaError::InvalidProof)?;
    let mut weights = vec![E::zero(); count];
    for ((projection, direct), partition) in projections.iter().zip(direct_weights).zip(partitions)
    {
        let (e_eq_slice, t_eq_slice, z_eq_slice) = (&direct.e[..], &direct.t[..], &direct.z[..]);
        let segments = &partition.segments;
        let first = segments.partition_point(|segment| segment.hi <= lo);
        for segment in segments.iter().skip(first) {
            if segment.lo >= hi {
                break;
            }
            let overlap = segment.lo.max(lo)..segment.hi.min(hi);
            let weight_start = overlap
                .start
                .checked_sub(lo)
                .ok_or(AkitaError::InvalidProof)?;
            dispatch_segment_roles!(segment, Ok(()), |HAS_D, HAS_B, HAS_A| {
                for_each_base_ring_segment_weight_typed::<E, HAS_D, HAS_B, HAS_A>(
                    overlap,
                    segment,
                    e_eq_slice,
                    t_eq_slice,
                    z_eq_slice,
                    &projection[2],
                    &projection[1],
                    &projection[0],
                    |offset, weight| {
                        let slot = weight_start
                            .checked_add(offset)
                            .and_then(|index| weights.get_mut(index))
                            .ok_or(AkitaError::InvalidProof)?;
                        *slot += weight;
                        Ok(())
                    },
                )
            })?;
        }
    }
    Ok(weights)
}

#[allow(clippy::too_many_arguments)]
fn evaluate_groups_fused_streaming<F, E, const BASE_D: usize>(
    plan: &SetupContributionPlan<E>,
    setup: &AkitaExpandedSetup<F>,
    materialized_rings: usize,
    required: usize,
    base_pows: &[E],
    projections: &[[RoleProjection<E>; 3]],
    direct_weights: &[DirectScanWeights<E>],
    partitions: &[GroupScanPartition<E>],
) -> Result<E, AkitaError>
where
    F: Field + CanonicalEncoding,
    E: ExtField<F> + MulBaseUnreduced<F>,
{
    if plan.d_weights().len() != plan.d_rows()
        || direct_weights.len() != plan.groups().len()
        || partitions.len() != plan.groups().len()
    {
        return Err(AkitaError::InvalidSetup(
            "cached setup scan geometry is malformed".into(),
        ));
    }
    ensure_partitions_fit_required(partitions, required)?;

    let mut total = E::zero();
    if materialized_rings > 0 {
        let prefix_view = setup
            .shared_matrix()
            .ring_view::<BASE_D>(1, materialized_rings)?;
        let setup_flat = prefix_view.as_slice();
        let job_rings = super::segments::SETUP_SCAN_JOB_RINGS;
        let num_jobs = materialized_rings.div_ceil(job_rings);
        total += cfg_try_fold_reduce!(
            0..num_jobs,
            E::zero,
            |acc, job| {
                let lo = job.checked_mul(job_rings).ok_or(AkitaError::InvalidProof)?;
                let hi = lo.saturating_add(job_rings).min(materialized_rings);
                let slice = setup_flat.get(lo..hi).ok_or(AkitaError::InvalidProof)?;
                let weights =
                    compute_fused_window_weights(lo, hi, projections, direct_weights, partitions)?;
                let mut batch = WeightedRowBatch::new(base_pows);
                for (ring, weight) in slice.iter().zip(weights) {
                    if !weight.is_zero() {
                        batch.push(ring.coefficients(), weight);
                    }
                }
                Ok(acc + batch.finish())
            },
            |lhs, rhs| Ok(lhs + rhs)
        )?;
    }

    let seed = &setup.descriptor().setup_seed;
    let page_size = seed.derivation.page_field_elements();
    if !page_size.is_multiple_of(BASE_D) {
        let job_rings = super::segments::SETUP_SCAN_JOB_RINGS;
        let num_jobs = (required - materialized_rings).div_ceil(job_rings);
        total += cfg_try_fold_reduce!(
            0..num_jobs,
            E::zero,
            |acc, job| {
                let lo = materialized_rings
                    .checked_add(job.checked_mul(job_rings).ok_or(AkitaError::InvalidProof)?)
                    .ok_or(AkitaError::InvalidProof)?;
                let hi = lo.saturating_add(job_rings).min(required);
                let weights =
                    compute_fused_window_weights(lo, hi, projections, direct_weights, partitions)?;
                if weights.iter().all(E::is_zero) {
                    return Ok(acc);
                }
                let mut buf = vec![F::zero(); (hi - lo) * BASE_D];
                akita_types::derive_public_matrix_range(lo * BASE_D, &mut buf, seed)?;
                let mut batch = WeightedRowBatch::new(base_pows);
                for (ring, weight) in buf.chunks_exact(BASE_D).zip(weights) {
                    if !weight.is_zero() {
                        batch.push(ring, weight);
                    }
                }
                Ok(acc + batch.finish())
            },
            |lhs, rhs| Ok(lhs + rhs)
        )?;
        return Ok(total);
    }

    let rings_per_page = page_size / BASE_D;
    let mut cursor = materialized_rings;
    if !cursor.is_multiple_of(rings_per_page) {
        let next_aligned = (cursor / rings_per_page + 1) * rings_per_page;
        let hi = next_aligned.min(required);
        let weights =
            compute_fused_window_weights(cursor, hi, projections, direct_weights, partitions)?;
        if !weights.iter().all(E::is_zero) {
            let mut buf = vec![F::zero(); (hi - cursor) * BASE_D];
            akita_types::derive_public_matrix_range(cursor * BASE_D, &mut buf, seed)?;
            let mut batch = WeightedRowBatch::new(base_pows);
            for (ring, weight) in buf.chunks_exact(BASE_D).zip(weights) {
                if !weight.is_zero() {
                    batch.push(ring, weight);
                }
            }
            total += batch.finish();
        }
        cursor = hi;
    }

    if cursor < required {
        let start_page_base = cursor / rings_per_page;
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        let paired = akita_types::PairedFieldPages::<F>::new(seed);
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        let batch_width = if paired.is_some() {
            2
        } else {
            akita_types::setup_simd_batch_width().max(1)
        };
        #[cfg(not(all(target_arch = "aarch64", target_endian = "little")))]
        let batch_width = akita_types::setup_simd_batch_width().max(1);
        let batch_rings = batch_width * rings_per_page;
        let num_batches = (required - cursor).div_ceil(batch_rings);
        total += cfg_try_fold_reduce!(
            0..num_batches,
            E::zero,
            |acc, batch_idx| {
                let lo = cursor + batch_idx * batch_rings;
                let hi = (lo + batch_rings).min(required);
                let weights =
                    compute_fused_window_weights(lo, hi, projections, direct_weights, partitions)?;
                if weights.iter().all(E::is_zero) {
                    return Ok(acc);
                }
                #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
                if let Some(paired) = &paired {
                    let page = start_page_base + batch_idx * batch_width;
                    return Ok(acc
                        + paired::contract::<F, E, BASE_D>(
                            paired,
                            page,
                            rings_per_page,
                            base_pows,
                            &weights,
                        ));
                }
                let mut buf = vec![F::zero(); (hi - lo) * BASE_D];
                akita_types::derive_public_matrix_pages_into(
                    start_page_base + batch_idx * batch_width,
                    seed,
                    &mut buf,
                );
                let mut batch = WeightedRowBatch::new(base_pows);
                for (ring, weight) in buf.chunks_exact(BASE_D).zip(weights) {
                    if !weight.is_zero() {
                        batch.push(ring, weight);
                    }
                }
                Ok(acc + batch.finish())
            },
            |lhs, rhs| Ok(lhs + rhs)
        )?;
    }

    Ok(total)
}

#[cfg(test)]
impl<E: Field> DirectScan<E> {
    /// Independent serial test-only reference evaluation over the untrimmed
    /// `plan.projection_geometry().required()` shared matrix and full centered
    /// `SmallModulusMatrix`. Re-implemented directly from the scan formula
    /// (not copied verbatim from an earlier revision) so trimmed and streaming
    /// verifier paths are checked against an independent oracle.
    pub(crate) fn evaluate_direct_stored_reference<F>(
        &self,
        setup: &AkitaExpandedSetup<F>,
    ) -> Result<E, AkitaError>
    where
        F: Field + CanonicalEncoding,
        E: ExtField<F> + MulBaseUnreduced<F>,
    {
        if setup.is_streaming_shared() {
            return Err(AkitaError::InvalidSetup(
                "stored reference scan requires a materialized shared matrix".into(),
            ));
        }
        let DirectScanMode::Lifted { alpha, groups } = &self.mode else {
            return Err(AkitaError::InvalidSetup(
                "stored reference scan supports lifted mode only".into(),
            ));
        };
        let plan = &self.plan;
        let geometry = plan.projection_geometry();
        let alpha_pows_a = scalar_powers(*alpha, geometry.role_dims().d_a());
        let alpha_pows_b = scalar_powers(*alpha, geometry.role_dims().d_b());
        let alpha_pows_d = scalar_powers(*alpha, geometry.role_dims().d_d());
        geometry.validate_alpha_power_lengths(
            alpha_pows_a.len(),
            alpha_pows_b.len(),
            alpha_pows_d.len(),
        )?;
        let base_d = geometry.base_ring_dim();
        let base_pows_storage;
        let base_pows = if alpha_pows_a.len() == base_d {
            &alpha_pows_a[..]
        } else if alpha_pows_b.len() == base_d {
            &alpha_pows_b[..]
        } else if alpha_pows_d.len() == base_d {
            &alpha_pows_d[..]
        } else {
            base_pows_storage = scalar_powers(*alpha, base_d);
            &base_pows_storage[..]
        };
        let projections = plan
            .groups()
            .iter()
            .map(|group| {
                let build = |dimension: usize, ratio: usize| {
                    let powers = scalar_powers(*alpha, dimension);
                    role_projection(&powers, base_pows, ratio)
                        .ok_or_else(|| AkitaError::InvalidSetup("projection mismatch".into()))
                };
                Ok([
                    build(group.role_dims().d_a(), group.a_ratio())?,
                    build(group.role_dims().d_b(), group.b_ratio())?,
                    build(group.role_dims().d_d(), group.d_ratio())?,
                ])
            })
            .collect::<Result<Vec<_>, AkitaError>>()?;

        let shared = dispatch_for_field!(
            ProtocolDispatchSlot::Role(RingRole::Opening),
            F,
            base_d,
            |BASE_D| {
                evaluate_stored_reference_typed::<F, E, BASE_D>(
                    plan,
                    setup,
                    base_pows,
                    &projections,
                    groups,
                    &self.partitions,
                )
            }
        )?;

        let mut sm_sum = E::zero();
        for (group, weights) in plan.groups().iter().zip(groups) {
            let Some(key) = group.small_modulus() else {
                continue;
            };
            let matrix = setup.small_modulus_matrix(&key).ok_or_else(|| {
                AkitaError::InvalidSetup("missing small-modulus matrix for reference scan".into())
            })?;
            if matrix.is_streaming() || !matrix.has_centered() {
                return Err(AkitaError::InvalidSetup(
                    "stored reference scan requires full centered small-modulus matrix".into(),
                ));
            }
            let centered = matrix.centered();
            let row_len = checked::product([key.cols, key.ring_dimension])
                .ok_or_else(|| AkitaError::InvalidSetup("sm row overflow".into()))?;
            let total = checked::product([key.rows, row_len])
                .ok_or_else(|| AkitaError::InvalidSetup("sm total overflow".into()))?;
            if centered.len() != total {
                return Err(AkitaError::InvalidSetup("sm centered len mismatch".into()));
            }
            let powers = scalar_powers(*alpha, key.ring_dimension);
            for (row, &row_weight) in group.a_row_weights().iter().enumerate() {
                if row_weight.is_zero() {
                    continue;
                }
                for (col, &col_weight) in weights.z.iter().enumerate() {
                    let w = row_weight * col_weight;
                    if w.is_zero() {
                        continue;
                    }
                    let start = row * row_len + col * key.ring_dimension;
                    let mut ring_eval = E::zero();
                    for (&entry, &power) in centered[start..start + key.ring_dimension]
                        .iter()
                        .zip(&powers)
                    {
                        ring_eval += power.mul_base(F::from_i64(i64::from(entry)));
                    }
                    sm_sum += w * ring_eval;
                }
            }
        }

        Ok(shared + sm_sum)
    }
}

#[cfg(test)]
fn evaluate_stored_reference_typed<F, E, const BASE_D: usize>(
    plan: &SetupContributionPlan<E>,
    setup: &AkitaExpandedSetup<F>,
    base_pows: &[E],
    projections: &[[RoleProjection<E>; 3]],
    direct_weights: &[DirectScanWeights<E>],
    partitions: &[GroupScanPartition<E>],
) -> Result<E, AkitaError>
where
    F: Field,
    E: ExtField<F> + MulBaseUnreduced<F>,
{
    let required = plan.projection_geometry().required();
    let setup_len = setup.shared_matrix().num_field_elements() / BASE_D;
    if plan.projection_geometry().base_ring_dim() != BASE_D || required > setup_len {
        return Err(AkitaError::InvalidSetup(
            "shared matrix is too small for stored reference layout".into(),
        ));
    }
    let setup_view = setup.shared_matrix().ring_view::<BASE_D>(1, required)?;
    let setup_flat = setup_view.as_slice();
    if plan.groups().len() == 1 {
        return evaluate_base_ring_direct::<F, E, BASE_D>(
            &plan.groups()[0],
            &setup_view,
            &direct_weights[0],
            &partitions[0],
            base_pows,
            plan.d_weights(),
            &projections[0][0],
            &projections[0][1],
            &projections[0][2],
            plan.d_rows(),
            plan.d_physical_cols(),
        );
    }
    let job_rings = super::segments::SETUP_SCAN_JOB_RINGS;
    let num_jobs = required.div_ceil(job_rings);
    let mut acc = E::zero();
    for job in 0..num_jobs {
        let lo = job * job_rings;
        let hi = lo.saturating_add(job_rings).min(required);
        let setup_slice = &setup_flat[lo..hi];
        let mut weights = vec![E::zero(); setup_slice.len()];
        for ((projection, direct), partition) in
            projections.iter().zip(direct_weights).zip(partitions)
        {
            let (e_eq_slice, t_eq_slice, z_eq_slice) =
                (&direct.e[..], &direct.t[..], &direct.z[..]);
            let segments = &partition.segments;
            let first = segments.partition_point(|segment| segment.hi <= lo);
            for segment in segments.iter().skip(first) {
                if segment.lo >= hi {
                    break;
                }
                let overlap = segment.lo.max(lo)..segment.hi.min(hi);
                let weight_start = overlap.start - lo;
                dispatch_segment_roles!(segment, Ok(()), |HAS_D, HAS_B, HAS_A| {
                    for_each_base_ring_segment_weight_typed::<E, HAS_D, HAS_B, HAS_A>(
                        overlap,
                        segment,
                        e_eq_slice,
                        t_eq_slice,
                        z_eq_slice,
                        &projection[2],
                        &projection[1],
                        &projection[0],
                        |offset, weight| {
                            weights[weight_start + offset] += weight;
                            Ok(())
                        },
                    )
                })?;
            }
        }
        let mut batch = WeightedRowBatch::new(base_pows);
        for (ring, weight) in setup_slice.iter().zip(weights) {
            if !weight.is_zero() {
                batch.push(ring.coefficients(), weight);
            }
        }
        acc += batch.finish();
    }
    Ok(acc)
}
