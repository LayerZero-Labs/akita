#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
mod paired;
mod reduced;
#[path = "../small_modulus_scan.rs"]
mod small_modulus_scan;

use super::*;
use akita_algebra::cfg_try_fold_reduce;
use akita_algebra::ring::scalar_powers;
use akita_algebra::row_batch::WeightedRowBatch;
use kernels::{add_segment_weights, CanonicalProductSum, DelayedProductSum, ProductSum};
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

/// Whether a setup scan keeps the `A` role's terms apart from the rest.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum ScanSplit {
    /// One accumulator for every role.
    Total,
    /// The `A` terms in [`ScanSums::a_role`], the `D` and `B` terms in
    /// [`ScanSums::rest`].
    ARole,
}

/// The value of a setup scan, by [`ScanSplit`].
#[derive(Clone, Copy)]
pub(super) struct ScanSums<E> {
    /// Every term the scan does not put in `a_role`.
    pub(super) rest: E,
    /// The `A` terms of a [`ScanSplit::ARole`] scan; zero otherwise.
    pub(super) a_role: E,
}

impl<E: Field> ScanSums<E> {
    pub(super) fn zero() -> Self {
        Self {
            rest: E::zero(),
            a_role: E::zero(),
        }
    }

    pub(super) fn total(self) -> E {
        self.rest + self.a_role
    }
}

impl<E: Field> std::ops::Add for ScanSums<E> {
    type Output = Self;

    fn add(self, rhs: Self) -> Self {
        Self {
            rest: self.rest + rhs.rest,
            a_role: self.a_role + rhs.a_role,
        }
    }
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
        self.evaluate_partitions::<F>(setup, &self.partitions, ScanSplit::Total)
            .map(ScanSums::total)
    }

    /// [`Self::evaluate_direct`] and the `A` role's share of it, from one
    /// pass over the setup: `(total, a_role)`.
    ///
    /// The `A` share is the scan with every segment's `D` and `B` terms
    /// dropped. Of the witness, the `A` rows' setup terms read only the
    /// response cells. The pass keeps each ring's `A` weight in its own
    /// accumulator beside the `D` and `B` weight and contracts both with the
    /// ring's one evaluation, so `total` is the sum of the same products as
    /// [`Self::evaluate_direct`], grouped by role.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::UnsupportedSchedule`] for a plan with a
    /// small-modulus group, whose `A` matrix this scan does not read, and the
    /// errors of [`Self::evaluate_direct`].
    pub(crate) fn evaluate_direct_with_a_role<F>(
        &self,
        setup: &AkitaExpandedSetup<F>,
    ) -> Result<(E, E), AkitaError>
    where
        F: Field + CanonicalEncoding,
        E: ExtField<F> + MulBaseUnreduced<F>,
    {
        if self.has_small_modulus_group() {
            return Err(AkitaError::UnsupportedSchedule(
                "the A role's setup share of a small-modulus group".into(),
            ));
        }
        let sums = self.evaluate_partitions::<F>(setup, &self.partitions, ScanSplit::ARole)?;
        Ok((sums.total(), sums.a_role))
    }

    pub(super) fn evaluate_partitions<F>(
        &self,
        setup: &AkitaExpandedSetup<F>,
        partitions: &[GroupScanPartition<E>],
        split: ScanSplit,
    ) -> Result<ScanSums<E>, AkitaError>
    where
        F: Field + CanonicalEncoding,
        E: ExtField<F> + MulBaseUnreduced<F>,
    {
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
                    partitions,
                    split,
                )
            }
            DirectScanMode::Reduced { groups, .. } => {
                evaluate_reduced_direct(plan, setup, groups, partitions, split)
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
    split: ScanSplit,
) -> Result<ScanSums<E>, AkitaError>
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
                split,
            )
        }
    )
}

#[allow(clippy::too_many_arguments)]
fn evaluate_role_dims_direct<F, E>(
    plan: &SetupContributionPlan<E>,
    setup: &AkitaExpandedSetup<F>,
    alpha_pows_a: &[E],
    alpha_pows_b: &[E],
    alpha_pows_d: &[E],
    weights: &[DirectScanWeights<E>],
    partitions: &[GroupScanPartition<E>],
    split: ScanSplit,
) -> Result<ScanSums<E>, AkitaError>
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
                split,
            )
        }
    )
}

fn evaluate_direct_typed<F, E, const BASE_D: usize>(
    plan: &SetupContributionPlan<E>,
    setup: &AkitaExpandedSetup<F>,
    kernel: DirectScanKernel<'_, E>,
    partitions: &[GroupScanPartition<E>],
    split: ScanSplit,
) -> Result<ScanSums<E>, AkitaError>
where
    F: Field + CanonicalEncoding,
    E: ExtField<F> + MulBaseUnreduced<F>,
{
    let required = shared_direct_required_rings(plan)?;
    ensure_partitions_fit_required(partitions, required)?;
    if plan.d_weights().len() != plan.d_rows() {
        return Err(AkitaError::InvalidSetup(
            "cached setup scan geometry is malformed".into(),
        ));
    }
    let logical_group_rings = partitions.iter().fold(0usize, |sum, partition| {
        sum.saturating_add(partition.required)
    });
    let max_b_terms = partitions
        .iter()
        .flat_map(|partition| &partition.segments)
        .filter(|segment| segment.has_b)
        .map(|segment| segment.b_terms.len())
        .max()
        .unwrap_or(0);
    let _span = tracing::info_span!(
        "setup_contribution_scan",
        required,
        groups = plan.groups().len(),
        logical_group_rings,
        max_b_terms,
        jobs = required.div_ceil(SETUP_SCAN_JOB_RINGS),
        fused_groups = plan.groups().len() > 1,
        reduced_evaluation = matches!(&kernel, DirectScanKernel::ReducedEvaluation { .. }),
        base_d = BASE_D,
        final_a_ratio = plan.projection_geometry().a_ratio(),
        final_b_ratio = plan.projection_geometry().b_ratio(),
        final_d_ratio = plan.projection_geometry().d_ratio(),
        a_role_split = split == ScanSplit::ARole
    )
    .entered();
    let materialized_rings = setup.shared_matrix().num_field_elements() / BASE_D;
    let capacity_rings = setup.shared_matrix_capacity() / BASE_D;
    if plan.projection_geometry().base_ring_dim() != BASE_D || required > capacity_rings {
        return Err(AkitaError::InvalidSetup(
            "shared matrix is too small for selected verifier layout".into(),
        ));
    }
    let (base_powers, projections, weights) = match kernel {
        DirectScanKernel::LiftedPower {
            base_powers,
            projections,
            weights,
        } => (base_powers, projections, weights),
        DirectScanKernel::ReducedEvaluation { weights } => {
            let derived;
            let matrix = if required > materialized_rings {
                let required_fields = required
                    .checked_mul(BASE_D)
                    .ok_or_else(|| AkitaError::InvalidSetup("setup extent overflow".into()))?;
                derived = akita_types::derive_public_matrix_prefix::<F>(
                    required_fields,
                    &setup.descriptor().setup_seed,
                );
                &derived
            } else {
                setup.shared_matrix()
            };
            let setup_view = matrix.ring_view::<BASE_D>(1, required)?;
            return evaluate_groups_reduced(
                plan,
                &setup_view,
                required,
                weights,
                partitions,
                split,
            );
        }
    };
    if base_powers.len() != BASE_D {
        return Err(AkitaError::InvalidSize {
            expected: BASE_D,
            actual: base_powers.len(),
        });
    }
    if projections.len() != plan.groups().len()
        || weights.len() != plan.groups().len()
        || partitions.len() != plan.groups().len()
    {
        return Err(AkitaError::InvalidSetup(
            "cached setup scan geometry is malformed".into(),
        ));
    }
    let groups = plan
        .groups()
        .iter()
        .zip(projections)
        .zip(weights)
        .zip(partitions)
        .map(|(((group, projection), weights), partition)| {
            ScanGroup::new(
                group,
                partition,
                weights,
                [&projection[0], &projection[1], &projection[2]],
            )
        })
        .collect::<Result<Vec<_>, _>>()?;
    if required > materialized_rings {
        return evaluate_groups_fused_streaming::<F, _, BASE_D>(
            plan,
            setup,
            materialized_rings,
            required,
            base_powers,
            &groups,
            split,
        );
    }
    let setup_view = setup.shared_matrix().ring_view::<BASE_D>(1, required)?;
    evaluate_weighted_scan(plan, &setup_view, base_powers, &groups, split)
}

/// One group's view of a weighted setup scan.
pub(super) struct ScanGroup<'a, E: Field> {
    partition: &'a GroupScanPartition<E>,
    weights: &'a DirectScanWeights<E>,
    /// A, B, and D role projections onto the base ring.
    projections: [&'a RoleProjection<E>; 3],
}

impl<'a, E: Field> ScanGroup<'a, E> {
    pub(super) fn new(
        group: &SetupContributionGroupPlan<E>,
        partition: &'a GroupScanPartition<E>,
        weights: &'a DirectScanWeights<E>,
        projections: [&'a RoleProjection<E>; 3],
    ) -> Result<Self, AkitaError> {
        if group.d_column_len() != weights.e.len() {
            return Err(AkitaError::InvalidSetup(
                "cached setup scan geometry is malformed".into(),
            ));
        }
        Ok(Self {
            partition,
            weights,
            projections,
        })
    }
}

/// `Σ_b w(b)·⟨ring_b, pows⟩` over the plan's base rings, where `w(b)` adds
/// every group's D/B/A weight at base ring `b`.
///
/// Each job assembles its rings' weights segment by segment, a block of
/// [`WEIGHT_BLOCK_RINGS`] at a time, then adds `w(b)·⟨ring_b, pows⟩` for every
/// nonzero-weight ring into one product sum.
///
/// Where `SUM_IS_EXACT` holds, both accumulators delay reduction, and both
/// stay inside the headroom it grants, so the delayed sums equal the reduced
/// ones. A weight slot collects at most `groups × (2 + B slice terms)`
/// products (one D, one per B slice term, and one A for each group whose
/// segment covers the ring), and a job sums at most [`SETUP_SCAN_JOB_RINGS`]
/// products. The general reduced path's bounds are in
/// `specs/verifier-setup-scan.md`.
///
/// A [`ScanSplit::ARole`] scan assembles the `A` weights in a second slot per
/// ring and sums their products in a second job accumulator. Each slot and
/// accumulator then holds a subset of the terms of the unsplit one, inside the
/// same headroom.
pub(super) fn evaluate_weighted_scan<F, E, const BASE_D: usize>(
    plan: &SetupContributionPlan<E>,
    setup_view: &RingMatrixView<'_, F, BASE_D>,
    pows: &[E],
    groups: &[ScanGroup<'_, E>],
    split: ScanSplit,
) -> Result<ScanSums<E>, AkitaError>
where
    F: Field,
    E: ExtField<F> + MulBaseUnreduced<F>,
{
    if groups.len() != plan.groups().len() {
        return Err(AkitaError::InvalidSetup(
            "cached setup scan geometry is malformed".into(),
        ));
    }
    if E::SUM_IS_EXACT {
        evaluate_weighted_scan_with::<F, E, BASE_D, DelayedProductSum<E>>(
            setup_view, pows, groups, split,
        )
    } else {
        evaluate_weighted_scan_with::<F, E, BASE_D, CanonicalProductSum<E>>(
            setup_view, pows, groups, split,
        )
    }
}

/// Base rings in one parallel scan job. At fp128/D64 this is 2 MiB of
/// contiguous setup data, large enough to amortize scheduling while exposing
/// hundreds of root jobs. Each job walks the segments that overlap it.
pub(super) const SETUP_SCAN_JOB_RINGS: usize = 2048;

/// Base rings whose weights a scan job assembles before contracting them.
///
/// The block's weight slots live on the stack and stay in the L1 cache: a
/// canonical fp128 slot is 16 bytes (2 KiB a block), and a delayed product sum
/// for the quartic fp32 or quadratic fp64 extension is 64 bytes (8 KiB).
const WEIGHT_BLOCK_RINGS: usize = 128;

fn evaluate_weighted_scan_with<F, E, const BASE_D: usize, A>(
    setup_view: &RingMatrixView<'_, F, BASE_D>,
    pows: &[E],
    groups: &[ScanGroup<'_, E>],
    split: ScanSplit,
) -> Result<ScanSums<E>, AkitaError>
where
    F: Field,
    E: ExtField<F> + MulBaseUnreduced<F>,
    A: ProductSum<E>,
{
    let setup_flat = setup_view.as_slice();
    let required = setup_flat.len();
    let pows: &[E; BASE_D] = pows.try_into().map_err(|_| AkitaError::InvalidSize {
        expected: BASE_D,
        actual: pows.len(),
    })?;
    let job_rings = SETUP_SCAN_JOB_RINGS;
    let num_jobs = required.div_ceil(job_rings);
    cfg_try_fold_reduce!(
        0..num_jobs,
        ScanSums::zero,
        |acc, job| {
            let lo = job.checked_mul(job_rings).ok_or(AkitaError::InvalidProof)?;
            let hi = lo.saturating_add(job_rings).min(required);
            let setup = setup_flat.get(lo..hi).ok_or(AkitaError::InvalidProof)?;
            let mut sum = A::zero();
            let mut a_sum = A::zero();
            let mut job_slots: [A; WEIGHT_BLOCK_RINGS] = std::array::from_fn(|_| A::zero());
            let mut a_job_slots: [A; WEIGHT_BLOCK_RINGS] = std::array::from_fn(|_| A::zero());
            for (block, block_setup) in setup.chunks(WEIGHT_BLOCK_RINGS).enumerate() {
                let block_lo = block
                    .checked_mul(WEIGHT_BLOCK_RINGS)
                    .and_then(|offset| offset.checked_add(lo))
                    .ok_or(AkitaError::InvalidProof)?;
                let block_hi = block_lo
                    .checked_add(block_setup.len())
                    .ok_or(AkitaError::InvalidProof)?;
                let block_slots = job_slots
                    .get_mut(..block_setup.len())
                    .ok_or(AkitaError::InvalidProof)?;
                // Rings with a zero weight contribute nothing.
                match split {
                    ScanSplit::Total => {
                        add_window_weights(block_slots, None, block_lo, block_hi, groups)?;
                        for (ring, slot) in block_setup.iter().zip(block_slots) {
                            let weight = std::mem::replace(slot, A::zero()).finish();
                            if !weight.is_zero() {
                                sum.add_product(weight, E::dot_base(pows, ring.coefficients()));
                            }
                        }
                    }
                    ScanSplit::ARole => {
                        let a_block_slots = a_job_slots
                            .get_mut(..block_setup.len())
                            .ok_or(AkitaError::InvalidProof)?;
                        add_window_weights(
                            block_slots,
                            Some(&mut *a_block_slots),
                            block_lo,
                            block_hi,
                            groups,
                        )?;
                        for ((ring, slot), a_slot) in
                            block_setup.iter().zip(block_slots).zip(a_block_slots)
                        {
                            let weight = std::mem::replace(slot, A::zero()).finish();
                            let a_weight = std::mem::replace(a_slot, A::zero()).finish();
                            if weight.is_zero() && a_weight.is_zero() {
                                continue;
                            }
                            let dot = E::dot_base(pows, ring.coefficients());
                            if !weight.is_zero() {
                                sum.add_product(weight, dot);
                            }
                            if !a_weight.is_zero() {
                                a_sum.add_product(a_weight, dot);
                            }
                        }
                    }
                }
            }
            Ok(acc
                + ScanSums {
                    rest: sum.finish(),
                    a_role: a_sum.finish(),
                })
        },
        |lhs, rhs| Ok(lhs + rhs)
    )
}

/// Add every group's weights at base rings `block_lo..block_hi` to
/// `block_slots`, or their `A` weights to `a_slots` when it is given.
fn add_window_weights<E: Field + jolt_field::Unreduced, A: ProductSum<E>>(
    block_slots: &mut [A],
    mut a_slots: Option<&mut [A]>,
    block_lo: usize,
    block_hi: usize,
    groups: &[ScanGroup<'_, E>],
) -> Result<(), AkitaError> {
    for group in groups {
        let segments = &group.partition.segments;
        let first = segments.partition_point(|segment| segment.hi <= block_lo);
        for segment in segments.iter().skip(first) {
            if segment.lo >= block_hi {
                break;
            }
            let overlap = segment.lo.max(block_lo)..segment.hi.min(block_hi);
            let slot_start = overlap
                .start
                .checked_sub(block_lo)
                .ok_or(AkitaError::InvalidProof)?;
            let slot_end = overlap
                .end
                .checked_sub(block_lo)
                .ok_or(AkitaError::InvalidProof)?;
            let segment_slots = block_slots
                .get_mut(slot_start..slot_end)
                .ok_or(AkitaError::InvalidProof)?;
            let segment_a_slots = match a_slots.as_deref_mut() {
                Some(a_slots) => Some(
                    a_slots
                        .get_mut(slot_start..slot_end)
                        .ok_or(AkitaError::InvalidProof)?,
                ),
                None => None,
            };
            add_segment_weights(
                segment_slots,
                segment_a_slots,
                overlap,
                segment,
                group.weights,
                group.projections,
            )?;
        }
    }
    Ok(())
}

/// The weights of base rings `lo..hi`: every role's, or with
/// [`ScanSplit::ARole`] the `D` and `B` weights and then the `A` weights.
type WindowWeights<E> = (Vec<E>, Option<Vec<E>>);

fn window_weights<E: Field + jolt_field::Unreduced>(
    lo: usize,
    hi: usize,
    groups: &[ScanGroup<'_, E>],
    split: ScanSplit,
) -> Result<WindowWeights<E>, AkitaError> {
    let count = hi.checked_sub(lo).ok_or(AkitaError::InvalidProof)?;
    let zeros = || -> Vec<CanonicalProductSum<E>> {
        std::iter::repeat_with(CanonicalProductSum::zero)
            .take(count)
            .collect()
    };
    let finish = |slots: Vec<CanonicalProductSum<E>>| -> Vec<E> {
        slots.into_iter().map(ProductSum::finish).collect()
    };
    let mut weights = zeros();
    let a_weights = match split {
        ScanSplit::Total => {
            add_window_weights(&mut weights, None, lo, hi, groups)?;
            None
        }
        ScanSplit::ARole => {
            let mut a_weights = zeros();
            add_window_weights(&mut weights, Some(&mut a_weights), lo, hi, groups)?;
            Some(finish(a_weights))
        }
    };
    Ok((finish(weights), a_weights))
}

/// `Σ_r weights[r]·⟨ring_r, pows⟩` over the rings of `buf`.
fn contract_rings<F, E, const BASE_D: usize>(buf: &[F], pows: &[E], weights: &[E]) -> E
where
    F: Field,
    E: MulBaseUnreduced<F>,
{
    let mut batch = WeightedRowBatch::new(pows);
    for (ring, &weight) in buf.chunks_exact(BASE_D).zip(weights) {
        if !weight.is_zero() {
            batch.push(ring, weight);
        }
    }
    batch.finish()
}

/// Contract a derived window with its [`window_weights`].
fn contract_window<F, E, const BASE_D: usize>(
    buf: &[F],
    pows: &[E],
    (weights, a_weights): &WindowWeights<E>,
) -> ScanSums<E>
where
    F: Field,
    E: Field + MulBaseUnreduced<F>,
{
    ScanSums {
        rest: contract_rings::<F, E, BASE_D>(buf, pows, weights),
        a_role: a_weights
            .as_deref()
            .map_or_else(E::zero, |a| contract_rings::<F, E, BASE_D>(buf, pows, a)),
    }
}

fn window_is_zero<E: Field>((weights, a_weights): &WindowWeights<E>) -> bool {
    weights.iter().all(E::is_zero) && a_weights.iter().flatten().all(E::is_zero)
}

fn evaluate_groups_fused_streaming<F, E, const BASE_D: usize>(
    plan: &SetupContributionPlan<E>,
    setup: &AkitaExpandedSetup<F>,
    materialized_rings: usize,
    required: usize,
    base_pows: &[E],
    groups: &[ScanGroup<'_, E>],
    split: ScanSplit,
) -> Result<ScanSums<E>, AkitaError>
where
    F: Field + CanonicalEncoding,
    E: ExtField<F> + MulBaseUnreduced<F>,
{
    let mut total = ScanSums::zero();
    if materialized_rings > 0 {
        let prefix_view = setup
            .shared_matrix()
            .ring_view::<BASE_D>(1, materialized_rings)?;
        total = total + evaluate_weighted_scan(plan, &prefix_view, base_pows, groups, split)?;
    }

    let seed = &setup.descriptor().setup_seed;
    let page_size = seed.derivation.page_field_elements();
    if !page_size.is_multiple_of(BASE_D) {
        let job_rings = SETUP_SCAN_JOB_RINGS;
        let num_jobs = (required - materialized_rings).div_ceil(job_rings);
        total = total
            + cfg_try_fold_reduce!(
                0..num_jobs,
                ScanSums::zero,
                |acc, job| {
                    let lo = materialized_rings
                        .checked_add(job.checked_mul(job_rings).ok_or(AkitaError::InvalidProof)?)
                        .ok_or(AkitaError::InvalidProof)?;
                    let hi = lo.saturating_add(job_rings).min(required);
                    let weights = window_weights(lo, hi, groups, split)?;
                    if window_is_zero(&weights) {
                        return Ok(acc);
                    }
                    let mut buf = vec![F::zero(); (hi - lo) * BASE_D];
                    akita_types::derive_public_matrix_range(lo * BASE_D, &mut buf, seed)?;
                    Ok(acc + contract_window::<F, E, BASE_D>(&buf, base_pows, &weights))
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
        let weights = window_weights(cursor, hi, groups, split)?;
        if !window_is_zero(&weights) {
            let mut buf = vec![F::zero(); (hi - cursor) * BASE_D];
            akita_types::derive_public_matrix_range(cursor * BASE_D, &mut buf, seed)?;
            total = total + contract_window::<F, E, BASE_D>(&buf, base_pows, &weights);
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
        total = total
            + cfg_try_fold_reduce!(
                0..num_batches,
                ScanSums::zero,
                |acc, batch_idx| {
                    let lo = cursor + batch_idx * batch_rings;
                    let hi = (lo + batch_rings).min(required);
                    let weights = window_weights(lo, hi, groups, split)?;
                    if window_is_zero(&weights) {
                        return Ok(acc);
                    }
                    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
                    if let Some(paired) = &paired {
                        let page = start_page_base + batch_idx * batch_width;
                        let contract = |weights: &[E]| {
                            paired::contract::<F, E, BASE_D>(
                                paired,
                                page,
                                rings_per_page,
                                base_pows,
                                weights,
                            )
                        };
                        let (weights, a_weights) = &weights;
                        return Ok(acc
                            + ScanSums {
                                rest: contract(weights),
                                a_role: a_weights.as_deref().map_or_else(E::zero, contract),
                            });
                    }
                    let mut buf = vec![F::zero(); (hi - lo) * BASE_D];
                    akita_types::derive_public_matrix_pages_into(
                        start_page_base + batch_idx * batch_width,
                        seed,
                        &mut buf,
                    );
                    Ok(acc + contract_window::<F, E, BASE_D>(&buf, base_pows, &weights))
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
    let mut acc = E::zero();
    for ((projection, direct), partition) in projections.iter().zip(direct_weights).zip(partitions)
    {
        for segment in &partition.segments {
            for base in segment.lo..segment.hi {
                let projected = |role: &RoleProjection<E>, start: usize, values: &[E]| {
                    let (index, scale) = match role {
                        RoleProjection::Identity => (base, E::one()),
                        RoleProjection::Projected { scales, .. } => {
                            (base / scales.len(), scales[base % scales.len()])
                        }
                    };
                    values[index - start] * scale
                };
                let mut weight = E::zero();
                if segment.has_d {
                    weight += segment.d_weight
                        * projected(&projection[2], segment.d_start_abs, &direct.e);
                }
                if segment.has_b {
                    for term in segment.b_terms.iter() {
                        weight += term.row_weight
                            * projected(
                                &projection[1],
                                segment.b_start_abs,
                                &direct.t[term.logical_start..],
                            );
                    }
                }
                if segment.has_a {
                    weight += segment.a_row_weight
                        * projected(&projection[0], segment.a_start_abs, &direct.z);
                }
                let ring = setup_flat.get(base).ok_or(AkitaError::InvalidProof)?;
                for (&power, &coeff) in base_pows.iter().zip(ring.coefficients()) {
                    acc += weight * power.mul_base(coeff);
                }
            }
        }
    }
    Ok(acc)
}
