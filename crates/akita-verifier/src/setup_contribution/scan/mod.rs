#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
mod paired;
mod reduced;
#[path = "../small_modulus_scan.rs"]
mod small_modulus_scan;

use super::*;
use akita_algebra::cfg_try_fold_reduce;
use akita_algebra::ring::scalar_powers;
use akita_algebra::row_batch::WeightedRowBatch;
use akita_algebra::CyclotomicRing;
use kernels::{
    add_segment_weights, base_coordinates, coordinate_dot, CanonicalProductSum, DelayedProductSum,
    ProductSum,
};
use reduced::prepare_reduced_scan;

/// Whether a setup scan keeps the `A` role's terms apart from the rest.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ScanSplit {
    /// One accumulator for every role.
    Total,
    /// The `A` terms in [`ScanSums::a_role`], the `D` and `B` terms in
    /// [`ScanSums::rest`].
    ARole,
}

/// The value of a setup scan, by [`ScanSplit`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ScanSums<E> {
    /// Every term the scan does not put in `a_role`.
    pub(crate) rest: E,
    /// The `A` terms of a [`ScanSplit::ARole`] scan; zero otherwise.
    pub(crate) a_role: E,
}

impl<E: Field> ScanSums<E> {
    pub(super) fn zero() -> Self {
        Self {
            rest: E::zero(),
            a_role: E::zero(),
        }
    }

    pub(crate) fn total(self) -> E {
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

/// A setup scan bound to the materialized setup rings it reads, evaluable
/// over any range of them.
///
/// Every range sums the same products the whole scan sums over those rings,
/// so the sums over ranges that partition `0..rings()` add up to the scan.
pub(super) trait RingRangeScan<E>: Sync {
    /// Field elements per base ring.
    fn base_ring_dim(&self) -> usize;
    /// Base rings the scan reads, from ring zero.
    fn rings(&self) -> usize;
    /// The scan's sums over base rings `lo..hi`, `hi ≤ self.rings()`.
    fn evaluate_rings(&self, lo: usize, hi: usize) -> Result<ScanSums<E>, AkitaError>;
}

/// One scan of a batch, prepared against the setup.
pub(super) enum PreparedScan<'a, E> {
    /// A scan over the materialized shared matrix, which the batch evaluates
    /// window by window beside its other scans.
    Rings(Box<dyn RingRangeScan<E> + 'a>),
    /// A scan the batch does not share: a small-modulus plan, or a footprint
    /// past the materialized prefix, which it streams or derives itself.
    Evaluated(ScanSums<E>),
}

/// Bytes of the shared matrix in one window of a batched pass.
///
/// Every scan of the batch reads its rings of a window while the window is
/// in the core's cache, so a scan whose footprint another scan of the batch
/// already covers reads it from the cache instead of memory. A window holds
/// the largest power of two of field elements that fits ([`scan_window_fields`]),
/// so the rings of every power-of-two base ring dimension up to it tile the
/// windows.
const SCAN_WINDOW_BYTES: usize = 1 << 18;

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
        F: Field + CanonicalEncoding + MulBaseUnreduced<F>,
        E: ExtField<F> + MulBaseUnreduced<F>,
    {
        self.evaluate_split::<F>(setup, ScanSplit::Total)
            .map(ScanSums::total)
    }

    /// This scan's sums, split as `split` asks: the batch of one of
    /// [`evaluate_scans`].
    ///
    /// # Errors
    ///
    /// The errors of [`evaluate_scans`].
    pub(crate) fn evaluate_split<F>(
        &self,
        setup: &AkitaExpandedSetup<F>,
        split: ScanSplit,
    ) -> Result<ScanSums<E>, AkitaError>
    where
        F: Field + CanonicalEncoding + MulBaseUnreduced<F>,
        E: ExtField<F> + MulBaseUnreduced<F>,
    {
        evaluate_scans(&[(self, split)], setup)?
            .first()
            .copied()
            .ok_or_else(|| AkitaError::Internal("a scan batch lost its scan".into()))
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
    #[cfg(test)]
    pub(crate) fn evaluate_direct_with_a_role<F>(
        &self,
        setup: &AkitaExpandedSetup<F>,
    ) -> Result<(E, E), AkitaError>
    where
        F: Field + CanonicalEncoding + MulBaseUnreduced<F>,
        E: ExtField<F> + MulBaseUnreduced<F>,
    {
        let sums = self.evaluate_split::<F>(setup, ScanSplit::ARole)?;
        Ok((sums.total(), sums.a_role))
    }

    pub(super) fn prepare<'s, F>(
        &'s self,
        setup: &'s AkitaExpandedSetup<F>,
        split: ScanSplit,
    ) -> Result<PreparedScan<'s, E>, AkitaError>
    where
        F: Field + CanonicalEncoding + MulBaseUnreduced<F>,
        E: ExtField<F> + MulBaseUnreduced<F>,
    {
        if self.has_small_modulus_group() {
            if split == ScanSplit::ARole {
                return Err(AkitaError::UnsupportedSchedule(
                    "the A role's setup share of a small-modulus group".into(),
                ));
            }
            return Ok(PreparedScan::Evaluated(ScanSums {
                rest: self.evaluate_direct_with_small_modulus::<F>(setup)?,
                a_role: E::zero(),
            }));
        }
        let plan = &self.plan;
        let partitions = &self.partitions;
        match &self.mode {
            DirectScanMode::Lifted { alpha, groups } => {
                let geometry = plan.projection_geometry();
                let alpha_pows_a = scalar_powers(*alpha, geometry.role_dims().d_a());
                let alpha_pows_b = scalar_powers(*alpha, geometry.role_dims().d_b());
                let alpha_pows_d = scalar_powers(*alpha, geometry.role_dims().d_d());
                prepare_role_dims_direct(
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
                prepare_reduced_direct(plan, setup, groups, partitions, split)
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

/// The sums of every scan of `scans`, each split as it asks, in order.
///
/// The scans over the materialized shared matrix share one pass over it: the
/// pass walks the matrix [`SCAN_WINDOW_BYTES`] at a time, and each
/// scan adds its rings of the window. Each scan sums the same products as it
/// would alone, so every result equals the scan's own evaluation. The other
/// scans are evaluated alone.
///
/// # Errors
///
/// The first error of any scan's preparation or evaluation.
pub(crate) fn evaluate_scans<F, E>(
    scans: &[(&DirectScan<E>, ScanSplit)],
    setup: &AkitaExpandedSetup<F>,
) -> Result<Vec<ScanSums<E>>, AkitaError>
where
    F: Field + CanonicalEncoding + MulBaseUnreduced<F>,
    E: ExtField<F> + MulBaseUnreduced<F>,
{
    let prepared = scans
        .iter()
        .map(|(scan, split)| scan.prepare(setup, *split))
        .collect::<Result<Vec<_>, _>>()?;
    let ranged = prepared
        .iter()
        .filter_map(|scan| match scan {
            PreparedScan::Rings(scan) => Some(scan.as_ref()),
            PreparedScan::Evaluated(_) => None,
        })
        .collect::<Vec<_>>();
    let window_fields = scan_window_fields::<F>();
    let mut ranged_sums = evaluate_windows(&ranged, window_fields)?.into_iter();
    prepared
        .iter()
        .map(|scan| match scan {
            PreparedScan::Rings(_) => ranged_sums
                .next()
                .ok_or_else(|| AkitaError::Internal("a scan batch lost its scan".into())),
            PreparedScan::Evaluated(sums) => Ok(*sums),
        })
        .collect()
}

/// Field elements of `F` in a [`SCAN_WINDOW_BYTES`] window.
///
/// The count is rounded down to a power of two, so the windows tile every
/// power-of-two base ring dimension up to it whatever the field's size.
pub(super) fn scan_window_fields<F>() -> usize {
    let fields = (SCAN_WINDOW_BYTES / std::mem::size_of::<F>().max(1)).max(1);
    1 << fields.ilog2()
}

/// The sums of `scans` from one pass over the rings they read, in windows of
/// `window_fields` field elements.
pub(super) fn evaluate_windows<E: Field>(
    scans: &[&dyn RingRangeScan<E>],
    window_fields: usize,
) -> Result<Vec<ScanSums<E>>, AkitaError> {
    if scans.is_empty() {
        return Ok(Vec::new());
    }
    let mut extent = 0usize;
    for scan in scans {
        let base_d = scan.base_ring_dim();
        if base_d == 0 || !window_fields.is_multiple_of(base_d) {
            return Err(AkitaError::InvalidSetup(
                "setup scan ring dimension does not tile the scan window".into(),
            ));
        }
        let fields = scan
            .rings()
            .checked_mul(base_d)
            .ok_or_else(|| AkitaError::InvalidSetup("setup extent overflow".into()))?;
        extent = extent.max(fields);
    }
    let _span = tracing::info_span!(
        "setup_contribution_scan",
        scans = scans.len(),
        fields = extent,
        windows = extent.div_ceil(window_fields),
    )
    .entered();
    cfg_try_fold_reduce!(
        0..extent.div_ceil(window_fields),
        || vec![ScanSums::zero(); scans.len()],
        |mut acc: Vec<ScanSums<E>>, window| {
            let lo_field = window
                .checked_mul(window_fields)
                .ok_or(AkitaError::InvalidProof)?;
            for (sum, scan) in acc.iter_mut().zip(scans) {
                let base_d = scan.base_ring_dim();
                let lo = lo_field / base_d;
                let hi = (lo + window_fields / base_d).min(scan.rings());
                let mut range_lo = lo;
                while range_lo < hi {
                    let range_hi = range_lo.saturating_add(SETUP_SCAN_JOB_RINGS).min(hi);
                    *sum = *sum + scan.evaluate_rings(range_lo, range_hi)?;
                    range_lo = range_hi;
                }
            }
            Ok(acc)
        },
        |mut lhs: Vec<ScanSums<E>>, rhs: Vec<ScanSums<E>>| {
            for (sum, other) in lhs.iter_mut().zip(rhs) {
                *sum = *sum + other;
            }
            Ok(lhs)
        }
    )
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

fn prepare_reduced_direct<'s, F, E>(
    plan: &'s SetupContributionPlan<E>,
    setup: &'s AkitaExpandedSetup<F>,
    weights: &'s [ReducedDirectScanWeights<E>],
    partitions: &'s [GroupScanPartition<E>],
    split: ScanSplit,
) -> Result<PreparedScan<'s, E>, AkitaError>
where
    F: Field + CanonicalEncoding + MulBaseUnreduced<F>,
    E: ExtField<F> + MulBaseUnreduced<F>,
{
    let base_d = plan.projection_geometry().base_ring_dim();
    dispatch_for_field!(
        ProtocolDispatchSlot::Role(RingRole::Opening),
        F,
        base_d,
        |BASE_D| {
            let (required, materialized_rings) =
                scan_extent::<F, E, BASE_D>(plan, setup, partitions, true)?;
            if required > materialized_rings {
                let required_fields = required
                    .checked_mul(BASE_D)
                    .ok_or_else(|| AkitaError::InvalidSetup("setup extent overflow".into()))?;
                let derived = akita_types::derive_public_matrix_prefix::<F>(
                    required_fields,
                    &setup.descriptor().setup_seed,
                );
                let setup_view = derived.ring_view::<BASE_D>(1, required)?;
                let scan =
                    prepare_reduced_scan(plan, setup_view.as_slice(), weights, partitions, split)?;
                return Ok(PreparedScan::Evaluated(evaluate_alone::<F, E>(
                    scan.as_ref(),
                )?));
            }
            let setup_view = setup.shared_matrix().ring_view::<BASE_D>(1, required)?;
            prepare_reduced_scan(plan, setup_view.as_slice(), weights, partitions, split)
                .map(PreparedScan::Rings)
        }
    )
}

/// The sums of one ranged scan alone.
fn evaluate_alone<F, E: Field>(scan: &dyn RingRangeScan<E>) -> Result<ScanSums<E>, AkitaError> {
    evaluate_windows(&[scan], scan_window_fields::<F>())?
        .first()
        .copied()
        .ok_or_else(|| AkitaError::Internal("a scan batch lost its scan".into()))
}

/// Validate a scan's geometry against the setup, record its shape, and
/// return its footprint and the materialized shared-matrix rings.
fn scan_extent<F, E, const BASE_D: usize>(
    plan: &SetupContributionPlan<E>,
    setup: &AkitaExpandedSetup<F>,
    partitions: &[GroupScanPartition<E>],
    reduced_evaluation: bool,
) -> Result<(usize, usize), AkitaError>
where
    F: Field,
    E: Field,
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
    tracing::info!(
        required,
        groups = plan.groups().len(),
        logical_group_rings,
        max_b_terms,
        fused_groups = plan.groups().len() > 1,
        reduced_evaluation,
        base_d = BASE_D,
        final_a_ratio = plan.projection_geometry().a_ratio(),
        final_b_ratio = plan.projection_geometry().b_ratio(),
        final_d_ratio = plan.projection_geometry().d_ratio(),
        "setup scan shape"
    );
    let materialized_rings = setup.shared_matrix().num_field_elements() / BASE_D;
    let capacity_rings = setup.shared_matrix_capacity() / BASE_D;
    if plan.projection_geometry().base_ring_dim() != BASE_D || required > capacity_rings {
        return Err(AkitaError::InvalidSetup(
            "shared matrix is too small for selected verifier layout".into(),
        ));
    }
    Ok((required, materialized_rings))
}

#[allow(clippy::too_many_arguments)]
fn prepare_role_dims_direct<'s, F, E>(
    plan: &'s SetupContributionPlan<E>,
    setup: &'s AkitaExpandedSetup<F>,
    alpha_pows_a: &[E],
    alpha_pows_b: &[E],
    alpha_pows_d: &[E],
    weights: &'s [DirectScanWeights<E>],
    partitions: &'s [GroupScanPartition<E>],
    split: ScanSplit,
) -> Result<PreparedScan<'s, E>, AkitaError>
where
    F: Field + CanonicalEncoding + MulBaseUnreduced<F>,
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
        .map(|(((group, projections), weights), partition)| {
            ScanGroup::new(group, partition, weights, projections)
        })
        .collect::<Result<Vec<_>, _>>()?;

    dispatch_for_field!(
        ProtocolDispatchSlot::Role(RingRole::Opening),
        F,
        base_d,
        |BASE_D| {
            let (required, materialized_rings) =
                scan_extent::<F, E, BASE_D>(plan, setup, partitions, false)?;
            if base_pows.len() != BASE_D {
                return Err(AkitaError::InvalidSize {
                    expected: BASE_D,
                    actual: base_pows.len(),
                });
            }
            if required > materialized_rings {
                return evaluate_groups_fused_streaming::<F, _, BASE_D>(
                    plan,
                    setup,
                    materialized_rings,
                    required,
                    base_pows,
                    groups,
                    split,
                )
                .map(PreparedScan::Evaluated);
            }
            let setup_view = setup.shared_matrix().ring_view::<BASE_D>(1, required)?;
            weighted_scan::<F, E, BASE_D>(setup_view.as_slice(), base_pows, groups, split)
                .map(PreparedScan::Rings)
        }
    )
}

/// One group's view of a weighted setup scan.
#[derive(Clone)]
pub(super) struct ScanGroup<'a, E: Field> {
    partition: &'a GroupScanPartition<E>,
    weights: &'a DirectScanWeights<E>,
    /// A, B, and D role projections onto the base ring.
    projections: [RoleProjection<E>; 3],
}

impl<'a, E: Field> ScanGroup<'a, E> {
    pub(super) fn new(
        group: &SetupContributionGroupPlan<E>,
        partition: &'a GroupScanPartition<E>,
        weights: &'a DirectScanWeights<E>,
        projections: [RoleProjection<E>; 3],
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

/// `Σ_b w(b)·⟨ring_b, pows⟩` over the base rings of `setup`, where `w(b)`
/// adds every group's D/B/A weight at base ring `b`.
///
/// Each range assembles its rings' weights segment by segment, a block of
/// [`WEIGHT_BLOCK_RINGS`] at a time, then adds `w(b)·⟨ring_b, pows⟩` for every
/// nonzero-weight ring into one product sum.
///
/// Where `SUM_IS_EXACT` holds, both accumulators delay reduction, and both
/// stay inside the headroom it grants, so the delayed sums equal the reduced
/// ones. A weight slot collects at most `groups × (2 + B slice terms)`
/// products (one D, one per B slice term, and one A for each group whose
/// segment covers the ring), and a range sums at most
/// [`SETUP_SCAN_JOB_RINGS`] products. The general reduced path's bounds are
/// in `specs/verifier-setup-scan.md`.
///
/// A [`ScanSplit::ARole`] scan assembles the `A` weights in a second slot per
/// ring and sums their products in a second range accumulator. Each slot and
/// accumulator then holds a subset of the terms of the unsplit one, inside
/// the same headroom.
pub(super) fn weighted_scan<'a, F, E, const BASE_D: usize>(
    setup: &'a [CyclotomicRing<F, BASE_D>],
    pows: &[E],
    groups: Vec<ScanGroup<'a, E>>,
    split: ScanSplit,
) -> Result<Box<dyn RingRangeScan<E> + 'a>, AkitaError>
where
    F: Field + MulBaseUnreduced<F>,
    E: ExtField<F> + MulBaseUnreduced<F>,
{
    let pows: [E; BASE_D] = pows.try_into().map_err(|_| AkitaError::InvalidSize {
        expected: BASE_D,
        actual: pows.len(),
    })?;
    Ok(Box::new(WeightedScan {
        setup,
        coordinates: base_coordinates(&pows).map(Box::new),
        pows,
        groups,
        split,
    }))
}

struct WeightedScan<'a, F: Field, E: Field, const BASE_D: usize> {
    setup: &'a [CyclotomicRing<F, BASE_D>],
    pows: [E; BASE_D],
    /// `pows` by coordinate for a degree-2 extension ([`base_coordinates`]).
    coordinates: Option<Box<[[F; BASE_D]; 2]>>,
    groups: Vec<ScanGroup<'a, E>>,
    split: ScanSplit,
}

impl<F, E, const BASE_D: usize> RingRangeScan<E> for WeightedScan<'_, F, E, BASE_D>
where
    F: Field + MulBaseUnreduced<F>,
    E: ExtField<F> + MulBaseUnreduced<F>,
{
    fn base_ring_dim(&self) -> usize {
        BASE_D
    }

    fn rings(&self) -> usize {
        self.setup.len()
    }

    fn evaluate_rings(&self, lo: usize, hi: usize) -> Result<ScanSums<E>, AkitaError> {
        if E::SUM_IS_EXACT {
            self.evaluate_rings_with::<DelayedProductSum<E>>(lo, hi)
        } else {
            self.evaluate_rings_with::<CanonicalProductSum<E>>(lo, hi)
        }
    }
}

impl<F, E, const BASE_D: usize> WeightedScan<'_, F, E, BASE_D>
where
    F: Field + MulBaseUnreduced<F>,
    E: ExtField<F> + MulBaseUnreduced<F>,
{
    fn evaluate_rings_with<A: ProductSum<E>>(
        &self,
        lo: usize,
        hi: usize,
    ) -> Result<ScanSums<E>, AkitaError> {
        let (pows, groups, split) = (&self.pows, self.groups.as_slice(), self.split);
        // The degree is a constant, so every other field compiles to
        // `dot_base` alone.
        let dot = |ring: &CyclotomicRing<F, BASE_D>| match &self.coordinates {
            Some(coordinates) if E::DEGREE == 2 => coordinate_dot(coordinates, ring.coefficients()),
            _ => E::dot_base(pows, ring.coefficients()),
        };
        let setup = self.setup.get(lo..hi).ok_or(AkitaError::InvalidProof)?;
        let mut sum = A::zero();
        let mut a_sum = A::zero();
        let mut job_slots: [A; WEIGHT_BLOCK_RINGS] = std::array::from_fn(|_| A::zero());
        let mut a_job_slots: Option<[A; WEIGHT_BLOCK_RINGS]> = None;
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
                            sum.add_product(weight, dot(ring));
                        }
                    }
                }
                ScanSplit::ARole => {
                    let a_block_slots = a_job_slots
                        .get_or_insert_with(|| std::array::from_fn(|_| A::zero()))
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
                        let dot = dot(ring);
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
        Ok(ScanSums {
            rest: sum.finish(),
            a_role: a_sum.finish(),
        })
    }
}

/// Most base rings one call of [`RingRangeScan::evaluate_rings`] sums: the
/// bound on the terms of one range accumulator. A window, the parallel unit
/// of a pass, holds at most this many rings of a scan whose base ring
/// dimension is at least its field count over this; a scan with more rings
/// in a window evaluates them in several ranges.
pub(super) const SETUP_SCAN_JOB_RINGS: usize = 2048;

/// Base rings whose weights a scan job assembles before contracting them.
///
/// The block's weight slots live on the stack and stay in the L1 cache: a
/// canonical fp128 slot is 16 bytes (2 KiB a block), and a delayed product sum
/// for the quartic fp32 or quadratic fp64 extension is 64 bytes (8 KiB).
const WEIGHT_BLOCK_RINGS: usize = 128;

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
            let [a, b, d] = &group.projections;
            add_segment_weights(
                segment_slots,
                segment_a_slots,
                overlap,
                segment,
                group.weights,
                [a, b, d],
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
    groups: Vec<ScanGroup<'_, E>>,
    split: ScanSplit,
) -> Result<ScanSums<E>, AkitaError>
where
    F: Field + CanonicalEncoding + MulBaseUnreduced<F>,
    E: ExtField<F> + MulBaseUnreduced<F>,
{
    if groups.len() != plan.groups().len() {
        return Err(AkitaError::InvalidSetup(
            "cached setup scan geometry is malformed".into(),
        ));
    }
    let mut total = ScanSums::zero();
    if materialized_rings > 0 {
        let prefix_view = setup
            .shared_matrix()
            .ring_view::<BASE_D>(1, materialized_rings)?;
        let prefix = weighted_scan::<F, E, BASE_D>(
            prefix_view.as_slice(),
            base_pows,
            groups.clone(),
            split,
        )?;
        total = total + evaluate_alone::<F, E>(prefix.as_ref())?;
    }
    let groups = groups.as_slice();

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
                        let (weights, a_weights) = &weights;
                        let (rest, a_role) = paired::contract::<F, E, BASE_D>(
                            paired,
                            start_page_base + batch_idx * batch_width,
                            rings_per_page,
                            base_pows,
                            weights,
                            a_weights.as_deref(),
                        );
                        return Ok(acc + ScanSums { rest, a_role });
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
        F: Field + CanonicalEncoding + MulBaseUnreduced<F>,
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
    F: Field + MulBaseUnreduced<F>,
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
