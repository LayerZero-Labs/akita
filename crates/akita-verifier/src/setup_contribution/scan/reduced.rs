use super::*;
use jolt_field::Unreduced;
use kernels::{base_coordinates, coordinate_dot};

/// One distinct coefficient functional over the shared setup base rings.
///
/// Equal role functionals share a class, so their scalar weights are added
/// before evaluating a setup ring. Mixed role dimensions naturally form
/// separate classes and need no alternate scan implementation.
struct ReducedFunctionalClass<'a, E> {
    functional: &'a [E],
    /// A power of two, validated by [`reduced_functional_classes`].
    ratio: usize,
}

impl<'a, E> ReducedFunctionalClass<'a, E> {
    fn chunk<const D: usize>(&self, base_idx: usize) -> Result<&'a [E], AkitaError> {
        // `ratio` is a power of two, so the mask is the remainder.
        let chunk = base_idx & (self.ratio - 1);
        let start = chunk.checked_mul(D).ok_or_else(|| {
            AkitaError::InvalidSetup("coefficient functional offset overflow".into())
        })?;
        let end = start.checked_add(D).ok_or_else(|| {
            AkitaError::InvalidSetup("coefficient functional extent overflow".into())
        })?;
        self.functional
            .get(start..end)
            .ok_or(AkitaError::InvalidProof)
    }
}

struct ReducedScanGroup<'a, E> {
    e: &'a [E],
    t: &'a [E],
    z: &'a [E],
    /// `log2` of each role's power-of-two projection ratio: a base ring's
    /// role ring is its index shifted right by it.
    role_shifts: [u32; 3],
    role_classes: [usize; 3],
}

type ReducedFunctionalClasses<'a, E> = (
    Vec<ReducedFunctionalClass<'a, E>>,
    Vec<ReducedScanGroup<'a, E>>,
);

/// The reduced scan over `setup`, the materialized base rings of its
/// footprint.
pub(super) fn prepare_reduced_scan<'a, F, E, const BASE_D: usize>(
    plan: &'a SetupContributionPlan<E>,
    setup: &'a [CyclotomicRing<F, BASE_D>],
    weights: &'a [ReducedDirectScanWeights<E>],
    partitions: &'a [GroupScanPartition<E>],
    split: ScanSplit,
) -> Result<Box<dyn RingRangeScan<E> + 'a>, AkitaError>
where
    F: Field + MulBaseUnreduced<F>,
    E: ExtField<F> + MulBaseUnreduced<F>,
{
    let (functional_classes, scan_groups) = reduced_functional_classes::<_, BASE_D>(plan, weights)?;
    if partitions.len() != plan.groups().len() {
        return Err(AkitaError::InvalidSetup(
            "cached setup scan geometry is malformed".into(),
        ));
    }
    // A single base-ring functional is independent of the physical ring
    // index, so the scan is the lifted weighted scan with that functional as
    // its powers and identity role projections. Mixed dimensions or distinct
    // functionals retain the general per-class path.
    if let [class] = functional_classes.as_slice() {
        if class.ratio == 1 {
            let groups = plan
                .groups()
                .iter()
                .zip(weights)
                .zip(partitions)
                .map(|((group, direct), partition)| {
                    ScanGroup::new(
                        group,
                        partition,
                        &direct.weights,
                        [
                            RoleProjection::Identity,
                            RoleProjection::Identity,
                            RoleProjection::Identity,
                        ],
                    )
                })
                .collect::<Result<Vec<_>, _>>()?;
            return weighted_scan::<F, E, BASE_D>(setup, class.functional, groups, split);
        }
    }
    if plan.d_weights().len() != plan.d_rows() || scan_groups.len() != plan.groups().len() {
        return Err(AkitaError::InvalidSetup(
            "cached setup scan geometry is malformed".into(),
        ));
    }
    super::ensure_partitions_fit_required(partitions, setup.len())?;
    let class_coordinates = if E::DEGREE == 2 {
        functional_classes
            .iter()
            .map(|class| {
                let (chunks, _) = class.functional.as_chunks::<BASE_D>();
                chunks.iter().filter_map(base_coordinates).collect()
            })
            .collect()
    } else {
        Vec::new()
    };
    Ok(Box::new(ReducedScan {
        setup,
        class_coordinates,
        functional_classes,
        scan_groups,
        partitions,
        split,
    }))
}

fn reduced_functional_classes<'a, E: Field, const BASE_D: usize>(
    plan: &SetupContributionPlan<E>,
    weights: &'a [ReducedDirectScanWeights<E>],
) -> Result<ReducedFunctionalClasses<'a, E>, AkitaError> {
    if plan.groups().len() != weights.len() {
        return Err(AkitaError::InvalidSetup(
            "reduced setup scan group count is malformed".into(),
        ));
    }
    let capacity = checked::product([weights.len(), 3])
        .ok_or_else(|| AkitaError::InvalidSetup("reduced functional count overflow".into()))?;
    let mut classes = Vec::new();
    classes
        .try_reserve_exact(capacity)
        .map_err(|_| AkitaError::InvalidSetup("too many reduced functionals".into()))?;
    let mut scan_groups = Vec::new();
    scan_groups
        .try_reserve_exact(weights.len())
        .map_err(|_| AkitaError::InvalidSetup("too many reduced groups".into()))?;

    for (group, direct) in plan.groups().iter().zip(weights) {
        let ratios = [group.a_ratio(), group.b_ratio(), group.d_ratio()];
        let mut group_classes = [0usize; 3];
        for (role_index, (role, ratio)) in direct.roles.iter().zip(ratios).enumerate() {
            let expected_len = ratio.checked_mul(BASE_D).ok_or_else(|| {
                AkitaError::InvalidSetup("reduced functional extent overflow".into())
            })?;
            if !ratio.is_power_of_two() || role.functional.len() != expected_len {
                return Err(AkitaError::InvalidSetup(
                    "reduced functional does not match its setup projection".into(),
                ));
            }
            let class = if let Some(class) =
                classes
                    .iter()
                    .position(|candidate: &ReducedFunctionalClass<'_, E>| {
                        candidate.ratio == ratio && candidate.functional == role.functional.as_ref()
                    }) {
                class
            } else {
                classes.push(ReducedFunctionalClass {
                    functional: &role.functional,
                    ratio,
                });
                classes.len() - 1
            };
            group_classes[role_index] = class;
        }
        scan_groups.push(ReducedScanGroup {
            e: &direct.weights.e,
            t: &direct.weights.t,
            z: &direct.weights.z,
            role_shifts: ratios.map(usize::trailing_zeros),
            role_classes: group_classes,
        });
    }
    Ok((classes, scan_groups))
}

struct ReducedScan<'a, F: Field, E: Field, const BASE_D: usize> {
    setup: &'a [CyclotomicRing<F, BASE_D>],
    functional_classes: Vec<ReducedFunctionalClass<'a, E>>,
    /// Each class's functional by chunk and coordinate for a degree-2
    /// extension ([`base_coordinates`]); empty otherwise.
    class_coordinates: Vec<Vec<[[F; BASE_D]; 2]>>,
    scan_groups: Vec<ReducedScanGroup<'a, E>>,
    partitions: &'a [GroupScanPartition<E>],
    split: ScanSplit,
}

impl<F, E, const BASE_D: usize> RingRangeScan<E> for ReducedScan<'_, F, E, BASE_D>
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

impl<F, E, const BASE_D: usize> ReducedScan<'_, F, E, BASE_D>
where
    F: Field + MulBaseUnreduced<F>,
    E: ExtField<F> + MulBaseUnreduced<F>,
{
    fn evaluate_rings_with<A: ProductSum<E>>(
        &self,
        lo: usize,
        hi: usize,
    ) -> Result<ScanSums<E>, AkitaError> {
        let (functional_classes, scan_groups, partitions, split) = (
            self.functional_classes.as_slice(),
            self.scan_groups.as_slice(),
            self.partitions,
            self.split,
        );
        let setup = self.setup.get(lo..hi).ok_or(AkitaError::InvalidProof)?;
        let mut segment_cursors = partitions
            .iter()
            .map(|partition| {
                partition
                    .segments
                    .partition_point(|segment| segment.hi <= lo)
            })
            .collect::<Vec<_>>();
        let new_scalars = || {
            (0..functional_classes.len())
                .map(|_| A::zero())
                .collect::<Vec<_>>()
        };
        let mut class_scalars = new_scalars();
        // The `A` scalars of a split scan, by class.
        let mut a_class_scalars = match split {
            ScanSplit::Total => None,
            ScanSplit::ARole => Some(new_scalars()),
        };
        let mut term = A::zero();
        let mut a_term = A::zero();
        for (offset, ring) in setup.iter().enumerate() {
            let base_idx = lo.checked_add(offset).ok_or(AkitaError::InvalidProof)?;
            for ((partition, direct), cursor) in
                partitions.iter().zip(scan_groups).zip(&mut segment_cursors)
            {
                while partition
                    .segments
                    .get(*cursor)
                    .is_some_and(|segment| segment.hi <= base_idx)
                {
                    *cursor += 1;
                }
                let Some(segment) = partition.segments.get(*cursor) else {
                    continue;
                };
                if base_idx < segment.lo || base_idx >= segment.hi {
                    continue;
                }
                add_reduced_functional_products(
                    base_idx,
                    segment,
                    direct,
                    &mut class_scalars,
                    a_class_scalars.as_deref_mut(),
                )?;
            }
            for (index, (class, scalar)) in functional_classes
                .iter()
                .zip(&mut class_scalars)
                .enumerate()
            {
                let scalar = std::mem::replace(scalar, A::zero()).finish();
                let a_scalar = match a_class_scalars.as_deref_mut() {
                    Some(a_scalars) => std::mem::replace(
                        a_scalars.get_mut(index).ok_or(AkitaError::InvalidProof)?,
                        A::zero(),
                    )
                    .finish(),
                    None => E::zero(),
                };
                if scalar.is_zero() && a_scalar.is_zero() {
                    continue;
                }
                // The degree is a constant, so every other field compiles to
                // `dot_base` alone.
                let dot = if E::DEGREE == 2 {
                    let coordinates = self
                        .class_coordinates
                        .get(index)
                        .and_then(|chunks| chunks.get(base_idx & (class.ratio - 1)))
                        .ok_or(AkitaError::InvalidProof)?;
                    coordinate_dot(coordinates, ring.coefficients())
                } else {
                    let functional = class.chunk::<BASE_D>(base_idx)?;
                    MulBaseUnreduced::dot_base(functional, ring.coefficients())
                };
                if !scalar.is_zero() {
                    term.add_product(dot, scalar);
                }
                if !a_scalar.is_zero() {
                    a_term.add_product(dot, a_scalar);
                }
            }
        }
        Ok(ScanSums {
            rest: term.finish(),
            a_role: a_term.finish(),
        })
    }
}

#[inline(always)]
fn add_reduced_functional_products<E, A>(
    base_idx: usize,
    segment: &GroupSetupSegment<E>,
    group: &ReducedScanGroup<'_, E>,
    output: &mut [A],
    a_output: Option<&mut [A]>,
) -> Result<(), AkitaError>
where
    E: Field + Unreduced,
    A: ProductSum<E>,
{
    let [a_shift, b_shift, d_shift] = group.role_shifts;
    let [a_class, b_class, d_class] = group.role_classes;
    if segment.has_d {
        let role_idx = base_idx >> d_shift;
        let eq_idx = role_idx
            .checked_sub(segment.d_start_abs)
            .ok_or(AkitaError::InvalidProof)?;
        let equality = *group.e.get(eq_idx).ok_or(AkitaError::InvalidProof)?;
        output
            .get_mut(d_class)
            .ok_or(AkitaError::InvalidProof)?
            .add_product(segment.d_weight, equality);
    }
    if segment.has_b {
        let role_idx = base_idx >> b_shift;
        let local = role_idx
            .checked_sub(segment.b_start_abs)
            .ok_or(AkitaError::InvalidProof)?;
        let output = output.get_mut(b_class).ok_or(AkitaError::InvalidProof)?;
        for term in segment.b_terms.iter() {
            let logical = term
                .logical_start
                .checked_add(local)
                .and_then(|index| group.t.get(index))
                .copied()
                .ok_or(AkitaError::InvalidProof)?;
            output.add_product(term.row_weight, logical);
        }
    }
    if segment.has_a {
        let role_idx = base_idx >> a_shift;
        let eq_idx = role_idx
            .checked_sub(segment.a_start_abs)
            .ok_or(AkitaError::InvalidProof)?;
        let equality = *group.z.get(eq_idx).ok_or(AkitaError::InvalidProof)?;
        a_output
            .unwrap_or(output)
            .get_mut(a_class)
            .ok_or(AkitaError::InvalidProof)?
            .add_product(segment.a_row_weight, equality);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use jolt_field::{FpExt4, Prime32Offset99, Ring};

    type F = Prime32Offset99;
    type E = FpExt4<F>;

    fn extension(seed: u64) -> E {
        E::from_base_fn(|coordinate| F::from_u64(seed + coordinate as u64 * 17))
    }

    #[test]
    fn delayed_product_sum_matches_canonical_fp32() {
        const { assert!(E::SUM_IS_EXACT) };
        let mut delayed = DelayedProductSum::<E>::zero();
        let mut canonical = CanonicalProductSum::<E>::zero();
        for index in 0..4096 {
            let lhs = extension(3 * index + 1);
            let rhs = extension(5 * index + 7);
            delayed.add_product(lhs, rhs);
            canonical.add_product(lhs, rhs);
        }
        assert_eq!(delayed.finish(), canonical.finish());
    }
}
