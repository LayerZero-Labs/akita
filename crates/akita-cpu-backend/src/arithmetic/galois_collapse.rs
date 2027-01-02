//! Message, partials and quotient correction from the uncommitted p_i.

use super::coefficient_packing_fold::{accumulate_sparse_fold, uncollapsed_coefficient};
use crate::opaque::SubringCoefficientPackingPartials;
use akita_challenges::Challenges;
use akita_error::AkitaError;
use akita_types::{FpExtEncoding, GaloisCollapse, SubringCoefficientPackingTables};
use jolt_field::solinas::parallel::*;
use jolt_field::Field;
use std::sync::Arc;

fn inconsistent() -> AkitaError {
    AkitaError::InvalidInput("inconsistent Galois collapse inputs".into())
}

pub(crate) type CollapseGroup<'a, F, E> = (
    &'a SubringCoefficientPackingTables<E>,
    &'a [SubringCoefficientPackingPartials<F>],
);

/// Sum the branch matrices before interpolating. For each j we compute
/// R_d = sum_i p_(i,j) sigma^(-d)(u_i). Then M[r,t] receives
/// sigma^(-r)(R_(t-r)) omega_t(j), costing k B + k^2 products per j.
pub(crate) fn collapse_message<'a, F: Field + 'a, E: FpExtEncoding<F> + 'a>(
    groups: impl Iterator<Item = Result<CollapseGroup<'a, F, E>, AkitaError>>,
    mut gamma: &[E],
) -> Result<Vec<E>, AkitaError> {
    let mut matrix = [[E::zero(); 4]; 4];
    let k = E::DEGREE;
    let mut last_maps = None;
    for group in groups {
        let (tables, partials) = group?;
        let geometry = tables.point().geometry();
        let s = geometry.challenge_subring_dimension();
        let maps = GaloisCollapse::<F, E>::new(s)?;
        let omega = maps.omega_branches(tables.tail_weights())?;
        let (coefficients, rest) = gamma
            .split_at_checked(partials.len())
            .ok_or_else(inconsistent)?;
        gamma = rest;
        let mut pairs = Vec::new();
        for (partial, &g) in partials.iter().zip(coefficients) {
            if partial.geometry() != geometry
                || geometry.extension_degree() != k
                || partial.num_live_blocks() != tables.live_block_weights().len()
                || partial.transformed.is_some()
            {
                return Err(inconsistent());
            }
            for (block, &w) in partial
                .coordinates()
                .chunks_exact(geometry.uncollapsed_width())
                .zip(tables.live_block_weights())
            {
                let u = g * w;
                let mut conjugates = [E::zero(); 4];
                for (d, slot) in conjugates.iter_mut().take(k).enumerate() {
                    *slot = maps.inverse_frobenius(u, d);
                }
                pairs.push((block, conjugates));
            }
        }
        // Read each block contiguously within a tile and keep its sums on the stack.
        const TILE: usize = 16;
        let add = |mut left: [[E; 4]; 4], right: [[E; 4]; 4]| {
            for (row, terms) in left.iter_mut().zip(right) {
                for (slot, term) in row.iter_mut().zip(terms) {
                    *slot += term;
                }
            }
            left
        };
        let group_matrix = cfg_fold_reduce!(
            0..s.div_ceil(TILE),
            || [[E::zero(); 4]; 4],
            |mut result, tile| {
                let indices = tile * TILE..s.min((tile + 1) * TILE);
                let mut tile_sums = [[E::zero(); 4]; TILE];
                for (block, conjugates) in &pairs {
                    for (j, sums) in indices.clone().zip(&mut tile_sums) {
                        let p = uncollapsed_coefficient::<F, E>(block, s, j);
                        for (sum, &u) in sums.iter_mut().take(k).zip(conjugates) {
                            *sum += p * u;
                        }
                    }
                }
                for (j, sums) in indices.zip(&tile_sums) {
                    for (r, row) in result.iter_mut().take(k).enumerate() {
                        for (t, (slot, taps)) in row.iter_mut().zip(&omega).enumerate() {
                            *slot += maps.inverse_frobenius(sums[(t + k - r) % k], r) * taps[j];
                        }
                    }
                }
                result
            },
            add
        );
        matrix = add(matrix, group_matrix);
        last_maps = Some(maps);
    }
    let maps = last_maps.ok_or_else(inconsistent)?;
    if !gamma.is_empty() {
        return Err(inconsistent());
    }
    let mut message = Vec::with_capacity(2 * (k - 1));
    for (r, row) in matrix.iter().take(k - 1).enumerate() {
        message.push(row[r]);
    }
    for n in k..2 * k - 1 {
        let weights = maps.lagrange_weights(E::from_u64(n as u64))?;
        let mut value = E::zero();
        for (row, &left) in matrix.iter().zip(&weights) {
            value += left
                * row
                    .iter()
                    .zip(&weights)
                    .map(|(&m, &right)| m * right)
                    .sum::<E>();
        }
        message.push(value);
    }
    Ok(message)
}

pub(crate) fn collapse_partials<F: Field, E: FpExtEncoding<F>>(
    partials: &mut [SubringCoefficientPackingPartials<F>],
    kappa: &[E],
) -> Result<(), AkitaError> {
    let geometry = partials.first().ok_or_else(inconsistent)?.geometry();
    let s = geometry.challenge_subring_dimension();
    let maps = GaloisCollapse::<F, E>::new(s)?;
    let transform = maps.t_kappa(kappa)?;
    for partial in partials {
        if partial.geometry() != geometry
            || geometry.extension_degree() != E::DEGREE
            || partial.transformed.is_some()
        {
            return Err(inconsistent());
        }
        let mut output = vec![F::zero(); partial.num_live_blocks() * s];
        cfg_chunks_mut!(&mut partial.coordinates, geometry.uncollapsed_width())
            .zip(cfg_chunks_mut!(&mut output, s))
            .for_each(|(block, e)| {
                for j in 0..s {
                    let value = transform(uncollapsed_coefficient(block, s, j));
                    for (plane, &coordinate) in block.chunks_exact_mut(s).zip(value.ext_coords()) {
                        plane[j] = coordinate;
                    }
                    for (offset, coefficient) in maps.iota(value) {
                        let index = offset + j;
                        if index < s {
                            e[index] += coefficient;
                        } else {
                            e[index - s] -= coefficient;
                        }
                    }
                }
            });
        partial.transformed = Some(Arc::new(std::mem::replace(
            &mut partial.coordinates,
            output,
        )));
    }
    Ok(())
}

/// The extension coefficients of the contracted Z are the negacyclic fold
/// of T_kappa(p_i). Embed only their high half, avoiding a second scan of Z.
pub(crate) fn subtract_z_high_half<F: Field, E: FpExtEncoding<F>>(
    partials: &[SubringCoefficientPackingPartials<F>],
    challenges: &Challenges,
    quotient: &mut [F],
) -> Result<(), AkitaError> {
    let s = quotient.len();
    let maps = GaloisCollapse::<F, E>::new(s)?;
    let mut folded = vec![F::zero(); E::DEGREE * s];
    for (partial, batch) in partials.iter().zip(
        challenges
            .as_slice()
            .chunks_exact(challenges.num_live_blocks_per_claim()),
    ) {
        let transformed = partial.transformed.as_ref().ok_or_else(inconsistent)?;
        for (block, c) in transformed.chunks_exact(folded.len()).zip(batch) {
            for (out, plane) in folded.chunks_exact_mut(s).zip(block.chunks_exact(s)) {
                accumulate_sparse_fold(out, None, plane, c);
            }
        }
    }
    for j in 0..s {
        for (offset, value) in maps.iota(uncollapsed_coefficient(&folded, s, j)) {
            if offset + j >= s {
                quotient[offset + j - s] -= value;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::opaque::{
        fold_coefficient_packing_group, CpuBackend, DensePoly, RootOpeningSource,
        SubringCoefficientPackingBatchKernel, SubringCoefficientPackingPlan,
    };
    use akita_challenges::SparseChallenge;
    use akita_params::{BasisMode, SubringCoefficientPackingGeometry};
    use akita_types::{
        galois_collapse::reference::{Fold, Group, Pair},
        PreparedSubringCoefficientPackingPoint,
    };
    use jolt_field::{
        CanonicalEncoding, Ext2, FpExt4, MulBaseUnreduced, Prime32Offset99, Prime64Offset59,
    };

    fn check<F: Field + CanonicalEncoding, E: FpExtEncoding<F> + MulBaseUnreduced<F>>() {
        const D: usize = 256;
        const S: usize = 64;
        const RHO: usize = D / S;
        let geometry = SubringCoefficientPackingGeometry::try_new(E::DEGREE, D, S).unwrap();
        let element = |seed: usize| E::from_base_fn(|b| F::from_u64((seed * (b + 3) + 7) as u64));
        for mode in [BasisMode::Lagrange, BasisMode::Monomial] {
            let mut inputs = Vec::new();
            let mut groups = Vec::new();
            let mut gammas = Vec::new();
            for claims in [1, 2] {
                let point = (0..10)
                    .map(|j| element(31 * claims + j))
                    .collect::<Vec<_>>();
                let prepared =
                    PreparedSubringCoefficientPackingPoint::new(geometry, mode, 4, 2, 10, &point)
                        .unwrap();
                let tables = SubringCoefficientPackingTables::new(prepared).unwrap();
                let gamma = (0..claims)
                    .map(|i| element(10 * claims + i))
                    .collect::<Vec<_>>();
                gammas.extend_from_slice(&gamma);
                let mut pairs = Vec::new();
                let mut sparse = Vec::new();
                let mut polys = Vec::new();
                for claim in 0..claims {
                    let values = (0..4 * D)
                        .map(|j| F::from_u64(((j * 31 + claim * 5 + claims) % 67) as u64))
                        .collect::<Vec<_>>();
                    for (i, block) in values.chunks_exact(2 * D).enumerate() {
                        let f = block
                            .chunks_exact(D)
                            .flat_map(|row| {
                                (0..RHO).map(move |a| {
                                    row.iter().skip(a).step_by(RHO).copied().collect()
                                })
                            })
                            .collect();
                        let shift = 1 + 2 * claim + i;
                        let mut c = vec![F::zero(); S];
                        c[shift] = F::from_i64(-2);
                        c[S - 1] = F::one();
                        pairs.push(Pair { f, c });
                        sparse.push(SparseChallenge {
                            positions: vec![shift as u32, (S - 1) as u32].into(),
                            coeffs: vec![-2, 1].into(),
                        });
                    }
                    polys.push(DensePoly::from_field_evals(10, values).unwrap());
                }
                inputs.push(Group {
                    point: [
                        point[..2].to_vec(),
                        point[2..8].to_vec(),
                        point[8..9].to_vec(),
                        point[9..].to_vec(),
                    ],
                    gamma,
                    pairs,
                });
                let refs = polys.iter().collect::<Vec<_>>();
                let batch =
                    <DensePoly<F> as RootOpeningSource<F, D>>::opening_batch(&refs).unwrap();
                let partials = CpuBackend::<F, E>::for_arithmetic_tests()
                    .coefficient_packing_partials_batch(
                        None,
                        batch,
                        SubringCoefficientPackingPlan { tables: &tables },
                    )
                    .unwrap();
                groups.push((
                    tables,
                    partials,
                    Challenges::from_sparse(sparse, 2, claims).unwrap(),
                ));
            }
            let reference = Fold::evaluate(&inputs, mode, element(113), element(179)).unwrap();
            let message = collapse_message(
                groups
                    .iter()
                    .map(|(tables, partials, _)| Ok((tables, partials.as_slice()))),
                &gammas,
            )
            .unwrap();
            assert_eq!(message, reference.message);
            for ((_, partials, challenges), expected) in groups.iter_mut().zip(&reference.groups) {
                collapse_partials(partials, &reference.kappa).unwrap();
                let coordinates = partials
                    .iter()
                    .flat_map(|p| p.coordinates().chunks_exact(S))
                    .collect::<Vec<_>>();
                assert_eq!(coordinates, expected.e);
                let product =
                    fold_coefficient_packing_group::<F, E>(geometry, partials, challenges).unwrap();
                assert_eq!(
                    product.quotient_high_half_base_field_coordinates(),
                    expected.quotient
                );
            }
        }
    }

    #[test]
    fn grouped_collapse_matches_dense_forms_and_both_quotient_products() {
        check::<Prime32Offset99, FpExt4<Prime32Offset99>>();
        check::<Prime64Offset59, Ext2<Prime64Offset59>>();
    }
}
