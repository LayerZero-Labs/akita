//! Little-endian, budgeted equality-table entry points backed by `jolt-poly`.
//!
//! Akita stores evaluation-point coordinates in little-endian (`LOW_TO_HIGH`)
//! order and enforces [`MAX_MATERIALIZED_EQ_TABLE_BYTES`] with fallible
//! [`AkitaError`] reporting on every materialized equality table. The core
//! builders, tensor tables, and Gruen split-equality state live in `jolt-poly`.

use akita_error::AkitaError;
use jolt_field::Field;
use jolt_poly::{BindingOrder, EqPolynomial, MleError, PointRef};

pub use jolt_poly::{
    Budget, EqTableError, GruenSplitEqPolynomial, PreparedLinearRecovery, TensorEqTable,
};

/// Maximum memory budget for one materialized equality-table allocation family.
///
/// This is deliberately separate from serialization's generic sequence cap:
/// equality tables may be larger than serialized proof vectors, but verifier-
/// reachable code still needs an explicit allocation ceiling.
pub const MAX_MATERIALIZED_EQ_TABLE_BYTES: usize = 1 << 30;

/// Allocation policy enforced on every Akita equality table and split-eq state.
pub const EQ_TABLE_BUDGET: Budget = Budget {
    max_bytes: MAX_MATERIALIZED_EQ_TABLE_BYTES,
};

/// Map a `jolt-poly` equality-table error to [`AkitaError`].
#[inline]
pub fn eq_table_error(error: EqTableError) -> AkitaError {
    match error {
        EqTableError::LengthMismatch { expected, got } => AkitaError::InvalidSize {
            expected,
            actual: got,
        },
        other => AkitaError::InvalidInput(other.to_string()),
    }
}

/// Compute `eq(x, y) = Πᵢ (xᵢ yᵢ + (1 − xᵢ)(1 − yᵢ))`.
///
/// # Errors
///
/// Returns [`AkitaError::InvalidSize`] if `x.len() != y.len()`.
#[inline]
pub fn eq_mle<E: Field>(x: &[E], y: &[E]) -> Result<E, AkitaError> {
    jolt_poly::try_eq_mle(x, y).map_err(|err| match err {
        MleError::EqualityArityMismatch { left, right } => AkitaError::InvalidSize {
            expected: left,
            actual: right,
        },
        other => AkitaError::InvalidInput(other.to_string()),
    })
}

/// Compute the little-endian equality table `{ eq(r, x) : x ∈ {0,1}^n }`.
///
/// # Errors
///
/// Returns an error if the table dimension overflows, exceeds
/// [`MAX_MATERIALIZED_EQ_TABLE_BYTES`], or fails allocation.
#[track_caller]
#[inline]
pub fn eq_evals<E: Field>(r: &[E]) -> Result<Vec<E>, AkitaError> {
    EqPolynomial::evals_in(&PointRef::low_to_high(r), None, EQ_TABLE_BUDGET).map_err(eq_table_error)
}

/// Compute the little-endian equality table `{ eq(r, x) : x ∈ {0,1}^n }` and
/// apply `map` to each materialized entry.
///
/// # Errors
///
/// Returns an error if the table dimension overflows, exceeds
/// [`MAX_MATERIALIZED_EQ_TABLE_BYTES`], or fails allocation.
#[track_caller]
#[inline]
pub fn eq_evals_mapped<E, G>(r: &[E], map: G) -> Result<Vec<E>, AkitaError>
where
    E: Field,
    G: Fn(E) -> E + Sync,
{
    EqPolynomial::evals_mapped_in(&PointRef::low_to_high(r), None, map, EQ_TABLE_BUDGET)
        .map_err(eq_table_error)
}

/// Compute the first `len` entries of the little-endian equality table.
///
/// # Errors
///
/// Returns an error if `len` exceeds `2^|r|`, if the dimension overflows,
/// or if the requested prefix exceeds [`MAX_MATERIALIZED_EQ_TABLE_BYTES`].
#[track_caller]
#[inline]
pub fn eq_evals_prefix<E: Field>(r: &[E], len: usize) -> Result<Vec<E>, AkitaError> {
    EqPolynomial::evals_prefix_in(&PointRef::low_to_high(r), None, len, EQ_TABLE_BUDGET)
        .map_err(eq_table_error)
}

/// Sum the first `len` entries of the little-endian equality table in `O(|r|)`
/// field operations without materializing the table.
///
/// # Errors
///
/// Returns an error if the table dimension overflows or `len > 2^|r|`.
#[track_caller]
#[inline]
pub fn eq_prefix_sum<E: Field>(r: &[E], len: usize) -> Result<E, AkitaError> {
    EqPolynomial::prefix_sum_in(&PointRef::low_to_high(r), len, EQ_TABLE_BUDGET)
        .map_err(eq_table_error)
}

/// Build a Dao-Thaler / Gruen two-factor equality table for little-endian
/// `point`, with `point.len() / 2` low (inner) variables and the remaining
/// high (outer) variables.
///
/// # Errors
///
/// Returns an error if either factor overflows, exceeds
/// [`MAX_MATERIALIZED_EQ_TABLE_BYTES`], or fails allocation.
#[track_caller]
#[inline]
pub fn tensor_eq_table<E: Field>(point: &[E]) -> Result<TensorEqTable<E>, AkitaError> {
    let outer_vars = point.len().div_ceil(2);
    TensorEqTable::from_point_in(
        &PointRef::low_to_high(point),
        E::one(),
        outer_vars,
        EQ_TABLE_BUDGET,
    )
    .map_err(eq_table_error)
}

/// Build a [`GruenSplitEqPolynomial`] for little-endian `tau` binding
/// low-to-high (`tau[0]` first) with an optional leading scalar.
///
/// # Errors
///
/// Returns [`AkitaError::InvalidSize`] if `tau` is empty, or an error if a
/// cached factor exceeds [`MAX_MATERIALIZED_EQ_TABLE_BYTES`] or fails
/// allocation.
#[track_caller]
#[inline]
pub fn gruen_split_eq<E: Field>(
    tau: &[E],
    initial_scalar: Option<E>,
) -> Result<GruenSplitEqPolynomial<E>, AkitaError> {
    if tau.is_empty() {
        return Err(AkitaError::InvalidSize {
            expected: 1,
            actual: 0,
        });
    }
    GruenSplitEqPolynomial::from_point_in(
        &PointRef::low_to_high(tau),
        BindingOrder::LowToHigh,
        initial_scalar,
        EQ_TABLE_BUDGET,
    )
    .map_err(eq_table_error)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::poly::fold_evals_in_place;
    use jolt_field::{Fp64, One, Prime128Offset275, Ring, Zero};
    use rand::rngs::StdRng;
    use rand::SeedableRng;
    use std::mem;

    type F = Fp64<4294967197>;

    #[test]
    fn little_endian_evals_prefix_and_tensor_match_mle() {
        let mut rng = StdRng::seed_from_u64(0xEA10);
        for n in 0..8usize {
            let r: Vec<F> = (0..n).map(|_| F::random(&mut rng)).collect();
            let table = eq_evals(&r).unwrap();
            assert_eq!(table.len(), 1 << n);
            for (idx, &val) in table.iter().enumerate() {
                let bits: Vec<F> = (0..n)
                    .map(|k| {
                        if (idx >> k) & 1 == 1 {
                            F::one()
                        } else {
                            F::zero()
                        }
                    })
                    .collect();
                assert_eq!(val, eq_mle(&r, &bits).unwrap(), "n={n} idx={idx}");
            }
            let mapped = eq_evals_mapped(&r, |v| v.square() + F::from_u64(17)).unwrap();
            assert_eq!(
                mapped,
                table
                    .iter()
                    .map(|&v| v.square() + F::from_u64(17))
                    .collect::<Vec<_>>()
            );

            let split = tensor_eq_table(&r).unwrap();
            assert_eq!(split.e_in().len(), 1usize << (n / 2));
            assert_eq!(split.e_out().len(), 1usize << n.div_ceil(2));
            for (idx, &val) in table.iter().enumerate() {
                assert_eq!(
                    split.evaluate_index_in(idx, EQ_TABLE_BUDGET).unwrap(),
                    val,
                    "tensor n={n} idx={idx}"
                );
            }
            assert!(split
                .evaluate_index_in(split.len(), EQ_TABLE_BUDGET)
                .is_err());

            let mut running = F::zero();
            for len in 0..=table.len() {
                assert_eq!(eq_evals_prefix(&r, len).unwrap(), table[..len]);
                assert_eq!(eq_prefix_sum(&r, len).unwrap(), running);
                if let Some(&v) = table.get(len) {
                    running += v;
                }
            }
            assert!(matches!(
                eq_evals_prefix(&r, table.len() + 1),
                Err(AkitaError::InvalidSize { .. })
            ));
            assert!(matches!(
                eq_prefix_sum(&r, table.len() + 1),
                Err(AkitaError::InvalidSize { .. })
            ));
        }
        assert!(matches!(
            eq_mle(&[F::one()], &[F::one(), F::zero()]),
            Err(AkitaError::InvalidSize {
                expected: 1,
                actual: 2
            })
        ));
    }

    #[test]
    fn gruen_split_eq_matches_folded_full_table_low_to_high() {
        type F128 = Prime128Offset275;
        let mut rng = StdRng::seed_from_u64(0xEA11);
        assert!(matches!(
            gruen_split_eq::<F128>(&[], None),
            Err(AkitaError::InvalidSize {
                expected: 1,
                actual: 0
            })
        ));
        for n in 1..10 {
            let tau: Vec<F128> = (0..n).map(|_| F128::random(&mut rng)).collect();
            let mut full_eq = eq_evals(&tau).unwrap();
            let mut split = gruen_split_eq(&tau, None).unwrap();
            for &tau_k in &tau {
                let half = full_eq.len() / 2;
                let e_first = split.e_in_current();
                let e_second = split.e_out_current();
                let num_first = e_first.len();
                let active = split.round().unwrap();
                assert_eq!(active.coordinate(), tau_k);
                let (l0, l1) = active.linear_evals();
                for j in 0..half {
                    let eq_rem =
                        e_first[j & (num_first - 1)] * e_second[j >> num_first.trailing_zeros()];
                    assert_eq!(l0 * eq_rem, full_eq[2 * j]);
                    assert_eq!(l1 * eq_rem, full_eq[2 * j + 1]);
                }
                let r = F128::random(&mut rng);
                fold_evals_in_place(&mut full_eq, r);
                split.round_mut().unwrap().bind(r);
            }
            assert!(split.round().is_none());
            assert_eq!(split.current_scalar(), full_eq[0]);
        }
    }

    #[test]
    fn budget_rejects_tables_above_materialized_cap() {
        let max_vars =
            (MAX_MATERIALIZED_EQ_TABLE_BYTES / mem::size_of::<F>().max(1)).ilog2() as usize;
        let over_budget = vec![F::one(); max_vars + 1];
        assert!(eq_evals(&over_budget).is_err());
        assert!(eq_evals(&vec![F::one(); usize::BITS as usize]).is_err());
    }

    #[cfg(feature = "parallel")]
    #[test]
    fn parallel_eq_evals_mapped_matches_per_index_weights_across_dispatch_thresholds() {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .expect("build 2-thread rayon pool");
        let map = |v: F| v.square() + v * F::from_u64(7) + F::from_u64(19);
        let mut rng = StdRng::seed_from_u64(0xEA12);

        for n in [13usize, 14, 16, 17] {
            let r: Vec<F> = (0..n)
                .map(|k| F::random(&mut rng) + F::from_u64((k as u64 + 1) * 13))
                .collect();
            let mapped = pool
                .install(|| eq_evals_mapped(&r, map))
                .expect("parallel eq_evals_mapped succeeds");
            assert_eq!(mapped.len(), 1usize << n);

            let one_minus_r: Vec<F> = r.iter().map(|&rk| F::one() - rk).collect();
            for (idx, &actual) in mapped.iter().enumerate() {
                let mut weight = F::one();
                for k in 0..n {
                    weight *= if (idx >> k) & 1 == 1 {
                        r[k]
                    } else {
                        one_minus_r[k]
                    };
                }
                assert_eq!(actual, map(weight), "n={n} idx={idx}");
            }
        }
    }
}
