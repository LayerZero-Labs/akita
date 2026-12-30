//! Consumer-owned D-role rows for ring-relation witness construction.

use crate::kernels::linear::SecretDigitSpanSpec;
use crate::opaque::DigitRowsComputeBackend;
use crate::opaque::RingSwitchRelationView;
use crate::opaque::{
    OperationCtx, RingSwitchProveBackend, RingSwitchRelationKernel, RingSwitchRelationPlan,
};
use akita_algebra::CyclotomicRing;
use akita_error::AkitaError;
use akita_params::RingRelationMode;
#[cfg(test)]
use akita_types::DigitBlocks;
use akita_types::Secret;
use jolt_field::{CanonicalEncoding, Field};

use super::relation_quotient::quotient_from_cyclic_and_reduced;

pub(crate) enum RelationDRows<F: Field, const D: usize> {
    QuotientLift {
        reduced: Vec<CyclotomicRing<F, D>>,
        quotients: Secret<Vec<CyclotomicRing<F, D>>>,
    },
    ReducedEvaluation {
        reduced: Vec<CyclotomicRing<F, D>>,
    },
}

/// Compute the private D-block rows `v = D * e_hat` and their relation quotients.
///
/// D-role kernel: `d_row_len` is the D-matrix row count and `e_hat_planes`
/// carries the opening digits (plus any appended D hiding masks) at the D-role
/// ring dimension. When `secret` is true, both transform domains and reduced
/// evaluation select the constant-time secret policy.
pub(crate) fn compute_relation_d_rows<F, RB, const D: usize>(
    ring_switch_ctx: &OperationCtx<'_, F, RB>,
    d_row_len: usize,
    log_basis: u32,
    e_hat_planes: &[[i8; D]],
    relation_mode: RingRelationMode,
    secret: bool,
) -> Result<RelationDRows<F, D>, AkitaError>
where
    F: Field + CanonicalEncoding,
    RB: RingSwitchProveBackend<F, D> + DigitRowsComputeBackend<F>,
{
    let backend = ring_switch_ctx.backend();
    let prepared = ring_switch_ctx.prepared();
    let _span =
        tracing::info_span!("compute_relation_v", e_hat_planes = e_hat_planes.len()).entered();
    match relation_mode {
        RingRelationMode::ReducedEvaluation => {
            let rows = if secret {
                backend.digit_rows_secret(
                    prepared,
                    d_row_len,
                    &[e_hat_planes],
                    SecretDigitSpanSpec::uniform(log_basis),
                )?
            } else {
                backend.digit_rows(prepared, d_row_len, &[e_hat_planes], log_basis)?
            };
            let [reduced] = rows.try_into().map_err(|rows: Vec<_>| {
                AkitaError::Internal(format!(
                    "D digit-row kernel returned {} batches, expected one",
                    rows.len()
                ))
            })?;
            if reduced.len() != d_row_len {
                return Err(AkitaError::Internal(
                    "D digit-row kernel output rank differs from the relation plan".into(),
                ));
            }
            return Ok(RelationDRows::ReducedEvaluation { reduced });
        }
        RingRelationMode::QuotientLift => {}
    }
    let rows = RingSwitchRelationKernel::relation_rows(
        backend,
        prepared,
        RingSwitchRelationView {
            e_hat: e_hat_planes,
            t_hat: &[],
        },
        RingSwitchRelationPlan {
            n_d: d_row_len,
            n_b: 0,
            n_a: 0,
            log_basis_open: log_basis,
            log_basis_outer: log_basis,
            d_secret: secret,
            b_secret: None,
        },
    )?;
    if rows.d_negacyclic.len() != d_row_len
        || rows.d_cyclic.len() != d_row_len
        || !rows.b_cyclic.is_empty()
        || !rows.a_quotients.is_empty()
    {
        return Err(AkitaError::Internal(
            "D relation kernel output shape differs from the relation plan".into(),
        ));
    }
    let mut quotients = Secret::new(
        Vec::<CyclotomicRing<F, D>>::with_capacity(d_row_len),
        rows.d_cyclic.is_secret(),
    );
    for (cyclic, reduced) in rows.d_cyclic.iter().zip(&rows.d_negacyclic) {
        quotients.push(quotient_from_cyclic_and_reduced(cyclic, reduced));
    }
    Ok(RelationDRows::QuotientLift {
        reduced: rows.d_negacyclic,
        quotients,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::opaque::{ComputeBackendSetup, CpuBackend};
    use crate::AkitaProverSetup;
    use jolt_field::Prime64Offset59;

    #[test]
    fn reduced_d_rows_prepare_only_the_negacyclic_product() {
        type F = Prime64Offset59;
        const D: usize = 64;
        let setup = AkitaProverSetup::<F>::generate_with_capacity(
            8,
            1,
            akita_params::SetupMatrixCapacity {
                num_field_elements: 4 * D,
            },
        )
        .unwrap();
        let prepared = CpuBackend::<F, F>::for_arithmetic_tests()
            .prepare_expanded(setup.expanded.clone())
            .unwrap();
        let arithmetic_backend = CpuBackend::<F, F>::for_arithmetic_tests();
        let ctx =
            OperationCtx::new(&arithmetic_backend, &prepared, setup.expanded.as_ref()).unwrap();
        let e_hat = DigitBlocks::new(vec![-1; 2 * D], vec![2], D).unwrap();

        let rows = compute_relation_d_rows::<F, CpuBackend<F, F>, D>(
            &ctx,
            2,
            1,
            e_hat.typed_planes::<D>().unwrap(),
            RingRelationMode::ReducedEvaluation,
            false,
        )
        .unwrap();

        assert!(matches!(
            rows,
            RelationDRows::ReducedEvaluation { ref reduced } if reduced.len() == 2
        ));
        let key = akita_types::NttCacheKey::from_matrix_shape(
            D,
            2,
            2,
            akita_types::NttTransformDomain::Negacyclic,
        )
        .unwrap();
        let resident = prepared.shared_ntt_cache_metrics().unwrap();
        assert_eq!(resident.len(), 1);
        assert_eq!(resident[0].key, key);
        assert!(resident[0].cache_bytes > 0);
        assert_eq!(prepared.compression_ntt_cache_bytes(), 0);
    }
}
