//! Exact selected root source, using the EXISTING packed signed polynomial.
//! It remains an immutable committed source, never a manually phased witness.
use crate::opaque::RecursiveWitnessFlat;
use crate::sources::poly::SourceCoefficients;
use akita_error::AkitaError;
use akita_params::layout::selected_response::ROOT_PHYSICAL_CELLS;
use jolt_field::Prime128Offset275 as P;

pub(super) fn selected_root_source(digits: Vec<i8>) -> Result<RecursiveWitnessFlat, AkitaError> {
    if digits.len() != ROOT_PHYSICAL_CELLS || digits.iter().any(|d| !(-8..=7).contains(d)) {
        return Err(AkitaError::InvalidInput(
            "selected root signed source extent/range".into(),
        ));
    }
    Ok(RecursiveWitnessFlat::from_i8_digits(digits))
}

// This optional dense/tensor path is intentionally unavailable. Commitment,
// opening and root compilation use the existing packed source kernels. In
// particular a retained-coefficient probe must not allocate then discard512MiB.
impl SourceCoefficients<P> for RecursiveWitnessFlat {
    fn source_coefficients(&self) -> Result<std::borrow::Cow<'_, [P]>, AkitaError> {
        Err(AkitaError::InvalidInput(
            "selected packed root has no optional dense coefficient view".into(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::commitment::CommitmentSource;
    use crate::commitment::{
        CommitmentExecutionPlan, CommitmentExecutor, IntoPortableCommitmentState,
        PortableStatePolicy,
    };
    use crate::sources::poly::RootPolyShape;
    use akita_params::{
        layout::selected_response::continuation_resource_plan,
        selected_magnetar::{
            MatrixPosition, SelectedCopy, SelectedSetupContext, NORMATIVE_DESCRIPTOR_BYTES,
            SELECTED_SETUP_SUITE,
        },
    };
    use akita_types::binary_source::SelectedSetupMaterial;
    use jolt_field::Ring;

    #[test]
    fn selected_packed_root_dense_probe_rejects_without_materializing() {
        use crate::opaque::owned::{OwnedPolynomials, PrivateSource};
        let source = RecursiveWitnessFlat::from_i8_digits(vec![-8, 7, 0, -1]);
        assert!(
            <RecursiveWitnessFlat as SourceCoefficients<P>>::source_coefficients(&source).is_err()
        );
        let owned = OwnedPolynomials {
            polynomials: vec![source],
        };
        assert!(
            <OwnedPolynomials<RecursiveWitnessFlat> as PrivateSource<P, P>>::retained_coefficients(
                &owned
            )
            .is_none()
        );
        assert!(
            <OwnedPolynomials<RecursiveWitnessFlat> as PrivateSource<P, P>>::dense_polynomials(
                &owned
            )
            .is_err()
        );
    }

    #[test]
    fn actual_selected_root_commit_executes_63_blocks_and_last_live_negacyclic_oracle() {
        let material = SelectedSetupMaterial::new(
            SelectedSetupContext::new(SELECTED_SETUP_SUITE, NORMATIVE_DESCRIPTOR_BYTES, [0; 32])
                .unwrap()
                .register()
                .unwrap(),
        );
        let setup = crate::native_root::CpuSelectedSetup::prepare(material.clone()).unwrap();
        let mut digits = vec![0; ROOT_PHYSICAL_CELLS];
        digits[0] = -8;
        digits[ROOT_PHYSICAL_CELLS - 1] = 7;
        let source = selected_root_source(digits).unwrap();
        assert_eq!(
            <RecursiveWitnessFlat as RootPolyShape<P, 256>>::num_live_ring_elems(&source),
            127_247
        );
        assert_eq!(
            <RecursiveWitnessFlat as RootPolyShape<P, 256>>::num_ring_elems(&source),
            131_072
        );
        // The caller cannot add even one nonzero padding coefficient or choose
        // an alternative live length; zero extension is owned by the source.
        assert!(selected_root_source(vec![0; ROOT_PHYSICAL_CELLS + 1]).is_err());
        let (continuation, layout) = continuation_resource_plan().unwrap();
        let plan =
            CommitmentExecutionPlan::for_relation_group(&continuation.root.params, &layout, 1, 0)
                .unwrap();
        let prepared = setup.backend.prepared().unwrap();
        let executor = CommitmentExecutor::cpu(
            &setup.backend,
            prepared,
            &prepared.expanded,
            Vec::new(),
            PortableStatePolicy,
        )
        .unwrap();
        let sources: [&dyn CommitmentSource<P>; 1] = [&source];
        let (public, state) = executor
            .execute_uncompressed(&plan, &sources)
            .unwrap()
            .into_parts();
        assert_eq!(public.coeffs().len(), 192);
        let hint = state.into_portable_hint().unwrap();
        assert_eq!(hint.ring_dim(), 256);
        let rows = hint.inner_rows().unwrap();
        assert_eq!(rows.len(), 1);
        // This is the actual returned executor state, not planned metadata.
        assert_eq!(rows[0].coeffs().len(), 63 * 7 * 256);
        let rows = rows[0].coeffs();
        assert!(rows[7 * 256..62 * 7 * 256]
            .iter()
            .all(|v| *v == P::from_u64(0)));
        let matrix = material
            .matrix(SelectedCopy::Protected, MatrixPosition::FinalA(0))
            .unwrap();
        let final_ring = (ROOT_PHYSICAL_CELLS - 1) / 256;
        assert_eq!((final_ring / 2048, final_ring % 2048), (62, 270));
        for row in 0..7 {
            let first = matrix
                .ordinary_range((row * 2048 * 256) as u64, 256)
                .unwrap();
            let last = matrix
                .ordinary_range(((row * 2048 + 270) * 256) as u64, 256)
                .unwrap();
            let mut expected_last = [P::from_u64(0); 256];
            for (j, &a) in last.iter().enumerate() {
                let target = j + 255;
                let value = P::from_u128(a) * P::from_u64(7);
                if target < 256 {
                    expected_last[target] += value;
                } else {
                    expected_last[target - 256] -= value;
                }
            }
            for j in 0..256 {
                assert_eq!(
                    rows[row * 256 + j],
                    -P::from_u128(first[j]) * P::from_u64(8)
                );
            }
            assert_eq!(
                &rows[(62 * 7 + row) * 256..(62 * 7 + row + 1) * 256],
                &expected_last
            );
        }
    }
}
