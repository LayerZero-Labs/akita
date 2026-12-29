//! Exercise the coefficient-packing API available to downstream source kernels.

use akita_cpu_backend::custom_source::{
    SubringCoefficientPackingBatchKernel, SubringCoefficientPackingPartials,
    SubringCoefficientPackingPlan,
};
use akita_cpu_backend::{AkitaProverSetup, CpuBackend};
use akita_error::AkitaError;
use akita_params::{BasisMode, SetupMatrixCapacity, SubringCoefficientPackingGeometry};
use akita_types::{PreparedSubringCoefficientPackingPoint, SubringCoefficientPackingTables};
use jolt_field::{One, Prime128Offset6A23801F as F};

struct CustomClaim(Vec<F>);

impl SubringCoefficientPackingBatchKernel<CustomClaim, F, F, 64> for CpuBackend<F, F> {
    fn coefficient_packing_partials_batch(
        &self,
        _prepared: Option<&Self::PreparedSetup>,
        source: CustomClaim,
        plan: SubringCoefficientPackingPlan<'_, F>,
    ) -> Result<Vec<SubringCoefficientPackingPartials<F>>, AkitaError> {
        plan.validate::<64>(9)?;
        Ok(vec![plan.partials_from_coordinates(source.0)?])
    }
}

#[test]
fn custom_kernel_checks_width_and_inherits_the_packing_plan() {
    let setup = AkitaProverSetup::<F>::generate_with_capacity(
        9,
        1,
        SetupMatrixCapacity {
            num_field_elements: 4096,
        },
    )
    .unwrap();
    let backend = CpuBackend::<F, F>::new(setup.expanded).unwrap();
    let geometry = SubringCoefficientPackingGeometry::try_new(1, 64, 64).unwrap();
    let point = PreparedSubringCoefficientPackingPoint::new(
        geometry,
        BasisMode::Lagrange,
        6,
        4,
        9,
        &[F::one(); 9],
    )
    .unwrap();
    let tables = SubringCoefficientPackingTables::new(point).unwrap();
    for secret in [false, true] {
        let plan = SubringCoefficientPackingPlan {
            tables: &tables,
            secret,
        };
        let project = |width| {
            backend.coefficient_packing_partials_batch(
                None,
                CustomClaim(vec![F::one(); width]),
                plan,
            )
        };
        let partials = project(128).unwrap();
        assert_eq!(partials.len(), 1);
        let claim = &partials[0];
        assert_eq!(claim.geometry(), geometry);
        assert_eq!(claim.num_live_blocks(), 2);
        assert_eq!(claim.coordinates(), &[F::one(); 128]);
        assert_eq!(
            format!("{claim:?}").contains("coordinates: Secret([REDACTED])"),
            secret
        );
        assert!(matches!(
            project(127),
            Err(AkitaError::InvalidSize {
                expected: 128,
                actual: 127
            })
        ));
    }
}
