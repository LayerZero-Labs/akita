use akita_error::AkitaError;
use akita_types::AkitaExpandedSetup;
use jolt_field::Prime128Offset6A23801F;
use std::sync::{Arc, OnceLock};

/// Extension seam: external compute devices (a16z/jolt#2604).
///
/// Stage-3 coefficient contraction
/// `out[c] = sum_{r < required_rows} index_weights[r] * setup_coeffs[r * coefficient_len + c]`
/// for `c < coefficient_len`.
pub struct Stage3ContractCoeffsInput<'a> {
    pub setup_coeffs: &'a [Prime128Offset6A23801F],
    /// The setup whose immutable shared matrix is `setup_coeffs`, if any.
    pub owner: Option<&'a Arc<AkitaExpandedSetup<Prime128Offset6A23801F>>>,
    pub coefficient_len: usize,
    pub required_rows: usize,
    pub index_weights: &'a [Prime128Offset6A23801F],
}

/// Extension seam: external compute devices (a16z/jolt#2604).
///
/// Stage-3 index contraction
/// `out[r] = sum_{c < coefficient_len} coefficient_eq[c] * setup_coeffs[r * coefficient_len + c]`
/// for `r < rows`.
pub struct Stage3ContractIndicesInput<'a> {
    pub setup_coeffs: &'a [Prime128Offset6A23801F],
    /// The setup whose immutable shared matrix is `setup_coeffs`, if any.
    pub owner: Option<&'a Arc<AkitaExpandedSetup<Prime128Offset6A23801F>>>,
    pub coefficient_len: usize,
    pub rows: usize,
    pub coefficient_eq: &'a [Prime128Offset6A23801F],
}

/// Extension seam: external compute devices (a16z/jolt#2604).
///
/// Device for the Stage-3 setup-matrix contractions. `None` leaves a
/// contraction on the CPU.
pub trait Stage3SetupDevice: Send + Sync {
    fn contract_coefficients(
        &self,
        input: &Stage3ContractCoeffsInput<'_>,
    ) -> Option<Result<Vec<Prime128Offset6A23801F>, AkitaError>>;

    fn contract_indices(
        &self,
        input: &Stage3ContractIndicesInput<'_>,
    ) -> Option<Result<Vec<Prime128Offset6A23801F>, AkitaError>>;
}

/// Extension seam: external compute devices (a16z/jolt#2604).
///
/// Stage-3 device for every CPU backend whose base and extension fields are
/// [`Prime128Offset6A23801F`].
pub static STAGE3_SETUP_DEVICE: OnceLock<Arc<dyn Stage3SetupDevice>> = OnceLock::new();
