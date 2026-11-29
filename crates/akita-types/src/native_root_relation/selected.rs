//! Frozen mixed-radix root relation, without transcript or CPU storage ownership.

use super::NativeRootWeights;
use crate::binary_source::SelectedSetupMaterial;
use akita_error::AkitaError;
pub use akita_sumcheck::SumcheckKernel;
use jolt_field::{One, Prime128Offset275 as P, Ring};

/// Maximum individual-variable degree of the frozen fused root polynomial.
pub const SELECTED_ROOT_DEGREE: usize = 18;

/// Mathematical inputs compiled against the backend's committed root witness.
/// The selected orchestrator supplies authenticated native weights and geometry;
/// this request is not a standalone PCS/security admission.
pub struct SelectedRootRequest<'a, W> {
    pub material: &'a SelectedSetupMaterial,
    pub witness: &'a W,
    pub linear: NativeRootWeights<P>,
    pub negative_binary: Vec<(usize, P)>,
    pub equality_point: Vec<P>,
    pub range_batch: P,
}

/// Root arithmetic uses the existing fallible sumcheck engine and returns its
/// one witness endpoint, which the successor opening must authenticate.
pub trait SelectedRootSession: SumcheckKernel<P> {
    fn material(&self) -> &SelectedSetupMaterial;
    fn witness_evaluation(&self) -> Result<P, AkitaError>;
}

/// The selected polynomial at one point. `other` is the high-bit selector:
/// zero on the first half (Z radix16), one on every other root segment (radix8).
pub fn selected_root_integrand(
    witness: P,
    linear: P,
    negative_binary: P,
    equality: P,
    other: P,
    range_batch: P,
) -> P {
    let product = |low: i64, high: i64| {
        (low..high).fold(P::one(), |value, root| {
            value * (witness - P::from_i64(root))
        })
    };
    linear * witness
        + negative_binary * witness * (witness + P::one())
        + range_batch * equality * ((P::one() - other) * product(-8, 8) + other * product(-4, 4))
}
