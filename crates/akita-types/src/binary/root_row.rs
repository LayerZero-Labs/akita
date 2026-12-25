//! Whether a schedule row is the direct setup row of one binary root.

use akita_error::AkitaError;
use akita_params::binary_setup::BinaryFieldProfile;
use akita_params::{FoldSchedule, GroupCommitPhaseParams};

use super::root_public::root_witness_plan;
use super::BinaryCommittedGroupManifest;

/// Logarithm of the balanced digit alphabet of a binary root's outgoing witness.
///
/// The root's Stage 1 digit-range proof checks this alphabet: the prover, the
/// verifier and the binary root grinding plan build its plan from this
/// constant. The direct setup row audit requires the first successor to
/// commit each cell as one digit of this basis.
pub const BINARY_ROOT_LOG_DIGIT_BOUND: u32 = 3;

/// Refusal of a root outside the roots the direct setup transition admits.
const DIRECT_SETUP_SCOPE: &str =
    "binary root's direct setup transition admits only a 64-bit root with no ordinary source";

/// Audit `schedule` as the direct setup row of the binary root that opens
/// `manifest` with `prime_planes` prime planes and an optional ordinary
/// source: a row whose first successor consumes no setup prefix.
///
/// The direct setup transition is admitted for one kind of root: the 64-bit
/// field profile, whose challenge field is the quadratic extension, with the
/// binary planes of one group, any number of prime planes its witness plan
/// admits, and no ordinary source. That is the kind of root for which
/// `specs/binary-opening.md`, section "Setup transitions", argues that the
/// value the verifier computes equals the setup contribution of the A, B and
/// D rows, and the kind on which the tests named there run the transition.
/// A 128-bit root and a root with an ordinary source are covered by neither.
/// Such a root is refused here, before its witness plan is built, whatever
/// its row is.
///
/// The row then passes [`FoldSchedule::audit_native_root`] for the live span of
/// this root's witness plan and no setup prefix. The root's output and the
/// first successor's input must equal that live span exactly. A row with a
/// typed setup prefix needs only an output that holds the plan's natural
/// digits, since the root reads no cell beyond them; equality is required
/// here because it is the relation catalog admission checks for a native
/// row, and a weaker one would let a row planned for another root's witness
/// pass with this root's claims.
///
/// This decides the row only. The claims' plan function, the binary root's
/// prover and its verifier all call it; under a row that passes, the prover
/// runs the direct setup transition and the verifier replays it.
///
/// # Errors
///
/// Returns [`AkitaError::InvalidSetup`] naming the condition for a root
/// the transition does not admit (a field profile other than the 64-bit one,
/// an ordinary source in the root), the witness plan's error for claims it
/// does not admit, and [`AkitaError::InvalidSetup`] naming the first
/// condition of the row audit that does not hold.
pub fn audit_binary_root_direct_setup_row(
    schedule: &FoldSchedule,
    manifest: &BinaryCommittedGroupManifest,
    prime_planes: usize,
    ordinary_profile: Option<GroupCommitPhaseParams>,
) -> Result<(), AkitaError> {
    let scope = [
        (
            manifest.field_profile() == BinaryFieldProfile::P64,
            "field profile is not the 64-bit profile",
        ),
        (ordinary_profile.is_none(), "root has an ordinary source"),
    ];
    if let Some((_, condition)) = scope.iter().find(|(holds, _)| !holds) {
        return Err(AkitaError::InvalidSetup(format!(
            "{DIRECT_SETUP_SCOPE}: {condition}"
        )));
    }
    let next = schedule.recursive_folds.first().ok_or_else(|| {
        AkitaError::InvalidSetup("binary root requires an ordinary successor".into())
    })?;
    // The successor's ring dimension pads the plan's domain and leaves its
    // live span.
    let dimension = next.params.d_a();
    // The scope test above returned for a root with an ordinary source.
    let (plan, _) = root_witness_plan(manifest, prime_planes, dimension, None)?;
    let live_span = plan.repacking().live_len();
    schedule.audit_native_root(live_span, BINARY_ROOT_LOG_DIGIT_BOUND, None)
}

#[cfg(test)]
#[path = "root_row_tests.rs"]
mod tests;
