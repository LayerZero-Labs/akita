//! Opt-in binary source wire contracts; no protocol flow is selected here.
use akita_error::AkitaError;
use akita_transcript::ProofChannel;

mod a_product;
mod agreement;
mod authentication;
mod commitment_manifest;
mod composite_prefix;
mod descriptor;
mod direct_setup;
mod evaluation_bounds;
mod evaluation_weights;
mod field_switch;
mod grinding;
mod group_plan;
mod index;
mod ordinary_root;
mod prime;
mod prime_plan;
mod prime_weights;
mod projection;
mod projection_rows;
mod root_plan;
mod root_public;
mod root_request;
mod root_row;
mod root_transcript;
mod terminal;
mod typed_prefix;
mod word_claim;
pub use a_product::*;
pub use agreement::*;
pub use authentication::*;
pub use commitment_manifest::*;
pub use composite_prefix::*;
pub use descriptor::*;
pub use direct_setup::*;
pub use evaluation_bounds::*;
pub use evaluation_weights::*;
pub use field_switch::*;
pub use grinding::*;
pub use group_plan::*;
pub use index::*;
pub use ordinary_root::*;
pub use prime::*;
pub use prime_weights::*;
pub use projection::*;
pub use projection_rows::*;
pub use root_plan::*;
pub use root_public::*;
pub use root_request::*;
pub use root_row::*;
pub use root_transcript::*;
pub use terminal::*;
pub use typed_prefix::*;
pub use word_claim::*;

/// Squeeze one 32-byte challenge block for a binary rejection sampler.
///
/// The number of blocks a sampler draws depends on earlier squeezed values.
/// Such variable-length draws are confined to the experimental binary source.
pub fn challenge_block(channel: &mut impl ProofChannel) -> Result<[u8; 32], AkitaError> {
    channel.challenge_message(32, |bytes| {
        bytes
            .try_into()
            .map_err(|_| AkitaError::Internal("challenge block width".into()))
    })
}
#[cfg(test)]
mod tests;

#[cfg(feature = "test-support")]
mod matrix_access;
#[cfg(any(test, feature = "test-support"))]
mod root_weight_fixtures;
#[cfg(feature = "test-support")]
pub use matrix_access::BinaryAReadGuard;
#[cfg(any(test, feature = "test-support"))]
pub use root_weight_fixtures::{
    binary_manifest_fixture, binary_ordinary_profile_fixture, binary_word_manifest_fixture,
    root_weight_scenarios, RootFixtureField, RootWeightFixture, RootWeightScenario, Stage3Fixture,
};

/// Random field elements for the tests of this module's children.
#[cfg(test)]
mod test_random {
    use jolt_field::{ExtField, Field};
    use rand::{rngs::StdRng, Rng};

    pub(super) fn element<F: Field, E: ExtField<F>>(rng: &mut StdRng) -> E {
        E::from_base_fn(|_| F::from_u64(rng.gen()))
    }
}
