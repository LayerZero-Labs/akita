//! Catalog admission, bounded decoding, setup sizing, and semantic audits.

#[path = "trusted_schedule_artifact/binding.rs"]
mod binding;
#[path = "trusted_schedule_artifact/decoder.rs"]
mod decoder;
#[path = "trusted_schedule_artifact/geometry.rs"]
mod geometry;
#[path = "trusted_schedule_artifact/json_mutation.rs"]
mod json_mutation;
#[path = "trusted_schedule_artifact/projected.rs"]
mod projected;
// The set guard reads the set through `test_support`, so it runs where
// `test-support` is on too, as the projected-L2 drift job runs it.
#[cfg(all(feature = "projected-l2", feature = "test-support"))]
#[path = "trusted_schedule_artifact/projected_l2_set.rs"]
mod projected_l2_set;
#[path = "trusted_schedule_artifact/semantics.rs"]
mod semantics;
#[path = "trusted_schedule_artifact/setup.rs"]
mod setup;
#[path = "trusted_schedule_artifact/support.rs"]
mod support;
#[path = "trusted_schedule_artifact/verifier_view.rs"]
mod verifier_view;
