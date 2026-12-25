//! akita-pcs integration tests. Select a suite with a name filter, for example
//! `cargo test -p akita-pcs --test integration -- fold_linf::`.

#![allow(missing_docs)]

mod common;

mod akita_fp128_e2e;
mod akita_small_field_e2e;
#[path = "algebra/mod.rs"]
mod algebra;
mod backend_ownership;
mod borrowed_session;
mod checked_advice_e2e;
mod distributed_setup_offload_e2e;
mod dynamic_backends;
mod embedded_transcript;
mod fold_linf;
#[cfg(all(feature = "transcript-keccak", not(feature = "keccak256-digests")))]
mod golden_proof_digests;
mod live_prefix_two_group;
mod ordinary_grouped_root_bytes;
mod primality;
mod proof_stream_smoke;
mod protocol_soundness;
mod q128_offset275_e2e;
mod recursive_setup_e2e;
#[allow(dead_code)]
#[path = "../benches/support/relation_phase_timing.rs"]
mod relation_phase_timing;
mod root_row_powers;
mod runtime_catalogs;
mod setup;
mod small_modulus_root;
mod sumcheck_poly;
mod transcript_hardening;
mod transcript_hardening_proptest;
