//! Verifier operations for Akita ZK sumcheck.

use akita_error::AkitaError;
use akita_projection::eval_transpose_at_point;
use akita_zk_common::sumcheck::*;
use alloc::{format, vec::Vec};
use jolt_field::{CanonicalEncoding, Field};
use jolt_transcript::{CheckedTranscript, FieldTranscript};
use spongefish::Encoding;
mod fused;
mod product;
pub use fused::verify_fused_sumcheck;
pub use product::verify_product_sumcheck;
