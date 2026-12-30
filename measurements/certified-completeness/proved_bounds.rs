//! Measurement only, not for merging: cost of proved completeness bounds.
//!
//! Plans each shape twice with the shipped policy: once with the moment model
//! that sizes selective-L2 response bounds at recursive levels, and once with
//! that model disabled, so every recursive level uses the distribution-free
//! L-infinity bounds. Writes one JSON object per plan to stdout.

use akita_config::proof_optimized::fp32;
use akita_config::recursive_commitment::RecursiveCommitmentConfig;
use akita_config::{policy_of, CommitmentConfig};
use akita_params::{ChunkedWitnessCfg, PolynomialGroupLayout, ScheduleLookupKey};
use akita_planner::SelectiveL2ResponseModelId;
use jolt_akita::configs::{AkitaChunkProfile, JoltOneHotK16};

fn run<Cfg: CommitmentConfig>(
    label: &str,
    chunking: ChunkedWitnessCfg,
    key: PolynomialGroupLayout,
) {
    // With AKITA_CERT set (patched planner only), run the moment model in its
    // certified variant and label the row `cert_<mode>`.
    let cert = std::env::var("AKITA_CERT").ok();
    let cert_label = cert.as_deref().map(|mode| {
        let mut label = format!("cert_{mode}");
        if let Ok(rej) = std::env::var("AKITA_CERT_REJ") {
            label.push_str(&format!("_rej{rej}"));
        }
        if let Ok(bern) = std::env::var("AKITA_CERT_BERN") {
            label.push_str(&format!("_bern_{bern}"));
        }
        if let Ok(linf) = std::env::var("AKITA_LINF") {
            label.push_str(&format!("_linf_{linf}"));
        }
        if let Ok(prefix) = std::env::var("AKITA_CERT_PREFIX") {
            label.push_str(&format!("_prefix_{prefix}"));
        }
        label
    });
    let models: Vec<(String, SelectiveL2ResponseModelId)> = match cert_label {
        Some(label) => vec![(label, SelectiveL2ResponseModelId::TypedProtocolMomentsV1)],
        None if std::env::var("AKITA_LINF").is_ok() => vec![(
            format!("moments_linf_{}", std::env::var("AKITA_LINF").unwrap_or_default()),
            SelectiveL2ResponseModelId::TypedProtocolMomentsV1,
        )],
        None => vec![
            ("moments".into(), SelectiveL2ResponseModelId::TypedProtocolMomentsV1),
            ("disabled".into(), SelectiveL2ResponseModelId::Disabled),
        ],
    };
    for (model_name, model) in models {
        let model_name = model_name.as_str();
        let mut policy = policy_of::<Cfg>(chunking);
        policy.selective_l2_response_model = model;
        let lookup = ScheduleLookupKey::single(key);
        let start = std::time::Instant::now();
        let planned = akita_planner::find_schedule(
            &lookup,
            Cfg::committed_source_contract().expect("source contract"),
            &[],
            &policy,
            Cfg::ring_challenge_config,
        );
        let seconds = start.elapsed().as_secs_f64();
        let value = match planned {
            Ok(planned) => {
                let e = &planned.estimate;
                serde_json::json!({
                    "label": label,
                    "model": model_name,
                    "plan_seconds": seconds,
                    "direct_bytes": e.estimated_direct_proof_payload_bytes().ok(),
                    "root_stage3_bytes": e.estimated_root_stage3_payload_bytes,
                    "recursive_stage3_bytes": e.estimated_recursive_stage3_payload_bytes,
                    "terminal_response_bytes": e.estimated_terminal_response_payload_bytes,
                    "nonce_max_bytes": e.nonce_max_bytes,
                    "setup_field_elements": e.estimated_num_setup_field_elements,
                    "offload_edges": e.selected_offload_edges,
                    "schedule": planned.schedule,
                })
            }
            Err(error) => serde_json::json!({
                "label": label,
                "model": model_name,
                "plan_seconds": seconds,
                "error": error.to_string(),
            }),
        };
        println!("{value}");
    }
}

fn main() {
    let only = std::env::args().nth(1);
    let want = |label: &str| only.as_deref().map_or(true, |o| label.contains(o));
    let non_chunked = ChunkedWitnessCfg::default_non_chunked();
    for nv in [26usize, 28, 30] {
        let label = format!("fp32_dense_recursive_2^{nv}");
        if want(&label) {
            run::<RecursiveCommitmentConfig<fp32::Dense>>(
                &label,
                non_chunked,
                PolynomialGroupLayout::singleton(nv),
            );
        }
    }
    let jolt_chunking = AkitaChunkProfile::default().witness_cfg();
    for (nv, polys) in [(32usize, 56usize), (28, 56)] {
        let label = format!("jolt_k16_nv{nv}_p{polys}");
        if want(&label) {
            run::<JoltOneHotK16>(&label, jolt_chunking, PolynomialGroupLayout::new(nv, polys));
        }
    }
}
