use akita_params::digest_descriptor_bytes;
use akita_params::sis::SisL2TableKey;
use akita_params::zk::AkitaZkL2Plan;
use akita_projection::ProjectionPlan;

use crate::{sigma::slices_for_profile, PadCommitmentParams, SigmaParams};

/// Compute the canonical digest for an Akita ZK tail's plan, public geometry,
/// response certificate, evaluation domains, and required public stream.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn compute_zk_tail_digest(
    plan: &AkitaZkL2Plan,
    pad: &PadCommitmentParams,
    sigma: &SigmaParams,
    first_msg_len: usize,
    nu_z: usize,
    nu_aux: usize,
    required_stream_len: usize,
    matrix_mode: crate::TailMatrixMode,
) -> [u8; 32] {
    let mut bytes = b"akita/zk-schedule-tail/v3".to_vec();
    push_sizes(
        &mut bytes,
        [
            plan.ring_dimension,
            plan.inner_rank,
            plan.outer_rank,
            plan.rank_p,
            plan.residual_blinding_cols,
            plan.pad_blinding_cols,
            plan.n_priv,
            plan.n_pub,
            plan.n_z,
        ],
    );
    bytes.extend(plan.gaussian_sigma.to_bits().to_le_bytes());
    for size in [
        plan.h_priv_bound,
        plan.h_pub_bound,
        plan.h_z_bound,
        plan.collision_l2_sq,
    ] {
        bytes.extend(size.to_le_bytes());
    }
    push_sis_key(&mut bytes, plan.sis_l2_key);
    bytes.extend(plan.l_box_cap.to_le_bytes());
    push_projection(&mut bytes, plan.projection);

    push_sizes(
        &mut bytes,
        [
            pad.ring_dim,
            pad.rank_p,
            pad.num_pads,
            pad.num_operand_pads,
            pad.pad_ring_cols,
            pad.operand_pad_cols,
            pad.g_mask_cols,
            pad.blinding_cols,
            pad.total_cols,
            pad.image_len,
        ],
    );

    for value in [sigma.sigma, sigma.alpha, sigma.tau_rej] {
        bytes.extend(value.to_bits().to_le_bytes());
    }
    for bound in [sigma.h_priv, sigma.h_pub, sigma.h_z] {
        bytes.extend(bound.to_le_bytes());
    }
    bytes.extend(sigma.l_box.to_le_bytes());
    push_sizes(&mut bytes, [sigma.max_attempts, sigma.n_priv, sigma.n_pub]);
    push_projection(&mut bytes, sigma.projection_plan);
    bytes.push(u8::from(sigma.sis_l2_key.is_some()));
    if let Some(key) = sigma.sis_l2_key {
        push_sis_key(&mut bytes, key);
    }
    push_sizes(
        &mut bytes,
        [
            first_msg_len,
            slices_for_profile(pad.modulus_profile),
            nu_z,
            nu_aux,
            required_stream_len,
        ],
    );
    // Direct tails retain their v3 digest byte for byte.
    if let crate::TailMatrixMode::Offload {
        selection,
        prefix_len,
    } = matrix_mode
    {
        bytes.extend_from_slice(b"/completion-root-setup/v1");
        bytes.extend(selection.row_digest.as_bytes());
        push_sizes(&mut bytes, [prefix_len]);
    }
    digest_descriptor_bytes(&bytes)
}

fn push_sizes(bytes: &mut Vec<u8>, sizes: impl IntoIterator<Item = usize>) {
    for value in sizes {
        bytes.extend((value as u64).to_le_bytes());
    }
}

fn push_sis_key(bytes: &mut Vec<u8>, key: SisL2TableKey) {
    bytes.extend([key.policy.tag(), key.modulus_profile.tag()]);
    bytes.extend(key.table_digest.0);
    bytes.extend(key.ring_dimension.to_le_bytes());
    bytes.extend(key.collision_l2_sq.to_le_bytes());
}

fn push_projection(bytes: &mut Vec<u8>, plan: ProjectionPlan) {
    // Bind the characteristic used for the integer lift and the topology search.
    bytes.extend(plan.modulus().to_le_bytes());
    bytes.extend(plan.nu_z().to_le_bytes());
    bytes.extend(plan.h_z_bound().to_le_bytes());
    bytes.extend(plan.z_abs_cap().to_le_bytes());
    bytes.extend(plan.honest_abort_bits().to_le_bytes());
}
