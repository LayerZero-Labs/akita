use super::{AkitaError, CertifiedTopology, RHO_LB_SHIFT};

/// Recompute the exact comparison peak and the pinned rho lower bound.
pub(super) fn validate(topology: &CertifiedTopology) -> Result<(), AkitaError> {
    let invalid =
        || AkitaError::InvalidSetup("invalid pinned projection topology certificate".into());
    let layers = topology.num_layers;
    let widths = topology.widths;
    let exponent = match (topology.groups, layers, widths) {
        (4, 3, [43, 43, 40]) => 767,
        (4, 2, [43, 40, 0]) => 476,
        (4, 2, [64, 64, 0]) => 595,
        (4, 3, [56, 56, 56]) => 884,
        (2, 2, [128, 128, 0]) => 641,
        (1, 2, [384, 384, 0]) => 727,
        (1, 2, [512, 512, 0]) => 750,
        _ => return Err(invalid()),
    };
    if topology.rho_grid_exponent != exponent {
        return Err(invalid());
    }
    // Every active factor 121 * width / 500 exceeds one, so the last
    // prefix gives the maximum comparison peak.
    let peak_num: u128 = widths[..layers].iter().map(|&w| 121 * w as u128).product();
    if topology.comparison_peak_num != peak_num
        || topology.comparison_peak_den != 500u128.pow(layers as u32)
    {
        return Err(invalid());
    }

    // rho_lb_num * 2^(10L + 5e) <= 2^64 * 33^e.
    // With e <= 884, 84 binary limbs suffice even using 33^e < 2^(6e).
    const LIMBS: usize = 84;
    let mut rhs = [0u64; LIMBS];
    rhs[(RHO_LB_SHIFT / 64) as usize] = 1 << (RHO_LB_SHIFT % 64);
    for _ in 0..exponent {
        let mut carry = 0;
        for word in &mut rhs {
            let prod = u128::from(*word) * 33 + carry;
            *word = prod as u64;
            carry = prod >> 64;
        }
    }
    let shift = 10 * layers + 5 * exponent as usize;
    let mut lhs = [0u64; LIMBS];
    let low = topology.rho_lb_num as u64;
    let high = (topology.rho_lb_num >> 64) as u64;
    let word = shift / 64;
    let bit = shift % 64;
    lhs[word] = low << bit;
    if bit == 0 {
        lhs[word + 1] = high;
    } else {
        lhs[word + 1] = (high << bit) | (low >> (64 - bit));
        lhs[word + 2] = high >> (64 - bit);
    }
    if lhs.iter().rev().cmp(rhs.iter().rev()).is_gt() {
        return Err(invalid());
    }
    Ok(())
}
