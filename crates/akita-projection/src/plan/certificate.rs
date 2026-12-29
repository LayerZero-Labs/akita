use super::{CertifiedTopology, RHO_LB_SHIFT};

/// Whether `topology`'s pinned certificate holds: its comparison peak
/// recomputed exactly, and `rho_lb_num / 2^64 <= (1/1024)^L * (33/32)^e`.
pub(super) const fn holds(topology: &CertifiedTopology) -> bool {
    let layers = topology.num_layers;
    let widths = topology.widths;
    let exponent = match (topology.groups, layers, widths) {
        (4, 4, [43, 43, 43, 40, 0, 0]) => 1057,
        (4, 3, [43, 43, 40, 0, 0, 0]) => 767,
        (4, 2, [43, 40, 0, 0, 0, 0]) => 476,
        (4, 2, [64, 64, 0, 0, 0, 0]) => 595,
        (4, 3, [56, 56, 56, 0, 0, 0]) => 884,
        (2, 2, [128, 128, 0, 0, 0, 0]) => 641,
        (1, 2, [384, 384, 0, 0, 0, 0]) => 727,
        (1, 2, [512, 512, 0, 0, 0, 0]) => 750,
        (12, 2, [15, 14, 0, 0, 0, 0]) => 405,
        (12, 3, [15, 16, 14, 0, 0, 0]) => 612,
        (12, 4, [15, 18, 18, 14, 0, 0]) => 919,
        (12, 4, [15, 22, 22, 14, 0, 0]) => 956,
        (12, 5, [15, 18, 18, 18, 14, 0]) => 1167,
        (12, 6, [15, 22, 22, 22, 22, 14]) => 1507,
        _ => return false,
    };
    if topology.rho_grid_exponent != exponent {
        return false;
    }
    // Every active factor 121 * width / 500 exceeds one, so the last
    // prefix gives the maximum comparison peak.
    let mut peak_num = 1u128;
    let mut layer = 0;
    while layer < layers {
        peak_num *= 121 * widths[layer] as u128;
        layer += 1;
    }
    if topology.comparison_peak_num != peak_num
        || topology.comparison_peak_den != 500u128.pow(layers as u32)
    {
        return false;
    }

    // rho_lb_num * 2^(10L + 5e) <= 2^64 * 33^e. With e <= 1507, 160 binary
    // limbs suffice even using 33^e < 2^(6e). Each round multiplies by up to
    // 33^12 < 2^61, so every product limb * 33^12 + carry stays below 2^126.
    const LIMBS: usize = 160;
    const ROUND_POWER: u32 = 12;
    let mut rhs = [0u64; LIMBS];
    rhs[(RHO_LB_SHIFT / 64) as usize] = 1 << (RHO_LB_SHIFT % 64);
    let mut remaining = exponent;
    while remaining > 0 {
        let power = if remaining < ROUND_POWER {
            remaining
        } else {
            ROUND_POWER
        };
        let factor = 33u128.pow(power);
        remaining -= power;
        let mut carry = 0u128;
        let mut limb = 0;
        while limb < LIMBS {
            let prod = rhs[limb] as u128 * factor + carry;
            rhs[limb] = prod as u64;
            carry = prod >> 64;
            limb += 1;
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
    let mut limb = LIMBS;
    while limb > 0 {
        limb -= 1;
        if lhs[limb] != rhs[limb] {
            return lhs[limb] < rhs[limb];
        }
    }
    true
}
