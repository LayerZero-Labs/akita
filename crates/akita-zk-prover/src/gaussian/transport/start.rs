use super::super::fixed::sub;
use akita_params::zk::transport::START_CDT;
use rand_core::RngCore;
use zeroize::Zeroizing;

/// Each coefficient is four times a discrete Gaussian of width one.
/// Compare the same 192-bit coin with all 30 cumulative thresholds.
pub(crate) fn sample(rng: &mut impl RngCore) -> Zeroizing<[i8; 64]> {
    let mut c = Zeroizing::new([0; 64]);
    for x in c.iter_mut() {
        let u = Zeroizing::new([rng.next_u64(), rng.next_u64(), rng.next_u64()]);
        *x = START_CDT.iter().fold(-60, |v, &threshold| {
            v + 4 * (1 - sub(*u, threshold).1 as i8)
        });
    }
    c
}
