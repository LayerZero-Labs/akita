//! Deterministic benchmark inputs and independent claimed evaluations.
use super::config::F;
use akita_algebra::binary::BinaryField128;
use akita_error::{checked, AkitaError};
use akita_params::binary_setup::BinaryFieldProfile;
use akita_types::binary_source::{
    BinaryCommittedGroupManifest, BinaryIndexMap, BinaryRootGeometry, BinarySourceDescriptor,
    BinaryWordClaim, PrimeGroupClaim, PrimePlaneClaim,
};
use jolt_field::{CanonicalEncoding, One, Ring, Zero};
use serde::{Deserialize, Serialize};

#[derive(Clone, Serialize, Deserialize)]
pub(super) struct Claims {
    pub word_point: Option<Vec<[u8; 16]>>,
    pub word_value: [u8; 16],
    pub prime: Option<(Vec<u128>, u128)>,
}

pub(super) fn descriptor(
    log_carriers: usize,
    policy: BinaryRootGeometry,
) -> Result<BinarySourceDescriptor, AkitaError> {
    let count = checked::pow2(log_carriers).ok_or(AkitaError::InvalidProof)?;
    // Smoke exercises the same kernels with a narrow matrix; benchmark rows
    // take the admitted column count of their policy, with rank three.
    let columns = if log_carriers == 10 {
        2
    } else {
        let columns = policy.columns(log_carriers)?;
        policy.admit(log_carriers, columns)?;
        columns
    };
    let mut index = BinaryIndexMap::new(128, count, count, columns)?;
    // A planner-chosen A block width; the default blocks need no call. This
    // example builds akita-types with `test-support`, which relaxes block
    // widths only for sources below 2^18 carriers: every measured size takes
    // the production rule (`BinaryIndexMap::admit_a_blocks`).
    if log_carriers != 10 && policy.a_block_rows.is_some() {
        index = index.with_a_block_rows(policy.a_block_rows(log_carriers, columns)?)?;
    }
    let profiles =
        BinaryCommittedGroupManifest::profiles_for_field(&index, 1, 0, BinaryFieldProfile::P128)?;
    // The policy also fixes the root's lane layout at this size, which the
    // descriptor binds.
    Ok(
        BinarySourceDescriptor::new(index, vec![[29; 32]], profiles)?
            .with_root_lane_layout(policy.lane_layout(log_carriers)),
    )
}

pub(super) fn words(count: usize) -> Vec<u128> {
    (0..count)
        .map(|i| {
            // A fixed integer mixer makes the source reproducible across modes.
            let x = (i as u128).wrapping_add(0x0123_4567_89ab_cdef_fedc_ba98_7654_3210);
            let x = (x ^ (x >> 31)).wrapping_mul(0xda94_2042_e4dd_58b5_9e37_79b9_7f4a_7c15);
            x ^ (x >> 47)
        })
        .collect()
}

pub(super) fn evaluate(log: usize, shape: &str, words: &[u128]) -> Result<Claims, AkitaError> {
    let mut result = Claims {
        word_point: None,
        word_value: [0; 16],
        prime: None,
    };
    {
        let point = (0..log)
            .map(|axis| (31 + axis as u128 * 17).to_le_bytes())
            .collect::<Vec<_>>();
        let mut values = words.iter().map(|&w| host(w)).collect::<Vec<_>>();
        for coordinate in &point {
            let r = host(u128::from_le_bytes(*coordinate));
            let half = values.len() / 2;
            for i in 0..half {
                values[i] = values[2 * i] + r * (values[2 * i] + values[2 * i + 1]);
            }
            values.truncate(half);
        }
        let [low, high] = values.first().ok_or(AkitaError::InvalidProof)?.to_words();
        result.word_value = (u128::from(low) | (u128::from(high) << 64)).to_le_bytes();
        result.word_point = Some(point);
    }
    if shape != "binary-claim" {
        let arity = checked::sum([8, log]).ok_or(AkitaError::InvalidProof)?;
        let point = (0..arity)
            .map(|axis| 19 + axis as u128 * 7)
            .collect::<Vec<_>>();
        let mut bit_weights = vec![F::one()];
        for &r in point.get(..8).ok_or(AkitaError::InvalidProof)? {
            let r = F::from_u128(r);
            let size = bit_weights.len();
            bit_weights.resize(
                checked::product([size, 2]).ok_or(AkitaError::InvalidProof)?,
                F::zero(),
            );
            for i in 0..size {
                let old = bit_weights[i];
                bit_weights[i] = old * (F::one() - r);
                bit_weights[i + size] = old * r;
            }
        }
        let mut values = words
            .iter()
            .map(|&word| {
                bit_weights
                    .iter()
                    .take(128)
                    .enumerate()
                    .fold(F::zero(), |sum, (bit, weight)| {
                        if (word >> bit) & 1 == 0 {
                            sum
                        } else {
                            sum + *weight
                        }
                    })
            })
            .collect::<Vec<_>>();
        for &r in point.get(8..).ok_or(AkitaError::InvalidProof)? {
            let r = F::from_u128(r);
            let half = values.len() / 2;
            for i in 0..half {
                values[i] = values[2 * i] + r * (values[2 * i + 1] - values[2 * i]);
            }
            values.truncate(half);
        }
        let value = values
            .first()
            .ok_or(AkitaError::InvalidProof)?
            .to_u128_checked()
            .ok_or(AkitaError::InvalidProof)?;
        result.prime = Some((point, value));
    }
    Ok(result)
}

fn host(value: u128) -> BinaryField128 {
    BinaryField128::from_words([value as u64, (value >> 64) as u64])
}

impl Claims {
    pub(super) fn word(
        &self,
        descriptor: &BinarySourceDescriptor,
    ) -> Result<Option<BinaryWordClaim>, AkitaError> {
        self.word_point
            .as_ref()
            .map(|point| BinaryWordClaim::new(descriptor, [29; 32], point.clone(), self.word_value))
            .transpose()
    }
    pub(super) fn prime(&self) -> Option<PrimeGroupClaim> {
        self.prime.as_ref().map(|(point, value)| PrimeGroupClaim {
            point: point.iter().copied().map(Into::into).collect(),
            evaluations: vec![PrimePlaneClaim {
                polynomial: 0,
                value: (*value).into(),
            }],
        })
    }
}
