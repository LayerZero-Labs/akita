//! CPU arithmetic for the selected degree18 root, using the canonical runner.

use akita_algebra::poly::fold_evals_in_place;
use akita_error::AkitaError;
use akita_sumcheck::SumcheckKernel;
use akita_types::binary_source::SelectedSetupMaterial;
use akita_types::native_root_relation::{
    NativeRootWeights, RootWeightProfiles, SelectedRootSession, SELECTED_ROOT_DEGREE,
};
use jolt_field::{One, Prime128Offset275 as P, Ring, Zero};
use jolt_poly::UnivariatePoly;

mod arithmetic;

/// A selected root kernel tied to one actual admitted group1 commitment and
/// the existing mutable proof lifetime. Its source allocation cannot substitute
/// a manually phased witness, and a cloned lease cannot survive scope cleanup.
pub struct CpuSelectedRootSession {
    binding: crate::native_root::SelectedLiveBinding,
    kernel: SelectedRootKernel,
}
impl CpuSelectedRootSession {
    pub(crate) fn new(
        binding: crate::native_root::SelectedLiveBinding,
        witness: Vec<i8>,
        linear: NativeRootWeights<P>,
        negative_binary: Vec<(usize, P)>,
        equality_point: Vec<P>,
        range_batch: P,
    ) -> Result<Self, AkitaError> {
        binding.validate()?;
        let kernel = SelectedRootKernel::new(
            binding.material.clone(),
            witness,
            linear,
            negative_binary,
            equality_point,
            range_batch,
        )?;
        Ok(Self { binding, kernel })
    }
}
impl SumcheckKernel<P> for CpuSelectedRootSession {
    fn num_rounds(&self) -> usize {
        self.kernel.num_rounds()
    }
    fn degree_bound(&self) -> usize {
        self.kernel.degree_bound()
    }
    fn input_claim(&self) -> P {
        self.kernel.input_claim()
    }
    fn round_polynomial(
        &mut self,
        round: usize,
        claim: P,
    ) -> Result<UnivariatePoly<P>, AkitaError> {
        self.binding.validate()?;
        self.kernel.round_polynomial(round, claim)
    }
    fn bind_challenge(&mut self, round: usize, challenge: P) -> Result<(), AkitaError> {
        self.binding.validate()?;
        self.kernel.bind_challenge(round, challenge)
    }
    fn finish(&mut self) -> Result<(), AkitaError> {
        self.binding.validate()?;
        self.kernel.finish()
    }
}
impl SelectedRootSession for CpuSelectedRootSession {
    fn material(&self) -> &SelectedSetupMaterial {
        &self.binding.material
    }
    fn witness_evaluation(&self) -> Result<P, AkitaError> {
        self.binding.validate()?;
        self.kernel.witness_evaluation()
    }
}

#[cfg(test)]
#[path = "selected_tests.rs"]
mod tests;

enum Weights {
    Profiles(RootWeightProfiles<P>, usize),
    Dense(Vec<P>),
}
impl Weights {
    fn new(weights: &NativeRootWeights<P>, rounds: usize) -> Result<Self, AkitaError> {
        let block_bits = rounds.min(8);
        Ok(Self::Profiles(weights.profiles(block_bits)?, block_bits))
    }
    fn pair(&self, left: usize) -> Result<(P, P), AkitaError> {
        match self {
            Self::Profiles(profiles, bits) if *bits != 0 && left + 1 < profiles.len() => {
                Ok(profiles.pair(left))
            }
            Self::Dense(values) => Ok((
                *values.get(left).ok_or(AkitaError::InvalidProof)?,
                *values.get(left + 1).ok_or(AkitaError::InvalidProof)?,
            )),
            _ => Err(AkitaError::InvalidProof),
        }
    }
    fn bind(&mut self, challenge: P) {
        match self {
            Self::Profiles(profiles, bits) => {
                profiles.bind(challenge);
                *bits -= 1;
                if *bits == 0 {
                    *self = Self::Dense(profiles.take_dense());
                }
            }
            Self::Dense(values) => fold_evals_in_place(values, challenge),
        }
    }
}

enum Witness {
    Digits(Vec<i8>),
    Bound(Vec<P>),
}
impl Witness {
    fn len(&self) -> usize {
        match self {
            Self::Digits(v) => v.len(),
            Self::Bound(v) => v.len(),
        }
    }
    fn get(&self, index: usize) -> P {
        match self {
            Self::Digits(v) => P::from_i64(i64::from(v.get(index).copied().unwrap_or(0))),
            Self::Bound(v) => v.get(index).copied().unwrap_or_else(P::zero),
        }
    }
    fn bind(&mut self, challenge: P) -> Result<(), AkitaError> {
        match self {
            Self::Digits(values) => {
                let count = values.len().div_ceil(2);
                let mut bound = Vec::new();
                bound
                    .try_reserve_exact(count)
                    .map_err(|_| AkitaError::InvalidProof)?;
                for left in (0..values.len()).step_by(2) {
                    let a = P::from_i64(i64::from(values.get(left).copied().unwrap_or(0)));
                    let b = P::from_i64(i64::from(values.get(left + 1).copied().unwrap_or(0)));
                    bound.push(a + (b - a) * challenge);
                }
                *self = Self::Bound(bound);
            }
            Self::Bound(values) => {
                if values.len() > 1 {
                    fold_evals_in_place(values, challenge);
                } else if let Some(value) = values.first_mut() {
                    *value *= P::one() - challenge;
                }
            }
        }
        Ok(())
    }
}

/// One privately retained CPU root session. Construction is backend-owned;
/// arbitrary public tables cannot manufacture an authenticated PCS endpoint.
struct SelectedRootKernel {
    material: SelectedSetupMaterial,
    witness: Witness,
    linear: Weights,
    negative_binary: Weights,
    equality_point: Vec<P>,
    equality_prefix: P,
    range_batch: P,
    claim: P,
    initial_claim: P,
    domain_len: usize,
    next_round: usize,
    pending: Option<UnivariatePoly<P>>,
    zero: bool,
}

impl SelectedRootKernel {
    pub(crate) fn new(
        material: SelectedSetupMaterial,
        mut witness: Vec<i8>,
        linear: NativeRootWeights<P>,
        negative_binary: Vec<(usize, P)>,
        equality_point: Vec<P>,
        range_batch: P,
    ) -> Result<Self, AkitaError> {
        let domain_len = linear.table_len();
        if domain_len < 2
            || !domain_len.is_power_of_two()
            || domain_len > (1 << 25)
            || witness.len() > domain_len
            || equality_point.len() != domain_len.trailing_zeros() as usize
        {
            return Err(AkitaError::InvalidInput(
                "invalid selected root witness domain".into(),
            ));
        }
        let rounds = equality_point.len();
        let input_claim = linear.claim();
        let negative = NativeRootWeights::new(domain_len, negative_binary, P::zero())?;
        // Compact zeros are algebraic zero extension, not a different domain.
        let active = witness
            .iter()
            .rposition(|&value| value != 0)
            .map_or(0, |i| i + 1);
        witness.truncate(active);
        if active != 0 {
            let padded = active
                .checked_next_power_of_two()
                .ok_or(AkitaError::InvalidProof)?;
            witness
                .try_reserve_exact(padded - active)
                .map_err(|_| AkitaError::InvalidProof)?;
            witness.resize(padded, 0);
        }
        Ok(Self {
            material,
            witness: Witness::Digits(witness),
            linear: Weights::new(&linear, rounds)?,
            negative_binary: Weights::new(&negative, rounds)?,
            equality_point,
            equality_prefix: P::one(),
            range_batch,
            claim: input_claim,
            initial_claim: input_claim,
            domain_len,
            next_round: 0,
            pending: None,
            zero: active == 0,
        })
    }
}

impl SumcheckKernel<P> for SelectedRootKernel {
    fn num_rounds(&self) -> usize {
        self.equality_point.len()
    }
    fn degree_bound(&self) -> usize {
        SELECTED_ROOT_DEGREE
    }
    fn input_claim(&self) -> P {
        self.initial_claim
    }
    fn round_polynomial(
        &mut self,
        round: usize,
        claim: P,
    ) -> Result<UnivariatePoly<P>, AkitaError> {
        if round != self.next_round
            || round >= self.num_rounds()
            || self.pending.is_some()
            || claim != self.claim
        {
            return Err(AkitaError::InvalidProof);
        }
        let evaluations = arithmetic::evaluations(self, round, claim)?;
        let polynomial = UnivariatePoly::from_evals(&evaluations);
        self.pending = Some(polynomial.clone());
        Ok(polynomial)
    }
    fn bind_challenge(&mut self, round: usize, challenge: P) -> Result<(), AkitaError> {
        if round != self.next_round || round >= self.num_rounds() {
            return Err(AkitaError::InvalidProof);
        }
        let polynomial = self.pending.take().ok_or(AkitaError::InvalidProof)?;
        self.claim = polynomial.evaluate(challenge);
        if !self.zero {
            self.witness.bind(challenge)?;
            self.linear.bind(challenge);
            self.negative_binary.bind(challenge);
        }
        let tau = self.equality_point[round];
        self.equality_prefix *= (P::one() - tau) * (P::one() - challenge) + tau * challenge;
        self.next_round += 1;
        Ok(())
    }
    fn finish(&mut self) -> Result<(), AkitaError> {
        if self.next_round != self.num_rounds() || self.pending.is_some() {
            return Err(AkitaError::InvalidProof);
        }
        Ok(())
    }
}
impl SelectedRootSession for SelectedRootKernel {
    fn material(&self) -> &SelectedSetupMaterial {
        &self.material
    }
    fn witness_evaluation(&self) -> Result<P, AkitaError> {
        if self.next_round != self.num_rounds() || self.pending.is_some() {
            return Err(AkitaError::InvalidProof);
        }
        Ok(self.witness.get(0))
    }
}
