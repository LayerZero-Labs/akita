use super::device::{
    Stage3ContractCoeffsInput, Stage3ContractIndicesInput, Stage3SetupDevice, STAGE3_SETUP_DEVICE,
};
use super::utils::{
    accumulate_left_round, fold_and_accumulate_left_round, fold_dense_left_round,
    fold_factor_in_place,
};
#[cfg(test)]
use super::utils::{accumulate_right_round, fold_left_round, fold_right_round, product_claim};
use crate::{as_fp128_slice, cast_fp128_vec};
use akita_algebra::eq_poly::EqPolynomial;
use jolt_poly::UnivariatePoly;

use akita_error::{checked, AkitaError};
use akita_sumcheck::SumcheckKernel;
use jolt_field::solinas::parallel::*;
use jolt_field::{Field, MulBaseUnreduced, Prime128Offset6A23801F, Ring, Zero};
use std::any::Any;
use std::sync::Arc;

pub(in crate::opaque::sumcheck) enum SetupProductSource<F: Field> {
    Expanded(Arc<akita_types::AkitaExpandedSetup<F>>),
    #[cfg(test)]
    Table(Vec<F>),
}

impl<F: Field> SetupProductSource<F> {
    fn coefficients(&self) -> &[F] {
        match self {
            Self::Expanded(setup) => setup.shared_matrix().as_field_slice(),
            #[cfg(test)]
            Self::Table(table) => table,
        }
    }

    /// The [`Prime128Offset6A23801F`] setup whose shared matrix is
    /// [`Self::coefficients`], if any.
    fn fp128_owner(&self) -> Option<&Arc<akita_types::AkitaExpandedSetup<Prime128Offset6A23801F>>>
    where
        F: 'static,
    {
        match self {
            Self::Expanded(setup) => (setup as &dyn Any).downcast_ref(),
            #[cfg(test)]
            Self::Table(_) => None,
        }
    }
}

/// Run the coefficient pass on `device` when both fields are
/// [`Prime128Offset6A23801F`]; `None` leaves it on the CPU.
fn try_device_contract_coefficients<F: Field + 'static, E: Field + 'static>(
    device: Option<&dyn Stage3SetupDevice>,
    source: &SetupProductSource<F>,
    coefficient_len: usize,
    required_rows: usize,
    index_factor: &[E],
) -> Option<Result<Vec<E>, AkitaError>> {
    let device = device?;
    let input = Stage3ContractCoeffsInput {
        setup_coeffs: as_fp128_slice(source.coefficients())?,
        owner: source.fp128_owner(),
        coefficient_len,
        required_rows,
        index_weights: as_fp128_slice(index_factor.get(..required_rows)?)?,
    };
    Some(device_contraction(
        device.contract_coefficients(&input)?,
        coefficient_len,
    ))
}

/// Run the index pass on `device` when both fields are
/// [`Prime128Offset6A23801F`]; `None` leaves it on the CPU.
fn try_device_contract_indices<F: Field + 'static, E: Field + 'static>(
    device: Option<&dyn Stage3SetupDevice>,
    source: &SetupProductSource<F>,
    coefficient_len: usize,
    rows: usize,
    coefficient_eq: &[E],
) -> Option<Result<Vec<E>, AkitaError>> {
    let device = device?;
    let input = Stage3ContractIndicesInput {
        setup_coeffs: as_fp128_slice(source.coefficients())?,
        owner: source.fp128_owner(),
        coefficient_len,
        rows,
        coefficient_eq: as_fp128_slice(coefficient_eq)?,
    };
    Some(device_contraction(device.contract_indices(&input)?, rows))
}

/// Accept a device contraction of `len` elements. Callers reach this only
/// after `as_fp128_slice` accepted `E`.
fn device_contraction<E: Field + 'static>(
    output: Result<Vec<Prime128Offset6A23801F>, AkitaError>,
    len: usize,
) -> Result<Vec<E>, AkitaError> {
    let output = output?;
    if output.len() != len {
        return Err(AkitaError::Internal(
            "Stage 3 device returned a contraction of the wrong length".into(),
        ));
    }
    Ok(cast_fp128_vec(output))
}

/// One dense factored setup-product term
/// `sum_{left,right} table[left,right] * left_factor[left] * right_factor[right]`.
#[cfg(test)]
pub(in crate::opaque::sumcheck) struct FactoredProductTerm<E: Field> {
    table: Vec<E>,
    left_factor: Vec<E>,
    right_factor: Vec<E>,
    input_claim: E,
    right_rounds: usize,
    total_rounds: usize,
}

/// One coefficient contraction and its factor, folded at the common challenges.
pub(in crate::opaque::sumcheck) struct CoefficientTerm<E> {
    pub(in crate::opaque::sumcheck) table: Vec<E>,
    pub(in crate::opaque::sumcheck) factor: Vec<E>,
}

/// Index factors retained until all coefficient factors have become scalars.
pub(in crate::opaque::sumcheck) enum SetupProductWeights<E: Field> {
    Dense(Vec<E>),
    Retained(Vec<akita_types::setup_claims::SetupWeightTerm<E>>),
    Regenerate {
        polynomial: akita_types::setup_claims::SetupPolynomialId,
        query: akita_types::setup_claims::SetupQuery<E>,
    },
}

/// Degree-two product sumcheck over one shared, base-field setup source.
///
/// Ordinary Stage 3 supplies one term. Accumulation supplies several weighted
/// terms, sharing coefficient challenges and merging into one index product.
/// Both cases retain only contracted coefficient and index tables.
pub struct SetupProductSumcheck<F: Field, E: Field> {
    setup: SetupProductSource<F>,
    row_capacity: usize,
    coefficient_len: usize,
    total_rounds: usize,
    coefficient_challenges: Vec<E>,
    terms: Vec<CoefficientTerm<E>>,
    weights: Vec<SetupProductWeights<E>>,
    index_table: Vec<E>,
    index_factor: Vec<E>,
    /// Buffers the next index fold writes before they trade places with
    /// `index_table` and `index_factor`.
    index_scratch: (Vec<E>, Vec<E>),
    /// The next index round's polynomial, accumulated by the fold before it.
    next_index_poly: Option<UnivariatePoly<E>>,
    input_claim: E,
    claim: E,
    round: usize,
    pending: Option<UnivariatePoly<E>>,
}

impl<F, E> SetupProductSumcheck<F, E>
where
    F: Field + 'static,
    E: Field + Ring + MulBaseUnreduced<F> + 'static,
{
    pub(in crate::opaque::sumcheck) fn new(
        source: SetupProductSource<F>,
        required_rows: usize,
        index_factor: Vec<E>,
        coefficient_factor: Vec<E>,
    ) -> Result<Self, AkitaError> {
        let row_capacity = index_factor.len();
        let coefficient_len = coefficient_factor.len();
        let source_len = checked::product([row_capacity, coefficient_len])
            .ok_or_else(|| AkitaError::Internal("setup source length overflow".into()))?;
        if required_rows == 0
            || !row_capacity.is_power_of_two()
            || !coefficient_len.is_power_of_two()
            || required_rows > row_capacity
            || source.coefficients().len() < source_len
        {
            return Err(AkitaError::Internal(
                "rectangular setup-product dimensions are invalid".into(),
            ));
        }
        let table = {
            let _span = tracing::info_span!(
                "stage3_setup_coefficient_pass",
                kernel = "rectangular_base_field",
                source_pass = 1u64,
                source_rows = required_rows as u64,
                coefficient_len = coefficient_len as u64,
                base_to_extension_lifts = 0u64,
                setup_table_state_elements = (coefficient_len + row_capacity) as u64,
            )
            .entered();
            match try_device_contract_coefficients(
                STAGE3_SETUP_DEVICE.get().map(Arc::as_ref),
                &source,
                coefficient_len,
                required_rows,
                &index_factor,
            ) {
                Some(table) => table?,
                None => contract_setup_coefficients(
                    source.coefficients(),
                    coefficient_len,
                    required_rows,
                    |index| index_factor[index],
                ),
            }
        };
        Self::from_prepared(
            source,
            row_capacity,
            coefficient_len,
            vec![CoefficientTerm {
                table,
                factor: coefficient_factor,
            }],
            vec![SetupProductWeights::Dense(index_factor)],
        )
    }

    pub(in crate::opaque::sumcheck) fn from_prepared(
        setup: SetupProductSource<F>,
        row_capacity: usize,
        coefficient_len: usize,
        terms: Vec<CoefficientTerm<E>>,
        weights: Vec<SetupProductWeights<E>>,
    ) -> Result<Self, AkitaError> {
        let source_len =
            checked::product([row_capacity, coefficient_len]).ok_or(AkitaError::InvalidProof)?;
        if !row_capacity.is_power_of_two()
            || !coefficient_len.is_power_of_two()
            || setup.coefficients().len() < source_len
            || terms.iter().any(|term| {
                term.table.len() != coefficient_len || term.factor.len() != coefficient_len
            })
        {
            return Err(AkitaError::InvalidInput(
                "invalid prepared setup product".into(),
            ));
        }
        let input_claim = terms
            .iter()
            .flat_map(|term| term.table.iter().zip(&term.factor))
            .fold(E::zero(), |sum, (&value, &factor)| sum + value * factor);
        let mut product = Self {
            setup,
            row_capacity,
            coefficient_len,
            total_rounds: coefficient_len.trailing_zeros() as usize
                + row_capacity.trailing_zeros() as usize,
            coefficient_challenges: Vec::new(),
            terms,
            weights,
            index_table: Vec::new(),
            index_factor: Vec::new(),
            index_scratch: (Vec::new(), Vec::new()),
            next_index_poly: None,
            input_claim,
            claim: input_claim,
            round: 0,
            pending: None,
        };
        if coefficient_len == 1 {
            product.materialize_index_table()?;
        }
        Ok(product)
    }

    fn compute_round_univariate(&self) -> UnivariatePoly<E> {
        let (constant, linear, quadratic) = if self.index_table.is_empty() {
            self.terms
                .iter()
                .fold((E::zero(), E::zero(), E::zero()), |sum, term| {
                    let p = accumulate_left_round(&term.table, &term.factor, E::one());
                    (sum.0 + p.0, sum.1 + p.1, sum.2 + p.2)
                })
        } else {
            accumulate_left_round(&self.index_table, &self.index_factor, E::one())
        };
        UnivariatePoly::new(vec![constant, linear, quadratic])
    }

    fn ingest_challenge(&mut self, round: usize, challenge: E) -> Result<(), AkitaError> {
        if round < self.coefficient_len.trailing_zeros() as usize {
            self.coefficient_challenges.push(challenge);
            for term in &mut self.terms {
                fold_dense_left_round(&mut term.table, challenge);
                fold_factor_in_place(&mut term.factor, challenge);
            }
            if round + 1 == self.coefficient_len.trailing_zeros() as usize {
                self.materialize_index_table()?;
            }
        } else {
            let (next_table, next_factor) = &mut self.index_scratch;
            let next_sums = fold_and_accumulate_left_round(
                &self.index_table,
                &self.index_factor,
                challenge,
                next_table,
                next_factor,
            );
            std::mem::swap(&mut self.index_table, next_table);
            std::mem::swap(&mut self.index_factor, next_factor);
            self.next_index_poly = next_sums.map(|(constant, linear, quadratic)| {
                UnivariatePoly::new(vec![constant, linear, quadratic])
            });
        }
        Ok(())
    }

    fn materialize_index_table(&mut self) -> Result<(), AkitaError> {
        let equality = EqPolynomial::evals(&self.coefficient_challenges)?;
        let weights = std::mem::take(&mut self.weights);
        // The index pass may run on a device; the CPU combines weights meanwhile.
        let (index_table, index_factor) = cfg_join!(
            || {
                let _span = tracing::info_span!(
                    "stage3_setup_index_pass",
                    kernel = "rectangular_base_field",
                    source_pass = 2u64,
                    source_rows = self.row_capacity as u64,
                    coefficient_len = self.coefficient_len as u64,
                    base_to_extension_lifts = 0u64,
                    setup_table_state_elements = (self.row_capacity + self.coefficient_len) as u64,
                )
                .entered();
                try_device_contract_indices(
                    STAGE3_SETUP_DEVICE.get().map(Arc::as_ref),
                    &self.setup,
                    self.coefficient_len,
                    self.row_capacity,
                    &equality,
                )
                .unwrap_or_else(|| {
                    Ok(contract_setup_indices(
                        self.setup.coefficients(),
                        self.coefficient_len,
                        self.row_capacity,
                        &equality,
                    ))
                })
            },
            || self.combine_index_weights(weights)
        );
        self.terms.clear();
        self.index_table = index_table?;
        self.index_factor = index_factor?;
        Ok(())
    }

    /// Sum every index weight, scaled by its folded coefficient factor.
    fn combine_index_weights(
        &self,
        weights: Vec<SetupProductWeights<E>>,
    ) -> Result<Vec<E>, AkitaError> {
        let mut combined = vec![E::zero(); self.row_capacity];
        let mut terms = self.terms.iter();
        for weights in weights {
            match weights {
                SetupProductWeights::Dense(index) => {
                    let scale = *terms
                        .next()
                        .and_then(|term| term.factor.first())
                        .ok_or(AkitaError::InvalidProof)?;
                    if index.len() != combined.len() {
                        return Err(AkitaError::InvalidProof);
                    }
                    cfg_iter_mut!(combined)
                        .zip(cfg_iter!(index))
                        .for_each(|(output, &weight)| *output += scale * weight);
                }
                weights => {
                    let factors = match weights {
                        SetupProductWeights::Retained(factors) => factors,
                        SetupProductWeights::Regenerate { polynomial, query } => {
                            query.compile(&polynomial, self.coefficient_len, None)?
                        }
                        SetupProductWeights::Dense(_) => return Err(AkitaError::InvalidProof),
                    };
                    for factor in factors {
                        let scale = *terms
                            .next()
                            .and_then(|term| term.factor.first())
                            .ok_or(AkitaError::InvalidProof)?;
                        if !scale.is_zero() {
                            factor.add_scaled_index(scale, &mut combined)?;
                        }
                    }
                }
            }
        }
        if terms.next().is_some() {
            return Err(AkitaError::InvalidProof);
        }
        Ok(combined)
    }

    pub(in crate::opaque::sumcheck) fn folded_table_value(&self) -> Result<E, AkitaError> {
        if self.round != self.total_rounds
            || self.pending.is_some()
            || self.index_table.len() != 1
            || self.index_factor.len() != 1
        {
            return Err(AkitaError::InvalidInput("incomplete setup product".into()));
        }
        Ok(self.index_table[0])
    }
}

impl<F, E> SumcheckKernel<E> for SetupProductSumcheck<F, E>
where
    F: Field + 'static,
    E: Field + Ring + MulBaseUnreduced<F> + 'static,
{
    fn num_rounds(&self) -> usize {
        self.total_rounds
    }
    fn degree_bound(&self) -> usize {
        2
    }
    fn input_claim(&self) -> E {
        self.input_claim
    }

    fn round_polynomial(
        &mut self,
        round: usize,
        claim: E,
    ) -> Result<UnivariatePoly<E>, AkitaError> {
        if round != self.round
            || round >= self.total_rounds
            || self.pending.is_some()
            || claim != self.claim
        {
            return Err(AkitaError::InvalidInput(
                "invalid setup product round progression".into(),
            ));
        }
        let polynomial = self
            .next_index_poly
            .take()
            .unwrap_or_else(|| self.compute_round_univariate());
        self.pending = Some(polynomial.clone());
        Ok(polynomial)
    }

    fn bind_challenge(&mut self, round: usize, challenge: E) -> Result<(), AkitaError> {
        if round != self.round || round >= self.total_rounds {
            return Err(AkitaError::InvalidInput(
                "invalid setup product challenge progression".into(),
            ));
        }
        let polynomial = self.pending.take().ok_or_else(|| {
            AkitaError::InvalidInput("setup challenge without round polynomial".into())
        })?;
        self.claim = polynomial.evaluate(challenge);
        self.ingest_challenge(round, challenge)?;
        self.round += 1;
        Ok(())
    }

    fn finish(&mut self) -> Result<(), AkitaError> {
        self.folded_table_value().map(|_| ())
    }
}

#[cfg(test)]
impl<E: Field + Ring> FactoredProductTerm<E> {
    /// Construct a dense factored product-sumcheck term.
    ///
    /// Returns an error if factor lengths are not powers of two, are empty, or
    /// if `table.len() != left_factor.len() * right_factor.len()`.
    pub(in crate::opaque::sumcheck) fn new_dense(
        table: Vec<E>,
        left_factor: Vec<E>,
        right_factor: Vec<E>,
    ) -> Result<Self, AkitaError> {
        if left_factor.is_empty()
            || right_factor.is_empty()
            || !left_factor.len().is_power_of_two()
            || !right_factor.len().is_power_of_two()
        {
            return Err(AkitaError::InvalidInput(
                "factored product dimensions must be non-empty powers of two".into(),
            ));
        }
        let expected_len = left_factor
            .len()
            .checked_mul(right_factor.len())
            .ok_or_else(|| AkitaError::InvalidInput("factored product size overflow".into()))?;
        if table.len() != expected_len {
            return Err(AkitaError::InvalidSize {
                expected: expected_len,
                actual: table.len(),
            });
        }

        let input_claim = product_claim(&table, &left_factor, &right_factor);
        let right_rounds = right_factor.len().trailing_zeros() as usize;
        let total_rounds = right_rounds + left_factor.len().trailing_zeros() as usize;
        Ok(Self {
            table,
            left_factor,
            right_factor,
            input_claim,
            right_rounds,
            total_rounds,
        })
    }

    pub(in crate::opaque::sumcheck) const fn num_rounds(&self) -> usize {
        self.total_rounds
    }

    pub(in crate::opaque::sumcheck) const fn input_claim(&self) -> E {
        self.input_claim
    }

    pub(in crate::opaque::sumcheck) fn compute_round_univariate(
        &self,
        round: usize,
        _previous_claim: E,
    ) -> UnivariatePoly<E> {
        let (constant, linear, quadratic) = if round < self.right_rounds {
            accumulate_right_round(&self.table, &self.left_factor, &self.right_factor)
        } else {
            accumulate_left_round(&self.table, &self.left_factor, self.right_factor[0])
        };
        UnivariatePoly::new(vec![constant, linear, quadratic])
    }

    pub(in crate::opaque::sumcheck) fn ingest_challenge(&mut self, round: usize, challenge: E) {
        if round < self.right_rounds {
            fold_right_round(&mut self.table, &mut self.right_factor, challenge);
        } else {
            fold_left_round(&mut self.table, &mut self.left_factor, challenge);
        }
    }

    pub(in crate::opaque::sumcheck) fn folded_table_value(&self) -> Result<E, AkitaError> {
        if self.table.len() != 1 {
            return Err(AkitaError::InvalidSize {
                expected: 1,
                actual: self.table.len(),
            });
        }
        Ok(self.table[0])
    }
}

/// First rectangular pass, preserving base-by-extension products and delayed reduction.
pub(in crate::opaque::sumcheck) fn contract_setup_coefficients<F, E>(
    setup: &[F],
    coefficient_len: usize,
    required_rows: usize,
    index_weight: impl Fn(usize) -> E + Sync,
) -> Vec<E>
where
    F: Field,
    E: Field + Ring + MulBaseUnreduced<F>,
{
    let accumulators = cfg_fold_reduce!(
        0..required_rows,
        || (0..coefficient_len)
            .map(|_| { <E as jolt_field::Unreduced>::Product::zero() })
            .collect::<Vec<_>>(),
        |mut accumulators, setup_index| {
            let row_start = setup_index * coefficient_len;
            let factor = index_weight(setup_index);
            if factor.is_zero() {
                return accumulators;
            }
            for (accumulator, &coefficient) in accumulators
                .iter_mut()
                .zip(&setup[row_start..row_start + coefficient_len])
            {
                *accumulator += factor.mul_base_unreduced(coefficient);
            }
            accumulators
        },
        |mut left, right| {
            for (left, right) in left.iter_mut().zip(right) {
                *left += right;
            }
            left
        }
    );
    accumulators
        .into_iter()
        .map(E::reduce_product)
        .collect::<Vec<_>>()
}

/// Shared second pass: read the actual full prefix once at the common coefficient point.
pub(in crate::opaque::sumcheck) fn contract_setup_indices<F, E>(
    setup: &[F],
    coefficient_len: usize,
    rows: usize,
    coefficient_eq: &[E],
) -> Vec<E>
where
    F: Field,
    E: Field + Ring + MulBaseUnreduced<F>,
{
    cfg_into_iter!(0..rows)
        .map(|index| {
            let start = index * coefficient_len;
            E::dot_base(coefficient_eq, &setup[start..start + coefficient_len])
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use akita_algebra::ring::scalar_powers;
    use jolt_field::Prime128Offset275 as F;

    fn scalar(value: u64) -> F {
        F::from_u64(value)
    }

    fn setup_source(rows: usize, coefficient_len: usize) -> Vec<F> {
        (0..rows * coefficient_len)
            .map(|index| scalar(((index * 17 + index / coefficient_len * 5) % 251 + 1) as u64))
            .collect()
    }

    fn dense_term(
        setup: &[F],
        _required_rows: usize,
        row_capacity: usize,
        coefficient_len: usize,
        index_factor: Vec<F>,
        coefficient_factor: Vec<F>,
    ) -> FactoredProductTerm<F> {
        let mut table = vec![F::zero(); row_capacity * coefficient_len];
        table.copy_from_slice(&setup[..row_capacity * coefficient_len]);
        FactoredProductTerm::new_dense(table, index_factor, coefficient_factor)
            .expect("dense setup product")
    }

    fn assert_round_parity(required_rows: usize, row_capacity: usize, coefficient_len: usize) {
        let setup = setup_source(row_capacity, coefficient_len);
        let mut index_factor = (0..row_capacity)
            .map(|index| scalar((index * 13 + 3) as u64))
            .collect::<Vec<_>>();
        index_factor[required_rows..].fill(F::zero());
        let coefficient_factor = scalar_powers(scalar(7), coefficient_len).to_vec();
        let mut dense = dense_term(
            &setup,
            required_rows,
            row_capacity,
            coefficient_len,
            index_factor.clone(),
            coefficient_factor.clone(),
        );
        let mut rectangular = SetupProductSumcheck::new(
            SetupProductSource::Table(setup),
            required_rows,
            index_factor,
            coefficient_factor,
        )
        .expect("rectangular setup product");
        assert_eq!(dense.input_claim(), rectangular.input_claim());
        assert_eq!(dense.num_rounds(), rectangular.num_rounds());

        let mut claim = rectangular.input_claim();
        for round in 0..dense.num_rounds() {
            let dense_poly = dense.compute_round_univariate(round, dense.input_claim());
            let rectangular_poly = rectangular.round_polynomial(round, claim).unwrap();
            assert_eq!(dense_poly, rectangular_poly, "round {round}");
            let challenge = scalar((round * 19 + 11) as u64);
            dense.ingest_challenge(round, challenge);
            rectangular.bind_challenge(round, challenge).unwrap();
            claim = rectangular_poly.evaluate(challenge);
        }
        assert_eq!(
            dense.folded_table_value().expect("dense folded setup"),
            rectangular
                .folded_table_value()
                .expect("rectangular folded setup")
        );
    }

    #[test]
    fn rectangular_setup_product_matches_dense_rounds_with_padding() {
        assert_round_parity(5, 8, 8);
    }

    #[test]
    fn rectangular_setup_product_matches_dense_rounds_without_padding() {
        assert_round_parity(16, 16, 64);
    }

    #[test]
    fn rectangular_setup_product_materializes_index_state_without_coefficient_rounds() {
        assert_round_parity(3, 4, 1);
        assert_round_parity(1, 1, 1);
    }

    #[test]
    fn rectangular_setup_product_fuses_index_rounds_across_tasks() {
        assert_round_parity(3_000, 1 << 13, 2);
    }

    mod device {
        use super::super::*;
        use super::{scalar, setup_source};
        use std::sync::Mutex;

        type Fp = Prime128Offset6A23801F;

        /// Schoolbook contractions that record the owner each call names.
        struct FakeDevice {
            serve: bool,
            truncate: bool,
            owners: Mutex<Vec<Option<usize>>>,
        }

        impl FakeDevice {
            fn new(serve: bool, truncate: bool) -> Self {
                Self {
                    serve,
                    truncate,
                    owners: Mutex::new(Vec::new()),
                }
            }

            fn answer(
                &self,
                owner: Option<&Arc<akita_types::AkitaExpandedSetup<Fp>>>,
                mut output: Vec<Fp>,
            ) -> Option<Result<Vec<Fp>, AkitaError>> {
                self.owners
                    .lock()
                    .unwrap()
                    .push(owner.map(|owner| Arc::as_ptr(owner) as usize));
                if self.truncate {
                    output.pop();
                }
                self.serve.then_some(Ok(output))
            }
        }

        impl Stage3SetupDevice for FakeDevice {
            fn contract_coefficients(
                &self,
                input: &Stage3ContractCoeffsInput<'_>,
            ) -> Option<Result<Vec<Fp>, AkitaError>> {
                let output = (0..input.coefficient_len)
                    .map(|column| {
                        (0..input.required_rows)
                            .map(|row| {
                                input.index_weights[row]
                                    * input.setup_coeffs[row * input.coefficient_len + column]
                            })
                            .sum()
                    })
                    .collect();
                self.answer(input.owner, output)
            }

            fn contract_indices(
                &self,
                input: &Stage3ContractIndicesInput<'_>,
            ) -> Option<Result<Vec<Fp>, AkitaError>> {
                let output = (0..input.rows)
                    .map(|row| {
                        (0..input.coefficient_len)
                            .map(|column| {
                                input.coefficient_eq[column]
                                    * input.setup_coeffs[row * input.coefficient_len + column]
                            })
                            .sum()
                    })
                    .collect();
                self.answer(input.owner, output)
            }
        }

        fn weights() -> Vec<Fp> {
            (0..8).map(|i| Fp::from_u64(13 * i + 3)).collect()
        }

        /// Both contractions of an 8 x 8 matrix, five rows required.
        fn contractions(
            device: Option<&dyn Stage3SetupDevice>,
            source: &SetupProductSource<Fp>,
        ) -> Option<(Vec<Fp>, Vec<Fp>)> {
            let coefficients = try_device_contract_coefficients(device, source, 8, 5, &weights());
            let indices = try_device_contract_indices(device, source, 8, 8, &weights());
            match (coefficients, indices) {
                (Some(coefficients), Some(indices)) => {
                    Some((coefficients.unwrap(), indices.unwrap()))
                }
                (None, None) => None,
                _ => panic!("the device served one contraction"),
            }
        }

        #[test]
        fn stage3_device_contractions_match_cpu_and_decline() {
            let setup = crate::AkitaProverSetup::<Fp>::generate_with_capacity(
                2,
                1,
                akita_params::SetupMatrixCapacity {
                    num_field_elements: 64,
                },
            )
            .unwrap();
            let expanded = SetupProductSource::Expanded(Arc::clone(&setup.expanded));
            let matrix = expanded.coefficients();
            let weights = weights();
            let expected = (
                contract_setup_coefficients(matrix, 8, 5, |index| weights[index]),
                contract_setup_indices(matrix, 8, 8, &weights),
            );

            let device = FakeDevice::new(true, false);
            assert_eq!(
                contractions(Some(&device), &expanded),
                Some(expected.clone())
            );
            let table = SetupProductSource::Table(matrix[..64].to_vec());
            assert_eq!(contractions(Some(&device), &table), Some(expected));
            let owner = Some(Arc::as_ptr(&setup.expanded) as usize);
            assert_eq!(*device.owners.lock().unwrap(), [owner, owner, None, None]);

            assert_eq!(
                contractions(Some(&FakeDevice::new(false, false)), &expanded),
                None
            );
            assert_eq!(contractions(None, &expanded), None);
            let other_field = SetupProductSource::Table(setup_source(8, 8));
            assert!(try_device_contract_indices(
                Some(&device),
                &other_field,
                8,
                8,
                &[scalar(1); 8]
            )
            .is_none());
            assert!(matches!(
                try_device_contract_indices(
                    Some(&FakeDevice::new(true, true)),
                    &expanded,
                    8,
                    8,
                    &weights
                ),
                Some(Err(AkitaError::Internal(message)))
                    if message == "Stage 3 device returned a contraction of the wrong length"
            ));
        }
    }
}
