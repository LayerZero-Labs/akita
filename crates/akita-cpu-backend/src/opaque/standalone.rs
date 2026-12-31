/// Standalone CPU scenarios used by integration tests and benchmarks.
pub use super::recursive::opening::{
    ExtensionOpeningReductionGroup, ExtensionOpeningReductionProver, ExtensionOpeningReductionTerm,
};
pub use super::recursive::{DigitRangeProver, LowBasisRangeCheckProver};
use crate::opaque::RootOpeningSource;
use crate::sources::witness_coeffs::WitnessCoeffs;
use akita_serialization::AkitaSerialize;
use jolt_field::{CanonicalEncoding, ExtField, Field, MulBaseUnreduced, Unreduced};

/// Opaque recursive-witness input for standalone benchmarks.
pub struct RecursiveWitnessBenchmark {
    witness: super::recursive::RecursiveWitnessFlat,
}

/// Construct a packed recursive witness for a named standalone benchmark.
pub fn recursive_witness_from_i8_digits(digits: Vec<i8>) -> RecursiveWitnessBenchmark {
    RecursiveWitnessBenchmark {
        witness: super::recursive::RecursiveWitnessFlat::from_i8_digits(digits),
    }
}

/// Construct a recursive witness in its canonical store, 16-bit when a cell
/// leaves the packed range, for a named standalone benchmark.
pub fn recursive_witness_from_i16_coeffs(cells: Vec<i16>) -> RecursiveWitnessBenchmark {
    RecursiveWitnessBenchmark {
        witness: super::recursive::RecursiveWitnessFlat::from_i16_coeffs(cells),
    }
}

/// Run the canonical CPU decompose-fold path over an opaque recursive witness.
pub fn decompose_recursive_witness<F, const D: usize>(
    witness: &RecursiveWitnessBenchmark,
    challenges: &[akita_challenges::SparseChallenge],
    num_positions_per_block: usize,
    num_digits: usize,
    log_basis: u32,
) -> Result<(), akita_error::AkitaError>
where
    F: Field + CanonicalEncoding,
{
    let view = witness.witness.view::<F, D>()?;
    let output = view.decompose_fold(challenges, num_positions_per_block, num_digits, log_basis)?;
    std::hint::black_box(output);
    Ok(())
}

/// Run the Stage 2 first bind over an opaque recursive witness at `r`.
pub fn recursive_witness_first_bind<E: Field + Unreduced>(
    witness: &RecursiveWitnessBenchmark,
    r: E,
) {
    std::hint::black_box(witness.witness.coeffs().first_bind(r));
}

/// A CPU backend over a generated setup, for the recursive witness commitment
/// benchmark.
pub struct RecursiveWitnessCommitBenchmark<F: Field + CanonicalEncoding> {
    backend: super::CpuBackend<F, F>,
}

impl<F: Field + CanonicalEncoding + AkitaSerialize> RecursiveWitnessCommitBenchmark<F> {
    /// Generate a setup whose public matrix holds `num_field_elements` field
    /// elements.
    pub fn new(num_field_elements: usize) -> Result<Self, akita_error::AkitaError> {
        let setup = crate::AkitaProverSetup::<F>::generate_with_capacity(
            1,
            1,
            akita_params::SetupMatrixCapacity { num_field_elements },
        )?;
        Ok(Self {
            backend: super::CpuBackend::new(setup.expanded)?,
        })
    }

    /// Commit the inner rows of `witness`, zero-padded to whole blocks of
    /// `num_positions_per_block` rings, under one inner digit of
    /// `log_basis_inner` and `n_a` rows, through the store dispatch the
    /// recursive commitment runs.
    pub fn commit<const D: usize>(
        &self,
        witness: &RecursiveWitnessBenchmark,
        n_a: usize,
        num_positions_per_block: usize,
        log_basis_inner: u32,
    ) -> Result<(), akita_error::AkitaError> {
        let coeffs = witness.witness.coeffs();
        let block_len = num_positions_per_block * D;
        let num_live_blocks = coeffs.len().div_ceil(block_len);
        let rows = coeffs.dispatch(crate::arithmetic::RecursiveWitnessCommitRows::<F, F, D> {
            backend: &self.backend,
            prepared: self.backend.prepared()?,
            physical_len: num_live_blocks * block_len,
            plan: super::CommitInnerPlan {
                ring_dimension: D,
                num_live_blocks,
                n_a,
                num_positions_per_block,
                num_digits_inner: 1,
                log_basis_inner,
                inner_modulus: akita_params::InnerCommitModulus::Field,
            },
        })?;
        std::hint::black_box(rows);
        Ok(())
    }
}

/// Execute and retain the result of the recursive coefficient-packing benchmark.
pub fn recursive_witness_coefficient_packing_partials<F, E, const D: usize>(
    witness: &RecursiveWitnessBenchmark,
    tables: &akita_types::SubringCoefficientPackingTables<E>,
) -> Result<(), akita_error::AkitaError>
where
    F: Field + CanonicalEncoding,
    E: ExtField<F> + MulBaseUnreduced<F> + akita_types::FpExtEncoding<F>,
{
    let weights = crate::arithmetic::coefficient_packing::FusedPackingWeights::new(tables)?;
    std::hint::black_box(
        super::recursive::suffix_witness_coefficient_packing_partials::<F, E, D>(
            &witness.witness,
            &weights,
        )?,
    );
    Ok(())
}

/// Pack an opaque recursive witness into the canonical tensor extension
/// ring-subfield layout.
pub fn recursive_witness_tensor_pack<F, E, const D: usize>(
    witness: &RecursiveWitnessBenchmark,
) -> Result<(), akita_error::AkitaError>
where
    F: Field,
    E: ExtField<F>,
{
    std::hint::black_box(crate::arithmetic::tensor_pack_recursive_witness::<F, E, D>(
        &witness.witness,
    )?);
    Ok(())
}
/// Execute the dense coefficient-packing benchmark using canonical arithmetic.
pub fn dense_coefficient_packing<F, E, const D: usize>(
    poly: &crate::DensePoly<F>,
    tables: &akita_types::SubringCoefficientPackingTables<E>,
) -> Result<(), akita_error::AkitaError>
where
    F: Field + CanonicalEncoding,
    E: ExtField<F> + MulBaseUnreduced<F> + akita_types::FpExtEncoding<F>,
{
    let refs = [poly];
    let batch = <crate::DensePoly<F> as RootOpeningSource<F, D>>::opening_batch(&refs)?;
    let weights = crate::arithmetic::coefficient_packing::FusedPackingWeights::new(tables)?;
    std::hint::black_box(crate::sources::dense::dense_coefficient_packing_partials(
        batch, &weights,
    )?);
    Ok(())
}
/// Execute the sparse coefficient-packing benchmark including adaptive weight preparation.
pub fn onehot_coefficient_packing<F, E, const D: usize>(
    poly: &crate::OneHotPoly<F, u8>,
    tables: &akita_types::SubringCoefficientPackingTables<E>,
) -> Result<(), akita_error::AkitaError>
where
    F: Field + CanonicalEncoding,
    E: ExtField<F> + akita_types::FpExtEncoding<F>,
{
    let refs = [poly];
    let batch = <crate::OneHotPoly<F, u8> as RootOpeningSource<F, D>>::opening_batch(&refs)?;
    std::hint::black_box(crate::sources::onehot::onehot_coefficient_packing_batch(
        batch,
        crate::opaque::SubringCoefficientPackingPlan { tables },
    )?);
    Ok(())
}

/// Drive a complete ordinary Stage 1 digit-range session over compact digits.
///
/// Round, batching and merge challenges come from a fixed `seed` instead of a
/// transcript. The result lists every round polynomial's coefficients, then
/// each public transition's claims, in session order, so two runs can be
/// compared value for value.
pub fn digit_range_session<E>(
    digits: Vec<i8>,
    basis: usize,
    num_vars: usize,
    ring_variable_count: usize,
    seed: u64,
) -> Result<Vec<E>, akita_error::AkitaError>
where
    E: Field + jolt_field::Ring + jolt_field::Fold + jolt_field::Unreduced + 'static,
{
    use super::{Stage1PublicTransition, Stage1RoundPolynomial, Stage1Step, Stage1Transition};
    let mut state = seed;
    let mut challenge = move || {
        // SplitMix64.
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        E::from_u64(z ^ (z >> 31))
    };
    let domain = akita_params::FlatBooleanDomain::new(digits.len(), num_vars)?;
    let column_variable_count = num_vars.checked_sub(ring_variable_count).ok_or_else(|| {
        akita_error::AkitaError::InvalidInput("ring variables exceed the domain".into())
    })?;
    let point = (0..num_vars).map(|_| challenge()).collect::<Vec<_>>();
    let equality = akita_types::DigitRangeEqualityPoint::from_column_then_ring_challenges(
        &point,
        column_variable_count,
        ring_variable_count,
    )?;
    let plan = akita_params::DigitRangePlan::new(basis)?;
    let prover = DigitRangeProver::from_witness_coeffs(
        &WitnessCoeffs::Packed(
            crate::sources::packed_digits::PackedSignedDigits::from_i8_digits_auto(digits),
        ),
        plan,
        domain,
        equality,
    )?;
    let mut session = super::sumcheck::digit_range::DigitRangeSession::new(prover, None)?;
    let mut output = Vec::new();
    let mut claim = E::zero();
    for product in 0..plan.product_stage_arities().len() {
        for round in 0..num_vars {
            let polynomial =
                session.round_polynomial(Stage1Step::Product(product), round, claim)?;
            let Stage1RoundPolynomial::EqFactored(polynomial) = polynomial else {
                return Err(akita_error::AkitaError::Internal(
                    "product rounds are equality-factored".into(),
                ));
            };
            output.extend_from_slice(polynomial.coefficients());
            let r = challenge();
            session.bind_challenge(Stage1Step::Product(product), round, r)?;
            claim = session.current_claim();
        }
        if let Stage1PublicTransition::ProductChildClaims(claims) =
            session.public_transition(Stage1Step::Product(product))?
        {
            output.extend(claims);
        }
        session.bind_batch_challenge(Stage1Transition::ProductBatch(product), challenge())?;
        claim = session.current_claim();
    }
    for round in 0..num_vars {
        if let Stage1RoundPolynomial::EqFactored(polynomial) =
            session.round_polynomial(Stage1Step::RangeLeaf, round, claim)?
        {
            output.extend_from_slice(polynomial.coefficients());
        }
        session.bind_challenge(Stage1Step::RangeLeaf, round, challenge())?;
        claim = session.current_claim();
    }
    if let Stage1PublicTransition::Final {
        range_image_evaluation,
        ..
    } = session.public_transition(Stage1Step::RangeLeaf)?
    {
        output.push(range_image_evaluation);
    }
    output.push(session.finish()?.final_claim());
    Ok(output)
}
