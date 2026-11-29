//! A bounded adapter to the shared coefficient-addressing engine. Only the
//! first segment changes radix; no q24 descriptor/seed or new wire identity is
//! used to describe the selected source. Full D remains its context authority.

use super::{binary_scalar_geometry, BinaryIndexMap, SelectedSetupMaterial};
use crate::root_repacking::{RootCoefficientRepacking, RootRepackingSegment};
use akita_error::{checked, AkitaError};
use akita_params::{layout::selected_response::*, RelationPolynomial, RelationRowGeometry};

/// Selected A rows, columns and coefficients per entry.
const A_RANK: usize = 6;
const A_WIDTH: usize = 4096;
const A_DEGREE: usize = 648;
/// Largest centered q28 coefficient magnitude, `(q - 1) / 2`.
const A_BOUND: u128 = 134_216_676;
const _: () = assert!(
    A_BOUND == akita_algebra::ring::trinomial::q28::CENTERED_BOUND as u128
        && akita_algebra::ring::trinomial::q28::DEGREE == A_DEGREE
);

/// The prover's selected A operand, or none for online replay.
///
/// Both prover forms compile the same DirectA weights and keep the B/D
/// authentication families; only online replay replaces those families by
/// their claims and leaves A/B/D to the authenticated typed-prefix opening.
enum SelectedAInput<'a, E> {
    Online,
    /// The materialized centered matrix, `matrix[row][column]`.
    Materialized(super::BinaryAOperand<'a, E>),
    /// Canonical q28 residues in row/column/coefficient order, centered and
    /// adjoined in bounded column blocks.
    Reduced {
        coefficients: &'a [u32],
        canonical: fn(&E) -> Option<u128>,
    },
}

impl<E> SelectedAInput<'_, E> {
    fn is_prover(&self) -> bool {
        !matches!(self, Self::Online)
    }
}

#[derive(Clone)]
pub struct SelectedRootLayout {
    material: SelectedSetupMaterial,
    index: BinaryIndexMap,
    repacking: RootCoefficientRepacking,
}
impl SelectedRootLayout {
    /// Require the successful common registration even for shape-only use.
    pub fn new(material: SelectedSetupMaterial) -> Result<Self, AkitaError> {
        let ring = RelationRowGeometry::for_polynomial(
            RelationPolynomial::minus_trinomial(648)?,
            1,
            1024,
        )?;
        let scalar = binary_scalar_geometry()?;
        let shapes = [
            (ring, 4096, ROOT_RESPONSE_DIGITS),
            (ring, 1536, ROOT_IMAGE_DIGITS),
            (scalar, 256, 1),
            (scalar, 1, 9),
            (scalar, 1, 6),
        ];
        let repacking = RootCoefficientRepacking::new(
            shapes
                .into_iter()
                .map(|(geometry, elements, digits)| RootRepackingSegment {
                    geometry,
                    elements,
                    digits,
                })
                .collect(),
            256,
        )?;
        if repacking.domain_len() != ROOT_DOMAIN_CELLS
            || repacking.segment_range(4)?.end != ROOT_PHYSICAL_CELLS
        {
            return Err(AkitaError::InvalidSetup(
                "selected root physical shape".into(),
            ));
        }
        for (segment, cells) in ROOT_SEGMENT_CELLS.into_iter().enumerate() {
            if repacking.segment_range(segment)?.len() != cells {
                return Err(AkitaError::InvalidSetup(
                    "selected root segment shape".into(),
                ));
            }
        }
        Ok(Self {
            material,
            index: BinaryIndexMap::new(128, 1 << 22, 1 << 22, 256)?,
            repacking,
        })
    }
    pub fn material(&self) -> &SelectedSetupMaterial {
        &self.material
    }
    /// Compile the selected thirteen-row batch: seven exact projections, two
    /// terminal identities, two B rows, two D rows. Online replay leaves the
    /// A/B/D setup weights to the mandatory authenticated typed-prefix opening.
    #[allow(clippy::too_many_arguments)]
    pub fn relation<E: jolt_field::Field>(
        &self,
        terminal: &super::SelectedCarrierTerminalClaim,
        challenges: &akita_challenges::Challenges,
        alpha: E,
        batches: &[E; 13],
        projections: &super::BinaryProjectionRows,
        projected_values: &[i128; 7],
        commitment: &[E; 128],
        opening: &[E; 128],
        matrix: Option<super::BinaryAOperand<'_, E>>,
    ) -> Result<crate::native_root_relation::NativeRootWeights<E>, AkitaError> {
        let input = match matrix {
            Some(operand) => SelectedAInput::Materialized(operand),
            None => SelectedAInput::Online,
        };
        self.assemble_relation(
            terminal,
            challenges,
            alpha,
            batches,
            projections,
            projected_values,
            commitment,
            opening,
            input,
        )
    }
    /// The prover relation of [`Self::relation`] over the source's reduced q28
    /// A: `a_coefficients` holds the `6 * 4096` canonical entries of 648
    /// residues in row/column/coefficient order. It is checked for exact
    /// extent and canonical residues, then centered and adjoined 1024 columns
    /// at a time instead of materializing the centered matrix. The thirteen
    /// batching rows, seven projection targets, image, terminal and B/D
    /// authentication families are those of the materialized prover input,
    /// so the compiled weights and claim are identical.
    #[allow(clippy::too_many_arguments)]
    pub fn relation_reduced_q28<E: jolt_field::Field>(
        &self,
        terminal: &super::SelectedCarrierTerminalClaim,
        challenges: &akita_challenges::Challenges,
        alpha: E,
        batches: &[E; 13],
        projections: &super::BinaryProjectionRows,
        projected_values: &[i128; 7],
        commitment: &[E; 128],
        opening: &[E; 128],
        a_coefficients: &[u32],
        canonical: fn(&E) -> Option<u128>,
    ) -> Result<crate::native_root_relation::NativeRootWeights<E>, AkitaError> {
        self.assemble_relation(
            terminal,
            challenges,
            alpha,
            batches,
            projections,
            projected_values,
            commitment,
            opening,
            SelectedAInput::Reduced {
                coefficients: a_coefficients,
                canonical,
            },
        )
    }
    /// Shared assembly of the thirteen-row relation. The B/D families are
    /// kept for every prover input and replaced by their claims online.
    #[allow(clippy::too_many_arguments)]
    fn assemble_relation<E: jolt_field::Field>(
        &self,
        terminal: &super::SelectedCarrierTerminalClaim,
        challenges: &akita_challenges::Challenges,
        alpha: E,
        batches: &[E; 13],
        projections: &super::BinaryProjectionRows,
        projected_values: &[i128; 7],
        commitment: &[E; 128],
        opening: &[E; 128],
        input: SelectedAInput<'_, E>,
    ) -> Result<crate::native_root_relation::NativeRootWeights<E>, AkitaError> {
        use crate::native_root_relation::NativeRootWeights;
        use akita_params::selected_magnetar::MatrixPosition;
        let prover = input.is_prover();
        if projected_values
            .iter()
            .any(|v| v.unsigned_abs() > ROOT_PROJECTION_BOUND)
        {
            return Err(AkitaError::InvalidProof);
        }
        let rho = projections.batch(
            batches[..7]
                .try_into()
                .map_err(|_| AkitaError::InvalidProof)?,
        )?;
        let projection_claim = batches[..7]
            .iter()
            .zip(projected_values)
            .fold(E::zero(), |sum, (&weight, &value)| {
                sum + weight * E::from_i128(value)
            });
        let a = self.a_weights(input, challenges, &rho)?;
        let t = self.terminal_weights(terminal, challenges, alpha, [batches[7], batches[8]])?;
        let copy = terminal.host_claim().copy();
        let b = super::authentication::selected_digit_authentication_weights(
            self,
            copy,
            MatrixPosition::RootB,
            commitment,
            alpha,
            &batches[9..11],
        )?;
        let d = super::authentication::selected_digit_authentication_weights(
            self,
            copy,
            MatrixPosition::RootD,
            opening,
            alpha,
            &batches[11..13],
        )?;
        let (b, d) = if prover {
            (b, d)
        } else {
            (
                NativeRootWeights::new(ROOT_DOMAIN_CELLS, Vec::new(), b.claim())?,
                NativeRootWeights::new(ROOT_DOMAIN_CELLS, Vec::new(), d.claim())?,
            )
        };
        NativeRootWeights::merge(ROOT_DOMAIN_CELLS, [a, t, b, d], projection_claim)
    }
    pub fn index(&self) -> &BinaryIndexMap {
        &self.index
    }
    pub fn repacking(&self) -> &RootCoefficientRepacking {
        &self.repacking
    }
    /// Compact element/digit/coefficient inputs are mapped by the existing
    /// canonical address engine. Every virtual coefficient/tail remains zero.
    pub fn repack(&self, natural: [&[i8]; 5]) -> Result<Vec<i8>, AkitaError> {
        let mut output = Vec::new();
        output
            .try_reserve_exact(ROOT_DOMAIN_CELLS)
            .map_err(|_| AkitaError::InvalidProof)?;
        output.resize(ROOT_DOMAIN_CELLS, 0);
        for (segment, (shape, digits)) in self.repacking.segments().iter().zip(natural).enumerate()
        {
            let degree = shape.geometry.polynomial_modulus_dimension();
            let expected = checked::product([shape.elements, shape.digits, degree])
                .ok_or(AkitaError::InvalidProof)?;
            let (low, high) = if segment == 0 { (-8, 7) } else { (-4, 3) };
            if digits.len() != expected || digits.iter().any(|d| !(low..=high).contains(d)) {
                return Err(AkitaError::InvalidInput(
                    "selected root natural digit shape/range".into(),
                ));
            }
            for (lane, values) in digits.chunks_exact(degree).enumerate() {
                for (coefficient, &value) in values.iter().enumerate() {
                    let address = self.repacking.coefficient_address(
                        segment,
                        lane / shape.digits,
                        lane % shape.digits,
                        coefficient,
                    )?;
                    *output.get_mut(address).ok_or(AkitaError::InvalidProof)? = value;
                }
            }
        }
        Ok(output)
    }
    /// Compile the same structured A/image weight families used by the legacy
    /// root, with actual q28 centered material and radix16 response lanes.
    pub fn a_relation_weights<E: jolt_field::Field>(
        &self,
        matrix: Option<super::BinaryAOperand<'_, E>>,
        challenges: &akita_challenges::Challenges,
        rho: &[[E; 648]],
    ) -> Result<crate::native_root_relation::NativeRootWeights<E>, AkitaError> {
        let input = match matrix {
            Some(operand) => SelectedAInput::Materialized(operand),
            None => SelectedAInput::Online,
        };
        self.a_weights(input, challenges, rho)
    }
    /// Exact extent and canonical-residue check of a reduced q28 A buffer.
    fn validate_reduced_a(coefficients: &[u32]) -> Result<(), AkitaError> {
        use akita_algebra::ring::trinomial::q28::MODULUS;
        let expected =
            checked::product([A_RANK, A_WIDTH, A_DEGREE]).ok_or(AkitaError::InvalidProof)?;
        if coefficients.len() != expected || coefficients.iter().any(|&c| c >= MODULUS) {
            return Err(AkitaError::InvalidInput(
                "selected reduced A extent or residue".into(),
            ));
        }
        Ok(())
    }
    /// DirectA (prover only), then image weights, in the canonical family order.
    fn a_weights<E: jolt_field::Field>(
        &self,
        input: SelectedAInput<'_, E>,
        challenges: &akita_challenges::Challenges,
        rho: &[[E; 648]],
    ) -> Result<crate::native_root_relation::NativeRootWeights<E>, AkitaError> {
        use super::root_plan::projection_weights::{DirectAWeights, ImageWeights};
        use crate::native_root_relation::{NativeRootWeights, RootWeightFamily};
        let scalars = super::PreparedBinaryScalarChallenges::from_challenges(challenges, 1, 256)?;
        if rho.len() != A_RANK {
            return Err(AkitaError::InvalidInput(
                "selected A functional rank".into(),
            ));
        }
        let mut families = Vec::new();
        match input {
            SelectedAInput::Online => {}
            SelectedAInput::Materialized(operand) => {
                let bound = A_BOUND as i128;
                if operand.matrix.len() != A_RANK
                    || operand.matrix.iter().any(|r| r.len() != A_WIDTH)
                    || operand
                        .matrix
                        .iter()
                        .flatten()
                        .flatten()
                        .any(|c| !(-bound..=bound).contains(c))
                {
                    return Err(AkitaError::InvalidInput(
                        "selected centered A geometry".into(),
                    ));
                }
                let _span = tracing::info_span!("selected_direct_a_materialized").entered();
                families.push(RootWeightFamily::DirectA(DirectAWeights::new(
                    &self.repacking,
                    A_RANK,
                    16,
                    1,
                    operand,
                    rho,
                )?));
            }
            SelectedAInput::Reduced {
                coefficients,
                canonical,
            } => {
                Self::validate_reduced_a(coefficients)?;
                let _span = tracing::info_span!("selected_direct_a_reduced").entered();
                families.push(RootWeightFamily::DirectA(DirectAWeights::from_reduced_q28(
                    &self.repacking,
                    A_RANK,
                    A_WIDTH,
                    16,
                    A_BOUND,
                    coefficients,
                    canonical,
                    rho,
                )?));
            }
        }
        families.push(RootWeightFamily::Image(ImageWeights::new(
            &self.repacking,
            6,
            1,
            1,
            256,
            rho,
            &scalars,
        )?));
        NativeRootWeights::structured(ROOT_DOMAIN_CELLS, Vec::new(), families, E::zero())
    }
    /// Factored A contribution for the actual selected Stage3 statement.
    pub fn a_product<E: jolt_field::Field>(
        &self,
        rho: &[[E; 648]],
        point: &[E],
    ) -> Result<super::BinaryAProduct<E>, AkitaError> {
        super::BinaryAProduct::from_geometry(
            &self.repacking,
            &self.index,
            6,
            1,
            16,
            akita_params::binary_setup::BinaryFieldProfile::P128.modulus(),
            rho,
            point,
            TYPED_PREFIX_DOMAIN_CELLS,
        )
    }
    /// Reuse the existing typed A/piece placement with the selected image10/U
    /// layout. No legacy setup reader or descriptor is consulted.
    pub fn typed_prefix(&self) -> Result<super::BinaryTypedPrefix, AkitaError> {
        let typed = super::BinaryTypedPrefix::from_geometry(
            &self.index,
            6,
            [2, 2],
            &self.repacking,
            vec![2],
        )?;
        if typed.natural_len != TYPED_PREFIX_NATURAL_CELLS
            || typed.domain_len != TYPED_PREFIX_DOMAIN_CELLS
        {
            return Err(AkitaError::InvalidSetup(
                "selected typed prefix geometry".into(),
            ));
        }
        Ok(typed)
    }
    /// Checked integer scalar lifts of the replayed full-ball root tuple.
    pub fn scalar_challenges(
        &self,
        challenges: &akita_challenges::Challenges,
    ) -> Result<Vec<[i128; 162]>, AkitaError> {
        super::evaluation_weights::scalar_challenges(challenges, 1, 256)
    }
    /// Shared parity/value rows, including the complete Carrier endpoint even
    /// when its earlier transparent multiplier happened to be zero.
    pub fn terminal_weights<E: jolt_field::Field>(
        &self,
        terminal: &super::SelectedCarrierTerminalClaim,
        challenges: &akita_challenges::Challenges,
        alpha: E,
        batches: [E; 2],
    ) -> Result<crate::native_root_relation::NativeRootWeights<E>, AkitaError> {
        if !self
            .material
            .same_material(terminal.host_claim().material())
        {
            return Err(AkitaError::InvalidInput(
                "selected terminal setup owner".into(),
            ));
        }
        let bounds = super::BinaryEvaluationBounds::selected_q28(u128::MAX - 274)?;
        let (rows, columns) = terminal.equality_weights()?;
        super::evaluation_weights::terminal_weights(
            &self.repacking,
            super::BinaryEvaluationSegments {
                response: 0,
                partials: 2,
                parity_carry: 3,
                value_carry: 4,
            },
            1,
            0,
            256,
            rows,
            columns,
            super::PreparedBinaryScalarChallenges::from_challenges(challenges, 1, 256)?,
            terminal.value(),
            alpha,
            batches,
            bounds.parity_carry_digits,
            bounds.value_carry_digits,
        )
    }
    /// Check the separately derived typed source domain and its structural
    /// zero tail. This is not coefficient provenance; selected_coefficients is
    /// the sole constructor used before selected handle issuance.
    pub fn validate_setup_source_padding(
        &self,
        source: &[jolt_field::Prime128Offset275],
    ) -> Result<(), AkitaError> {
        use jolt_field::{Prime128Offset275 as P, Ring};
        if source.len() != TYPED_PREFIX_DOMAIN_CELLS
            || source
                .get(TYPED_PREFIX_NATURAL_CELLS..)
                .ok_or(AkitaError::InvalidProof)?
                .iter()
                .any(|x| *x != P::from_u64(0))
        {
            return Err(AkitaError::InvalidSetup(
                "selected typed source extent/nonzero virtual tail".into(),
            ));
        }
        Ok(())
    }
    /// Full balanced radix16 decomposition, with no clipping or nonce retry.
    pub fn response_digits(response: &[[i128; 648]]) -> Result<Vec<i8>, AkitaError> {
        if response.len() != 4096 {
            return Err(AkitaError::InvalidInput(
                "selected response row count".into(),
            ));
        }
        let len =
            checked::product([4096, ROOT_RESPONSE_DIGITS, 648]).ok_or(AkitaError::InvalidProof)?;
        let mut out = Vec::new();
        out.try_reserve_exact(len)
            .map_err(|_| AkitaError::InvalidProof)?;
        out.resize(len, 0);
        for (element, lanes) in response
            .iter()
            .zip(out.chunks_exact_mut(ROOT_RESPONSE_DIGITS * 648))
        {
            for (coefficient, &value) in element.iter().enumerate() {
                if !(i128::from(ROOT_RESPONSE_INTERVAL.0)..=i128::from(ROOT_RESPONSE_INTERVAL.1))
                    .contains(&value)
                {
                    return Err(AkitaError::InvalidInput(
                        "selected response outside radix16 interval".into(),
                    ));
                }
                let mut remaining = value;
                for lane in lanes.chunks_exact_mut(648) {
                    let residue = remaining.rem_euclid(16);
                    let digit = if residue >= 8 { residue - 16 } else { residue };
                    *lane.get_mut(coefficient).ok_or(AkitaError::InvalidProof)? = digit as i8;
                    remaining = (remaining - digit) / 16;
                }
                if remaining != 0 {
                    return Err(AkitaError::InvalidProof);
                }
            }
        }
        Ok(out)
    }
}

/// Reduced-A relation entry: prover-family invariants, buffer validation and,
/// with the full registration, equality with the materialized prover input.
#[cfg(test)]
mod reduced_a_tests {
    use super::*;
    use crate::binary_source::{
        BinaryAOperand, BinaryProjectionRows, CarrierClaimMetadata, SelectedCarrierClaim,
    };
    use akita_algebra::ring::trinomial::q28::MODULUS as Q28;
    use jolt_field::{Prime128Offset275 as P, Ring};

    fn canonical(x: &P) -> Option<u128> {
        jolt_field::CanonicalEncoding::to_u128_checked(x)
    }

    #[test]
    fn every_prover_input_keeps_the_authentication_families() {
        let matrix: Vec<Vec<[i128; 648]>> = Vec::new();
        assert!(!SelectedAInput::<P>::Online.is_prover());
        assert!(
            SelectedAInput::Materialized(BinaryAOperand::<P>::with_bound::<P>(&matrix, A_BOUND))
                .is_prover()
        );
        let reduced: SelectedAInput<'_, P> = SelectedAInput::Reduced {
            coefficients: &[],
            canonical,
        };
        assert!(reduced.is_prover());
    }

    #[test]
    fn reduced_a_buffers_need_the_exact_extent_and_canonical_residues() {
        let expected = A_RANK * A_WIDTH * A_DEGREE;
        let mut values = vec![Q28 - 1; expected];
        SelectedRootLayout::validate_reduced_a(&values).unwrap();
        for len in [0, A_DEGREE, expected - A_DEGREE, expected - 1] {
            assert!(
                SelectedRootLayout::validate_reduced_a(&values[..len]).is_err(),
                "length {len}"
            );
        }
        values.push(0);
        assert!(SelectedRootLayout::validate_reduced_a(&values).is_err());
        values.pop();
        for position in [0, expected / 2, expected - 1] {
            for unreduced in [Q28, u32::MAX] {
                values[position] = unreduced;
                assert!(
                    SelectedRootLayout::validate_reduced_a(&values).is_err(),
                    "position {position} value {unreduced}"
                );
            }
            values[position] = Q28 - 1;
        }
    }

    #[test]
    #[ignore = "full selected registration, two full-geometry A compilations and B/D evaluations; run explicitly with --ignored under the host lock"]
    fn actual_geometry_streamed_and_materialized_relations_agree() {
        use super::super::root_plan::projection_weights::DirectAWeights;
        use crate::native_root_relation::NativeRootWeights;
        use akita_algebra::binary::{BinaryField128, BinaryField162};
        use akita_challenges::{Challenges, SparseChallenge};
        use akita_params::selected_magnetar::{
            SelectedCopy, SelectedSetupContext, NORMATIVE_DESCRIPTOR_BYTES, SELECTED_SETUP_SUITE,
        };
        use rand::{rngs::StdRng, Rng, SeedableRng};
        use std::time::Instant;
        let material = SelectedSetupMaterial::new(
            SelectedSetupContext::new(SELECTED_SETUP_SUITE, NORMATIVE_DESCRIPTOR_BYTES, [0; 32])
                .unwrap()
                .register()
                .unwrap(),
        );
        let layout = SelectedRootLayout::new(material.clone()).unwrap();
        let mut rng = StdRng::seed_from_u64(0x7690_0028);
        // Synthetic canonical residues with every centering boundary at the
        // block seams 127/128/129 and the last column 4095 of every row.
        let boundary = [0, Q28 / 2, Q28 / 2 + 1, Q28 - 1];
        let mut values: Vec<u32> = (0..A_RANK * A_WIDTH * A_DEGREE)
            .map(|_| rng.gen_range(0..Q28))
            .collect();
        for row in 0..A_RANK {
            for (k, column) in [0, 127, 128, 129, A_WIDTH - 1].into_iter().enumerate() {
                for t in 0..4 {
                    values[(row * A_WIDTH + column) * A_DEGREE + t] = boundary[(k + t + row) % 4];
                }
            }
        }
        let started = Instant::now();
        let matrix: Vec<Vec<[i128; 648]>> = values
            .chunks_exact(A_WIDTH * A_DEGREE)
            .map(|row| {
                row.chunks_exact(A_DEGREE)
                    .map(|entry| {
                        std::array::from_fn(|t| {
                            let value = i128::from(entry[t]);
                            if value > i128::from(Q28 / 2) {
                                value - i128::from(Q28)
                            } else {
                                value
                            }
                        })
                    })
                    .collect()
            })
            .collect();
        let centering_ns = started.elapsed().as_nanos();
        let operand = || BinaryAOperand::<P>::with_bound::<P>(&matrix, A_BOUND);
        let challenges = Challenges::from_sparse(
            (0..256)
                .map(|column| SparseChallenge {
                    positions: vec![0, 81, 161].into(),
                    coeffs: vec![1, -1, if column % 2 == 0 { 1 } else { -1 }].into(),
                })
                .collect(),
            256,
            1,
        )
        .unwrap();
        let rho: Vec<[P; 648]> = (0..A_RANK)
            .map(|_| std::array::from_fn(|_| P::from_u128(rng.gen())))
            .collect();

        let started = Instant::now();
        let materialized =
            DirectAWeights::new(&layout.repacking, A_RANK, 16, 1, operand(), &rho).unwrap();
        let materialized_ns = started.elapsed().as_nanos();
        let started = Instant::now();
        let streamed = DirectAWeights::from_reduced_q28(
            &layout.repacking,
            A_RANK,
            A_WIDTH,
            16,
            A_BOUND,
            &values,
            canonical,
            &rho,
        )
        .unwrap();
        let streamed_ns = started.elapsed().as_nanos();
        assert!(streamed.columns() == materialized.columns());
        drop((materialized, streamed));

        let point: Vec<P> = (0..25).map(|_| P::from_u128(rng.gen())).collect();
        let a_materialized = layout
            .a_relation_weights(Some(operand()), &challenges, &rho)
            .unwrap();
        let reduced = || SelectedAInput::Reduced {
            coefficients: &values,
            canonical,
        };
        let a_streamed = layout.a_weights(reduced(), &challenges, &rho).unwrap();
        assert_eq!(a_streamed.claim(), a_materialized.claim());
        assert_eq!(
            a_streamed.evaluate(&point).unwrap(),
            a_materialized.evaluate(&point).unwrap()
        );
        drop(a_materialized);

        let claim = SelectedCarrierClaim::new(
            material.clone(),
            SelectedCopy::Protected,
            CarrierClaimMetadata {
                claim_id: 52,
                consumer: 1,
                consumption_role: 493,
                length: 1 << 29,
                polynomial: [0x1d; 32],
            },
            &[BinaryField128::ZERO; 29],
            BinaryField128::ZERO,
        )
        .unwrap();
        let terminal = claim
            .terminal(
                &[BinaryField162::ZERO; 7],
                &[BinaryField162::ZERO; 22],
                BinaryField162::ZERO,
                BinaryField162::ZERO,
            )
            .unwrap();
        let pool: Vec<u32> = (0..7 * 6 * 648).map(|i| (i * 17 + 11) as u32).collect();
        let projections = BinaryProjectionRows::selected_q28(&pool).unwrap();
        let y = [0i128, 1, -1, 2, -2, 3, -3];
        let batches: [P; 13] = std::array::from_fn(|i| P::from_u64(i as u64 + 19));
        let commitment: [P; 128] = std::array::from_fn(|i| P::from_u64(3 * i as u64 + 1));
        let opening: [P; 128] = std::array::from_fn(|i| P::from_u64(5 * i as u64 + 2));
        let alpha = P::from_u64(11);
        let started = Instant::now();
        let full_materialized = layout
            .relation(
                &terminal,
                &challenges,
                alpha,
                &batches,
                &projections,
                &y,
                &commitment,
                &opening,
                Some(operand()),
            )
            .unwrap();
        let full_materialized_ns = started.elapsed().as_nanos();
        let started = Instant::now();
        let full_streamed = layout
            .relation_reduced_q28(
                &terminal,
                &challenges,
                alpha,
                &batches,
                &projections,
                &y,
                &commitment,
                &opening,
                &values,
                canonical,
            )
            .unwrap();
        let full_streamed_ns = started.elapsed().as_nanos();
        let online = layout
            .relation(
                &terminal,
                &challenges,
                alpha,
                &batches,
                &projections,
                &y,
                &commitment,
                &opening,
                None,
            )
            .unwrap();
        assert_eq!(full_streamed.claim(), full_materialized.claim());
        assert_eq!(online.claim(), full_materialized.claim());
        assert_eq!(full_streamed.terms().len(), full_materialized.terms().len());
        let evaluation = full_materialized.evaluate(&point).unwrap();
        assert_eq!(full_streamed.evaluate(&point).unwrap(), evaluation);
        // Without the B/D families the evaluation changes, so the streamed
        // prover relation (equal to the materialized one) retains them.
        let terminal_weights = layout
            .terminal_weights(&terminal, &challenges, alpha, [batches[7], batches[8]])
            .unwrap();
        let without_bd = NativeRootWeights::merge(
            ROOT_DOMAIN_CELLS,
            [a_streamed, terminal_weights],
            P::from_u64(0),
        )
        .unwrap();
        assert_ne!(without_bd.evaluate(&point).unwrap(), evaluation);
        // Observations only: no timing assertion and no full-proof claim.
        let field = core::mem::size_of::<P>();
        println!(
            "selected-direct-a centering-ns:{centering_ns}; materialized-direct-a-ns:{materialized_ns}; streamed-direct-a-ns:{streamed_ns}; materialized-relation-ns:{full_materialized_ns}; streamed-relation-ns:{full_streamed_ns}; materialized-centered-bytes:{}; streamed-centered-scratch-bytes:{}; streamed-block-output-bytes:{}; retained-direct-a-bytes:{}; adjoint-calls:{}",
            A_RANK * A_WIDTH * A_DEGREE * core::mem::size_of::<i128>(),
            A_RANK * super::super::root_plan::projection_weights::REDUCED_A_BLOCK_COLUMNS * A_DEGREE * core::mem::size_of::<i128>(),
            super::super::root_plan::projection_weights::REDUCED_A_BLOCK_COLUMNS * A_DEGREE * field,
            A_WIDTH * A_DEGREE * field,
            A_WIDTH / super::super::root_plan::projection_weights::REDUCED_A_BLOCK_COLUMNS,
        );
    }
}
