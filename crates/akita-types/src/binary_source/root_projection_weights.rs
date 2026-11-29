//! Projected A relation on canonical digit addresses, with an explicit rho.

use akita_algebra::ring::trinomial::adjoint::{PreparedTraceRows, TrinomialAdjoint};
use akita_algebra::ring::trinomial::q28::Q28Polynomial;
use akita_algebra::ring::trinomial::MinusTrinomial;
use akita_error::{checked, AkitaError};
#[cfg(feature = "parallel")]
use jolt_field::solinas::parallel::*;
use jolt_field::{cfg_into_iter, CanonicalEncoding, ExtField, Field};

use crate::binary_source::{
    BinaryRootWitnessPlan, BinaryScalarChallengeSource, PreparedBinaryScalarChallenges,
    ScalarChallengeSupport, BINARY_SOURCE_Q, CANONICAL_IMAGE_WINDOW,
};
use crate::native_root_relation::{
    digit_powers, weigh_units, NativeRootWeights, ProfileBuilder, RootEq, RootWeightFamily,
    SegmentLanes, TranslatedLanes, WEIGH_BATCH,
};
use crate::root_repacking::RootLaneLayout;

/// The prover's A operand for [`binary_direct_a_weights`].
///
/// `matrix[row][column]` holds the centered q setup. The base field is
/// captured at construction: each extension coordinate passes independently
/// through the exact integer adjoint, then the results recombine in its basis.
/// `bound` is the centered magnitude the exact adjoint admits.
#[derive(Clone, Copy)]
pub struct BinaryAOperand<'a, E> {
    pub matrix: &'a [Vec<[i128; 648]>],
    degree: usize,
    bound: u128,
    /// Limb transforms of `matrix`, validated against `bound` when prepared.
    prepared: Option<&'a PreparedTraceRows>,
    #[allow(clippy::type_complexity)]
    adjoint: fn(
        &[[E; 648]],
        &[Vec<[i128; 648]>],
        u128,
        Option<&PreparedTraceRows>,
    ) -> Result<Vec<[E; 648]>, AkitaError>,
}

/// The public q24 A with the limb-domain transforms its DirectA adjoint
/// applies to every functional.
///
/// Both depend only on the centered matrix, so a prover prepares them once
/// per A and reuses them for every proof. Construction checks the canonical
/// image window, so operands built from it skip that per-proof scan.
#[derive(Debug)]
pub struct PreparedBinaryA {
    matrix: std::sync::Arc<Vec<Vec<[i128; 648]>>>,
    rows: PreparedTraceRows,
}

impl PreparedBinaryA {
    pub fn new(matrix: std::sync::Arc<Vec<Vec<[i128; 648]>>>) -> Result<Self, AkitaError> {
        let rows = TrinomialAdjoint::<648, MinusTrinomial>::new()?
            .prepare_integer_rows(&matrix, canonical_a_bound())?;
        Ok(Self { matrix, rows })
    }

    pub fn matrix(&self) -> &std::sync::Arc<Vec<Vec<[i128; 648]>>> {
        &self.matrix
    }

    /// Bytes held by the transforms, beside the shared matrix.
    pub fn transform_bytes(&self) -> usize {
        self.rows.bytes()
    }

    /// The limb transforms of A in the domain of `prime`, row-major, when
    /// the adjoint prepared that domain.
    pub fn transforms(&self, prime: u32) -> Option<&[akita_algebra::TrinomialLimbSlots]> {
        self.rows.transforms(prime)
    }
}

/// Centered magnitude of every canonical q24 setup coefficient.
fn canonical_a_bound() -> u128 {
    u128::from(CANONICAL_IMAGE_WINDOW.1.unsigned_abs())
}

impl<'a, E: Field> BinaryAOperand<'a, E> {
    /// The q24 typed operand, bounded by the canonical image window.
    pub fn new<F: Field + CanonicalEncoding>(matrix: &'a [Vec<[i128; 648]>]) -> Self
    where
        E: ExtField<F>,
    {
        Self::with_bound::<F>(matrix, canonical_a_bound())
    }

    /// The q24 typed operand over a prepared A: the adjoint reuses its
    /// transforms, and its window was checked when it was prepared.
    pub fn prepared<F: Field + CanonicalEncoding>(prepared: &'a PreparedBinaryA) -> Self
    where
        E: ExtField<F>,
    {
        Self {
            prepared: Some(&prepared.rows),
            ..Self::new::<F>(&prepared.matrix)
        }
    }

    /// An operand whose centered entries are admitted up to `bound`.
    pub fn with_bound<F: Field + CanonicalEncoding>(
        matrix: &'a [Vec<[i128; 648]>],
        bound: u128,
    ) -> Self
    where
        E: ExtField<F>,
    {
        Self {
            matrix,
            degree: E::DEGREE,
            bound,
            prepared: None,
            adjoint: coordinate_adjoint::<F, E>,
        }
    }
}

fn coordinate_adjoint<F: Field + CanonicalEncoding, E: ExtField<F>>(
    rho: &[[E; 648]],
    matrix: &[Vec<[i128; 648]>],
    bound: u128,
    prepared: Option<&PreparedTraceRows>,
) -> Result<Vec<[E; 648]>, AkitaError> {
    if E::DEGREE == 1 {
        base_field_adjoint::<F, E>(rho, matrix, bound, prepared)
    } else {
        recombined_coordinate_adjoint::<F, E>(rho, matrix, bound, prepared)
    }
}

/// The canonical integer of a degree-one extension element: that of its only
/// base coordinate.
fn base_canonical<F: Field + CanonicalEncoding, E: ExtField<F>>(value: &E) -> Option<u128> {
    F::to_u128_checked(&value.base_coefficient(0))
}

/// [`recombined_coordinate_adjoint`] for a degree-one `E`, which is its base
/// field: the exact kernel runs on `E` itself and its columns are the result,
/// with no coordinate copies (tens of megabytes at the selected geometry).
fn base_field_adjoint<F: Field + CanonicalEncoding, E: ExtField<F>>(
    rho: &[[E; 648]],
    matrix: &[Vec<[i128; 648]>],
    bound: u128,
    prepared: Option<&PreparedTraceRows>,
) -> Result<Vec<[E; 648]>, AkitaError> {
    if E::DEGREE != 1 {
        return Err(AkitaError::Internal(
            "base-field adjoint needs a degree-one extension".into(),
        ));
    }
    let adjoint = TrinomialAdjoint::<648, MinusTrinomial>::new()?;
    match prepared {
        Some(rows) => adjoint.apply_prepared_rows(rho, rows, base_canonical::<F, E>),
        None => adjoint.apply_integer_rows(rho, matrix, bound, base_canonical::<F, E>),
    }
}

/// Each extension coordinate of `rho` through the exact integer adjoint over
/// the base field, recombined in the extension basis.
fn recombined_coordinate_adjoint<F: Field + CanonicalEncoding, E: ExtField<F>>(
    rho: &[[E; 648]],
    matrix: &[Vec<[i128; 648]>],
    bound: u128,
    prepared: Option<&PreparedTraceRows>,
) -> Result<Vec<[E; 648]>, AkitaError> {
    let adjoint = TrinomialAdjoint::<648, MinusTrinomial>::new()?;
    let mut coordinates = Vec::new();
    for coordinate in 0..E::DEGREE {
        let base = rho
            .iter()
            .map(|row| row.map(|value| value.base_coefficient(coordinate)))
            .collect::<Vec<_>>();
        // Each pass retains the kernel's 43-bit limb CRT check:
        // 2*3*3*648*B_A*2^43 < 67,091,329*134,217,649*268,433,353.
        // Canonical p64 representatives occupy at most two limbs; the two
        // extension coordinates are never joined into an integer.
        coordinates.push(match prepared {
            Some(rows) => adjoint.apply_prepared_rows(&base, rows, F::to_u128_checked)?,
            None => adjoint.apply_integer_rows(&base, matrix, bound, F::to_u128_checked)?,
        });
    }
    let columns = matrix.first().map_or(0, Vec::len);
    // Tens of megabytes at the selected geometry: recombine the coordinates
    // on every thread.
    Ok(cfg_into_iter!(0..columns)
        .map(|column| std::array::from_fn(|k| E::from_base_fn(|i| coordinates[i][column][k])))
        .collect())
}

/// Compile the A identity's coefficient weights. Proving supplies A; online
/// verification omits it and authenticates its contribution through Stage 3.
/// `rho[owner * rank + row][coefficient]`, over the A owners (polynomial, then
/// A block; [`BinarySourceDescriptor::a_owners`]), batches all seven public
/// projections over the joined P128 residual, or are independent coefficient
/// challenges for P64. This compiles the signed remainder
/// `sum_i <rho_i, rem_Psi(A*z-sum c*T)_i>`; the caller supplies its projection
/// target for P128. P64 also subtracts q times K, with target zero and no
/// outer batching scalar. The T terms remain in the root oracle. No term reads a padding
/// address.
pub fn binary_direct_a_weights<E: Field>(
    plan: &BinaryRootWitnessPlan,
    matrix: Option<BinaryAOperand<'_, E>>,
    challenges: &impl BinaryScalarChallengeSource,
    rho: &[[E; 648]],
) -> Result<NativeRootWeights<E>, AkitaError> {
    let descriptor = plan.descriptor();
    let columns = descriptor.index_map().columns();
    // A is applied per A owner (polynomial, A block) over one block's rows.
    let rows = descriptor.index_map().a_block_rows();
    let owners = descriptor.a_owners();
    if rho.len() != checked::product([owners, plan.rank()]).ok_or(AkitaError::InvalidProof)? {
        return Err(AkitaError::InvalidInput(
            "A coefficient functional has the wrong rank".into(),
        ));
    }
    if let Some(operand) = &matrix {
        let outside = |element: &[i128; 648]| {
            element.iter().any(|&c| {
                c < i128::from(CANONICAL_IMAGE_WINDOW.0) || c > i128::from(CANONICAL_IMAGE_WINDOW.1)
            })
        };
        // A prepared A was checked against the symmetric window once.
        let unchecked = || match operand.prepared {
            Some(prepared) => prepared.bound() != canonical_a_bound(),
            #[cfg(feature = "parallel")]
            None => operand.matrix.iter().any(|row| row.par_iter().any(outside)),
            #[cfg(not(feature = "parallel"))]
            None => operand.matrix.iter().any(|row| row.iter().any(outside)),
        };
        if operand.matrix.len() != plan.rank()
            || operand.matrix.iter().any(|row| row.len() != rows)
            || unchecked()
        {
            return Err(AkitaError::InvalidInput(
                "A differs from its centered typed geometry".into(),
            ));
        }
    }
    let scalars = challenges.prepare(descriptor)?;
    let mut families = Vec::new();
    if let Some(operand) = matrix {
        let _span = tracing::info_span!("binary_root_weights_direct_a").entered();
        families.push(RootWeightFamily::DirectA(DirectAWeights::new(
            plan.repacking(),
            plan.rank(),
            8,
            plan.field_profile().extension_degree(),
            operand,
            rho,
        )?));
    }
    families.push(RootWeightFamily::Image(ImageWeights::new(
        plan.repacking(),
        plan.rank(),
        owners,
        descriptor.index_map().a_blocks(),
        columns,
        rho,
        &scalars,
    )?));
    let mut terms = Vec::new();
    if let (Some(segment), RootLaneLayout::InterleavedRuns) =
        (plan.quotient_segment(), plan.repacking().layout())
    {
        // Interleaved quotient lanes are not translated copies of one lane;
        // the few `owners * rank * depth * 648` terms stay explicit.
        let q = -E::from_u64(u64::from(BINARY_SOURCE_Q));
        for (element, row) in rho.iter().enumerate() {
            for (coefficient, &weight) in row.iter().enumerate() {
                terms.extend(plan.repacking().coefficient_weights(
                    segment,
                    element,
                    coefficient,
                    q * weight,
                )?);
            }
        }
    } else if let Some(segment) = plan.quotient_segment() {
        let depth = plan
            .projection_bounds()
            .quotient()
            .ok_or(AkitaError::InvalidProof)?
            .digits;
        let start = plan.repacking().segment_range(segment)?.start;
        let mut power = E::one();
        let copies = (0..depth)
            .map(|digit| {
                let base = checked::mul_add(digit, 1024, start).ok_or(AkitaError::InvalidProof)?;
                let scale = power;
                power *= E::from_u64(8);
                Ok((base, scale))
            })
            .collect::<Result<Vec<_>, AkitaError>>()?;
        let lanes = rho
            .iter()
            .enumerate()
            .map(|(element, row)| {
                let offset =
                    checked::product([element, depth, 1024]).ok_or(AkitaError::InvalidProof)?;
                let weights = row
                    .iter()
                    .map(|&weight| -E::from_u64(u64::from(BINARY_SOURCE_Q)) * weight)
                    .collect();
                Ok((offset, weights))
            })
            .collect::<Result<Vec<_>, AkitaError>>()?;
        families.push(RootWeightFamily::Translated(TranslatedLanes::new(
            plan.repacking().domain_len(),
            copies,
            lanes,
            None,
        )?));
    }
    NativeRootWeights::structured(plan.repacking().domain_len(), terms, families, E::zero())
}

/// Columns per block of [`DirectAWeights::from_reduced_q28`]. At selected rank
/// six this bounds centered scratch to `6 * 1024 * 648` 16-byte integers
/// (63,700,992 bytes) and one block of output to `1024 * 648` field elements.
pub(crate) const REDUCED_A_BLOCK_COLUMNS: usize = 1024;

/// The response part `sum_ij <rho_i, rem(A_ij * z_j)>` of the A identity.
///
/// Response element `owner * rows + j` keeps `h = sum_i adj(rho_i, A_ij)`,
/// so its digit `d` at coefficient `t` has weight `8^d * h[t]`. Only the
/// prover builds this family; verification never reads A.
#[derive(Clone, Debug)]
pub(crate) struct DirectAWeights<E: Field> {
    lanes: SegmentLanes,
    table_len: usize,
    columns: Vec<[E; 648]>,
}

impl<E: Field> DirectAWeights<E> {
    /// `degree` is the root profile's challenge extension degree; the operand
    /// must have been built for the same field pair.
    pub(crate) fn new(
        repacking: &crate::root_repacking::RootCoefficientRepacking,
        rank: usize,
        radix: u64,
        degree: usize,
        operand: BinaryAOperand<'_, E>,
        rho: &[[E; 648]],
    ) -> Result<Self, AkitaError> {
        let mut lanes = SegmentLanes::new(repacking, 0)?;
        lanes.radix = radix;
        if rank == 0 {
            return Err(AkitaError::InvalidSetup("binary A has no rows".into()));
        }
        if operand.degree != degree {
            return Err(AkitaError::InvalidInput(
                "A adjoint field degree mismatch".into(),
            ));
        }
        let adjoint = |owner_rho: &[[E; 648]]| {
            (operand.adjoint)(owner_rho, operand.matrix, operand.bound, operand.prepared)
        };
        let columns = match rho.get(..rank) {
            // One owner's columns are the family's columns: move them rather
            // than copying tens of megabytes on one thread.
            Some(owner_rho) if rho.len() / rank == 1 => adjoint(owner_rho)?,
            // Several owners: reserve the family once, then append each
            // owner's columns as soon as they are computed, so at most one
            // owner's output is live beside the family.
            _ => {
                let mut columns = Vec::new();
                columns
                    .try_reserve_exact(lanes.elements())
                    .map_err(|_| AkitaError::InvalidProof)?;
                for owner_rho in rho.chunks_exact(rank) {
                    let owner = adjoint(owner_rho)?;
                    #[cfg(feature = "parallel")]
                    columns.par_extend(owner.into_par_iter());
                    #[cfg(not(feature = "parallel"))]
                    columns.extend(owner);
                }
                columns
            }
        };
        if lanes.degree() != 648 || columns.len() != lanes.elements() {
            return Err(AkitaError::InvalidSetup(
                "binary response lanes differ from the A geometry".into(),
            ));
        }
        Ok(Self {
            lanes,
            table_len: repacking.domain_len(),
            columns,
        })
    }

    /// The integer-adjoint family of [`Self::new`], read from reduced q28 rows
    /// without materializing the centered matrix.
    ///
    /// `coefficients` holds `rank * width` canonical q28 entries of 648
    /// residues, in row/column/coefficient order. Columns are converted in
    /// order, at most [`REDUCED_A_BLOCK_COLUMNS`] at a time, with the canonical
    /// `Q28Polynomial` centering, and each block is passed to the unchanged
    /// exact [`TrinomialAdjoint::apply_integer_rows`] with the caller's bound.
    /// That kernel computes every column independently and lifts it exactly,
    /// so the weights equal those of [`Self::new`] over the centered matrix
    /// for every block size. Only one block of centered rows
    /// (`rank * block * 648` integers) and one block of output columns are
    /// live beside the retained weights. This is a prover path for proof
    /// fields with 128-bit canonical integers; a field without them fails in
    /// `canonical`, and the generic field adjoint is not offered here.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_reduced_q28(
        repacking: &crate::root_repacking::RootCoefficientRepacking,
        rank: usize,
        width: usize,
        radix: u64,
        matrix_bound: u128,
        coefficients: &[u32],
        canonical: fn(&E) -> Option<u128>,
        rho: &[[E; 648]],
    ) -> Result<Self, AkitaError> {
        Self::from_reduced_q28_blocks(
            repacking,
            rank,
            width,
            radix,
            matrix_bound,
            coefficients,
            canonical,
            rho,
            REDUCED_A_BLOCK_COLUMNS,
        )
    }

    /// [`Self::from_reduced_q28`] with an explicit block size, so tests can
    /// cross every block seam on small geometries.
    #[allow(clippy::too_many_arguments)]
    fn from_reduced_q28_blocks(
        repacking: &crate::root_repacking::RootCoefficientRepacking,
        rank: usize,
        width: usize,
        radix: u64,
        matrix_bound: u128,
        coefficients: &[u32],
        canonical: fn(&E) -> Option<u128>,
        rho: &[[E; 648]],
        block_columns: usize,
    ) -> Result<Self, AkitaError> {
        let mut lanes = SegmentLanes::new(repacking, 0)?;
        lanes.radix = radix;
        if rank == 0 {
            return Err(AkitaError::InvalidSetup("binary A has no rows".into()));
        }
        if width == 0 || block_columns == 0 || rho.is_empty() || !rho.len().is_multiple_of(rank) {
            return Err(AkitaError::InvalidInput(
                "reduced A functional or width geometry".into(),
            ));
        }
        let entries = checked::product([rank, width]).ok_or(AkitaError::InvalidProof)?;
        let expected = checked::product([entries, 648]).ok_or(AkitaError::InvalidProof)?;
        if coefficients.len() != expected {
            return Err(AkitaError::InvalidSize {
                expected,
                actual: coefficients.len(),
            });
        }
        let owners = rho.len() / rank;
        if lanes.degree() != 648 || checked::product([owners, width]) != Some(lanes.elements()) {
            return Err(AkitaError::InvalidSetup(
                "binary response lanes differ from the A geometry".into(),
            ));
        }
        let adjoint = TrinomialAdjoint::<648, MinusTrinomial>::new()?;
        let mut columns = Vec::new();
        columns
            .try_reserve_exact(lanes.elements())
            .map_err(|_| AkitaError::InvalidProof)?;
        let block = block_columns.min(width);
        let mut centered: Vec<Vec<[i128; 648]>> = Vec::new();
        centered
            .try_reserve_exact(rank)
            .map_err(|_| AkitaError::InvalidProof)?;
        for _ in 0..rank {
            let mut row = Vec::new();
            row.try_reserve_exact(block)
                .map_err(|_| AkitaError::InvalidProof)?;
            centered.push(row);
        }
        for owner_rho in rho.chunks_exact(rank) {
            for start in (0..width).step_by(block) {
                let end = checked::sum([start, block])
                    .ok_or(AkitaError::InvalidProof)?
                    .min(width);
                // The immutable rows are independent. Each worker writes one
                // bounded scratch row; the exact adjoint below still consumes
                // them in canonical row order.
                let center_row = |(row, scratch): (usize, &mut Vec<[i128; 648]>)| {
                    scratch.clear();
                    let first = checked::mul_add(row, width, start)
                        .and_then(|entry| checked::product([entry, 648]))
                        .ok_or(AkitaError::InvalidProof)?;
                    let last = checked::mul_add(row, width, end)
                        .and_then(|entry| checked::product([entry, 648]))
                        .ok_or(AkitaError::InvalidProof)?;
                    let row_block = coefficients
                        .get(first..last)
                        .ok_or(AkitaError::InvalidProof)?;
                    for entry in row_block.chunks_exact(648) {
                        let residues: [u32; 648] =
                            entry.try_into().map_err(|_| AkitaError::InvalidProof)?;
                        scratch.push(
                            Q28Polynomial::from_residues(residues)?
                                .centered()
                                .map(i128::from),
                        );
                    }
                    Ok::<(), AkitaError>(())
                };
                #[cfg(feature = "parallel")]
                centered
                    .par_iter_mut()
                    .enumerate()
                    .try_for_each(center_row)?;
                #[cfg(not(feature = "parallel"))]
                centered.iter_mut().enumerate().try_for_each(center_row)?;
                columns.extend(adjoint.apply_integer_rows(
                    owner_rho,
                    &centered,
                    matrix_bound,
                    canonical,
                )?);
            }
        }
        if columns.len() != lanes.elements() {
            return Err(AkitaError::InvalidSetup(
                "binary response lanes differ from the A geometry".into(),
            ));
        }
        Ok(Self {
            lanes,
            table_len: repacking.domain_len(),
            columns,
        })
    }

    /// The retained column weights `h`, one per response element.
    #[cfg(test)]
    pub(crate) fn columns(&self) -> &[[E; 648]] {
        &self.columns
    }

    pub(crate) fn table_len(&self) -> usize {
        self.table_len
    }

    pub(crate) fn is_interleaved(&self) -> bool {
        self.lanes.is_interleaved()
    }

    pub(crate) fn address_end(&self) -> Result<usize, AkitaError> {
        self.lanes.end()
    }

    pub(crate) fn evaluate(&self, eq: &RootEq<E>) -> Result<E, AkitaError> {
        if self.lanes.is_interleaved() {
            return self.evaluate_interleaved(eq);
        }
        let low = eq.low().get(..648).ok_or(AkitaError::InvalidProof)?;
        let mut sum = E::zero();
        for (element, h) in self.columns.iter().enumerate() {
            let dot = h
                .iter()
                .zip(low)
                .fold(E::zero(), |dot, (&weight, &eq)| dot + weight * eq);
            sum += self.lanes.block_digit_weight(eq, element)? * dot;
        }
        Ok(sum)
    }

    /// Interleaved runs: each element reads its runs' coefficient vectors,
    /// weighted by its recomposed lane factors.
    fn evaluate_interleaved(&self, eq: &RootEq<E>) -> Result<E, AkitaError> {
        let lanes = eq.segment(&self.lanes)?;
        let mut sum = E::zero();
        for (element, h) in self.columns.iter().enumerate() {
            lanes.digit_weights(element, |run, weight| {
                let dot = h
                    .iter()
                    .zip(lanes.coefficients(run)?)
                    .fold(E::zero(), |dot, (&h, &z)| dot + h * z);
                sum += weight * dot;
                Ok(())
            })?;
        }
        Ok(sum)
    }

    /// Add `8^d * h[t]` to the interleaved lanes of a dense table, in
    /// parallel over coefficient rows.
    pub(crate) fn fill_interleaved(&self, table: &mut [E]) -> Result<(), AkitaError> {
        let digits = self.lanes.digits();
        let powers = digit_powers(digits, self.lanes.radix(), E::one());
        let lanes =
            checked::product([self.columns.len(), digits]).ok_or(AkitaError::InvalidProof)?;
        self.lanes
            .fill_lanes(table, 0..lanes, None, 648, |lane, coefficient| {
                let weight = self
                    .columns
                    .get(lane / digits)
                    .and_then(|h| h.get(coefficient));
                let (&weight, &power) = weight
                    .zip(powers.get(lane % digits))
                    .ok_or(AkitaError::InvalidProof)?;
                Ok(weight * power)
            })
    }

    /// Stream `8^d * h[t]` onto interleaved lanes, coefficient-major within
    /// groups of lanes.
    pub(crate) fn visit_interleaved(
        &self,
        visit: impl FnMut(usize, E) -> Result<(), AkitaError>,
    ) -> Result<(), AkitaError> {
        let powers = digit_powers(self.lanes.digits(), self.lanes.radix(), E::one());
        self.lanes.visit_elements(
            0..self.columns.len(),
            648,
            |element, digit, coefficient| {
                let weight = self.columns.get(element).and_then(|h| h.get(coefficient));
                let (&weight, &power) = weight
                    .zip(powers.get(digit))
                    .ok_or(AkitaError::InvalidProof)?;
                Ok(weight * power)
            },
            visit,
        )
    }

    /// Add each element's profile `h` to block profiles in parallel.
    pub(crate) fn emit(&self, profiles: &mut ProfileBuilder<E>) -> Result<(), AkitaError> {
        profiles.add_shared(&self.lanes, |element, profile| {
            let h = self.columns.get(element).ok_or(AkitaError::InvalidProof)?;
            for (slot, &weight) in profile.iter_mut().zip(h) {
                *slot += weight;
            }
            Ok(())
        })
    }

    /// Stream each element's profile `h[t]`; digit `d` weighs `8^d * h[t]`.
    pub(crate) fn profiles(
        &self,
        mut profile: impl FnMut(&SegmentLanes, usize, usize, E) -> Result<(), AkitaError>,
    ) -> Result<(), AkitaError> {
        for (element, h) in self.columns.iter().enumerate() {
            for (t, &weight) in h.iter().enumerate() {
                profile(&self.lanes, element, t, weight)?;
            }
        }
        Ok(())
    }
}

/// The image part `-sum_j <rho_i, rem(c_j * T_ji)>` of the A identity.
///
/// It keeps rho and the sparse embedded challenges instead of one term per
/// image digit. By the Hankel symmetry of the adjoint,
/// `<adj(rho, c), z> = <c, adj(rho, z)>`. Every image lane starts an equality
/// block, so its digits share the low factors `z = low[..648]`. The verifier
/// therefore applies one adjoint per A row and then reads each column's
/// challenge support. The prover expands each column by the same support,
/// as signed shifts of the extended row.
#[derive(Clone, Debug)]
pub(crate) struct ImageWeights<E: Field> {
    lanes: SegmentLanes,
    table_len: usize,
    rank: usize,
    columns: usize,
    /// A blocks per polynomial: A owner `o` reads the challenges of
    /// polynomial `o / blocks`.
    blocks: usize,
    /// `rho[owner * rank + row]`.
    rho: Vec<[E; 648]>,
    /// Scalar supports for `polynomial * columns + column`, embedded on use.
    challenges: PreparedBinaryScalarChallenges,
}

impl<E: Field> ImageWeights<E> {
    /// `scalars` are the scalar challenges of every polynomial and column.
    /// Each embeds into R as the first signed component
    /// (`pack_signed_components`): scalar coefficient `s` lands on
    /// coefficient `4s`, negated when `s` is odd. The image of A owner
    /// `owner = polynomial * blocks + block` at `column` meets the challenge
    /// of that polynomial and column: the blocks of one column share it.
    pub(crate) fn new(
        repacking: &crate::root_repacking::RootCoefficientRepacking,
        rank: usize,
        owners: usize,
        blocks: usize,
        columns: usize,
        rho: &[[E; 648]],
        scalars: &PreparedBinaryScalarChallenges,
    ) -> Result<Self, AkitaError> {
        let lanes = SegmentLanes::new(repacking, 1)?;
        let elements = checked::product([owners, columns, rank]);
        if lanes.degree() != 648
            || blocks == 0
            || !owners.is_multiple_of(blocks)
            || elements != Some(lanes.elements())
            || checked::product([owners / blocks, columns]) != Some(scalars.len())
        {
            return Err(AkitaError::InvalidSetup(
                "binary image lanes differ from the challenge geometry".into(),
            ));
        }
        Ok(Self {
            lanes,
            table_len: repacking.domain_len(),
            rank,
            columns,
            blocks,
            rho: rho.to_vec(),
            challenges: scalars.clone(),
        })
    }

    pub(crate) fn table_len(&self) -> usize {
        self.table_len
    }

    /// The image element that A row `row_index` meets at `column` of its
    /// owner, with that column's challenge support.
    fn row_column(
        &self,
        row_index: usize,
        column: usize,
    ) -> Result<(usize, &ScalarChallengeSupport), AkitaError> {
        let owner = row_index / self.rank;
        let row = row_index % self.rank;
        let index =
            checked::mul_add(owner, self.columns, column).ok_or(AkitaError::InvalidProof)?;
        let challenge = checked::mul_add(owner / self.blocks, self.columns, column)
            .ok_or(AkitaError::InvalidProof)?;
        let support = self.challenges.support(challenge)?;
        let element = checked::mul_add(index, self.rank, row).ok_or(AkitaError::InvalidProof)?;
        Ok((element, support))
    }

    pub(crate) fn is_interleaved(&self) -> bool {
        self.lanes.is_interleaved()
    }

    pub(crate) fn address_end(&self) -> Result<usize, AkitaError> {
        self.lanes.end()
    }

    /// The A row and column that meet at image `element`.
    fn element_row_column(&self, element: usize) -> Result<(usize, usize), AkitaError> {
        let index = element / self.rank;
        let row_index = checked::mul_add(index / self.columns, self.rank, element % self.rank)
            .ok_or(AkitaError::InvalidProof)?;
        Ok((row_index, index % self.columns))
    }

    /// Interleaved runs: one adjoint per (A row, run) its elements touch,
    /// read through each column's support and the recomposed lane factors.
    fn evaluate_interleaved(&self, eq: &RootEq<E>) -> Result<E, AkitaError> {
        let adjoint = TrinomialAdjoint::<648, MinusTrinomial>::new()?;
        let lanes = eq.segment(&self.lanes)?;
        let mut adjoints: Vec<Option<Vec<E>>> = Vec::new();
        adjoints
            .try_reserve_exact(lanes.runs())
            .map_err(|_| AkitaError::InvalidProof)?;
        let mut sum = E::zero();
        for (row_index, rho) in self.rho.iter().enumerate() {
            adjoints.clear();
            adjoints.resize(lanes.runs(), None);
            for column in 0..self.columns {
                let (element, support) = self.row_column(row_index, column)?;
                lanes.digit_weights(element, |run, weight| {
                    let slot = adjoints.get_mut(run).ok_or(AkitaError::InvalidProof)?;
                    let adjoint_z = match slot {
                        Some(adjoint_z) => adjoint_z,
                        None => slot.insert(adjoint.apply(rho, lanes.coefficients(run)?)?),
                    };
                    let mut dot = E::zero();
                    for &(s, negative) in support {
                        let negative = negative != (s % 2 == 1);
                        let value = *adjoint_z.get(4 * s).ok_or(AkitaError::InvalidProof)?;
                        if negative {
                            dot -= value;
                        } else {
                            dot += value;
                        }
                    }
                    sum += weight * dot;
                    Ok(())
                })?;
            }
        }
        Ok(-sum)
    }

    /// Expand each image element's (A row, column) pair by its support, in
    /// batches through [`weigh_units`], and add `-8^d * h[t]` to the
    /// interleaved lanes of a dense table in parallel.
    pub(crate) fn fill_interleaved(&self, table: &mut [E]) -> Result<(), AkitaError> {
        let extended = self.extended_rows()?;
        let weigh = |element: usize| -> Result<[E; 648], AkitaError> {
            let (row_index, column) = self.element_row_column(element)?;
            Ok(self.expand(&extended, row_index, column)?.1)
        };
        let digits = self.lanes.digits();
        let powers = digit_powers(digits, self.lanes.radix(), -E::one());
        let units = self.lanes.elements();
        for start in (0..units).step_by(WEIGH_BATCH) {
            let end = units.min(start + WEIGH_BATCH);
            let weights = weigh_units(start..end, weigh)?;
            let lanes = checked::product([start, digits])
                .zip(checked::product([end, digits]))
                .map(|(first, last)| first..last)
                .ok_or(AkitaError::InvalidProof)?;
            self.lanes
                .fill_lanes(table, lanes, None, 648, |lane, coefficient| {
                    let weight = weights
                        .get(lane / digits - start)
                        .and_then(|h| h.get(coefficient));
                    let (&weight, &power) = weight
                        .zip(powers.get(lane % digits))
                        .ok_or(AkitaError::InvalidProof)?;
                    Ok(weight * power)
                })?;
        }
        Ok(())
    }

    /// Expand each image element's (A row, column) pair by its support, in
    /// batches through [`weigh_units`], and stream `-8^d * h[t]` onto the
    /// interleaved lanes.
    pub(crate) fn visit_interleaved(
        &self,
        mut visit: impl FnMut(usize, E) -> Result<(), AkitaError>,
    ) -> Result<(), AkitaError> {
        let extended = self.extended_rows()?;
        let weigh = |element: usize| -> Result<[E; 648], AkitaError> {
            let (row_index, column) = self.element_row_column(element)?;
            Ok(self.expand(&extended, row_index, column)?.1)
        };
        let powers = digit_powers(self.lanes.digits(), self.lanes.radix(), -E::one());
        let units = self.lanes.elements();
        for start in (0..units).step_by(WEIGH_BATCH) {
            let end = units.min(start + WEIGH_BATCH);
            let weights = weigh_units(start..end, weigh)?;
            self.lanes.visit_elements(
                start..end,
                648,
                |element, digit, coefficient| {
                    let weight = weights
                        .get(element - start)
                        .and_then(|h| h.get(coefficient));
                    let (&weight, &power) = weight
                        .zip(powers.get(digit))
                        .ok_or(AkitaError::InvalidProof)?;
                    Ok(weight * power)
                },
                &mut visit,
            )?;
        }
        Ok(())
    }

    pub(crate) fn evaluate(&self, eq: &RootEq<E>) -> Result<E, AkitaError> {
        if self.lanes.is_interleaved() {
            return self.evaluate_interleaved(eq);
        }
        let adjoint = TrinomialAdjoint::<648, MinusTrinomial>::new()?;
        // `low[..648]` is the equality table of the first ten coordinates.
        let low_point = eq.point().get(..10).ok_or(AkitaError::InvalidProof)?;
        let mut sum = E::zero();
        for (row_index, rho) in self.rho.iter().enumerate() {
            let adjoint_low = adjoint.apply_equality(rho, low_point)?;
            for column in 0..self.columns {
                let (element, support) = self.row_column(row_index, column)?;
                let mut dot = E::zero();
                for &(s, negative) in support {
                    let negative = negative != (s % 2 == 1);
                    let value = *adjoint_low.get(4 * s).ok_or(AkitaError::InvalidProof)?;
                    if negative {
                        dot -= value;
                    } else {
                        dot += value;
                    }
                }
                sum += self.lanes.block_digit_weight(eq, element)? * dot;
            }
        }
        Ok(-sum)
    }

    /// The extended rows `adjoint.extend_row(rho)` of every A row.
    fn extended_rows(&self) -> Result<Vec<Vec<E>>, AkitaError> {
        let adjoint = TrinomialAdjoint::<648, MinusTrinomial>::new()?;
        self.rho.iter().map(|rho| adjoint.extend_row(rho)).collect()
    }

    /// The image element of one (A row, column) pair and its profile `h`,
    /// the pair's support applied as signed shifts of the extended row.
    fn expand(
        &self,
        extended: &[Vec<E>],
        row_index: usize,
        column: usize,
    ) -> Result<(usize, [E; 648]), AkitaError> {
        let (element, support) = self.row_column(row_index, column)?;
        let extended = extended.get(row_index).ok_or(AkitaError::InvalidProof)?;
        let mut h = [E::zero(); 648];
        for &(s, negative) in support {
            let negative = negative != (s % 2 == 1);
            let k = 4 * s;
            let shifted = extended.get(k..k + 648).ok_or(AkitaError::InvalidProof)?;
            if negative {
                for (slot, &g) in h.iter_mut().zip(shifted) {
                    *slot -= g;
                }
            } else {
                for (slot, &g) in h.iter_mut().zip(shifted) {
                    *slot += g;
                }
            }
        }
        Ok((element, h))
    }

    /// Add each element's profile `-h` to block profiles in parallel. An
    /// element `(owner * columns + column) * rank + row` meets A row
    /// `owner * rank + row` at `column`.
    pub(crate) fn emit(&self, profiles: &mut ProfileBuilder<E>) -> Result<(), AkitaError> {
        let extended = self.extended_rows()?;
        profiles.add_shared(&self.lanes, |element, profile| {
            let index = element / self.rank;
            let row_index = checked::mul_add(index / self.columns, self.rank, element % self.rank)
                .ok_or(AkitaError::InvalidProof)?;
            let (_, h) = self.expand(&extended, row_index, index % self.columns)?;
            for (slot, &weight) in profile.iter_mut().zip(&h) {
                *slot += -weight;
            }
            Ok(())
        })
    }

    /// Expand each (A row, column) pair by its support, in batches through
    /// [`weigh_units`], and stream the element profiles `-h[t]`; digit `d`
    /// weighs `-8^d * h[t]`.
    pub(crate) fn profiles(
        &self,
        mut profile: impl FnMut(&SegmentLanes, usize, usize, E) -> Result<(), AkitaError>,
    ) -> Result<(), AkitaError> {
        let extended = self.extended_rows()?;
        let units =
            checked::product([self.rho.len(), self.columns]).ok_or(AkitaError::InvalidProof)?;
        for start in (0..units).step_by(WEIGH_BATCH) {
            let end = units.min(start + WEIGH_BATCH);
            let weigh =
                |unit: usize| self.expand(&extended, unit / self.columns, unit % self.columns);
            for (element, h) in weigh_units(start..end, weigh)? {
                for (t, &weight) in h.iter().enumerate() {
                    profile(&self.lanes, element, t, -weight)?;
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "root_projection_weights_tests.rs"]
mod tests;
