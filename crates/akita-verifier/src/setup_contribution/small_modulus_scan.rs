//! Direct scan of the public matrices of small-modulus groups.
//!
//! The A rows of a small-modulus group are rows of the group's own matrix of
//! centered residues, held in the expanded setup beside the shared matrix.
//! The shared scan carries no A weight for such a group; this scan evaluates
//! its A rows with the same row and column weights the shared scan would
//! have used, at the group's own ring dimension.
//!
//! Groups whose keys are equal read one matrix. Every group evaluates its
//! rings at the same point, so the weights of those groups are added ring by
//! ring and the matrix is walked once.

use super::super::*;
use super::SETUP_SCAN_JOB_RINGS;
use super::{evaluate_alone, prepare_role_dims_direct, PreparedScan, ScanSplit};
use akita_algebra::cfg_try_fold_reduce;
use akita_algebra::ring::scalar_powers;
use akita_algebra::row_batch::WeightedRowBatch;
use akita_types::SmallModulusMatrix;
use jolt_field::Zero;

const DIRECT_ROOT_REQUIRED: &str = "small-modulus group requires a direct root setup";

/// Field elements of the rings of one job: the count a job of the shared
/// scan reads at base ring dimension 64.
const SMALL_MODULUS_JOB_COEFFICIENTS: usize = SETUP_SCAN_JOB_RINGS * 64;

impl<E: Field> DirectScan<E> {
    /// Whether any group of this scan's plan has its own small-modulus matrix.
    pub(super) fn has_small_modulus_group(&self) -> bool {
        self.plan
            .groups()
            .iter()
            .any(|group| group.small_modulus().is_some())
    }

    /// Evaluate the complete setup contribution of a plan with at least one
    /// small-modulus group: the shared-matrix scan, in which those groups
    /// have no A weight, plus the scan of their own matrices.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidSetup`] for a reduced-evaluation scan,
    /// and any error of the shared scan or of
    /// [`Self::evaluate_small_modulus`].
    pub(super) fn evaluate_direct_with_small_modulus<F>(
        &self,
        setup: &AkitaExpandedSetup<F>,
    ) -> Result<E, AkitaError>
    where
        F: Field + CanonicalEncoding + MulBaseUnreduced<F>,
        E: ExtField<F> + MulBaseUnreduced<F>,
    {
        let DirectScanMode::Lifted { alpha, groups } = &self.mode else {
            return Err(AkitaError::InvalidSetup(DIRECT_ROOT_REQUIRED.into()));
        };
        let plan = &self.plan;
        let geometry = plan.projection_geometry();
        let alpha_pows_a = scalar_powers(*alpha, geometry.role_dims().d_a());
        let alpha_pows_b = scalar_powers(*alpha, geometry.role_dims().d_b());
        let alpha_pows_d = scalar_powers(*alpha, geometry.role_dims().d_d());
        let shared = match prepare_role_dims_direct(
            plan,
            setup,
            &alpha_pows_a,
            &alpha_pows_b,
            &alpha_pows_d,
            groups,
            &self.partitions,
            ScanSplit::Total,
        )? {
            PreparedScan::Rings(scan) => evaluate_alone::<F, E>(scan.as_ref())?,
            PreparedScan::Evaluated(sums) => sums,
        }
        .total();
        Ok(shared + self.evaluate_small_modulus::<F>(setup)?)
    }

    /// Sum over small-modulus groups, A rows `j` and Z columns `k` of
    /// `a_row_weights[j] * z[k] * M[j][k](alpha)`, with `M` the group's own
    /// matrix read from `setup` and `z` the group's lifted Z column weights.
    ///
    /// Each group is checked against its key and its matrix in plan order
    /// before any matrix is read; a matrix that several groups name is then
    /// walked once for all of them.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidSetup`] if the scan is not a lifted scan,
    /// if `setup` lacks the matrix of a group's key, or if a matrix or weight
    /// table disagrees with the group's A shape.
    pub(crate) fn evaluate_small_modulus<F>(
        &self,
        setup: &AkitaExpandedSetup<F>,
    ) -> Result<E, AkitaError>
    where
        F: Field + CanonicalEncoding + MulBaseUnreduced<F>,
        E: ExtField<F> + MulBaseUnreduced<F>,
    {
        if !self.has_small_modulus_group() {
            return Ok(E::zero());
        }
        let DirectScanMode::Lifted { alpha, groups } = &self.mode else {
            return Err(AkitaError::InvalidSetup(DIRECT_ROOT_REQUIRED.into()));
        };
        if groups.len() != self.plan.groups().len() {
            return Err(AkitaError::InvalidSetup(
                "cached setup scan geometry is malformed".into(),
            ));
        }
        let _span = tracing::info_span!("setup_small_modulus_scan").entered();
        let mut walks = SmallModulusWalks::new(*alpha);
        for (group, weights) in self.plan.groups().iter().zip(groups) {
            let Some(key) = group.small_modulus() else {
                continue;
            };
            if key.rows != group.n_a()
                || key.ring_dimension != group.role_dims().d_a()
                || weights.z.len() != group.z_cols()
            {
                return Err(AkitaError::InvalidSetup(
                    "small-modulus matrix key disagrees with the group's A shape".into(),
                ));
            }
            let matrix = setup.small_modulus_matrix(&key).ok_or_else(|| {
                AkitaError::InvalidSetup(
                    "setup lacks the small-modulus matrix of a committed group".into(),
                )
            })?;
            walks.push(matrix, group.a_row_weights(), &weights.z)?;
        }
        walks.evaluate()
    }
}

/// Row and column weights of one group on its matrix.
struct GroupWeights<'a, E> {
    rows: &'a [E],
    columns: &'a [E],
}

/// Coefficients in ring order. Streaming walks have an empty field slice.
enum Entries<'a, F> {
    Field(&'a [F]),
    Centered(&'a [i32]),
}

impl<'a, F> Entries<'a, F> {
    fn stored(field: &'a [F], centered: &'a [i32], total: usize) -> Option<Self> {
        if field.len() == total {
            Some(Self::Field(field))
        } else if field.is_empty() && centered.len() == total {
            Some(Self::Centered(centered))
        } else {
            None
        }
    }
}

/// One matrix and the weights of every group that reads it.
struct MatrixWalk<'a, F: Field, E> {
    matrix: &'a SmallModulusMatrix<F>,
    flat: Entries<'a, F>,
    rows: usize,
    cols: usize,
    /// Field elements of one row of the matrix.
    row_len: usize,
    ring_dimension: usize,
    /// Powers of the evaluation point, one per coefficient of a ring.
    powers: Vec<E>,
    groups: Vec<GroupWeights<'a, E>>,
    /// Length of the longest column-weight table among `groups`.
    columns: usize,
}

/// Columns `first..last` of row `row` of the matrix of walk `walk`.
struct ScanJob {
    walk: usize,
    row: usize,
    first: usize,
    last: usize,
}

/// The matrices of the small-modulus groups of one level, each with the
/// weights of the groups that read it, in the order the groups were pushed.
struct SmallModulusWalks<'a, F: Field, E> {
    alpha: E,
    walks: Vec<MatrixWalk<'a, F, E>>,
}

impl<'a, F, E> SmallModulusWalks<'a, F, E>
where
    F: Field + CanonicalEncoding + MulBaseUnreduced<F>,
    E: ExtField<F> + MulBaseUnreduced<F>,
{
    /// No group yet; every ring is evaluated at `alpha`.
    fn new(alpha: E) -> Self {
        Self {
            alpha,
            walks: Vec::new(),
        }
    }

    /// Add the term `sum_j sum_k row_weights[j] * column_weights[k] *
    /// M[j][k](alpha)` over the leading `column_weights.len()` columns of
    /// every row of `matrix`.
    ///
    /// A group pushed with a matrix that an earlier group was pushed with
    /// joins that matrix's walk.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidSetup`] if the stored form of the matrix
    /// disagrees with its key, if the number of row weights is not the number
    /// of rows, or if there are more column weights than columns.
    fn push(
        &mut self,
        matrix: &'a SmallModulusMatrix<F>,
        row_weights: &'a [E],
        column_weights: &'a [E],
    ) -> Result<(), AkitaError> {
        let key = matrix.key();
        let malformed =
            || AkitaError::InvalidSetup("small-modulus matrix disagrees with its key".into());
        let row_len = checked::product([key.cols, key.ring_dimension]).ok_or_else(malformed)?;
        let total = checked::product([key.rows, row_len]).ok_or_else(malformed)?;
        if row_len == 0 {
            return Err(malformed());
        }
        let field = matrix.field().as_field_slice();
        let flat = if matrix.is_streaming() {
            Entries::Field(field)
        } else {
            Entries::stored(field, matrix.centered(), total).ok_or_else(malformed)?
        };
        if row_weights.len() != key.rows || column_weights.len() > key.cols {
            return Err(AkitaError::InvalidSetup(
                "small-modulus scan weights disagree with the matrix shape".into(),
            ));
        }
        let group = GroupWeights {
            rows: row_weights,
            columns: column_weights,
        };
        // Two groups share a walk only when they read the same matrix object.
        let position = self
            .walks
            .iter()
            .position(|walk| std::ptr::eq(walk.matrix, matrix));
        match position {
            Some(index) => {
                let walk = self.walks.get_mut(index).ok_or_else(malformed)?;
                walk.columns = walk.columns.max(column_weights.len());
                walk.groups.push(group);
            }
            None => self.walks.push(MatrixWalk {
                matrix,
                flat,
                rows: key.rows,
                cols: key.cols,
                row_len,
                ring_dimension: key.ring_dimension,
                powers: scalar_powers(self.alpha, key.ring_dimension),
                groups: vec![group],
                columns: column_weights.len(),
            }),
        }
        Ok(())
    }

    /// The sum of every pushed term.
    ///
    /// Ring `(j, k)` of a matrix is weighted by the sum over that matrix's
    /// groups of `row_weights[j] * column_weights[k]`, a group without a
    /// weight for column `k` adding nothing. Materialized walks read jobs of
    /// consecutive rings; streaming walks derive one SIMD page batch at a time
    /// into a scratch buffer, feed its rings into [`WeightedRowBatch`], and
    /// discard the buffer without retaining the matrix.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidSetup`] if a job falls outside its
    /// matrix or its weights, which [`Self::push`] rules out.
    fn evaluate(&self) -> Result<E, AkitaError> {
        let malformed =
            || AkitaError::InvalidSetup("small-modulus matrix disagrees with its key".into());
        let mut jobs = Vec::new();
        let mut streaming_walks = Vec::new();
        for (walk_index, walk) in self.walks.iter().enumerate() {
            if walk.matrix.is_streaming() {
                streaming_walks.push(walk_index);
                continue;
            }
            let job_rings = SMALL_MODULUS_JOB_COEFFICIENTS
                .checked_div(walk.ring_dimension)
                .ok_or_else(malformed)?
                .max(1);
            for row in 0..walk.rows {
                for first in (0..walk.columns).step_by(job_rings) {
                    jobs.push(ScanJob {
                        walk: walk_index,
                        row,
                        first,
                        last: first.saturating_add(job_rings).min(walk.columns),
                    });
                }
            }
        }
        let jobs = &jobs;
        let walks = &self.walks;
        let mut total_sum = cfg_try_fold_reduce!(
            0..jobs.len(),
            E::zero,
            |acc, index| -> Result<E, AkitaError> {
                let job = jobs.get(index).ok_or_else(malformed)?;
                let walk = walks.get(job.walk).ok_or_else(malformed)?;
                let row_start = job.row.checked_mul(walk.row_len).ok_or_else(malformed)?;
                let (start, end) = checked::mul_add(job.first, walk.ring_dimension, row_start)
                    .zip(checked::mul_add(job.last, walk.ring_dimension, row_start))
                    .ok_or_else(malformed)?;
                // Slot `i` holds the weight of column `job.first + i`.
                let mut weights = vec![E::zero(); job.last.saturating_sub(job.first)];
                for group in &walk.groups {
                    let row_weight = *group.rows.get(job.row).ok_or_else(malformed)?;
                    let columns = group.columns.iter().skip(job.first);
                    for (slot, &column_weight) in weights.iter_mut().zip(columns) {
                        *slot += row_weight * column_weight;
                    }
                }
                match &walk.flat {
                    Entries::Field(field) => {
                        let rings = field.get(start..end).ok_or_else(malformed)?;
                        let mut batch = WeightedRowBatch::new(&walk.powers);
                        for (ring, weight) in rings.chunks_exact(walk.ring_dimension).zip(weights) {
                            if !weight.is_zero() {
                                batch.push(ring, weight);
                            }
                        }
                        Ok(acc + batch.finish())
                    }
                    Entries::Centered(centered) => {
                        let rings = centered.get(start..end).ok_or_else(malformed)?;
                        let mut sum = E::zero();
                        for (ring, weight) in rings.chunks_exact(walk.ring_dimension).zip(weights) {
                            if weight.is_zero() {
                                continue;
                            }
                            // Same products and reduction as dot_base, lifting each
                            // signed word at the multiply instead of storing a field row.
                            let mut dot = E::Product::zero();
                            for (&power, &word) in walk.powers.iter().zip(ring) {
                                dot += power.mul_base_unreduced(F::from_i64(i64::from(word)));
                            }
                            sum += weight * E::reduce_product(dot);
                        }
                        Ok(acc + sum)
                    }
                }
            },
            |lhs, rhs| Ok(lhs + rhs)
        )?;
        for walk_index in streaming_walks {
            let walk = walks.get(walk_index).ok_or_else(malformed)?;
            total_sum += evaluate_streaming_walk(walk)?;
        }
        Ok(total_sum)
    }
}

fn evaluate_streaming_walk<F, E>(walk: &MatrixWalk<'_, F, E>) -> Result<E, AkitaError>
where
    F: Field + CanonicalEncoding + MulBaseUnreduced<F>,
    E: ExtField<F> + MulBaseUnreduced<F>,
{
    let malformed =
        || AkitaError::InvalidSetup("small-modulus matrix disagrees with its key".into());
    if walk.columns == 0 {
        return Ok(E::zero());
    }
    let total = checked::product([walk.rows, walk.row_len]).ok_or_else(malformed)?;
    let page_residues = walk.matrix.seed().derivation.page_field_elements();
    if !page_residues.is_multiple_of(walk.ring_dimension) {
        let materialized =
            SmallModulusMatrix::<F>::derive_field_only(walk.matrix.seed(), walk.matrix.key())?;
        let flat = materialized.field().as_field_slice();
        let mut batch = WeightedRowBatch::new(&walk.powers);
        for row in 0..walk.rows {
            let row_start = row.checked_mul(walk.row_len).ok_or_else(malformed)?;
            for col in 0..walk.columns {
                let mut weight = E::zero();
                for group in &walk.groups {
                    if let Some(&col_weight) = group.columns.get(col) {
                        let row_weight = *group.rows.get(row).ok_or_else(malformed)?;
                        weight += row_weight * col_weight;
                    }
                }
                if !weight.is_zero() {
                    let start = checked::mul_add(col, walk.ring_dimension, row_start)
                        .ok_or_else(malformed)?;
                    let ring = flat
                        .get(start..start + walk.ring_dimension)
                        .ok_or_else(malformed)?;
                    batch.push(ring, weight);
                }
            }
        }
        return Ok(batch.finish());
    }

    let batch_width = akita_types::setup_simd_batch_width().max(1);
    let batch_elems = checked::product([batch_width, page_residues]).ok_or_else(malformed)?;
    let num_batches = total.div_ceil(batch_elems);
    cfg_try_fold_reduce!(
        0..num_batches,
        E::zero,
        |acc, batch_idx| {
            let elem_start = batch_idx.checked_mul(batch_elems).ok_or_else(malformed)?;
            let elem_end = elem_start.saturating_add(batch_elems).min(total);
            let ring_start = elem_start / walk.ring_dimension;
            let ring_end = elem_end / walk.ring_dimension;

            if !(ring_start..ring_end).any(|ring_idx| ring_idx % walk.cols < walk.columns) {
                return Ok(acc);
            }

            let mut buf = vec![F::zero(); elem_end - elem_start];
            walk.matrix
                .fill_field_pages_into(batch_idx * batch_width, &mut buf)?;
            let mut batch = WeightedRowBatch::new(&walk.powers);
            for (offset, ring) in buf.chunks_exact(walk.ring_dimension).enumerate() {
                let ring_idx = ring_start + offset;
                let row = ring_idx / walk.cols;
                let col = ring_idx % walk.cols;
                if col >= walk.columns {
                    continue;
                }
                let mut weight = E::zero();
                for group in &walk.groups {
                    if let Some(&col_weight) = group.columns.get(col) {
                        let row_weight = *group.rows.get(row).ok_or_else(malformed)?;
                        weight += row_weight * col_weight;
                    }
                }
                if !weight.is_zero() {
                    batch.push(ring, weight);
                }
            }
            Ok(acc + batch.finish())
        },
        |lhs, rhs| Ok(lhs + rhs)
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use akita_params::sis::{SmallCommitPrime, SmallModulusMatrixKey};
    use akita_types::AkitaSetupSeed;
    use jolt_field::{Ext2, One, Prime128Offset6A23801F, Prime64Offset59, Ring, Zero};

    type F = Prime128Offset6A23801F;

    const D: usize = 64;
    const ROWS: usize = 3;
    const COLS: usize = 5;

    const WIDE_D: usize = 512;
    const WIDE_ROWS: usize = 2;
    /// One full job of rings of dimension [`WIDE_D`] and four rings more.
    const WIDE_COLS: usize = 260;
    const _: () = assert!(WIDE_COLS > SMALL_MODULUS_JOB_COEFFICIENTS / WIDE_D);

    fn key() -> SmallModulusMatrixKey {
        SmallModulusMatrixKey {
            prime: SmallCommitPrime::try_new(8_404_993).expect("prime"),
            ring_dimension: D,
            rows: ROWS,
            cols: COLS,
        }
    }

    fn wide_key() -> SmallModulusMatrixKey {
        SmallModulusMatrixKey {
            prime: SmallCommitPrime::try_new(8_404_993).expect("prime"),
            ring_dimension: WIDE_D,
            rows: WIDE_ROWS,
            cols: WIDE_COLS,
        }
    }

    fn seed() -> AkitaSetupSeed {
        AkitaSetupSeed::shake128_paged_v1([11u8; 32])
    }

    fn scalar(value: u64) -> F {
        akita_types::small_modulus_field_element::<F>(value)
    }

    fn weights(count: usize, offset: u64) -> Vec<F> {
        (0..count)
            .map(|index| scalar(offset + 7 * index as u64))
            .collect()
    }

    /// `count` field elements from a 64-bit congruential sequence started at
    /// `start`.
    fn scattered_weights(count: usize, start: u64) -> Vec<F> {
        let mut state = start;
        (0..count)
            .map(|_| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                scalar(state)
            })
            .collect()
    }

    /// Coefficient-by-coefficient sum from the centered integers.
    fn oracle(matrix: &SmallModulusMatrix<F>, rows: &[F], columns: &[F], alpha: F) -> F {
        let key = matrix.key();
        let mut sum = F::zero();
        for (row, &row_weight) in rows.iter().enumerate() {
            for (column, &column_weight) in columns.iter().enumerate() {
                let mut power = F::one();
                for coefficient in 0..key.ring_dimension {
                    let index = (row * key.cols + column) * key.ring_dimension + coefficient;
                    let entry = matrix.centered()[index];
                    let magnitude = scalar(u64::from(entry.unsigned_abs()));
                    let value = if entry < 0 { -magnitude } else { magnitude };
                    sum += row_weight * column_weight * value * power;
                    power *= alpha;
                }
            }
        }
        sum
    }

    /// The scan of one group alone on `matrix`.
    fn scan_one(
        matrix: &SmallModulusMatrix<F>,
        rows: &[F],
        columns: &[F],
        alpha: F,
    ) -> Result<F, AkitaError> {
        let mut walks = SmallModulusWalks::new(alpha);
        walks.push(matrix, rows, columns)?;
        walks.evaluate()
    }

    #[test]
    fn centered_scan_matches_field_only_over_prime64_and_ext2() {
        type Base = Prime64Offset59;
        let compact = SmallModulusMatrix::<Base>::derive_centered_only(&seed(), wide_key())
            .expect("centered");
        let field =
            SmallModulusMatrix::<Base>::derive_field_only(&seed(), wide_key()).expect("field only");
        assert_eq!(compact.field().num_field_elements(), 0);
        assert!(field.centered().is_empty());
        assert!(compact.centered().iter().any(|&word| word < 0));
        assert!(compact.centered().iter().any(|&word| word > 0));
        let point = |n| Ext2::new(Base::from_u64(n), Base::from_u64(n + 1));
        let rows = [point(3), point(7)];
        let columns: Vec<_> = (0..WIDE_COLS).map(|i| point(i as u64 + 1)).collect();
        let scan = |matrix: &SmallModulusMatrix<Base>| {
            let mut walks = SmallModulusWalks::new(point(11));
            walks.push(matrix, &rows, &columns).expect("full width");
            walks.push(matrix, &rows, &columns[..3]).expect("prefix");
            walks.evaluate().expect("scan")
        };
        assert_eq!(scan(&compact), scan(&field));
    }

    #[test]
    fn changing_one_centered_word_changes_the_scan_by_its_weight() {
        let matrix = SmallModulusMatrix::<F>::derive_centered_only(&seed(), key()).expect("derive");
        let rows = weights(ROWS, 3);
        let columns = weights(COLS, 5);
        let mut changed = matrix.centered().to_vec();
        // Constant coefficient in the second ring. Change just the walk's
        // borrowed input, leaving the seed-derived matrix immutable.
        changed[D] += 1;
        let mut walks = SmallModulusWalks::new(scalar(17));
        walks.push(&matrix, &rows, &columns).expect("push");
        let honest = walks.evaluate().expect("honest");
        walks.walks[0].flat = Entries::Centered(&changed);
        let altered = walks.evaluate().expect("altered");
        assert_ne!(altered, honest);
        assert_eq!(altered - honest, rows[0] * columns[1]);
    }

    #[test]
    fn rows_match_the_integer_oracle_on_full_and_leading_columns() {
        let matrix = SmallModulusMatrix::<F>::derive(&seed(), key()).expect("derive");
        let alpha = scalar(1_000_003);
        let rows = weights(ROWS, 3);
        for used in [COLS, COLS - 2, 0] {
            let columns = weights(used, 5);
            let got = scan_one(&matrix, &rows, &columns, alpha).expect("scan");
            assert_eq!(
                got,
                oracle(&matrix, &rows, &columns, alpha),
                "columns={used}"
            );
        }
    }

    #[test]
    fn a_matrix_derived_under_another_label_changes_the_sum() {
        let matrix = SmallModulusMatrix::<F>::derive(&seed(), key()).expect("derive");
        let other = SmallModulusMatrix::<F>::derive_with_domain_for_test(
            &seed(),
            key(),
            b"akita/commitment/another-residue-stream",
        )
        .expect("derive under another label");
        let alpha = scalar(1_000_003);
        let rows = weights(ROWS, 3);
        let columns = weights(COLS, 5);
        let honest = scan_one(&matrix, &rows, &columns, alpha).expect("scan");
        let foreign = scan_one(&other, &rows, &columns, alpha).expect("scan");
        assert_ne!(honest, foreign);
    }

    #[test]
    fn degree_1024_refuses_malformed_storage_and_weights() {
        let alpha = scalar(9);
        for cols in [512, 2048] {
            let key = SmallModulusMatrixKey::new(wide_key().prime, 1024, 2, cols);
            let matrix = SmallModulusMatrix::<F>::derive_centered_only(&seed(), key).unwrap();
            let words = matrix.centered();
            let total = 2 * cols * 1024;
            assert!(Entries::<F>::stored(&[], &words[1..], total).is_none());
            assert!(Entries::<F>::stored(&[], words, total - 1).is_none());
            assert!(Entries::stored(&[F::one()], words, total).is_none());
            for (rows, width) in [(1, cols), (2, cols + 1)] {
                assert!(matches!(
                    scan_one(&matrix, &weights(rows, 3), &weights(width, 5), alpha),
                    Err(AkitaError::InvalidSetup(_))
                ));
            }
        }
    }

    #[test]
    fn weights_that_do_not_fit_the_matrix_are_refused() {
        let matrix = SmallModulusMatrix::<F>::derive(&seed(), key()).expect("derive");
        let alpha = scalar(9);
        let too_few_rows = weights(ROWS - 1, 3);
        let too_many_columns = weights(COLS + 1, 5);
        assert!(matches!(
            scan_one(&matrix, &too_few_rows, &weights(COLS, 5), alpha),
            Err(AkitaError::InvalidSetup(_))
        ));
        assert!(matches!(
            scan_one(&matrix, &weights(ROWS, 3), &too_many_columns, alpha),
            Err(AkitaError::InvalidSetup(_))
        ));
    }

    #[test]
    fn groups_on_two_matrices_match_the_sum_of_their_oracles() {
        let wide = SmallModulusMatrix::<F>::derive(&seed(), wide_key()).expect("derive wide");
        let narrow = SmallModulusMatrix::<F>::derive(&seed(), key()).expect("derive narrow");
        let alpha = scalar(1_000_003);
        // Three groups on the wide matrix: every column, one column past the
        // first job, and a few leading columns.
        let wide_rows = [
            scattered_weights(WIDE_ROWS, 1),
            scattered_weights(WIDE_ROWS, 2),
            scattered_weights(WIDE_ROWS, 3),
        ];
        let wide_columns = [
            scattered_weights(WIDE_COLS, 4),
            scattered_weights(WIDE_COLS - 3, 5),
            scattered_weights(3, 6),
        ];
        let narrow_rows = [scattered_weights(ROWS, 7), scattered_weights(ROWS, 8)];
        let narrow_columns = [scattered_weights(COLS, 9), scattered_weights(COLS - 2, 10)];

        let mut walks = SmallModulusWalks::new(alpha);
        walks
            .push(&wide, &wide_rows[0], &wide_columns[0])
            .expect("wide group 0");
        walks
            .push(&narrow, &narrow_rows[0], &narrow_columns[0])
            .expect("narrow group 0");
        walks
            .push(&wide, &wide_rows[1], &wide_columns[1])
            .expect("wide group 1");
        walks
            .push(&narrow, &narrow_rows[1], &narrow_columns[1])
            .expect("narrow group 1");
        walks
            .push(&wide, &wide_rows[2], &wide_columns[2])
            .expect("wide group 2");
        assert_eq!(walks.walks.len(), 2, "one walk a matrix");

        let mut expected = F::zero();
        for (rows, columns) in wide_rows.iter().zip(&wide_columns) {
            expected += oracle(&wide, rows, columns, alpha);
        }
        for (rows, columns) in narrow_rows.iter().zip(&narrow_columns) {
            expected += oracle(&narrow, rows, columns, alpha);
        }
        assert_eq!(walks.evaluate().expect("scan"), expected);
    }

    #[test]
    fn one_group_alone_on_a_matrix_of_two_jobs_matches_the_oracle() {
        let wide = SmallModulusMatrix::<F>::derive(&seed(), wide_key()).expect("derive wide");
        let alpha = scalar(77_777);
        let rows = scattered_weights(WIDE_ROWS, 21);
        let columns = scattered_weights(WIDE_COLS, 22);
        let got = scan_one(&wide, &rows, &columns, alpha).expect("scan");
        assert_eq!(got, oracle(&wide, &rows, &columns, alpha));
    }

    #[test]
    fn a_group_of_zero_weights_adds_nothing() {
        let matrix = SmallModulusMatrix::<F>::derive(&seed(), key()).expect("derive");
        let alpha = scalar(1_000_003);
        let zero_rows = vec![F::zero(); ROWS];
        let zero_columns = vec![F::zero(); COLS];
        let alone = scan_one(&matrix, &zero_rows, &zero_columns, alpha).expect("scan");
        assert_eq!(alone, F::zero());

        let rows = scattered_weights(ROWS, 31);
        let columns = scattered_weights(COLS, 32);
        let other_rows = scattered_weights(ROWS, 33);
        let other_columns = scattered_weights(COLS - 1, 34);
        let mut walks = SmallModulusWalks::new(alpha);
        walks.push(&matrix, &rows, &columns).expect("first group");
        walks
            .push(&matrix, &zero_rows, &zero_columns)
            .expect("zero group");
        walks
            .push(&matrix, &other_rows, &other_columns)
            .expect("last group");
        assert_eq!(walks.walks.len(), 1);
        let expected = oracle(&matrix, &rows, &columns, alpha)
            + oracle(&matrix, &other_rows, &other_columns, alpha);
        assert_eq!(walks.evaluate().expect("scan"), expected);
    }

    #[test]
    fn groups_whose_weights_cancel_sum_to_zero() {
        let matrix = SmallModulusMatrix::<F>::derive(&seed(), key()).expect("derive");
        let alpha = scalar(1_000_003);
        let rows = scattered_weights(ROWS, 41);
        let columns = scattered_weights(COLS, 42);
        let negated: Vec<F> = columns.iter().map(|&weight| -weight).collect();
        let mut walks = SmallModulusWalks::new(alpha);
        walks.push(&matrix, &rows, &columns).expect("group");
        walks.push(&matrix, &rows, &negated).expect("negated group");
        assert_eq!(walks.evaluate().expect("scan"), F::zero());
        assert_ne!(oracle(&matrix, &rows, &columns, alpha), F::zero());
    }

    #[test]
    fn a_later_group_is_checked_against_the_matrix_it_shares() {
        let matrix = SmallModulusMatrix::<F>::derive(&seed(), key()).expect("derive");
        let rows = weights(ROWS, 3);
        let columns = weights(COLS, 5);
        let too_few_rows = weights(ROWS - 1, 3);
        let too_many_columns = weights(COLS + 1, 5);
        let mut walks = SmallModulusWalks::new(scalar(9));
        walks.push(&matrix, &rows, &columns).expect("first group");
        assert!(matches!(
            walks.push(&matrix, &too_few_rows, &columns),
            Err(AkitaError::InvalidSetup(_))
        ));
        assert!(matches!(
            walks.push(&matrix, &rows, &too_many_columns),
            Err(AkitaError::InvalidSetup(_))
        ));
    }

    #[test]
    fn matrices_of_one_key_under_two_labels_are_walked_apart() {
        let matrix = SmallModulusMatrix::<F>::derive(&seed(), key()).expect("derive");
        let other = SmallModulusMatrix::<F>::derive_with_domain_for_test(
            &seed(),
            key(),
            b"akita/commitment/another-residue-stream",
        )
        .expect("derive under another label");
        let alpha = scalar(1_000_003);
        let rows = scattered_weights(ROWS, 51);
        let columns = scattered_weights(COLS, 52);
        let mut walks = SmallModulusWalks::new(alpha);
        walks.push(&matrix, &rows, &columns).expect("library label");
        walks.push(&other, &rows, &columns).expect("other label");
        assert_eq!(walks.walks.len(), 2);
        let expected =
            oracle(&matrix, &rows, &columns, alpha) + oracle(&other, &rows, &columns, alpha);
        assert_eq!(walks.evaluate().expect("scan"), expected);
    }

    #[test]
    fn stacked_compact_scan_matches_materialized_sum() {
        use jolt_field::Prime64Offset59 as Base;

        type Challenge = Ext2<Base>;
        let key = SmallModulusMatrixKey::new(wide_key().prime, 1024, 2, 2048);
        let compact = SmallModulusMatrix::<Base>::derive_centered_only(&seed(), key).unwrap();
        let materialized = SmallModulusMatrix::<Base>::derive_field_only(&seed(), key).unwrap();
        assert_eq!(compact.centered().len(), 4_194_304);
        assert_eq!(compact.field().num_field_elements(), 0);
        let coefficients = materialized.field().as_field_slice();
        assert_eq!(coefficients.len(), compact.centered().len());
        let weight = |i: u64| Challenge::new(Base::from_u64(3 + 2 * i), Base::from_u64(5 + 3 * i));
        let alpha = weight(1_000_003);
        let rows = [weight(17), weight(31)];
        let columns: Vec<_> = (0..key.cols).map(|i| weight(i as u64)).collect();
        let mut expected = Challenge::zero();
        for (i, ring) in coefficients.chunks_exact(key.ring_dimension).enumerate() {
            let value = ring.iter().rev().fold(Challenge::zero(), |acc, &x| {
                acc * alpha + Challenge::new(x, Base::zero())
            });
            expected += rows[i / key.cols] * columns[i % key.cols] * value;
        }
        let mut walks = SmallModulusWalks::new(alpha);
        walks.push(&compact, &rows, &columns).unwrap();
        assert_eq!(walks.evaluate().unwrap(), expected);

        // The unreduced product accumulator of the quadratic extension of the
        // 64-bit field has room for more than 2^62 terms. Exercise the actual
        // compact loop on one ring, first at alpha = -1 - u with u^2 = 2.
        let key = SmallModulusMatrixKey::new(key.prime, 1024, 1, 1);
        let single = SmallModulusMatrix::<Base>::derive_centered_only(&seed(), key).unwrap();
        let words = [-4_202_496; 1024]; // -(q - 1) / 2
        let unit = [Challenge::one()];
        let large = Challenge::new(-Base::one(), -Base::one());
        let mut walk = SmallModulusWalks::new(large);
        walk.push(&single, &unit, &unit).unwrap();
        walk.walks[0].flat = Entries::Centered(&words);

        // Exact integer reference, independent of field arithmetic. Keep each 138-bit
        // sum as two u128 limbs. Reduce once using 2^128 = 59^2 (mod p).
        const P: u128 = (1u128 << 64) - 59;
        for maximal in [false, true] {
            // A geometric sequence starts at one. Stress both coordinates further
            // by setting every power slot to the largest canonical residues.
            if maximal {
                walk.walks[0].powers.fill(large);
            }
            let mut sums = [(0u128, 0u128); 2];
            let (mut x, mut y) = (1u128, 0u128);
            for _ in 0..1024 {
                let powers = if maximal { [P - 1; 2] } else { [x, y] };
                for ((lo, hi), power) in sums.iter_mut().zip(powers) {
                    let (next, carry) = lo.overflowing_add(power * (P - 4_202_496));
                    *lo = next;
                    *hi += u128::from(carry);
                }
                (x, y) = ((3 * P - x - 2 * y) % P, (2 * P - x - y) % P);
            }
            let [a, b] = sums.map(|(lo, hi)| {
                assert!(hi > 0);
                Base::from_u64(u64::try_from((lo % P + hi * 59 * 59) % P).unwrap())
            });
            assert_eq!(walk.evaluate().unwrap(), Challenge::new(a, b));
        }
    }

    #[test]
    fn degree_1024_scan_matches_materialized_sum() {
        use jolt_field::{Ext2, Prime64Offset59 as Base, Ring};

        type Challenge = Ext2<Base>;
        let key = SmallModulusMatrixKey::new(wide_key().prime, 1024, 2, 512);
        let matrix = SmallModulusMatrix::<Base>::derive(&seed(), key).unwrap();
        let compact = SmallModulusMatrix::<Base>::derive_centered_only(&seed(), key).unwrap();
        let field = SmallModulusMatrix::<Base>::derive_field_only(&seed(), key).unwrap();
        let stream = SmallModulusMatrix::<Base>::deferred(&seed(), key).unwrap();
        assert_eq!(matrix.centered().len(), 1_048_576);
        let weight = |i: u64| Challenge::new(Base::from_u64(3 + 2 * i), Base::from_u64(5 + 3 * i));
        let alpha = weight(1_000_003);
        let rows = [weight(17), weight(31)];
        let columns: Vec<_> = (0..key.cols).map(|i| weight(i as u64)).collect();
        let mut expected = Challenge::zero();
        for (index, ring) in matrix
            .centered()
            .chunks_exact(key.ring_dimension)
            .enumerate()
        {
            let value = ring
                .iter()
                .rev()
                .fold(Challenge::zero(), |acc, &coefficient| {
                    acc * alpha
                        + Challenge::new(Base::from_i64(i64::from(coefficient)), Base::zero())
                });
            expected += value * rows[index / key.cols] * columns[index % key.cols];
        }
        for source in [&matrix, &compact, &field, &stream] {
            let mut walks = SmallModulusWalks::new(alpha);
            walks.push(source, &rows, &columns).unwrap();
            assert_eq!(walks.evaluate().unwrap(), expected);
        }
    }

    #[test]
    fn streaming_small_modulus_scan_matches_materialized_and_oracle() {
        let wide_mat = SmallModulusMatrix::<F>::derive(&seed(), wide_key()).expect("derive wide");
        let wide_stream =
            SmallModulusMatrix::<F>::deferred(&seed(), wide_key()).expect("deferred wide");
        let narrow_mat = SmallModulusMatrix::<F>::derive(&seed(), key()).expect("derive narrow");
        let narrow_stream =
            SmallModulusMatrix::<F>::deferred(&seed(), key()).expect("deferred narrow");
        assert!(wide_stream.is_streaming());
        assert!(wide_stream.centered().is_empty());
        assert_eq!(wide_stream.field().num_field_elements(), 0);

        let alpha = scalar(1_000_003);
        let wide_rows = [
            scattered_weights(WIDE_ROWS, 101),
            scattered_weights(WIDE_ROWS, 102),
            scattered_weights(WIDE_ROWS, 103),
        ];
        let wide_columns = [
            scattered_weights(WIDE_COLS, 104),
            scattered_weights(WIDE_COLS - 3, 105),
            scattered_weights(3, 106),
        ];
        let narrow_rows = [scattered_weights(ROWS, 107), scattered_weights(ROWS, 108)];
        let narrow_columns = [
            scattered_weights(COLS, 109),
            scattered_weights(COLS - 2, 110),
        ];

        let mut mat_walks = SmallModulusWalks::new(alpha);
        let mut stream_walks = SmallModulusWalks::new(alpha);
        for (rows, cols) in wide_rows.iter().zip(&wide_columns) {
            mat_walks.push(&wide_mat, rows, cols).expect("mat wide");
            stream_walks
                .push(&wide_stream, rows, cols)
                .expect("stream wide");
        }
        for (rows, cols) in narrow_rows.iter().zip(&narrow_columns) {
            mat_walks.push(&narrow_mat, rows, cols).expect("mat narrow");
            stream_walks
                .push(&narrow_stream, rows, cols)
                .expect("stream narrow");
        }
        assert_eq!(stream_walks.walks.len(), 2, "one streaming walk per matrix");

        let mut expected = F::zero();
        for (rows, cols) in wide_rows.iter().zip(&wide_columns) {
            expected += oracle(&wide_mat, rows, cols, alpha);
        }
        for (rows, cols) in narrow_rows.iter().zip(&narrow_columns) {
            expected += oracle(&narrow_mat, rows, cols, alpha);
        }
        assert_eq!(mat_walks.evaluate().expect("materialized"), expected);
        assert_eq!(stream_walks.evaluate().expect("streaming"), expected);

        // Zero columns on a streaming matrix contributes zero.
        let empty_cols: &[F] = &[];
        assert_eq!(
            scan_one(&wide_stream, &wide_rows[0], empty_cols, alpha).expect("empty cols"),
            F::zero()
        );
    }
}
