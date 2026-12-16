//! Public matrix of a small-modulus commitment group.
//!
//! A group whose inner commitment is taken modulo a small prime uses its own
//! public matrix of residues modulo that prime. The residues come from the
//! setup seed through a stream that is separated from the public field stream
//! by its domain label. The stream also absorbs the prime, the ring dimension
//! and the shape of the matrix, so the matrix depends on the seed and its key
//! only, and matrices of different keys come from different streams.

use super::{AkitaSetupSeed, SetupSeedXofReader};
use akita_error::AkitaError;
use akita_params::sis::SmallModulusMatrixKey;
use akita_params::FlatMatrix;
#[allow(unused_imports)]
use jolt_field::solinas::parallel::*;
use jolt_field::{CanonicalEncoding, Field};
/// Exclusive upper bound on a commitment modulus accepted by the derivation.
const MODULUS_LIMIT: u64 = 1 << 30;
/// Stream bytes of one candidate residue.
const CANDIDATE_BYTES: usize = 4;
/// Most candidates one read takes from the stream. Their bytes are at most four
/// SHAKE128 output blocks.
const CANDIDATES_PER_READ: usize = 4 * 168 / CANDIDATE_BYTES;

/// Constants for a validated odd modulus in [3, 2^30). Computed once per
/// scalar page or SIMD batch, including the scalar tails of vector lanes.
#[derive(Clone, Copy)]
pub(super) struct ResidueSampler {
    pub(super) modulus: u32,
    pub(super) half: u32,
    pub(super) mask: u32,
    pub(super) wide: bool,
    pub(super) k: u32,
    pub(super) limit: u32,
}

impl ResidueSampler {
    pub(super) fn new(modulus: u64, wide: bool) -> Self {
        // An odd prime never divides 2^32, so k*q fits in a u32.
        let k = ((1u64 << 32) / modulus) as u32;
        let modulus = modulus as u32;
        Self {
            modulus,
            wide,
            half: (modulus - 1) / 2,
            mask: (1u32 << (u32::BITS - modulus.leading_zeros())) - 1,
            k,
            limit: k * modulus,
        }
    }

    /// Only the accepted prefix of a compaction buffer is ever consumed.
    #[inline]
    pub(super) fn sample(self, x: u32) -> (i32, bool) {
        let (c, accept) = if !self.wide {
            let c = x & self.mask;
            (c, c < self.modulus)
        } else {
            // 0 <= x/q - x*k/2^32 < 1, so the high product is at most
            // one short of the quotient. This also holds for discarded x.
            let quotient = ((u64::from(x) * u64::from(self.k)) >> 32) as u32;
            let r = x - quotient * self.modulus;
            let c = r - if r >= self.modulus { self.modulus } else { 0 };
            (c, x < self.limit)
        };
        let offset = if c > self.half { self.modulus } else { 0 };
        let centered = c as i32 - offset as i32;
        (centered, accept)
    }
}

/// The field element equal to the integer `value`.
///
/// The value is assembled from the field's one by doubling and adding, so the
/// result is the residue of `value` modulo the field characteristic.
#[must_use]
pub fn small_modulus_field_element<F: Field>(value: u64) -> F {
    let mut result = F::zero();
    let mut power = F::one();
    let mut rest = value;
    while rest != 0 {
        if rest & 1 == 1 {
            result += power;
        }
        power += power;
        rest >>= 1;
    }
    result
}

/// Public matrix of one small-modulus group.
///
/// The entries are the centered representatives of uniform residues modulo
/// the key's prime, in row-major order: entry `(row, column, coefficient)` is
/// at index `(row * cols + column) * ring_dimension + coefficient`. Provers
/// also hold the entries as field elements for the relation rows. A verifier
/// can keep just the centered words and lift them in the scan.
///
/// The matrix records the setup seed it was derived from and whether its
/// stream carries the library's domain label. Every value of this type comes
/// from a derivation, so the entries are a function of the key, the recorded
/// seed and the label. Two matrices are equal when their keys, entries,
/// recorded seeds and label records are equal.
///
/// The matrix is never serialized. A loaded setup derives it again from its
/// seed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SmallModulusMatrix<F: Field> {
    key: SmallModulusMatrixKey,
    centered: Vec<i32>,
    field: FlatMatrix<F>,
    /// Seed of the residue stream the entries were read from.
    seed: AkitaSetupSeed,
    /// Whether the stream carries the domain of its seed.
    library_domain: bool,
    /// Whether entries are derived on demand page by page during verification
    /// instead of stored in memory.
    streaming: bool,
}

impl<F: Field + CanonicalEncoding> SmallModulusMatrix<F> {
    /// Derive the matrix of `key` from the setup seed.
    ///
    /// The residues are the first `rows * cols * ring_dimension` values of the
    /// residue stream of the key. The stream absorbs the prime, the ring
    /// dimension, the rows and the columns, so two keys that differ in any
    /// field read different streams and neither matrix is a part of the other.
    ///
    /// # Errors
    ///
    /// Returns an error if the modulus is even, below 3 or not below
    /// $2^{30}$, if a dimension of the key is zero, or if the entry count
    /// overflows.
    pub fn derive(seed: &AkitaSetupSeed, key: SmallModulusMatrixKey) -> Result<Self, AkitaError> {
        Self::derive_with_domain::<true>(seed, key, seed.derivation.residue_domain())
    }

    /// Derive only the centered words for a verifier. [`Self::field`] is empty.
    ///
    /// # Errors
    ///
    /// As [`Self::derive`].
    pub fn derive_centered_only(
        seed: &AkitaSetupSeed,
        key: SmallModulusMatrixKey,
    ) -> Result<Self, AkitaError> {
        Self::derive_with_domain::<false>(seed, key, seed.derivation.residue_domain())
    }

    /// Derive the field-element form of `key` from the setup seed without
    /// storing centered `i32` residues.
    ///
    /// Every element of [`Self::field`] is bit-for-bit identical to
    /// [`Self::derive`]. Used when a streaming scan needs contiguous field rows.
    ///
    /// # Errors
    ///
    /// As [`Self::derive`].
    pub fn derive_field_only(
        seed: &AkitaSetupSeed,
        key: SmallModulusMatrixKey,
    ) -> Result<Self, AkitaError> {
        Self::derive_field_only_with_domain(seed, key, seed.derivation.residue_domain())
    }

    /// Construct a streaming verifier descriptor for `key` under `seed` without
    /// allocating or materializing any entries.
    ///
    /// The verifier scan derives each page batch on the fly via
    /// [`Self::fill_field_pages_into`], consumes it directly into the weighted
    /// row accumulator, and discards the scratch buffer. Every entry is
    /// bit-for-bit identical to [`Self::derive_field_only`] and [`Self::derive`].
    ///
    /// # Errors
    ///
    /// As [`Self::derive`].
    pub fn deferred(seed: &AkitaSetupSeed, key: SmallModulusMatrixKey) -> Result<Self, AkitaError> {
        let _ = validate_small_modulus_key(key)?;
        Ok(Self {
            key,
            centered: Vec::new(),
            field: FlatMatrix::from_flat_data(Vec::new()),
            seed: seed.clone(),
            library_domain: true,
            streaming: true,
        })
    }

    /// Derive consecutive field-element pages starting at `start_page` into
    /// `out` using the library residue stream of `self.seed()` and `self.key()`.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidSetup`] if this matrix does not carry the
    /// library domain label or its key is malformed.
    pub fn fill_field_pages_into(
        &self,
        start_page: usize,
        out: &mut [F],
    ) -> Result<(), AkitaError> {
        if !self.library_domain {
            return Err(AkitaError::InvalidSetup(
                "streaming small-modulus matrix must carry the library domain label".into(),
            ));
        }
        let (modulus, _entries) = validate_small_modulus_key(self.key)?;
        if out.is_empty() {
            return Ok(());
        }
        let page_residues = self.seed.derivation.page_field_elements();
        let batch_width = super::keccak_simd::simd_batch_width();
        if batch_width > 1 && out.len() > page_residues {
            let prefix = build_residue_prefix(
                &self.seed,
                self.seed.derivation.residue_domain(),
                &self.key,
                page_residues,
            );
            for (batch_idx, batch_field) in out.chunks_mut(batch_width * page_residues).enumerate()
            {
                let page_base = start_page + batch_idx * batch_width;
                if !super::keccak_simd::try_fill_residue_field_pages(
                    self.seed.derivation,
                    &prefix,
                    page_residues,
                    modulus,
                    page_base,
                    batch_field,
                ) {
                    for (local_page, page) in batch_field.chunks_mut(page_residues).enumerate() {
                        fill_residue_page_field_scalar(
                            &self.seed,
                            self.seed.derivation.residue_domain(),
                            &self.key,
                            page_base + local_page,
                            page,
                        );
                    }
                }
            }
        } else {
            for (local_page, page) in out.chunks_mut(page_residues).enumerate() {
                fill_residue_page_field_scalar(
                    &self.seed,
                    self.seed.derivation.residue_domain(),
                    &self.key,
                    start_page + local_page,
                    page,
                );
            }
        }
        Ok(())
    }

    /// Derive the matrix of `key` under another domain label, for tests that
    /// present a verifier with a matrix it would not derive itself.
    ///
    /// The result records `seed` and the fact that its label is not the
    /// library's, so [`Self::is_derived_from`] is false for every seed unless
    /// `domain` is the library's label.
    ///
    /// # Errors
    ///
    /// As [`Self::derive`].
    #[cfg(any(test, feature = "test-support"))]
    pub fn derive_with_domain_for_test(
        seed: &AkitaSetupSeed,
        key: SmallModulusMatrixKey,
        domain: &[u8],
    ) -> Result<Self, AkitaError> {
        Self::derive_with_domain::<true>(seed, key, domain)
    }

    fn derive_with_domain<const WITH_FIELD: bool>(
        seed: &AkitaSetupSeed,
        key: SmallModulusMatrixKey,
        domain: &[u8],
    ) -> Result<Self, AkitaError> {
        let (modulus, entries) = validate_small_modulus_key(key)?;
        let page_residues = seed.derivation.page_field_elements();
        let mut centered = vec![0i32; entries];
        let mut field = if WITH_FIELD {
            vec![F::zero(); entries]
        } else {
            Vec::new()
        };
        let batch_width = super::keccak_simd::simd_batch_width();
        let batch_size = batch_width * page_residues;
        let prefix = (batch_width > 1 && entries > page_residues)
            .then(|| build_residue_prefix(seed, domain, &key, page_residues));
        let fill = |index: usize, batch: &mut [i32]| {
            let start = index * batch_width;
            if let Some(prefix) = &prefix {
                if super::keccak_simd::try_fill_residue_pages(
                    seed.derivation,
                    prefix,
                    page_residues,
                    modulus,
                    start,
                    batch,
                ) {
                    return;
                }
            }
            for (offset, page) in batch.chunks_mut(page_residues).enumerate() {
                fill_residue_page_scalar(seed, domain, &key, start + offset, page);
            }
        };
        let batches = cfg_chunks_mut!(centered, batch_size).enumerate();
        if WITH_FIELD {
            batches.zip(cfg_chunks_mut!(field, batch_size)).for_each(
                |((index, batch), elements)| {
                    fill(index, batch);
                    for (element, &entry) in elements.iter_mut().zip(batch.iter()) {
                        *element = F::from_i64(i64::from(entry));
                    }
                },
            );
        } else {
            batches.for_each(|(index, batch)| fill(index, batch));
        }
        Ok(Self {
            key,
            centered,
            field: FlatMatrix::from_flat_data(field),
            seed: seed.clone(),
            library_domain: domain == seed.derivation.residue_domain(),
            streaming: false,
        })
    }

    fn derive_field_only_with_domain(
        seed: &AkitaSetupSeed,
        key: SmallModulusMatrixKey,
        domain: &[u8],
    ) -> Result<Self, AkitaError> {
        let (modulus, entries) = validate_small_modulus_key(key)?;
        let page_residues = seed.derivation.page_field_elements();
        let mut field = vec![F::zero(); entries];
        let batch_width = super::keccak_simd::simd_batch_width();
        if batch_width > 1 && entries > page_residues {
            let prefix = build_residue_prefix(seed, domain, &key, page_residues);

            cfg_chunks_mut!(field, batch_width * page_residues)
                .enumerate()
                .for_each(|(batch_index, batch_field)| {
                    let start_page = batch_index * batch_width;
                    if !super::keccak_simd::try_fill_residue_field_pages(
                        seed.derivation,
                        &prefix,
                        page_residues,
                        modulus,
                        start_page,
                        batch_field,
                    ) {
                        for (local_page, page) in batch_field.chunks_mut(page_residues).enumerate()
                        {
                            fill_residue_page_field_scalar(
                                seed,
                                domain,
                                &key,
                                start_page + local_page,
                                page,
                            );
                        }
                    }
                });
        } else {
            cfg_chunks_mut!(field, page_residues)
                .enumerate()
                .for_each(|(page_index, elements)| {
                    fill_residue_page_field_scalar(seed, domain, &key, page_index, elements);
                });
        }
        Ok(Self {
            key,
            centered: Vec::new(),
            field: FlatMatrix::from_flat_data(field),
            seed: seed.clone(),
            library_domain: domain == seed.derivation.residue_domain(),
            streaming: false,
        })
    }

    /// Whether this matrix equals the one derived from `seed` for its key.
    ///
    /// A stored matrix is derived in the same representation and compared
    /// entry by entry. [`Self::is_derived_from`] uses only the seed and label.
    ///
    /// # Errors
    ///
    /// As [`Self::derive`].
    pub fn matches_seed(&self, seed: &AkitaSetupSeed) -> Result<bool, AkitaError> {
        if self.streaming {
            let _ = validate_small_modulus_key(self.key)?;
            Ok(self.library_domain && self.seed == *seed)
        } else if self.centered.is_empty() {
            Ok(*self == Self::derive_field_only(seed, self.key)?)
        } else if self.field.num_field_elements() == 0 {
            Ok(*self == Self::derive_centered_only(seed, self.key)?)
        } else {
            Ok(*self == Self::derive(seed, self.key)?)
        }
    }
}

impl<F: Field> SmallModulusMatrix<F> {
    /// Prime, ring dimension and shape of this matrix.
    #[must_use]
    pub fn key(&self) -> SmallModulusMatrixKey {
        self.key
    }

    /// Entries as centered residues, each of absolute value at most half the
    /// prime rounded down, in row-major order. Empty for field-only and
    /// streaming matrices.
    #[must_use]
    pub fn centered(&self) -> &[i32] {
        &self.centered
    }

    /// Whether this matrix retains centered `i32` residues.
    #[must_use]
    pub fn has_centered(&self) -> bool {
        !self.centered.is_empty()
    }

    /// Whether this matrix derives its field entries page by page during
    /// verification instead of holding them in memory.
    #[must_use]
    pub fn is_streaming(&self) -> bool {
        self.streaming
    }

    /// The same entries as field elements, in the same order. Empty for
    /// centered-only and streaming matrices.
    #[must_use]
    pub fn field(&self) -> &FlatMatrix<F> {
        &self.field
    }

    /// The setup seed whose residue stream the entries were read from.
    #[must_use]
    pub fn seed(&self) -> &AkitaSetupSeed {
        &self.seed
    }

    /// Whether this is the matrix that [`Self::derive`] returns for `seed`
    /// and this matrix's key: the recorded seed equals `seed` and the stream
    /// carries the library's domain label. No entry is derived or compared.
    #[must_use]
    pub fn is_derived_from(&self, seed: &AkitaSetupSeed) -> bool {
        self.library_domain && self.seed == *seed
    }
}

fn validate_small_modulus_key(key: SmallModulusMatrixKey) -> Result<(u64, usize), AkitaError> {
    let modulus = u64::from(key.prime.modulus());
    if modulus < 3 || modulus & 1 == 0 || modulus >= MODULUS_LIMIT {
        return Err(AkitaError::InvalidSetup(
            "small commitment modulus must be odd, at least 3 and below 2^30".into(),
        ));
    }
    if key.ring_dimension == 0 || key.rows == 0 || key.cols == 0 {
        return Err(AkitaError::InvalidSetup(
            "small-modulus matrix key has a zero dimension".into(),
        ));
    }
    let entries = key
        .rows
        .checked_mul(key.cols)
        .and_then(|rings| rings.checked_mul(key.ring_dimension))
        .ok_or_else(|| AkitaError::InvalidSetup("small-modulus matrix size overflow".into()))?;
    Ok((modulus, entries))
}

fn build_residue_prefix(
    seed: &AkitaSetupSeed,
    domain: &[u8],
    key: &SmallModulusMatrixKey,
    page_residues: usize,
) -> Vec<u8> {
    let modulus = u64::from(key.prime.modulus());
    let mut prefix = Vec::with_capacity(384);
    super::keccak_simd::push_len_prefixed(&mut prefix, b"domain", domain);
    let derivation_tag = seed.derivation.residue_tag();
    super::keccak_simd::push_len_prefixed(&mut prefix, b"derivation", derivation_tag);
    super::keccak_simd::push_len_prefixed(
        &mut prefix,
        b"page_field_elements",
        &(page_residues as u64).to_le_bytes(),
    );
    super::keccak_simd::push_len_prefixed(&mut prefix, b"seed", &seed.seed);
    super::keccak_simd::push_len_prefixed(&mut prefix, b"modulus", &modulus.to_le_bytes());
    super::keccak_simd::push_len_prefixed(
        &mut prefix,
        b"ring_dimension",
        &(key.ring_dimension as u64).to_le_bytes(),
    );
    super::keccak_simd::push_len_prefixed(&mut prefix, b"rows", &(key.rows as u64).to_le_bytes());
    super::keccak_simd::push_len_prefixed(&mut prefix, b"cols", &(key.cols as u64).to_le_bytes());
    super::keccak_simd::push_page_prefix(&mut prefix);
    prefix
}

/// Fill one page of field elements directly from centered residues without
/// allocating a page-sized `Vec<i32>`, using branchless compaction.
pub(super) fn fill_residue_page_field_scalar<F: Field + CanonicalEncoding>(
    seed: &AkitaSetupSeed,
    domain: &[u8],
    key: &SmallModulusMatrixKey,
    page_index: usize,
    page: &mut [F],
) {
    let sampler = ResidueSampler::new(u64::from(key.prime.modulus()), seed.derivation.wide());
    let mut reader = residue_page_reader(seed, domain, key, page_index);
    let mut block = [0u8; CANDIDATES_PER_READ * CANDIDATE_BYTES];
    let mut compacted = [0i32; CANDIDATES_PER_READ];
    let mut filled = 0;
    while filled < page.len() {
        let candidates = (page.len() - filled).min(CANDIDATES_PER_READ);
        let bytes = &mut block[..candidates * CANDIDATE_BYTES];
        reader.read(bytes);
        let mut accepted = 0usize;
        for chunk in bytes.chunks_exact(CANDIDATE_BYTES) {
            let word = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            let (entry, accept) = sampler.sample(word);
            compacted[accepted] = entry;
            accepted += usize::from(accept);
        }
        for (slot, &entry) in page[filled..filled + accepted]
            .iter_mut()
            .zip(&compacted[..accepted])
        {
            *slot = F::from_i64(i64::from(entry));
        }
        filled += accepted;
    }
}

/// Fill one page of centered residues.
///
/// Each attempt consumes four little-endian bytes. The default masks to
/// the modulus bit length and accepts below the modulus. Wide rejection
/// accepts below k*q and reduces modulo q. Both center after acceptance.
///
/// The stream is read several candidates at a time. Every entry still to
/// fill takes at least one candidate, so a read of at most that many
/// candidates takes no byte beyond the last candidate the page examines, and
/// the page holds the residues of a reading of one candidate at a time.
pub(super) fn fill_residue_page_scalar(
    seed: &AkitaSetupSeed,
    domain: &[u8],
    key: &SmallModulusMatrixKey,
    page_index: usize,
    page: &mut [i32],
) {
    let sampler = ResidueSampler::new(u64::from(key.prime.modulus()), seed.derivation.wide());
    let mut reader = residue_page_reader(seed, domain, key, page_index);
    let mut block = [0u8; CANDIDATES_PER_READ * CANDIDATE_BYTES];
    let mut filled = 0;
    while filled < page.len() {
        let candidates = (page.len() - filled).min(CANDIDATES_PER_READ);
        let bytes = &mut block[..candidates * CANDIDATE_BYTES];
        reader.read(bytes);
        // At most `candidates` residues are accepted here, so `filled` stays
        // below the page length at every store.
        for chunk in bytes.chunks_exact(CANDIDATE_BYTES) {
            let word = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            let (entry, accept) = sampler.sample(word);
            if accept {
                page[filled] = entry;
                filled += 1;
            }
        }
    }
}

/// Reader of one page of the residue stream of `key`.
///
/// The input names every field of the key, each as an eight-byte
/// little-endian integer, so the stream is a function of the seed, the label
/// and the whole key, and keys that differ in the prime, the ring dimension,
/// the rows or the columns read independent streams.
fn residue_page_reader(
    seed: &AkitaSetupSeed,
    domain: &[u8],
    key: &SmallModulusMatrixKey,
    page_index: usize,
) -> SetupSeedXofReader {
    let prefix = build_residue_prefix(seed, domain, key, seed.derivation.page_field_elements());
    SetupSeedXofReader::new(seed.derivation, &prefix, page_index)
}

#[cfg(test)]
mod tests {
    use super::*;
    use akita_params::sis::SmallCommitPrime;
    use jolt_field::Prime64Offset59;

    type F = Prime64Offset59;

    const SMALL_MODULUS_DOMAIN: &[u8] =
        b"akita/commitment/small-modulus-residue-stream/wide-v1/shake128";
    const PRIME: u32 = 8_404_993;

    fn key(rows: usize, cols: usize, ring_dimension: usize) -> SmallModulusMatrixKey {
        SmallModulusMatrixKey {
            prime: SmallCommitPrime::try_new(PRIME).expect("prime"),
            ring_dimension,
            rows,
            cols,
        }
    }

    fn seed(byte: u8) -> AkitaSetupSeed {
        AkitaSetupSeed::shake128_paged_v1([byte; 32])
    }

    // The fixture holds five rings of this matrix from an independent
    // reference implementation of the derivation, which frames the page
    // fields on its own and reduces with an integer remainder.
    #[test]
    fn stacked_residues_match_python_rings() {
        let matrix = SmallModulusMatrix::<F>::derive_centered_only(&seed(11), key(2, 2048, 1024))
            .expect("stacked matrix");
        assert_eq!(matrix.centered().len(), 4_194_304);
        let expected: Vec<i32> = include_str!("stacked_rings.txt")
            .split_ascii_whitespace()
            .map(|s| s.parse().expect("signed reference coefficient"))
            .collect();
        let rings = [0, 313, 314, 2048, 4095];
        assert_eq!(expected.len(), rings.len() * 1024);
        for (ring, reference) in rings.into_iter().zip(expected.chunks_exact(1024)) {
            let start = ring * 1024;
            assert_eq!(
                &matrix.centered()[start..start + 1024],
                reference,
                "ring {ring}"
            );
        }
    }

    #[test]
    fn entries_are_centered_residues_and_match_their_field_form() {
        let matrix = SmallModulusMatrix::<F>::derive(&seed(3), key(2, 5, 64)).expect("derive");
        let half = i32::try_from((PRIME - 1) / 2).expect("half");
        assert_eq!(matrix.centered().len(), 2 * 5 * 64);
        assert_eq!(matrix.field().num_field_elements(), 2 * 5 * 64);
        for (&entry, &element) in matrix
            .centered()
            .iter()
            .zip(matrix.field().as_field_slice())
        {
            assert!((-half..=half).contains(&entry));
            let magnitude = small_modulus_field_element::<F>(u64::from(entry.unsigned_abs()));
            let expected = if entry < 0 { -magnitude } else { magnitude };
            assert_eq!(element, expected);
        }
        assert!(matrix.centered().iter().any(|&entry| entry < 0));
        assert!(matrix.centered().iter().any(|&entry| entry > 0));
    }

    /// The first `count` centered residues of one page of the stream of
    /// `key`, read four bytes at a time with the mask of the 24-bit prime.
    fn masked_page(key: SmallModulusMatrixKey, page_index: usize, count: usize) -> Vec<i32> {
        let modulus = u64::from(PRIME);
        let mut reader = residue_page_reader(
            &AkitaSetupSeed::from([9; 32]),
            b"akita/commitment/small-modulus-residue-stream",
            &key,
            page_index,
        );
        let mut residues = Vec::new();
        while residues.len() < count {
            let mut word = [0u8; 4];
            reader.read(&mut word);
            let candidate = u64::from(u32::from_le_bytes(word)) & 0x00ff_ffff;
            if candidate < modulus {
                let centered = if candidate > (modulus - 1) / 2 {
                    candidate as i64 - modulus as i64
                } else {
                    candidate as i64
                };
                residues.push(i32::try_from(centered).expect("centered"));
            }
        }
        residues
    }

    fn sequential_page(key: SmallModulusMatrixKey, page_index: usize, count: usize) -> Vec<i32> {
        let mut reader = residue_page_reader(&seed(9), SMALL_MODULUS_DOMAIN, &key, page_index);
        let q = u64::from(key.prime.modulus());
        let limit = (1u64 << 32) - (1u64 << 32) % q;
        let mut residues = Vec::with_capacity(count);
        while residues.len() < count {
            let mut bytes = [0; 4];
            reader.read(&mut bytes);
            let x = u64::from(u32::from_le_bytes(bytes));
            if x < limit {
                residues.push(((x + q / 2) % q) as i32 - (q / 2) as i32);
            }
        }
        residues
    }

    #[test]
    fn wide_cutoff_includes_exactly_511_copies() {
        let sampler = ResidueSampler::new(u64::from(PRIME), true);
        const LIMIT: u32 = 4_294_951_423;
        assert_eq!(sampler.k, 511);
        assert_eq!(sampler.limit, LIMIT);
        assert_eq!(sampler.sample(LIMIT - PRIME), (0, true));
        assert_eq!(sampler.sample(LIMIT - 1), (-1, true));
        assert!(!sampler.sample(LIMIT).1);
        assert!(!sampler.sample(u32::MAX).1);
    }

    #[test]
    fn wide_pages_and_streaming_boundaries_match_sequential() {
        use jolt_field::Ring;

        let seed = seed(9);
        let size = seed.derivation.page_field_elements();
        let width = super::super::keccak_simd::simd_batch_width();
        // Start at page one, span a full batch and a short final batch.
        let pages = width + 3;
        for prime in [PRIME, 998_244_353, 1_073_741_789, 3] {
            let mut key = key(pages, size / 64, 64);
            key.prime = SmallCommitPrime::try_new(prime).expect("prime");
            let expected: Vec<_> = (0..pages)
                .flat_map(|p| sequential_page(key, p, size))
                .collect();
            let full = SmallModulusMatrix::<F>::derive(&seed, key).expect("full");
            assert_eq!(full.centered(), expected.as_slice());
            if width > 1 {
                let prefix = build_residue_prefix(&seed, SMALL_MODULUS_DOMAIN, &key, size);
                for len in [width * size, size + 1] {
                    let mut batch = vec![0; len];
                    assert!(super::super::keccak_simd::try_fill_residue_pages(
                        seed.derivation,
                        &prefix,
                        size,
                        u64::from(prime),
                        1,
                        &mut batch,
                    ));
                    assert_eq!(batch, expected[size..size + len]);
                }
            }
            let fields: Vec<_> = expected
                .iter()
                .map(|&x| F::from_i64(i64::from(x)))
                .collect();
            let stored = SmallModulusMatrix::<F>::derive_field_only(&seed, key).expect("stored");
            assert_eq!(stored.field().as_field_slice(), fields.as_slice());
            let stream = SmallModulusMatrix::<F>::deferred(&seed, key).expect("stream");
            for len in [
                size - 1,
                size,
                size + 1,
                width * size,
                (width + 1) * size + 1,
            ] {
                let mut got = vec![F::from_i64(0); len];
                stream.fill_field_pages_into(1, &mut got).expect("pages");
                assert_eq!(got, fields[size..size + len], "q={prime}, len={len}");
            }
        }
    }

    #[test]
    fn derivation_is_deterministic() {
        let small = SmallModulusMatrix::<F>::derive(&seed(5), key(1, 3, 64)).expect("small");
        let again = SmallModulusMatrix::<F>::derive(&seed(5), key(1, 3, 64)).expect("again");
        assert_eq!(small, again);
        let large = SmallModulusMatrix::<F>::derive(&seed(5), key(4, 130, 64)).expect("large");
        let large_again =
            SmallModulusMatrix::<F>::derive(&seed(5), key(4, 130, 64)).expect("large again");
        assert_eq!(large, large_again);
        assert!(small.matches_seed(&seed(5)).expect("same seed"));
        assert!(!small.matches_seed(&seed(6)).expect("other seed"));
    }

    #[test]
    fn keys_of_one_rank_and_different_widths_share_no_leading_entries() {
        // One row: under a stream that ignored the shape the narrow matrix
        // would be the leading entries of the wide one.
        let narrow = SmallModulusMatrix::<F>::derive(&seed(5), key(1, 3, 64)).expect("narrow");
        let wide = SmallModulusMatrix::<F>::derive(&seed(5), key(1, 130, 64)).expect("wide");
        assert_ne!(
            narrow.centered(),
            &wide.centered()[..narrow.centered().len()]
        );

        // Four rows: the narrow matrix is neither the leading entries of the
        // wide one nor its leading columns, row by row.
        let (rows, narrow_cols, wide_cols, d) = (4usize, 2usize, 8usize, 64usize);
        let narrow =
            SmallModulusMatrix::<F>::derive(&seed(5), key(rows, narrow_cols, d)).expect("narrow");
        let wide =
            SmallModulusMatrix::<F>::derive(&seed(5), key(rows, wide_cols, d)).expect("wide");
        assert_ne!(
            narrow.centered(),
            &wide.centered()[..narrow.centered().len()]
        );
        let shared = narrow_cols * d;
        for row in 0..rows {
            let narrow_row = &narrow.centered()[row * shared..(row + 1) * shared];
            let wide_start = row * wide_cols * d;
            let wide_row = &wide.centered()[wide_start..wide_start + shared];
            assert_ne!(narrow_row, wide_row, "row {row}");
        }
    }

    #[test]
    fn keys_that_differ_only_in_rank_have_different_first_rows() {
        let one = SmallModulusMatrix::<F>::derive(&seed(5), key(1, 3, 64)).expect("rank one");
        let two = SmallModulusMatrix::<F>::derive(&seed(5), key(2, 3, 64)).expect("rank two");
        assert_eq!(two.centered().len(), 2 * one.centered().len());
        assert_ne!(one.centered(), &two.centered()[..one.centered().len()]);
    }

    #[test]
    fn stream_depends_on_every_field_of_the_shape() {
        // Each pair has one entry count, so only the absorbed shape can tell
        // the two streams apart.
        let base = SmallModulusMatrix::<F>::derive(&seed(5), key(2, 4, 64)).expect("base");
        for other in [key(4, 2, 64), key(2, 2, 128), key(1, 8, 64)] {
            let matrix = SmallModulusMatrix::<F>::derive(&seed(5), other).expect("other");
            assert_eq!(matrix.centered().len(), base.centered().len());
            assert_ne!(matrix.centered(), base.centered(), "{other:?}");
        }
        // The ring dimension alone: the leading entries differ.
        let doubled = SmallModulusMatrix::<F>::derive(&seed(5), key(2, 4, 128)).expect("doubled");
        let len = base.centered().len();
        assert_ne!(base.centered(), &doubled.centered()[..len]);
    }

    #[test]
    fn every_page_is_read_from_its_own_reader() {
        let page_len = seed(9).derivation.page_field_elements();
        let matrix_key = key(1, 130, 64);
        let matrix = SmallModulusMatrix::<F>::derive(&seed(9), matrix_key).expect("derive");
        let entries = matrix.centered();
        assert!(entries.len() > 2 * page_len);
        for (page_index, page) in entries.chunks(page_len).enumerate() {
            assert_eq!(
                page,
                sequential_page(matrix_key, page_index, page.len()).as_slice(),
                "page {page_index}"
            );
        }
    }

    #[test]
    fn stream_depends_on_seed_modulus_and_domain() {
        let base = SmallModulusMatrix::<F>::derive(&seed(7), key(1, 2, 64)).expect("base");
        let other_seed = SmallModulusMatrix::<F>::derive(&seed(8), key(1, 2, 64)).expect("seed");
        let other_domain = SmallModulusMatrix::<F>::derive_with_domain_for_test(
            &seed(7),
            key(1, 2, 64),
            b"akita/commitment/another-residue-stream",
        )
        .expect("domain");
        let mut other_prime_key = key(1, 2, 64);
        other_prime_key.prime = SmallCommitPrime::try_new(12_289).expect("second prime");
        let other_prime =
            SmallModulusMatrix::<F>::derive(&seed(7), other_prime_key).expect("prime");
        assert_ne!(base.centered(), other_seed.centered());
        assert_ne!(base.centered(), other_domain.centered());
        assert_ne!(base.centered(), other_prime.centered());
        assert!(other_prime
            .centered()
            .iter()
            .all(|&entry| (-6144..=6144).contains(&entry)));
    }

    #[test]
    fn recorded_seed_and_label_follow_the_derivation() {
        let base = SmallModulusMatrix::<F>::derive(&seed(7), key(1, 2, 64)).expect("base");
        assert_eq!(base.seed(), &seed(7));
        assert!(base.is_derived_from(&seed(7)));
        assert!(!base.is_derived_from(&seed(8)));

        let other_domain = SmallModulusMatrix::<F>::derive_with_domain_for_test(
            &seed(7),
            key(1, 2, 64),
            b"akita/commitment/another-residue-stream",
        )
        .expect("domain");
        assert_eq!(other_domain.seed(), &seed(7));
        assert!(!other_domain.is_derived_from(&seed(7)));
        assert!(!other_domain.matches_seed(&seed(7)).expect("other label"));

        let library_domain = SmallModulusMatrix::<F>::derive_with_domain_for_test(
            &seed(7),
            key(1, 2, 64),
            SMALL_MODULUS_DOMAIN,
        )
        .expect("library label");
        assert_eq!(library_domain, base);
    }

    #[test]
    fn old_residue_domain_fails_seed_check_even_with_shake128() {
        let old = SmallModulusMatrix::<F>::derive_with_domain_for_test(
            &seed(9),
            key(1, 1, 64),
            b"akita/commitment/small-modulus-residue-stream",
        )
        .expect("old domain");
        let current = SmallModulusMatrix::<F>::derive(&seed(9), key(1, 1, 64)).unwrap();
        assert_ne!(old.centered(), current.centered());
        assert!(!old.matches_seed(&seed(9)).expect("foreign domain"));
    }

    #[test]
    fn recorded_seed_survives_clone_and_takes_part_in_equality() {
        let base = SmallModulusMatrix::<F>::derive(&seed(7), key(1, 2, 64)).expect("base");
        let copy = base.clone();
        assert_eq!(copy, base);
        assert_eq!(copy.seed(), &seed(7));
        assert!(copy.is_derived_from(&seed(7)));

        let mut other_seed = base.clone();
        other_seed.seed = seed(8);
        assert_eq!(other_seed.centered(), base.centered());
        assert_ne!(other_seed, base);
        assert!(!other_seed.is_derived_from(&seed(7)));
        assert!(!other_seed.matches_seed(&seed(7)).expect("recorded seed"));

        let mut other_label = base.clone();
        other_label.library_domain = false;
        assert_ne!(other_label, base);
        assert!(!other_label.is_derived_from(&seed(7)));
    }

    #[test]
    fn first_page_matches_a_sequential_reading_of_the_stream() {
        let matrix = SmallModulusMatrix::<F>::derive(&seed(9), key(1, 1, 64)).expect("derive");
        let expected = sequential_page(key(1, 1, 64), 0, 64);
        assert_eq!(matrix.centered(), expected.as_slice());
    }

    // Independent framing for one row of 64-coefficient rings. No setup helpers.
    fn wide_shake128_reference(seed: &[u8; 32], cols: usize) -> (Vec<i32>, usize) {
        use shake::digest::{ExtendableOutput, Update, XofReader};

        let q = 8_404_993u64;
        let limit = ((1u64 << 32) / q) * q;
        let mut values = Vec::with_capacity(cols * 64);
        let mut rejected = 0;
        for page in 0..(cols * 64).div_ceil(4096) {
            let mut sponge = shake::Shake128::default();
            let mut item = |label: &[u8], data: &[u8]| {
                sponge.update(&(label.len() as u64).to_le_bytes());
                sponge.update(label);
                sponge.update(&(data.len() as u64).to_le_bytes());
                sponge.update(data);
            };
            item(
                b"domain",
                b"akita/commitment/small-modulus-residue-stream/wide-v1/shake128",
            );
            item(b"derivation", b"shake128-paged-v2");
            item(b"page_field_elements", &4096u64.to_le_bytes());
            item(b"seed", seed);
            item(b"modulus", &q.to_le_bytes());
            item(b"ring_dimension", &64u64.to_le_bytes());
            item(b"rows", &1u64.to_le_bytes());
            item(b"cols", &(cols as u64).to_le_bytes());
            item(b"page", &(page as u64).to_le_bytes());
            let mut reader = sponge.finalize_xof();
            while values.len() < ((page + 1) * 4096).min(cols * 64) {
                let mut bytes = [0u8; 4];
                for byte in &mut bytes {
                    XofReader::read(&mut reader, std::slice::from_mut(byte));
                }
                let x = u64::from(u32::from_le_bytes(bytes));
                if x >= limit {
                    rejected += 1;
                    continue;
                }
                let r = (x % q) as i32;
                values.push(if r > (q / 2) as i32 { r - q as i32 } else { r });
            }
        }
        (values, rejected)
    }

    #[test]
    fn wide_shake128_matches_bytewise_reference_including_rejection() {
        let key = key(1, 128, 64);
        let mut saw_rejection = false;
        for i in 0..1024u32 {
            let mut bytes = [0; 32];
            bytes[..4].copy_from_slice(&i.to_le_bytes());
            let (expected, rejected) = wide_shake128_reference(&bytes, key.cols);
            let seed = AkitaSetupSeed::shake128_paged_v1(bytes);
            let matrix =
                SmallModulusMatrix::<F>::derive_centered_only(&seed, key).expect("compact");
            assert_eq!(matrix.centered(), expected.as_slice(), "seed {i}");
            assert_eq!(matrix.field().num_field_elements(), 0);
            for (page, entries) in expected.chunks(4096).enumerate() {
                let mut scalar = vec![0; entries.len()];
                fill_residue_page_scalar(&seed, SMALL_MODULUS_DOMAIN, &key, page, &mut scalar);
                assert_eq!(scalar.as_slice(), entries, "seed {i}, page {page}");
            }
            saw_rejection |= rejected > 0;
            if i >= 2 && saw_rejection {
                break;
            }
        }
        assert!(saw_rejection, "no rejected word before a page filled");
    }

    #[test]
    fn first_ring_element_of_a_fixed_key_matches_its_known_residues() {
        // The centered residues of the one by one matrix at ring dimension 64
        // for the seed whose bytes all equal 9. The vector fixes the order and
        // the content of the items the stream absorbs: the label, the
        // derivation tag, the page length, the seed, the prime, the ring
        // dimension, the rows, the columns and the page index.
        // Independent hashlib.shake_128 page and LE32 rejection reference.
        let stream: [i32; 64] = [
            4_000_768, 148_690, -72_715, 888_189, -1_397_942, 3_681_888, -2_840_468, -225_169,
            1_462_255, 2_471_546, 305_208, -2_488_884, -3_692_832, 1_362_259, 638_534, 2_796_977,
            779_286, 1_367_164, 3_390_689, -3_977_078, -3_459_557, 829_626, -1_661_778, -631_595,
            -976_265, -3_121_282, -4_142_491, -127_969, -2_506_347, -3_449_464, 1_132_444,
            -3_145_484, -2_001_829, 1_986_015, 3_599_835, 832_849, -1_248_284, 1_816_915,
            -1_819_213, 3_450_793, 738_536, -628_875, 2_205_066, -1_721_857, -2_171_138,
            -3_285_803, -1_026_954, 1_182_662, 1_100_336, -2_978_578, -2_301_391, 1_495_284,
            -773_613, -584_810, 2_613_572, 244_766, -3_722_264, -2_896_974, 1_945_793, -3_791_547,
            -11_368, 2_791_853, -3_481_728, 3_488_933,
        ];
        let main: [i32; 64] = [
            -38_436, 3_101_502, 1_037_891, -4_114_087, -4_148_214, 2_941_906, -1_404_769, -248_452,
            -3_012_502, -532_299, 425_120, -2_074_501, 2_530_926, 980_470, 4_007_629, -3_667_777,
            4_137_629, 2_674_979, -2_387_045, -2_322_459, -2_201_156, -578_370, 1_763_031, 138_144,
            1_362_916, 2_113_384, 916_531, -1_221_096, 1_333_241, 2_814_873, -1_263_781,
            -3_838_499, -2_531_483, 1_395_107, 3_839_729, -631_733, 2_519_245, -4_082_291,
            1_754_583, 2_627_091, -592_267, 3_404_992, -3_084_997, -966_216, -3_019_157, 3_033_547,
            -1_162_515, 982_978, 472_101, 93_912, 584_612, -662_186, 1_761_237, -794_165,
            -3_708_330, 256_774, 2_061_274, -3_960_871, 2_371_254, -3_006_975, -1_440_305,
            1_147_264, 3_570_130, 459_508,
        ];
        // Independent SHAKE256 framing and direct remainder, seed [9; 32].
        let wide: [i32; 64] = [
            -3_975_006, 2_632_912, 2_032_426, 280_253, 807_616, -3_865_707, -1_363_780, 2_544_289,
            2_526_675, 4_158_625, -2_031_488, 3_861_387, -4_029_350, 3_587_528, 2_821_305,
            -4_149_461, 2_034_632, 3_405_435, 821_171, 915_126, -1_213_106, -346_080, 162_034,
            -2_477_371, -1_495_486, -1_501_374, 3_093_178, -816_467, -267_566, -205_652, 3_169_893,
            1_909_066, 3_030_372, 525_045, 25_019, 3_866_773, -4_048_857, 2_326_315, 2_132_694,
            2_872_302, 340_315, 3_741_283, -16_362, 827_800, -2_818_878, 2_812_709, -2_931_052,
            3_576_575, 1_266_087, -987_411, -682_303, -3_126_283, -1_399_838, 2_588_784,
            -1_479_232, 4_089_132, -3_443_498, 1_079_968, 381_437, 3_911_365, 1_929_871,
            -3_243_352, 2_569_355, 916_430,
        ];
        let (both, _) = wide_shake128_reference(&[9; 32], 1);
        let matrices = [
            main.as_slice(),
            wide.as_slice(),
            stream.as_slice(),
            both.as_slice(),
        ];
        for (i, left) in matrices.iter().enumerate() {
            for right in &matrices[..i] {
                assert_ne!(left, right);
            }
        }
        let ordinary =
            SmallModulusMatrix::<F>::derive(&AkitaSetupSeed::from([9; 32]), key(1, 1, 64)).unwrap();
        assert_eq!(ordinary.centered(), main);
        assert_eq!(ordinary.centered(), masked_page(key(1, 1, 64), 0, 64));
        let matrix = SmallModulusMatrix::<F>::derive(&seed(9), key(1, 1, 64)).expect("derive");
        assert_eq!(matrix.centered(), both);
    }

    #[test]
    fn residue_stream_label_differs_from_the_field_stream_label() {
        // The residue stream absorbs its label first, prefixed by the label's
        // length, so an input that starts with a label of another length
        // differs from it in that first item.
        let field_label = seed(9).derivation.field_domain();
        assert_ne!(SMALL_MODULUS_DOMAIN, field_label);
        assert_ne!(SMALL_MODULUS_DOMAIN.len(), field_label.len());
    }

    #[test]
    fn malformed_keys_are_refused() {
        assert!(SmallModulusMatrix::<F>::derive(&seed(1), key(0, 1, 64)).is_err());
        assert!(SmallModulusMatrix::<F>::derive(&seed(1), key(1, 0, 64)).is_err());
        assert!(SmallModulusMatrix::<F>::derive(&seed(1), key(1, 1, 0)).is_err());
        assert!(SmallModulusMatrix::<F>::derive(&seed(1), key(usize::MAX, 2, 64)).is_err());
        assert!(SmallModulusMatrix::<F>::derive_field_only(&seed(1), key(0, 1, 64)).is_err());
        assert!(SmallModulusMatrix::<F>::derive_field_only(&seed(1), key(1, 0, 64)).is_err());
        assert!(SmallModulusMatrix::<F>::derive_field_only(&seed(1), key(1, 1, 0)).is_err());
        assert!(
            SmallModulusMatrix::<F>::derive_field_only(&seed(1), key(usize::MAX, 2, 64)).is_err()
        );
    }

    #[test]
    fn derive_field_only_matches_full_derive_and_omits_centered_storage() {
        for prime in [12_289u32, PRIME, 1_073_741_789u32] {
            for (rows, cols, ring_dimension) in [
                (1, 1, 64),
                (2, 5, 64),
                (3, 17, 128),
                (4, 32, 128),
                (5, 32, 128),
            ] {
                let k = SmallModulusMatrixKey {
                    prime: SmallCommitPrime::try_new(prime).expect("prime"),
                    ring_dimension,
                    rows,
                    cols,
                };
                let full = SmallModulusMatrix::<F>::derive(&seed(7), k).expect("full");
                let field_only =
                    SmallModulusMatrix::<F>::derive_field_only(&seed(7), k).expect("field only");
                assert!(full.has_centered());
                assert!(!field_only.has_centered());
                assert!(field_only.centered().is_empty());
                assert_eq!(field_only.key(), full.key());
                assert_eq!(field_only.seed(), full.seed());
                assert!(field_only.is_derived_from(&seed(7)));
                assert!(!field_only.is_derived_from(&seed(8)));
                assert_eq!(
                    field_only.field().as_field_slice(),
                    full.field().as_field_slice(),
                    "prime={prime} shape=({rows},{cols},{ring_dimension})"
                );
                assert!(field_only.matches_seed(&seed(7)).expect("same seed"));
                assert!(!field_only.matches_seed(&seed(8)).expect("other seed"));
            }
        }
    }
}
