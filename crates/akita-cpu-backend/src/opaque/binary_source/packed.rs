//! Compact private carriers and the existing packed arithmetic kernels.

use super::*;
use akita_algebra::{binary::BinaryField128, ring::trinomial::module_map::pack_signed_components};
use akita_challenges::{
    BinaryChallenge, BinaryChallengeProfile, BinaryScalarRing, Challenges,
    FoldChallengeDistribution,
};
use akita_labinius_prover::{
    commit_binary_clear_limb_prepared, fold_kernel::fold_integer, PreparedLimbCommitMatrix,
};
use akita_types::binary_source::{BinarySourceDescriptor, BINARY_RESPONSE_INTERVAL};

pub(super) fn pack_logical_words(
    descriptor: &BinarySourceDescriptor,
    words: &[Vec<u128>],
) -> Result<super::import::KernelCarriers, AkitaError> {
    let index = descriptor.index_map();
    if words.len() != descriptor.polynomials().len()
        || words.iter().any(|words| words.len() != index.logical_len())
    {
        return Err(AkitaError::InvalidInput(
            "binary logical word table differs from its descriptor".into(),
        ));
    }
    let width = index.word_width();
    let words_per_carrier = 128 / width;
    super::import::kernel_order_carriers(descriptor, |owner, first, out| {
        let polynomial = words.get(owner).ok_or(AkitaError::InvalidProof)?;
        for (carrier, packed) in (first..).zip(out.iter_mut()) {
            let start = carrier.saturating_mul(words_per_carrier);
            let end = start
                .saturating_add(words_per_carrier)
                .min(polynomial.len());
            *packed = 0;
            for (slot, &value) in polynomial.get(start..end).unwrap_or(&[]).iter().enumerate() {
                if width < 128 && value >> width != 0 {
                    return Err(AkitaError::InvalidInput(
                        "binary logical word exceeds its width".into(),
                    ));
                }
                *packed |= value << (slot * width);
            }
        }
        Ok(())
    })
}

/// Commit to A's canonical q residues in the limb domain.
///
/// A is public setup: the result depends only on the centered matrix, so a
/// backend may reuse it for every source committed under the same A.
pub(super) fn prepare_public_a(
    rank: usize,
    rows: usize,
    matrix: &[Vec<[i128; SOURCE_RING_DEGREE]>],
) -> Result<PreparedLimbCommitMatrix, AkitaError> {
    if matrix.len() != rank || matrix.iter().any(|row| row.len() != rows) {
        return Err(AkitaError::InvalidProof);
    }
    let matrix_count =
        checked::product([rank, rows, SOURCE_RING_DEGREE]).ok_or(AkitaError::InvalidProof)?;
    let span = tracing::info_span!("binary_commit_a_residues").entered();
    let mut residues = Vec::new();
    residues
        .try_reserve_exact(matrix_count)
        .map_err(|_| AkitaError::InvalidProof)?;
    residues.resize(matrix_count, 0u32);
    let reduce = |(slots, entry): (&mut [u32], &[i128; SOURCE_RING_DEGREE])| {
        for (slot, &coefficient) in slots.iter_mut().zip(entry) {
            *slot = u32::try_from(coefficient.rem_euclid(i128::from(BINARY_SOURCE_Q)))
                .map_err(|_| AkitaError::InvalidProof)?;
        }
        Ok::<_, AkitaError>(())
    };
    let entries = matrix.iter().flatten().collect::<Vec<_>>();
    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        residues
            .par_chunks_exact_mut(SOURCE_RING_DEGREE)
            .zip(entries.par_iter().copied())
            .try_for_each(reduce)?;
    }
    #[cfg(not(feature = "parallel"))]
    residues
        .chunks_exact_mut(SOURCE_RING_DEGREE)
        .zip(entries.iter().copied())
        .try_for_each(reduce)?;
    drop(span);
    let _span = tracing::info_span!("binary_commit_a_prepare").entered();
    PreparedLimbCommitMatrix::prepare(BINARY_SOURCE_Q, SOURCE_RING_DEGREE, rank, rows, &residues)
}

#[cfg(test)]
pub(super) fn image_hint(
    descriptor: &BinarySourceDescriptor,
    rank: usize,
    matrix: &[Vec<[i128; SOURCE_RING_DEGREE]>],
    sources: &[u128],
) -> Result<Vec<[Q24Image; SOURCE_RING_DEGREE]>, AkitaError> {
    let rows = matrix.first().map_or(0, Vec::len);
    image_hint_prepared(descriptor, &prepare_public_a(rank, rows, matrix)?, sources)
}

/// The q24 image `A * W` of every A block of every column of every owner,
/// in A-owner (polynomial, block), column, rank order.
///
/// The kernel-order sources hold each column's carriers contiguously, so the
/// carriers of one A block of one column are a contiguous chunk of
/// `4 * a_block_rows` carriers: the kernel reads one chunk per (polynomial,
/// column, block) and returns the images in that order; with several blocks
/// they are then regrouped block-major.
pub(super) fn image_hint_prepared(
    descriptor: &BinarySourceDescriptor,
    prepared: &PreparedLimbCommitMatrix,
    sources: &[u128],
) -> Result<Vec<[Q24Image; SOURCE_RING_DEGREE]>, AkitaError> {
    let _span = tracing::info_span!("binary_commit_image_kernel").entered();
    let index = descriptor.index_map();
    let chunks = checked::product([
        descriptor.polynomials().len(),
        index.columns(),
        index.a_blocks(),
    ])
    .ok_or(AkitaError::InvalidProof)?;
    let residues = commit_binary_clear_limb_prepared::<BinaryField128>(prepared, chunks, sources)?;
    images_from_residues(descriptor, &residues)
}

/// Whole kernel columns per run of [`image_hint_streamed`]: an eighth of one
/// owner's carriers at 1024 columns, and enough chunks to feed every worker.
const IMAGE_RUN_COLUMNS: usize = 128;

/// [`image_hint_prepared`] of a compact source read one run of whole kernel
/// columns at a time ([`super::import::packed_kernel_runs`]), and the digest of
/// its carriers. The kernel reads each run's chunks as it reads them from the
/// whole kernel order, and its residues per chunk are independent, so the
/// images are the same; the source is never laid out whole in kernel order.
pub(super) fn image_hint_streamed(
    descriptor: &BinarySourceDescriptor,
    prepared: &PreparedLimbCommitMatrix,
    source: &(impl akita_types::binary_source::BinaryCarrierSource + ?Sized),
) -> Result<(Vec<[Q24Image; SOURCE_RING_DEGREE]>, u64), AkitaError> {
    let _span = tracing::info_span!("binary_commit_image_kernel").entered();
    let index = descriptor.index_map();
    // One kernel chunk is one A block of one kernel column; the run width is
    // `packed_kernel_runs`'s, so each run's chunk count comes from its length.
    let chunk_len = checked::product([index.columns(), index.a_blocks()])
        .and_then(|chunks| checked::exact_div(index.padded_carriers(), chunks))
        .ok_or(AkitaError::InvalidProof)?;
    let mut residues = Vec::new();
    let digest = super::import::packed_kernel_runs(descriptor, source, IMAGE_RUN_COLUMNS, |run| {
        let chunks = checked::exact_div(run.len(), chunk_len).ok_or(AkitaError::InvalidProof)?;
        let run = commit_binary_clear_limb_prepared::<BinaryField128>(prepared, chunks, run)?;
        residues
            .try_reserve(run.len())
            .map_err(|_| AkitaError::InvalidProof)?;
        residues.extend_from_slice(&run);
        Ok(())
    })?;
    Ok((images_from_residues(descriptor, &residues)?, digest))
}

/// The image hint from the kernel's residues in kernel chunk order
/// (polynomial, column, block, rank).
fn images_from_residues(
    descriptor: &BinarySourceDescriptor,
    residues: &[u32],
) -> Result<Vec<[Q24Image; SOURCE_RING_DEGREE]>, AkitaError> {
    let index = descriptor.index_map();
    let blocks = index.a_blocks();
    let columns = index.columns();
    let chunks = checked::product([descriptor.polynomials().len(), columns, blocks])
        .ok_or(AkitaError::InvalidProof)?;
    let encode = |element: &[u32]| {
        let mut encoded = [Q24Image::from_residue(0)?; SOURCE_RING_DEGREE];
        for (destination, &residue) in encoded.iter_mut().zip(element) {
            *destination = Q24Image::from_residue(residue)?;
        }
        Ok(encoded)
    };
    #[cfg(feature = "parallel")]
    let kernel: Vec<[Q24Image; SOURCE_RING_DEGREE]> = {
        use rayon::prelude::*;
        residues
            .par_chunks_exact(SOURCE_RING_DEGREE)
            .map(encode)
            .collect::<Result<_, AkitaError>>()?
    };
    #[cfg(not(feature = "parallel"))]
    let kernel: Vec<[Q24Image; SOURCE_RING_DEGREE]> = residues
        .chunks_exact(SOURCE_RING_DEGREE)
        .map(encode)
        .collect::<Result<_, AkitaError>>()?;
    if blocks == 1 {
        return Ok(kernel);
    }
    // Kernel order (polynomial, column, block, rank) to the A-owner order
    // (polynomial, block, column, rank) of the root's image segment.
    let rank = checked::exact_div(kernel.len(), chunks).ok_or(AkitaError::InvalidProof)?;
    let mut images = Vec::new();
    images
        .try_reserve_exact(kernel.len())
        .map_err(|_| AkitaError::InvalidProof)?;
    for polynomial in 0..descriptor.polynomials().len() {
        for block in 0..blocks {
            for column in 0..columns {
                let chunk = checked::mul_add(polynomial, columns, column)
                    .and_then(|first| checked::mul_add(first, blocks, block))
                    .ok_or(AkitaError::InvalidProof)?;
                let start = checked::product([chunk, rank]).ok_or(AkitaError::InvalidProof)?;
                images.extend_from_slice(
                    kernel
                        .get(start..start + rank)
                        .ok_or(AkitaError::InvalidProof)?,
                );
            }
        }
    }
    Ok(images)
}

/// Fold the packed carriers and construct the root relation's residual rows.
#[cfg(test)]
pub(super) fn probe_packed(
    descriptor: &BinarySourceDescriptor,
    matrix: &[Vec<[i128; SOURCE_RING_DEGREE]>],
    sources: &[u128],
    images: &[[Q24Image; SOURCE_RING_DEGREE]],
    challenges: &Challenges,
    family: FoldChallengeDistribution,
) -> Result<Option<crate::binary_root::BinaryRootRelation>, AkitaError> {
    let Some(response) = fold_packed(descriptor, sources, challenges, family)? else {
        return Ok(None);
    };
    let _span = tracing::info_span!("binary_root_residual_rows").entered();
    crate::binary_root::BinaryRootRelation::from_response(
        descriptor, matrix, response, images, challenges, family,
    )
    .map(Some)
}

/// Fold the packed carriers into the bounded response, or `None` when a
/// clipped coefficient rejects this nonce.
pub(super) fn fold_packed(
    descriptor: &BinarySourceDescriptor,
    sources: &[u128],
    challenges: &Challenges,
    family: FoldChallengeDistribution,
) -> Result<Option<Vec<[i128; SOURCE_RING_DEGREE]>>, AkitaError> {
    let index = descriptor.index_map();
    let polynomials = descriptor.polynomials().len();
    let scalar_rows = checked::exact_div(index.padded_carriers(), index.columns())
        .ok_or(AkitaError::InvalidProof)?;
    let ring_rows = checked::exact_div(scalar_rows, 4).ok_or(AkitaError::InvalidProof)?;
    let count =
        checked::product([polynomials, index.padded_carriers()]).ok_or(AkitaError::InvalidProof)?;
    if family != FoldChallengeDistribution::BinaryRoot
        || sources.len() != count
        || challenges.num_claims() != polynomials
        || challenges.num_live_blocks_per_claim() != index.columns()
    {
        return Err(AkitaError::InvalidInput(
            "packed binary fold geometry mismatch".into(),
        ));
    }
    let profile =
        BinaryChallengeProfile::bounded_weight(BinaryScalarRing::Cyclotomic243, family.weight())?;
    let binary = challenges
        .as_slice()
        .iter()
        .map(|challenge| BinaryChallenge::try_from_sparse(challenge, &profile))
        .collect::<Result<Vec<_>, _>>()?;
    let _span = tracing::info_span!("binary_root_fold_integer").entered();
    let mut response = Vec::new();
    response
        .try_reserve_exact(
            checked::product([polynomials, ring_rows]).ok_or(AkitaError::InvalidProof)?,
        )
        .map_err(|_| AkitaError::InvalidProof)?;
    for (source, challenges) in sources
        .chunks_exact(index.padded_carriers())
        .zip(binary.chunks_exact(index.columns()))
    {
        let scalar = fold_integer::<BinaryField128>(
            source,
            scalar_rows,
            index.columns(),
            challenges,
            &profile,
        )?;
        if !pack_response_rows(&scalar, &mut response)? {
            return Ok(None);
        }
    }
    Ok(Some(response))
}

/// One ring row of the response from its four scalar components, or `None`
/// when a packed coefficient leaves the response interval.
fn pack_response_row(
    components: &[[i64; 162]],
) -> Result<Option<[i128; SOURCE_RING_DEGREE]>, AkitaError> {
    let mut lifted = [[0i128; 162]; 4];
    for (destination, source) in lifted.iter_mut().zip(components) {
        for (out, &value) in destination.iter_mut().zip(source) {
            *out = i128::from(value);
        }
    }
    let packed = pack_signed_components(&lifted)?;
    if packed.iter().any(|&coefficient| {
        coefficient < i128::from(BINARY_RESPONSE_INTERVAL.0)
            || coefficient > i128::from(BINARY_RESPONSE_INTERVAL.1)
    }) {
        return Ok(None);
    }
    Ok(Some(packed))
}

/// Append the ring rows packed from `scalar` (four components per row) to
/// `response`. `Ok(false)` rejects the nonce: the first row in order that
/// fails decides between the rejection and an error, as in a serial scan.
///
/// The rows are tens of megabytes at the selected geometry, so they pack on
/// every thread straight into `response`; a failing row is recorded and
/// rerun on its own, which gives exactly the serial outcome.
fn pack_response_rows(
    scalar: &[[i64; 162]],
    response: &mut Vec<[i128; SOURCE_RING_DEGREE]>,
) -> Result<bool, AkitaError> {
    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        use std::sync::atomic::{AtomicUsize, Ordering};
        let first_failure = AtomicUsize::new(usize::MAX);
        response.par_extend(
            scalar.par_chunks_exact(4).enumerate().map(
                |(row, components)| match pack_response_row(components) {
                    Ok(Some(packed)) => packed,
                    Ok(None) | Err(_) => {
                        first_failure.fetch_min(row, Ordering::Relaxed);
                        [0; SOURCE_RING_DEGREE]
                    }
                },
            ),
        );
        let row = first_failure.into_inner();
        if row == usize::MAX {
            return Ok(true);
        }
        let components = scalar
            .get(4 * row..4 * row + 4)
            .ok_or(AkitaError::InvalidProof)?;
        match pack_response_row(components)? {
            None => Ok(false),
            Some(_) => Err(AkitaError::Internal(
                "packed response row changed between passes".into(),
            )),
        }
    }
    #[cfg(not(feature = "parallel"))]
    {
        for components in scalar.chunks_exact(4) {
            match pack_response_row(components)? {
                Some(packed) => response.push(packed),
                None => return Ok(false),
            }
        }
        Ok(true)
    }
}

#[cfg(test)]
mod tests;
