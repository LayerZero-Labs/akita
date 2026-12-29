use super::*;

/// L2-cache-sized column tile width for the one-shot CRT accumulation path.
///
/// One logical matrix column contains one CRT ring for every output row. The
/// row count must therefore participate in the byte budget; otherwise a
/// nominal one-cache tile grows by `num_rows` at the wide root matrices.
#[inline]
pub(super) fn base_tile_width<W: PrimeWidth, const K: usize, const D: usize>(
    num_rows: usize,
) -> usize {
    let bytes_per_column = num_rows
        .max(1)
        .saturating_mul(K)
        .saturating_mul(D)
        .saturating_mul(size_of::<W>());
    (TARGET_L2_CACHE_BYTES / bytes_per_column).max(1)
}

/// Shared one-shot/chunked driver for block-shaped CRT matvecs that produce
/// `num_live_blocks` groups of `n_a` ring rows.
///
/// When `inner_width <= safe_width` the whole accumulation fits a single CRT
/// lift, so columns are tiled at `tile_width` for cache locality and Rayon
/// parallelism and reconstructed once. Otherwise columns are partitioned into
/// `chunk_width` chunks, each reconstructed independently and summed in the
/// native field. `accumulate` adds the products for column range
/// `[start, end)` into the per-block CRT accumulators, and `finalize`
/// reconstructs one accumulator to a ring.
#[allow(clippy::too_many_arguments)]
pub(super) fn drive_block_chunked_matvec<
    F,
    W,
    const K: usize,
    const D: usize,
    Scratch,
    Init,
    Acc,
    Fin,
>(
    num_live_blocks: usize,
    n_a: usize,
    inner_width: usize,
    safe_width: usize,
    tile_width: usize,
    chunk_width: usize,
    wipe_accs: bool,
    params: &CrtNttParamSet<W, K, D>,
    scratch: Init,
    accumulate: Acc,
    finalize: Fin,
) -> Result<Vec<Vec<CyclotomicRing<F, D>>>, AkitaError>
where
    F: Field + CanonicalEncoding,
    W: PrimeWidth,
    Scratch: Send,
    Init: Fn() -> Scratch + Sync,
    Acc: Fn(&mut [NttRows<W, K, D>], &mut Scratch, usize, usize) -> Result<(), AkitaError> + Sync,
    Fin: Fn(&CyclotomicCrtNtt<W, K, D>, &CrtNttParamSet<W, K, D>) -> CyclotomicRing<F, D> + Sync,
{
    let new_accs = || {
        (0..num_live_blocks)
            .map(|_| ntt_rows(n_a, wipe_accs))
            .collect::<Vec<_>>()
    };
    if inner_width <= safe_width {
        let num_tiles = inner_width.div_ceil(tile_width);
        let (final_accs, _) = cfg_try_fold_reduce!(
            0..num_tiles,
            || (new_accs(), scratch()),
            |(mut accs, mut scratch), tile_idx| {
                let tile_start = tile_idx * tile_width;
                let tile_end = (tile_start + tile_width).min(inner_width);
                accumulate(&mut accs, &mut scratch, tile_start, tile_end)?;
                Ok::<_, AkitaError>((accs, scratch))
            },
            |(mut a, scratch), (b, _)| {
                for block_idx in 0..num_live_blocks {
                    for row in 0..n_a {
                        add_ntt_into(&mut a[block_idx][row], &b[block_idx][row], params);
                    }
                }
                Ok((a, scratch))
            }
        )?;
        if wipe_accs {
            let mut rows = (0..num_live_blocks)
                .map(|_| Secret::new(vec![CyclotomicRing::<F, D>::zero(); n_a], true))
                .collect::<Vec<_>>();
            cfg_iter_mut!(rows)
                .zip(cfg_into_iter!(final_accs))
                .for_each(|(out, accs)| {
                    for (dst, acc) in out.iter_mut().zip(accs.iter()) {
                        *dst = finalize(acc, params);
                    }
                });
            return Ok(rows.into_iter().map(Secret::into_unwiped).collect());
        }
        return Ok(cfg_into_iter!(final_accs)
            .map(|row_accs| row_accs.iter().map(|acc| finalize(acc, params)).collect())
            .collect());
    }

    let num_chunks = inner_width.div_ceil(chunk_width);
    let (out, _, _) = cfg_try_fold_reduce!(
        0..num_chunks,
        || (
            (0..num_live_blocks)
                .map(|_| Secret::new(vec![CyclotomicRing::<F, D>::zero(); n_a], wipe_accs))
                .collect::<Vec<_>>(),
            new_accs(),
            scratch()
        ),
        |(mut out, mut accs, mut scratch), chunk_idx| {
            let tile_start = chunk_idx * chunk_width;
            let tile_end = (tile_start + chunk_width).min(inner_width);
            for block in &mut accs {
                if wipe_accs {
                    for acc in block.iter_mut() {
                        acc.zeroize();
                    }
                } else {
                    block.fill(CyclotomicCrtNtt::zero());
                }
            }
            accumulate(&mut accs, &mut scratch, tile_start, tile_end)?;
            for (out_block, acc_block) in out.iter_mut().zip(&accs) {
                for (dst, acc) in out_block.iter_mut().zip(acc_block.iter()) {
                    *dst += finalize(acc, params);
                }
            }
            Ok::<_, AkitaError>((out, accs, scratch))
        },
        |(mut a, accs, scratch), (b, _, _)| {
            for (a_block, b_block) in a.iter_mut().zip(b.iter()) {
                for (dst, &src) in a_block.iter_mut().zip(b_block.iter()) {
                    *dst += src;
                }
            }
            Ok((a, accs, scratch))
        }
    )?;
    Ok(out.into_iter().map(Secret::into_unwiped).collect())
}

/// Shared one-shot/chunked driver for single-vector CRT matvecs producing
/// `n_a` ring rows.
///
/// Same safe-width policy as [`drive_block_chunked_matvec`]. `accumulate` adds
/// the products for column range `[start, end)` into the `n_a` CRT
/// accumulators, and `finalize` reconstructs one accumulator to a ring
/// (negacyclic vs cyclic differs only here and inside `accumulate`).
#[allow(clippy::too_many_arguments)]
pub(super) fn drive_single_chunked_matvec<F, W, const K: usize, const D: usize, Acc, Fin>(
    n_a: usize,
    inner_width: usize,
    safe_width: usize,
    tile_width: usize,
    chunk_width: usize,
    wipe_accs: bool,
    params: &CrtNttParamSet<W, K, D>,
    accumulate: Acc,
    finalize: Fin,
) -> Vec<CyclotomicRing<F, D>>
where
    F: Field + CanonicalEncoding,
    W: PrimeWidth,
    Acc: Fn(&mut [CyclotomicCrtNtt<W, K, D>], usize, usize) + Sync,
    Fin: Fn(&CyclotomicCrtNtt<W, K, D>, &CrtNttParamSet<W, K, D>) -> CyclotomicRing<F, D> + Sync,
{
    if inner_width <= safe_width {
        let num_tiles = inner_width.div_ceil(tile_width);
        let final_accs: NttRows<W, K, D> = cfg_fold_reduce!(
            0..num_tiles,
            || ntt_rows(n_a, wipe_accs),
            |mut accs: NttRows<W, K, D>, tile_idx| {
                let tile_start = tile_idx * tile_width;
                let tile_end = (tile_start + tile_width).min(inner_width);
                accumulate(&mut accs, tile_start, tile_end);
                accs
            },
            |mut a: NttRows<W, K, D>, b| {
                for row in 0..n_a {
                    add_ntt_into(&mut a[row], &b[row], params);
                }
                a
            }
        );

        return final_accs.iter().map(|acc| finalize(acc, params)).collect();
    }

    let num_chunks = inner_width.div_ceil(chunk_width);
    cfg_fold_reduce!(
        0..num_chunks,
        || vec![CyclotomicRing::<F, D>::zero(); n_a],
        |mut out: Vec<CyclotomicRing<F, D>>, chunk_idx| {
            let tile_start = chunk_idx * chunk_width;
            let tile_end = (tile_start + chunk_width).min(inner_width);
            let mut accs = ntt_rows(n_a, wipe_accs);
            accumulate(&mut accs, tile_start, tile_end);
            for (dst, acc) in out.iter_mut().zip(accs.iter()) {
                *dst += finalize(acc, params);
            }
            out
        },
        |mut a: Vec<CyclotomicRing<F, D>>, b| {
            for (dst, src) in a.iter_mut().zip(b) {
                *dst += src;
            }
            a
        }
    )
}
