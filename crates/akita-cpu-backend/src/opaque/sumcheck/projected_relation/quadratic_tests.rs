//! [`QuadraticRuns`] against the dense table it stands for.

use super::*;
use jolt_field::{Prime128Offset6A23801F as F, Ring, Zero};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

/// The dense table of `uniform` runs and `explicit` cells over `len` cells.
fn dense(uniform: &[(Range<usize>, F)], explicit: &[(usize, F)], len: usize) -> Vec<F> {
    let mut table = vec![F::zero(); len];
    for (run, value) in uniform {
        for cell in run.clone() {
            table[cell] += *value;
        }
    }
    for &(cell, value) in explicit {
        table[cell] += value;
    }
    table
}

/// The children of every pair of `pairs` below `count`, read through its
/// segments.
fn children(pairs: &QuadraticPairs<F>, count: usize) -> Vec<F> {
    let mut out = Vec::with_capacity(2 * count);
    pairs.for_each_segment(0..count, |segment, form| match form {
        PairSegment::Zero => out.extend(segment.flat_map(|_| [F::zero(); 2])),
        PairSegment::Uniform(value) => out.extend(segment.flat_map(|_| [value; 2])),
        PairSegment::Explicit(values) => {
            assert_eq!(values.len(), segment.len());
            out.extend(values.iter().flatten());
        }
    });
    out
}

/// Every round's pairs and bind agree with the dense table, for runs that
/// overlap, abut, have odd ends and carry explicit cells at their ends, in
/// their middles and in gaps.
#[test]
fn rounds_match_the_dense_table() {
    let mut rng = StdRng::seed_from_u64(5);
    let vars = 9;
    let len = 1usize << vars;
    for case in 0..40 {
        let runs = rng.gen_range(0..12);
        let uniform: Vec<(Range<usize>, F)> = (0..runs)
            .map(|_| {
                let start = rng.gen_range(0..len);
                let end = rng.gen_range(start..=len);
                (start..end, F::from_u64(rng.gen_range(1..5)))
            })
            .collect();
        let mut explicit: Vec<(usize, F)> = (0..rng.gen_range(0..30))
            .map(|_| (rng.gen_range(0..len), F::from_u64(rng.gen())))
            .collect();
        explicit.sort_unstable_by_key(|&(cell, _)| cell);
        let mut table = dense(&uniform, &explicit, len);
        let mut runs = QuadraticRuns::new(&uniform, &explicit);
        for round in 0..vars {
            let pairs = runs.pairs();
            assert_eq!(
                children(&pairs, table.len() / 2),
                table,
                "case {case} round {round}"
            );
            let r = F::from_u64(rng.gen());
            table = table
                .chunks_exact(2)
                .map(|pair| pair[0] + r * (pair[1] - pair[0]))
                .collect();
            runs = pairs.bind(r);
        }
        assert_eq!(runs.first(), table[0], "case {case}");
    }
}

/// Segments cover a window that starts and ends inside runs and gaps.
#[test]
fn segments_cover_a_window_inside_runs() {
    let uniform = [(4..20, F::from_u64(3)), (24..40, F::from_u64(5))];
    let pairs = QuadraticRuns::new(&uniform, &[(30, F::from_u64(7))]).pairs();
    let mut seen = Vec::new();
    pairs.for_each_segment(5..17, |segment, _| seen.push(segment));
    assert_eq!(seen, [5..10, 10..12, 12..15, 15..16, 16..17]);
}
