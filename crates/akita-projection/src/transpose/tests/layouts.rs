//! The four-layer and twelve-group topologies against the forward pass, the
//! slab and point evaluators, the block folds and the response codec.

use core::ops::Range;
use jolt_field::{Ext2, Prime64Offset59 as G};

use super::*;
use crate::codec::ProjectionResponse;
use crate::forward::ProjectionInput;
use crate::plan::{
    CertifiedTopology, ProjectionLayout, TOPOLOGY_2L_12X_15_14, TOPOLOGY_3L_12X_15_16_14,
    TOPOLOGY_4L_12X_15_18_18_14, TOPOLOGY_4L_12X_15_22_22_14, TOPOLOGY_4L_4X_43_43_43_40,
    TOPOLOGY_5L_12X_15_18_18_18_14, TOPOLOGY_6L_12X_15_22_22_22_22_14,
};

type G2 = Ext2<G>;

/// Every new topology, at the smallest domains that exercise each layer.
const NEW_TOPOLOGIES: [(&CertifiedTopology, u32); 7] = [
    (&TOPOLOGY_2L_12X_15_14, 10),
    (&TOPOLOGY_3L_12X_15_16_14, 12),
    (&TOPOLOGY_4L_12X_15_18_18_14, 14),
    (&TOPOLOGY_4L_12X_15_22_22_14, 14),
    (&TOPOLOGY_5L_12X_15_18_18_18_14, 15),
    (&TOPOLOGY_6L_12X_15_22_22_22_22_14, 16),
    (&TOPOLOGY_4L_4X_43_43_43_40, 16),
];

fn small_cells(len: usize, salt: u64) -> Vec<i32> {
    let mut state = salt | 1;
    (0..len)
        .map(|_| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((state >> 33) % 5) as i32 - 2
        })
        .collect()
}

fn ext(i: u64) -> G2 {
    G2::new(G::from_u64(i * 7 + 3), G::from_u64(i * i + 1))
}

/// The forward image of a full-domain input equals `⟨Πᵀλ, z⟩` from the slab
/// evaluator; the point evaluator from the seed and from the sampled cores
/// equals the slab's multilinear extension; the folds agree at every bound
/// prefix; and the response codec round-trips the image.
#[test]
fn new_topologies_agree_with_forward_pass_slab_point_and_folds() {
    for (index, &(topology, nu_z)) in NEW_TOPOLOGIES.iter().enumerate() {
        for modulus in [Q64_MODULUS, Q128_MODULUS] {
            let plan = ProjectionPlan::certify(topology, modulus, nu_z, 1 << 40, 4096, 40).unwrap();
            assert_eq!(plan.topology(), topology);
            assert_eq!(plan.radices().iter().product::<usize>(), 1 << nu_z);
            let seed = [0x31 ^ index as u8; 32];
            let z = small_cells(plan.domain_len(), 77 + index as u64);
            let (y, sum_sq_z) = project_and_l2_sq_i32(&plan, seed, &z).unwrap();

            let response = ProjectionResponse::new(y.clone(), sum_sq_z);
            let bytes = response.encode_packed(&plan).unwrap();
            assert_eq!(bytes.len(), plan.packed_response_bytes());
            assert_eq!(
                ProjectionResponse::decode_packed(&plan, &bytes).unwrap(),
                response
            );

            if modulus == Q128_MODULUS {
                let lambda = deterministic_field_vec(plan.num_outputs(), 400 + index as u64);
                let point = deterministic_field_vec(nu_z as usize, 500 + index as u64);
                check_image(&plan, seed, &z, &y, &lambda, &point, field_from_i64);
                check_folds(plan, &lambda, &point);
            } else {
                let lambda: Vec<G2> = (0..plan.num_outputs() as u64).map(ext).collect();
                let point: Vec<G2> = (100..100 + u64::from(nu_z)).map(ext).collect();
                let lift = |v: i64| G2::from_i64(v);
                check_image(&plan, seed, &z, &y, &lambda, &point, lift);
                check_folds(plan, &lambda, &point);
            }
        }
    }
}

fn check_image<E: Field + 'static>(
    plan: &ProjectionPlan,
    seed: [u8; 32],
    z: &[i32],
    y: &[i64],
    lambda: &[E],
    point: &[E],
    lift: impl Fn(i64) -> E,
) {
    let name = plan.topology().name;
    let mut slab = vec![E::zero(); plan.domain_len()];
    eval_transpose_slab(plan, seed, lambda, 0, &mut slab).unwrap();
    let image: E = lambda.iter().zip(y).map(|(&l, &v)| l * lift(v)).sum();
    let cells: E = slab
        .iter()
        .zip(z)
        .map(|(&w, &v)| w * lift(i64::from(v)))
        .sum();
    assert_eq!(image, cells, "{name}");
    let expected = mle_eval_le_reference(&slab, point);
    assert_eq!(
        eval_transpose_at_point(plan, seed, lambda, point).unwrap(),
        expected,
        "{name}"
    );
    assert_eq!(
        Projection::sample(*plan, seed)
            .eval_transpose_at_point(lambda, point)
            .unwrap(),
        expected,
        "{name}"
    );
}

/// A forward-pass input of `cells` from cell `offset` on.
struct WindowInput<'a> {
    offset: usize,
    cells: &'a [i32],
}

impl ProjectionInput for WindowInput<'_> {
    type Summary = u128;

    fn support(&self) -> Range<usize> {
        self.offset..self.offset + self.cells.len()
    }

    fn empty_summary(&self) -> u128 {
        0
    }

    fn read(&self, start: usize, out: &mut [i32], summary: &mut u128) -> Result<u32, AkitaError> {
        out.fill(0);
        let mut max_abs = 0;
        for (cell, slot) in (start..start + out.len()).zip(out.iter_mut()) {
            if let Some(&value) = cell
                .checked_sub(self.offset)
                .and_then(|i| self.cells.get(i))
            {
                *slot = value;
                max_abs = max_abs.max(value.unsigned_abs());
                *summary += u128::from(value.unsigned_abs()).pow(2);
            }
        }
        Ok(max_abs)
    }

    fn merge(&self, summary: &mut u128, other: u128) {
        *summary += other;
    }
}

/// On a window across an upper-layer boundary of the full domain: the slab
/// entries equal the dense columns, the forward image of the window equals
/// `⟨Πᵀλ, z⟩`, the point evaluator from the seed equals the one from the
/// sampled cores, and the folds equal point evaluation on Boolean suffixes
/// at the bound prefixes where a layer ends.
fn check_window(plan: ProjectionPlan) {
    let nu_z = plan.nu_z() as usize;
    let seed = [nu_z as u8; 32];
    let projection = Projection::sample(plan, seed);
    let lambda = deterministic_field_vec(plan.num_outputs(), nu_z as u64);
    let lower: usize = plan.radices()[..plan.num_layers() - 1].iter().product();
    let offset = 3 * lower - 256;
    let z = small_cells(1536, nu_z as u64);
    let (y, sum_sq_z) = projection
        .project_input(&WindowInput { offset, cells: &z })
        .unwrap();
    assert_eq!(
        sum_sq_z,
        z.iter().map(|v| u128::from(v.unsigned_abs()).pow(2)).sum()
    );
    let mut slab = vec![F::zero(); z.len()];
    PreparedTranspose::new(&projection, &lambda)
        .unwrap()
        .evaluator()
        .eval_slab(offset, &mut slab)
        .unwrap();
    for cell in [0, 1, 255, 256, 257, 1535] {
        let column: F = projection
            .column_i128(offset + cell)
            .iter()
            .zip(&lambda)
            .map(|(&c, &l)| F::from_i128(c) * l)
            .sum();
        assert_eq!(slab[cell], column, "cell {cell}");
    }
    let image: F = lambda
        .iter()
        .zip(&y)
        .map(|(&l, &v)| l * field_from_i64(v))
        .sum();
    let cells: F = slab
        .iter()
        .zip(&z)
        .map(|(&w, &v)| w * field_from_i64(i64::from(v)))
        .sum();
    assert_eq!(image, cells);

    let point = deterministic_field_vec(nu_z, 7 * nu_z as u64);
    let expected = projection.eval_transpose_at_point(&lambda, &point).unwrap();
    assert_eq!(
        eval_transpose_at_point(&plan, seed, &lambda, &point).unwrap(),
        expected
    );

    let layer_ends: Vec<usize> = plan
        .radices()
        .iter()
        .scan(0, |bits, radix| {
            *bits += radix.trailing_zeros() as usize;
            Some(*bits)
        })
        .collect();
    let prepared = PreparedTranspose::new(&projection, &lambda).unwrap();
    let mut folds = prepared.folds();
    for k in 0..=nu_z {
        if k == 0 || k == 1 || layer_ends.contains(&k) || layer_ends.contains(&(k - 1)) {
            let blocks = 1usize << (nu_z - k);
            let sample: Vec<usize> = [0, blocks / 3, blocks - 1].into_iter().collect();
            for (&block, value) in sample.iter().zip(folds.blocks(&sample).unwrap()) {
                let full: Vec<F> = point[..k]
                    .iter()
                    .copied()
                    .chain((0..nu_z - k).map(|bit| F::from_u64(((block >> bit) & 1) as u64)))
                    .collect();
                assert_eq!(
                    value,
                    projection.eval_transpose_at_point(&lambda, &full).unwrap(),
                    "k {k}, block {block}"
                );
            }
        }
        if k < nu_z {
            folds.bind(point[k]).unwrap();
        }
    }
}

#[test]
fn four_layer_plan_agrees_on_a_window_of_its_domain() {
    let plan = ProjectionPlan::select_with_layout(
        ProjectionLayout::FourLayer,
        Q128_MODULUS,
        31,
        1 << 40,
        256,
        64,
    )
    .unwrap();
    assert_eq!(plan.topology(), &TOPOLOGY_4L_4X_43_43_43_40);
    check_window(plan);
}

#[test]
fn six_layer_twelve_group_plan_agrees_on_a_window_of_its_domain() {
    let plan = ProjectionPlan::select_with_layout(
        ProjectionLayout::TwelveGroup,
        Q128_MODULUS,
        26,
        1 << 34,
        1024,
        64,
    )
    .unwrap();
    assert_eq!(plan.topology(), &TOPOLOGY_6L_12X_15_22_22_22_22_14);
    check_window(plan);
}

/// The twelve-group plans whose leading layers run on lanes: one at
/// `ν = 13`, two at `ν = 16`.
#[test]
fn lane_twelve_group_plans_agree_on_a_window_of_their_domain() {
    for nu_z in [13, 16] {
        let plan = ProjectionPlan::select_with_layout(
            ProjectionLayout::TwelveGroup,
            Q128_MODULUS,
            nu_z,
            1 << 34,
            1024,
            64,
        )
        .unwrap();
        check_window(plan);
    }
}
