use super::*;
use akita_params::test_fixtures::{projected_l2_relation_geometry, ProjectedL2Fixture};
use akita_params::{FoldPredecessor, FoldProofShape};
use akita_projection::{project_and_l2_sq_i32, ProjectionImage};
use jolt_field::{One, Prime128Offset6A23801F, Ring, Zero};
use rand::{rngs::StdRng, Rng, SeedableRng};

type E = Prime128Offset6A23801F;

/// A one-chunk level whose response is one part and whose opening and inner
/// image are a second.
fn two_part_shape() -> ProjectedL2Shape {
    let fixture = ProjectedL2Fixture::new(1);
    let mut stored = fixture.stored();
    stored.parts.push(ProjectedL2Fixture::PART);
    stored.pieces[1].part = 1;
    stored.pieces[2].part = 1;
    let mut lp = fixture.lp.clone();
    lp.projected_l2 = Some(stored);
    let geometry = projected_l2_relation_geometry(&lp, &fixture.opening);
    FoldProofShape::derive(
        &lp,
        &fixture.opening,
        1,
        geometry,
        FoldPredecessor::Root,
        None,
    )
    .unwrap()
    .projected_l2()
    .unwrap()
    .clone()
}

fn member(cells: &SquareSetCells, index: usize) -> bool {
    match cells {
        SquareSetCells::Interval(span) => span.contains(&index),
        SquareSetCells::Plane {
            span,
            plane,
            planes,
        } => {
            span.contains(&index)
                && ((index - span.start) / planes.width()) % planes.count() == *plane
        }
    }
}

/// The response shift of a shifted instance.
const SHIFT: i128 = -37;

/// The digit-norm route at two fold digits with a shifted response.
fn shifted_shape() -> ProjectedL2Shape {
    let fixture = ProjectedL2Fixture::with_form(4, 2, ProjectedL2Fixture::stored_shifted_planes);
    let geometry = projected_l2_relation_geometry(&fixture.lp, &fixture.opening);
    FoldProofShape::derive(
        &fixture.lp,
        &fixture.opening,
        1,
        geometry,
        FoldPredecessor::Root,
        None,
    )
    .unwrap()
    .projected_l2()
    .unwrap()
    .clone()
}

/// A sparse witness over the full domain, its honest images and square sums,
/// and the transcript values of one level.
struct Instance {
    shape: ProjectedL2Shape,
    witness: Vec<i32>,
    seeds: Vec<[u8; 32]>,
    message: ProjectedL2Message,
    lambda: Vec<E>,
    batching: Vec<E>,
}

impl Instance {
    /// Nonzero witness digits placed in every square set, and as many placed
    /// anywhere in the domain.
    const DIGITS_PER_SET: usize = 32;

    fn new(rng: &mut StdRng) -> Self {
        Self::of(two_part_shape(), rng)
    }

    fn of(shape: ProjectedL2Shape, rng: &mut StdRng) -> Self {
        let domain = 1usize << shape.domain_vars();
        let cells = shape.square_set_cells().collect::<Vec<_>>();
        let mut witness = vec![0i32; domain];
        let mut place = |index: usize, rng: &mut StdRng| {
            let magnitude = rng.gen_range(1..=3);
            witness[index] = if rng.gen() { magnitude } else { -magnitude };
        };
        for cells in &cells {
            let members = (0..domain)
                .filter(|&index| member(cells, index))
                .collect::<Vec<_>>();
            for _ in 0..Self::DIGITS_PER_SET {
                place(members[rng.gen_range(0..members.len())], rng);
            }
        }
        for _ in 0..Self::DIGITS_PER_SET {
            place(rng.gen_range(0..domain), rng);
        }
        let seeds = (0..shape.parts().len())
            .map(|_| rng.gen())
            .collect::<Vec<[u8; 32]>>();
        let images = (0..shape.parts().len())
            .map(|part| {
                let restricted = (0..domain)
                    .map(|index| {
                        let in_part = shape
                            .square_sets()
                            .iter()
                            .zip(&cells)
                            .any(|(set, cells)| set.part() == part && member(cells, index));
                        if in_part {
                            witness[index]
                        } else {
                            0
                        }
                    })
                    .collect::<Vec<_>>();
                let plan = shape.projection_plan(part).unwrap();
                ProjectionImage::new(
                    project_and_l2_sq_i32(&plan, seeds[part], &restricted)
                        .unwrap()
                        .0,
                )
            })
            .collect();
        let square_sums = cells
            .iter()
            .map(|cells| {
                (0..domain)
                    .filter(|&index| member(cells, index))
                    .map(|index| witness[index].unsigned_abs().pow(2) as u128)
                    .sum()
            })
            .collect();
        let linear_sums = match shape.response_shift() {
            None => Vec::new(),
            Some(_) => cells
                .iter()
                .filter(|cells| matches!(cells, SquareSetCells::Plane { .. }))
                .map(|cells| {
                    (0..domain)
                        .filter(|&index| member(cells, index))
                        .map(|index| i128::from(witness[index]))
                        .sum()
                })
                .collect(),
        };
        let random = |count: usize, rng: &mut StdRng| {
            (0..count)
                .map(|_| E::from_u64(rng.gen()))
                .collect::<Vec<_>>()
        };
        let lambda = random(shape.image_challenges(), rng);
        let batching = random(shape.stage2_batching_coefficients(), rng);
        Self {
            shape,
            witness,
            seeds,
            message: ProjectedL2Message {
                images,
                square_sums,
                linear_sums,
            },
            lambda,
            batching,
        }
    }

    fn terms(&self) -> ProjectedL2Terms<E> {
        ProjectedL2Terms::new(
            &self.shape,
            &self.seeds,
            &self.message,
            &ProjectedL2LevelShifts {
                response: self.shape.response_shift().map(|_| SHIFT),
                ..ProjectedL2LevelShifts::default()
            },
            &self.lambda,
            &self.batching,
        )
        .unwrap()
    }

    /// The production weights at a point of the hypercube, given by its
    /// index in Akita's little-endian bit order.
    fn weights_at_vertex(
        &self,
        terms: &ProjectedL2Terms<E>,
        index: usize,
    ) -> RelationSumcheckWeights<E> {
        let point = (0..self.shape.domain_vars())
            .map(|bit| E::from_bool((index >> bit) & 1 == 1))
            .collect::<Vec<_>>();
        terms.norm_check::<E>().weights_at(&point).unwrap()
    }

    /// `Σ_x ω₀(x) + ω₁(x)·w(x) + ω₂(x)·w(x)(w(x) + 1)` over the hypercube.
    /// `ω₀` vanishes (`weights_are_low_degree_in_each_variable`), so only
    /// the witness's support contributes.
    fn hypercube_sum(&self) -> E {
        let terms = self.terms();
        self.witness
            .iter()
            .enumerate()
            .filter(|(_, &cell)| cell != 0)
            .map(|(index, &cell)| {
                let weights = self.weights_at_vertex(&terms, index);
                let w = E::from_i64(i64::from(cell));
                weights.linear * w + weights.quadratic * w * (w + E::one())
            })
            .sum()
    }
}

#[test]
fn weights_are_low_degree_in_each_variable() {
    let mut rng = StdRng::seed_from_u64(11);
    let instance = Instance::new(&mut rng);
    let terms = instance.terms();
    let norm_check = terms.norm_check::<E>();
    let mut point = (0..instance.shape.domain_vars())
        .map(|_| E::from_u64(rng.gen()))
        .collect::<Vec<_>>();
    for variable in 0..point.len() {
        let line = (0..4u64)
            .map(|t| {
                point[variable] = E::from_u64(t);
                norm_check.weights_at(&point).unwrap()
            })
            .collect::<Vec<_>>();
        point[variable] = E::from_u64(rng.gen());
        let linear = line
            .iter()
            .map(|weights| weights.linear)
            .collect::<Vec<_>>();
        let quadratic = line
            .iter()
            .map(|weights| weights.quadratic)
            .collect::<Vec<_>>();
        // Zero second and third differences: `ω₂` is affine and `ω₁` at most
        // quadratic along the line, so Stage 2 stays degree 3.
        assert_eq!(quadratic[2] - quadratic[1], quadratic[1] - quadratic[0]);
        assert_eq!(
            linear[3] - linear[0],
            (linear[2] - linear[1]) * E::from_u64(3)
        );
        assert!(line.iter().all(|weights| weights.public == E::zero()));
    }
}

#[test]
fn an_honest_witness_meets_the_claim_and_an_altered_message_does_not() {
    let mut rng = StdRng::seed_from_u64(13);
    let mut instance = Instance::new(&mut rng);
    let sum = instance.hypercube_sum();
    assert_eq!(instance.terms().norm_check::<E>().claim(), sum);

    instance.message.square_sums[1] += 1;
    assert_ne!(instance.terms().norm_check::<E>().claim(), sum);
    instance.message.square_sums[1] -= 1;
    instance.message.images[0].y[0] += 1;
    assert_ne!(instance.terms().norm_check::<E>().claim(), sum);
}

/// On a shifted level the linear sums enter the claim through their own
/// weights, which stay public-free; `−T·μ_Z` inverts the planes' weight sum
/// `1 + 8`.
#[test]
fn a_shifted_witness_meets_the_claim_through_its_linear_sums() {
    let mut rng = StdRng::seed_from_u64(17);
    let mut instance = Instance::of(shifted_shape(), &mut rng);
    assert_eq!(instance.message.linear_sums.len(), 2);
    let sum = instance.hypercube_sum();
    let terms = instance.terms();
    assert_eq!(terms.norm_check::<E>().claim(), sum);
    assert_eq!(
        *terms.response_shift_scale().unwrap() * E::from_u64(9),
        -E::from_i128(SHIFT)
    );

    instance.message.linear_sums[1] += 1;
    assert_ne!(instance.terms().norm_check::<E>().claim(), sum);
}
