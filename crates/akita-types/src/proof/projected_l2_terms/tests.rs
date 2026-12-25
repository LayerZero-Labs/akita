use super::*;
use akita_algebra::poly::multilinear_eval;
use akita_params::test_fixtures::{projected_l2_relation_geometry, ProjectedL2Fixture};
use akita_params::{FoldPredecessor, FoldProofShape};
use akita_projection::{eval_transpose_slab, project_and_l2_sq_i32, ProjectionImage};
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

/// A witness over the full domain, its honest images and square sums, and
/// the transcript values of one level.
struct Instance {
    shape: ProjectedL2Shape,
    witness: Vec<i32>,
    seeds: Vec<[u8; 32]>,
    message: ProjectedL2Message,
    lambda: Vec<E>,
    batching: Vec<E>,
}

impl Instance {
    fn new(rng: &mut StdRng) -> Self {
        let shape = two_part_shape();
        let domain = 1usize << shape.domain_vars();
        let witness = (0..domain)
            .map(|_| rng.gen_range(-3..=3))
            .collect::<Vec<i32>>();
        let cells = shape.square_set_cells().collect::<Vec<_>>();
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
            &self.lambda,
            &self.batching,
        )
        .unwrap()
    }

    /// `ω₁` and `ω₂` over the full domain, from the square sets' membership
    /// and the parts' transpose tables.
    fn weight_tables(&self) -> (Vec<E>, Vec<E>) {
        let domain = 1usize << self.shape.domain_vars();
        let cells = self.shape.square_set_cells().collect::<Vec<_>>();
        let squares = self.shape.square_sets().len();
        let mut linear = vec![E::zero(); domain];
        let mut quadratic = vec![E::zero(); domain];
        let mut lambda = self.lambda.as_slice();
        for part in 0..self.shape.parts().len() {
            let plan = self.shape.projection_plan(part).unwrap();
            let (part_lambda, rest) = lambda.split_at(plan.num_outputs());
            lambda = rest;
            let mut transpose = vec![E::zero(); domain];
            eval_transpose_slab(&plan, self.seeds[part], part_lambda, 0, &mut transpose).unwrap();
            for (index, entry) in linear.iter_mut().enumerate() {
                let in_part = self
                    .shape
                    .square_sets()
                    .iter()
                    .zip(&cells)
                    .any(|(set, cells)| set.part() == part && member(cells, index));
                if in_part {
                    *entry += self.batching[squares + part] * transpose[index];
                }
            }
        }
        for (cells, &batching) in cells.iter().zip(&self.batching) {
            for index in (0..domain).filter(|&index| member(cells, index)) {
                linear[index] -= batching;
                quadratic[index] += batching;
            }
        }
        (linear, quadratic)
    }

    /// `Σ_x ω₁(x)·w(x) + ω₂(x)·w(x)(w(x) + 1)` over the hypercube.
    fn hypercube_sum(&self) -> E {
        let (linear, quadratic) = self.weight_tables();
        self.witness
            .iter()
            .zip(linear.iter().zip(&quadratic))
            .map(|(&cell, (&linear, &quadratic))| {
                let w = E::from_i64(i64::from(cell));
                linear * w + quadratic * w * (w + E::one())
            })
            .sum()
    }
}

#[test]
fn weights_equal_the_extensions_of_the_weight_tables() {
    let mut rng = StdRng::seed_from_u64(11);
    let instance = Instance::new(&mut rng);
    let terms = instance.terms();
    let point = (0..instance.shape.domain_vars())
        .map(|_| E::from_u64(rng.gen()))
        .collect::<Vec<_>>();
    let weights = terms.norm_check::<E>().weights_at(&point).unwrap();
    // `χ̃_{P_j}·ṽ_j` is a product of two extensions, not the extension of the
    // product table, so the linear weight is rebuilt from per-part factors.
    let domain = 1usize << instance.shape.domain_vars();
    let cells = instance.shape.square_set_cells().collect::<Vec<_>>();
    let squares = instance.shape.square_sets().len();
    let indicator = |cells: &SquareSetCells| {
        let table = (0..domain)
            .map(|index| E::from_bool(member(cells, index)))
            .collect::<Vec<_>>();
        multilinear_eval(&table, &point).unwrap()
    };
    let mut linear = E::zero();
    let mut quadratic = E::zero();
    let mut part_indicators = vec![E::zero(); instance.shape.parts().len()];
    for ((cells, set), &batching) in cells
        .iter()
        .zip(instance.shape.square_sets())
        .zip(&instance.batching)
    {
        let value = indicator(cells);
        part_indicators[set.part()] += value;
        linear -= batching * value;
        quadratic += batching * value;
    }
    let mut lambda = instance.lambda.as_slice();
    for (part, part_indicator) in part_indicators.into_iter().enumerate() {
        let plan = instance.shape.projection_plan(part).unwrap();
        let (part_lambda, rest) = lambda.split_at(plan.num_outputs());
        lambda = rest;
        let mut transpose = vec![E::zero(); domain];
        eval_transpose_slab(&plan, instance.seeds[part], part_lambda, 0, &mut transpose).unwrap();
        linear += instance.batching[squares + part]
            * part_indicator
            * multilinear_eval(&transpose, &point).unwrap();
    }
    assert_eq!(weights.public, E::zero());
    assert_eq!(weights.linear, linear);
    assert_eq!(weights.quadratic, quadratic);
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
