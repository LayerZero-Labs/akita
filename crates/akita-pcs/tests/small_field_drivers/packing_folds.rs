//! Exercise a fold or terminal at a chosen challenge and A dimension.
//! Production suffix policies omit some of these dimensions. The fixture
//! expands that domain and keeps the production field and security policy.

use super::small_field_drivers::single_group_roundtrip;
use crate::common::{init_rayon_pool, run_on_large_stack};
use akita_challenges::{PackingChallengeRoute, SparseChallengeConfig};
use akita_config::{
    proof_optimized::{fp128, fp32, fp64},
    CommitmentConfig, RingDimensionSchedule, TrustedScheduleCatalog, ValidatedScheduleCatalog,
};
use akita_error::AkitaError;
use akita_params::{
    DecompositionParams, OpeningMethod, PolynomialGroupLayout, SisModulusProfileId,
};
use akita_planner::TestRelationModeFilter;
use jolt_field::{CanonicalEncoding, ExtField, Ring};
use rand::{rngs::StdRng, Rng, SeedableRng};

#[derive(Clone)]
struct Packing<C>(std::marker::PhantomData<C>);

impl<C: CommitmentConfig> CommitmentConfig for Packing<C> {
    type Field = C::Field;
    type ExtField = C::ExtField;
    const RING_DIMENSION_SCHEDULE: RingDimensionSchedule = RingDimensionSchedule {
        num_search_levels: akita_schedules::ADAPTIVE_SEARCH_LEVELS,
        suffix_dimensions: &[64, 128, 256],
        potential_a_dimensions: &[64, 128, 256],
        potential_b_dimensions: &[64, 128, 256],
        potential_d_dimensions: &[64, 128, 256],
    };

    fn schedule_family_name() -> &'static str {
        C::schedule_family_name()
    }
    fn decomposition() -> DecompositionParams {
        C::decomposition()
    }
    fn ring_challenge_config(d: usize) -> Result<SparseChallengeConfig, AkitaError> {
        C::ring_challenge_config(d)
    }
    fn sis_modulus_profile() -> SisModulusProfileId {
        C::sis_modulus_profile()
    }
    fn opening_basis_range() -> (u32, u32) {
        (3, 4)
    }
    fn committed_source_class() -> akita_params::sis::CommittedSourceClass {
        C::committed_source_class()
    }
}

fn assert_invalid_occurrences_rejected<C: CommitmentConfig>(catalog: &TrustedScheduleCatalog<C>) {
    let row = catalog.rows().next().unwrap();
    let schedule = row.schedule();
    let fold = &schedule.recursive_folds[2].params;
    let profiles = row.profiles();
    let policy = catalog.policy();
    // Mutate a valid, auditable row. Both the schedule and the standalone
    // grinding plan must reject before any transcript draw.
    for edit in [
        "family",
        "groups",
        "polynomials",
        "chunks",
        "prefix",
        "basis",
        "level",
    ] {
        let mut bad = schedule.clone();
        let params = &mut bad.recursive_folds[2].params;
        match edit {
            "family" => {
                params.own_group_mut().opening.fold_challenge_config =
                    SparseChallengeConfig::production_for_ring_dim(64).unwrap()
            }
            "groups" => {
                *params = akita_params::CommittedGroupParams::try_new(
                    vec![*fold.own_group(); 2],
                    fold.open_matrix,
                    fold.payload_mode,
                    fold.ring_relation_mode,
                    fold.source_encoding,
                    fold.witness_chunk,
                )
                .unwrap()
            }
            "polynomials" => {
                params.own_group_mut().profile.group =
                    PolynomialGroupLayout::new(fold.group().num_vars(), 2)
            }
            "chunks" => params.witness_chunk.num_chunks = 2,
            "prefix" => params
                .set_setup_prefix(Some(akita_params::scheduled_setup_prefix(
                    64,
                    *fold.own_group(),
                )))
                .unwrap(),
            "basis" => params.own_group_mut().opening.log_basis_open = 2,
            "level" => {}
            _ => unreachable!(),
        }
        let layout = params
            .opening_layout_for_final_group(params.group())
            .unwrap();
        let level = if edit == "level" { 2 } else { 3 };
        assert!(
            akita_params::fold_challenge_runs(level, params, &layout).is_err(),
            "{edit}"
        );
        if edit == "level" {
            bad.recursive_folds[1].params = fold.clone();
        }
        assert!(bad.validate_structure().is_err(), "{edit}");
        assert!(
            ValidatedScheduleCatalog::try_new(
                C::schedule_family_name(),
                [(profiles.clone(), bad)],
                policy,
                C::ring_challenge_config,
            )
            .is_err(),
            "{edit}"
        );
    }
}

// L2 diagnostics require all four pairs. Linf needs an identity embedding
// and a proper subring to distinguish the two recovery dimensions.
fn cases(terminal: bool) -> impl Iterator<Item = (usize, usize, PackingChallengeRoute)> {
    use PackingChallengeRoute::{Linf, L2};
    [(64, 64), (128, 128), (64, 128), (128, 256)]
        .into_iter()
        .map(|(s, d)| (s, d, L2))
        .chain(
            [(128, 128, Linf), (64, 128, Linf)]
                .into_iter()
                .filter(move |_| terminal),
        )
}

macro_rules! packing_proofs {
    ($test:ident, $profile:ident, $terminal:literal) => {
        #[test]
        fn $test() {
            init_rayon_pool();
            run_on_large_stack(|| {
                type C = Packing<$profile::Dense>;
                type F = <C as CommitmentConfig>::Field;
                type E = <C as CommitmentConfig>::ExtField;
                let nv = 16;
                let level = 3;
                let terminal = $terminal;
                for (s, d_a, route) in cases(terminal) {
                    let opening_method = OpeningMethod::SubringCoefficientPacking {
                        challenge_subring_dimension: s,
                    };
                    let filter = if terminal {
                        TestRelationModeFilter::ForceTerminal { level, opening_method, route, d_a }
                    } else {
                        TestRelationModeFilter::ForceFold {
                            level,
                            opening_method,
                            ring_relation_mode: akita_params::RingRelationMode::ReducedEvaluation,
                            route,
                            d_a,
                        }
                    };
                    let catalog = crate::common::forced_catalog::<C>(nv, filter);
                    if !terminal && (s, d_a) == (64, 64) {
                        assert_invalid_occurrences_rejected(&catalog);
                    }
                    let proofs = if cfg!(feature = "response-model-diagnostics") && route == PackingChallengeRoute::L2 {
                        3
                    } else {
                        1
                    };
                    for sample in 0..proofs {
                        let seed = ((F::MODULUS_BITS as u64) << 48)
                            | ((d_a as u64) << 32)
                            | ((s as u64) << 16)
                            | (u64::from(terminal) << 8)
                            | sample;
                        let mut rng = StdRng::seed_from_u64(seed);
                        let evals: Vec<F> = (0..1usize << nv)
                            .map(|_| F::from_u128_reduced(rng.gen()))
                            .collect();
                        let poly =
                            akita_cpu_backend::DensePoly::from_field_evals(nv, &evals).unwrap();
                        let point: Vec<E> = (0..nv)
                            .map(|_| E::from_base_fn(|_| F::from_u128_reduced(rng.gen())))
                            .collect();
                        let expected = akita_params::lagrange_weights(&point)
                            .unwrap()
                            .iter()
                            .zip(evals)
                            .fold(E::from_u64(0), |acc, (&w, f)| acc + w * E::lift_base(f));
                        eprintln!(
                            "{}packing proof profile={} s={s} d_A={d_a} seed={seed} route={route:?}",
                            if terminal { "terminal " } else { "" },
                            stringify!($profile),
                        );
                        single_group_roundtrip(
                            akita_pcs::AkitaCommitmentScheme::new(catalog.clone()),
                            nv,
                            &poly,
                            point,
                            expected,
                            if terminal { b"packing/terminal" } else { b"packing/reduced/l2" },
                            stringify!($test),
                        );
                    }
                }
            });
        }
    };
}

packing_proofs!(reduced_packing_l2_fp128, fp128, false);
packing_proofs!(reduced_packing_l2_fp64, fp64, false);
packing_proofs!(reduced_packing_l2_fp32, fp32, false);

packing_proofs!(terminal_packing_fp128, fp128, true);
packing_proofs!(terminal_packing_fp64, fp64, true);
packing_proofs!(terminal_packing_fp32, fp32, true);
