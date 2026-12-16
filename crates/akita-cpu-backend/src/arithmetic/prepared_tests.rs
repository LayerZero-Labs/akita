use super::{CpuBackend, CpuPreparedSetup};
use crate::opaque::RingSwitchRelationView;
use crate::opaque::{ComputeBackendSetup, DigitRowsComputeBackend};
use crate::opaque::{RingSwitchRelationKernel, RingSwitchRelationPlan};
use crate::AkitaProverSetup;
use akita_challenges::FoldChallengeDistribution;
use akita_params::MAX_I8_LOG_BASIS;
use akita_params::{CommittedGroupParams, SetupMatrixCapacity, SisModulusProfileId};
use akita_types::{NttCacheKey, NttTransformDomain};
use jolt_field::Prime64Offset59;
use std::sync::atomic::Ordering;
use std::sync::Arc;

pub(super) type F = Prime64Offset59;
pub(super) const D: usize = 64;

fn setup_capacity(num_ring_elements: usize) -> SetupMatrixCapacity {
    SetupMatrixCapacity {
        num_field_elements: num_ring_elements * D,
    }
}

pub(super) fn prepared() -> CpuPreparedSetup<F> {
    let setup = AkitaProverSetup::<F>::generate_with_capacity(8, 1, setup_capacity(D)).unwrap();
    CpuBackend::<F, F>::for_arithmetic_tests()
        .prepare_setup(&setup)
        .unwrap()
}

#[test]
fn cpu_prepared_setup_identity_rejects_mismatched_setup() {
    let setup_a = AkitaProverSetup::<F>::generate_with_capacity(8, 1, setup_capacity(D)).unwrap();
    let setup_b = AkitaProverSetup::<F>::generate_with_capacity(9, 1, setup_capacity(D)).unwrap();
    let prepared = CpuBackend::<F, F>::for_arithmetic_tests()
        .prepare_setup(&setup_a)
        .unwrap();

    CpuBackend::<F, F>::for_arithmetic_tests()
        .validate_prepared_setup(&prepared, setup_a.expanded.as_ref())
        .expect("matching setup");
    assert!(
        CpuBackend::<F, F>::for_arithmetic_tests()
            .validate_prepared_setup(&prepared, setup_b.expanded.as_ref())
            .is_err(),
        "prepared context must stay bound to the setup used to create it"
    );
}

#[test]
fn cpu_prepared_setup_identity_accepts_equivalent_setup() {
    let setup_a = AkitaProverSetup::<F>::generate_with_capacity(8, 1, setup_capacity(D)).unwrap();
    let setup_b = AkitaProverSetup::<F>::generate_with_capacity(8, 1, setup_capacity(D)).unwrap();
    assert!(!Arc::ptr_eq(&setup_a.expanded, &setup_b.expanded));

    let prepared = CpuBackend::<F, F>::for_arithmetic_tests()
        .prepare_setup(&setup_a)
        .unwrap();

    CpuBackend::<F, F>::for_arithmetic_tests()
        .validate_prepared_setup(&prepared, setup_b.expanded.as_ref())
        .expect("equivalent deterministic setup should validate");
}

#[test]
fn cpu_prepared_setup_reports_checked_crt_capacity_profile() {
    let prepared = prepared();
    CpuBackend::<F, F>::for_arithmetic_tests()
        .digit_rows::<D>(&prepared, 1, &[&[[1i8; D]]], 2)
        .expect("build exact NTT prefix");
    let profile = prepared.shared_ntt_profile(D).expect("profile");

    assert_eq!(profile.profile_id, "Q64/3xi32");
    assert_eq!(profile.num_primes, 3);
    assert_eq!(profile.limb_bits, 32);
    assert_eq!(profile.max_i8_log_basis, MAX_I8_LOG_BASIS);
    assert!(profile.balanced_digit_safe_width > 0);
    assert!(profile.raw_i8_safe_width > 0);
}

#[test]
fn prepare_setup_starts_with_empty_ntt_cache() {
    let setup = AkitaProverSetup::<F>::generate_with_capacity(8, 1, setup_capacity(D)).unwrap();
    let prepared = CpuBackend::<F, F>::for_arithmetic_tests()
        .prepare_setup(&setup)
        .expect("prepared");
    assert_eq!(prepared.shared_ntt_cache_bytes(), 0);
    assert!(prepared.shared_ntt.lock().unwrap().is_empty());
}

#[test]
fn cpu_prepared_setup_builds_only_requested_ntt_slots() {
    let setup = AkitaProverSetup::<F>::generate_with_capacity(8, 1, setup_capacity(D)).unwrap();
    let prepared = CpuBackend::<F, F>::for_arithmetic_tests()
        .prepare_setup(&setup)
        .expect("prepared");
    let partial_key = NttCacheKey {
        ring_d: D,
        num_ring_elements: 1,
        domain: NttTransformDomain::Negacyclic,
    };
    CpuBackend::<F, F>::for_arithmetic_tests()
        .ensure_ntt_slot(&prepared, partial_key)
        .expect("warm partial slot");
    assert!(prepared.shared_ntt_cache_bytes() > 0);
    let cache = prepared.shared_ntt.lock().unwrap();
    assert!(cache.contains_key(&partial_key));
    assert_eq!(cache.len(), 1);
    drop(cache);
    let miss = NttCacheKey {
        ring_d: D,
        num_ring_elements: 99_999,
        domain: NttTransformDomain::Negacyclic,
    };
    assert!(!prepared.shared_ntt.lock().unwrap().contains_key(&miss));
}

#[test]
fn larger_initialized_prefix_covers_smaller_request() {
    let prepared = prepared();
    let covering_key = NttCacheKey {
        ring_d: D,
        num_ring_elements: 8,
        domain: NttTransformDomain::Negacyclic,
    };
    CpuBackend::<F, F>::for_arithmetic_tests()
        .ensure_ntt_slot(&prepared, covering_key)
        .expect("warm covering prefix");

    prepared
        .with_shared_ntt::<D, _>(
            NttCacheKey::from_matrix_shape(D, 1, 3, NttTransformDomain::Negacyclic).unwrap(),
            |_ntt| Ok(()),
        )
        .expect("reuse covering prefix");

    assert_eq!(prepared.ntt_slot_build_count.load(Ordering::Relaxed), 1);
    let cache = prepared.shared_ntt.lock().unwrap();
    assert_eq!(cache.len(), 1);
    assert!(cache.contains_key(&covering_key));
}

#[test]
fn larger_request_replaces_smaller_cached_prefix() {
    let prepared = prepared();
    let small = NttCacheKey {
        ring_d: D,
        num_ring_elements: 3,
        domain: NttTransformDomain::Negacyclic,
    };
    let large = NttCacheKey {
        ring_d: D,
        num_ring_elements: 8,
        domain: NttTransformDomain::Negacyclic,
    };
    CpuBackend::<F, F>::for_arithmetic_tests()
        .ensure_ntt_slot(&prepared, small)
        .expect("warm small prefix");
    CpuBackend::<F, F>::for_arithmetic_tests()
        .ensure_ntt_slot(&prepared, large)
        .expect("grow to larger prefix");

    let cache = prepared.shared_ntt.lock().unwrap();
    assert_eq!(cache.len(), 1);
    assert!(cache.contains_key(&large));
}

#[test]
fn failed_growth_retains_smaller_cached_prefix() {
    let prepared = prepared();
    let small = NttCacheKey {
        ring_d: D,
        num_ring_elements: 3,
        domain: NttTransformDomain::Negacyclic,
    };
    let oversized = NttCacheKey {
        ring_d: D,
        num_ring_elements: D + 1,
        domain: NttTransformDomain::Negacyclic,
    };

    CpuBackend::<F, F>::for_arithmetic_tests()
        .ensure_ntt_slot(&prepared, small)
        .expect("warm small prefix");
    assert!(CpuBackend::<F, F>::for_arithmetic_tests()
        .ensure_ntt_slot(&prepared, oversized)
        .is_err());
    CpuBackend::<F, F>::for_arithmetic_tests()
        .ensure_ntt_slot(&prepared, small)
        .expect("failed growth must leave the smaller prefix usable");

    let cache = prepared.shared_ntt.lock().unwrap();
    assert_eq!(cache.len(), 1);
    assert!(cache.contains_key(&small));
}

#[test]
fn concurrent_prefix_growth_retains_only_the_maximum() {
    let prepared = prepared();
    std::thread::scope(|scope| {
        for num_ring_elements in [2, 5, 3, 8, 4, 7] {
            let prepared = &prepared;
            scope.spawn(move || {
                CpuBackend::<F, F>::for_arithmetic_tests()
                    .ensure_ntt_slot(
                        prepared,
                        NttCacheKey {
                            ring_d: D,
                            num_ring_elements,
                            domain: NttTransformDomain::Cyclic,
                        },
                    )
                    .expect("grow shared NTT prefix");
            });
        }
    });

    let cache = prepared.shared_ntt.lock().unwrap();
    assert_eq!(cache.len(), 1);
    assert!(cache.contains_key(&NttCacheKey {
        ring_d: D,
        num_ring_elements: 8,
        domain: NttTransformDomain::Cyclic,
    }));
}

#[test]
fn failed_oversized_warm_does_not_cover_valid_request() {
    let prepared = prepared();
    let oversized = NttCacheKey {
        ring_d: D,
        num_ring_elements: D + 1,
        domain: NttTransformDomain::Negacyclic,
    };
    let valid = NttCacheKey {
        ring_d: D,
        num_ring_elements: 3,
        domain: NttTransformDomain::Negacyclic,
    };

    assert!(CpuBackend::<F, F>::for_arithmetic_tests()
        .ensure_ntt_slot(&prepared, oversized)
        .is_err());
    assert!(prepared.shared_ntt.lock().unwrap().is_empty());
    CpuBackend::<F, F>::for_arithmetic_tests()
        .ensure_ntt_slot(&prepared, valid)
        .expect("failed oversized warm must not poison a valid prefix");

    let cache = prepared.shared_ntt.lock().unwrap();
    assert_eq!(cache.len(), 1);
    assert!(cache.contains_key(&valid));
    assert_eq!(prepared.ntt_slot_build_count.load(Ordering::Relaxed), 2);
}

#[test]
fn concurrent_failed_growth_leaves_valid_prefix_recoverable() {
    let prepared = prepared();
    let oversized = NttCacheKey {
        ring_d: D,
        num_ring_elements: D + 1,
        domain: NttTransformDomain::Cyclic,
    };
    let valid = NttCacheKey {
        ring_d: D,
        num_ring_elements: 8,
        domain: NttTransformDomain::Cyclic,
    };

    std::thread::scope(|scope| {
        let failed = scope.spawn(|| {
            CpuBackend::<F, F>::for_arithmetic_tests().ensure_ntt_slot(&prepared, oversized)
        });
        let warmed = scope
            .spawn(|| CpuBackend::<F, F>::for_arithmetic_tests().ensure_ntt_slot(&prepared, valid));
        assert!(failed.join().expect("oversized warm thread").is_err());
        warmed
            .join()
            .expect("valid warm thread")
            .expect("valid warm must retry a failed covering entry");
    });
    CpuBackend::<F, F>::for_arithmetic_tests()
        .ensure_ntt_slot(&prepared, valid)
        .expect("valid prefix remains available after failed growth");

    let cache = prepared.shared_ntt.lock().unwrap();
    assert_eq!(cache.len(), 1);
    assert!(cache.contains_key(&valid));
}

#[test]
fn ring_switch_d_role_prepares_both_domains_at_exact_extent() {
    let prepared = prepared();
    let e_hat = vec![[1i8; D]; 5];
    let t_hat = vec![[1i8; D]; 3];
    CpuBackend::<F, F>::for_arithmetic_tests()
        .relation_rows(
            &prepared,
            RingSwitchRelationView {
                e_hat: &e_hat,
                t_hat: &t_hat,
            },
            RingSwitchRelationPlan {
                n_d: 2,
                n_b: 1,
                n_a: 0,
                log_basis_open: 2,
                log_basis_outer: 2,
            },
        )
        .expect("ring-switch rows");

    let cache = prepared.shared_ntt.lock().unwrap();
    assert!(cache.contains_key(&NttCacheKey {
        ring_d: D,
        num_ring_elements: 10,
        domain: NttTransformDomain::Cyclic,
    }));
    assert!(cache.contains_key(&NttCacheKey {
        ring_d: D,
        num_ring_elements: 10,
        domain: NttTransformDomain::Negacyclic,
    }));
    assert_eq!(cache.len(), 2);
}

#[test]
fn cyclic_only_ring_switch_rows_do_not_prepare_negacyclic_state() {
    let prepared = prepared();
    let t_hat = vec![[1i8; D]; 3];

    let rows = CpuBackend::<F, F>::for_arithmetic_tests()
        .relation_rows(
            &prepared,
            RingSwitchRelationView {
                e_hat: &[],
                t_hat: &t_hat,
            },
            RingSwitchRelationPlan {
                n_d: 0,
                n_b: 2,
                n_a: 0,
                log_basis_open: 2,
                log_basis_outer: 2,
            },
        )
        .expect("B-only ring-switch rows");

    assert_eq!(rows.b_cyclic.len(), 2);
    assert!(rows.d_negacyclic.is_empty());
    assert!(rows.d_cyclic.is_empty());
    assert!(rows.a_quotients.is_empty());
    let cache = prepared.shared_ntt.lock().unwrap();
    assert!(cache.contains_key(&NttCacheKey {
        ring_d: D,
        num_ring_elements: 6,
        domain: NttTransformDomain::Cyclic,
    }));
    assert_eq!(cache.len(), 1);
}

#[test]
fn relation_prewarm_joins_d_a_b_prefixes_before_kernel_execution() {
    let params = CommittedGroupParams::params_only(
        SisModulusProfileId::Q64Offset59,
        D,
        2,
        2,
        3,
        1,
        FoldChallengeDistribution::pm1_only(1),
    )
    .with_decomp(4, 8, 1, 2, 2)
    .expect("relation cache test params");
    let open = params.open();
    let extent = |rows, width| akita_error::checked::product([rows, width]).unwrap();
    let cyclic_extent = [
        extent(open.matrix.output_rank(), open.matrix.input_width()),
        extent(
            params.inner().matrix.output_rank(),
            params.inner().matrix.input_width(),
        ),
        extent(
            params.outer().matrix.output_rank(),
            params.outer().matrix.input_width(),
        ),
    ]
    .into_iter()
    .max()
    .unwrap();
    let negacyclic_extent = [
        extent(open.matrix.output_rank(), open.matrix.input_width()),
        extent(
            params.inner().matrix.output_rank(),
            params.inner().matrix.input_width(),
        ),
    ]
    .into_iter()
    .max()
    .unwrap();
    let setup = AkitaProverSetup::<F>::generate_with_capacity(
        8,
        1,
        setup_capacity(cyclic_extent.max(negacyclic_extent)),
    )
    .unwrap();
    let backend = CpuBackend::<F, F>::for_arithmetic_tests();
    let prepared = backend.prepare_setup(&setup).unwrap();

    super::requirements::warm_relation_ntt_cache(&backend, &prepared, &params)
        .expect("warm joined relation prefixes");

    let metrics = prepared.shared_ntt_cache_metrics().unwrap();
    assert_eq!(metrics.len(), 2);
    assert!(metrics.iter().any(|metric| {
        metric.key
            == NttCacheKey {
                ring_d: D,
                num_ring_elements: cyclic_extent,
                domain: NttTransformDomain::Cyclic,
            }
    }));
    assert!(metrics.iter().any(|metric| {
        metric.key
            == NttCacheKey {
                ring_d: D,
                num_ring_elements: negacyclic_extent,
                domain: NttTransformDomain::Negacyclic,
            }
    }));
    assert_eq!(prepared.ntt_slot_build_count(), 2);

    for key in [
        NttCacheKey::from_matrix_shape(
            D,
            open.matrix.output_rank(),
            open.matrix.input_width(),
            NttTransformDomain::Negacyclic,
        )
        .unwrap(),
        NttCacheKey::from_matrix_shape(
            D,
            open.matrix.output_rank(),
            open.matrix.input_width(),
            NttTransformDomain::Cyclic,
        )
        .unwrap(),
        NttCacheKey::from_matrix_shape(
            D,
            params.inner().matrix.output_rank(),
            params.inner().matrix.input_width(),
            NttTransformDomain::Negacyclic,
        )
        .unwrap(),
        NttCacheKey::from_matrix_shape(
            D,
            params.inner().matrix.output_rank(),
            params.inner().matrix.input_width(),
            NttTransformDomain::Cyclic,
        )
        .unwrap(),
        NttCacheKey::from_matrix_shape(
            D,
            params.outer().matrix.output_rank(),
            params.outer().matrix.input_width(),
            NttTransformDomain::Cyclic,
        )
        .unwrap(),
    ] {
        backend.ensure_ntt_slot(&prepared, key).unwrap();
    }
    assert_eq!(prepared.ntt_slot_build_count(), 2);
}

fn prepared_with_small_modulus_key() -> (CpuPreparedSetup<F>, akita_params::SmallModulusMatrixKey) {
    let mut setup = AkitaProverSetup::<F>::generate_with_capacity(8, 1, setup_capacity(D)).unwrap();
    let prime = akita_params::SmallCommitPrime::try_new(12_289).expect("prime");
    let key = akita_params::SmallModulusMatrixKey::new(prime, D, 4, 512);
    Arc::make_mut(&mut setup.expanded)
        .set_small_modulus_matrices(&[key])
        .expect("matrix of the key");
    let prepared = CpuBackend::<F, F>::for_arithmetic_tests()
        .prepare_setup(&setup)
        .expect("prepared");
    (prepared, key)
}

/// Address of the published transform form a use of `key` runs on.
fn published_single_prime_matrix(
    prepared: &CpuPreparedSetup<F>,
    key: akita_params::SmallModulusMatrixKey,
) -> usize {
    prepared
        .with_single_prime_matrix::<D, _>(key, |matrix| {
            assert_eq!(matrix.num_rows(), 4);
            assert_eq!(matrix.num_cols(), 512);
            Ok(core::ptr::from_ref(matrix) as usize)
        })
        .expect("transform form of the key")
}

#[test]
fn concurrent_first_uses_of_a_small_modulus_key_publish_one_transform() {
    const USES: usize = 8;
    let (prepared, key) = prepared_with_small_modulus_key();
    let start = std::sync::Barrier::new(USES);
    let published = std::thread::scope(|scope| {
        let uses = (0..USES)
            .map(|_| {
                scope.spawn(|| {
                    start.wait();
                    published_single_prime_matrix(&prepared, key)
                })
            })
            .collect::<Vec<_>>();
        uses.into_iter()
            .map(|handle| handle.join().expect("use of the key"))
            .collect::<Vec<_>>()
    });
    // Overlapping first uses may each build a candidate; one is published
    // and every use runs on it.
    assert!(published.iter().all(|&matrix| matrix == published[0]));
    let builds = prepared.single_prime_build_count.load(Ordering::Relaxed);
    assert!((1..=USES).contains(&builds), "builds: {builds}");
    assert_eq!(published_single_prime_matrix(&prepared, key), published[0]);
    assert_eq!(
        prepared.single_prime_build_count.load(Ordering::Relaxed),
        builds
    );
}

/// The first use runs on a thread outside the pool. Before its build starts
/// the parallel transform loops, every worker of the pool has been handed a
/// use of the same key. A build that held a lock those uses wait on would
/// find no worker for its loops.
#[cfg(feature = "parallel")]
#[test]
fn first_use_of_a_small_modulus_key_does_not_wait_on_the_pool_it_feeds() {
    use crate::cache::tests::{set_build_hook, watchdog};
    use std::sync::mpsc;
    use std::time::Duration;

    watchdog(Duration::from_secs(120), || {
        let (prepared, key) = prepared_with_small_modulus_key();
        let prepared = Arc::new(prepared);
        let workers = rayon::current_num_threads();
        let (started_tx, started_rx) = mpsc::channel();
        let (published_tx, published_rx) = mpsc::channel();
        let in_pool = Arc::clone(&prepared);
        set_build_hook(move || {
            for _ in 0..workers {
                let prepared = Arc::clone(&in_pool);
                let started = started_tx.clone();
                let published = published_tx.clone();
                rayon::spawn(move || {
                    started.send(()).expect("first use is listening");
                    let matrix = published_single_prime_matrix(&prepared, key);
                    published.send(matrix).expect("test is listening");
                });
            }
            for _ in 0..workers {
                started_rx.recv().expect("pool use started");
            }
            Ok(())
        });
        let first = published_single_prime_matrix(&prepared, key);
        for _ in 0..workers {
            let matrix = published_rx
                .recv_timeout(Duration::from_secs(60))
                .expect("pool use of the key ended");
            assert_eq!(matrix, first);
        }
        let builds = prepared.single_prime_build_count.load(Ordering::Relaxed);
        assert!((1..=workers + 1).contains(&builds), "builds: {builds}");
        assert_eq!(published_single_prime_matrix(&prepared, key), first);
        assert_eq!(
            prepared.single_prime_build_count.load(Ordering::Relaxed),
            builds
        );
    });
}
