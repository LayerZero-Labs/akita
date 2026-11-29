//! Reuse, failure and lifetime checks for the material-owned preparation slot.
//!
//! Concurrency, failure/retry and drop behavior use injected initializers, so
//! they need no 1GiB registration scan. The real fixed geometry is exercised
//! by the akita-pcs selected route and by the explicitly ignored test below.
use super::*;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Barrier;

fn injected_failure() -> AkitaError {
    AkitaError::InvalidSetup("injected preparation failure".into())
}

#[test]
fn concurrent_first_use_initializes_once_and_shares_one_value() {
    const THREADS: usize = 8;
    let slot = SuccessOnly::<Vec<u64>>::new();
    let runs = AtomicUsize::new(0);
    let barrier = Barrier::new(THREADS);
    let (slot, runs, barrier) = (&slot, &runs, &barrier);
    let values: Vec<Arc<Vec<u64>>> = std::thread::scope(|scope| {
        let workers: Vec<_> = (0..THREADS)
            .map(|_| {
                scope.spawn(move || {
                    barrier.wait();
                    slot.get_or_try_init(|| {
                        runs.fetch_add(1, Ordering::SeqCst);
                        // Widen the race window for the other waiters.
                        std::thread::sleep(std::time::Duration::from_millis(20));
                        Ok(vec![7; 1024])
                    })
                    .unwrap()
                })
            })
            .collect();
        workers
            .into_iter()
            .map(|worker| worker.join().unwrap())
            .collect()
    });
    assert_eq!(runs.load(Ordering::SeqCst), 1);
    assert!(values.iter().all(|value| Arc::ptr_eq(value, &values[0])));
    assert!(Arc::ptr_eq(slot.get().unwrap(), &values[0]));
}

#[test]
fn failed_initialization_publishes_nothing_and_permits_retry() {
    let slot = SuccessOnly::<u64>::new();
    let runs = AtomicUsize::new(0);
    for _ in 0..2 {
        let result = slot.get_or_try_init(|| {
            runs.fetch_add(1, Ordering::SeqCst);
            Err(injected_failure())
        });
        assert_eq!(result, Err(injected_failure()));
        assert!(slot.get().is_none());
    }
    let first = slot
        .get_or_try_init(|| {
            runs.fetch_add(1, Ordering::SeqCst);
            Ok(5)
        })
        .unwrap();
    assert_eq!(*first, 5);
    let reused = slot
        .get_or_try_init(|| panic!("a published value must be reused"))
        .unwrap();
    assert!(Arc::ptr_eq(&first, &reused));
    assert_eq!(runs.load(Ordering::SeqCst), 3);
}

#[test]
fn concurrent_failures_never_publish_and_each_waiter_retries() {
    const THREADS: usize = 6;
    let slot = SuccessOnly::<u64>::new();
    let runs = AtomicUsize::new(0);
    let barrier = Barrier::new(THREADS);
    let (slot_ref, runs_ref, barrier_ref) = (&slot, &runs, &barrier);
    std::thread::scope(|scope| {
        for _ in 0..THREADS {
            let (slot, runs, barrier) = (slot_ref, runs_ref, barrier_ref);
            scope.spawn(move || {
                barrier.wait();
                assert!(slot
                    .get_or_try_init(|| {
                        runs.fetch_add(1, Ordering::SeqCst);
                        Err(injected_failure())
                    })
                    .is_err());
            });
        }
    });
    // Serialized, never published: every waiter ran its own attempt.
    assert_eq!(runs.load(Ordering::SeqCst), THREADS);
    assert!(slot.get().is_none());
    assert_eq!(*slot.get_or_try_init(|| Ok(11)).unwrap(), 11);
}

#[test]
fn panicking_initialization_publishes_nothing_and_permits_retry() {
    let slot = SuccessOnly::<u64>::new();
    let unwound = catch_unwind(AssertUnwindSafe(|| {
        slot.get_or_try_init(|| panic!("injected initializer panic"))
    }));
    assert!(unwound.is_err());
    assert!(slot.get().is_none());
    // The poisoned serialization lock is recovered; nothing partial exists.
    assert_eq!(*slot.get_or_try_init(|| Ok(9)).unwrap(), 9);
}

#[test]
fn published_value_drops_after_its_last_owner_without_a_cycle() {
    struct Tracked(Arc<AtomicUsize>);
    impl Drop for Tracked {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }
    let drops = Arc::new(AtomicUsize::new(0));

    // Outstanding handle outlives the owning slot.
    let slot = SuccessOnly::<Tracked>::new();
    let handle = slot
        .get_or_try_init(|| Ok(Tracked(Arc::clone(&drops))))
        .unwrap();
    let weak = Arc::downgrade(&handle);
    drop(slot);
    assert_eq!(drops.load(Ordering::SeqCst), 0);
    assert!(weak.upgrade().is_some());
    drop(handle);
    assert_eq!(drops.load(Ordering::SeqCst), 1);
    assert!(weak.upgrade().is_none());

    // Owning slot outlives every handle.
    let slot = SuccessOnly::<Tracked>::new();
    let weak = Arc::downgrade(
        &slot
            .get_or_try_init(|| Ok(Tracked(Arc::clone(&drops))))
            .unwrap(),
    );
    assert!(weak.upgrade().is_some());
    drop(slot);
    assert_eq!(drops.load(Ordering::SeqCst), 2);
    assert!(weak.upgrade().is_none());
}

/// Real fixed geometry. Ignored by default because it performs its own full
/// 1GiB registration plus the 40,370,176-element ordinary materialization;
/// the akita-pcs selected route exercises the same owner path.
#[test]
#[ignore = "full selected registration and ordinary materialization; run with --ignored"]
fn actual_material_prepares_once_per_owner_and_frees_after_last_handle() {
    use akita_params::selected_magnetar::SelectedSetupContext;
    use jolt_field::Ring;
    let registration =
        SelectedSetupContext::new(SELECTED_SETUP_SUITE, NORMATIVE_DESCRIPTOR_BYTES, [0; 32])
            .unwrap()
            .register()
            .unwrap();
    let material = SelectedSetupMaterial::new(registration.clone());
    assert_eq!(material.prepared_ordinary_field_elements(), None);
    assert_eq!(material.prepared_terminal_cache_bytes(), None);

    let cold_started = std::time::Instant::now();
    // Concurrent first terminal use from owner clones derives once.
    let owners = [material.clone(), material.clone(), material.clone()];
    let terminals: Vec<_> = std::thread::scope(|scope| {
        let workers: Vec<_> = owners
            .iter()
            .map(|owner| scope.spawn(move || owner.selected_terminal_ntt_cache().unwrap()))
            .collect();
        workers
            .into_iter()
            .map(|worker| worker.join().unwrap())
            .collect()
    });
    assert!(terminals
        .iter()
        .all(|terminal| Arc::ptr_eq(terminal, &terminals[0])));
    let cold_elapsed = cold_started.elapsed();
    let setup = material.selected_ordinary_setup().unwrap();
    assert!(Arc::ptr_eq(
        &setup,
        &owners[0].selected_ordinary_setup().unwrap()
    ));
    let flat = setup.shared_matrix().as_field_slice();
    assert_eq!(
        material.prepared_ordinary_field_elements(),
        Some(ORDINARY_SHARED_PREFIX_COEFFICIENTS as usize)
    );
    assert_eq!(
        material.prepared_terminal_cache_bytes(),
        Some(terminals[0].cache_bytes())
    );

    // The shared prefix agrees with the admitted terminal-A reader.
    let terminal_a = material
        .matrix(SelectedCopy::Protected, MatrixPosition::TerminalA)
        .unwrap();
    let last = (TERMINAL_ROWS * TERMINAL_WIDTH - 1) * TERMINAL_RING_DIMENSION;
    for start in [0, TERMINAL_RING_DIMENSION, last] {
        let admitted = terminal_a
            .ordinary_range(start as u64, TERMINAL_RING_DIMENSION)
            .unwrap();
        let expected: Vec<P> = admitted.into_iter().map(P::from_u128).collect();
        assert_eq!(
            &flat[start..start + TERMINAL_RING_DIMENSION],
            expected.as_slice()
        );
    }
    // A unit right-hand side selects column 0 of every terminal row.
    let mut z = vec![[0i16; TERMINAL_RING_DIMENSION]; TERMINAL_WIDTH];
    z[0][0] = 1;
    let product = terminals[0]
        .mat_vec_i16::<P>(16, TERMINAL_ROWS, &z)
        .unwrap();
    assert_eq!(product.len(), TERMINAL_ROWS);
    for (row, ring) in product.iter().enumerate() {
        let start = row * TERMINAL_WIDTH * TERMINAL_RING_DIMENSION;
        assert_eq!(
            ring.coefficients().as_slice(),
            &flat[start..start + TERMINAL_RING_DIMENSION]
        );
    }

    // Cost diagnostic under the same admitted geometry and build flags.
    // A fresh derivation deliberately bypasses the completed slot, matching
    // the previous per-opening arithmetic preparation; it is never installed.
    // Timings are observations only, with no scheduler-sensitive assertions.
    let fresh_started = std::time::Instant::now();
    let fresh_setup = material.build_ordinary_setup().unwrap();
    let fresh_terminal = SelectedSetupMaterial::build_terminal_ntt_cache(&fresh_setup).unwrap();
    let fresh_elapsed = fresh_started.elapsed();
    assert_eq!(fresh_setup.shared_matrix(), setup.shared_matrix());
    assert_eq!(fresh_terminal.cache_bytes(), terminals[0].cache_bytes());
    assert_eq!(
        fresh_terminal
            .mat_vec_i16::<P>(16, TERMINAL_ROWS, &z)
            .unwrap(),
        product
    );
    drop(fresh_terminal);
    drop(fresh_setup);
    const WARM_ACQUISITIONS: usize = 1_000_000;
    let warm_started = std::time::Instant::now();
    for _ in 0..WARM_ACQUISITIONS {
        std::hint::black_box(material.selected_ordinary_setup().unwrap());
        std::hint::black_box(material.selected_terminal_ntt_cache().unwrap());
    }
    let warm_elapsed = warm_started.elapsed();
    assert!(Arc::ptr_eq(
        &setup,
        &material.selected_ordinary_setup().unwrap()
    ));
    assert!(Arc::ptr_eq(
        &terminals[0],
        &material.selected_terminal_ntt_cache().unwrap()
    ));
    println!(
        "selected-material-preparation-cost cold-owner-ns:{}; fresh-derivation-ns:{}; warm-pairs:{}; warm-total-ns:{}; ordinary-bytes:{}; terminal-bytes:{}",
        cold_elapsed.as_nanos(),
        fresh_elapsed.as_nanos(),
        WARM_ACQUISITIONS,
        warm_elapsed.as_nanos(),
        core::mem::size_of_val(flat),
        terminals[0].cache_bytes()
    );

    // No global cache: another owner of the same registration starts empty.
    let other = SelectedSetupMaterial::new(registration);
    assert_eq!(other.prepared_ordinary_field_elements(), None);
    assert_eq!(other.prepared_terminal_cache_bytes(), None);
    drop(other);

    // Derived storage is released only after the last owner and handle.
    let weak_setup = Arc::downgrade(&setup);
    let weak_terminal = Arc::downgrade(&terminals[0]);
    drop(terminals);
    drop(setup);
    drop(owners);
    assert!(weak_setup.upgrade().is_some());
    assert!(weak_terminal.upgrade().is_some());
    drop(material);
    assert!(weak_setup.upgrade().is_none());
    assert!(weak_terminal.upgrade().is_none());
}
