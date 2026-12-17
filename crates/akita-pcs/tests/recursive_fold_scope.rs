use crate::common::*;

use akita_cpu_backend::{CommitOutput, CpuBackend, GroupContext};
use akita_params::{OpeningClaimsLayout, ScheduleLookupKey};
use akita_prover::execution::RECURSIVE_FOLD_SCOPE;
use std::cell::{Cell, RefCell};

const NUM_VARS: usize = 18;
const LABEL: &[u8] = b"recursive-fold-scope/onehot";

thread_local! {
    // Only this test's proving thread moves its folds; other tests in the
    // process keep running theirs inline under the installed scope.
    static MOVE_FOLDS: Cell<bool> = const { Cell::new(false) };
    static MOVED: RefCell<Vec<usize>> = const { RefCell::new(Vec::new()) };
}

struct MovedFold<'a>(&'a mut dyn FnMut());

// SAFETY: `on_helper_thread` joins the helper before it returns, and the
// prover touches the fold's state only after the scope returns.
unsafe impl Send for MovedFold<'_> {}

fn on_helper_thread(index: usize, fold: &mut dyn FnMut()) {
    if !MOVE_FOLDS.with(Cell::get) {
        return fold();
    }
    MOVED.with(|moved| moved.borrow_mut().push(index));
    let fold = MovedFold(fold);
    std::thread::scope(|scope| {
        std::thread::Builder::new()
            .stack_size(STACK_SIZE)
            .spawn_scoped(scope, move || {
                let fold = fold;
                (fold.0)();
            })
            .expect("spawn fold thread");
    });
}

/// Proof bytes and the schedule's recursive fold count.
fn prove() -> (Vec<u8>, usize) {
    let scheme =
        load_workspace_scheme::<OneHotCfg>(akita_params::ChunkedWitnessCfg::default_non_chunked())
            .expect("workspace schedule catalog");
    let opening_layout = OpeningClaimsLayout::new(NUM_VARS, 1).expect("singleton opening batch");
    let row = scheme
        .schedules()
        .resolve_key(&ScheduleLookupKey::single(
            opening_layout
                .root_final_group_layout()
                .expect("singleton group layout"),
        ))
        .expect("layout");
    let poly = make_onehot_poly::<OneHotCfg>(NUM_VARS, 7);
    let point = random_point(NUM_VARS, 8);
    let opening = opening_from_poly_for_layout(
        &poly,
        &point,
        &row.schedule()
            .root
            .params
            .final_group_scalar()
            .expect("scalar final group"),
        BasisMode::Lagrange,
    );
    let setup = scheme.setup_prover(NUM_VARS, 1).expect("setup");
    let backend = CpuBackend::new(setup.expanded.clone()).expect("backend");
    let CommitOutput {
        committed_group,
        private_handle,
    } = backend
        .commit(
            scheme.schedules(),
            &backend.import_source(vec![poly]).expect("source"),
            GroupContext::scheduler_without_precommitted_groups(),
        )
        .expect("commit");
    let proof = scheme
        .batched_prove(
            &setup,
            prove_input::<OneHotCfg>(
                &point,
                &[opening],
                &committed_group,
                private_handle,
                scheme.schedules(),
            ),
            &backend,
            LABEL,
            BasisMode::Lagrange,
        )
        .expect("prove");
    (proof, row.schedule().recursive_folds.len())
}

#[test]
fn recursive_fold_scope_moves_each_fold_once_without_changing_the_proof() {
    init_rayon_pool();
    run_on_large_stack(|| {
        let (inline, num_folds) = prove();
        assert!(num_folds > 0, "fixture must have recursive folds");
        assert!(RECURSIVE_FOLD_SCOPE.set(on_helper_thread).is_ok());
        MOVE_FOLDS.with(|move_folds| move_folds.set(true));
        let (moved, _) = prove();
        assert_eq!(moved, inline);
        let indices = MOVED.with(RefCell::take);
        assert_eq!(indices, (0..num_folds).collect::<Vec<_>>());
    });
}
