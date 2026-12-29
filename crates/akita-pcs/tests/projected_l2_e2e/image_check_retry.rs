//! A backend that fails the first image check drives the projected-L2 level
//! through a second fold attempt.

use super::*;
use akita_params::ProjectedL2Shape;
use akita_projection::Projection;
use akita_prover::backend::{OpaqueRecursiveWitnessBuildKernel, ProverHandleFamily};
use akita_prover::{BackendRegistry, FixedFoldRoute};
use akita_types::ProjectedL2Message;
use forwarding_backend::{Forwarding, Hooks};
use std::sync::atomic::{AtomicUsize, Ordering};

/// Hooks that fail the CPU backend's first projected-L2 image check: the
/// first `project_recursive_witness` call answers `None`, as when an image
/// misses its plan's acceptance check, and every other call forwards. They
/// count the witness-build forks, one per fold attempt, and the projections.
#[derive(Default)]
struct FirstImageCheckFails {
    forks: AtomicUsize,
    projections: AtomicUsize,
}

type WitnessBuild = <NativeBackend as ProverHandleFamily<F, E>>::WitnessBuildHandle;
type Witness = <NativeBackend as ProverHandleFamily<F, E>>::WitnessHandle;

impl Hooks<NativeBackend, F, E> for FirstImageCheckFails {
    fn fork_recursive_witness_build(
        &self,
        inner: &NativeBackend,
        build_handle: &WitnessBuild,
    ) -> Result<WitnessBuild, AkitaError> {
        self.forks.fetch_add(1, Ordering::SeqCst);
        inner.fork_recursive_witness_build(build_handle)
    }

    fn project_recursive_witness(
        &self,
        inner: &NativeBackend,
        witness: &Witness,
        shape: &ProjectedL2Shape,
        projections: &[Projection],
    ) -> Result<Option<ProjectedL2Message>, AkitaError> {
        if self.projections.fetch_add(1, Ordering::SeqCst) == 0 {
            return Ok(None);
        }
        inner.project_recursive_witness(witness, shape, projections)
    }
}

/// A failed image check aborts the projected level's fold attempt; the
/// prover forks the witness build again for an attempt at a later nonce,
/// and the proof of the accepted attempt verifies. The schedule's one
/// projected-L2 level is the only one that forks or projects. The counts
/// hold because the transcript is fixed and its second attempt passes the
/// cap.
fn assert_a_failed_image_check_retries<Cfg: CommitmentConfig<Field = F, ExtField = E>>(
    suffix: ProjectedL2Suffix,
    golden: &'static str,
) {
    common::run_on_large_stack(move || {
        let fixture = Fixture::<Cfg>::new(planned_catalog(suffix, LevelEdit::Nothing));
        let backend = Forwarding {
            inner: Arc::clone(&fixture.backend),
            hooks: FirstImageCheckFails::default(),
        };
        let (_, proof) =
            fixture.prove_and_verify(|data| fixture.prove_on(&backend, data), |_| Vec::new());
        assert_eq!(backend.hooks.projections.load(Ordering::SeqCst), 2);
        assert_eq!(backend.hooks.forks.load(Ordering::SeqCst), 2);
        if golden_applies() {
            let retried = hex(&akita_params::digest_descriptor_bytes(&proof));
            assert!(
                !golden.ends_with(&retried),
                "the retried proof equals the first attempt's"
            );
        }
    });
}

#[test]
fn a_failed_image_check_retries_the_projected_level() {
    assert_a_failed_image_check_retries::<Fp128DenseProjected>(ProjectedL2Suffix::Searched, GOLDEN);
}

#[test]
fn a_failed_image_check_retries_the_projected_level_the_terminal_reads() {
    assert_a_failed_image_check_retries::<Fp128DenseProjectedI32Terminal>(
        ProjectedL2Suffix::Terminal,
        GOLDEN_TERMINAL_AFTER_PROJECTED,
    );
}

impl<Cfg: CommitmentConfig<Field = F, ExtField = E>> Fixture<Cfg> {
    /// Proves `data` on `backend` through the prover's backend registry, as
    /// [`AkitaCommitmentScheme::batched_prove`] does; that method takes the
    /// concrete CPU backend, so it cannot run a wrapper.
    fn prove_on(
        &self,
        backend: &Forwarding<NativeBackend, FirstImageCheckFails>,
        data: OpeningData<'_>,
    ) -> Result<Vec<u8>, AkitaError> {
        let schedules = self.scheme.schedules();
        let resolved = schedules.resolve_selection(data.selection())?;
        let prefix_ids = akita_config::required_setup_prefix_slot_ids_for_schedule(
            resolved.schedule(),
            data.opening_layout(),
        )?;
        let prefixes = self
            .backend
            .import_setup_prefixes(&self.setup.prefix_slots, &prefix_ids)?;
        let mut registry = BackendRegistry::<Cfg>::new()?;
        let id = registry.register(backend, &prefixes)?;
        let mut route = FixedFoldRoute::new(vec![id; resolved.schedule().num_fold_levels()]);
        let mut channel = akita_transcript::new_prover_channel(SESSION);
        akita_prover::batched_prove_embedded::<Cfg, _>(
            self.setup.expanded.descriptor(),
            schedules,
            &registry,
            data,
            &mut channel,
            BasisMode::Lagrange,
            &mut route,
        )?;
        Ok(channel.narg_string().to_vec())
    }
}
