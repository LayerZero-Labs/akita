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

/// The planned [`Fp128DenseProjected`] schedule proves, verifies and keeps
/// its bytes. A failed image check then aborts its projected level's fold
/// attempt; the prover forks the witness build again for an attempt at a
/// later nonce, and the proof of the accepted attempt, which differs from
/// the first attempt's, verifies. The schedule's one projected-L2 level is
/// the only one that forks or projects. The counts hold because the
/// transcript is fixed and its second attempt passes the cap.
#[test]
fn a_failed_image_check_retries_the_projected_level() {
    common::run_on_large_stack(|| {
        let catalog =
            required_level_catalog::<Fp128DenseProjected>(PolynomialGroupLayout::singleton(NV));
        let fixture = Fixture::new(catalog, NV);
        let (commitment, proof) = fixture.prove_and_verify(|data| {
            fixture.scheme.batched_prove(
                &fixture.setup,
                data,
                &fixture.backend,
                SESSION,
                BasisMode::Lagrange,
            )
        });
        let layout = PolynomialGroupLayout::singleton(NV);
        assert_golden(
            &golden_line("fp128_dense_projected", layout, &commitment, &proof),
            GOLDEN,
        );

        let backend = Forwarding {
            inner: Arc::clone(&fixture.backend),
            hooks: FirstImageCheckFails::default(),
        };
        let (_, retried) = fixture.prove_and_verify(|data| fixture.prove_on(&backend, data));
        assert_eq!(backend.hooks.projections.load(Ordering::SeqCst), 2);
        assert_eq!(backend.hooks.forks.load(Ordering::SeqCst), 2);
        assert_ne!(
            retried, proof,
            "the retried proof equals the first attempt's"
        );
    });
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
