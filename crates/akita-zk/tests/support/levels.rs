//! Separate, caller-thread trace. With one Rayon worker the process CPU clock
//! includes work handed to the backend. Never sum nested intervals.
use super::*;
use std::sync::Mutex;
use tracing::{
    span::{Attributes, Id, Record},
    Event, Metadata, Subscriber,
};

pub(super) fn enabled() -> bool {
    std::env::var_os("AKITA_LEVELS").is_some()
}

pub(super) fn schedule(label: &str, s: &akita_params::FoldSchedule) {
    if !enabled() {
        return;
    }
    for (i, f) in std::iter::once(&s.root)
        .chain(&s.recursive_folds)
        .enumerate()
    {
        let p = &f.params;
        println!(
            "SHAPE {label} {i} {} {} {} {} {} {} {}",
            f.input_witness_len,
            f.output_witness_len,
            p.d_a(),
            p.witness_log_basis(),
            p.shared_d_digit_log_basis(),
            p.d_matrix_width(),
            p.eval_blinding_cols
        );
    }
    println!(
        "TERM {label} {} {:?}",
        s.terminal.input_witness_len, s.terminal.blocks
    );
}

#[cfg(target_os = "macos")]
pub(super) fn cpu_us() -> u64 {
    extern "C" {
        fn clock() -> std::os::raw::c_long;
    }
    // SAFETY: Darwin's POSIX clock takes no arguments. CLOCKS_PER_SEC = 10^6.
    unsafe { clock() as u64 }
}
#[cfg(not(target_os = "macos"))]
pub(super) fn cpu_us() -> u64 {
    0
}

const NAMES: &[&str] = &[
    "pcs_commit",
    "pcs_prove",
    "fold_evaluate_claims",
    "stage2_relation_weight",
    "stage2_compression_oracle",
    "stage2_trace_oracle",
    "prove_masked_prefix",
    "prove_masked_level",
    "compress_residual",
    "residual_export",
    "RingRelationProver::prepare",
    "ring_relation_opening_rows",
    "ring_relation_fold_grind",
    "commit_w_level",
    "ring_switch_finalize",
    "stage1_sumcheck",
    "stage2_sumcheck",
    "stage3_sumcheck",
    "commit_z",
    "commit_aux",
    "masked_prefix",
    "masked_prefix_level",
    "verify_root_fold",
    "suffix_level",
    "suffix_verify_terminal",
    "receive_successor",
    "verify_ring",
    "stage1_verify",
    "stage2_verifier",
    "masked_rounds",
    "affine_rows",
    "relation_setup_scan",
    "stage2_oracle_weights",
    "completion_opening",
    "completion_to_groups",
    "terminal_direct_ring_relations",
    "AkitaVerifier::batched_verify",
    "verify_bind_instance",
];

struct Timeline {
    start: Instant,
    cpu: u64,
    events: Mutex<Vec<(u64, u64, i64)>>,
}
impl Timeline {
    fn mark(&self, id: i64) {
        self.events.lock().unwrap().push((
            cpu_us() - self.cpu,
            self.start.elapsed().as_micros() as u64,
            id,
        ));
    }
}
impl Subscriber for Timeline {
    fn enabled(&self, m: &Metadata<'_>) -> bool {
        m.is_span() && NAMES.contains(&m.name())
    }
    fn new_span(&self, a: &Attributes<'_>) -> Id {
        Id::from_u64(
            1 + NAMES
                .iter()
                .position(|n| *n == a.metadata().name())
                .unwrap() as u64,
        )
    }
    fn record(&self, _: &Id, _: &Record<'_>) {}
    fn record_follows_from(&self, _: &Id, _: &Id) {}
    fn event(&self, _: &Event<'_>) {}
    fn enter(&self, id: &Id) {
        self.mark(id.into_u64() as i64);
    }
    fn exit(&self, id: &Id) {
        self.mark(-(id.into_u64() as i64));
    }
}

#[allow(unexpected_cfgs)]
pub(super) fn trace<T>(label: &str, f: impl FnOnce() -> T) -> T {
    if !enabled() {
        return f();
    }
    #[cfg(pc_ranges)]
    akita_transcript::clear_thread_events();
    let trace = Arc::new(Timeline {
        start: Instant::now(),
        cpu: cpu_us(),
        events: Mutex::new(Vec::with_capacity(1024)),
    });
    let result = tracing::subscriber::with_default(trace.clone(), || {
        trace.mark(0);
        let r = f();
        trace.mark(0);
        r
    });
    println!("TRACE {label}");
    for &(cpu, wall, id) in trace.events.lock().unwrap().iter() {
        let name = if id == 0 {
            "bound"
        } else {
            NAMES[id.unsigned_abs() as usize - 1]
        };
        println!("{cpu} {wall} {}{name}", if id < 0 { "-" } else { "+" });
    }
    println!("END");
    result
}

// Build the example with akita-prover/logging-transcript and pass --cfg
// pc_ranges to the example alone. akita-zk has no forwarding Cargo feature.
#[allow(unexpected_cfgs)]
pub(super) fn bytes(_lengths: &[usize]) {
    #[cfg(pc_ranges)]
    {
        use akita_transcript::{thread_proof_ranges, ProtocolSiteId};
        let ranges = thread_proof_ranges();
        let mut cursor = 0;
        for &len in _lengths {
            let mut levels = std::collections::BTreeMap::new();
            let mut offset = 0;
            while offset < len {
                let range = &ranges[cursor];
                assert_eq!(range.start, offset);
                cursor += 1;
                offset += range.len;
                let site = ProtocolSiteId::from_bytes(range.context.site_id);
                let entry = levels.entry(site.level).or_insert((0, 0, 0));
                entry.0 += range.len;
                if let Some((_, n)) = range.pads {
                    entry.1 += n;
                    entry.2 += 1;
                }
            }
            assert_eq!(offset, len);
            println!("BYTES {len} {levels:?}");
        }
        assert_eq!(cursor, ranges.len());
    }
}

pub(super) fn shape(value: &str) -> [usize; 4] {
    value
        .split(',')
        .map(|x| x.parse().unwrap())
        .collect::<Vec<_>>()
        .try_into()
        .unwrap()
}

pub(super) fn fixture<A: CommitmentConfig<Field = F, ExtField = F>>(
    nz: usize,
    na: usize,
    l_box: u32,
    chunk: ChunkedWitnessCfg,
    required: usize,
) -> (RealAkitaCompletionHarness<A>, u32) {
    use akita_zk::completion::*;
    let minimum = completion_z_width(l_box).expect("response box too large");
    let width = std::env::var("AKITA_Z_WIDTH").map_or(minimum, |s| s.parse().unwrap());
    assert!(width >= minimum);
    macro_rules! plan {
        ($z:ty) => {{
            let z = plan_z_catalog::<$z>(nz, chunk);
            let a = if A::recursive_setup_planning() {
                completion_fixture::plan_offloaded_aux::<_, A>(nz, na, chunk, &z, required)
            } else {
                plan_aux_catalog::<_, A>(nz, na, chunk, &z)
            };
            RealAkitaCompletionHarness::new(nz, na, z, a)
        }};
    }
    let harness = match width {
        24 => plan!(CompletionZ24),
        25 => plan!(CompletionZ25),
        26 => plan!(CompletionZ26),
        27 => plan!(CompletionZ27),
        28 => plan!(CompletionZ28),
        29 => plan!(CompletionZ29),
        30 => plan!(CompletionZ30),
        31 => plan!(CompletionZ31),
        _ => unreachable!(),
    };
    (harness, width)
}

// Fib20, or a controlled padding experiment. The last coordinate is zero.
pub(super) fn jolt() {
    use akita_zk::completion::{CompletionPcsProver, CompletionPcsVerifier};
    use rand_core::RngCore;
    let [lz, nz, la, na] =
        std::env::var("AKITA_LIVE").map_or([1_309_952, 21, 1_552_256, 21], |s| shape(&s));
    assert!(lz < 1 << nz && la < 1 << na);
    let l_box = std::env::var("AKITA_BOX").map_or(30_647_392, |s| s.parse().unwrap());
    let (fixture, width) =
        fixture::<CompletionAux2>(nz, na, l_box, ChunkedWitnessCfg::default_non_chunked(), 0);
    schedule(
        "jolt",
        fixture
            .cat_aux
            .resolve_selection(fixture.selection)
            .unwrap()
            .schedule(),
    );
    let pcs = fixture.prover_pcs();
    let rz = vec![F::from_u64(1); nz];
    let ra = vec![F::from_u64(1); na];
    for i in 0..=repetitions("AKITA_ZK_BENCH_PROVE_REPS", 3) {
        let mut rng = ChaCha20Rng::from_seed([77u8.wrapping_add(i as u8); 32]);
        let z = (0..lz)
            .map(|_| (rng.next_u32() % (2 * l_box + 1)) as i32 - l_box as i32)
            .collect();
        let mut rng = ChaCha20Rng::from_seed([19u8.wrapping_add(i as u8); 32]);
        let a = (0..la).map(|_| (rng.next_u32() as i8) >> 6).collect();
        let t0 = cpu_us();
        let (cm, hint) = trace("jolt_c", || {
            pcs.commit_completion_groups(z, a, nz, na).unwrap()
        });
        let t1 = cpu_us();
        let proof = trace("jolt_p", || {
            pcs.prove_opening(&cm, hint, &rz, F::zero(), &ra, F::zero(), None, &[42; 32])
                .unwrap()
        });
        let t2 = cpu_us();
        trace("jolt_v", || {
            pcs.verify_opening(
                &cm,
                nz,
                na,
                &rz,
                F::zero(),
                &ra,
                F::zero(),
                &proof,
                &[42; 32],
            )
            .unwrap()
        });
        let t3 = cpu_us();
        println!(
            "FIX {lz} {nz} {la} {na} {width} {i} {} {} {} {}",
            t1 - t0,
            t2 - t1,
            t3 - t2,
            proof.proof_bytes.len() + cm.cm_z_bytes.len() + cm.cm_aux_bytes.len()
        );
        bytes(&[proof.proof_bytes.len()]);
    }
}

// Bracket the complete PCS calls, including root preparation before the
// first fold span. No process-clock calls on untraced benchmark samples.
pub(super) struct Timed<P>(pub(super) P);

use akita_zk::completion::{
    CompletionPcsProver, CompletionPcsVerifier, SharedCompletionCoordinates, TailSetupQueries,
};
impl<B: Field, E: Field, P: CompletionPcsVerifier<B, E>> CompletionPcsVerifier<B, E> for Timed<P> {
    type Commitment = P::Commitment;
    type OpeningProof = P::OpeningProof;
    fn tail_matrix_mode(&self) -> akita_zk::TailMatrixMode {
        self.0.tail_matrix_mode()
    }
    fn tail_polynomial(
        &self,
        setup: &AkitaExpandedSetup<B>,
    ) -> Result<Option<akita_types::setup_claims::SetupPolynomialId>, AkitaError> {
        self.0.tail_polynomial(setup)
    }
    fn tail_values(&self, p: &Self::OpeningProof) -> Result<[E; 2], AkitaError> {
        self.0.tail_values(p)
    }
    fn absorb_commitment<T: jolt_transcript::Transcript>(
        &self,
        cm: &Self::Commitment,
        t: &mut T,
    ) -> Result<(), AkitaError> {
        self.0.absorb_commitment(cm, t)
    }
    fn verify_opening(
        &self,
        cm: &Self::Commitment,
        nz: usize,
        na: usize,
        rz: &[E],
        vz: E,
        ra: &[E],
        va: E,
        p: &Self::OpeningProof,
        tag: &[u8; 32],
    ) -> Result<(), AkitaError> {
        self.0.verify_opening(cm, nz, na, rz, vz, ra, va, p, tag)
    }
}

impl<B: Field, E: Field, P: CompletionPcsProver<B, E>> CompletionPcsProver<B, E> for Timed<P> {
    type OpeningHint = P::OpeningHint;
    fn commit_completion_groups(
        &self,
        z: Vec<i32>,
        a: Vec<i8>,
        nz: usize,
        na: usize,
    ) -> Result<(Self::Commitment, Self::OpeningHint), AkitaError> {
        self.commit_shared_completion_groups(z.into(), a.into(), nz, na)
    }
    fn commit_shared_completion_groups(
        &self,
        z: SharedCompletionCoordinates<i32>,
        a: SharedCompletionCoordinates<i8>,
        nz: usize,
        na: usize,
    ) -> Result<(Self::Commitment, Self::OpeningHint), AkitaError> {
        tracing::info_span!("pcs_commit")
            .in_scope(|| self.0.commit_shared_completion_groups(z, a, nz, na))
    }
    fn prove_opening(
        &self,
        cm: &Self::Commitment,
        h: Self::OpeningHint,
        rz: &[E],
        vz: E,
        ra: &[E],
        va: E,
        tail: Option<TailSetupQueries<E>>,
        tag: &[u8; 32],
    ) -> Result<Self::OpeningProof, AkitaError> {
        tracing::info_span!("pcs_prove")
            .in_scope(|| self.0.prove_opening(cm, h, rz, vz, ra, va, tail, tag))
    }
}
