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

// Jolt K16 Fib20 live lengths. Exercise only the real completion PCS,
// with synthetic signed coordinates and the zero-extended last entry.
pub(super) fn jolt() {
    use akita_zk::completion::{CompletionPcsProver, CompletionPcsVerifier};
    use rand_core::RngCore;
    let chunk = ChunkedWitnessCfg::default_non_chunked();
    let z = plan_z_catalog::<CompletionZ30>(21, chunk);
    let a = plan_aux_catalog::<_, CompletionAux2>(21, 21, chunk, &z);
    let fixture = RealAkitaCompletionHarness::<CompletionZ30, CompletionZ31, CompletionAux2>::new(
        21, 21, z, a,
    );
    schedule(
        "jolt",
        fixture
            .cat_aux
            .resolve_selection(fixture.selection)
            .unwrap()
            .schedule(),
    );
    let pcs = fixture.prover_pcs();
    let mut rng = ChaCha20Rng::from_seed([77; 32]);
    let point = vec![F::from_u64(1); 21];
    for _ in 0..3 {
        let z = (0..1_309_952)
            .map(|_| (rng.next_u32() as i32) >> 7)
            .collect();
        let a = (0..1_552_256)
            .map(|_| (rng.next_u32() as i8) >> 6)
            .collect();
        let (cm, hint) = trace("jolt_c", || {
            pcs.commit_completion_groups(z, a, 21, 21).unwrap()
        });
        let proof = trace("jolt_p", || {
            pcs.prove_opening(
                &cm,
                hint,
                &point,
                F::zero(),
                &point,
                F::zero(),
                None,
                &[42; 32],
            )
            .unwrap()
        });
        bytes(&[proof.proof_bytes.len()]);
        println!("CM {} {}", cm.cm_z_bytes.len(), cm.cm_aux_bytes.len());
        trace("jolt_v", || {
            pcs.verify_opening(
                &cm,
                21,
                21,
                &point,
                F::zero(),
                &point,
                F::zero(),
                &proof,
                &[42; 32],
            )
            .unwrap()
        });
    }
}
