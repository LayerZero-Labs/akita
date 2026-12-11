use std::collections::{BTreeMap, HashMap};
use std::fmt::Debug;
use std::sync::{Arc, Mutex};
use std::thread::{self, ThreadId};
use std::time::{Duration, Instant};

use akita_zk::{backend::AkitaZkVerifyTimingsNs, AkitaZkProfile};
use tracing::field::{Field, Visit};
use tracing::span::{Attributes, Id, Record};
use tracing::{Event, Metadata, Subscriber};

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum Phase {
    MaskedPrefix,
    CompletionOpening,
    CompletionCommitments,
}

impl Phase {
    fn root(self) -> &'static str {
        match self {
            Self::MaskedPrefix => "masked_prefix",
            Self::CompletionOpening => "completion_opening",
            Self::CompletionCommitments => "completion_to_groups",
        }
    }

    fn nanos(self, timings: &AkitaZkVerifyTimingsNs) -> u64 {
        match self {
            Self::MaskedPrefix => timings.masked_prefix,
            Self::CompletionOpening => timings.completion_opening,
            Self::CompletionCommitments => unreachable!("commitment decoding precedes opening"),
        }
    }
}

#[derive(Default)]
struct Level(Option<u64>);

impl Visit for Level {
    fn record_u64(&mut self, field: &Field, value: u64) {
        if field.name() == "level" {
            self.0 = Some(value);
        }
    }

    fn record_i64(&mut self, field: &Field, value: i64) {
        if let Ok(value) = u64::try_from(value) {
            self.record_u64(field, value);
        }
    }

    fn record_debug(&mut self, _: &Field, _: &dyn Debug) {}
}

struct Span {
    name: &'static str,
    level: Level,
    handles: usize,
}

#[derive(Clone, Copy, Eq, Ord, PartialEq, PartialOrd)]
struct Key {
    phase: Phase,
    name: &'static str,
    level: Option<u64>,
    worker: bool,
}

struct Frame {
    id: u64,
    key: Option<Key>,
    entered: Instant,
    children: Duration,
}

#[derive(Default)]
struct Busy {
    calls: usize,
    inclusive: Duration,
    exclusive: Duration,
}

#[derive(Default)]
struct State {
    caller: Option<ThreadId>,
    next_id: u64,
    spans: HashMap<u64, Span>,
    stacks: HashMap<ThreadId, Vec<Frame>>,
    totals: BTreeMap<Key, Busy>,
}

#[derive(Clone, Default)]
struct SpanProfile(Arc<Mutex<State>>);

impl Subscriber for SpanProfile {
    fn enabled(&self, metadata: &Metadata<'_>) -> bool {
        metadata.is_span() && metadata.target().starts_with("akita_")
    }

    fn new_span(&self, attrs: &Attributes<'_>) -> Id {
        let mut level = Level::default();
        attrs.record(&mut level);
        let mut state = self.0.lock().unwrap();
        state.next_id += 1;
        let id = state.next_id;
        state.spans.insert(
            id,
            Span {
                name: attrs.metadata().name(),
                level,
                handles: 1,
            },
        );
        Id::from_u64(id)
    }

    fn record(&self, id: &Id, values: &Record<'_>) {
        let mut state = self.0.lock().unwrap();
        values.record(&mut state.spans.get_mut(&id.into_u64()).unwrap().level);
    }

    fn record_follows_from(&self, _: &Id, _: &Id) {}

    fn event(&self, _: &Event<'_>) {}

    fn clone_span(&self, id: &Id) -> Id {
        self.0
            .lock()
            .unwrap()
            .spans
            .get_mut(&id.into_u64())
            .unwrap()
            .handles += 1;
        id.clone()
    }

    fn try_close(&self, id: Id) -> bool {
        let mut state = self.0.lock().unwrap();
        let span = state.spans.get_mut(&id.into_u64()).unwrap();
        span.handles -= 1;
        if span.handles == 0 {
            state.spans.remove(&id.into_u64());
            true
        } else {
            false
        }
    }

    fn enter(&self, id: &Id) {
        let mut state = self.0.lock().unwrap();
        let id = id.into_u64();
        let thread = thread::current().id();
        let caller = state.caller.expect("verification thread");
        let parent_key = |thread| state.stacks.get(&thread)?.last()?.key;
        // Joins may run a traced child on a second worker. Fold levels on the
        // verification thread are sequential and wait for those jobs to finish.
        let parent = parent_key(thread).or_else(|| parent_key(caller));
        let Span { name, level, .. } = &state.spans[&id];
        let phase = match *name {
            "masked_prefix" => Some(Phase::MaskedPrefix),
            "completion_opening" => Some(Phase::CompletionOpening),
            "completion_to_groups" => {
                parent.map_or(Some(Phase::CompletionCommitments), |key| Some(key.phase))
            }
            _ => parent.map(|key| key.phase),
        };
        let key = phase.map(|phase| Key {
            phase,
            name,
            level: level.0.or_else(|| parent.and_then(|key| key.level)),
            worker: thread != caller,
        });
        state.stacks.entry(thread).or_default().push(Frame {
            id,
            key,
            entered: Instant::now(),
            children: Duration::ZERO,
        });
    }

    fn exit(&self, id: &Id) {
        let exited = Instant::now();
        let mut state = self.0.lock().unwrap();
        let stack = state.stacks.get_mut(&thread::current().id()).unwrap();
        let frame = stack.pop().expect("entered span");
        assert_eq!(frame.id, id.into_u64());
        let inclusive = exited.duration_since(frame.entered);
        if let Some(parent) = stack.last_mut() {
            parent.children += inclusive;
        }
        if let Some(key) = frame.key {
            let busy = state.totals.entry(key).or_default();
            busy.calls += 1;
            busy.inclusive += inclusive;
            busy.exclusive += inclusive - frame.children;
        }
    }
}

pub(super) fn report<P: AkitaZkProfile>(
    threads: usize,
    samples: &[(f64, AkitaZkVerifyTimingsNs)],
    verify: impl FnOnce() -> (f64, AkitaZkVerifyTimingsNs) + Send,
) {
    let profile = SpanProfile::default();
    let run = || {
        profile.0.lock().unwrap().caller = Some(thread::current().id());
        tracing::subscriber::with_default(profile.clone(), verify)
    };
    #[cfg(feature = "parallel")]
    let (wall, timings) = super::verifier_pool_builder(threads)
        .spawn_handler(|worker| {
            let subscriber = profile.clone();
            thread::Builder::new()
                .stack_size(64 * 1024 * 1024)
                .spawn(move || tracing::subscriber::with_default(subscriber, || worker.run()))?;
            Ok(())
        })
        .build()
        .unwrap()
        .install(run);
    #[cfg(not(feature = "parallel"))]
    let (wall, timings) = run();

    let profile_name = std::any::type_name::<P>().rsplit("::").next().unwrap();
    let (_, untraced_wall) = super::min_median(samples.iter().map(|sample| sample.0));
    println!("\n### {profile_name} {threads}T span profile");
    println!("\nFull verify wall (ms) — untraced median {untraced_wall:.3}, traced pass {wall:.3}");
    let state = profile.0.lock().unwrap();
    assert!(state.stacks.values().all(Vec::is_empty));
    for phase in [
        Phase::MaskedPrefix,
        Phase::CompletionOpening,
        Phase::CompletionCommitments,
    ] {
        let rows: Vec<_> = state
            .totals
            .iter()
            .filter(|(key, _)| key.phase == phase)
            .collect();
        assert!(rows.iter().any(|(key, _)| key.name == phase.root()));
        println!("\n**{}**\n", phase.root());
        println!("| Span | Level | Thread | Calls | Self ms | Inclusive ms |");
        println!("| --- | ---: | --- | ---: | ---: | ---: |");
        let mut attributed = 0.0;
        for (key, busy) in rows {
            let level = key.level.map_or_else(|| "-".to_string(), |n| n.to_string());
            let thread = if key.worker { "worker" } else { "verifier" };
            let self_ms = busy.exclusive.as_secs_f64() * 1e3;
            let inclusive_ms = busy.inclusive.as_secs_f64() * 1e3;
            println!(
                "| `{}` | {level} | {thread} | {} | {self_ms:.3} | {inclusive_ms:.3} |",
                key.name, busy.calls
            );
            if !key.worker && key.name != phase.root() {
                attributed += self_ms;
            }
        }
        if phase != Phase::CompletionCommitments {
            let (_, baseline) =
                super::min_median(samples.iter().map(|(_, t)| phase.nanos(t) as f64 / 1e6));
            let traced = phase.nanos(&timings) as f64 / 1e6;
            println!("\nUntraced phase median {baseline:.3} ms, traced phase {traced:.3} ms.");
            println!(
                "Unattributed vs untraced median {:+.3} ms, vs traced phase {:+.3} ms.",
                baseline - attributed,
                traced - attributed
            );
        }
    }
}
