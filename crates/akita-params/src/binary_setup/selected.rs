//! Full-byte-bound selected setup with mandatory in-process successful registration.
//! See setup-input-grammar-v1.md. This is not PCS or production-security admission.
use super::{
    invalid, AdmittedMatrix, MatrixPosition, MatrixSpec, RegisteredSetupSeed, SelectedModulus,
    MATRIX_SPECS,
};
use akita_error::{checked, AkitaError};
use jolt_transcript::full_prefix::{FramedPrefix, PrefixLimits, RawTape, Record, RecordTag};
use std::sync::{Arc, OnceLock};
#[path = "selected/decoder.rs"]
mod decoder;
pub use decoder::SelectedEntryStream;
use decoder::{CappedEntry, Tape, ATTEMPTS};

/// Exact normative suite; the historical dummy FS-vector suite is not admitted.
pub const SELECTED_SETUP_SUITE: &[u8] = b"magnetar-akita-q28-raw-e2e128-v1";
/// Opaque trusted bytes. Parsed JSON or a digest cannot replace this input.
pub const NORMATIVE_DESCRIPTOR_BYTES: &[u8] = include_bytes!(
    "../../../../specs/magnetar-selected/transcript-vectors/normative-descriptor.json"
);
/// LE32 grammar version in the fixed context record.
pub const SETUP_GRAMMAR_VERSION: u32 = 1;
/// Coefficients per common ordinary page.
pub const ORDINARY_PAGE_COEFFICIENTS: u64 = 4096;
/// Largest ordinary view, shared across all21 occurrences and both copies.
pub const ORDINARY_SHARED_PREFIX_COEFFICIENTS: u64 = 40_370_176;
pub(crate) const MAX_MATERIALIZED_BYTES: usize = 1 << 27;
const DISTINCT_COEFFICIENTS: u64 = 76_284_928;
const PREFIX_BYTES: u64 = 162_939;
const LIMITS: PrefixLimits = PrefixLimits {
    max_payload_bytes: 162_865,
    max_input_bytes: 163_011,
    max_output_bytes: 16_777_216,
};
struct ContextInner {
    prefix: FramedPrefix,
    // Only completed outcomes: a panic/partial scan cannot leave success here.
    validation: OnceLock<Result<SetupValidationSummary, String>>,
}
/// Immutable trusted input, not a setup-use capability. No supplied SHAKE state,
/// alternate oracle, digest-only identity or external validated flag is accepted.
#[derive(Clone)]
pub struct SelectedSetupContext {
    inner: Arc<ContextInner>,
}
impl std::fmt::Debug for SelectedSetupContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SelectedSetupContext")
            .field("prefix_bytes", &self.prefix_bytes())
            .field(
                "registration_completed",
                &self.inner.validation.get().is_some(),
            )
            .finish()
    }
}
impl SelectedSetupContext {
    /// Compare ALL full trusted inputs before constructing state or consulting any cache.
    pub fn new(suite: &[u8], descriptor: &[u8], seed: [u8; 32]) -> Result<Self, AkitaError> {
        if suite != SELECTED_SETUP_SUITE || descriptor != NORMATIVE_DESCRIPTOR_BYTES {
            return Err(invalid(
                "selected setup requires exact full trusted suite/descriptor bytes",
            ));
        }
        let seed = RegisteredSetupSeed::from_bytes(seed)?;
        let mut payload = Vec::new();
        payload
            .try_reserve_exact(162_865)
            .map_err(|_| invalid("setup context allocation failed"))?;
        payload.extend_from_slice(&SETUP_GRAMMAR_VERSION.to_le_bytes());
        payload.extend_from_slice(&(descriptor.len() as u64).to_le_bytes());
        payload.extend_from_slice(descriptor);
        payload.extend_from_slice(seed.bytes());
        let mut prefix = FramedPrefix::new(1, suite, LIMITS).map_err(xof_error)?;
        prefix
            .absorb(Record::new(RecordTag::Header, 0, 0, &payload).map_err(xof_error)?)
            .map_err(xof_error)?;
        if prefix.prefix_bytes() != PREFIX_BYTES {
            return Err(invalid("setup context framing length"));
        }
        Ok(Self {
            inner: Arc::new(ContextInner {
                prefix,
                validation: OnceLock::new(),
            }),
        })
    }
    /// Full input bytes already absorbed into the immutable shared prefix.
    pub fn prefix_bytes(&self) -> u64 {
        self.inner.prefix.prefix_bytes()
    }
    /// Stream every distinct registered coefficient before permitting any selected use.
    /// Completed success/failure is cached only in this exact immutable context/process.
    /// No serializing, persisting or loading a validated state is supported.
    pub fn register(&self) -> Result<RegisteredSelectedSetup, AkitaError> {
        let summary = completed_validation(&self.inner.validation, || {
            scan_all(|address| {
                let (reader, modulus, count, budget) = self.reader(address)?;
                scan_entry(reader, modulus, count, budget)
            })
        })?;
        // This is the ONLY production mint site, using only the fixed shared RawTape.
        Ok(RegisteredSelectedSetup {
            context: self.clone(),
            summary,
        })
    }
    fn reader(&self, address: Address) -> Result<(RawTape, SelectedModulus, u64, u64), AkitaError> {
        let (role, payload, modulus, count) = address.encode()?;
        let word = if modulus == SelectedModulus::Q28 {
            4
        } else {
            16
        };
        let budget = count * ATTEMPTS * word;
        let mut prefix = self.inner.prefix.clone();
        prefix
            .absorb(Record::new(RecordTag::Prover, role, 0, &payload).map_err(xof_error)?)
            .map_err(xof_error)?;
        Ok((
            prefix.reader(budget).map_err(xof_error)?,
            modulus,
            count,
            budget,
        ))
    }
}
/// Observed completed scan counts, not a proof/security admission flag.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SetupValidationSummary {
    pub distinct_coefficients: u64,
    pub xof_inputs: u64,
    pub raw_bytes: u64,
}
/// Nonforgeable successful decoding of this exact common setup.
/// Every selected prover/verifier entry and setup-derived B/VK/NTT cache must
/// retain/require this capability, including entries that perform no later reads.
/// It owns the scanned prefix and is deliberately not serializable/persistable.
#[derive(Clone, Debug)]
pub struct RegisteredSelectedSetup {
    context: SelectedSetupContext,
    summary: SetupValidationSummary,
}
impl RegisteredSelectedSetup {
    pub fn summary(&self) -> SetupValidationSummary {
        self.summary
    }
    pub fn context(&self) -> &SelectedSetupContext {
        &self.context
    }
}
// Private injected tapes use their OWN once-cell and never mint the production type.
fn completed_validation(
    cache: &OnceLock<Result<SetupValidationSummary, String>>,
    validate: impl FnOnce() -> Result<SetupValidationSummary, AkitaError>,
) -> Result<SetupValidationSummary, AkitaError> {
    cache
        .get_or_init(|| validate().map_err(|e| e.to_string()))
        .as_ref()
        .copied()
        .map_err(|e| invalid(e))
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Address {
    Typed(MatrixSpec, u32, u64),
    Ordinary(u64),
}
impl Address {
    fn encode(self) -> Result<(u32, Vec<u8>, SelectedModulus, u64), AkitaError> {
        match self {
            Self::Typed(spec, row, column) => {
                if !MATRIX_SPECS.contains(&spec)
                    || row >= spec.shape.rank
                    || column >= spec.shape.width
                {
                    return Err(invalid("unregistered selected typed entry"));
                }
                let (role, ring, kind) = match spec.position {
                    MatrixPosition::RootA => (1u8, 2u8, 1u8),
                    MatrixPosition::RootB => (2, 3, 2),
                    MatrixPosition::RootD => (3, 3, 2),
                    _ => return Err(invalid("ordinary setup must use common page addresses")),
                };
                let mut p = Vec::with_capacity(51);
                p.push(role);
                p.extend_from_slice(&0u64.to_le_bytes());
                p.extend_from_slice(&0u32.to_le_bytes());
                p.push(ring);
                p.extend_from_slice(&spec.shape.degree.to_le_bytes());
                p.push(kind);
                p.extend_from_slice(&spec.shape.modulus.value().to_le_bytes());
                p.extend_from_slice(&spec.shape.rank.to_le_bytes());
                p.extend_from_slice(&row.to_le_bytes());
                p.extend_from_slice(&column.to_le_bytes());
                Ok((1, p, spec.shape.modulus, u64::from(spec.shape.degree)))
            }
            Self::Ordinary(page) => {
                if page >= ORDINARY_SHARED_PREFIX_COEFFICIENTS / ORDINARY_PAGE_COEFFICIENTS {
                    return Err(invalid("ordinary setup page outside common prefix"));
                }
                let mut p = Vec::with_capacity(32);
                p.extend_from_slice(&ORDINARY_PAGE_COEFFICIENTS.to_le_bytes());
                p.extend_from_slice(&SelectedModulus::P128.value().to_le_bytes());
                p.extend_from_slice(&page.to_le_bytes());
                Ok((2, p, SelectedModulus::P128, ORDINARY_PAGE_COEFFICIENTS))
            }
        }
    }
}
fn scan_entry(
    reader: impl Tape,
    modulus: SelectedModulus,
    count: u64,
    budget: u64,
) -> Result<(u64, u64), AkitaError> {
    let mut entry = CappedEntry::new(reader, modulus, count);
    for _ in 0..count {
        entry.next()?;
    }
    Ok((count, budget - entry.remaining_bytes()))
}
fn scan_all(
    mut visit: impl FnMut(Address) -> Result<(u64, u64), AkitaError>,
) -> Result<SetupValidationSummary, AkitaError> {
    let mut summary = SetupValidationSummary {
        distinct_coefficients: 0,
        xof_inputs: 0,
        raw_bytes: 0,
    };
    let mut ordinary_max = 0;
    for spec in MATRIX_SPECS {
        if matches!(
            spec.position,
            MatrixPosition::RootA | MatrixPosition::RootB | MatrixPosition::RootD
        ) {
            for row in 0..spec.shape.rank {
                for column in 0..spec.shape.width {
                    let address = Address::Typed(spec, row, column);
                    let (count, bytes) = visit(address).map_err(|e| {
                        invalid(&format!("setup registration failed at {address:?}: {e}"))
                    })?;
                    summary.distinct_coefficients += count;
                    summary.xof_inputs += 1;
                    summary.raw_bytes += bytes;
                }
            }
        } else {
            ordinary_max = ordinary_max
                .max(u64::from(spec.shape.rank) * spec.shape.width * u64::from(spec.shape.degree));
        }
    }
    if ordinary_max != ORDINARY_SHARED_PREFIX_COEFFICIENTS {
        return Err(invalid("common setup extent mismatch"));
    }
    for page in 0..ordinary_max / ORDINARY_PAGE_COEFFICIENTS {
        let (count, bytes) = visit(Address::Ordinary(page)).map_err(|e| {
            invalid(&format!(
                "setup registration failed at ordinary page {page}: {e}"
            ))
        })?;
        summary.distinct_coefficients += count;
        summary.xof_inputs += 1;
        summary.raw_bytes += bytes;
    }
    if summary.distinct_coefficients != DISTINCT_COEFFICIENTS || summary.xof_inputs != 346_768 {
        return Err(invalid("incomplete selected setup registration scan"));
    }
    Ok(summary)
}
impl AdmittedMatrix {
    /// Same capped decoder as registration; any read error rejects the entire operation.
    pub fn typed_entry(&self, row: u32, column: u64) -> Result<SelectedEntryStream, AkitaError> {
        self.coefficient_index(row, column, 0)?;
        let (reader, modulus, count, _) =
            self.registration()
                .context
                .reader(Address::Typed(self.spec(), row, column))?;
        Ok(SelectedEntryStream {
            inner: CappedEntry::new(reader, modulus, count),
        })
    }
    /// Correlated common prefix slice, never a shape/copy-seeded independent matrix.
    pub fn ordinary_range(&self, start: u64, count: usize) -> Result<Vec<u128>, AkitaError> {
        if matches!(
            self.spec().position,
            MatrixPosition::RootA | MatrixPosition::RootB | MatrixPosition::RootD
        ) {
            return Err(invalid("typed setup is not an ordinary view"));
        }
        let end = start
            .checked_add(u64::try_from(count).map_err(|_| invalid("setup range overflow"))?)
            .ok_or_else(|| invalid("setup range overflow"))?;
        if end > self.coefficient_count()?
            || checked::product([count, 16]).is_none_or(|n| n > MAX_MATERIALIZED_BYTES)
        {
            return Err(invalid("ordinary setup range exceeds admitted view/budget"));
        }
        let mut output = Vec::new();
        output
            .try_reserve_exact(count)
            .map_err(|_| invalid("setup range allocation failed"))?;
        let mut index = start;
        while index < end {
            let page = index / ORDINARY_PAGE_COEFFICIENTS;
            let offset = index % ORDINARY_PAGE_COEFFICIENTS;
            let (reader, modulus, coefficients, _) = self
                .registration()
                .context
                .reader(Address::Ordinary(page))?;
            let mut entry = CappedEntry::new(reader, modulus, coefficients);
            for _ in 0..offset {
                entry.next()?;
            }
            let length = (ORDINARY_PAGE_COEFFICIENTS - offset).min(end - index);
            for _ in 0..length {
                output.push(entry.next()?);
            }
            index += length;
        }
        Ok(output)
    }
}
fn xof_error(error: jolt_transcript::full_prefix::FullPrefixError) -> AkitaError {
    invalid(&format!("selected setup framing: {error}"))
}
#[cfg(test)]
#[path = "selected/tests.rs"]
mod tests;
