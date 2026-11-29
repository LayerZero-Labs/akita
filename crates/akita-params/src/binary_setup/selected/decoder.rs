//! One capped decoder shared by registration and subsequent selected reads.
use super::{invalid, SelectedModulus};
use akita_error::AkitaError;
use jolt_transcript::full_prefix::RawTape;

pub(super) const ATTEMPTS: u64 = 256;
pub(super) const Q_THRESHOLD: u128 = 4_294_933_648;

/// Production uses only RawTape; injected test sources cannot mint registration.
pub(super) trait Tape {
    fn read(&mut self, output: &mut [u8]) -> Result<(), AkitaError>;
    fn remaining(&self) -> u64;
}
impl Tape for RawTape {
    fn read(&mut self, output: &mut [u8]) -> Result<(), AkitaError> {
        RawTape::read(self, output).map_err(|e| invalid(&format!("selected setup tape: {e}")))
    }
    fn remaining(&self) -> u64 {
        RawTape::remaining(self)
    }
}

pub(super) struct CappedEntry<R> {
    tape: R,
    modulus: SelectedModulus,
    remaining: u64,
    failed: bool,
}
impl<R: Tape> CappedEntry<R> {
    pub(super) fn new(tape: R, modulus: SelectedModulus, coefficients: u64) -> Self {
        Self {
            tape,
            modulus,
            remaining: coefficients,
            failed: false,
        }
    }
    pub(super) fn remaining_bytes(&self) -> u64 {
        self.tape.remaining()
    }
    pub(super) fn next(&mut self) -> Result<u128, AkitaError> {
        if self.failed || self.remaining == 0 {
            return Err(invalid("selected setup entry exhausted or poisoned"));
        }
        match sample(&mut self.tape, self.modulus) {
            Ok(value) => {
                self.remaining -= 1;
                Ok(value)
            }
            Err(error) => {
                self.failed = true;
                Err(error)
            }
        }
    }
    fn fill<T>(
        &mut self,
        output: &mut [T],
        modulus: SelectedModulus,
        convert: impl Fn(u128) -> T,
    ) -> Result<(), AkitaError> {
        if self.failed
            || self.modulus != modulus
            || u64::try_from(output.len()).map_or(true, |n| n > self.remaining)
        {
            return Err(invalid(
                "selected setup entry kind or coefficient limit mismatch",
            ));
        }
        for value in output {
            *value = convert(self.next()?);
        }
        Ok(())
    }
}
fn sample(reader: &mut impl Tape, modulus: SelectedModulus) -> Result<u128, AkitaError> {
    for _ in 0..ATTEMPTS {
        let candidate = match modulus {
            SelectedModulus::Q28 => {
                let mut word = [0; 4];
                reader.read(&mut word)?;
                u128::from(u32::from_le_bytes(word))
            }
            SelectedModulus::P128 => {
                let mut word = [0; 16];
                reader.read(&mut word)?;
                u128::from_le_bytes(word)
            }
        };
        let threshold = match modulus {
            SelectedModulus::Q28 => Q_THRESHOLD,
            SelectedModulus::P128 => modulus.value(),
        };
        if candidate < threshold {
            return Ok(match modulus {
                SelectedModulus::Q28 => candidate % modulus.value(),
                SelectedModulus::P128 => candidate,
            });
        }
    }
    Err(invalid(
        "selected setup coefficient exhausted its 256-attempt cap",
    ))
}
/// An admitted entry, yielding power-basis coefficients of X^0, X^1, ... .
/// Any failed draw poisons it; the caller must reject the entire operation.
pub struct SelectedEntryStream {
    pub(super) inner: CappedEntry<RawTape>,
}
impl SelectedEntryStream {
    /// Fill canonical q28 residues, without the legacy three-byte codec.
    pub fn fill_q28(&mut self, output: &mut [u32]) -> Result<(), AkitaError> {
        self.inner.fill(output, SelectedModulus::Q28, |v| v as u32)
    }
    /// Fill canonical P128 residues with at most256 attempts per coefficient.
    pub fn fill_p128(&mut self, output: &mut [u128]) -> Result<(), AkitaError> {
        self.inner.fill(output, SelectedModulus::P128, |v| v)
    }
}
