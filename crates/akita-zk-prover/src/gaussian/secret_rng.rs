use akita_projection::kernels::{
    chacha::{fill_at, ChaChaScratch},
    Backend,
};
use rand_core::{CryptoRng, Error, RngCore};
use zeroize::{Zeroize, Zeroizing};

const ROUNDS: usize = 20;
// One AVX2 batch or two NEON batches.
const BATCH_BYTES: usize = 512;

/// ChaCha20 with a zero nonce and a cursor that advances in 32-bit words.
pub(crate) struct SecretRng {
    key: [u8; 32],
    backend: Backend,
    next_offset: u64,
    buffer: [u8; BATCH_BYTES],
    buffer_pos: usize,
    scratch: ChaChaScratch,
}

impl SecretRng {
    pub(crate) fn from_seed(seed: &[u8; 32]) -> Self {
        Self {
            key: *seed,
            backend: Backend::best_available(),
            next_offset: 0,
            buffer: [0; BATCH_BYTES],
            buffer_pos: BATCH_BYTES,
            scratch: ChaChaScratch::default(),
        }
    }
}

impl Drop for SecretRng {
    fn drop(&mut self) {
        self.scratch.wipe();
        self.buffer.zeroize();
        self.key.zeroize();
    }
}

impl RngCore for SecretRng {
    fn next_u32(&mut self) -> u32 {
        let mut bytes = Zeroizing::new([0; 4]);
        self.fill_bytes(&mut *bytes);
        u32::from_le_bytes(*bytes)
    }

    fn next_u64(&mut self) -> u64 {
        let mut bytes = Zeroizing::new([0; 8]);
        self.fill_bytes(&mut *bytes);
        u64::from_le_bytes(*bytes)
    }

    fn fill_bytes(&mut self, dest: &mut [u8]) {
        let buffered = (BATCH_BYTES - self.buffer_pos).min(dest.len());
        let (prefix, rest) = dest.split_at_mut(buffered);
        prefix.copy_from_slice(&self.buffer[self.buffer_pos..self.buffer_pos + buffered]);
        // rand_chacha consumes a whole word even for a partial-word read.
        self.buffer_pos += buffered.next_multiple_of(4);
        if rest.is_empty() {
            return;
        }

        let next_offset = self
            .next_offset
            .checked_add(rest.len().next_multiple_of(BATCH_BYTES) as u64)
            .expect("ChaCha20 byte offset exhausted");
        let (batches, tail) = rest.as_chunks_mut::<BATCH_BYTES>();
        let direct = batches.as_flattened_mut();
        if !direct.is_empty() {
            fill_at::<ROUNDS>(
                self.backend,
                &self.key,
                self.next_offset,
                direct,
                &mut self.scratch,
            );
        }
        if !tail.is_empty() {
            fill_at::<ROUNDS>(
                self.backend,
                &self.key,
                next_offset - BATCH_BYTES as u64,
                &mut self.buffer,
                &mut self.scratch,
            );
            tail.copy_from_slice(&self.buffer[..tail.len()]);
            self.buffer_pos = tail.len().next_multiple_of(4);
        }
        self.next_offset = next_offset;
    }

    fn try_fill_bytes(&mut self, dest: &mut [u8]) -> Result<(), Error> {
        self.fill_bytes(dest);
        Ok(())
    }
}

impl CryptoRng for SecretRng {}

#[cfg(test)]
mod tests {
    use super::*;
    use rand_chacha::ChaCha20Rng;
    use rand_core::SeedableRng;

    #[test]
    fn secret_rng_matches_rand_chacha20() {
        let seed = core::array::from_fn(|i| (19 * i + 7) as u8);
        for backend in [Backend::best_available(), Backend::Portable] {
            let mut rng = SecretRng::from_seed(&seed);
            rng.backend = backend;
            let mut reference = ChaCha20Rng::from_seed(seed);
            let mut actual = [0; 4096];
            let mut expected = [0; 4096];

            rng.fill_bytes(&mut actual);
            reference.fill_bytes(&mut expected);
            assert_eq!(actual, expected, "{backend:?}");

            for len in [0, 17, 63, 257, 1024, 508, 1, 513] {
                rng.try_fill_bytes(&mut actual[..len]).unwrap();
                reference.try_fill_bytes(&mut expected[..len]).unwrap();
                assert_eq!(actual[..len], expected[..len], "{backend:?}, {len} bytes");
                assert_eq!(rng.next_u32(), reference.next_u32());
                assert_eq!(rng.next_u64(), reference.next_u64());
            }

            // Start four blocks before the low counter word wraps.
            let mut rng = SecretRng::from_seed(&seed);
            rng.backend = backend;
            rng.next_offset = (u64::from(u32::MAX) - 3) * 64;
            reference.set_word_pos(u128::from(rng.next_offset / 4));
            rng.fill_bytes(&mut actual);
            reference.fill_bytes(&mut expected);
            assert_eq!(actual, expected, "{backend:?}, high counter word");

            // Read an integer across the boundary of the staging buffer.
            rng.fill_bytes(&mut actual[..BATCH_BYTES - 4]);
            reference.fill_bytes(&mut expected[..BATCH_BYTES - 4]);
            assert_eq!(rng.next_u64(), reference.next_u64());
        }
    }
}
