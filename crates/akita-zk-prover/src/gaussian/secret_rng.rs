use core::mem::ManuallyDrop;
use core::sync::atomic::{compiler_fence, Ordering};

use rand_chacha::ChaCha20Rng;
use rand_core::{CryptoRng, Error, RngCore, SeedableRng};

/// ChaCha20 state and its buffered output are stored inline by rand_chacha.
pub(crate) struct SecretRng(ManuallyDrop<ChaCha20Rng>);

impl SecretRng {
    pub(crate) fn from_seed(seed: &[u8; 32]) -> Self {
        Self(ManuallyDrop::new(ChaCha20Rng::from_seed(*seed)))
    }
}

impl Drop for SecretRng {
    fn drop(&mut self) {
        let rng = core::ptr::addr_of_mut!(self.0).cast::<ChaCha20Rng>();
        // SAFETY: ManuallyDrop has the layout of its initialized inner RNG.
        // Drop through the raw pointer, then overwrite its storage without
        // reading padding or treating the zero bytes as a valid RNG.
        unsafe {
            rng.drop_in_place();
            let bytes = rng.cast::<u8>();
            for i in 0..core::mem::size_of::<ChaCha20Rng>() {
                bytes.add(i).write_volatile(0);
            }
        }
        compiler_fence(Ordering::SeqCst);
    }
}

impl RngCore for SecretRng {
    fn next_u32(&mut self) -> u32 {
        self.0.next_u32()
    }

    fn next_u64(&mut self) -> u64 {
        self.0.next_u64()
    }

    fn fill_bytes(&mut self, dest: &mut [u8]) {
        self.0.fill_bytes(dest);
    }

    fn try_fill_bytes(&mut self, dest: &mut [u8]) -> Result<(), Error> {
        self.0.try_fill_bytes(dest)
    }
}

impl CryptoRng for SecretRng {}
