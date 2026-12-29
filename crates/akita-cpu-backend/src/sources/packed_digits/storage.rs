//! Shared backing storage for clear and secret packed digits.

use std::sync::Arc;

use akita_error::{checked, AkitaError};
use akita_types::Secret;

pub(super) const VECTOR_LOAD_PADDING: usize = 16;

/// Backing byte buffer for packed signed digits. Secret bytes are wiped when
/// the last shared owner drops, error exits included.
#[derive(Clone)]
pub(super) enum PackedStorage {
    Empty,
    Bytes(Arc<Secret<Vec<u8>>>),
}

impl PackedStorage {
    pub(super) fn allocate_zeroed(len: usize, secret: bool) -> Self {
        Self::Bytes(Arc::new(Secret::new(vec![0; len], secret)))
    }

    /// Adopt an encoded payload and append local vector-load padding.
    pub(super) fn adopt_encoded(mut bytes: Vec<u8>) -> Result<Self, AkitaError> {
        bytes.try_reserve_exact(VECTOR_LOAD_PADDING).map_err(|_| {
            AkitaError::InvalidInput("packed signed-digit allocation failed".into())
        })?;
        bytes.resize(
            checked::sum([bytes.len(), VECTOR_LOAD_PADDING]).ok_or_else(|| {
                AkitaError::InvalidInput("packed signed-digit storage length overflow".into())
            })?,
            0,
        );
        Ok(Self::Bytes(Arc::new(Secret::new(bytes, false))))
    }

    #[inline]
    pub(super) fn is_secret(&self) -> bool {
        matches!(self, Self::Bytes(bytes) if bytes.is_secret())
    }

    #[inline]
    pub(super) fn as_slice(&self) -> &[u8] {
        match self {
            Self::Empty => &[],
            Self::Bytes(bytes) => bytes,
        }
    }

    #[inline]
    pub(super) fn get_mut(&mut self) -> Option<&mut [u8]> {
        match self {
            Self::Empty => None,
            Self::Bytes(bytes) => Arc::get_mut(bytes).map(|bytes| &mut bytes[..]),
        }
    }

    #[inline]
    pub(super) fn make_mut(&mut self) -> &mut [u8] {
        match self {
            Self::Empty => &mut [],
            Self::Bytes(bytes) => &mut Arc::make_mut(bytes)[..],
        }
    }
}

impl core::ops::Deref for PackedStorage {
    type Target = [u8];

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

impl core::fmt::Debug for PackedStorage {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Empty => f.write_str("Empty"),
            Self::Bytes(bytes) if bytes.is_secret() => f
                .debug_struct("Secret")
                .field("len", &bytes.len())
                .finish_non_exhaustive(),
            Self::Bytes(bytes) => f.debug_tuple("Clear").field(&&bytes[..]).finish(),
        }
    }
}

/// Secret bytes compare without a data-dependent exit.
impl PartialEq for PackedStorage {
    fn eq(&self, other: &Self) -> bool {
        let (a, b) = (self.as_slice(), other.as_slice());
        if !self.is_secret() && !other.is_secret() {
            return a == b;
        }
        let diff = a
            .iter()
            .zip(b)
            .fold(0u8, |diff, (x, y)| core::hint::black_box(diff | (x ^ y)));
        a.len() == b.len() && diff == 0
    }
}

impl Eq for PackedStorage {}
