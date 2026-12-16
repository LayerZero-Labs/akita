//! Shared backing storage for clear and secret packed digits.

use std::sync::Arc;

use akita_error::{checked, AkitaError};
use zeroize::Zeroizing;

pub(super) const VECTOR_LOAD_PADDING: usize = 16;

/// Backing byte buffer for packed signed digits.
///
/// Clear witnesses keep a plain `Arc<Vec<u8>>` with zero wipe overhead on drop.
/// Hidden witnesses carry `Arc<Zeroizing<Vec<u8>>>` so packed bytes are wiped
/// when the final shared owner drops (including on error exits).
#[derive(Clone)]
pub(super) enum PackedStorage {
    Empty,
    Clear(Arc<Vec<u8>>),
    Secret(Arc<Zeroizing<Vec<u8>>>),
}

impl PackedStorage {
    pub(super) fn allocate_zeroed(len: usize, secret: bool) -> Self {
        if secret {
            Self::Secret(Arc::new(Zeroizing::new(vec![0; len])))
        } else {
            Self::Clear(Arc::new(vec![0; len]))
        }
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
        Ok(Self::Clear(Arc::new(bytes)))
    }

    #[inline]
    pub(super) fn is_secret(&self) -> bool {
        matches!(self, Self::Secret(_))
    }

    #[inline]
    pub(super) fn as_slice(&self) -> &[u8] {
        match self {
            Self::Empty => &[],
            Self::Clear(bytes) => bytes.as_slice(),
            Self::Secret(bytes) => bytes.as_slice(),
        }
    }

    #[inline]
    pub(super) fn get_mut(&mut self) -> Option<&mut [u8]> {
        match self {
            Self::Empty => None,
            Self::Clear(bytes) => Arc::get_mut(bytes).map(Vec::as_mut_slice),
            Self::Secret(bytes) => Arc::get_mut(bytes).map(|buf| buf.as_mut_slice()),
        }
    }

    #[inline]
    pub(super) fn make_mut(&mut self) -> &mut [u8] {
        match self {
            Self::Empty => &mut [],
            Self::Clear(bytes) => Arc::make_mut(bytes).as_mut_slice(),
            Self::Secret(bytes) => Arc::make_mut(bytes).as_mut_slice(),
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
            Self::Clear(bytes) => f.debug_tuple("Clear").field(bytes).finish(),
            Self::Secret(bytes) => f
                .debug_struct("Secret")
                .field("len", &bytes.len())
                .finish_non_exhaustive(),
        }
    }
}

impl PartialEq for PackedStorage {
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl Eq for PackedStorage {}
