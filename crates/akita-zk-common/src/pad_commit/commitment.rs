use super::*;

/// Wire-encoded pad commitment wrapping [`PadPayload<F>`] and implementing
/// [`spongefish::Encoding`] (256 canonical little-endian bytes for `Fp128`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AkitaZkPadCommitment<F> {
    /// Compressed 16-element terminal payload (`cm(t_p)`).
    pub payload: Vec<F>,
}

impl<F> AkitaZkPadCommitment<F> {
    /// Convert into [`PadPayload<F>`].
    #[must_use]
    pub fn into_pad_payload(self) -> PadPayload<F> {
        PadPayload {
            payload: self.payload,
        }
    }

    /// Construct from [`PadPayload<F>`].
    #[must_use]
    pub fn from_pad_payload(payload: PadPayload<F>) -> Self {
        Self {
            payload: payload.payload,
        }
    }

    /// View as a [`PadPayload<F>`] clone.
    #[must_use]
    pub fn to_pad_payload(&self) -> PadPayload<F>
    where
        F: Clone,
    {
        PadPayload {
            payload: self.payload.clone(),
        }
    }
}

impl<F: CanonicalEncoding + Encoding> Encoding for AkitaZkPadCommitment<F> {
    fn encode(&self) -> impl AsRef<[u8]> {
        let mut bytes = Vec::with_capacity(self.payload.len() * F::NUM_BYTES);
        for elem in &self.payload {
            bytes.extend_from_slice(elem.encode().as_ref());
        }
        bytes
    }
}
