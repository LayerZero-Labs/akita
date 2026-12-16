use super::*;

/// The standalone proof absorbs the run salt followed by the compressed pad image.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AkitaZkPadCommitment<F> {
    /// Fresh per-run prefix for all attempt keys.
    pub run_salt: [u8; 32],
    /// Compressed terminal payload (`cm(t_p)`).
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
    pub fn from_pad_payload(run_salt: [u8; 32], payload: PadPayload<F>) -> Self {
        Self {
            run_salt,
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
        let mut bytes = Vec::with_capacity(self.run_salt.len() + self.payload.len() * F::NUM_BYTES);
        bytes.extend_from_slice(&self.run_salt);
        for elem in &self.payload {
            bytes.extend_from_slice(elem.encode().as_ref());
        }
        bytes
    }
}
