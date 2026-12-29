//! Eligibility and authenticated decoding for packed checked advice.

use super::{lemire_rank, read_bits, SparseChallengeStream};
use crate::checked_hint::AdviceEncoding;
use akita_error::AkitaError;

impl SparseChallengeStream {
    /// The schedule selects the record encoding without reading a tag.
    pub(crate) const fn advice_encoding(&self) -> AdviceEncoding {
        if self.count < 1024 || self.shell.rejection.is_some() {
            return AdviceEncoding::Positions;
        }
        match (
            self.shell.ring_d,
            self.shell.config.count_pm1,
            self.shell.config.count_pm2,
        ) {
            (64, 31, 10) => AdviceEncoding::Quartets,
            (128, 31, 0) => AdviceEncoding::Ternary,
            _ => AdviceEncoding::Positions,
        }
    }

    /// Advance `index` to the next candidate whose rank word is accepted by the
    /// Lemire map and return its `(rank, signs)` pair.
    ///
    /// A candidate whose rank word is rejected is skipped without consuming an
    /// advice record. Running out of candidates rejects, as the verifier does
    /// on the unhinted path.
    fn next_accepted_rank_and_signs(
        &self,
        message: &[u8],
        index: &mut usize,
    ) -> Result<(u128, u64), AkitaError> {
        let weight = self.shell.config.weight();
        let sign_bits = u32::try_from(weight).map_err(|_| AkitaError::InvalidProof)?;
        let candidate_bits = self.shell.candidate_bits;
        loop {
            if *index == self.candidates {
                return Err(AkitaError::InvalidProof);
            }
            let start = index
                .checked_mul(candidate_bits)
                .ok_or(AkitaError::InvalidProof)?;
            let rank_start = start.checked_add(weight).ok_or(AkitaError::InvalidProof)?;
            *index += 1;
            let word = read_bits(message, rank_start, self.shell.rank_bits)
                .map_err(|_| AkitaError::InvalidProof)?;
            if let Some(rank) = lemire_rank(
                word,
                self.shell.rank_space,
                self.shell.rank_bits,
                self.shell.reject_below,
            ) {
                let signs = read_bits(message, start, sign_bits)
                    .map_err(|_| AkitaError::InvalidProof)? as u64;
                return Ok((rank, signs));
            }
        }
    }

    /// Check one quartet record per accepted candidate, in candidate order.
    ///
    /// A candidate whose rank word is rejected consumes no record. Running out
    /// of candidates before `count` are accepted rejects, as the verifier does
    /// on the unhinted path.
    pub(crate) fn decode_checked_hints(&self, message: &[u8]) -> Result<Vec<[u64; 4]>, AkitaError> {
        if message.len() != self.message_len || self.advice_encoding() != AdviceEncoding::Quartets {
            return Err(AkitaError::InvalidProof);
        }
        crate::checked_hint::take(
            self.count.checked_mul(4).ok_or(AkitaError::InvalidProof)?,
            |hints| {
                let mut output = Vec::new();
                output
                    .try_reserve_exact(self.count)
                    .map_err(|_| AkitaError::InvalidProof)?;
                let mut index = 0;
                for chunk in hints.chunks_exact(4) {
                    let (rank, signs) = self.next_accepted_rank_and_signs(message, &mut index)?;
                    let words: [u64; 4] = chunk.try_into().map_err(|_| AkitaError::InvalidProof)?;
                    // Upper padding is a canonical zero, so unused bits cannot carry unchecked state.
                    if (words[0] | words[1] | words[2] | words[3]) >> 40 != 0 {
                        return Err(AkitaError::InvalidProof);
                    }
                    crate::checked_hint::validate(&words, rank, self.shell.pm1_rank_space, signs)?;
                    output.push(words);
                }
                Ok(output)
            },
        )
    }

    /// Check one ternary record per accepted candidate, in candidate order.
    ///
    /// A candidate whose rank word is rejected consumes no record. Running out
    /// of candidates before `count` are accepted rejects, as the verifier does
    /// on the unhinted path.
    pub(crate) fn decode_ternary_hints(&self, message: &[u8]) -> Result<Vec<[u64; 4]>, AkitaError> {
        if message.len() != self.message_len || self.advice_encoding() != AdviceEncoding::Ternary {
            return Err(AkitaError::InvalidProof);
        }
        crate::checked_hint::take(
            self.count.checked_mul(4).ok_or(AkitaError::InvalidProof)?,
            |hints| {
                let mut output = Vec::new();
                output
                    .try_reserve_exact(self.count)
                    .map_err(|_| AkitaError::InvalidProof)?;
                let mut index = 0;
                for chunk in hints.chunks_exact(4) {
                    let (rank, signs) = self.next_accepted_rank_and_signs(message, &mut index)?;
                    let words = chunk.try_into().map_err(|_| AkitaError::InvalidProof)?;
                    crate::checked_hint::ternary::validate(&words, rank, signs)?;
                    output.push(words);
                }
                Ok(output)
            },
        )
    }
}
