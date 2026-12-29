//! Fold-challenge drawing: one challenge message per commitment group, over
//! the live channel or a prover-side preview.
//!
//! A draw absorbs nothing. The schedule bound in the instance descriptor fixes
//! the family, and the group's position in the transcript fixes its index and
//! counts, so the message continues the squeeze run before it.

use crate::checked_hint::{Advice, AdviceEncoding};
use crate::sampler::SparseChallengeShell;
use crate::{Challenges, FoldChallengeDistribution, OperatorNormRejection, SparseChallengeStream};
use akita_error::AkitaError;
use akita_transcript::ProofChannel;

#[cfg(feature = "projected-l2")]
mod projected_l2;

/// Algebraic domain of one fold-challenge draw.
///
/// Coefficient packing draws in a challenge subring whose dimension must equal
/// the family's ring dimension, under that subring's filter when the family
/// has one. Like the family, the domain is bound by the descriptor, not
/// absorbed by the draw.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FoldChallengeDrawDomain {
    EvaluationTrace,
    SubringCoefficientPacking { challenge_subring_dimension: usize },
}

/// Map from each decoded challenge to the challenge a fold uses.
///
/// Extension seam: projected L2 norm check (#538). The norm check prices a
/// fold response at its mean, `E‖Σ_b c_b s_b‖² = κ₂² Σ_b ‖s_b‖²`
/// (`specs/projected-l2-norm-check.md`), which holds for a challenge law
/// invariant under negation and the Galois automorphisms; a filtered family
/// obtains that invariance from `SignedAutomorphism` (feature `projected-l2`)
/// whatever its filter. Every other family draws [`Self::Identity`]: it
/// reads no trailer and uses each decoded challenge as is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FoldChallengeSymmetry {
    /// The decoded challenge itself.
    Identity,
    /// `ε σ_J(c)` for the decoded challenge `c`, with `σ_J: X -> X^J` for an
    /// odd `J` modulo `2d` and a sign `ε`, uniform and read from the message
    /// after the candidate pool. Only an operator-norm family takes it.
    #[cfg(feature = "projected-l2")]
    SignedAutomorphism,
}

/// The sparse challenge family one fold group draws from: its algebraic
/// domain, ring dimension, distribution and operator-norm policy.
///
/// Schedules build it once; the grinding plan prices the fold from it and
/// every draw decodes with it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FoldChallengeFamily {
    domain: FoldChallengeDrawDomain,
    shell: FamilyShell,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FamilyShell {
    SignedSparse(SparseChallengeShell),
    /// Decoded from one 32-byte message by indexed SHAKE256 substreams.
    #[cfg(feature = "binary")]
    BinaryRoot {
        ring_d: usize,
    },
}

impl FoldChallengeFamily {
    /// Validate one family.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidInput`] when a coefficient-packing family
    /// disagrees with its subring dimension, or carries an operator-norm
    /// policy in a build without the `projected-l2` feature, and
    /// [`AkitaError::InvalidSetup`] for an unsupported shell, distribution or
    /// policy.
    pub fn new(
        domain: FoldChallengeDrawDomain,
        ring_d: usize,
        distribution: impl Into<FoldChallengeDistribution>,
        rejection: Option<OperatorNormRejection>,
    ) -> Result<Self, AkitaError> {
        if let FoldChallengeDrawDomain::SubringCoefficientPacking {
            challenge_subring_dimension,
        } = domain
        {
            if ring_d != challenge_subring_dimension {
                return Err(AkitaError::InvalidInput(
                    "coefficient-packing draw dimension mismatch".into(),
                ));
            }
            // Extension seam: projected L2 norm check (#538). Only that check
            // prices a packed fold's A collision by the challenge operator
            // norm; every other packed fold is on the L-infinity route, whose
            // response model assumes unfiltered draws.
            if rejection.is_some() && !cfg!(feature = "projected-l2") {
                return Err(AkitaError::InvalidInput(
                    "coefficient-packing draws require the L-infinity security route".into(),
                ));
            }
        }
        let shell = match distribution.into() {
            FoldChallengeDistribution::SignedSparse(config) => {
                FamilyShell::SignedSparse(SparseChallengeShell::new(ring_d, &config, rejection)?)
            }
            #[cfg(feature = "binary")]
            FoldChallengeDistribution::BinaryRoot => {
                if rejection.is_some() {
                    return Err(AkitaError::InvalidSetup(
                        "binary root family has no operator-norm rejection policy".into(),
                    ));
                }
                crate::binary::root_family::validate(ring_d, 0)
                    .map_err(|error| AkitaError::InvalidSetup(error.into()))?;
                FamilyShell::BinaryRoot { ring_d }
            }
        };
        Ok(Self { domain, shell })
    }

    /// Message layout and decoder for `count` challenges of a signed-sparse
    /// family.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidSetup`] when `count` is zero, the
    /// message exceeds the message limit, or the family is not signed-sparse.
    pub fn stream(&self, count: usize) -> Result<SparseChallengeStream, AkitaError> {
        match self.shell {
            FamilyShell::SignedSparse(shell) => shell.stream(count),
            #[cfg(feature = "binary")]
            FamilyShell::BinaryRoot { .. } => Err(AkitaError::InvalidSetup(
                "binary root challenges have no sparse message stream".into(),
            )),
        }
    }

    /// Byte length of the one message that `count` challenges decode from.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidSetup`] when `count` is zero or the
    /// message exceeds the message limit.
    pub fn message_len(&self, count: usize) -> Result<usize, AkitaError> {
        match self.shell {
            FamilyShell::SignedSparse(shell) => Ok(shell.stream(count)?.message_len()),
            #[cfg(feature = "binary")]
            FamilyShell::BinaryRoot { .. } => {
                if count == 0 {
                    return Err(AkitaError::InvalidSetup(
                        "binary root challenge count must be positive".into(),
                    ));
                }
                Ok(crate::binary::BINARY_CHALLENGE_SEED_LEN)
            }
        }
    }

    /// Upper bound, in units of `2^-64`, on the probability that one honest
    /// draw of `count` challenges exhausts its pool at the certified rate; zero
    /// for a family without an operator-norm filter. `None` when no draw of
    /// `count` challenges fits: its message exceeds the message limit, or a
    /// filtered `count` is past its certificate row's pool-exhaustion table.
    ///
    /// # Errors
    ///
    /// [`AkitaError::InvalidSetup`] when `count` is zero or the pool size
    /// overflows.
    #[cfg(feature = "projected-l2")]
    pub fn exhaustion_bound(&self, count: usize) -> Result<Option<u64>, AkitaError> {
        match self.shell {
            FamilyShell::SignedSparse(shell) => match shell.fitting_stream(count)? {
                Some(stream) => stream.exhaustion_bound(),
                None => Ok(None),
            },
            #[cfg(feature = "binary")]
            FamilyShell::BinaryRoot { .. } => Ok(Some(0)),
        }
    }

    /// Guaranteed `log2` size of the set each challenge is uniform on, for
    /// any challenge count: `K` for an unfiltered family, the certified
    /// exponent for an operator-norm one, and the floor of the exact support
    /// entropy for the binary root family. A symmetrized challenge need not be
    /// uniform on any set, but no value has probability above `2^-set_bits`.
    #[must_use]
    pub fn set_bits(&self) -> u32 {
        match self.shell {
            FamilyShell::SignedSparse(shell) => shell.set_bits(),
            #[cfg(feature = "binary")]
            FamilyShell::BinaryRoot { ring_d } => {
                crate::binary::root_family::entropy_bits(ring_d).floor() as u32
            }
        }
    }

    #[must_use]
    pub const fn domain(&self) -> FoldChallengeDrawDomain {
        self.domain
    }

    #[must_use]
    pub const fn ring_d(&self) -> usize {
        match self.shell {
            FamilyShell::SignedSparse(shell) => shell.ring_d(),
            #[cfg(feature = "binary")]
            FamilyShell::BinaryRoot { ring_d } => ring_d,
        }
    }

    #[must_use]
    pub const fn distribution(&self) -> FoldChallengeDistribution {
        match self.shell {
            FamilyShell::SignedSparse(shell) => {
                FoldChallengeDistribution::SignedSparse(shell.config())
            }
            #[cfg(feature = "binary")]
            FamilyShell::BinaryRoot { .. } => FoldChallengeDistribution::BinaryRoot,
        }
    }

    #[must_use]
    pub const fn rejection(&self) -> Option<OperatorNormRejection> {
        match self.shell {
            FamilyShell::SignedSparse(shell) => shell.rejection(),
            #[cfg(feature = "binary")]
            FamilyShell::BinaryRoot { .. } => None,
        }
    }

    #[must_use]
    pub const fn symmetry(&self) -> FoldChallengeSymmetry {
        match self.shell {
            FamilyShell::SignedSparse(shell) => shell.symmetry(),
            #[cfg(feature = "binary")]
            FamilyShell::BinaryRoot { .. } => FoldChallengeSymmetry::Identity,
        }
    }

    /// This family, mapping each decoded challenge by `symmetry`.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidSetup`] when a symmetry other than the
    /// identity is requested for a family without an operator-norm filter or
    /// whose ring dimension is not a power of two.
    pub fn with_symmetry(self, symmetry: FoldChallengeSymmetry) -> Result<Self, AkitaError> {
        let shell = match self.shell {
            FamilyShell::SignedSparse(shell) => {
                FamilyShell::SignedSparse(shell.with_symmetry(symmetry)?)
            }
            #[cfg(feature = "binary")]
            FamilyShell::BinaryRoot { ring_d } => match symmetry {
                FoldChallengeSymmetry::Identity => FamilyShell::BinaryRoot { ring_d },
                #[cfg(feature = "projected-l2")]
                FoldChallengeSymmetry::SignedAutomorphism => {
                    return Err(AkitaError::InvalidSetup(
                        "binary root family has no operator-norm filter to symmetrize".into(),
                    ));
                }
            },
        };
        Ok(Self { shell, ..self })
    }

    /// Operator-norm bound `Γ` a collision argument may use for one challenge
    /// of this family: the certified threshold of the filter the family draws
    /// under, or the worst-case ℓ1 norm when it draws unfiltered. A family
    /// whose shell has a certified filter but draws unfiltered, as an
    /// L-infinity fold does, gets the ℓ1 norm. A coefficient-packing
    /// challenge has the same bound after its embedding into the A ring, and
    /// a symmetrized challenge has it because the symmetry only permutes and
    /// negates the challenge's values at the roots of `X^d + 1`.
    #[must_use]
    pub fn collision_operator_bound(&self) -> u128 {
        self.rejection().map_or_else(
            || self.distribution().l1_norm() as u128,
            |rejection| u128::from(rejection.threshold),
        )
    }
}

pub trait FoldDraw {
    /// Squeeze one group's challenge message of exactly `len` bytes and
    /// decode it. `decode` returns `None` when an operator-norm pool runs out;
    /// the verifier adapter rejects then.
    fn draw_message<T>(
        &mut self,
        len: usize,
        decode: impl FnOnce(&[u8]) -> Result<Option<T>, AkitaError>,
    ) -> Result<Option<T>, AkitaError>;

    /// Draw one group's challenges: squeeze and decode one message of the
    /// family's fixed length.
    ///
    /// Returns `None` when the message's operator-norm pool runs out, which
    /// a prover treats as a failed fold-response candidate. The verifier
    /// adapter rejects instead, so it never returns `None`.
    fn draw_fold_challenges(
        &mut self,
        family: &FoldChallengeFamily,
        num_live_blocks: usize,
        num_claims: usize,
    ) -> Result<Option<Challenges>, AkitaError> {
        if num_live_blocks == 0 || num_claims == 0 {
            return Err(AkitaError::InvalidInput(
                "fold challenges require positive num_live_blocks and claims".to_string(),
            ));
        }
        let total = num_live_blocks.checked_mul(num_claims).ok_or_else(|| {
            AkitaError::InvalidSetup("sparse challenge count overflow".to_string())
        })?;
        match family.shell {
            FamilyShell::SignedSparse(shell) => {
                let stream = shell.stream(total)?;
                let advice = crate::checked_hint::mode();
                let encoding = stream.advice_encoding();
                match (advice, encoding) {
                    (Advice::Verify, AdviceEncoding::Quartets) => {
                        return self.draw_message(stream.message_len(), |message| {
                            Ok(Some(Challenges::from_checked_quartets(
                                stream.decode_checked_hints(message)?,
                                num_live_blocks,
                                num_claims,
                            )?))
                        });
                    }
                    (Advice::Verify, AdviceEncoding::Ternary) => {
                        return self.draw_message(stream.message_len(), |message| {
                            Ok(Some(Challenges::from_checked_ternary(
                                stream.decode_ternary_hints(message)?,
                                num_live_blocks,
                                num_claims,
                            )?))
                        });
                    }
                    _ => {}
                }
                // Only position draws consume or record advice while decoding.
                let positions = if encoding == AdviceEncoding::Positions {
                    advice
                } else {
                    Advice::Off
                };
                let challenges = self.draw_message(stream.message_len(), |message| {
                    stream.decode_with(message, positions)
                })?;
                if let (Advice::Record, Some(challenges)) = (advice, &challenges) {
                    for challenge in challenges {
                        let words = match encoding {
                            AdviceEncoding::Quartets => {
                                crate::checked_hint::encode_quartets(challenge)
                            }
                            AdviceEncoding::Ternary => {
                                crate::checked_hint::ternary::encode(challenge)
                            }
                            AdviceEncoding::Positions => break,
                        }?;
                        crate::checked_hint::record(words.into_iter())?;
                    }
                }
                challenges
                    .map(|challenges| {
                        Challenges::from_sampled(
                            challenges,
                            num_live_blocks,
                            num_claims,
                            shell.ring_d(),
                            shell.config(),
                        )
                    })
                    .transpose()
            }
            #[cfg(feature = "binary")]
            FamilyShell::BinaryRoot { .. } => {
                let challenges =
                    self.draw_message(crate::binary::BINARY_CHALLENGE_SEED_LEN, |message| {
                        let seed = message.try_into().map_err(|_| {
                            AkitaError::Internal("binary root message has the wrong width".into())
                        })?;
                        crate::binary::root_family::sample(seed, total).map(Some)
                    })?;
                challenges
                    .map(|challenges| {
                        Challenges::from_sparse(challenges, num_live_blocks, num_claims)
                    })
                    .transpose()
            }
        }
    }
}

fn fold_record(
    level: u32,
    group: u32,
    message_len: usize,
) -> akita_transcript::ProtocolContextRecord {
    akita_transcript::ProtocolContextRecord::new(
        akita_transcript::ProtocolSiteId {
            family: akita_transcript::SITE_FAMILY_FOLD_CHALLENGE,
            level,
            group,
            ..akita_transcript::ProtocolSiteId::default()
        }
        .to_bytes(),
        akita_transcript::ProtocolMessageKind::Challenge as u32,
        0,
        0,
        message_len as u64,
    )
}

/// One group-local fold draw against a candidate public state.
#[cfg(feature = "prover")]
pub struct PreviewFoldDraw<'a> {
    preview: &'a mut akita_transcript::FoldPreview,
}

#[cfg(feature = "prover")]
impl<'a> PreviewFoldDraw<'a> {
    /// Bind this short-lived draw adapter to one schedule-derived fold group.
    #[must_use]
    pub const fn new(preview: &'a mut akita_transcript::FoldPreview) -> Self {
        Self { preview }
    }
}

#[cfg(feature = "prover")]
impl FoldDraw for PreviewFoldDraw<'_> {
    fn draw_message<T>(
        &mut self,
        len: usize,
        decode: impl FnOnce(&[u8]) -> Result<Option<T>, AkitaError>,
    ) -> Result<Option<T>, AkitaError> {
        self.preview.challenge_message(len, decode)
    }
}

/// One group-local fold draw against the live prover channel.
pub struct ProverFoldDraw<'a> {
    state: &'a mut akita_transcript::ProverChannel,
    level: u32,
    group: u32,
}

impl<'a> ProverFoldDraw<'a> {
    /// Bind this short-lived draw adapter to one schedule-derived fold group.
    #[must_use]
    pub const fn new(
        state: &'a mut akita_transcript::ProverChannel,
        level: u32,
        group: u32,
    ) -> Self {
        Self {
            state,
            level,
            group,
        }
    }
}

impl FoldDraw for ProverFoldDraw<'_> {
    fn draw_message<T>(
        &mut self,
        len: usize,
        decode: impl FnOnce(&[u8]) -> Result<Option<T>, AkitaError>,
    ) -> Result<Option<T>, AkitaError> {
        self.state.context(fold_record(self.level, self.group, len));
        self.state.challenge_message(len, decode)
    }
}

/// One group-local fold draw against the live verifier channel, or a channel
/// over it: fold challenges are public, so any channel draws them the same.
pub struct VerifierFoldDraw<'a, S> {
    state: &'a mut S,
    level: u32,
    group: u32,
}

impl<'a, S: akita_transcript::ProofChannel> VerifierFoldDraw<'a, S> {
    /// Bind this short-lived draw adapter to one schedule-derived fold group.
    #[must_use]
    pub const fn new(state: &'a mut S, level: u32, group: u32) -> Self {
        Self {
            state,
            level,
            group,
        }
    }
}

impl<S: akita_transcript::ProofChannel> FoldDraw for VerifierFoldDraw<'_, S> {
    fn draw_message<T>(
        &mut self,
        len: usize,
        decode: impl FnOnce(&[u8]) -> Result<Option<T>, AkitaError>,
    ) -> Result<Option<T>, AkitaError> {
        self.state.context(fold_record(self.level, self.group, len));
        self.state.challenge_message(len, |message| {
            decode(message)?.map(Some).ok_or(AkitaError::InvalidProof)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SparseChallengeConfig;

    #[derive(Default)]
    struct CapturingDraw {
        message_lens: Vec<usize>,
    }

    impl FoldDraw for CapturingDraw {
        fn draw_message<T>(
            &mut self,
            len: usize,
            decode: impl FnOnce(&[u8]) -> Result<Option<T>, AkitaError>,
        ) -> Result<Option<T>, AkitaError> {
            self.message_lens.push(len);
            decode(&vec![7; len])
        }
    }

    fn family(
        domain: FoldChallengeDrawDomain,
        ring_d: usize,
        config: SparseChallengeConfig,
    ) -> Result<FoldChallengeFamily, AkitaError> {
        FoldChallengeFamily::new(domain, ring_d, config, None)
    }

    #[test]
    fn evaluation_trace_draw_squeezes_one_family_message() {
        let config = SparseChallengeConfig::production_for_ring_dim(64).unwrap();
        let family = family(FoldChallengeDrawDomain::EvaluationTrace, 64, config).unwrap();
        let mut draw = CapturingDraw::default();
        let challenges = draw.draw_fold_challenges(&family, 3, 4).unwrap().unwrap();
        assert_eq!(challenges.num_claims(), 4);
        assert_eq!(
            draw.message_lens,
            vec![family.stream(12).unwrap().message_len()]
        );
        assert!(draw.draw_fold_challenges(&family, 0, 4).is_err());
        assert!(draw.draw_fold_challenges(&family, 3, 0).is_err());
        assert_eq!(draw.message_lens.len(), 1);
    }

    #[test]
    fn packing_family_requires_matching_subring_dimension() {
        let packing = |d: usize| FoldChallengeDrawDomain::SubringCoefficientPacking {
            challenge_subring_dimension: d,
        };
        let config_64 = SparseChallengeConfig::production_for_ring_dim(64).unwrap();
        let config_128 = SparseChallengeConfig::production_for_ring_dim(128).unwrap();
        let mut draw_64 = CapturingDraw::default();
        draw_64
            .draw_fold_challenges(&family(packing(64), 64, config_64).unwrap(), 2, 1)
            .unwrap();
        let mut draw_128 = CapturingDraw::default();
        draw_128
            .draw_fold_challenges(&family(packing(128), 128, config_128).unwrap(), 2, 1)
            .unwrap();
        assert_eq!(draw_64.message_lens.len(), 1);
        assert_eq!(draw_128.message_lens.len(), 1);
        assert!(family(packing(64), 128, config_128).is_err());
        let filtered = FoldChallengeFamily::new(
            packing(64),
            64,
            crate::D64_SELECTIVE_L2_CHALLENGE_CONFIG,
            Some(OperatorNormRejection::D64_SELECTIVE_L2),
        );
        if cfg!(feature = "projected-l2") {
            assert!(filtered.is_ok());
        } else {
            assert!(matches!(filtered, Err(AkitaError::InvalidInput(_))));
        }
    }

    #[test]
    fn collision_operator_bound_is_the_drawn_filter_threshold_or_the_l1_norm() {
        let trace = FoldChallengeDrawDomain::EvaluationTrace;
        let d128 = crate::D128_SELECTIVE_L2_CHALLENGE_CONFIG;
        let filtered = FoldChallengeFamily::new(
            trace,
            128,
            d128,
            Some(OperatorNormRejection::D128_SELECTIVE_L2),
        )
        .unwrap();
        assert_eq!(filtered.collision_operator_bound(), 13);
        // The same shell drawn unfiltered, as an L-infinity fold draws it.
        assert_eq!(
            family(trace, 128, d128).unwrap().collision_operator_bound(),
            31
        );
        let packing_64 = FoldChallengeDrawDomain::SubringCoefficientPacking {
            challenge_subring_dimension: 64,
        };
        let production_64 = SparseChallengeConfig::production_for_ring_dim(64).unwrap();
        assert_eq!(
            family(packing_64, 64, production_64)
                .unwrap()
                .collision_operator_bound(),
            51
        );
    }
}
