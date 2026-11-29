//! Shared selected transport for the existing canonical sumcheck engine.
use super::*;
/// Site assembly for the existing canonical sumcheck engine. This describes a
/// phase of the fixed selected path, not another challenge catalog.
#[derive(Clone, Copy)]
pub enum SelectedSumcheckPhase {
    NativeRoot,
    Ordinary {
        protocol: akita_params::SumcheckProtocol,
        level: u32,
        stage: u32,
    },
}
impl SelectedSumcheckPhase {
    fn site(self, round: u32) -> SelectedBackendSite {
        match self {
            Self::NativeRoot => {
                SelectedBackendSite::NativeFusedRangeRelationSumcheckRound { round }
            }
            Self::Ordinary {
                protocol,
                level,
                stage,
            } => SelectedBackendSite::Ordinary(akita_params::GrindingSite::SumcheckRound {
                protocol,
                level,
                stage,
                round,
            }),
        }
    }
}
/// One linear borrow of the same backend wire. Dropping an incomplete phase
/// poisons that wire; neither a new transcript nor an extra claim P is created.
pub struct SelectedSumcheck<'w, 'a, C: BorrowedPcsChannel> {
    wire: &'w mut SelectedBackendWire<'a, C>,
    phase: SelectedSumcheckPhase,
    shape: akita_sumcheck::SumcheckShape,
    claim: P,
    claimed: bool,
    next: u32,
    pending: bool,
    finished: bool,
}
impl<'w, 'a, C: BorrowedPcsChannel> SelectedSumcheck<'w, 'a, C> {
    pub fn new(
        wire: &'w mut SelectedBackendWire<'a, C>,
        phase: SelectedSumcheckPhase,
        shape: akita_sumcheck::SumcheckShape,
        claim: P,
    ) -> Result<Self, AkitaError> {
        let valid = shape.num_rounds() <= 26
            && shape.degree_bound() <= 18
            && match phase {
                SelectedSumcheckPhase::NativeRoot => {
                    shape.num_rounds() == 25 && shape.degree_bound() == 18
                }
                SelectedSumcheckPhase::Ordinary {
                    protocol: akita_params::SumcheckProtocol::Stage3,
                    level: 0,
                    stage: 0,
                } => shape.num_rounds() == 26 && shape.degree_bound() == 2,
                SelectedSumcheckPhase::Ordinary {
                    protocol:
                        akita_params::SumcheckProtocol::Stage1 | akita_params::SumcheckProtocol::Stage2,
                    level: 1..=6,
                    ..
                } => true,
                _ => false,
            };
        if !valid {
            return wire.guard(Err(AkitaError::InvalidInput(
                "selected sumcheck phase/shape".into(),
            )));
        }
        if wire.current()?.site() != phase.site(0) {
            return wire.guard(Err(AkitaError::InvalidProof));
        }
        Ok(Self {
            wire,
            phase,
            shape,
            claim,
            claimed: false,
            next: 0,
            pending: false,
            finished: false,
        })
    }
    pub fn finish(mut self) -> Result<(), AkitaError> {
        if !self.claimed || self.pending || self.next as usize != self.shape.num_rounds() {
            return self.wire.guard(Err(AkitaError::InvalidProof));
        }
        self.finished = true;
        Ok(())
    }
}
impl<C: BorrowedPcsChannel> Drop for SelectedSumcheck<'_, '_, C> {
    fn drop(&mut self) {
        if !self.finished {
            self.wire.failed = true;
        }
    }
}
impl<C: BorrowedPcsChannel> akita_sumcheck::SumcheckTransport<P> for SelectedSumcheck<'_, '_, C> {
    fn public_claim(&mut self, invocation: u32, claim: P) -> Result<(), AkitaError> {
        if invocation != 0 || self.claimed || claim != self.claim {
            return self.wire.guard(Err(AkitaError::InvalidProof));
        }
        self.claimed = true;
        Ok(())
    }
    fn round_body(
        &mut self,
        invocation: u32,
        round: u32,
        coefficients: &mut [P],
    ) -> Result<(), AkitaError> {
        if invocation != 0
            || !self.claimed
            || self.pending
            || round != self.next
            || round as usize >= self.shape.num_rounds()
            || coefficients.len() != self.shape.degree_bound()
        {
            return self.wire.guard(Err(AkitaError::InvalidProof));
        }
        self.wire.fields(coefficients)?;
        self.pending = true;
        Ok(())
    }
    fn round_challenge(&mut self, invocation: u32, round: u32) -> Result<P, AkitaError> {
        if invocation != 0 || !self.pending || round != self.next {
            return self.wire.guard(Err(AkitaError::InvalidProof));
        }
        let values = self.wire.field_challenge(self.phase.site(self.next), 1)?;
        let challenge = *values.first().ok_or(AkitaError::InvalidProof)?;
        self.next = self.next.checked_add(1).ok_or(AkitaError::InvalidProof)?;
        self.pending = false;
        Ok(challenge)
    }
}
