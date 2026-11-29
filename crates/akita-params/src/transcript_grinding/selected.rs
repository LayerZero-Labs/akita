//! Frozen selected backend debit and physical-answer pricing.
//!
//! This is the parameter owner, separate from the legacy 128-bit grinding plan.
//! It validates pricing/ownership and nonce bounds, not a work gate or a proof.
use super::{GrindingSite, SumcheckProtocol};
use akita_error::AkitaError;
use jolt_transcript::{grind_bits_for_loss, ChallengeSetSize};
use std::fmt::{Display, Formatter};

#[path = "selected_rows.rs"]
mod rows;

/// Backend roles are global roles516..1116, after the516 application roles.
pub const BACKEND_ROLE_BASE: u32 = 516;
/// Exactly601 physical answers per copy; logical metadata draws no extra answer.
pub const PHYSICAL_ROLE_COUNT: usize = 601;
/// Per-call bad-answer target for the protected copy.
pub const TARGET_BITS: u32 = 130;
/// Largest difficulty admitted by this frozen catalog.
pub const SELECTED_MAX_GRIND_BITS: u8 = 12;
/// Every answer carries one fixed little-endian u64, including zero-work answers.
pub const WORK_NONCE_BYTES: u64 = 8;

/// Exact supported challenge cardinalities. Nominal field bit widths are not orders.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExactOrder {
    P128,
    BinaryBall162Weight46,
    Q28Power7,
    Ordinary128,
    Ordinary129,
}
impl ExactOrder {
    /// Human-readable exact integer, for cross-language audit traces only.
    pub const fn decimal(self) -> &'static str {
        match self {
            Self::P128 => "340282366920938463463374607431768211181",
            Self::BinaryBall162Weight46 => "107268495235892251993000716928106195079952",
            Self::Q28Power7 => "100428120115639358865006406292923983811988247869934058679737",
            Self::Ordinary128 => "340282366920938463463374607431768211456",
            Self::Ordinary129 => "680564733841876926926749214863536422912",
        }
    }
    fn size(self) -> Result<ChallengeSetSize, AkitaError> {
        match self {
            Self::P128 => ChallengeSetSize::field_order(u128::MAX - 274, 1),
            Self::Q28Power7 => ChallengeSetSize::field_order(268_433_353, 7),
            Self::BinaryBall162Weight46 => Ok(ChallengeSetSize::from_limbs([
                14_500_168_757_682_393_872,
                4_312_395_481_759_342_715,
                315,
                0,
            ])),
            Self::Ordinary128 => Ok(ChallengeSetSize::power_of_two(128)),
            Self::Ordinary129 => Ok(ChallengeSetSize::power_of_two(129)),
        }
        .map_err(|e| invalid(&format!("invalid selected challenge order: {e}")))
    }
}

/// Exact positive debit numerator/order. Zero-loss metadata is never a physical role.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExactDebit {
    numerator: u64,
    order: ExactOrder,
}
impl ExactDebit {
    pub fn new(numerator: u64, order: ExactOrder) -> Result<Self, AkitaError> {
        if numerator == 0 {
            return Err(invalid("zero selected physical debit"));
        }
        Ok(Self { numerator, order })
    }
    /// One nonzero polynomial identity with this conservative loss degree.
    pub fn polynomial(degree: u64) -> Result<Self, AkitaError> {
        Self::new(degree, ExactOrder::P128)
    }
    /// Independent vector coefficients use n/P, not the scalar one-shot1/P bound.
    pub fn independent_batch(values: u64) -> Result<Self, AkitaError> {
        Self::new(values, ExactOrder::P128)
    }
    /// Powers of one scalar use (n-1)/P; singleton batches have no challenge role.
    pub fn powers_batch(values: u64) -> Result<Self, AkitaError> {
        if values < 2 {
            return Err(invalid(
                "singleton or empty powers batch has no selected role",
            ));
        }
        Self::new(values - 1, ExactOrder::P128)
    }
    /// Components of ONE answer sum before a single gate is priced.
    pub fn compound(parts: &[u64], order: ExactOrder) -> Result<Self, AkitaError> {
        if parts.is_empty() {
            return Err(invalid("missing selected answer components"));
        }
        let mut sum = 0u64;
        for &part in parts {
            if part == 0 {
                return Err(invalid("zero selected answer component"));
            }
            sum = sum
                .checked_add(part)
                .ok_or_else(|| invalid("selected compound debit overflow"))?;
        }
        Self::new(sum, order)
    }
    pub const fn numerator(self) -> u64 {
        self.numerator
    }
    pub const fn order(self) -> ExactOrder {
        self.order
    }
    /// Least g satisfying numerator*2^130 <= exact_order*2^g, using shared integer arithmetic.
    /// Aggregate checkpoint debits may require more than the physical catalog's12 bits.
    pub fn grind_bits(self) -> Result<u8, AkitaError> {
        let bits = grind_bits_for_loss(self.numerator, self.order.size()?, TARGET_BITS)
            .map_err(|e| invalid(&format!("selected gate pricing: {e}")))?;
        u8::try_from(bits).map_err(|_| invalid("selected gate difficulty overflow"))
    }
}

/// A producer's strong checks include the next receiver prefix, before its C-star.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CheckpointOwner {
    ApplicationTail,
    Producer(u8),
    TailAuthenticator(u8),
}
impl Display for CheckpointOwner {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ApplicationTail => f.write_str("application_tail"),
            Self::Producer(cp) => write!(f, "CP{cp}"),
            Self::TailAuthenticator(cp) => write!(f, "CP{cp}_tail_authenticator"),
        }
    }
}

/// Only the two selected root sites extend the unchanged ordinary site vocabulary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SelectedBackendSite {
    Ordinary(GrindingSite),
    BinaryProjectionRows,
    NativeFusedRangeRelationSumcheckRound { round: u32 },
}
impl SelectedBackendSite {
    pub const fn level(self) -> u32 {
        match self {
            Self::Ordinary(site) => site.level(),
            _ => 0,
        }
    }
}
impl Display for SelectedBackendSite {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Ordinary(site) => write!(f, "{site:?}"),
            Self::BinaryProjectionRows => f.write_str("BinaryProjectionRows { level: 0 }"),
            Self::NativeFusedRangeRelationSumcheckRound { round } => write!(
                f,
                "NativeFusedRangeRelationSumcheckRound {{ level: 0, round: {round} }}"
            ),
        }
    }
}

/// Immutable canonical physical role; fields cannot be forged by a consumer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PhysicalRole {
    logical_index: u16,
    site: SelectedBackendSite,
    owner: CheckpointOwner,
    debit: ExactDebit,
    protected_bits: u8,
    components: [u16; 2],
}
const fn role(
    logical_index: u16,
    site: SelectedBackendSite,
    owner: CheckpointOwner,
    numerator: u64,
    order: ExactOrder,
    protected_bits: u8,
    components: [u16; 2],
) -> PhysicalRole {
    PhysicalRole {
        logical_index,
        site,
        owner,
        debit: ExactDebit { numerator, order },
        protected_bits,
        components,
    }
}
impl PhysicalRole {
    pub const fn site(self) -> SelectedBackendSite {
        self.site
    }
    pub const fn owner(self) -> CheckpointOwner {
        self.owner
    }
    pub const fn debit(self) -> ExactDebit {
        self.debit
    }
    pub const fn protected_bits(self) -> u8 {
        self.protected_bits
    }
    pub const fn logical_index(self) -> u16 {
        self.logical_index
    }
    pub fn components(&self) -> &[u16] {
        &self.components[..if self.components[0] == 0 {
            0
        } else if self.components[1] == 0 {
            1
        } else {
            2
        }]
    }
    pub fn id(self) -> String {
        match self.site {
            SelectedBackendSite::Ordinary(GrindingSite::FoldChallengeWork { level }) => {
                format!("fold_{level}")
            }
            SelectedBackendSite::BinaryProjectionRows => "projection_0".into(),
            _ => format!("field_{}", self.logical_index),
        }
    }
}
/// Frozen physical roles in exact execution order. No response-retry or decoded-component role exists.
pub fn physical_roles() -> &'static [PhysicalRole; PHYSICAL_ROLE_COUNT] {
    &rows::ROLES
}

/// Caller-provided pricing declaration, checked against a specific frozen answer.
#[derive(Clone, Copy, Debug)]
pub struct PricingRequest<'a> {
    pub copy: u8,
    pub physical_index: u16,
    pub global_role: u32,
    pub site: SelectedBackendSite,
    pub owner: CheckpointOwner,
    pub debit: ExactDebit,
    pub grind_bits: u8,
    pub components: &'a [u16],
    pub work_nonce: u64,
}
/// A checked pricing/nonce declaration; it does not certify the cryptographic gate.
#[derive(Clone, Copy, Debug)]
pub struct AdmittedPricing {
    copy: u8,
    physical_index: u16,
    grind_bits: u8,
}
impl AdmittedPricing {
    pub const fn copy(self) -> u8 {
        self.copy
    }
    pub const fn physical_index(self) -> u16 {
        self.physical_index
    }
    pub const fn grind_bits(self) -> u8 {
        self.grind_bits
    }
}

/// Selected backend pricing for one explicit copy. Both copies use the same601 roles.
#[derive(Clone, Copy, Debug)]
pub struct SelectedPricingPlan {
    copy: u8,
}
impl SelectedPricingPlan {
    pub fn new(copy: u8) -> Result<Self, AkitaError> {
        if !matches!(copy, 1 | 2) {
            return Err(invalid("selected pricing copy is outside the roster"));
        }
        audit_catalog()?;
        Ok(Self { copy })
    }
    pub const fn copy(self) -> u8 {
        self.copy
    }
    pub fn role(self, physical_index: u16) -> Result<&'static PhysicalRole, AkitaError> {
        physical_roles()
            .get(usize::from(physical_index))
            .ok_or_else(|| invalid("selected physical role out of range"))
    }
    pub fn grind_bits(self, physical_index: u16) -> Result<u8, AkitaError> {
        let row = self.role(physical_index)?;
        Ok(if self.copy == 2 {
            0
        } else {
            row.protected_bits
        })
    }
    pub fn admit(self, request: PricingRequest<'_>) -> Result<AdmittedPricing, AkitaError> {
        let row = self.role(request.physical_index)?;
        let bits = self.grind_bits(request.physical_index)?;
        if request.copy != self.copy
            || request.global_role != BACKEND_ROLE_BASE + u32::from(request.physical_index)
            || request.site != row.site
            || request.owner != row.owner
            || request.debit != row.debit
            || request.grind_bits != bits
            || request.components != row.components()
        {
            return Err(invalid(
                "selected answer pricing, components or checkpoint owner mismatch",
            ));
        }
        if (bits == 0 && request.work_nonce != 0)
            || (bits > 0 && request.work_nonce >= (1u64 << (bits + 16)))
        {
            return Err(invalid("selected work nonce is outside the frozen range"));
        }
        Ok(AdmittedPricing {
            copy: self.copy,
            physical_index: request.physical_index,
            grind_bits: bits,
        })
    }
    pub fn summary(self) -> PricingSummary {
        let mut histogram = [0; 13];
        let mut expected_gate_queries = 0;
        for row in physical_roles() {
            let bits = if self.copy == 2 {
                0
            } else {
                row.protected_bits
            };
            histogram[usize::from(bits)] += 1;
            expected_gate_queries += 1u64 << bits;
        }
        PricingSummary {
            physical_roles: PHYSICAL_ROLE_COUNT as u16,
            mandatory_nonce_bytes: PHYSICAL_ROLE_COUNT as u64 * WORK_NONCE_BYTES,
            expected_gate_queries,
            histogram,
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PricingSummary {
    pub physical_roles: u16,
    pub mandatory_nonce_bytes: u64,
    pub expected_gate_queries: u64,
    pub histogram: [u16; 13],
}
/// Sum exact field debits owned by one producer, including its successor receiver prefix.
/// Its C-star is a separate TailAuthenticator answer, never charged to the next producer.
pub fn checkpoint_field_debit(checkpoint: u8) -> Result<ExactDebit, AkitaError> {
    if checkpoint > 6 {
        return Err(invalid("selected checkpoint outside CP0..CP6"));
    }
    let sum = physical_roles()
        .iter()
        .filter(|row| {
            row.owner == CheckpointOwner::Producer(checkpoint)
                && row.debit.order == ExactOrder::P128
        })
        .try_fold(0u64, |sum, row| {
            sum.checked_add(row.debit.numerator)
                .ok_or_else(|| invalid("checkpoint debit overflow"))
        })?;
    ExactDebit::new(sum, ExactOrder::P128)
}
/// Deterministic trace for catalog cross-checking, not a wire address or digest binding.
pub fn pricing_trace() -> String {
    let mut out = String::new();
    for (index, row) in physical_roles().iter().enumerate() {
        out.push_str(&format!(
            "{index}|{}|{}|{}|{}|{}|{}|{}\n",
            row.id(),
            row.site,
            row.site.level(),
            row.protected_bits,
            row.owner,
            row.debit.numerator,
            row.debit.order.decimal()
        ));
    }
    out
}
fn audit_catalog() -> Result<(), AkitaError> {
    for row in physical_roles() {
        if row.debit.numerator == 0
            || row.protected_bits > SELECTED_MAX_GRIND_BITS
            || row.debit.grind_bits()? != row.protected_bits
        {
            return Err(invalid("invalid frozen selected physical debit"));
        }
        if matches!(
            row.site,
            SelectedBackendSite::Ordinary(
                GrindingSite::FoldResponse { .. }
                    | GrindingSite::FoldChallengeGroup { .. }
                    | GrindingSite::SumcheckRound {
                        protocol: SumcheckProtocol::Stage1 | SumcheckProtocol::Stage2,
                        level: 0,
                        ..
                    }
            )
        ) {
            return Err(invalid(
                "legacy root or metadata site is not a selected physical answer",
            ));
        }
        if !row.components().is_empty() {
            let parts: Vec<u64> = row.components().iter().map(|&x| u64::from(x)).collect();
            if ExactDebit::compound(&parts, row.debit.order)? != row.debit {
                return Err(invalid("selected compound gate was split or repriced"));
            }
        }
    }
    Ok(())
}
fn invalid(reason: &str) -> AkitaError {
    AkitaError::InvalidSetup(reason.into())
}

#[cfg(test)]
#[path = "selected_tests.rs"]
mod tests;
