//! Residual commitment geometry at a zero-knowledge schedule's cut.

use super::{AdmittedZkSchedule, WhiteoutConfig};
use crate::{
    FoldParams, GroupCommitPhaseParams, RelationQuotientPlan, RelationWitnessGeometry,
    WitnessLayout,
};
use akita_error::AkitaError;
use core::ops::Range;

/// The residual commitment at a zero-knowledge schedule's cut, as public data:
/// the single source of the Σ-protocol's residual segments, their alphabets,
/// and the opening rows.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResidualGeometry {
    /// Validated Whiteout configuration bound by the admitted schedule.
    pub config: WhiteoutConfig,
    /// The last masked level (`config.cut_level()`).
    pub cut_level: u32,
    /// Base-two logarithm of `w_k`'s balanced alphabet: the cut level's open
    /// basis, which its range check proves.
    pub witness_log_basis: u32,
    /// The residual commitment to `w_k`: the cut successor's own group. Its
    /// inner digits `t̂_a` are `profile.outer.digits`.
    pub profile: GroupCommitPhaseParams,
    /// Base-two logarithm of `r_a`'s alphabet: the cut successor's open basis
    /// ([`RESIDUAL_RANDOMNESS_LOG_BASIS`](super::RESIDUAL_RANDOMNESS_LOG_BASIS)
    /// after admission).
    pub randomness_log_basis: u32,
    /// Coefficient ranges of `w_k` that hold only public data, ascending and
    /// disjoint: the response and inner digits of the cut level's setup
    /// prefix, a function of the setup and public challenges. Empty when the
    /// cut level consumes no setup prefix.
    pub public_spans: Vec<Range<usize>>,
}

impl ResidualGeometry {
    /// Derive the residual geometry of an admitted schedule over a
    /// `field_bits`-bit base field.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidSetup`] if the cut has no successor level,
    /// and any witness-layout errors of the cut level.
    pub fn new(admitted: AdmittedZkSchedule<'_>, field_bits: u32) -> Result<Self, AkitaError> {
        let schedule = admitted.schedule();
        let zk = admitted.zk();
        let cut = zk.cut_level() as usize;
        let successor = schedule.recursive_folds.get(cut).ok_or_else(|| {
            AkitaError::InvalidSetup("the zero-knowledge cut has no successor level".into())
        })?;
        let (cut_params, public_spans) = match cut.checked_sub(1) {
            // The root consumes no setup prefix.
            None => (&schedule.root.params, Vec::new()),
            Some(index) => {
                let fold = schedule.recursive_folds.get(index).ok_or_else(|| {
                    AkitaError::InvalidSetup("the cut level is not scheduled".into())
                })?;
                (&fold.params, setup_prefix_spans(fold, field_bits)?)
            }
        };
        let own = successor.params.own_group();
        Ok(Self {
            config: zk.config(),
            cut_level: zk.cut_level(),
            witness_log_basis: cut_params.open().digits.log_basis,
            profile: own.profile,
            randomness_log_basis: own.opening.log_basis_open,
            public_spans,
        })
    }

    /// Coefficients of `u_a`, the residual commitment's outer image.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidSetup`] if the image size overflows.
    pub fn commitment_len(&self) -> Result<usize, AkitaError> {
        self.profile
            .outer
            .matrix
            .raw_output_dimension()
            .ok_or_else(|| AkitaError::InvalidSetup("the residual commitment overflows".into()))
    }
}

/// The witness ranges of `fold`'s output that its setup prefix fills: the
/// prefix group's response and inner digits.
fn setup_prefix_spans(fold: &FoldParams, field_bits: u32) -> Result<Vec<Range<usize>>, AkitaError> {
    let params = &fold.params;
    let Some(prefix) = params.setup_prefix() else {
        return Ok(Vec::new());
    };
    let layout = crate::suffix_opening_layout(fold.input_witness_len, prefix.setup_natural_len)?;
    // Extension degree 1: a zero-knowledge schedule's claims are in the base
    // field (`ZkOpeningSchedule::admit` rejects any other degree).
    let geometry = RelationWitnessGeometry::for_level(params, &layout, 1)?;
    let witness = WitnessLayout::new(
        params,
        &layout,
        &geometry,
        params.witness_chunk.num_chunks,
        RelationQuotientPlan::for_field_bits(params, field_bits)?,
    )?;
    // The setup prefix is the fold's group 0 (`suffix_opening_layout`).
    let mut spans = witness
        .units()
        .iter()
        .filter(|unit| unit.group_index() == 0)
        .flat_map(|unit| [unit.z_range(), unit.t_range()])
        .filter(|range| !range.is_empty())
        .collect::<Vec<_>>();
    spans.sort_by_key(|range| range.start);
    Ok(spans)
}
