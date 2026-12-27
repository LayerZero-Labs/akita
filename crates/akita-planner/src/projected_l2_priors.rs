//! Extension seam: projected L2 norm check (#538). The planner's measured
//! projected-L2 priors, and the forms a guided placement
//! ([`ProjectedL2Levels::Guided`]) searches with them.
//!
//! A prior is one shape, a SIS modulus profile, a committed source and a
//! size, planned twice: without a placement, and with the full search
//! ([`ProjectedL2Levels::Full`]) within the first schedule's setup field
//! elements. It records that budget, the projected-L2 levels the bounded
//! full search selected, its schedule, and the policy both searches ran
//! under. `table.rs` holds the priors; the `projected_l2_priors` example
//! generates it and, with `--check`, replans its shapes against it.

use akita_error::AkitaError;
use akita_params::sis::{CommittedSourceClass, CommittedSourceContract};
#[cfg(any(test, feature = "catalog-gen"))]
use akita_params::CommittedGroupParams;
use akita_params::{ProjectedL2Levels, ProjectedResponseDigits, SisModulusProfileId};

use crate::schedule_params::{GuidedForm, ProjectedSplit, ProjectedSplits};
use crate::PlannerPolicy;

mod table;

/// The B and D rings of a guided placement: the rings every prior is
/// measured under. A guided policy at other rings refuses the priors of its
/// field and source ([`prior_policy_signature`]).
pub const GUIDED_OUTER_OPENING_RING_DIMS: &[usize] = &[64, 128, 256];

/// The response digits the generic rule and the neighbour rule add beside a
/// prior's own: the most frequent among the priors they read.
const TOP_RESPONSE_DIGITS: usize = 2;

/// The fold levels of the generic rule: the levels every prior measured so
/// far places its projected-L2 level at.
const GENERIC_FOLD_LEVELS: [usize; 2] = [2, 3];

/// The furthest, in variables, a shape takes its neighbours' forms from;
/// a shape further from every prior of its field and source takes the
/// generic rule's.
const MAX_NEIGHBOUR_DISTANCE: usize = 4;

/// One measured shape.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ProjectedL2Prior {
    pub(crate) field: SisModulusProfileId,
    pub(crate) source: CommittedSourceClass,
    pub(crate) log_commit_bound: u32,
    pub(crate) num_vars: usize,
    /// [`prior_policy_signature`] of the policy the shape was planned under.
    pub(crate) policy_signature: &'static str,
    /// The projected-L2 levels of the bounded full search's schedule.
    pub(crate) levels: &'static [PriorLevel],
    /// The bounded full search.
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "the guided equality test reads the reference")
    )]
    pub(crate) reference: PriorReference,
}

/// One projected-L2 level of a prior's schedule.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PriorLevel {
    pub(crate) fold_level: usize,
    pub(crate) response_digits: ProjectedResponseDigits,
    pub(crate) split: ProjectedSplit,
}

/// A prior's bounded full search: its budget, the setup field elements of
/// the schedule without a placement, and the canonical descriptor digest and
/// selection-objective coordinates of the schedule it selected.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PriorReference {
    pub(crate) setup_field_budget: usize,
    pub(crate) descriptor_digest: &'static str,
    pub(crate) first_direct_setup_capacity: usize,
    pub(crate) setup_field_elements: usize,
    pub(crate) exact_score: u128,
    pub(crate) proof_bytes: usize,
}

/// The rule that gave a guided search its forms.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GuidedRule {
    /// The shape's own prior: its levels, each at its split.
    Measured,
    /// The priors of the shape's field and source nearest below and above
    /// it, within [`MAX_NEIGHBOUR_DISTANCE`] variables: each level at its
    /// fold level and the ones on either side, from every split, in its
    /// response digits and the [`TOP_RESPONSE_DIGITS`] most frequent among
    /// the field and source's priors; then the generic rule's forms.
    Neighbours {
        below: Option<usize>,
        above: Option<usize>,
    },
    /// No prior of the shape's field and source within
    /// [`MAX_NEIGHBOUR_DISTANCE`] variables: fold levels
    /// [`GENERIC_FOLD_LEVELS`], from every split, on the direct route and in
    /// the [`TOP_RESPONSE_DIGITS`] most frequent response digits among all
    /// priors.
    Generic,
}

impl std::fmt::Display for GuidedRule {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Measured => formatter.write_str("measured"),
            Self::Neighbours { below, above } => {
                formatter.write_str("neighbours(")?;
                if let Some(below) = below {
                    write!(formatter, "below={below}")?;
                }
                if let Some(above) = above {
                    let separator = if below.is_some() { "," } else { "" };
                    write!(formatter, "{separator}above={above}")?;
                }
                formatter.write_str(")")
            }
            Self::Generic => formatter.write_str("generic"),
        }
    }
}

/// The signature of the policy a prior of a guided `policy` is measured
/// under: [`akita_schedules::policy_digest`], in hex, of `policy` with the
/// full search at its placement's rings and no setup budget.
///
/// # Errors
///
/// Returns [`AkitaError::InvalidSetup`] for a policy without a placement.
pub(crate) fn prior_policy_signature(policy: &PlannerPolicy) -> Result<String, AkitaError> {
    let placement = policy.projected_l2.ok_or_else(|| {
        AkitaError::InvalidSetup("a projected-L2 prior signature without a placement".into())
    })?;
    let reference = PlannerPolicy {
        projected_l2: Some(akita_params::ProjectedL2Placement {
            levels: ProjectedL2Levels::Full,
            ..placement
        }),
        setup_field_budget: None,
        ..*policy
    };
    Ok(akita_schedules::policy_digest(&reference)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect())
}

/// The response digits of the projected-L2 level `params` plans; `None` on
/// a level without the projected L2 norm check.
#[cfg(any(test, feature = "catalog-gen"))]
fn placed_response_digits(params: &CommittedGroupParams) -> Option<ProjectedResponseDigits> {
    let digits = params.projected_response_digits()?;
    Some(match digits.num_digits {
        1 => ProjectedResponseDigits::Direct,
        fold_digits => ProjectedResponseDigits::DigitNorm {
            fold_digits,
            log_basis: digits.log_basis,
        },
    })
}

/// The forms a guided `policy` searches at a shape of `source` and
/// `num_vars` variables, and the rule that gave them; see [`GuidedRule`].
///
/// # Errors
///
/// Returns [`AkitaError::InvalidSetup`] when a prior of the shape's field
/// and source was planned under another policy
/// ([`prior_policy_signature`]): the priors need regenerating.
pub(crate) fn guided_forms(
    policy: &PlannerPolicy,
    source: CommittedSourceContract,
    num_vars: usize,
) -> Result<(GuidedRule, Vec<GuidedForm>), AkitaError> {
    guided_forms_from(table::PRIORS, policy, source, num_vars)
}

fn guided_forms_from(
    priors: &[ProjectedL2Prior],
    policy: &PlannerPolicy,
    source: CommittedSourceContract,
    num_vars: usize,
) -> Result<(GuidedRule, Vec<GuidedForm>), AkitaError> {
    let shape_priors: Vec<_> = priors
        .iter()
        .filter(|prior| {
            prior.field == policy.sis_modulus_profile
                && prior.source == source.class()
                && prior.log_commit_bound == source.decomposition().log_commit_bound
        })
        .collect();
    if !shape_priors.is_empty() {
        let signature = prior_policy_signature(policy)?;
        if let Some(stale) = shape_priors
            .iter()
            .find(|prior| prior.policy_signature != signature)
        {
            return Err(AkitaError::InvalidSetup(format!(
                "the projected-L2 prior at {} variables was planned under another policy; \
                 regenerate the priors",
                stale.num_vars
            )));
        }
    }
    if let Some(prior) = shape_priors.iter().find(|prior| prior.num_vars == num_vars) {
        let forms = prior
            .levels
            .iter()
            .map(|level| GuidedForm {
                fold_level: level.fold_level,
                response_digits: level.response_digits,
                splits: ProjectedSplits::Only(level.split),
            })
            .collect();
        return Ok((GuidedRule::Measured, forms));
    }
    let near =
        |prior: &&&ProjectedL2Prior| prior.num_vars.abs_diff(num_vars) <= MAX_NEIGHBOUR_DISTANCE;
    let below = shape_priors
        .iter()
        .filter(near)
        .filter(|prior| prior.num_vars < num_vars)
        .max_by_key(|prior| prior.num_vars);
    let above = shape_priors
        .iter()
        .filter(near)
        .filter(|prior| prior.num_vars > num_vars)
        .min_by_key(|prior| prior.num_vars);
    let mut forms = Vec::new();
    let mut offer = |fold_level: usize, response_digits| {
        let form = GuidedForm {
            fold_level,
            response_digits,
            splits: ProjectedSplits::Every,
        };
        if fold_level != 0 && !forms.contains(&form) {
            forms.push(form);
        }
    };
    let shape_top = top_response_digits(shape_priors.iter().copied());
    for prior in [below, above].into_iter().flatten() {
        for level in prior.levels {
            for fold_level in level.fold_level.saturating_sub(1)..=level.fold_level + 1 {
                for response_digits in
                    std::iter::once(level.response_digits).chain(shape_top.iter().copied())
                {
                    offer(fold_level, response_digits);
                }
            }
        }
    }
    let top = top_response_digits(priors.iter());
    for fold_level in GENERIC_FOLD_LEVELS {
        for response_digits in
            std::iter::once(ProjectedResponseDigits::Direct).chain(top.iter().copied())
        {
            offer(fold_level, response_digits);
        }
    }
    let rule = if below.is_none() && above.is_none() {
        GuidedRule::Generic
    } else {
        GuidedRule::Neighbours {
            below: below.map(|prior| prior.num_vars),
            above: above.map(|prior| prior.num_vars),
        }
    };
    Ok((rule, forms))
}

/// The [`TOP_RESPONSE_DIGITS`] most frequent response digits among the
/// levels of `priors`, the direct route first among equals, then fewer and
/// narrower digits.
fn top_response_digits<'a>(
    priors: impl Iterator<Item = &'a ProjectedL2Prior>,
) -> Vec<ProjectedResponseDigits> {
    let order = |digits: &ProjectedResponseDigits| match *digits {
        ProjectedResponseDigits::Direct => (0, 0),
        ProjectedResponseDigits::DigitNorm {
            fold_digits,
            log_basis,
        } => (fold_digits, log_basis),
    };
    let mut counts: Vec<(ProjectedResponseDigits, usize)> = Vec::new();
    for level in priors.flat_map(|prior| prior.levels) {
        match counts
            .iter_mut()
            .find(|(digits, _)| *digits == level.response_digits)
        {
            Some((_, count)) => *count += 1,
            None => counts.push((level.response_digits, 1)),
        }
    }
    counts.sort_by_key(|(digits, count)| (std::cmp::Reverse(*count), order(digits)));
    counts
        .into_iter()
        .take(TOP_RESPONSE_DIGITS)
        .map(|(digits, _)| digits)
        .collect()
}

/// The projected-L2 levels of `schedule`.
#[cfg(any(test, feature = "catalog-gen"))]
fn prior_levels(schedule: &akita_params::FoldSchedule) -> Vec<PriorLevel> {
    std::iter::once(&schedule.root)
        .chain(&schedule.recursive_folds)
        .enumerate()
        .filter_map(|(fold_level, fold)| {
            Some(PriorLevel {
                fold_level,
                response_digits: placed_response_digits(&fold.params)?,
                split: ProjectedSplit::of(&fold.params),
            })
        })
        .collect()
}

/// The `table.rs` entry of the shape of `source` and `num_vars` variables
/// that the bounded full search `policy` planned as `planned`, selected at
/// `objective`.
///
/// # Errors
///
/// Returns [`AkitaError::InvalidSetup`] when `policy` is not the full search
/// within a setup budget.
#[cfg(feature = "catalog-gen")]
pub fn render_projected_l2_prior(
    policy: &PlannerPolicy,
    source: CommittedSourceContract,
    num_vars: usize,
    planned: &akita_params::PlannedFoldSchedule,
    objective: &crate::SelectedObjective,
) -> Result<String, AkitaError> {
    let (Some(setup_field_budget), Some(ProjectedL2Levels::Full)) = (
        policy.setup_field_budget,
        policy.projected_l2.map(|placement| placement.levels),
    ) else {
        return Err(AkitaError::InvalidSetup(
            "a projected-L2 prior is planned by the full search within a setup budget".into(),
        ));
    };
    let levels: String = prior_levels(&planned.schedule)
        .iter()
        .map(|level| {
            let ProjectedSplit {
                log_basis_open,
                dimensions,
                positions_per_block,
                relation_mode,
            } = level.split;
            format!(
                "\n            super::PriorLevel {{\n                fold_level: {},\n                \
                 response_digits: akita_params::ProjectedResponseDigits::{:?},\n                \
                 split: crate::schedule_params::ProjectedSplit {{\n                    \
                 log_basis_open: {log_basis_open},\n                    \
                 dimensions: akita_params::{dimensions:?},\n                    \
                 positions_per_block: {positions_per_block},\n                    \
                 relation_mode: akita_params::RingRelationMode::{relation_mode:?},\n                \
                 }},\n            }},",
                level.fold_level, level.response_digits,
            )
        })
        .collect();
    let levels = if levels.is_empty() {
        levels
    } else {
        levels + "\n        "
    };
    let digest: String =
        akita_params::digest_descriptor_bytes(&planned.schedule.canonical_descriptor_bytes())
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect();
    Ok(format!(
        "    // {num_vars} variables\n    ProjectedL2Prior {{\n        \
         field: akita_params::SisModulusProfileId::{:?},\n        \
         source: akita_params::sis::CommittedSourceClass::{:?},\n        \
         log_commit_bound: {},\n        num_vars: {num_vars},\n        \
         policy_signature: \"{}\",\n        levels: &[{levels}],\n        \
         reference: super::PriorReference {{\n            \
         setup_field_budget: {setup_field_budget},\n            descriptor_digest: \"{digest}\",\n            \
         first_direct_setup_capacity: {},\n            setup_field_elements: {},\n            \
         exact_score: {},\n            proof_bytes: {},\n        }},\n    }},\n",
        policy.sis_modulus_profile,
        source.class(),
        source.decomposition().log_commit_bound,
        prior_policy_signature(policy)?,
        objective.first_direct_setup_capacity,
        objective.setup_field_elements,
        objective.exact_score,
        objective.proof_bytes,
    ))
}

/// The rule a guided `policy` takes at a shape of `source` and `num_vars`
/// variables, as the planner's diagnostics print it.
///
/// # Errors
///
/// The refusals of the guided search's priors.
#[cfg(feature = "catalog-gen")]
pub fn projected_l2_guidance(
    policy: &PlannerPolicy,
    source: CommittedSourceContract,
    num_vars: usize,
) -> Result<String, AkitaError> {
    Ok(guided_forms(policy, source, num_vars)?.0.to_string())
}

/// `table.rs` holding `entries`, each one [`render_projected_l2_prior`]
/// rendered, in table order.
#[cfg(feature = "catalog-gen")]
#[must_use]
pub fn render_projected_l2_priors(entries: &[String]) -> String {
    format!(
        "//! Generated by the `projected_l2_priors` example; do not edit.\n\n\
         use super::ProjectedL2Prior;\n\n#[rustfmt::skip]\n\
         pub(super) const PRIORS: &[ProjectedL2Prior] = &[\n{}];\n",
        entries.concat()
    )
}

#[cfg(test)]
#[path = "test/projected_l2_priors.rs"]
mod tests;
