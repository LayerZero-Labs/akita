//! Extension seam: projected L2 norm check (#538). The projected-L2 forms of
//! the levels a policy's placement offers ([`akita_params::ProjectedL2Placement`]).

use super::*;
use akita_challenges::FoldChallengeDistribution;
use akita_params::sis::{
    collision_bound, sis_l2_table_key_for_collision_sq, CommittedSourceContract, SisL2TableKey,
};
use akita_params::{
    grouped_witness_body_coefficients, projected_acceptance_cap, shifted_field_segment_digits,
    AttemptMargin, ChallengeFilter, CheckedFoldLevel, FoldPredecessor, GadgetDigits, HonestSource,
    OuterCommitMatrixParams, PhysicalL2NormProofShape, ProjectedCells, ProjectedL2Params,
    ProjectedResponseDigits, ScheduleSisBound, WitnessCoeffBound,
};
use akita_schedules::planner_support::l2_inner_matrix;

/// `a_j` of the one part: the lowest pinned projection tier. Its `2^-40`
/// abort per attempt is part of the level's pool-exhaustion limit.
const HONEST_ABORT_BITS: u32 = 40;

/// The draws a projected-L2 level opening by `opening` at `d_a` may make at
/// its draw dimension (`d_a`, or the packing subring's `s`): the production
/// family unfiltered and certified, and on an evaluation-trace level also the
/// certified selective-L2 shell. A packing opening fixes the production
/// family at `s` (`SubringCoefficientPackingGeometry::fold_challenge_config`).
/// A certified draw needs a certificate row for its family at the draw
/// dimension (`ChallengeFilter::check_config`), which the production family
/// has at 128 and the `(31, 11)` shell at 64. The planner keeps
/// the cheapest, here and at a terminal reading a projected-L2 witness,
/// which draws as an evaluation-trace level does.
pub(crate) fn projected_draws(
    opening: PlannerOpeningCandidate,
    d_a: usize,
) -> Vec<(FoldChallengeDistribution, ChallengeFilter)> {
    let production =
        FoldChallengeDistribution::production_for_ring_dim(opening.challenge_dimension(d_a));
    let shell = akita_challenges::selective_l2_challenge_config(d_a)
        .map(FoldChallengeDistribution::SignedSparse)
        .filter(|shell| !opening.is_coefficient_packing() && Some(shell) != production.as_ref());
    production
        .map(|config| (config, ChallengeFilter::Unfiltered))
        .into_iter()
        .chain(
            [production, shell]
                .into_iter()
                .flatten()
                .map(|config| (config, ChallengeFilter::Certified)),
        )
        .collect()
}

/// The Euclidean key that prices a B or D matrix at `ring_dimension` whose
/// inputs the square-sum check holds to `cap`: the collision `4·cap`
/// rounded up to the policy's Euclidean table.
fn radius_key(policy: &PlannerPolicy, ring_dimension: usize, cap: u128) -> Option<SisL2TableKey> {
    let ScheduleSisBound::L2Squared(collision) =
        collision_bound(akita_params::SegmentBound::L2Squared { cap })?
    else {
        return None;
    };
    sis_l2_table_key_for_collision_sq(
        policy.sis_security_policy,
        policy.sis_l2_table_digest,
        policy.sis_modulus_profile,
        u32::try_from(ring_dimension).ok()?,
        collision,
    )
}

/// The shape of a direct response over `width` source ring elements at
/// `d_a`.
fn direct_response_shape(d_a: usize, width: usize) -> Result<PhysicalL2NormProofShape, AkitaError> {
    let physical_response_len = checked::product([width, d_a])
        .ok_or_else(|| AkitaError::InvalidSetup("response width overflow".into()))?;
    Ok(PhysicalL2NormProofShape::Direct {
        physical_response_len,
    })
}

/// Whether a projected-L2 form takes the shifts and flip bit its level
/// admits ([`ProjectedLevel::shift`]), each shifted field segment at the
/// depth it stores ([`ProjectedLevel::field_depths`]). The planner offers
/// each form both ways: a shift lowers its segment's envelope, and its
/// message, and a carry plane's digits, cost bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FormShifts {
    Unshifted,
    Admitted,
}

/// The digit counts a level's opening digits `ê` and inner-image digits
/// `t̂` store, both at the opening radix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FieldDepths {
    opening: usize,
    inner_image: usize,
}

/// One draw and A matrix of a level's projected-L2 forms
/// ([`ProjectedLevel::inner_routes`]).
struct InnerRoute {
    config: FoldChallengeDistribution,
    filter: ChallengeFilter,
    inner: InnerCommitMatrixParams,
}

/// One projected-L2 level under construction: its fold level, its response
/// digits and the witness bound it reads. Its opening batch is `opening_layout_for_final_group` of
/// its own group, as the suffix search prices its edges
/// (`suffix_dp::search`), so the level checks read one layout at generation
/// and at each edge.
struct ProjectedLevel<'a> {
    policy: &'a PlannerPolicy,
    fold_level: usize,
    response_digits: ProjectedResponseDigits,
    /// The witness the level reads: the root's source, balanced digits of
    /// its source basis, or a projected-L2 witness at its closed bound.
    predecessor: FoldPredecessor,
    /// That witness's honest energy, which sizes the level's acceptance cap.
    source: HonestSource,
}

impl ProjectedLevel<'_> {
    /// Give `params` the stored form of a projected-L2 level of `config`
    /// drawn under `filter`, at the acceptance cap of its honest sources,
    /// with `shifts`. `None` when `filter` cannot draw `config`, the cap or
    /// an envelope overflows, or `shifts` asks for the shifts of a level
    /// that admits none.
    fn attach_stored_form(
        &self,
        params: &mut CommittedGroupParams,
        config: FoldChallengeDistribution,
        filter: ChallengeFilter,
        shifts: FormShifts,
    ) -> Result<Option<()>, AkitaError> {
        params.own_group_mut().opening.fold_challenge_config = config;
        if !filter.admits_config(params.own_group()) {
            return Ok(None);
        }
        let Some(energy) = params.honest_source_energy(self.source)? else {
            return Ok(None);
        };
        let Some(acceptance_cap) = projected_acceptance_cap(config.challenge_l2_sq_max(), energy)
        else {
            return Ok(None);
        };
        let opening_layout = params.opening_layout_for_final_group(params.group())?;
        // `None` on envelopes past `u128`, which a root's wide inner digits
        // reach, or a response that does not split into its planes.
        let Some(mut stored) = ProjectedL2Params::whole_segments(
            params,
            &opening_layout,
            self.policy.claim_ext_degree,
            acceptance_cap,
            self.response_digits
                .log_basis(params.open().digits.log_basis),
            filter,
            HONEST_ABORT_BITS,
        )?
        else {
            return Ok(None);
        };
        // A root stores its source's coefficient bound where the contract's is
        // below the inner digit bound, which every cell bound downstream reads.
        if let HonestSource::Root(contract) = self.source {
            stored.root_source_coeff_abs = params.stored_root_source_coeff_abs(contract)?;
        }
        params.projected_l2 = Some(stored);
        if shifts == FormShifts::Admitted && !self.shift(params)? {
            return Ok(None);
        }
        Ok(Some(()))
    }

    /// Whether the level may shift its field segment `cells`: the opening
    /// digits `ê` after the root, and the inner-image digits `t̂` after a
    /// projected-L2 level, which sends their shift
    /// (`specs/projected-l2-norm-check.md`, Protocol: shifts and flip bits).
    fn admits_field_shift(&self, cells: ProjectedCells) -> bool {
        let shifts_after_root = self.fold_level > 0;
        match cells {
            ProjectedCells::Opening => shifts_after_root,
            ProjectedCells::InnerImage => {
                shifts_after_root && matches!(self.source, HonestSource::ProjectedL2 { .. })
            }
            _ => false,
        }
    }

    /// The digits `ê` and `t̂` store under `shifts`, over `canonical`
    /// digits of the opening radix: a segment the level may shift stores
    /// [`shifted_field_segment_digits`] in a shifted form, a carry plane past
    /// the canonical depth where a top-carry shift leaves the balanced range;
    /// every other segment, and every segment of an unshifted form, the
    /// canonical depth.
    fn field_depths(&self, shifts: FormShifts, canonical: GadgetDigits) -> FieldDepths {
        let modulus = self.policy.sis_modulus_profile.modulus();
        let depth = |cells| match shifts {
            FormShifts::Admitted if self.admits_field_shift(cells) => {
                shifted_field_segment_digits(canonical, modulus)
                    .map_or(canonical.num_digits, |digits| digits.num_digits)
            }
            _ => canonical.num_digits,
        };
        FieldDepths {
            opening: depth(ProjectedCells::Opening),
            inner_image: depth(ProjectedCells::InnerImage),
        }
    }

    /// Give the stored form of `params` every shift, and the flip bit, that
    /// the level checks ([`CheckedFoldLevel::new`]) and the prover's
    /// admission accept (`specs/projected-l2-norm-check.md`, Protocol: shifts
    /// and flip bits): the response on the digit-norm route, at the root
    /// too, when its square sets are whole planes; and each field segment the
    /// level may shift
    /// ([`Self::admits_field_shift`]) at its shifted depth
    /// ([`Self::field_depths`]). The flip bit needs a compressed payload.
    /// Returns whether `params` is a shifted form: it shifts something, and
    /// every segment stored past its canonical depth takes its shift.
    fn shift(&self, params: &mut CommittedGroupParams) -> Result<bool, AkitaError> {
        let response_digits = params.projected_response_digits();
        let modulus = params.inner().matrix.sis_modulus_profile().modulus();
        let canonical = |digits: GadgetDigits| {
            GadgetDigits::new(
                digits.log_basis,
                num_digits_open(DecompositionParams {
                    log_basis: digits.log_basis,
                    ..self.policy.decomposition
                }),
            )
        };
        let field_segments = [
            (ProjectedCells::Opening, params.open().digits),
            (ProjectedCells::InnerImage, params.outer().digits),
        ];
        let compressed = params.payload_mode.is_compressed();
        let Some(stored) = params.projected_l2.as_mut() else {
            return Err(AkitaError::Internal(
                "a projected-L2 candidate without its stored form".into(),
            ));
        };
        if let (ProjectedResponseDigits::DigitNorm { .. }, Some(digits)) =
            (self.response_digits, response_digits)
        {
            stored.shift_response(digits)?;
        }
        for (cells, digits) in field_segments {
            if !self.admits_field_shift(cells) {
                continue;
            }
            let canonical = canonical(digits);
            let carries_a_plane = digits != canonical;
            if shifted_field_segment_digits(canonical, modulus) != Some(digits) {
                if carries_a_plane {
                    return Err(AkitaError::Internal(
                        "a projected-L2 form stores a field segment past its depth".into(),
                    ));
                }
                continue;
            }
            if !stored.shift_field_segment(cells, digits, modulus)? && carries_a_plane {
                return Ok(false);
            }
        }
        stored.shifts.compression_flip = compressed;
        Ok(!stored.shifts.is_none())
    }

    /// The least Euclidean A over `width` source ring elements at `d_a`:
    /// the A of a probe, whose `cap_Z2` and `Γ` read neither A's key nor its
    /// rank, only that A's route is Euclidean, as the form's will be. `None`
    /// when no Euclidean rank serves the width.
    fn probe_inner_matrix(
        &self,
        d_a: usize,
        width: usize,
    ) -> Result<Option<InnerCommitMatrixParams>, AkitaError> {
        l2_inner_matrix(
            self.policy,
            d_a,
            width,
            1,
            1,
            direct_response_shape(d_a, width)?,
        )
    }

    /// The draws and A matrices of the projected-L2 forms of `probe`, which
    /// opens by `opening`, carries the level's response digits and stores
    /// the field depths of `shifts`: under every draw [`projected_draws`]
    /// offers, with `shifts`, A on the Euclidean key of `cap_Z2` at the drawn
    /// family's `Γ`. The probe's own A gives only its input width.
    fn inner_routes(
        &self,
        probe: &CommittedGroupParams,
        opening: PlannerOpeningCandidate,
        shifts: FormShifts,
    ) -> Result<Vec<InnerRoute>, AkitaError> {
        let d_a = probe.d_a();
        let inner_width = probe.inner().matrix.input_width();
        let response_shape = direct_response_shape(d_a, inner_width)?;
        // A packed group draws a certified filter only on an L2 A route
        // (`GroupOpenPhaseParams::fold_challenge_family`).
        let Some(probe_inner) = self.probe_inner_matrix(d_a, inner_width)? else {
            return Ok(Vec::new());
        };
        let mut routes = Vec::new();
        for (config, filter) in projected_draws(opening, d_a) {
            // `cap_Z2` and `Γ` read only the response and the draw,
            // which no slice count or relation transition changes.
            let mut probe = probe.clone();
            probe.own_group_mut().profile.inner.matrix = probe_inner;
            if self
                .attach_stored_form(&mut probe, config, filter, shifts)?
                .is_none()
            {
                continue;
            }
            let Some(cap_z2) = probe.projected_response_cap()? else {
                continue;
            };
            let gamma = probe
                .own_group()
                .fold_challenge_family(probe.fold_challenge_rule())?
                .collision_operator_bound();
            if let Some(inner) =
                l2_inner_matrix(self.policy, d_a, inner_width, gamma, cap_z2, response_shape)?
            {
                routes.push(InnerRoute {
                    config,
                    filter,
                    inner,
                });
            }
        }
        Ok(routes)
    }

    /// Re-key B and D on the Euclidean keys their square-sum caps price, at
    /// their least secure ranks over the inputs A's rank gives them, and
    /// admit the level against its compression ladder. `None` when no key or
    /// rank serves, or the ladder refuses the re-keyed images.
    fn rekey(
        &self,
        mut params: CommittedGroupParams,
    ) -> Result<Option<CommittedGroupParams>, AkitaError> {
        let Some(stored) = params.projected_l2.as_ref() else {
            return Err(AkitaError::Internal(
                "a projected-L2 candidate without its stored form".into(),
            ));
        };
        let bound = |cells| match stored.segment_bound(cells) {
            Some(akita_params::SegmentBound::L2Squared { cap }) => Some(cap),
            _ => None,
        };
        let (Some(outer_cap), Some(open_cap)) = (
            bound(ProjectedCells::InnerImage),
            bound(ProjectedCells::Opening),
        ) else {
            return Ok(None);
        };
        let outer_width = params
            .own_group()
            .profile
            .derive_slice_geometry()?
            .physical_input_width();
        let Some(outer_key) = radius_key(
            self.policy,
            params.outer().matrix.ring_dimension(),
            outer_cap,
        ) else {
            return Ok(None);
        };
        let Ok(outer) = OuterCommitMatrixParams::try_new_l2_with_min_rank(outer_key, outer_width)
        else {
            return Ok(None);
        };
        let Some(open_key) = radius_key(self.policy, params.open_matrix.ring_dimension(), open_cap)
        else {
            return Ok(None);
        };
        let Ok(open) = OpenCommitMatrixParams::try_new_l2_with_min_rank(
            open_key,
            params.open_matrix.input_width(),
        ) else {
            return Ok(None);
        };
        params.own_group_mut().profile.outer.matrix = outer;
        params.open_matrix = open;
        // The re-keyed ranks size the B and D images a compressed payload
        // compresses.
        if !params.compression_sources_supported()? {
            return Ok(None);
        }
        Ok(Some(params))
    }

    /// Admit a re-keyed level ([`Self::rekey`]) against the level checks that
    /// do not read its successor, the prover's capacity and the
    /// pool-exhaustion limit ([`reaches_terminal`]), which leave `params` as
    /// they are. Returns the level with its check and the pool-exhaustion
    /// horizon of its per-attempt loss; `None` when the level fails one.
    fn check(
        &self,
        params: CommittedGroupParams,
    ) -> Result<Option<(CommittedGroupParams, CheckedFoldLevel, usize)>, AkitaError> {
        // The checks on the round count `ν` run at each successor
        // (`suffix_dp::edge_payload_bytes`).
        let level_checks = |params: &CommittedGroupParams| match CheckedFoldLevel::new(
            params,
            &params.opening_layout_for_final_group(params.group())?,
            self.policy.claim_ext_degree,
            self.predecessor,
        ) {
            Ok(checked_level) => Ok(Some(checked_level)),
            Err(AkitaError::InvalidSetup(_) | AkitaError::UnsupportedSchedule(_)) => Ok(None),
            Err(error) => Err(error),
        };
        // The prover's capacity and the pool-exhaustion limit refuse most of
        // the levels refused here, and cost far less than the level checks,
        // so they run first. Where one of them errors, the level checks run
        // first as they would have: a level they refuse is refused, and
        // their error comes before it.
        let capacity_and_horizon = || -> Result<Option<usize>, AkitaError> {
            if !prover_admits_fold_reading(
                self.fold_level,
                &params,
                self.predecessor,
                self.policy.claim_ext_degree,
            )? {
                return Ok(None);
            }
            Ok(params
                .projected_attempt_loss()?
                .map(AttemptMargin::horizon)
                .filter(|&horizon| reaches_terminal(horizon, self.fold_level)))
        };
        let horizon = match capacity_and_horizon() {
            Ok(Some(horizon)) => horizon,
            Ok(None) => return Ok(None),
            Err(error) => {
                return match level_checks(&params)? {
                    Some(_) => Err(error),
                    None => Ok(None),
                }
            }
        };
        Ok(level_checks(&params)?.map(|checked_level| (params, checked_level, horizon)))
    }
}

/// Whether a projected-L2 level at `fold_level`, whose per-attempt loss has
/// the pool-exhaustion horizon `horizon` ([`AttemptMargin::horizon`]),
/// leaves room for the terminal: the terminal reads the level's witness at
/// the earliest, so its schedule has at least `fold_level + 2` fold levels.
pub(super) const fn reaches_terminal(horizon: usize, fold_level: usize) -> bool {
    horizon >= fold_level.saturating_add(2)
}

/// Extension seam: projected L2 norm check (#538). A projected-L2 form with
/// the pool-exhaustion horizon of its per-attempt loss, which
/// [`reaches_terminal`] reads at each fold level the form may serve.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ProjectedForm {
    pub(crate) form: FoldCandidate,
    pub(crate) horizon: usize,
}

impl RecursiveCandidateContext<'_, '_> {
    /// The projected-L2 forms of `geometry`'s candidates in
    /// `relation_domain`, with the response in `level`'s digits, under every
    /// draw and A matrix [`ProjectedLevel::inner_routes`] offers, whose next
    /// witness the successor policy admits.
    fn projected_l2_candidates(
        &self,
        level: &ProjectedLevel<'_>,
        geometry: &RecursiveSplitGeometry,
        relation_domain: RelationSearchDomain,
    ) -> Result<Vec<ProjectedForm>, AkitaError> {
        // A compressed level's B and D images feed the compression ladder,
        // which some moduli refuse at a narrow ring (Fp64 at 32). The stored
        // form's relation layout reads the ladder, so such a level has no
        // form.
        if self.request.payload_mode.is_compressed() {
            let dimensions = self.request.dimensions;
            for ring in [dimensions.d_b(), dimensions.d_d()] {
                if akita_params::CompressionChainPlan::try_for_image(
                    self.request.policy.sis_modulus_profile,
                    1,
                    ring,
                )?
                .is_none()
                {
                    return Ok(Vec::new());
                }
            }
        }
        let fold_digits = level.response_digits.fold_digits();
        let Some(probe_inner) =
            level.probe_inner_matrix(self.request.dimensions.d_a(), geometry.width_s)?
        else {
            return Ok(Vec::new());
        };
        let canonical = GadgetDigits::new(self.request.log_basis_open, geometry.num_digits_open);
        let mut projected = Vec::new();
        for shifts in [FormShifts::Unshifted, FormShifts::Admitted] {
            let Some(geometry) =
                self.geometry_at_field_depths(geometry, level.field_depths(shifts, canonical))
            else {
                continue;
            };
            let probe_core = geometry.clone().into_core(fold_digits, probe_inner);
            let Some(probe) = self
                .candidates_from_core(&probe_core, relation_domain)?
                .into_iter()
                .next()
            else {
                continue;
            };
            // The probe's A takes the least Euclidean rank over its width,
            // and each draw's A a rank no less: a Euclidean key's widths
            // narrow as its collision bucket grows
            // (`akita_params::sis::l2_table`'s
            // `every_rank_narrows_as_the_collision_bucket_grows` enforces
            // it), and a draw prices A at a `Γ` and a cap no smaller. A
            // witness body reads the split, digits, A's rank, opening and
            // rings, which every slice count and relation mode of the core
            // shares, so each form's body is no shorter than the probe's.
            // Where the probe's fails the successor policy, every form's
            // does, and the draws are not derived; so neither are their
            // errors, which only a form the policy refuses would raise.
            if !self.admits_witness_body(&probe)? {
                continue;
            }
            for route in level.inner_routes(&probe, self.request.opening, shifts)? {
                let core = geometry.clone().into_core(fold_digits, route.inner);
                for mut params in self.candidates_from_core(&core, relation_domain)? {
                    if !self.admits_witness_body(&params)? {
                        continue;
                    }
                    if level
                        .attach_stored_form(&mut params, route.config, route.filter, shifts)?
                        .is_none()
                    {
                        continue;
                    }
                    let Some(params) = level.rekey(params)? else {
                        continue;
                    };
                    let Some(next_witness_len) = self.admitted_next_witness_len(&params)? else {
                        continue;
                    };
                    if let Some((params, checked_level, horizon)) = level.check(params)? {
                        projected.push(ProjectedForm {
                            form: FoldCandidate {
                                params,
                                next_witness_len,
                                checked_level: Some(Arc::new(checked_level)),
                            },
                            horizon,
                        });
                    }
                }
            }
        }
        Ok(projected)
    }

    /// The next witness length of a re-keyed form of `params`
    /// ([`planned_next_witness_len`]), when the successor policy admits it.
    fn admitted_next_witness_len(
        &self,
        params: &CommittedGroupParams,
    ) -> Result<Option<usize>, AkitaError> {
        let policy = self.request.policy;
        Ok(planned_next_witness_len(
            policy.decomposition.field_bits(),
            policy.claim_ext_degree,
            params,
            1,
            self.search.num_chunks,
        )?
        .filter(|&next| {
            self.successor_policy
                .admits(self.search.current_witness_len, next)
        }))
    }

    /// Whether a form of `params` can pass the successor policy: its next
    /// witness carries the `[Z | E | T]` body of `params`
    /// ([`grouped_witness_body_coefficients`], which reads its split, digits,
    /// A rank, opening and ring dimensions), and its stored form, draw, B and
    /// D, which [`ProjectedLevel::attach_stored_form`] and
    /// [`ProjectedLevel::rekey`] give it, leave that body as it is.
    fn admits_witness_body(&self, params: &CommittedGroupParams) -> Result<bool, AkitaError> {
        let body = grouped_witness_body_coefficients(
            params.own_group(),
            params.source_encoding,
            params.role_dims(),
            self.request.policy.claim_ext_degree,
            1,
            self.search.num_chunks,
        )?;
        Ok(self
            .successor_policy
            .admits(self.search.current_witness_len, body))
    }

    /// `geometry` with its field segments at `depths`, D over the opening
    /// digits it then stores; `None` where no D fits them.
    fn geometry_at_field_depths(
        &self,
        geometry: &RecursiveSplitGeometry,
        depths: FieldDepths,
    ) -> Option<RecursiveSplitGeometry> {
        let mut geometry = geometry.clone();
        if depths.opening != geometry.num_digits_open {
            geometry.open_commit_matrix =
                self.open_commit_matrix(geometry.num_live_blocks, depths.opening)?;
        }
        geometry.num_digits_open = depths.opening;
        geometry.num_digits_outer = depths.inner_image;
        Some(geometry)
    }
}

/// Extension seam: projected L2 norm check (#538). The projected-L2 forms of
/// the root `seed`, an L∞ root of one group and one witness chunk opened by
/// `opening` over a source of `source_contract`, in each response digits
/// `offer` names at the root, under every draw, A matrix and shift choice
/// [`ProjectedLevel::inner_routes`] offers, and B over A's rank.
pub(crate) fn projected_root_forms(
    policy: &PlannerPolicy,
    offer: ProjectedL2Offer,
    opening: PlannerOpeningCandidate,
    seed: &CommittedGroupParams,
    source_contract: CommittedSourceContract,
) -> Result<Vec<(CommittedGroupParams, CheckedFoldLevel)>, AkitaError> {
    let log_basis_open = seed.open().digits.log_basis;
    let in_opening_range = policy.projected_l2.is_some_and(|placement| {
        let (min, max) = placement.opening_basis_range;
        (min..=max).contains(&log_basis_open)
    });
    if !in_opening_range
        || !seed.precommitted_groups().is_empty()
        || seed.setup_prefix().is_some()
        || seed.witness_chunk.num_chunks != 1
    {
        return Ok(Vec::new());
    }
    let mut forms = Vec::new();
    for response_digits in offer.response_digits_at(0) {
        let level = ProjectedLevel {
            policy,
            fold_level: 0,
            response_digits,
            predecessor: FoldPredecessor::Root,
            source: HonestSource::Root(source_contract),
        };
        let mut probe = seed.clone();
        probe.own_group_mut().opening.num_digits_fold = response_digits.fold_digits();
        // The root shifts neither field segment, so both choices store the
        // canonical depths.
        for shifts in [FormShifts::Unshifted, FormShifts::Admitted] {
            for route in level.inner_routes(&probe, opening, shifts)? {
                let mut params = probe.clone();
                let own = params.own_group().profile;
                let Some(outer) =
                    derive_outer_commitment_candidate(OuterCommitmentCandidateRequest {
                        policy,
                        dimensions: params.role_dims(),
                        payload_mode: params.payload_mode,
                        num_claims: own.group.num_polynomials(),
                        num_live_blocks: own.blocks.live_blocks,
                        outer_slice_count: own.outer_slice_count,
                        log_basis_open: own.outer.digits.log_basis,
                        num_digits_outer: own.outer.digits.num_digits,
                        inner_output_rank: route.inner.output_rank(),
                    })?
                else {
                    continue;
                };
                params.own_group_mut().profile.inner.matrix = route.inner;
                params.own_group_mut().profile.outer.matrix = outer;
                if level
                    .attach_stored_form(&mut params, route.config, route.filter, shifts)?
                    .is_none()
                {
                    continue;
                }
                let Some(params) = level.rekey(params)? else {
                    continue;
                };
                if let Some((params, checked_level, _)) = level.check(params)? {
                    forms.push((params, checked_level));
                }
            }
        }
    }
    Ok(forms)
}

/// Why the level a request plans offers no projected-L2 forms
/// ([`eligibility`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ProjectedLevelRefusal {
    /// The policy places no projected-L2 level here.
    NotPlaced,
    /// The level's opening radix is outside the placement's range.
    OpeningRadix,
    /// A projected-L2 level precedes the level, under an offer that does
    /// not chain projected-L2 levels.
    FollowsProjectedLevel,
    /// The level's witness is neither balanced digits nor a projected-L2
    /// witness, so it has no predecessor bound.
    UnbalancedSource,
    /// The level's witness has more than one chunk.
    MultiChunk,
    /// The level follows a layout guide.
    LayoutGuide,
    /// The level carries a setup prefix. [`projected_level_candidates`]
    /// builds its forms without one, so admitting this level means attaching
    /// the prefix to each form (`attach_recursive_setup_prefix`, as
    /// `walk_splits` does).
    SetupPrefix,
}

/// A level that may carry projected-L2 forms ([`eligibility`]).
pub(super) struct EligibleLevel {
    /// The response digits the search offers at the level.
    response_digits: Vec<ProjectedResponseDigits>,
    /// The bound of the witness the level reads.
    predecessor: WitnessCoeffBound,
    /// That witness's honest energy.
    source: HonestSource,
    /// The relation modes the level searches.
    pub(super) relation_domain: RelationSearchDomain,
}

/// The level `request` plans under fold work `work`, when it may carry
/// projected-L2 forms: a level the search offers forms at, at an opening
/// radix of the placement's range, reading balanced digits or a projected-L2
/// witness, on one witness chunk, with no setup prefix or layout guide, and
/// with no projected-L2 level before it unless the offer chains them. It may
/// open by evaluation trace or by coefficient packing, with a raw or a
/// compressed payload. It reads the request and the work alone, so a search
/// refuses a level before deriving anything for it.
///
/// # Errors
///
/// The [`ProjectedLevelRefusal`] of the first condition the level fails.
pub(super) fn eligibility(
    request: &RecursiveCandidateRequest<'_>,
    work: &RecursiveFoldWork<'_>,
) -> Result<EligibleLevel, ProjectedLevelRefusal> {
    let response_digits = request
        .projected_l2_offer
        .map(|offer| offer.response_digits_at(request.fold_level))
        .unwrap_or_default();
    if response_digits.is_empty() {
        return Err(ProjectedLevelRefusal::NotPlaced);
    }
    let in_opening_range = request.policy.projected_l2.is_some_and(|placement| {
        let (min, max) = placement.opening_basis_range;
        (min..=max).contains(&request.log_basis_open)
    });
    if !in_opening_range {
        return Err(ProjectedLevelRefusal::OpeningRadix);
    }
    if request.projected_ancestor.is_some()
        && !request
            .projected_l2_offer
            .is_some_and(ProjectedL2Offer::chains)
    {
        return Err(ProjectedLevelRefusal::FollowsProjectedLevel);
    }
    let (predecessor, source) = match request.source {
        crate::InnerBasisSource::BalancedDigits { log_basis } => {
            let abs = akita_params::balanced_signed_digit_abs_bound(log_basis)
                .ok_or(ProjectedLevelRefusal::UnbalancedSource)?;
            (
                WitnessCoeffBound::HalfOpen(abs),
                HonestSource::Coefficients(abs),
            )
        }
        crate::InnerBasisSource::ProjectedCells {
            coeff_abs,
            honest_energy,
            ..
        } => (
            WitnessCoeffBound::Closed(coeff_abs),
            HonestSource::ProjectedL2 {
                honest_witness_energy: honest_energy,
            },
        ),
        crate::InnerBasisSource::RawCoefficients { .. } | crate::InnerBasisSource::UnitOneHot => {
            return Err(ProjectedLevelRefusal::UnbalancedSource)
        }
    };
    if request.policy.chunks_at_level(request.fold_level) != 1 {
        return Err(ProjectedLevelRefusal::MultiChunk);
    }
    if request.guide.is_some() {
        return Err(ProjectedLevelRefusal::LayoutGuide);
    }
    let relation_domain = match work {
        RecursiveFoldWork::Direct { relation_domain } => *relation_domain,
        RecursiveFoldWork::SetupPrefixed { .. } => {
            return Err(ProjectedLevelRefusal::SetupPrefix);
        }
    };
    Ok(EligibleLevel {
        response_digits,
        predecessor,
        source,
        relation_domain,
    })
}

/// The projected-L2 fold candidates of the eligible `level` `request` plans
/// ([`eligibility`]), offered beside its digit-range candidates at the
/// request's ring dimensions, in each response digits the search offers
/// there, whose next witness contracts. A form takes each split the level
/// searches ([`RecursiveCandidateContext::split_domain`]) in each relation
/// mode the level searches, over the split's geometry
/// ([`RecursiveCandidateContext::split_geometry`]): it reads no L∞ form of
/// the level.
///
/// Every form contracts, a level reading a projected-L2 witness included.
/// There a longer witness of a smaller bound can cost less, but a search that
/// keeps such forms chains them to the deepest fold level it plans, each
/// state keyed by its predecessor's exact witness bounds, and does not
/// finish at the sizes the projected-L2 schedule set plans.
///
/// # Errors
///
/// Returns the errors of the geometries and the level checks.
pub(super) fn projected_level_candidates(
    request: &RecursiveCandidateRequest<'_>,
    search: &RecursiveLevelSearch,
    level: &EligibleLevel,
) -> Result<Vec<ProjectedForm>, AkitaError> {
    let successor_policy = if request
        .projected_l2_offer
        .is_some_and(crate::schedule_params::ProjectedL2Offer::rounded)
    {
        SuccessorPolicy::RequireProjectedContraction
    } else {
        SuccessorPolicy::RequireContraction
    };
    level_candidates(request, search, level, successor_policy)
}

/// [`projected_level_candidates`] without the contraction requirement, the
/// exactness test's oracle for the refusals that run before a form is priced.
#[cfg(test)]
fn non_contracting_level_candidates(
    request: &RecursiveCandidateRequest<'_>,
    search: &RecursiveLevelSearch,
    level: &EligibleLevel,
) -> Result<Vec<ProjectedForm>, AkitaError> {
    level_candidates(request, search, level, SuccessorPolicy::AllowNonContracting)
}

fn level_candidates(
    request: &RecursiveCandidateRequest<'_>,
    search: &RecursiveLevelSearch,
    level: &EligibleLevel,
    successor_policy: SuccessorPolicy,
) -> Result<Vec<ProjectedForm>, AkitaError> {
    let context = RecursiveCandidateContext {
        request,
        search,
        source_moment: None,
        successor_policy,
    };
    let policy = request.policy;
    let (delta_commit, delta_open) = context.split_digits()?;
    let opening_width = context.opening_width()?;
    let mut candidates = Vec::new();
    for block_index_bits in context.split_domain(delta_commit, delta_open) {
        // A form stores its field segments at their canonical depths or
        // deeper, so the split's body bound bounds each of its forms' next
        // witness.
        let witness_body = context
            .split_bounds(block_index_bits, delta_commit, delta_open, opening_width)
            .witness_body;
        if witness_body
            .is_some_and(|bound| !successor_policy.admits(search.current_witness_len, bound))
        {
            continue;
        }
        let Some(geometry) = context.split_geometry(
            block_index_bits,
            search.num_chunks,
            delta_commit,
            delta_open,
        )?
        else {
            continue;
        };
        for &response_digits in &level.response_digits {
            let projected = ProjectedLevel {
                policy,
                fold_level: request.fold_level,
                response_digits,
                predecessor: FoldPredecessor::Level(level.predecessor),
                source: level.source,
            };
            for candidate in
                context.projected_l2_candidates(&projected, &geometry, level.relation_domain)?
            {
                if witness_body.is_some_and(|bound| bound > candidate.form.next_witness_len) {
                    return Err(AkitaError::Internal(
                        "recursive split lower bound exceeds a projected-L2 form".into(),
                    ));
                }
                candidates.push(candidate);
            }
        }
    }
    Ok(candidates)
}

#[cfg(test)]
#[path = "../../../test/projected_candidates.rs"]
mod tests;
