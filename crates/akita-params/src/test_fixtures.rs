//! Shared parameter fixtures for unit and cross-crate tests.

use crate::layout::projected_l2::response_plane_envelope;
use crate::sis::{
    ceil_supported_l2_collision_sq, sis_l2_table_key_for_collision_sq, SisL2TableDigest,
    DEFAULT_SIS_SECURITY_POLICY,
};
use crate::{
    ChallengeFilter, CommittedGroupParams, GadgetDigits, GroupCommitPhaseParams,
    GroupOpenPhaseParams, InnerCommitMatrixParams, InnerCommitSecurityRoute,
    OpenCommitMatrixParams, OpeningClaimsLayout, OuterCommitMatrixParams, PhysicalL2NormProofShape,
    PolynomialGroupLayout, ProjectedCells, ProjectedL2Params, ProjectedPart, ProjectedPiece,
    ProjectedShifts, RelationAddressGeometry, RelationQuotientPlan, RelationWitnessGeometry,
    SisL2TableKey, SisModulusProfileId, WitnessLayout,
};
use akita_challenges::FoldChallengeDistribution;

pub fn sample_level_params() -> CommittedGroupParams {
    CommittedGroupParams::params_only(
        SisModulusProfileId::Q32Offset99,
        64,
        3,
        3,
        3,
        2,
        FoldChallengeDistribution::pm1_only(3),
    )
    .with_decomp(4, 3, 2, 2, 2)
    .expect("sample level params")
}

pub fn prefix_eligible_level_params() -> CommittedGroupParams {
    let field_element_digits = crate::sis::compute_num_digits_field_width(
        SisModulusProfileId::Q32Offset99.field_bits(),
        3,
    );
    CommittedGroupParams::params_only(
        SisModulusProfileId::Q32Offset99,
        64,
        2,
        2,
        3,
        2,
        FoldChallengeDistribution::pm1_only(3),
    )
    .with_decomp(2, 3, field_element_digits, 2, 2)
    .expect("prefix eligible level params")
}

pub fn retarget_group_role_dims(
    params: &mut CommittedGroupParams,
    inner_ring_dimension: usize,
    outer_ring_dimension: usize,
) {
    params.own_group_mut().opening.fold_challenge_config =
        FoldChallengeDistribution::production_for_ring_dim(inner_ring_dimension)
            .expect("production challenge");
    let a_bound = *crate::sis::inner_coeff_linf_bounds(
        params.inner().matrix.sis_modulus_profile(),
        u32::try_from(inner_ring_dimension).expect("test ring dimension"),
    )
    .first()
    .expect("retargeted exact A bounds");
    let inner = params.inner().matrix;
    params.own_group_mut().profile.inner.matrix =
        crate::InnerCommitMatrixParams::try_new_with_min_rank(
            crate::SisTableKey {
                policy: inner.security_policy(),
                table_digest: inner
                    .sis_table_key()
                    .expect("L infinity test matrix")
                    .table_digest,
                modulus_profile: inner.sis_modulus_profile(),
                role: crate::sis::SisMatrixRole::Inner,
                ring_dimension: u32::try_from(inner_ring_dimension).expect("test ring dimension"),
                coeff_linf_bound: a_bound,
            },
            inner.input_width(),
        )
        .expect("audited retargeted A matrix");
    let inner_output_rank = params.inner().matrix.output_rank();
    let projected_outer_width = inner_output_rank
        .checked_mul(params.outer().digits.num_digits)
        .and_then(|width| width.checked_mul(params.blocks().live_blocks))
        .and_then(|width| width.checked_mul(inner_ring_dimension / outer_ring_dimension))
        .expect("retargeted B width");
    let outer = params.outer().matrix;
    params.own_group_mut().profile.outer.matrix = OuterCommitMatrixParams::try_new_with_min_rank(
        crate::SisTableKey {
            policy: outer.security_policy(),
            table_digest: outer.sis_table_key().unwrap().table_digest,
            modulus_profile: outer.sis_modulus_profile(),
            role: crate::sis::SisMatrixRole::Outer,
            ring_dimension: u32::try_from(outer_ring_dimension).expect("test ring dimension"),
            coeff_linf_bound: 3,
        },
        projected_outer_width,
    )
    .expect("audited retargeted B matrix");
}

pub fn retarget_group_role_dims_wide(
    params: &mut CommittedGroupParams,
    inner_ring_dimension: usize,
    outer_ring_dimension: usize,
    min_input_width: usize,
) {
    retarget_group_role_dims(params, inner_ring_dimension, outer_ring_dimension);
    let inner = params.inner().matrix;
    params.own_group_mut().profile.inner.matrix =
        crate::InnerCommitMatrixParams::try_new_with_min_rank(
            inner.sis_table_key().expect("L infinity test matrix"),
            inner.input_width().max(min_input_width),
        )
        .expect("wide audited A matrix");
    let inner_output_rank = params.inner().matrix.output_rank();
    let projected_outer_width = inner_output_rank
        .checked_mul(params.outer().digits.num_digits)
        .and_then(|width| width.checked_mul(params.blocks().live_blocks))
        .and_then(|width| width.checked_mul(inner_ring_dimension / outer_ring_dimension))
        .expect("wide retargeted B width")
        .max(min_input_width);
    let outer = params.outer().matrix;
    params.own_group_mut().profile.outer.matrix = OuterCommitMatrixParams::try_new_with_min_rank(
        crate::SisTableKey {
            policy: outer.security_policy(),
            table_digest: outer.sis_table_key().unwrap().table_digest,
            modulus_profile: outer.sis_modulus_profile(),
            role: crate::sis::SisMatrixRole::Outer,
            ring_dimension: u32::try_from(outer_ring_dimension).expect("test ring dimension"),
            coeff_linf_bound: 3,
        },
        projected_outer_width,
    )
    .expect("wide audited B matrix");
}

pub fn sample_params_only() -> CommittedGroupParams {
    CommittedGroupParams::params_only(
        SisModulusProfileId::Q128Offset6A23801F,
        64,
        3,
        2,
        4,
        3,
        FoldChallengeDistribution::pm1_only(3),
    )
}

pub fn sample_layout_lp() -> CommittedGroupParams {
    sample_params_only().with_decomp(16, 64, 2, 2, 2).unwrap()
}

fn certify_test_sis_bounds(lp: &mut CommittedGroupParams) {
    const OUTER_BOUND: u128 = 3;
    let inner_bound = crate::sis::rounded_up_role_a_inf_norm(
        lp.inner().matrix.security_policy(),
        lp.inner()
            .matrix
            .sis_table_key()
            .expect("L infinity test matrix")
            .table_digest,
        lp.inner().matrix.sis_modulus_profile(),
        lp.d_a(),
        lp.open().digits.log_basis,
        &lp.fold_challenge_config(),
        lp.num_digits_fold(),
        lp.witness_chunk.num_chunks,
    )
    .expect("exact A-role test bound");
    lp.own_group_mut().profile.inner.matrix = InnerCommitMatrixParams::new_unchecked(
        lp.inner().matrix.security_policy(),
        lp.inner()
            .matrix
            .sis_table_key()
            .expect("L infinity test matrix")
            .table_digest,
        lp.inner().matrix.sis_modulus_profile(),
        lp.inner().matrix.output_rank(),
        lp.inner().matrix.input_width(),
        inner_bound,
        lp.d_a(),
    );
    lp.own_group_mut().profile.outer.matrix = OuterCommitMatrixParams::new_unchecked(
        lp.outer().matrix.security_policy(),
        lp.outer().matrix.sis_table_key().unwrap().table_digest,
        lp.outer().matrix.sis_modulus_profile(),
        lp.outer().matrix.output_rank(),
        lp.outer().matrix.input_width(),
        OUTER_BOUND,
        lp.d_a(),
    );
}

pub fn sample_multi_group_root_params() -> (CommittedGroupParams, OpeningClaimsLayout) {
    use crate::schedule::GroupCommitPhaseParams;
    let mut lp = sample_params_only()
        .with_layout(&sample_layout_lp())
        .unwrap();
    lp.own_group_mut().opening.fold_challenge_config =
        FoldChallengeDistribution::production_for_ring_dim(lp.d_a()).expect("test challenge");
    let mut precommit_lp = sample_params_only()
        .with_layout(&sample_layout_lp())
        .unwrap();
    precommit_lp.own_group_mut().opening.fold_challenge_config =
        FoldChallengeDistribution::production_for_ring_dim(precommit_lp.d_a())
            .expect("precommit test challenge");
    certify_test_sis_bounds(&mut precommit_lp);
    let outer_commit_matrix = OuterCommitMatrixParams::new_unchecked(
        precommit_lp.outer().matrix.security_policy(),
        precommit_lp
            .outer()
            .matrix
            .sis_table_key()
            .unwrap()
            .table_digest,
        precommit_lp.outer().matrix.sis_modulus_profile(),
        5,
        precommit_lp.outer().matrix.input_width(),
        precommit_lp
            .outer()
            .matrix
            .sis_table_key()
            .unwrap()
            .coeff_linf_bound,
        precommit_lp.d_a(),
    );
    let mut layout = GroupCommitPhaseParams::from_params_unchecked_for_test(
        PolynomialGroupLayout::new(4, 1),
        &precommit_lp,
    );
    layout.outer.matrix = outer_commit_matrix;
    let precommit = GroupOpenPhaseParams {
        setup_natural_len: None,
        profile: layout,
        opening: crate::GroupOpeningPlan::evaluation_trace(
            precommit_lp.fold_challenge_config(),
            precommit_lp.open().digits.log_basis,
            precommit_lp.open().digits.num_digits,
            precommit_lp.num_digits_fold(),
        ),
    };
    let mut grouped = lp;
    grouped.set_precommitted_groups(vec![precommit]).unwrap();
    let batch = OpeningClaimsLayout::from_group_sizes(4, &[1, 1]).expect("layout");
    (grouped, batch)
}

fn configure_test_role_dims(lp: &mut CommittedGroupParams, d_b: usize, d_d: usize) {
    let d_a = lp.d_a();
    assert!(d_a.is_multiple_of(d_b));
    assert!(d_a.is_multiple_of(d_d));
    let outer = &lp.outer().matrix;
    lp.own_group_mut().profile.outer.matrix = OuterCommitMatrixParams::new_unchecked(
        outer.security_policy(),
        outer.sis_table_key().unwrap().table_digest,
        outer.sis_modulus_profile(),
        outer.output_rank(),
        outer.input_width() * (d_a / d_b),
        outer.sis_table_key().unwrap().coeff_linf_bound,
        d_b,
    );
    let open = &lp.open().matrix;
    lp.open_matrix = OpenCommitMatrixParams::new_unchecked(
        open.security_policy(),
        open.sis_table_key().unwrap().table_digest,
        open.sis_modulus_profile(),
        open.output_rank(),
        open.input_width() * (d_a / d_d),
        open.sis_table_key().unwrap().coeff_linf_bound,
        d_d,
    );
}

pub(crate) fn address_oracle_group_params(
    d_a: usize,
    d_b: usize,
    d_d: usize,
    blocks: usize,
) -> CommittedGroupParams {
    let mut lp = CommittedGroupParams::params_only(
        SisModulusProfileId::Q128Offset6A23801F,
        d_a,
        3,
        3,
        2,
        3,
        FoldChallengeDistribution::production_for_ring_dim(d_a).expect("test challenge"),
    )
    .with_decomp(4, blocks * 4, 2, 2, 2)
    .expect("address-oracle params");
    configure_test_role_dims(&mut lp, d_b, d_d);
    lp
}

pub(crate) fn address_oracle_precommit(
    d_a: usize,
    d_b: usize,
    d_d: usize,
    blocks: usize,
    claims: usize,
) -> GroupOpenPhaseParams {
    let mut lp = address_oracle_group_params(d_a, d_b, d_d, blocks);
    certify_test_sis_bounds(&mut lp);
    let outer = &lp.outer().matrix;
    lp.own_group_mut().profile.outer.matrix = OuterCommitMatrixParams::new_unchecked(
        outer.security_policy(),
        outer.sis_table_key().unwrap().table_digest,
        outer.sis_modulus_profile(),
        outer.output_rank(),
        outer.input_width() * claims,
        outer.sis_table_key().unwrap().coeff_linf_bound,
        d_b,
    );
    let layout = GroupCommitPhaseParams::from_params_unchecked_for_test(
        PolynomialGroupLayout::new(4, claims),
        &lp,
    );
    GroupOpenPhaseParams {
        setup_natural_len: None,
        profile: layout,
        opening: crate::GroupOpeningPlan::evaluation_trace(
            lp.fold_challenge_config(),
            lp.open().digits.log_basis,
            lp.open().digits.num_digits,
            lp.num_digits_fold(),
        ),
    }
}

pub fn address_oracle_fixture(group_count: usize) -> (CommittedGroupParams, OpeningClaimsLayout) {
    let (final_dims, precommitted) = match group_count {
        1 => ((64, 64, 64, 8, 2), Vec::new()),
        2 => ((64, 64, 64, 8, 2), vec![(128, 64, 64, 16, 1)]),
        3 => (
            (64, 64, 64, 8, 2),
            vec![(128, 64, 64, 16, 1), (64, 64, 64, 8, 3)],
        ),
        _ => panic!("address-oracle fixture supports one to three groups"),
    };
    let (d_a, d_b, d_d, blocks, final_claims) = final_dims;
    let mut lp = address_oracle_group_params(d_a, d_b, d_d, blocks);
    lp.set_precommitted_groups(
        precommitted
            .iter()
            .map(|&(a, b, d, blocks, claims)| address_oracle_precommit(a, b, d, blocks, claims))
            .collect(),
    )
    .unwrap();
    let precommitted_layouts = lp
        .precommitted_groups()
        .iter()
        .map(|group| group.profile.group)
        .collect::<Vec<_>>();
    let batch = OpeningClaimsLayout::from_root_groups(
        &precommitted_layouts,
        PolynomialGroupLayout::new(4, final_claims),
    )
    .expect("address-oracle opening layout");
    (lp, batch)
}

pub fn committed_params(ring_dimension: usize) -> CommittedGroupParams {
    committed_params_with_geometry(ring_dimension, 4, 4)
}

pub fn committed_params_with_geometry(
    ring_dimension: usize,
    num_positions_per_block: usize,
    num_live_ring_elements_per_claim: usize,
) -> CommittedGroupParams {
    let mut params = CommittedGroupParams::params_only(
        SisModulusProfileId::Q128Offset6A23801F,
        ring_dimension,
        3,
        2,
        2,
        2,
        FoldChallengeDistribution::production_for_ring_dim(ring_dimension)
            .expect("production test challenge"),
    )
    .with_decomp(
        num_positions_per_block,
        num_live_ring_elements_per_claim,
        2,
        2,
        2,
    )
    .expect("schedule validation params");
    let a_bound = exact_test_a_bound(&params);
    let inner = params.inner().matrix;
    params.own_group_mut().profile.inner.matrix = crate::InnerCommitMatrixParams::try_new(
        inner.security_policy(),
        inner
            .sis_table_key()
            .expect("L infinity test matrix")
            .table_digest,
        inner.sis_modulus_profile(),
        inner.output_rank(),
        inner.input_width(),
        a_bound,
        inner.ring_dimension(),
    )
    .expect("audited schedule A matrix");
    let outer = params.outer().matrix;
    params.own_group_mut().profile.outer.matrix = crate::OuterCommitMatrixParams::try_new(
        outer.security_policy(),
        outer.sis_table_key().unwrap().table_digest,
        outer.sis_modulus_profile(),
        outer.output_rank(),
        outer.input_width(),
        3,
        outer.ring_dimension(),
    )
    .expect("audited schedule B matrix");
    let source_len = num_live_ring_elements_per_claim * ring_dimension;
    assert!(source_len.is_power_of_two());
    params.own_group_mut().profile.group =
        PolynomialGroupLayout::new(source_len.trailing_zeros() as usize, 1);
    params
}

pub fn exact_test_a_bound(params: &CommittedGroupParams) -> u128 {
    crate::sis::rounded_up_role_a_inf_norm(
        params.inner().matrix.security_policy(),
        params
            .inner()
            .matrix
            .sis_table_key()
            .expect("L infinity test matrix")
            .table_digest,
        params.inner().matrix.sis_modulus_profile(),
        params.d_a(),
        params.open().digits.log_basis,
        &params.fold_challenge_config(),
        params.num_digits_fold(),
        params.witness_chunk.num_chunks,
    )
    .expect("exact test A bound")
}

pub fn test_lp() -> CommittedGroupParams {
    let mut params = CommittedGroupParams::params_only(
        SisModulusProfileId::Q128Offset6A23801F,
        64,
        3,
        2,
        3,
        2,
        FoldChallengeDistribution::pm1_only(3),
    )
    .with_decomp(8, 32, 2, 3, 3)
    .expect("tail segment test params");
    let key = crate::sis::SisTableKey {
        policy: params.inner().matrix.security_policy(),
        table_digest: params
            .inner()
            .matrix
            .sis_table_key()
            .expect("L infinity test matrix")
            .table_digest,
        modulus_profile: params.inner().matrix.sis_modulus_profile(),
        role: crate::sis::SisMatrixRole::Inner,
        ring_dimension: 64,
        coeff_linf_bound: crate::sis::sis_role_cells()
            .into_iter()
            .filter(|cell| {
                cell.role == crate::sis::SisMatrixRole::Inner
                    && cell.modulus_profile == params.inner().matrix.sis_modulus_profile()
                    && cell.ring_dimension == 64
            })
            .map(|cell| cell.coeff_linf_bound)
            .max()
            .expect("nonempty SIS A bounds"),
    };
    params.own_group_mut().profile.inner.matrix =
        crate::sis::InnerCommitMatrixParams::try_new_with_min_rank(
            key,
            params.inner().matrix.input_width(),
        )
        .expect("secure terminal test matrix");
    params
}

/// A one-chunk Q128 level, ring dimension 64, set up for the projected L2
/// norm check: A on the Euclidean route at [`Self::RESPONSE_CAP`], and B and
/// D on Euclidean keys priced at the opening and inner-image caps of
/// [`Self::stored`]. The level carries no stored form, except through
/// [`Self::with_form`].
pub struct ProjectedL2Fixture {
    pub lp: CommittedGroupParams,
    pub opening: OpeningClaimsLayout,
    pub response_len: usize,
    pub opening_len: usize,
    pub inner_image_len: usize,
    /// The live coefficients of the level's output witness.
    pub witness_len: usize,
}

impl ProjectedL2Fixture {
    pub const RING: usize = 64;
    pub const RESPONSE_CAP: u128 = 1 << 30;
    /// Every opening and inner-image digit of radix 8 is at most 4 in size.
    pub const DIGIT_SQ: u128 = 16;
    /// The response digits of [`Self::stored`] have the opening digits'
    /// radix, 8, which a level of one fold digit must store.
    pub const RESPONSE_LOG_BASIS: u32 = 3;
    pub const PART: ProjectedPart = ProjectedPart {
        honest_abort_bits: 40,
    };
    /// A field the level's two radix-8 opening and inner-image digits
    /// decompose, at which a shifted segment is enveloped: it centers at 27,
    /// so its values span `[−33, 27]` and a shifted top digit reaches
    /// `⌈33/8⌉ = 5`. The level's own 128-bit field outgrows two digits,
    /// which bound no shifted top digit.
    pub const SEGMENT_MODULUS: u128 = 61;

    /// The fixture at `fold_digits` fold digits.
    pub fn new(fold_digits: usize) -> Self {
        let mut fixture = Self::unpriced(
            committed_params_with_geometry(Self::RING, 4, 4),
            4,
            fold_digits,
        );
        fixture.price(Self::RESPONSE_CAP);
        fixture
    }

    /// The fixture at `positions` positions per block and `fold_digits` fold
    /// digits, carrying the stored form `form` builds from it, with A priced
    /// at that form's response cap
    /// ([`CommittedGroupParams::projected_response_cap`]). The matrices'
    /// ranks move the segments, which move the form, so both are set until
    /// the segments stop moving, from matrices of rank 8, above the SIS
    /// floor at every block size.
    pub fn with_form(
        positions: usize,
        fold_digits: usize,
        form: impl Fn(&Self) -> ProjectedL2Params,
    ) -> Self {
        let lp = CommittedGroupParams::params_only(
            SisModulusProfileId::Q128Offset6A23801F,
            Self::RING,
            3,
            8,
            8,
            8,
            FoldChallengeDistribution::production_for_ring_dim(Self::RING).unwrap(),
        );
        let mut fixture = Self::unpriced(lp, positions, fold_digits);
        for _ in 0..8 {
            fixture.lp.projected_l2 = Some(form(&fixture));
            let a_cap = fixture.lp.projected_response_cap().unwrap().unwrap();
            fixture.price(a_cap);
            let lens = fixture.segments();
            if lens == fixture.lens() {
                return fixture;
            }
            fixture.set_lens(lens);
        }
        panic!("the segments reach a fixed point")
    }

    /// `lp` at `positions` positions per block and `fold_digits` fold digits,
    /// before its matrices are priced, with the segments of its initial ranks.
    fn unpriced(mut lp: CommittedGroupParams, positions: usize, fold_digits: usize) -> Self {
        lp.own_group_mut().opening.num_digits_fold = fold_digits;
        let lp = lp.with_decomp(positions, 4, 2, 2, 2).unwrap();
        let opening = OpeningClaimsLayout::new(lp.group().num_vars(), 1).unwrap();
        let mut fixture = Self {
            lp,
            opening,
            response_len: 0,
            opening_len: 0,
            inner_image_len: 0,
            witness_len: 0,
        };
        fixture.set_lens(fixture.segments());
        fixture
    }

    /// The response, opening and inner-image segment lengths and the live
    /// witness length of the level's one witness unit.
    fn segments(&self) -> [usize; 4] {
        let field_bits = self.lp.inner().matrix.sis_modulus_profile().field_bits();
        let relation = RelationWitnessGeometry::for_level(&self.lp, &self.opening, 1).unwrap();
        let layout = WitnessLayout::new(
            &self.lp,
            &self.opening,
            &relation,
            1,
            RelationQuotientPlan::for_field_bits(&self.lp, field_bits).unwrap(),
        )
        .unwrap();
        let [unit] = layout.units() else {
            panic!("one witness unit")
        };
        [
            unit.z_range().len(),
            unit.e_range().len(),
            unit.t_range().len(),
            layout.live_coeff_len(),
        ]
    }

    fn lens(&self) -> [usize; 4] {
        [
            self.response_len,
            self.opening_len,
            self.inner_image_len,
            self.witness_len,
        ]
    }

    fn set_lens(&mut self, [response, opening, inner_image, witness]: [usize; 4]) {
        self.response_len = response;
        self.opening_len = opening;
        self.inner_image_len = inner_image;
        self.witness_len = witness;
    }

    /// A on the Euclidean route at `a_cap`, and B and D at the opening and
    /// inner-image caps of the current segments. B's input width counts A's
    /// output rank, so the widths are derived again from A's priced rank
    /// before B and D are priced.
    fn price(&mut self, a_cap: u128) {
        let lp = &mut self.lp;
        let inner_width = lp.inner().matrix.input_width();
        lp.own_group_mut().profile.inner.matrix =
            InnerCommitMatrixParams::try_new_l2_with_min_rank(
                Self::l2_key(1 << 50),
                inner_width,
                a_cap,
                PhysicalL2NormProofShape::Direct {
                    physical_response_len: inner_width * Self::RING,
                },
            )
            .unwrap();
        let group = lp.own_group();
        *lp = lp
            .with_decomp(
                group.num_positions_per_block(),
                group.num_live_ring_elements_per_claim(),
                group.num_digits_inner(),
                group.num_digits_outer(),
                group.num_digits_open(),
            )
            .unwrap();
        let outer_width = lp.outer().matrix.input_width();
        lp.own_group_mut().profile.outer.matrix =
            OuterCommitMatrixParams::try_new_l2_with_min_rank(
                Self::l2_key(4 * Self::DIGIT_SQ * self.inner_image_len as u128),
                outer_width,
            )
            .unwrap();
        lp.open_matrix = OpenCommitMatrixParams::try_new_l2_with_min_rank(
            Self::l2_key(4 * Self::DIGIT_SQ * self.opening_len as u128),
            lp.open_matrix.input_width(),
        )
        .unwrap();
    }

    /// The fixture with A's stored response cap at `cap`, on the same key.
    pub fn with_a_cap(mut self, cap: u128) -> Self {
        let InnerCommitSecurityRoute::L2 {
            table_key,
            norm_proof_shape,
            ..
        } = self.lp.inner().matrix.security_route()
        else {
            panic!("L2 A")
        };
        let width = self.lp.inner().matrix.input_width();
        self.lp.own_group_mut().profile.inner.matrix =
            InnerCommitMatrixParams::try_new_l2_with_min_rank(
                table_key,
                width,
                cap,
                norm_proof_shape,
            )
            .unwrap();
        self
    }

    /// The fixture with `num_digits` inner-image digits, its segments and
    /// matrices derived again at A's stored response cap.
    pub fn with_outer_digits(mut self, num_digits: usize) -> Self {
        let InnerCommitSecurityRoute::L2 {
            response_l2_sq_cap, ..
        } = self.lp.inner().matrix.security_route()
        else {
            panic!("L2 A")
        };
        let group = self.lp.own_group();
        self.lp = self
            .lp
            .with_decomp(
                group.num_positions_per_block(),
                group.num_live_ring_elements_per_claim(),
                group.num_digits_inner(),
                num_digits,
                group.num_digits_open(),
            )
            .unwrap();
        self.set_lens(self.segments());
        self.price(response_l2_sq_cap);
        assert_eq!(self.segments(), self.lens(), "pricing moves no segment");
        self
    }

    /// The Euclidean table key of the bucket holding `collision_l2_sq`.
    pub fn l2_key(collision_l2_sq: u128) -> SisL2TableKey {
        sis_l2_table_key_for_collision_sq(
            DEFAULT_SIS_SECURITY_POLICY,
            SisL2TableDigest::CURRENT,
            SisModulusProfileId::Q128Offset6A23801F,
            Self::RING as u32,
            ceil_supported_l2_collision_sq(collision_l2_sq).unwrap(),
        )
        .unwrap()
    }

    /// The direct route at the acceptance cap [`Self::RESPONSE_CAP`]: one part
    /// holding every segment.
    pub fn stored(&self) -> ProjectedL2Params {
        let piece = |cells, end: usize, cap| ProjectedPiece {
            cells,
            start: 0,
            end,
            part: 0,
            cap,
        };
        ProjectedL2Params {
            response_acceptance_cap: Self::RESPONSE_CAP,
            response_log_basis: Self::RESPONSE_LOG_BASIS,
            parts: vec![Self::PART],
            pieces: vec![
                piece(
                    ProjectedCells::Response,
                    self.response_len,
                    Self::RESPONSE_CAP,
                ),
                piece(
                    ProjectedCells::Opening,
                    self.opening_len,
                    Self::DIGIT_SQ * self.opening_len as u128,
                ),
                piece(
                    ProjectedCells::InnerImage,
                    self.inner_image_len,
                    Self::DIGIT_SQ * self.inner_image_len as u128,
                ),
            ],
            challenge_filter: ChallengeFilter::Unfiltered,
            shifts: ProjectedShifts::default(),
            root_source_coeff_abs: None,
        }
    }

    /// The digit-norm route at the acceptance cap [`Self::RESPONSE_CAP`]: one
    /// square set per response plane, each at its envelope, and the opening
    /// and inner image at their digit bound. With `plane_parts`, plane 0 is
    /// a part of its own and every other piece is in the second part.
    pub fn stored_planes(&self, plane_parts: bool) -> ProjectedL2Params {
        let planes = self.lp.num_digits_fold();
        let digits = GadgetDigits::new(Self::RESPONSE_LOG_BASIS, planes);
        let plane_cells = (self.response_len / planes) as u128;
        let piece = |cells, end: usize, cap| ProjectedPiece {
            cells,
            start: 0,
            end,
            part: u32::from(plane_parts && cells != ProjectedCells::ResponsePlane { plane: 0 }),
            cap,
        };
        let mut pieces: Vec<_> = (0..planes)
            .map(|plane| {
                piece(
                    ProjectedCells::ResponsePlane {
                        plane: plane as u32,
                    },
                    self.response_len,
                    response_plane_envelope(Self::RESPONSE_CAP, digits, plane, plane_cells)
                        .expect("the envelope fits u128"),
                )
            })
            .collect();
        pieces.extend([
            piece(
                ProjectedCells::Opening,
                self.opening_len,
                Self::DIGIT_SQ * self.opening_len as u128,
            ),
            piece(
                ProjectedCells::InnerImage,
                self.inner_image_len,
                Self::DIGIT_SQ * self.inner_image_len as u128,
            ),
        ]);
        ProjectedL2Params {
            response_acceptance_cap: Self::RESPONSE_CAP,
            response_log_basis: Self::RESPONSE_LOG_BASIS,
            parts: vec![Self::PART; 1 + usize::from(plane_parts)],
            pieces,
            challenge_filter: ChallengeFilter::Unfiltered,
            shifts: ProjectedShifts::default(),
            root_source_coeff_abs: None,
        }
    }
}

impl ProjectedL2Fixture {
    /// [`Self::stored_planes`] with a shifted response: each plane one square
    /// set at its shifted envelope (`specs/projected-l2-norm-check.md`,
    /// Protocol: shifts and flip bits).
    pub fn stored_shifted_planes(&self) -> ProjectedL2Params {
        let digits = GadgetDigits::new(Self::RESPONSE_LOG_BASIS, self.lp.num_digits_fold());
        let mut stored = self.stored_planes(false);
        assert!(stored
            .shift_response(digits)
            .expect("whole planes take a shift"));
        stored
    }
}

/// The relation geometry of `lp`'s level at its own output witness length,
/// with a successor of the fixture's ring dimension.
pub fn projected_l2_relation_geometry(
    lp: &CommittedGroupParams,
    opening: &OpeningClaimsLayout,
) -> RelationAddressGeometry {
    let field_bits = lp.inner().matrix.sis_modulus_profile().field_bits();
    let witness_len = lp
        .output_witness_len_for_field_bits(field_bits, 1, opening)
        .unwrap();
    lp.relation_address_geometry(opening, 1, ProjectedL2Fixture::RING, witness_len)
        .unwrap()
}
