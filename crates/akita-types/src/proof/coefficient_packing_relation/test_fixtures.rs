//! Coefficient-packing relation fixtures shared by the akita-types tests and
//! the verifier's compact-factor tests.

use akita_challenges::{Challenges, SparseChallenge, SparseChallengeConfig};
use jolt_field::{CanonicalEncoding, Field};

use crate::{
    relation_rhs_coeff_len, CoefficientPackingChallenges, FpExtEncoding,
    PreparedSubringCoefficientPackingPoint, RelationRangeImagePlan, RingRelationGroupOpening,
    RingRelationInstance, RingVec,
};
use akita_params::{
    r_decomp_levels, BasisMode, ChunkedWitnessCfg, CommitmentPayloadMode, CommittedGroupParams,
    DigitRangePlan, GroupCommitPhaseParams, GroupOpenPhaseParams, GroupOpeningPlan,
    InnerCommitMatrixParams, OpenCommitMatrixParams, OpeningClaimsLayout, OpeningMethod,
    OuterCommitMatrixParams, PolynomialGroupLayout, RelationAddressGeometry,
    RelationWitnessGeometry, SisModulusProfileId, SubringCoefficientPackingGeometry, WitnessLayout,
};

/// One coefficient-packing group with its relation, prepared point, claims
/// and row challenges.
pub struct CoefficientPackingFixture<Base: Field, Extension: Field> {
    pub params: CommittedGroupParams,
    pub opening_batch: OpeningClaimsLayout,
    pub relation_plan: RelationRangeImagePlan,
    pub relation: RingRelationInstance<Base>,
    pub prepared_point: PreparedSubringCoefficientPackingPoint<Extension>,
    pub claim_coefficients: Vec<Extension>,
    pub tau1: Vec<Extension>,
    pub kappa: Vec<Extension>,
}

/// Build a single-group packing fixture.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn coefficient_packing_fixture<Base, Extension>(
    profile: SisModulusProfileId,
    d_a: usize,
    d_d: usize,
    s: usize,
    live_positions: usize,
    positions_per_block: usize,
    num_vars: usize,
    num_claims: usize,
    num_chunks: usize,
) -> CoefficientPackingFixture<Base, Extension>
where
    Base: Field + CanonicalEncoding,
    Extension: FpExtEncoding<Base>,
{
    let config = SparseChallengeConfig::production_for_ring_dim(s).unwrap();
    let mut params = CommittedGroupParams::params_only(profile, d_a, 2, 2, 2, 2, config)
        .with_decomp(positions_per_block, live_positions, 2, 2, 2)
        .unwrap();
    params.payload_mode = CommitmentPayloadMode::Raw;
    params.witness_chunk = ChunkedWitnessCfg {
        num_chunks,
        num_activated_levels: usize::from(num_chunks > 1),
    };
    params.own_group_mut().opening.opening_method = OpeningMethod::SubringCoefficientPacking {
        challenge_subring_dimension: s,
    };
    let outer = params.outer().matrix;
    params.own_group_mut().profile.outer.matrix = OuterCommitMatrixParams::new_unchecked(
        outer.security_policy(),
        outer.sis_table_key().table_digest,
        outer.sis_modulus_profile(),
        outer.output_rank(),
        outer.input_width(),
        outer.coeff_linf_bound(),
        64,
    );
    let opening = params.open().matrix;
    params.open_matrix = OpenCommitMatrixParams::new_unchecked(
        opening.security_policy(),
        opening.sis_table_key().table_digest,
        opening.sis_modulus_profile(),
        opening.output_rank(),
        opening.input_width(),
        opening.coeff_linf_bound(),
        d_d,
    );
    let opening_batch =
        OpeningClaimsLayout::from_groups(vec![PolynomialGroupLayout::new(num_vars, num_claims)])
            .unwrap();
    let extension_degree = Extension::DEGREE;
    let relation_geometry =
        RelationWitnessGeometry::for_level(&params, &opening_batch, extension_degree).unwrap();
    let witness_layout = WitnessLayout::new(
        &params,
        &opening_batch,
        &relation_geometry,
        params.witness_chunk.num_chunks,
        akita_params::RelationQuotientPlan::quotient_lift(r_decomp_levels::<Base>(
            params.open().digits.log_basis,
        ))
        .unwrap(),
    )
    .unwrap();
    let relation_address_geometry = RelationAddressGeometry::for_relation(
        &relation_geometry,
        d_d,
        witness_layout.live_coeff_len(),
    )
    .unwrap();
    let relation_plan = RelationRangeImagePlan::new(
        relation_geometry.clone(),
        relation_address_geometry,
        DigitRangePlan::new(4).unwrap(),
        witness_layout,
        &opening_batch,
    )
    .unwrap();
    let geometry = SubringCoefficientPackingGeometry::try_new(extension_degree, d_a, s).unwrap();
    let point_values = (0..num_vars)
        .map(|index| Extension::from_u64((index + 2) as u64))
        .collect::<Vec<_>>();
    let prepared_point = PreparedSubringCoefficientPackingPoint::new(
        geometry,
        BasisMode::Lagrange,
        live_positions,
        positions_per_block,
        num_vars,
        &point_values,
    )
    .unwrap();
    let challenge_count = num_claims * prepared_point.num_live_blocks();
    let sparse = (0..challenge_count)
        .map(|challenge| SparseChallenge {
            positions: (0..config.weight())
                .map(|term| ((term + challenge) % s) as u32)
                .collect(),
            coeffs: (0..config.count_pm1)
                .map(|term| if term.is_multiple_of(2) { 1 } else { -1 })
                .chain((0..config.count_pm2).map(|_| 2))
                .collect(),
        })
        .collect();
    let challenges =
        Challenges::from_sparse(sparse, prepared_point.num_live_blocks(), num_claims).unwrap();
    let group_opening = RingRelationGroupOpening::coefficient_packing(
        CoefficientPackingChallenges::new(
            akita_challenges::PackingChallengeRoute::Linf,
            geometry,
            challenges,
        )
        .unwrap(),
    );
    let gamma = (0..num_claims)
        .map(|claim| Base::from_u64((claim + 3) as u64))
        .collect::<Vec<_>>();
    let mut row_coefficients = vec![Base::zero(); num_claims * d_a];
    for (claim, &coefficient) in gamma.iter().enumerate() {
        row_coefficients[claim * d_a] = coefficient;
    }
    let rhs = RingVec::from_coeffs(vec![
        Base::zero();
        relation_rhs_coeff_len(relation_geometry.rhs_layout())
            .unwrap()
    ]);
    let relation = RingRelationInstance::new(
        vec![group_opening],
        extension_degree,
        opening_batch.clone(),
        gamma,
        RingVec::from_coeffs_with_ring_dim(row_coefficients, d_a).unwrap(),
        rhs,
        params.role_dims(),
    )
    .unwrap();
    let claim_coefficients = (0..num_claims)
        .map(|claim| Extension::from_u64((claim + 5) as u64))
        .collect();
    let tau1 = (0..relation_plan.relation_row_index_num_vars().unwrap())
        .map(|index| Extension::from_u64((index + 7) as u64))
        .collect();
    CoefficientPackingFixture {
        kappa: CoefficientPackingFixture::<Base, Extension>::kappa(s),
        params,
        opening_batch,
        relation_plan,
        relation,
        prepared_point,
        claim_coefficients,
        tau1,
    }
}

/// Two packing groups: a precommitted group with one claim (group 0) and the
/// final group with two claims (group 1). The relation orders them `[1, 0]`.
pub struct CoefficientPackingMultigroupFixture<F: Field, E: Field> {
    pub params: CommittedGroupParams,
    pub opening_batch: OpeningClaimsLayout,
    pub relation_plan: RelationRangeImagePlan,
    pub relation: RingRelationInstance<F>,
    /// Prepared points keyed by group index, in relation group order.
    pub points: Vec<(usize, PreparedSubringCoefficientPackingPoint<E>)>,
    pub claim_coefficients: Vec<E>,
    pub tau1: Vec<E>,
    pub kappa: Vec<E>,
}

/// Build the two-group packing fixture.
#[must_use]
pub fn coefficient_packing_multigroup_fixture<F: Field + CanonicalEncoding, E: FpExtEncoding<F>>(
    profile: SisModulusProfileId,
    basis: BasisMode,
) -> CoefficientPackingMultigroupFixture<F, E> {
    let base = coefficient_packing_fixture::<F, E>(profile, 256, 128, 64, 6, 4, 11, 2, 1);
    let mut params = base.params.clone();
    let mut frozen = params.with_decomp(4, 8, 2, 2, 2).unwrap();
    frozen.set_precommitted_groups(Vec::new()).unwrap();
    frozen.own_group_mut().profile.inner.digits.log_basis = 9;
    let a_bound = *akita_params::sis::inner_coeff_linf_bounds(
        frozen.inner().matrix.sis_modulus_profile(),
        u32::try_from(frozen.d_a()).expect("test ring dimension"),
    )
    .first()
    .expect("exact frozen A bounds");
    let inner = frozen.inner().matrix;
    frozen.own_group_mut().profile.inner.matrix = InnerCommitMatrixParams::new_unchecked(
        inner.security_policy(),
        inner.sis_table_key().unwrap().table_digest,
        inner.sis_modulus_profile(),
        inner.output_rank(),
        inner.input_width(),
        a_bound,
        inner.ring_dimension(),
    );
    let outer = frozen.outer().matrix;
    frozen.own_group_mut().profile.outer.matrix = OuterCommitMatrixParams::new_unchecked(
        outer.security_policy(),
        outer.sis_table_key().table_digest,
        outer.sis_modulus_profile(),
        outer.output_rank(),
        outer.input_width(),
        3,
        outer.ring_dimension(),
    );
    let pre_layout = PolynomialGroupLayout::new(11, 1);
    params
        .set_precommitted_groups(vec![GroupOpenPhaseParams {
            setup_natural_len: None,
            profile: GroupCommitPhaseParams::from_params_unchecked_for_test(pre_layout, &frozen),
            opening: GroupOpeningPlan {
                opening_method: OpeningMethod::SubringCoefficientPacking {
                    challenge_subring_dimension: 64,
                },
                fold_challenge_config: params.fold_challenge_config(),
                log_basis_open: params.open().digits.log_basis,
                num_digits_open: params.open().digits.num_digits,
                num_digits_fold: params.num_digits_fold(),
            },
        }])
        .unwrap();
    let final_layout = PolynomialGroupLayout::new(11, 2);
    let opening_batch = OpeningClaimsLayout::from_root_groups(&[pre_layout], final_layout).unwrap();
    let relation_geometry =
        RelationWitnessGeometry::for_level(&params, &opening_batch, E::DEGREE).unwrap();
    let witness_layout = WitnessLayout::new(
        &params,
        &opening_batch,
        &relation_geometry,
        params.witness_chunk.num_chunks,
        akita_params::RelationQuotientPlan::quotient_lift(r_decomp_levels::<F>(
            params.open().digits.log_basis,
        ))
        .unwrap(),
    )
    .unwrap();
    let relation_address = RelationAddressGeometry::for_relation(
        &relation_geometry,
        params.role_dims().d_d(),
        witness_layout.live_coeff_len(),
    )
    .unwrap();
    let relation_plan = RelationRangeImagePlan::new(
        relation_geometry.clone(),
        relation_address,
        DigitRangePlan::new(4).unwrap(),
        witness_layout,
        &opening_batch,
    )
    .unwrap();

    let config = params.fold_challenge_config();
    let make_challenges = |claims: usize| {
        Challenges::from_sparse(
            (0..claims * params.blocks().live_blocks)
                .map(|challenge| SparseChallenge {
                    positions: (0..config.weight())
                        .map(|term| ((term + challenge) % 64) as u32)
                        .collect(),
                    coeffs: (0..config.count_pm1)
                        .map(|_| 1)
                        .chain((0..config.count_pm2).map(|_| 2))
                        .collect(),
                })
                .collect(),
            params.blocks().live_blocks,
            claims,
        )
        .unwrap()
    };
    let geometry = SubringCoefficientPackingGeometry::try_new(E::DEGREE, 256, 64).unwrap();
    let openings = vec![
        RingRelationGroupOpening::coefficient_packing(
            CoefficientPackingChallenges::new(
                akita_challenges::PackingChallengeRoute::Linf,
                geometry,
                make_challenges(1),
            )
            .unwrap(),
        ),
        RingRelationGroupOpening::coefficient_packing(
            CoefficientPackingChallenges::new(
                akita_challenges::PackingChallengeRoute::Linf,
                geometry,
                make_challenges(2),
            )
            .unwrap(),
        ),
    ];
    let total_claims = opening_batch.num_total_polynomials();
    let gamma = (0..total_claims)
        .map(|claim| F::from_u64((claim + 2) as u64))
        .collect::<Vec<_>>();
    let mut row_coefficients = vec![F::zero(); total_claims * 256];
    for (claim, &coefficient) in gamma.iter().enumerate() {
        row_coefficients[claim * 256] = coefficient;
    }
    let relation = RingRelationInstance::new(
        openings,
        E::DEGREE,
        opening_batch.clone(),
        gamma,
        RingVec::from_coeffs_with_ring_dim(row_coefficients, 256).unwrap(),
        RingVec::from_coeffs(vec![
            F::zero();
            relation_rhs_coeff_len(relation_geometry.rhs_layout())
                .unwrap()
        ]),
        params.role_dims(),
    )
    .unwrap();
    let value = |seed: usize| E::from_base_fn(|i| F::from_u64((3 * seed + 5 * i + 2) as u64));
    let claim_coefficients = (0..total_claims)
        .map(|claim| value(200 + claim))
        .collect::<Vec<_>>();
    let tau1 = (0..relation_plan.relation_row_index_num_vars().unwrap())
        .map(|i| value(100 + i))
        .collect();
    let mut points = Vec::new();
    for group in relation_plan.groups() {
        let group_index = group.group_index();
        let group_layout = opening_batch.group_layout(group_index).unwrap();
        let group_params = params
            .group_params_geometry(&opening_batch, group_index)
            .unwrap();
        let point = PreparedSubringCoefficientPackingPoint::new(
            geometry,
            basis,
            group_params.num_live_ring_elements_per_claim(),
            group_params.num_positions_per_block(),
            group_layout.num_vars(),
            &(0..group_layout.num_vars())
                .map(|i| value(300 + 50 * group_index + i))
                .collect::<Vec<_>>(),
        )
        .unwrap();
        points.push((group_index, point));
    }
    CoefficientPackingMultigroupFixture {
        kappa: base.kappa,
        params,
        opening_batch,
        relation_plan,
        relation,
        points,
        claim_coefficients,
        tau1,
    }
}

impl<F: Field, E: FpExtEncoding<F>> CoefficientPackingFixture<F, E> {
    fn tau() -> E {
        E::from_base_fn(|b| F::from_u64(5 + b as u64))
    }

    /// Lagrange coefficients at a challenge with nonzero extension coordinates.
    pub fn kappa(s: usize) -> Vec<E> {
        if E::DEGREE == 1 {
            Vec::new()
        } else {
            crate::GaloisCollapse::<F, E>::new(s)
                .unwrap()
                .lagrange_weights(Self::tau())
                .unwrap()
        }
    }
}

impl<F: Field + CanonicalEncoding, E: FpExtEncoding<F>> CoefficientPackingFixture<F, E> {
    /// Select only the consistency row. Three blocks exercise the last
    /// partially filled unit when D packs two blocks into a ring.
    pub fn reduced_cases(
        profile: SisModulusProfileId,
    ) -> impl Iterator<Item = (Self, crate::AkitaExpandedSetup<F>, E)> {
        [
            (64, 64usize, 64),
            (64, 128, 128),
            (128, 128, 64),
            (128, 256, 64),
        ]
        .into_iter()
        .map(move |(s, d_a, d_d)| {
            let vars = d_a.ilog2() as usize + 3;
            let mut case =
                coefficient_packing_fixture::<F, E>(profile, d_a, d_d, s, 5, 2, vars, 1, 1);
            // Recompute the B width now that the fixture uses d_B = 64.
            case.params = case.params.with_decomp(2, 5, 2, 2, 2).unwrap();
            case.params.ring_relation_mode = akita_params::RingRelationMode::ReducedEvaluation;
            let layout = case.relation.segment_layout(&case.params, None).unwrap();
            let geometry = case.relation_plan.relation_witness_geometry().clone();
            let address =
                RelationAddressGeometry::for_relation(&geometry, d_d, layout.live_coeff_len())
                    .unwrap();
            case.relation_plan = RelationRangeImagePlan::new(
                geometry,
                address,
                DigitRangePlan::new(4).unwrap(),
                layout,
                &case.opening_batch,
            )
            .unwrap();
            let row = case.relation_plan.consistency_row_index(0).unwrap();
            for (bit, value) in case.tau1.iter_mut().enumerate() {
                *value = E::from_bool((row >> bit) & 1 != 0);
            }
            let sample =
                |seed: usize| E::from_base_fn(|i| F::from_u64((seed * 7 + 5 * i + 3) as u64));
            case.prepared_point = PreparedSubringCoefficientPackingPoint::new(
                case.prepared_point.geometry(),
                BasisMode::Lagrange,
                5,
                2,
                vars,
                &(0..vars).map(sample).collect::<Vec<_>>(),
            )
            .unwrap();
            let num_field_elements = 1 << 15;
            let setup = crate::AkitaExpandedSetup::from_trusted_seed_derived_parts_unchecked(
                crate::AkitaSetupDescriptor {
                    max_num_vars: vars,
                    max_num_batched_polys: 1,
                    num_field_elements,
                    setup_seed: [0u8; 32].into(),
                },
                akita_params::FlatMatrix::from_flat_data(vec![F::zero(); num_field_elements]),
            );
            (case, setup, sample(23))
        })
    }
}

impl<E: Field> super::CoefficientPackingGroupSemantics<'_, E> {
    /// Dense consistency weights on the partial-opening digits in the subring.
    pub fn dense_reduced_e<F: Field>(&self, alpha: E) -> Vec<E>
    where
        E: FpExtEncoding<F>,
    {
        let mut e = vec![E::zero(); self.physical_field_len()];
        let s = self.geometry().challenge_subring_dimension();
        let count = self.canonical_challenges.num_live_blocks_per_claim();
        for (index, challenge) in self.canonical_challenges.as_slice().iter().enumerate() {
            let mut c = vec![F::zero(); s];
            for (&i, &value) in challenge.positions.iter().zip(&challenge.coeffs) {
                c[i as usize] = F::from_i64(i64::from(value));
            }
            let kernel = crate::galois_collapse::reference::reduced_kernel(&c, alpha);
            for (digit, &gadget) in self.opening_gadget().iter().enumerate() {
                for (j, &weight) in kernel.iter().enumerate() {
                    let address = self.witness_units()[0]
                        .e_coefficient_index(
                            self.d_d(),
                            self.group_claim_range().len(),
                            self.num_digits_open(),
                            index / count,
                            index % count,
                            j / self.d_d(),
                            digit,
                            j % self.d_d(),
                        )
                        .unwrap();
                    e[address] = self.consistency_weight() * gadget * weight;
                }
            }
        }
        e
    }

    /// Materialize independent scalar and Z weights over the live witness.
    /// The reference weights depend only on the point and the transcript,
    /// so the dense source and fold challenges can both be zero.
    pub fn dense_stage2_weights<F: Field>(&self, alpha: E) -> (Vec<E>, Vec<E>)
    where
        E: FpExtEncoding<F>,
    {
        use crate::galois_collapse::reference::{Fold, Group, Pair};
        let point = self.prepared_point();
        let geometry = self.geometry();
        let rho = geometry.subring_embedding_stride();
        let s = geometry.challenge_subring_dimension();
        let blocks = point.num_live_blocks().next_power_of_two();
        let claims = self.group_claim_coefficients();
        let lifted = |weights: Vec<E>| {
            weights
                .into_iter()
                .map(|weight| {
                    self.alpha_powers()
                        .iter()
                        .map(|&power| weight * power)
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>()
        };
        let (scalar, z) = if E::DEGREE == 1 {
            let tables = crate::SubringCoefficientPackingTables::new(point.clone()).unwrap();
            let mut scalar = Vec::new();
            for &gamma in claims {
                for block in 0..blocks {
                    let weight = tables
                        .live_block_weights()
                        .get(block)
                        .copied()
                        .unwrap_or_else(E::zero);
                    scalar.push(
                        tables
                            .tail_weights()
                            .iter()
                            .map(|&w| gamma * weight * w)
                            .collect(),
                    );
                }
            }
            let mut z = Vec::new();
            for &x in tables.position_weights() {
                z.extend(tables.packing_weights().iter().map(|&w| x * w));
            }
            (scalar, lifted(z))
        } else {
            let input = Group {
                point: [
                    point.packing_point().to_vec(),
                    point.tail_point().to_vec(),
                    point.position_point().to_vec(),
                    point.block_point().to_vec(),
                ],
                gamma: claims.to_vec(),
                pairs: (0..claims.len() * blocks)
                    .map(|_| Pair {
                        f: vec![vec![F::zero(); s]; rho * point.num_positions_per_block()],
                        c: vec![F::zero(); s],
                    })
                    .collect(),
            };
            let mut reference = Fold::evaluate(
                &[input],
                point.basis(),
                CoefficientPackingFixture::<F, E>::tau(),
                alpha,
            )
            .unwrap();
            let result = reference.groups.pop().unwrap();
            let kernels = if self.quotient_row.is_none() {
                result.reduced_z_kernels(alpha).unwrap()
            } else {
                lifted(result.w_z)
            };
            (result.scalar_weights, kernels)
        };
        let mut direct = vec![E::zero(); self.physical_field_len()];
        let mut packing_z = vec![E::zero(); self.physical_field_len()];
        for unit in self.witness_units() {
            for claim in 0..claims.len() {
                for block in unit.global_block_range() {
                    for (digit, &gadget) in self.opening_gadget().iter().enumerate() {
                        for (j, &weight) in scalar[claim * blocks + block].iter().enumerate() {
                            let index = unit
                                .e_coefficient_index(
                                    self.d_d(),
                                    claims.len(),
                                    self.num_digits_open(),
                                    claim,
                                    block,
                                    j / self.d_d(),
                                    digit,
                                    j % self.d_d(),
                                )
                                .unwrap();
                            direct[index] = self.scalar_claim_weight() * gadget * weight;
                        }
                    }
                }
            }
            for (xa, kernel) in z.iter().enumerate() {
                for (inner, &w) in self.witness_gadget().iter().enumerate() {
                    for (fold, &f) in self.fold_gadget().iter().enumerate() {
                        let base = unit
                            .z_coefficient_index(
                                geometry.a_ring_dimension(),
                                self.num_positions_per_block(),
                                self.num_digits_inner(),
                                self.num_digits_fold(),
                                xa / rho,
                                inner,
                                fold,
                                0,
                            )
                            .unwrap();
                        for (j, &weight) in kernel.iter().enumerate() {
                            packing_z[base + xa % rho + rho * j] =
                                -(self.consistency_weight() * weight * w * f);
                        }
                    }
                }
            }
        }
        (direct, packing_z)
    }
}
