//! Replay of the six exact ordinary Raw receivers on the same selected wire.
use super::selected::{rounds, scalar};
use super::*;
use crate::relation::RingSwitchReplay;
use crate::stages::opening_claims::{FoldClaimMaterial, PreparedFoldOpeningPoint};
use crate::stages::ring_switch::{ring_switch_verifier_with_challenges, RingSwitchChallengeSource};
use crate::stages::stage1::{Stage1Replay, Stage1Transport, Stage1Verifier};
use crate::stages::stage2::{replay_stage2_core, validate_stage2_replay, Stage2CompressionOracle};
use akita_params::transcript_grinding::selected::SelectedBackendSite;
use akita_params::{BasisMode, FoldParams, OpeningClaimsLayout, RelationWitnessGeometry};
use akita_params::{GrindingSite, SumcheckProtocol};
use akita_transcript::full_prefix::BorrowedPcsChannel;
use akita_types::binary_source::{
    SelectedBackendWire, SelectedSetupMaterial, SelectedSumcheck, SelectedSumcheckPhase,
};
use akita_types::{GroupFoldChallenges, OpeningClaims, OpeningFamily, PolynomialGroupClaims};
use jolt_field::Prime128Offset275 as P;

struct Challenges<'w, 'a, C> {
    wire: &'w mut SelectedBackendWire<'a, C>,
}
impl<C: BorrowedPcsChannel> RingSwitchChallengeSource<P, P> for Challenges<'_, '_, C> {
    fn alpha(&mut self, level: u32) -> Result<P, AkitaError> {
        scalar(self.wire, GrindingSite::RingSwitchAlpha { level })
    }
    fn tau0(&mut self, level: u32, count: usize) -> Result<Vec<P>, AkitaError> {
        self.wire.field_challenge(
            SelectedBackendSite::Ordinary(GrindingSite::Tau0Point { level }),
            count,
        )
    }
    fn tau1(&mut self, level: u32, count: usize) -> Result<Vec<P>, AkitaError> {
        self.wire.field_challenge(
            SelectedBackendSite::Ordinary(GrindingSite::Tau1Point { level }),
            count,
        )
    }
}
struct Stage1<'w, 'a, C> {
    wire: &'w mut SelectedBackendWire<'a, C>,
    level: u32,
}
impl<C: BorrowedPcsChannel> Stage1Transport<P> for Stage1<'_, '_, C> {
    fn rounds(
        &mut self,
        stage: u32,
        equality: &[P],
        claim: P,
        degree: usize,
    ) -> Result<akita_sumcheck::SumcheckRoundResult<P>, AkitaError> {
        let shape = akita_sumcheck::SumcheckShape::new(equality.len(), degree)?;
        let mut channel = SelectedSumcheck::new(
            self.wire,
            SelectedSumcheckPhase::Ordinary {
                protocol: SumcheckProtocol::Stage1,
                level: self.level,
                stage,
            },
            shape,
            claim,
        )?;
        let replay = akita_sumcheck::verify_eq_factored_sumcheck_rounds_core(
            equality,
            claim,
            shape,
            &mut channel,
            0,
        )?;
        channel.finish()?;
        Ok(replay)
    }
    fn children(&mut self, stage: u32, count: usize) -> Result<Vec<P>, AkitaError> {
        self.wire.require_site(SelectedBackendSite::Ordinary(
            GrindingSite::Stage1InterstageBatch {
                level: self.level,
                stage,
            },
        ))?;
        let mut values = vec![P::from_u64(0); count];
        self.wire.fields(&mut values)?;
        Ok(values)
    }
    fn batch(&mut self, stage: u32) -> Result<P, AkitaError> {
        scalar(
            self.wire,
            GrindingSite::Stage1InterstageBatch {
                level: self.level,
                stage,
            },
        )
    }
    fn range_image(&mut self, _: u32) -> Result<P, AkitaError> {
        self.wire
            .require_site(SelectedBackendSite::Ordinary(GrindingSite::Stage2Batch {
                level: self.level,
            }))?;
        let mut value = [P::from_u64(0)];
        self.wire.fields(&mut value)?;
        Ok(value[0])
    }
}

/// Frozen role573 batches the ordered residuals as R0 + beta*R1.
fn evaluation_batch_coefficients(beta: P) -> [P; 2] {
    [P::from_u64(1), beta]
}

pub(super) struct TerminalState {
    pub(super) point: Vec<P>,
    pub(super) opening: P,
    pub(super) t: RingVec<P>,
}

pub(super) fn verify<C: BorrowedPcsChannel>(
    cache: &crate::terminal::selected_cache::SelectedVerifierCache,
    material: &SelectedSetupMaterial,
    root: super::selected_root::RootEndpoints,
    wire: &mut SelectedBackendWire<'_, C>,
) -> Result<TerminalState, AkitaError> {
    let mut points = root.points.to_vec();
    let mut values = root.evaluations.to_vec();
    let setup_b = wire
        .channel()?
        .header()
        .get(wire.channel()?.header().len() - 4096..)
        .ok_or(AkitaError::InvalidProof)?;
    let setup_b = setup_b
        .chunks_exact(16)
        .map(|x| {
            Ok(P::from_u128(u128::from_le_bytes(
                x.try_into().map_err(|_| AkitaError::InvalidProof)?,
            )))
        })
        .collect::<Result<Vec<_>, AkitaError>>()?;
    let mut payloads = vec![RingVec::from_coeffs(setup_b), root.witness];
    for resource in 0..6 {
        cache.require(material, wire.channel()?)?;
        let step = akita_params::layout::selected_response::ordinary_fold_parameters(resource)?;
        let next = if resource < 5 {
            Some(akita_params::layout::selected_response::ordinary_fold_parameters(resource + 1)?)
        } else {
            None
        };
        let (point, value, witness) = verify_fold(
            cache,
            resource,
            &step,
            next.as_ref(),
            &points,
            &values,
            &payloads,
            wire,
        )?;
        points = vec![point];
        values = vec![value];
        payloads = vec![witness];
    }
    Ok(TerminalState {
        point: points.remove(0),
        opening: values[0],
        t: payloads.remove(0),
    })
}

#[allow(clippy::too_many_arguments)]
fn verify_fold<C: BorrowedPcsChannel>(
    cache: &crate::terminal::selected_cache::SelectedVerifierCache,
    resource: usize,
    step: &FoldParams,
    next: Option<&FoldParams>,
    points: &[Vec<P>],
    evaluations: &[P],
    payloads: &[RingVec<P>],
    wire: &mut SelectedBackendWire<'_, C>,
) -> Result<(Vec<P>, P, RingVec<P>), AkitaError> {
    let level = resource as u32 + 1;
    let lp = &step.params;
    let shape =
        OpeningClaimsLayout::from_groups(lp.groups().iter().map(|g| g.profile.group).collect())?;
    if points.len() != shape.num_groups()
        || evaluations.len() != points.len()
        || payloads.len() != points.len()
    {
        return Err(AkitaError::InvalidProof);
    }
    let claims = OpeningClaims::from_groups(
        points
            .iter()
            .zip(evaluations)
            .map(|(p, &v)| PolynomialGroupClaims::new(p.clone(), vec![v], ()))
            .collect::<Result<Vec<_>, _>>()?,
    )?;
    let prepared_points = if resource == 0 {
        crate::stages::opening_claims::prepare_coefficient_packing_points::<P, P, _>(
            &claims,
            evaluations,
            &shape,
            BasisMode::Lagrange,
            lp,
        )?
    } else {
        crate::stages::opening_claims::prepare_single_field_suffix_groups::<P, P>(
            &claims, lp, &shape,
        )?
        .into_iter()
        .map(PreparedFoldOpeningPoint::EvaluationTrace)
        .collect()
    };
    let mut opening = vec![P::from_u64(0); 192];
    wire.fields(&mut opening)?;
    let prefix = crate::stages::opening_claims::finalize_claims_core(
        &shape,
        FoldClaimMaterial {
            prepared_points,
            openings: evaluations.to_vec(),
            reduction_final_claims: None,
            reduction_factors: None,
        },
        || {
            if resource == 0 {
                let beta = wire.field_challenge(
                    SelectedBackendSite::Ordinary(GrindingSite::EvaluationBatch { level }),
                    1,
                )?;
                // Preserve both groups with the single frozen scalar,
                // including beta0 and its accounted one-root event.
                match beta.as_slice() {
                    [beta] => Ok(evaluation_batch_coefficients(*beta).to_vec()),
                    _ => wire.guard(Err(AkitaError::InvalidProof)),
                }
            } else {
                Ok(vec![P::from_u64(1)])
            }
        },
    )?;
    let draws = wire.ordinary_fold(level)?;
    let group_challenges: Vec<GroupFoldChallenges> = draws
        .into_iter()
        .zip(lp.groups())
        .map(|(draw, group)| {
            Ok(match group.opening_method() {
                akita_params::OpeningMethod::EvaluationTrace => {
                    OpeningFamily::EvaluationTrace(draw)
                }
                akita_params::OpeningMethod::SubringCoefficientPacking {
                    challenge_subring_dimension,
                } => OpeningFamily::SubringCoefficientPacking(
                    akita_types::CoefficientPackingChallenges::new(
                        akita_params::SubringCoefficientPackingGeometry::try_new(
                            1,
                            group.inner_commit_matrix_params().ring_dimension(),
                            challenge_subring_dimension,
                        )?,
                        draw,
                    )?,
                ),
            })
        })
        .collect::<Result<_, AkitaError>>()?;
    if group_challenges.len() != shape.num_groups() {
        return Err(AkitaError::InvalidProof);
    }
    let terminal = akita_params::layout::selected_terminal::terminal_parameters()?;
    let next_ring = next.map_or(terminal.d_a(), |p| p.params.d_a());
    let next_len = akita_params::witness_commitment_domain_len(step.output_witness_len, next_ring)?
        / next_ring;
    let geometry = lp.relation_address_geometry(&shape, 1, next_ring, step.output_witness_len)?;
    let layout =
        akita_params::nonterminal_level_layout(128, 128, lp, geometry, next.map(|p| &p.params))?;
    let ordered = shape
        .root_group_order()?
        .iter()
        .map(|&i| payloads.get(i).cloned().ok_or(AkitaError::InvalidProof))
        .collect::<Result<_, _>>()?;
    let prepared = PreparedFoldReplay {
        lp,
        level,
        opening_payload: RingVec::from_coeffs(opening),
        opening_shape: shape,
        commitment_payloads: ordered,
        prefix,
        w_len: step.output_witness_len,
        level_layout: layout,
        next_witness: if next.is_some() {
            NextWitnessPlan::OuterPayload {
                coefficient_count: 192,
            }
        } else {
            NextWitnessPlan::TerminalT {
                coefficient_count: 6528,
            }
        },
        next_witness_ring_dim: next_ring,
        next_opening_source_len: next_len,
        stage3: None,
        evaluation_trace_basis: BasisMode::Lagrange,
    };
    let relation_geometry: RelationWitnessGeometry = validate_fold_payloads(&prepared)?;
    let instance = assemble_relation_instance(&prepared, &relation_geometry, group_challenges)?;
    let mut witness = vec![P::from_u64(0); if next.is_some() { 192 } else { 6528 }];
    wire.fields(&mut witness)?;
    let rs = ring_switch_verifier_with_challenges::<P, P, _>(
        &RingSwitchReplay {
            setup: cache.setup.expanded(),
            relation: &instance,
            row_coefficients: &prepared.prefix.row_coefficients,
            lp,
            opening_source_len: next_len,
            opening_ring_dim: next_ring,
        },
        step.output_witness_len,
        &mut Challenges { wire },
        level,
    )?;
    if !matches!(
        rs.compression,
        crate::stages::ring_switch::PreparedStage2Compression::Raw
    ) {
        return Err(AkitaError::InvalidProof);
    }
    let relation =
        prepare_relation_claim::<P, P>(lp, relation_geometry, &instance, &prepared.prefix, &rs)?;
    let split = rs
        .tau0
        .len()
        .checked_sub(rs.digit_range_equality_low_variable_count)
        .ok_or(AkitaError::InvalidProof)?;
    let equality = akita_types::DigitRangeEqualityPoint::from_column_then_ring_challenges(
        &rs.tau0,
        split,
        rs.digit_range_equality_low_variable_count,
    )?;
    let first = Stage1Verifier::new(equality, akita_params::DigitRangePlan::new(rs.b)?)
        .verify_linf(&mut Stage1 { wire, level })?;
    if first.physical_l2_virtual_evaluations.is_some() {
        return Err(AkitaError::InvalidProof);
    }
    let stage1 = Stage1Replay {
        batching_coeff: scalar(wire, GrindingSite::Stage2Batch { level })?,
        compression: Stage2CompressionOracle::Raw,
        range_image_evaluation: first.range_image_evaluation,
        stage1_point: first.point,
        physical_l2_claim: P::from_u64(0),
        physical_l2_families: Vec::new(),
    };
    let semantics = prepare_opening_semantics::<P, P>(
        &OpeningSemanticsInput {
            lp,
            opening_batch: instance.opening_batch(),
            w_len: step.output_witness_len,
            evaluation_trace_basis: BasisMode::Lagrange,
            prefix: &prepared.prefix,
        },
        &rs,
        &relation,
    )?;
    let second = replay_stage2_core(
        &stage1,
        relation.claim,
        &semantics,
        prepared.level_layout.stage2_sumcheck(),
        |claim, shape| {
            let replay = rounds(
                wire,
                SelectedSumcheckPhase::Ordinary {
                    protocol: SumcheckProtocol::Stage2,
                    level,
                    stage: 0,
                },
                claim,
                shape,
            )?;
            let mut endpoint = [P::from_u64(0)];
            wire.fields(&mut endpoint)?;
            Ok((replay, endpoint[0]))
        },
    )?;
    let output = validate_stage2_replay(
        &cache.setup,
        stage1,
        &rs,
        None,
        semantics,
        second,
        FoldSetup::Ordinary,
    )?;
    Ok((
        output.point,
        output.witness_eval,
        RingVec::from_coeffs(witness),
    ))
}

#[cfg(test)]
mod evaluation_batch_tests {
    use super::*;

    #[test]
    fn selected_role573_production_coefficients_preserve_order_and_accounted_roots() {
        let zero = P::from_u64(0);
        let one = P::from_u64(1);
        for beta in [0, 1, 7] {
            let coefficients = evaluation_batch_coefficients(P::from_u64(beta));
            assert_eq!(coefficients, [one, P::from_u64(beta)]);
            assert_eq!(
                coefficients[0] * P::from_u64(5) + coefficients[1] * P::from_u64(9),
                P::from_u64(5 + 9 * beta)
            );
        }
        let beta_zero = evaluation_batch_coefficients(zero);
        // The bad residual vector (0,9) has its one accounted root at beta0.
        assert_eq!(beta_zero[0] * zero + beta_zero[1] * P::from_u64(9), zero);
        assert_ne!(
            beta_zero[0] * P::from_u64(5) + beta_zero[1] * P::from_u64(9),
            zero
        );
        let beta_three = evaluation_batch_coefficients(P::from_u64(3));
        assert_eq!(
            beta_three[0] * -P::from_u64(6) + beta_three[1] * P::from_u64(2),
            zero
        );
    }
}
