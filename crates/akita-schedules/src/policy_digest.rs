//! Stable policy identity shared by trusted artifacts and offline generation.

use akita_params::{
    digest_descriptor_bytes, ProjectedL2Levels, ProjectedResponseDigits, TerminalResponsePolicyId,
};

use crate::{PlannerPolicy, RingDimensionSchedule};

/// Fixed-width digest of every planner-policy field that affects an admitted row.
pub fn policy_digest(policy: &PlannerPolicy) -> [u8; 32] {
    let PlannerPolicy {
        cost_model,
        selective_l2_response_model,
        selection_policy,
        recursive_split_search_policy,
        recursive_setup_search_policy,
        setup_field_budget,
        min_offloaded_witness_contraction,
        ring_dimension_schedule,
        decomposition,
        sis_modulus_profile,
        sis_security_policy,
        sis_table_digest,
        sis_l2_table_digest,
        claim_ext_degree,
        chal_ext_degree,
        inner_basis_range,
        opening_basis_range,
        witness_chunk,
        recursive_setup_planning,
        terminal_response_policy,
        projected_l2,
    } = *policy;
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"AKITA-PLANNER-POLICY-V1");
    write_u64(&mut bytes, sis_modulus_profile_tag(sis_modulus_profile));
    write_u64(&mut bytes, u64::from(sis_security_policy.tag()));
    bytes.extend_from_slice(&sis_table_digest.0);
    bytes.extend_from_slice(&sis_l2_table_digest.0);
    write_u64(&mut bytes, u64::from(selective_l2_response_model.tag()));
    write_ring_dimension_schedule(&mut bytes, ring_dimension_schedule);
    write_decomposition(&mut bytes, decomposition);
    write_u64(&mut bytes, claim_ext_degree as u64);
    write_u64(&mut bytes, chal_ext_degree as u64);
    write_u64(&mut bytes, u64::from(inner_basis_range.0));
    write_u64(&mut bytes, u64::from(inner_basis_range.1));
    write_u64(&mut bytes, u64::from(opening_basis_range.0));
    write_u64(&mut bytes, u64::from(opening_basis_range.1));
    write_u64(&mut bytes, witness_chunk.num_chunks as u64);
    write_u64(&mut bytes, witness_chunk.num_activated_levels as u64);
    write_u64(&mut bytes, u64::from(recursive_setup_planning));
    write_u64(&mut bytes, u64::from(cost_model.tag()));
    write_u64(&mut bytes, u64::from(selection_policy.tag()));
    write_u64(&mut bytes, u64::from(recursive_split_search_policy.tag()));
    write_u64(&mut bytes, u64::from(recursive_setup_search_policy.tag()));
    write_optional_usize(&mut bytes, setup_field_budget);
    write_u64(&mut bytes, min_offloaded_witness_contraction as u64);
    // Extension seam: projected L2 norm check (#538). The default terminal
    // response policy writes nothing, so it adds nothing to the identity.
    if terminal_response_policy != TerminalResponsePolicyId::I16CellsScaleRiceV1 {
        write_u64(&mut bytes, u64::from(terminal_response_policy.tag()));
    }
    // Extension seam: projected L2 norm check (#538). A policy without a
    // placement writes nothing, so it adds nothing to the identity.
    if let Some(placement) = projected_l2 {
        match placement.levels {
            ProjectedL2Levels::At {
                fold_level,
                response_digits,
            } => {
                bytes.extend_from_slice(b"projected-l2-placement");
                write_u64(&mut bytes, fold_level as u64);
                // The route's tag says whether a digit count and a radix follow.
                match response_digits {
                    ProjectedResponseDigits::Direct => write_u64(&mut bytes, 0),
                    ProjectedResponseDigits::DigitNorm {
                        fold_digits,
                        log_basis,
                    } => {
                        write_u64(&mut bytes, 1);
                        write_u64(&mut bytes, fold_digits as u64);
                        write_u64(&mut bytes, u64::from(log_basis));
                    }
                }
            }
            // The tag names the search space of `ProjectedResponseDigits::full_search`;
            // a change to that space takes a new tag.
            ProjectedL2Levels::Full => bytes.extend_from_slice(b"projected-l2-full-search-v1"),
            // The tag names the planner's guided candidate rule; a change to
            // that rule takes a new tag. The priors table the rule reads is
            // planner data, which the catalog check regenerates against.
            ProjectedL2Levels::Guided => bytes.extend_from_slice(b"projected-l2-guided-v1"),
            // As for `Full`, with chained projected-L2 levels.
            ProjectedL2Levels::Every => bytes.extend_from_slice(b"projected-l2-every-level-v1"),
        }
        write_u64(&mut bytes, placement.outer_opening_ring_dims.len() as u64);
        for &ring in placement.outer_opening_ring_dims {
            write_u64(&mut bytes, ring as u64);
        }
        // A projected opening range equal to the policy's writes nothing.
        if placement.opening_basis_range != opening_basis_range {
            write_u64(&mut bytes, u64::from(placement.opening_basis_range.0));
            write_u64(&mut bytes, u64::from(placement.opening_basis_range.1));
        }
    }
    digest_descriptor_bytes(&bytes)
}

fn sis_modulus_profile_tag(family: akita_params::SisModulusProfileId) -> u64 {
    match family {
        akita_params::SisModulusProfileId::Q32Offset99 => 0,
        akita_params::SisModulusProfileId::Q64Offset59 => 1,
        akita_params::SisModulusProfileId::Q128Offset6A23801F => 2,
        akita_params::SisModulusProfileId::Q128Offset275 => 4,
    }
}

fn write_ring_dimension_schedule(bytes: &mut Vec<u8>, schedule: RingDimensionSchedule) {
    let RingDimensionSchedule {
        num_search_levels,
        suffix_dimensions,
        potential_a_dimensions,
        potential_b_dimensions,
        potential_d_dimensions,
    } = schedule;
    // Preserve the adaptive domain identity; the former fixed-domain tag is retired.
    write_u64(bytes, 1);
    write_u64(bytes, num_search_levels as u64);
    write_u64(bytes, suffix_dimensions.len() as u64);
    for &dimension in suffix_dimensions {
        write_u64(bytes, dimension as u64);
    }
    for dimensions in [
        potential_a_dimensions,
        potential_b_dimensions,
        potential_d_dimensions,
    ] {
        write_u64(bytes, dimensions.len() as u64);
        for &dimension in dimensions {
            write_u64(bytes, dimension as u64);
        }
    }
}

fn write_decomposition(bytes: &mut Vec<u8>, decomposition: akita_params::DecompositionParams) {
    write_u64(bytes, u64::from(decomposition.log_basis));
    write_u64(bytes, u64::from(decomposition.log_commit_bound));
    match decomposition.log_open_bound {
        Some(value) => {
            write_u64(bytes, 1);
            write_u64(bytes, u64::from(value));
        }
        None => write_u64(bytes, 0),
    }
}

fn write_optional_usize(bytes: &mut Vec<u8>, value: Option<usize>) {
    match value {
        Some(value) => {
            write_u64(bytes, 1);
            write_u64(bytes, value as u64);
        }
        None => write_u64(bytes, 0),
    }
}

fn write_u64(bytes: &mut Vec<u8>, value: u64) {
    bytes.extend_from_slice(&value.to_le_bytes());
}

#[cfg(test)]
mod tests {
    use super::{
        policy_digest, ProjectedL2Levels, ProjectedResponseDigits, TerminalResponsePolicyId,
    };
    use crate::{
        PlannerCostModelId, PlannerPolicy, RecursiveSetupSearchPolicy, RecursiveSplitSearchPolicy,
        RingDimensionSchedule, SelectionPolicyId, SelectiveL2ResponseModelId,
    };
    use akita_params::ProjectedL2Placement;

    fn policy_with(selective_l2_response_model: SelectiveL2ResponseModelId) -> PlannerPolicy {
        PlannerPolicy {
            cost_model: PlannerCostModelId::NoncePayloadAndSetupEnvelopeV2,
            selective_l2_response_model,
            selection_policy: SelectionPolicyId::MinFirstDirectSetupThenExactProofAndWorkV5,
            recursive_split_search_policy: RecursiveSplitSearchPolicy::Exhaustive,
            recursive_setup_search_policy: RecursiveSetupSearchPolicy::Exhaustive,
            setup_field_budget: None,
            min_offloaded_witness_contraction: 3,
            ring_dimension_schedule: RingDimensionSchedule {
                num_search_levels: 2,
                suffix_dimensions: &[64],
                potential_a_dimensions: &[64, 512],
                potential_b_dimensions: &[64],
                potential_d_dimensions: &[64],
            },
            decomposition: akita_params::DecompositionParams {
                log_basis: 3,
                log_commit_bound: 1,
                log_open_bound: Some(128),
            },
            sis_modulus_profile: akita_params::SisModulusProfileId::Q128Offset6A23801F,
            sis_security_policy: akita_params::DEFAULT_SIS_SECURITY_POLICY,
            sis_table_digest: akita_params::SisTableDigest::CURRENT,
            sis_l2_table_digest: akita_params::SisL2TableDigest::CURRENT,
            claim_ext_degree: 1,
            chal_ext_degree: 1,
            inner_basis_range: (3, 16),
            opening_basis_range: (3, 6),
            witness_chunk: akita_params::ChunkedWitnessCfg::default(),
            recursive_setup_planning: false,
            terminal_response_policy: TerminalResponsePolicyId::I16CellsScaleRiceV1,
            projected_l2: None,
        }
    }

    #[test]
    fn policies_that_differ_only_in_the_response_model_have_distinct_digests() {
        let digests = [
            SelectiveL2ResponseModelId::Disabled,
            SelectiveL2ResponseModelId::TypedProtocolMomentsV1,
            SelectiveL2ResponseModelId::TypedProtocolMomentsUniversalLinfFoldDigitsV1,
        ]
        .map(|model| policy_digest(&policy_with(model)));
        assert_ne!(digests[0], digests[1]);
        assert_ne!(digests[0], digests[2]);
        assert_ne!(digests[1], digests[2]);
        let wide_terminal = PlannerPolicy {
            terminal_response_policy: TerminalResponsePolicyId::I32CellsSearchedRiceV1,
            ..policy_with(SelectiveL2ResponseModelId::TypedProtocolMomentsV1)
        };
        assert!(!digests.contains(&policy_digest(&wide_terminal)));
        let digit_norm = |fold_digits, log_basis| ProjectedResponseDigits::DigitNorm {
            fold_digits,
            log_basis,
        };
        let at = |fold_level, response_digits, outer_opening_ring_dims| ProjectedL2Placement {
            levels: ProjectedL2Levels::At {
                fold_level,
                response_digits,
            },
            outer_opening_ring_dims,
            opening_basis_range: (3, 6),
        };
        let full = |outer_opening_ring_dims| ProjectedL2Placement {
            levels: ProjectedL2Levels::Full,
            outer_opening_ring_dims,
            opening_basis_range: (3, 6),
        };
        let placed = [
            at(2, digit_norm(2, 8), &[64]),
            at(2, digit_norm(2, 8), &[64, 128]),
            at(3, digit_norm(2, 8), &[64]),
            at(2, ProjectedResponseDigits::Direct, &[64]),
            at(2, digit_norm(4, 8), &[64]),
            at(2, digit_norm(2, 9), &[64]),
            // Without the route's tag these two invalid placements would
            // encode alike.
            at(2, ProjectedResponseDigits::Direct, &[1, 64]),
            at(2, digit_norm(1, 2), &[64]),
            full(&[64]),
            full(&[64, 128]),
            ProjectedL2Placement {
                levels: ProjectedL2Levels::Guided,
                outer_opening_ring_dims: &[64],
                opening_basis_range: (3, 6),
            },
            ProjectedL2Placement {
                levels: ProjectedL2Levels::Every,
                outer_opening_ring_dims: &[64],
                opening_basis_range: (3, 6),
            },
        ]
        .map(|placement| {
            policy_digest(&PlannerPolicy {
                projected_l2: Some(placement),
                ..policy_with(SelectiveL2ResponseModelId::TypedProtocolMomentsV1)
            })
        });
        for (index, digest) in placed.iter().enumerate() {
            assert!(!digests.contains(digest));
            assert!(!placed[..index].contains(digest));
        }
    }

    /// Trusted artifacts are keyed by the policy digest, so a placement's
    /// encoding is frozen.
    #[test]
    fn placement_digests_are_frozen() {
        let hex = |levels| {
            policy_digest(&PlannerPolicy {
                projected_l2: Some(ProjectedL2Placement {
                    levels,
                    outer_opening_ring_dims: &[64],
                    opening_basis_range: (3, 6),
                }),
                ..policy_with(SelectiveL2ResponseModelId::TypedProtocolMomentsV1)
            })
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>()
        };
        let at = |response_digits| ProjectedL2Levels::At {
            fold_level: 2,
            response_digits,
        };
        assert_eq!(
            hex(at(ProjectedResponseDigits::DigitNorm {
                fold_digits: 2,
                log_basis: 8,
            })),
            "5a6a396cfe1e8b222633984e2e55776233049fc5a67aed9bab970570b20450a3"
        );
        assert_eq!(
            hex(at(ProjectedResponseDigits::Direct)),
            "8af1a241d63e9f0744c904c89b4daf17909be4d401b6ffd5339b344e8c626612"
        );
        assert_eq!(
            hex(ProjectedL2Levels::Full),
            "19dca663a5e0cb4c7f25bdfa3a068ecc280072b61e0daab7ce389101e852d902"
        );
        assert_eq!(
            hex(ProjectedL2Levels::Guided),
            "7309e7e81f5eb43b414cf375d0724fd4eb31413db284b343643ac25fb60df720"
        );
        assert_eq!(
            hex(ProjectedL2Levels::Every),
            "0457a0bc690ec0abfedcf6845ef4c880c66ac9f1497e998b984474b573588e2a"
        );
    }

    #[test]
    fn current_selection_objectives_do_not_reuse_retired_identity_tags() {
        assert_eq!(
            SelectionPolicyId::MinFirstDirectSetupThenExactProofAndWorkV5.tag(),
            14
        );
        assert_eq!(
            SelectionPolicyId::MinPaddedSetupEnvelopeThenFirstDirectThenExactProofAndWorkV6.tag(),
            15
        );
        assert!(!(1..=13)
            .contains(&SelectionPolicyId::MinFirstDirectSetupThenExactProofAndWorkV5.tag()));
        assert!(!(1..=13).contains(
            &SelectionPolicyId::MinPaddedSetupEnvelopeThenFirstDirectThenExactProofAndWorkV6.tag()
        ));
    }
}
