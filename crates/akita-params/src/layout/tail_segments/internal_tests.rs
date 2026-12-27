use super::*;
use crate::test_fixtures::test_lp;

#[test]
fn terminal_response_z_budget_uses_golomb_rate_not_packed_digit_width() {
    let lp = test_lp();
    let cap = 31;
    let terminal = crate::TerminalFoldParams::from_expanded_group(lp);
    let layout = TerminalResponseShape::derive(
        &terminal,
        cap,
        crate::TerminalResponsePolicyId::I16CellsScaleRiceV1,
    )
    .unwrap()
    .layout;
    let z_bytes = layout.z_payload_bytes();
    let group = layout.groups[0];
    assert_eq!(z_bytes, z_payload_budget_from_cap(group.z_coords, cap));
}

#[test]
fn i32_cells_are_refused_on_a_linf_route_and_beside_a_linf_cap() {
    let mut terminal = crate::TerminalFoldParams::from_expanded_group(test_lp());
    assert!(matches!(
        terminal.inner.matrix.security_route(),
        crate::sis::InnerCommitSecurityRoute::Linf(_)
    ));
    terminal.response_shape = TerminalResponseShape::derive(
        &terminal,
        31,
        crate::TerminalResponsePolicyId::I16CellsScaleRiceV1,
    )
    .unwrap();
    let i32_cells = TerminalCoeffWidth::I32 { x_term: 40_000 };
    for z_linf_cap in [Some(31), None] {
        let mut wide = terminal.clone();
        let group = &mut wide.response_shape.layout.groups[0];
        group.coeff_width = i32_cells;
        group.z_linf_cap = z_linf_cap;
        let refusal = wide.validate_terminal_coeff_width();
        if cfg!(feature = "projected-l2") {
            assert!(matches!(refusal, Err(AkitaError::InvalidSetup(_))));
        } else {
            assert!(matches!(refusal, Err(AkitaError::UnsupportedSchedule(_))));
        }
    }

    let mut layout = terminal.response_shape.layout;
    layout.groups[0].coeff_width = i32_cells;
    assert!(layout.check().is_err());
    layout.groups[0].z_linf_cap = None;
    assert_eq!(layout.check().is_ok(), cfg!(feature = "projected-l2"));
    for x_term in [i16::MAX as u128, crate::TERMINAL_I32_CELL_LIMIT + 1] {
        layout.groups[0].coeff_width = TerminalCoeffWidth::I32 { x_term };
        assert!(layout.check().is_err());
    }
}
