//! Private constructor coverage without a public generic test/admission API.
use super::*;
#[test]
fn selected_actual_resource_request_bounds_keep_seven_resources() {
    let (plan, layout) =
        akita_params::layout::selected_response::continuation_resource_plan().unwrap();
    let first = FoldExecutionRequirements::new(&plan, &layout, 0).unwrap();
    assert_eq!(first.level(), 0);
    assert!(!first.is_terminal());
    let terminal = FoldExecutionRequirements::new(&plan, &layout, 6).unwrap();
    assert_eq!(terminal.level(), 6);
    assert!(terminal.is_terminal());
    assert!(FoldExecutionRequirements::new(&plan, &layout, 7).is_err());
}
