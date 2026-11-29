use super::*;
use akita_params::transcript_grinding::selected::{
    physical_roles, PricingRequest, BACKEND_ROLE_BASE,
};
fn request(copy: u8, index: u16) -> PricingRequest<'static> {
    let row = &physical_roles()[usize::from(index)];
    PricingRequest {
        copy,
        physical_index: index,
        global_role: BACKEND_ROLE_BASE + u32::from(index),
        site: row.site(),
        owner: row.owner(),
        debit: row.debit(),
        components: row.components(),
        grind_bits: if copy == 2 { 0 } else { row.protected_bits() },
        work_nonce: 0,
    }
}
#[test]
fn selected_backend_cursor_requires_all_roles_in_order_for_each_copy() {
    for copy in [1, 2] {
        assert!(SelectedPricingCursor::new(copy).unwrap().finish().is_err());
        let mut cursor = SelectedPricingCursor::new(copy).unwrap();
        assert!(cursor.accept(request(copy, 1)).is_err());
        assert_eq!(cursor.next_physical_index(), 0);
        for index in 0..601 {
            let valid = request(copy, index);
            let mut wrong = valid;
            wrong.copy = 3;
            assert!(cursor.accept(wrong).is_err());
            assert_eq!(cursor.next_physical_index(), index);
            let admitted = cursor.accept(valid).unwrap();
            assert_eq!(admitted.copy(), copy);
            assert_eq!(admitted.grind_bits(), valid.grind_bits);
            assert!(cursor.accept(valid).is_err());
        }
        assert_eq!(cursor.next_physical_index(), 601);
        cursor.finish().unwrap();
        let mut missing = SelectedPricingCursor::new(copy).unwrap();
        for index in 0..600 {
            missing.accept(request(copy, index)).unwrap();
        }
        assert!(missing.finish().is_err());
    }
}
