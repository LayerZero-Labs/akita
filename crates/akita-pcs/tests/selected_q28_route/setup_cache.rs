//! Actual selected setup cache provisioning, not a completed PCS proof.
use akita_cpu_backend::native_root::CpuSelectedSetup;
use akita_params::selected_magnetar::{MatrixPosition, SelectedCopy};
use jolt_field::{Prime128Offset275 as P, Ring};

#[test]
fn actual_admitted_prefix_b_and_terminal_cache_bind_full_material() {
    let material = super::carrier::material();
    let setup = CpuSelectedSetup::prepare(material.clone()).unwrap();
    assert_eq!(
        setup.setup_commitment_bytes(),
        include_bytes!(
            "../../../../specs/magnetar-selected/transcript-vectors/selected-actual-setup-b-v1.bin"
        )
    );
    let fixture = include_bytes!(
        "../../../../specs/magnetar-selected/transcript-vectors/trusted-headers/header-0.bin"
    );
    let bare = super::carrier::CarrierComponentChannel::from_header(1, [0; 2048], fixture.to_vec());
    assert!(setup.bind_context(&bare).is_err());
    let mut header = fixture.to_vec();
    let len = header.len();
    header[len - 4096..].copy_from_slice(setup.setup_commitment_bytes());
    for copy in [1, 2] {
        let channel =
            super::carrier::CarrierComponentChannel::from_header(copy, [0; 2048], header.clone());
        let bound = setup.bind_context(&channel).unwrap();
        assert_eq!(bound.setup_commitment(), setup.setup_commitment_bytes());
    }
    header[len - 1] ^= 1;
    assert!(setup
        .bind_context(&super::carrier::CarrierComponentChannel::from_header(
            1, [0; 2048], header
        ))
        .is_err());
    let mut z = vec![[0i16; 64]; 1024];
    z[0][0] = i16::MIN;
    z[1023][63] = i16::MAX;
    let product = setup.terminal_product(&z).unwrap();
    assert_eq!(product.len(), 17);
    let matrix = material
        .matrix(SelectedCopy::Protected, MatrixPosition::TerminalA)
        .unwrap();
    for (row, actual) in product.iter().enumerate() {
        let first = matrix.ordinary_range((row * 1024 * 64) as u64, 64).unwrap();
        let last = matrix
            .ordinary_range(((row * 1024 + 1023) * 64) as u64, 64)
            .unwrap();
        let mut expected = [P::from_u64(0); 64];
        for k in 0..64 {
            expected[k] += P::from_u128(first[k]) * P::from_i64(-32768);
            let target = k + 63;
            let value = P::from_u128(last[k]) * P::from_i64(32767);
            if target < 64 {
                expected[target] += value;
            } else {
                expected[target - 64] -= value;
            }
        }
        assert_eq!(actual.coefficients(), &expected);
    }
    assert!(setup.terminal_product(&z[..1023]).is_err());
    println!(
        "selected-actual-setupB-hex:{}",
        setup
            .setup_commitment_bytes()
            .iter()
            .map(|x| format!("{x:02x}"))
            .collect::<String>()
    );
}
