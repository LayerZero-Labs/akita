use super::*;

fn fixture() -> AkitaZkScheduleManifest {
    let entry = |i| ZkTailManifestEntry {
        opening_row_digest: ScheduleRowDigest::from_bytes([i; 32]),
        pad_layout_digest: [3; 32],
        nu_z: 16,
        nu_aux: 20,
        required_stream_len: 262_144,
        tail_digest: [4; 32],
    };
    AkitaZkScheduleManifest::new::<crate::Q128Profile>(
        [5; 32],
        &[6; 32].into(),
        AkitaZkConfig::DEFAULT,
        BTreeMap::from([("first".into(), [7; 32]), ("other".into(), [8; 32])]),
        [9; 32],
        [10; 32],
        vec![entry(2), entry(1)],
    )
    .unwrap()
}

fn decode(bytes: &[u8]) -> Result<AkitaZkScheduleManifest, AkitaError> {
    AkitaZkScheduleManifest::from_artifact_bytes::<crate::Q128Profile>(
        bytes,
        &[6; 32].into(),
        [5; 32],
        AkitaZkConfig::DEFAULT,
    )
}

#[test]
fn canonical_roundtrip_and_setup_binding() {
    let original = fixture();
    let bytes = original.to_artifact_bytes().unwrap();
    assert_eq!(&bytes[..8], b"AKZKMD03");
    assert_eq!(decode(&bytes).unwrap(), original);
    assert!(
        AkitaZkScheduleManifest::from_artifact_bytes::<crate::Q128Profile>(
            &bytes,
            &[42; 32].into(),
            [5; 32],
            AkitaZkConfig::DEFAULT,
        )
        .is_err()
    );
    assert!(
        AkitaZkScheduleManifest::from_artifact_bytes::<crate::Q128Profile>(
            &bytes,
            &[6; 32].into(),
            [42; 32],
            AkitaZkConfig::DEFAULT,
        )
        .is_err()
    );
    // The caller may request another cut level of the same configuration.
    let other_cut = AkitaZkConfig::new(2, 7, 128).unwrap();
    assert_ne!(other_cut.cut_level(), AkitaZkConfig::DEFAULT.cut_level());
    assert_eq!(
        AkitaZkScheduleManifest::from_artifact_bytes::<crate::Q128Profile>(
            &bytes,
            &[6; 32].into(),
            [5; 32],
            other_cut,
        )
        .unwrap()
        .zk_config,
        AkitaZkConfig::DEFAULT
    );
    let other_digits = AkitaZkConfig::new(3, 8, 128).unwrap();
    assert!(
        AkitaZkScheduleManifest::from_artifact_bytes::<crate::Q128Profile>(
            &bytes,
            &[6; 32].into(),
            [5; 32],
            other_digits,
        )
        .is_err()
    );
    let other_config = AkitaZkConfig::new(2, 8, 256).unwrap();
    assert!(
        AkitaZkScheduleManifest::from_artifact_bytes::<crate::Q128Profile>(
            &bytes,
            &[6; 32].into(),
            [5; 32],
            other_config,
        )
        .is_err()
    );
}

#[test]
fn rejects_each_unsupported_header_and_truncation() {
    let bytes = fixture().to_artifact_bytes().unwrap();
    for index in [0, 8, 12, 16, 48, 80, 84, 85, 89, 93] {
        let mut edited = bytes.clone();
        edited[index] ^= 0xff;
        assert!(decode(&edited).is_err(), "mutated byte {index}");
    }
    for len in 0..bytes.len() {
        assert!(decode(&bytes[..len]).is_err(), "truncated to {len} bytes");
    }
    assert!(matches!(
        decode(&vec![0; MAX_ZK_MANIFEST_BYTES + 1]),
        Err(AkitaError::InvalidSetup(reason)) if reason.contains("byte limit")
    ));
}

#[test]
fn rejects_unknown_fields_and_noncanonical_catalog_or_tail_order() {
    let bytes = fixture().to_artifact_bytes().unwrap();
    let mut extra = bytes.clone();
    extra.extend(b"unexpected");
    assert!(decode(&extra).is_err());

    let first = bytes.windows(5).position(|w| w == b"first").unwrap();
    let other = bytes.windows(5).position(|w| w == b"other").unwrap();
    let mut reordered = bytes.clone();
    reordered[first..first + 5].copy_from_slice(b"other");
    reordered[other..other + 5].copy_from_slice(b"first");
    assert!(decode(&reordered).is_err());
    reordered[other..other + 5].copy_from_slice(b"other");
    assert!(decode(&reordered).is_err());

    let start = bytes.len() - 2 * TAIL_BYTES;
    let mut reordered = bytes.clone();
    reordered[start..].rotate_left(TAIL_BYTES);
    assert!(decode(&reordered).is_err());
    reordered[start + TAIL_BYTES..].copy_from_slice(&bytes[start + TAIL_BYTES..]);
    assert!(decode(&reordered).is_err());
}

#[test]
fn q64_manifest_requires_the_expected_claim_profile() {
    let mut manifest = fixture();
    manifest.modulus_profile = SisModulusProfileId::Q64Offset59;
    let bytes = manifest.to_artifact_bytes().unwrap();
    assert!(decode(&bytes).is_err());
    let decoded = AkitaZkScheduleManifest::from_artifact_bytes::<crate::Q64Ext2Profile>(
        &bytes,
        &[6; 32].into(),
        [5; 32],
        AkitaZkConfig::DEFAULT,
    )
    .unwrap();
    assert_eq!(decoded, manifest);
}

#[test]
fn rejects_impossible_counts_key_lengths_and_tail_dimensions() {
    let bytes = fixture().to_artifact_bytes().unwrap();
    let first_key = bytes.windows(5).position(|w| w == b"first").unwrap();
    let first_tail = bytes.len() - 2 * TAIL_BYTES;
    for offset in [first_key - 6, first_tail - 4] {
        let mut changed = bytes.clone();
        changed[offset..offset + 4].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(matches!(decode(&changed), Err(AkitaError::InvalidSetup(_))));
    }
    for len in [0, MAX_KEY_BYTES as u16 + 1, u16::MAX] {
        let mut changed = bytes.clone();
        changed[first_key - 2..first_key].copy_from_slice(&len.to_le_bytes());
        assert!(decode(&changed).is_err());
    }
    // The two 32-byte digests precede nu_z, nu_aux and the stream length.
    for offset in [64, 72, 80] {
        let start = first_tail + offset;
        let mut changed = bytes.clone();
        changed[start..start + 8].fill(0);
        assert!(decode(&changed).is_err());
    }
}

#[test]
fn tail_digest_binds_completion_mode_row_and_prefix() {
    use crate::{PadCommitmentParams, SigmaParams, TailMatrixMode};
    use akita_params::zk::{AkitaZkL2Input, AkitaZkL2Plan};
    use akita_params::OpeningScheduleSelection;
    use jolt_zk::masking::PadLayout;

    let layout = PadLayout::new(8, 0).unwrap();
    let plan = AkitaZkL2Plan::select(&AkitaZkL2Input {
        modulus: SisModulusProfileId::Q128Offset6A23801F,
        claim_extension_degree: 1,
        ring_dimension: Some(256),
        residual_witness_len: 1024,
        residual_witness_abs_bound: 8,
        residual_block_count: 1,
        residual_block_cells: 1024,
        min_inner_rows: 256,
        outer_slices: 1,
        outer_digits: 32,
        outer_digit_abs_bound: 8,
        pad_cells: 2048 + 256,
        operand_pad_cells: 0,
        projection_honest_abort_bits: 129,
    })
    .unwrap();
    let pad = PadCommitmentParams::from_l2_plan(&plan, &layout).unwrap();
    let sigma = SigmaParams::from_l2_plan(&plan).unwrap();
    let digest = |mode| {
        compute_zk_tail_digest(
            &plan,
            &pad,
            &sigma,
            2048,
            plan.projection().nu_z() as usize,
            20,
            1 << 18,
            mode,
        )
    };
    let offload = |row, prefix_len| TailMatrixMode::Offload {
        selection: OpeningScheduleSelection {
            row_digest: ScheduleRowDigest::from_bytes([row; 32]),
        },
        prefix_len,
    };
    let selected = digest(offload(1, 1 << 18));
    assert_ne!(selected, digest(TailMatrixMode::Direct));
    assert_ne!(selected, digest(offload(2, 1 << 18)));
    assert_ne!(selected, digest(offload(1, 1 << 19)));
}
