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
    assert_eq!(&bytes[..8], b"AKZKMD02");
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
    let other_cut = AkitaZkConfig::new(2, 7, 80, 128).unwrap();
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
    let other_alpha = AkitaZkConfig::new(3, 7, 81, 128).unwrap();
    assert!(
        AkitaZkScheduleManifest::from_artifact_bytes::<crate::Q128Profile>(
            &bytes,
            &[6; 32].into(),
            [5; 32],
            other_alpha,
        )
        .is_err()
    );
    let other_config = AkitaZkConfig::new(2, 8, 80, 256).unwrap();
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
    for index in [0, 8, 12, 16, 48, 80, 84, 85] {
        let mut edited = bytes.clone();
        edited[index] ^= 0xff;
        assert!(decode(&edited).is_err(), "mutated byte {index}");
    }
    for len in [0, 4, 84, bytes.len() - 1] {
        assert!(decode(&bytes[..len]).is_err(), "truncated to {len} bytes");
    }
    assert!(decode(&vec![0; MAX_ZK_MANIFEST_BYTES + 1]).is_err());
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
fn manifest_v3_transport_binds_sampler_mode_and_rejects_cross_mode() {
    use akita_params::zk::{AkitaZkConfig, SigmaSamplerMode};

    let seed = AkitaSetupSeed::shake256_paged_v1([0x44; 32]);
    let policy = [0x55; 32];
    let rej_cfg = AkitaZkConfig::new(3, 7, 32, 256).unwrap();
    let tr_cfg =
        AkitaZkConfig::new_with_sampler(3, 7, 32, 256, SigmaSamplerMode::TransportMod5).unwrap();
    let mut opening_catalogs = BTreeMap::new();
    opening_catalogs.insert("bounded".to_owned(), [0x11; 32]);
    let tail = ZkTailManifestEntry {
        opening_row_digest: ScheduleRowDigest::from_bytes([0x22; 32]),
        pad_layout_digest: [0x33; 32],
        nu_z: 21,
        nu_aux: 20,
        required_stream_len: 1024,
        tail_digest: [0x66; 32],
    };

    let rej_manifest = AkitaZkScheduleManifest::new::<crate::Q128Profile>(
        policy,
        &seed,
        rej_cfg,
        opening_catalogs.clone(),
        [0x77; 32],
        [0x88; 32],
        vec![tail.clone()],
    )
    .unwrap();
    let rej_bytes = rej_manifest.to_artifact_bytes().unwrap();
    assert_eq!(&rej_bytes[..8], b"AKZKMD02");

    let tr_manifest = AkitaZkScheduleManifest::new::<crate::Q128Profile>(
        policy,
        &seed,
        tr_cfg,
        opening_catalogs,
        [0x77; 32],
        [0x88; 32],
        vec![tail],
    )
    .unwrap();
    let tr_bytes = tr_manifest.to_artifact_bytes().unwrap();
    assert_eq!(&tr_bytes[..8], b"AKZKMD03");

    // Same-mode decode succeeds; cross-mode decode fails in both directions.
    assert!(
        AkitaZkScheduleManifest::from_artifact_bytes::<crate::Q128Profile>(
            &rej_bytes, &seed, policy, rej_cfg
        )
        .is_ok()
    );
    assert!(
        AkitaZkScheduleManifest::from_artifact_bytes::<crate::Q128Profile>(
            &tr_bytes, &seed, policy, tr_cfg
        )
        .is_ok()
    );
    assert!(
        AkitaZkScheduleManifest::from_artifact_bytes::<crate::Q128Profile>(
            &rej_bytes, &seed, policy, tr_cfg
        )
        .is_err()
    );
    assert!(
        AkitaZkScheduleManifest::from_artifact_bytes::<crate::Q128Profile>(
            &tr_bytes, &seed, policy, rej_cfg
        )
        .is_err()
    );
}
