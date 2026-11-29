use super::*;
use akita_params::binary_setup::BinaryFieldProfile;
use akita_types::binary_source::{BinaryIndexMap, BinarySourceDescriptor};

fn carrier() -> akita_params::GroupCommitPhaseParams {
    use akita_params::sis::{
        sis_table_key_for_linf_bound, InnerCommitMatrixParams, OuterCommitMatrixParams,
        SisMatrixRole, SisTableDigest, DEFAULT_SIS_SECURITY_POLICY,
    };
    use akita_params::{
        BlockGeometry, CommitmentSliceCount, CommitmentSliceGeometry, GadgetDigits,
        GroupCommitPhaseParams, PolynomialGroupLayout, RoleParams, SisModulusProfileId,
    };
    let key = |role, degree| {
        sis_table_key_for_linf_bound(
            DEFAULT_SIS_SECURITY_POLICY,
            SisTableDigest::CURRENT,
            SisModulusProfileId::Q64Offset59,
            role,
            degree,
            8,
        )
        .unwrap()
    };
    let inner =
        InnerCommitMatrixParams::try_new_with_min_rank(key(SisMatrixRole::Inner, 128), 2).unwrap();
    let geometry = CommitmentSliceGeometry::try_new(
        CommitmentSliceCount::ONE,
        4,
        1,
        inner.output_rank(),
        22,
        128,
        64,
    )
    .unwrap();
    let outer = OuterCommitMatrixParams::try_new_with_min_rank(
        key(SisMatrixRole::Outer, 64),
        geometry.physical_input_width(),
    )
    .unwrap();
    GroupCommitPhaseParams {
        version: GroupCommitPhaseParams::VERSION,
        group: PolynomialGroupLayout::singleton(10),
        blocks: BlockGeometry::new(8, 2, 4),
        outer_slice_count: CommitmentSliceCount::ONE,
        inner: RoleParams::new(GadgetDigits::new(3, 1), inner),
        outer: RoleParams::new(GadgetDigits::new(3, 22), outer),
    }
}

fn manifest(padded: usize) -> BinaryCommittedGroupManifest {
    let index = BinaryIndexMap::new(128, padded, padded, 2).unwrap();
    let profiles =
        BinaryCommittedGroupManifest::profiles_for_field(&index, 1, 0, BinaryFieldProfile::P64)
            .unwrap();
    let descriptor = BinarySourceDescriptor::new(index, vec![[1; 32]], profiles).unwrap();
    BinaryCommittedGroupManifest::with_field_profile(
        descriptor,
        0,
        &carrier(),
        BinaryFieldProfile::P64,
    )
    .unwrap()
}

#[test]
fn public_a_is_reused_only_for_the_same_seed_label_and_width() {
    let cache = BinaryPublicACache::default();
    let (seed, other_seed) = ([41; 32], [42; 32]);
    let (narrow, wide) = (manifest(8), manifest(16));
    let first = cache.get_or_derive(&seed, &narrow).unwrap();
    assert_eq!(*first.matrix, binary_root_matrix(&seed, &narrow).unwrap());
    // A hit shares the derived storage.
    let hit = cache.get_or_derive(&seed, &narrow).unwrap();
    assert!(Arc::ptr_eq(&first, &hit));
    // A new width or seed is a different A; it replaces the single entry.
    let widened = cache.get_or_derive(&seed, &wide).unwrap();
    assert!(!Arc::ptr_eq(&first, &widened));
    assert_eq!(*widened.matrix, binary_root_matrix(&seed, &wide).unwrap());
    let reseeded = cache.get_or_derive(&other_seed, &wide).unwrap();
    assert!(!Arc::ptr_eq(&widened, &reseeded));
    assert_eq!(
        *reseeded.matrix,
        binary_root_matrix(&other_seed, &wide).unwrap()
    );
    let again = cache.get_or_derive(&seed, &narrow).unwrap();
    assert!(!Arc::ptr_eq(&first, &again));
    assert_eq!(first.matrix, again.matrix);
    // The cached limb form commits exactly like a fresh preparation.
    let rows = again.matrix[0].len();
    let fresh = prepare_public_a(narrow.a_rank(), rows, &again.matrix).unwrap();
    let carriers = (0..8u128)
        .map(|i| i.wrapping_mul(0x9e37_79b9_7f4a_7c15_f39c_c060_5ced_c834))
        .collect::<Vec<_>>();
    assert_eq!(
        image_hint_prepared(narrow.descriptor(), &again.prepared, &carriers).unwrap(),
        image_hint_prepared(narrow.descriptor(), &fresh, &carriers).unwrap()
    );
}

/// The image hint read in runs of kernel columns from a compact source is the
/// image hint of the whole kernel order, with the same carrier digest.
#[test]
fn streamed_image_hint_matches_the_whole_kernel_order() {
    let cache = BinaryPublicACache::default();
    let seed = [41; 32];
    for padded in [8, 16] {
        let manifest = manifest(padded);
        let public_a = cache.get_or_derive(&seed, &manifest).unwrap();
        let carriers = vec![(0..padded as u128)
            .map(|i| (i + 3).wrapping_mul(0x9e37_79b9_7f4a_7c15_f39c_c060_5ced_c834))
            .collect::<Vec<_>>()];
        let whole =
            import::packed_kernel_carriers(manifest.descriptor(), carriers.as_slice()).unwrap();
        let (images, digest) = image_hint_streamed(
            manifest.descriptor(),
            &public_a.prepared,
            carriers.as_slice(),
        )
        .unwrap();
        assert_eq!(
            images,
            image_hint_prepared(manifest.descriptor(), &public_a.prepared, &whole.carriers)
                .unwrap()
        );
        assert_eq!(digest, whole.digest);
    }
}
