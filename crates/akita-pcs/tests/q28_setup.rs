//! Independent Python hashlib SHAKE256 setup vectors and exact registry tests.
#![cfg(feature = "labinius-trinomial")]
use akita_algebra::ring::trinomial::q28::{Q28Coefficient, Q28Polynomial, MODULUS};
use akita_params::selected_magnetar::*;
use jolt_field::{CanonicalEncoding, Prime128Offset275, Ring};

fn registry(copy: u8) -> SelectedSetupRegistry {
    static SETUP: std::sync::OnceLock<RegisteredSelectedSetup> = std::sync::OnceLock::new();
    let setup = SETUP.get_or_init(|| {
        let context =
            SelectedSetupContext::new(SELECTED_SETUP_SUITE, NORMATIVE_DESCRIPTOR_BYTES, [0; 32])
                .unwrap();
        let start = std::time::Instant::now();
        let setup = context.register().unwrap();
        let cold = start.elapsed();
        let start = std::time::Instant::now();
        let cached = context.clone().register().unwrap();
        let warm = start.elapsed();
        assert_eq!(setup.summary(), cached.summary());
        eprintln!(
            "selected-registration-production: {:?}; cold={cold:?}; warm={warm:?}",
            setup.summary()
        );
        setup
    });
    SelectedSetupRegistry::new(copy, SELECTED_SOURCE_GEOMETRY, setup.clone()).unwrap()
}

fn matrix(copy: u8, position: MatrixPosition) -> AdmittedMatrix {
    let registry = registry(copy);
    let spec = MATRIX_SPECS
        .iter()
        .find(|spec| spec.position == position)
        .unwrap();
    registry
        .admit(
            position,
            MatrixAdmissionRequest {
                copy: registry.copy(),
                position,
                shape: spec.shape,
            },
        )
        .unwrap()
}
#[path = "../../akita-params/src/binary_setup/selected_vectors.rs"]
mod vectors;
use vectors::*;
const LEGACY_ORDINARY_BOUNDARY: [u128; 8] = [
    107051514948190850889510644421090218007,
    184998328854322269290431147045370525828,
    106435586981556860912252090281725442416,
    221267809160623394114920372589082220590,
    137732250800877403314724665720611711918,
    100773542280674277648127344896219405841,
    215044779156053381247992655713546124587,
    32545647683981325121625927807260508210,
];

#[test]
fn written_grammar_typed_vectors_match_and_copies_share_one_registered_setup() {
    for copy in [1, 2] {
        for (row, column, expected) in [(0, 0, ROOT_A_0_0), (5, 4095, ROOT_A_LAST)] {
            let mut stream = matrix(copy, MatrixPosition::RootA)
                .typed_entry(row, column)
                .unwrap();
            let mut values = [0; 8];
            stream.fill_q28(&mut values).unwrap();
            assert_eq!(values, expected);
            assert!(stream.fill_p128(&mut [0]).is_err());
        }
        for (position, row, column, expected) in [
            (MatrixPosition::RootB, 0, 0, ROOT_B_0_0),
            (MatrixPosition::RootB, 1, 155519, ROOT_B_LAST),
            (MatrixPosition::RootD, 0, 0, ROOT_D_0_0),
            (MatrixPosition::RootD, 1, 647, ROOT_D_LAST),
        ] {
            let mut stream = matrix(copy, position).typed_entry(row, column).unwrap();
            let mut values = [0; 8];
            stream.fill_p128(&mut values).unwrap();
            assert_eq!(values, expected);
            assert!(stream.fill_q28(&mut [0]).is_err());
        }
    }
    let mut entry = matrix(1, MatrixPosition::RootA).typed_entry(0, 0).unwrap();
    entry.fill_q28(&mut [0; 648]).unwrap();
    assert!(entry.fill_q28(&mut [0]).is_err());
    assert!(matrix(1, MatrixPosition::RootA).typed_entry(6, 0).is_err());
    assert!(matrix(1, MatrixPosition::RootB)
        .typed_entry(0, 155520)
        .is_err());
}
#[test]
fn ordinary_views_match_written_page_vectors_and_separate_from_legacy_stream() {
    for copy in [1, 2] {
        for spec in MATRIX_SPECS.iter().filter(|s| {
            !matches!(
                s.position,
                MatrixPosition::RootA | MatrixPosition::RootB | MatrixPosition::RootD
            )
        }) {
            let view = matrix(copy, spec.position);
            assert_eq!(view.ordinary_range(0, 8).unwrap(), ORDINARY_FIRST);
            assert_eq!(view.ordinary_range(4092, 8).unwrap(), ORDINARY_BOUNDARY);
            assert!(view
                .ordinary_range(view.coefficient_count().unwrap(), 1)
                .is_err());
            assert!(view.ordinary_range(u64::MAX, 2).is_err());
            assert!(view.typed_entry(0, 0).is_err());
        }
    }
    let view = matrix(1, MatrixPosition::SetupPrefixB);
    assert_eq!(
        view.ordinary_range(40_370_176 - 8, 8).unwrap(),
        ORDINARY_LAST
    );
    let mut legacy = vec![Prime128Offset275::from_u64(0); 8];
    akita_types::derive_public_matrix_range(
        4092,
        &mut legacy,
        &akita_types::AkitaSetupSeed::shake256_paged_v1([0; 32]),
    )
    .unwrap();
    let expected = LEGACY_ORDINARY_BOUNDARY.map(Prime128Offset275::from_u128_reduced);
    assert_ne!(ORDINARY_BOUNDARY, LEGACY_ORDINARY_BOUNDARY);
    assert_eq!(legacy, expected);
    assert!(matrix(1, MatrixPosition::RootA)
        .ordinary_range(0, 1)
        .is_err());
}
#[test]
fn registry_exact_all24_tuple_trace_matches_the_frozen_bundle() {
    let profile: serde_json::Value = serde_json::from_str(PCS_PROFILE_JSON).unwrap();
    let trace: serde_json::Value = serde_json::from_str(MATRIX_INVENTORY_TRACE).unwrap();
    assert_eq!(trace, profile["actual_matrix_inventory"]);
    let rows = trace.as_array().unwrap();
    assert_eq!(rows.len(), MATRIX_SPECS.len());
    for (spec, row) in MATRIX_SPECS.iter().zip(rows) {
        assert_eq!(
            u64::from(spec.shape.degree),
            row["degree"].as_u64().unwrap()
        );
        assert_eq!(u64::from(spec.shape.rank), row["rank"].as_u64().unwrap());
        assert_eq!(spec.shape.width, row["width"].as_u64().unwrap());
        assert_eq!(
            format!("Linf({})", spec.shape.coefficient_bound),
            row["bound"].as_str().unwrap()
        );
        let modulus = if row["modulus"] == "q28" {
            268_433_353
        } else {
            u128::MAX - 274
        };
        assert_eq!(spec.shape.modulus.value(), modulus);
        let position = match row["location"].as_str().unwrap() {
            "binary root D" => MatrixPosition::RootD,
            "binary initial B" => MatrixPosition::RootB,
            "binary initial A" => MatrixPosition::RootA,
            "recursive fold 0 setup prefix A" => MatrixPosition::SetupPrefixA,
            "recursive fold 0 setup prefix B" => MatrixPosition::SetupPrefixB,
            "terminal fold A" => MatrixPosition::TerminalA,
            name => {
                let fold = name.split_whitespace().nth(2).unwrap().parse().unwrap();
                if name.ends_with("group A") {
                    MatrixPosition::FinalA(fold)
                } else if name.ends_with("group B") {
                    MatrixPosition::FinalB(fold)
                } else {
                    MatrixPosition::SharedD(fold)
                }
            }
        };
        assert_eq!(spec.position, position);
        let reg = registry(1);
        let request = MatrixAdmissionRequest {
            copy: SelectedCopy::Protected,
            position,
            shape: spec.shape,
        };
        for field in 0..5 {
            let mut bad = request;
            match field {
                0 => bad.shape.degree += 1,
                1 => bad.shape.rank += 1,
                2 => bad.shape.width += 1,
                3 => bad.shape.coefficient_bound += 1,
                _ => {
                    bad.shape.modulus = if bad.shape.modulus == SelectedModulus::Q28 {
                        SelectedModulus::P128
                    } else {
                        SelectedModulus::Q28
                    }
                }
            };
            assert!(reg.admit(position, bad).is_err());
        }
    }
}
#[test]
fn q28_storage_reuses_existing_signed_scalar_module_map() {
    let components: [[i128; 162]; 4] =
        std::array::from_fn(|a| std::array::from_fn(|j| ((j + 3 * a) % 2) as i128));
    let packed =
        akita_algebra::ring::trinomial::module_map::pack_signed_components(&components).unwrap();
    let poly = Q28Polynomial::from_centered(packed.map(|c| c as i32)).unwrap();
    let recovered = akita_algebra::ring::trinomial::module_map::unpack_signed_components(
        &poly.centered().map(i128::from),
    )
    .unwrap();
    assert_eq!(components, recovered);
    assert!(Q28Coefficient::from_bytes(MODULUS.to_le_bytes()).is_err());
}

#[test]
fn real_q_rejection_preserves_the_python_power_basis_sequence() {
    let [row, column, coefficient] = ROOT_A_REJECTION_LOCATION;
    assert!(coefficient >= 2 && coefficient + 2 < 648);
    assert!(u64::from(ROOT_A_REJECTED_AND_ACCEPTED_WORDS[0]) >= 4_294_933_648);
    assert!(u64::from(ROOT_A_REJECTED_AND_ACCEPTED_WORDS[1]) < 4_294_933_648);
    for copy in [1, 2] {
        let mut entry = matrix(copy, MatrixPosition::RootA)
            .typed_entry(row, u64::from(column))
            .unwrap();
        let mut prefix = vec![0; coefficient as usize + 3];
        entry.fill_q28(&mut prefix).unwrap();
        assert_eq!(
            &prefix[coefficient as usize - 2..],
            &ROOT_A_REJECTION_WINDOW
        );
    }
}
