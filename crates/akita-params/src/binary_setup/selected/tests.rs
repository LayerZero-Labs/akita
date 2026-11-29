use super::*;
use crate::selected_magnetar::*;
use std::time::Instant;
#[path = "../selected_vectors.rs"]
mod vectors;

fn context() -> SelectedSetupContext {
    SelectedSetupContext::new(SELECTED_SETUP_SUITE, NORMATIVE_DESCRIPTOR_BYTES, [0; 32]).unwrap()
}
fn registered() -> &'static RegisteredSelectedSetup {
    static VALUE: OnceLock<RegisteredSelectedSetup> = OnceLock::new();
    VALUE.get_or_init(|| {
        let context = context();
        let start = Instant::now();
        let setup = context.register().unwrap();
        let cold = start.elapsed();
        let start = Instant::now();
        let warm = context.clone().register().unwrap();
        let warm_time = start.elapsed();
        assert!(Arc::ptr_eq(&setup.context.inner, &warm.context.inner));
        assert_eq!(setup.summary, warm.summary);
        eprintln!(
            "selected-registration: {:?}; cold={cold:?}; warm={warm_time:?}",
            setup.summary
        );
        setup
    })
}
#[test]
fn full_registered_scan_and_cached_outcome_cover_every_distinct_coefficient() {
    let setup = registered();
    assert_eq!(setup.summary.distinct_coefficients, 76_284_928);
    assert_eq!(setup.summary.xof_inputs, 346_768);
    // Concrete SHAKE regression only. Production registration must accept ANY
    // full cap-success pattern in the ideal ROM, not require this reject count.
    assert_eq!(setup.summary.raw_bytes, 1_029_456_380);
    assert!(setup.context.inner.validation.get().unwrap().is_ok());
    assert_eq!(setup.context.prefix_bytes(), 162_939);
}
#[test]
fn full_input_comparison_precedes_state_and_cache_creation() {
    let _already_valid = registered();
    for index in [
        0,
        NORMATIVE_DESCRIPTOR_BYTES.len() / 2,
        NORMATIVE_DESCRIPTOR_BYTES.len() - 1,
    ] {
        let mut changed = NORMATIVE_DESCRIPTOR_BYTES.to_vec();
        changed[index] ^= 1;
        assert!(SelectedSetupContext::new(SELECTED_SETUP_SUITE, &changed, [0; 32]).is_err());
    }
    for bad in [
        b"".as_slice(),
        SOURCE_DESCRIPTOR_SHA256.as_bytes(),
        &NORMATIVE_DESCRIPTOR_BYTES[..NORMATIVE_DESCRIPTOR_BYTES.len() - 1],
        PCS_DESCRIPTOR_JSON.as_bytes(),
    ] {
        assert!(SelectedSetupContext::new(SELECTED_SETUP_SUITE, bad, [0; 32]).is_err());
    }
    let mut appended = NORMATIVE_DESCRIPTOR_BYTES.to_vec();
    appended.push(b' ');
    assert!(SelectedSetupContext::new(SELECTED_SETUP_SUITE, &appended, [0; 32]).is_err());
    assert!(SelectedSetupContext::new(
        b"magnetar/akita/full-prefix-shake256/v1",
        NORMATIVE_DESCRIPTOR_BYTES,
        [0; 32]
    )
    .is_err());
    assert!(
        SelectedSetupContext::new(SELECTED_SETUP_SUITE, NORMATIVE_DESCRIPTOR_BYTES, [1; 32])
            .is_err()
    );
}
#[test]
fn written_grammar_raw_bytes_and_address_fields_match_independent_python() {
    let ctx = context();
    let cases = [
        (
            Address::Typed(MATRIX_SPECS[2], 0, 0),
            &vectors::RAW_ROOT_A_0_0,
            &vectors::ADDRESS_ROOT_A_0_0[..],
        ),
        (
            Address::Typed(MATRIX_SPECS[2], 5, 4095),
            &vectors::RAW_ROOT_A_LAST,
            &vectors::ADDRESS_ROOT_A_LAST[..],
        ),
        (
            Address::Typed(MATRIX_SPECS[1], 0, 0),
            &vectors::RAW_ROOT_B_0_0,
            &vectors::ADDRESS_ROOT_B_0_0[..],
        ),
        (
            Address::Typed(MATRIX_SPECS[1], 1, 155519),
            &vectors::RAW_ROOT_B_LAST,
            &vectors::ADDRESS_ROOT_B_LAST[..],
        ),
        (
            Address::Typed(MATRIX_SPECS[0], 0, 0),
            &vectors::RAW_ROOT_D_0_0,
            &vectors::ADDRESS_ROOT_D_0_0[..],
        ),
        (
            Address::Typed(MATRIX_SPECS[0], 1, 647),
            &vectors::RAW_ROOT_D_LAST,
            &vectors::ADDRESS_ROOT_D_LAST[..],
        ),
        (
            Address::Ordinary(0),
            &vectors::RAW_PAGE_0,
            &vectors::ADDRESS_PAGE_0[..],
        ),
        (
            Address::Ordinary(1),
            &vectors::RAW_PAGE_1,
            &vectors::ADDRESS_PAGE_1[..],
        ),
        (
            Address::Ordinary(9855),
            &vectors::RAW_PAGE_LAST,
            &vectors::ADDRESS_PAGE_LAST[..],
        ),
    ];
    for (address, expected, payload) in cases {
        assert_eq!(address.encode().unwrap().1, payload);
        let mut reader = ctx.reader(address).unwrap().0;
        let mut observed = [0; 64];
        reader.read(&mut observed).unwrap();
        assert_eq!(&observed, expected);
        let mut clone = reader.clone();
        let mut a = [0; 17];
        let mut b = [0; 17];
        reader.read(&mut a).unwrap();
        clone.read(&mut b).unwrap();
        assert_eq!(a, b);
        assert_eq!(ctx.prefix_bytes(), 162_939);
    }
    let mut raw = ctx.inner.prefix.clone();
    let (role, payload, _, _) = Address::Ordinary(0).encode().unwrap();
    raw.absorb(Record::new(RecordTag::Prover, role, 0, &payload).unwrap())
        .unwrap();
    let mut reader = raw.reader(3).unwrap();
    let mut unchanged = [9; 4];
    assert!(reader.read(&mut unchanged).is_err());
    assert_eq!(unchanged, [9; 4]);
    assert_eq!(reader.remaining(), 3);
    assert!(Address::Ordinary(9856).encode().is_err());
}
#[test]
fn registry_requires_registered_context_and_rejects_all_shape_copy_position_mutations() {
    for copy in [1, 2] {
        let reg = SelectedSetupRegistry::new(copy, SELECTED_SOURCE_GEOMETRY, registered().clone())
            .unwrap();
        for spec in MATRIX_SPECS {
            let request = MatrixAdmissionRequest {
                copy: reg.copy(),
                position: spec.position,
                shape: spec.shape,
            };
            let admitted = reg.admit(spec.position, request).unwrap();
            assert!(Arc::ptr_eq(
                &admitted.registration().context.inner,
                &registered().context.inner
            ));
            assert!(admitted.coefficient_index(spec.shape.rank, 0, 0).is_err());
            assert!(admitted.coefficient_index(0, spec.shape.width, 0).is_err());
            assert!(admitted.coefficient_index(0, 0, spec.shape.degree).is_err());
            for field in 0..6 {
                let mut bad = request;
                match field {
                    0 => bad.shape.degree += 1,
                    1 => bad.shape.rank += 1,
                    2 => bad.shape.width += 1,
                    3 => bad.shape.coefficient_bound += 1,
                    4 => {
                        bad.shape.modulus = if spec.shape.modulus == SelectedModulus::Q28 {
                            SelectedModulus::P128
                        } else {
                            SelectedModulus::Q28
                        }
                    }
                    _ => {
                        bad.copy = if copy == 1 {
                            SelectedCopy::Second
                        } else {
                            SelectedCopy::Protected
                        }
                    }
                }
                assert!(reg.admit(spec.position, bad).is_err());
            }
        }
        let bad = MatrixAdmissionRequest {
            copy: reg.copy(),
            position: MatrixPosition::FinalA(3),
            shape: MATRIX_SPECS[11].shape,
        };
        assert!(reg.admit(MatrixPosition::FinalA(2), bad).is_err());
    }
    for copy in [0, 3, 255] {
        assert!(
            SelectedSetupRegistry::new(copy, SELECTED_SOURCE_GEOMETRY, registered().clone())
                .is_err()
        );
    }
    for axis in 0..4 {
        let mut geometry = SELECTED_SOURCE_GEOMETRY;
        match axis {
            0 => geometry.carriers += 1,
            1 => geometry.columns = 128,
            2 => geometry.word_bits = 64,
            _ => geometry.prime_planes = 1,
        }
        assert!(SelectedSetupRegistry::new(1, geometry, registered().clone()).is_err());
    }
}

/// Private deterministic injected tape. Its once-cell/result NEVER becomes a
/// RegisteredSelectedSetup and cannot touch any production context's cache.
struct ScriptTape {
    word: u64,
    budget: u64,
    draws: u64,
    last: u64,
    rejects: u64,
    threshold: u128,
    accepted: u128,
}
impl Tape for ScriptTape {
    fn read(&mut self, output: &mut [u8]) -> Result<(), AkitaError> {
        if output.len() as u64 != self.word || self.budget < self.word {
            return Err(invalid("scripted tape end"));
        }
        let value = if self.draws >= self.last && self.draws - self.last < self.rejects {
            self.threshold
        } else {
            self.accepted
        };
        output.copy_from_slice(&value.to_le_bytes()[..self.word as usize]);
        self.draws += 1;
        self.budget -= self.word;
        Ok(())
    }
    fn remaining(&self) -> u64 {
        self.budget
    }
}
#[test]
fn last_a_b_d_and_ordinary_caps_fail_whole_registration_and_cache_failure() {
    let real = registered();
    let targets = [
        Address::Typed(MATRIX_SPECS[2], 5, 4095),
        Address::Typed(MATRIX_SPECS[1], 1, 155519),
        Address::Typed(MATRIX_SPECS[0], 1, 647),
        Address::Ordinary(9855),
    ];
    for target in targets {
        for rejects in [255, 256] {
            let injected_cache = OnceLock::new();
            let outcome = completed_validation(&injected_cache, || {
                scan_all(|address| {
                    let (_, _, modulus, count) = address.encode()?;
                    let word = if modulus == SelectedModulus::Q28 {
                        4
                    } else {
                        16
                    };
                    let budget = count * ATTEMPTS * word;
                    let threshold = if modulus == SelectedModulus::Q28 {
                        decoder::Q_THRESHOLD
                    } else {
                        modulus.value()
                    };
                    let tape = ScriptTape {
                        word,
                        budget,
                        draws: 0,
                        last: count - 1,
                        rejects: if address == target { rejects } else { 0 },
                        threshold,
                        accepted: 0,
                    };
                    scan_entry(tape, modulus, count, budget)
                })
            });
            if rejects == 255 {
                let value = outcome.unwrap();
                assert_eq!(value.distinct_coefficients, 76_284_928);
                assert_eq!(value.xof_inputs, 346_768);
            } else {
                let error = outcome.unwrap_err().to_string();
                assert!(error.contains("256-attempt"));
                let repeated = completed_validation(&injected_cache, || {
                    panic!("failed setup must stay failed")
                });
                assert_eq!(repeated.unwrap_err().to_string(), error);
            }
            // Cached real success is confined to its own fixed-oracle context.
            assert!(real.context.inner.validation.get().unwrap().is_ok());
            assert!(!std::ptr::eq(
                &injected_cache,
                &real.context.inner.validation
            ));
        }
    }
}
#[test]
fn one_decoder_rejects_bad_kinds_budgets_and_poisons_after_failure() {
    for modulus in [SelectedModulus::Q28, SelectedModulus::P128] {
        let word = if modulus == SelectedModulus::Q28 {
            4
        } else {
            16
        };
        let threshold = if modulus == SelectedModulus::Q28 {
            decoder::Q_THRESHOLD
        } else {
            modulus.value()
        };
        let tape = ScriptTape {
            word,
            budget: word * 256,
            draws: 0,
            last: 0,
            rejects: 256,
            threshold,
            accepted: 0,
        };
        let mut entry = CappedEntry::new(tape, modulus, 1);
        assert!(entry.next().is_err());
        assert_eq!(entry.remaining_bytes(), 0);
        assert!(entry.next().is_err());
        assert_eq!(entry.remaining_bytes(), 0);
    }
    let ctx = context();
    let (raw, _, _, _) = ctx.reader(Address::Typed(MATRIX_SPECS[2], 0, 0)).unwrap();
    let mut stream = SelectedEntryStream {
        inner: CappedEntry::new(raw, SelectedModulus::Q28, 1),
    };
    assert!(stream.fill_p128(&mut [0]).is_err());
    assert!(stream.fill_q28(&mut [0; 2]).is_err());
    stream.fill_q28(&mut [0]).unwrap();
    assert!(stream.fill_q28(&mut [0]).is_err());
}
#[test]
fn interrupted_once_cell_cannot_record_success() {
    let cell = OnceLock::new();
    let interrupted = std::panic::catch_unwind(|| {
        let _ = completed_validation(&cell, || panic!("injected interruption"));
    });
    assert!(interrupted.is_err());
    assert!(cell.get().is_none());
    assert!(completed_validation(&cell, || Err(invalid("late cap"))).is_err());
    assert!(cell.get().unwrap().is_err());
}

#[test]
fn exact_q_and_p_threshold_edges_keep_canonical_extrema() {
    for modulus in [SelectedModulus::Q28, SelectedModulus::P128] {
        let word = if modulus == SelectedModulus::Q28 {
            4
        } else {
            16
        };
        let threshold = if modulus == SelectedModulus::Q28 {
            decoder::Q_THRESHOLD
        } else {
            modulus.value()
        };
        for accepted in [0, threshold - 1] {
            let tape = ScriptTape {
                word,
                budget: word,
                draws: 0,
                last: 0,
                rejects: 0,
                threshold,
                accepted,
            };
            let mut entry = CappedEntry::new(tape, modulus, 1);
            assert_eq!(entry.next().unwrap(), accepted % modulus.value());
            assert!(entry.next().is_err());
        }
        for rejected in [
            threshold,
            if word == 4 {
                u128::from(u32::MAX)
            } else {
                u128::MAX
            },
        ] {
            let tape = ScriptTape {
                word,
                budget: word * 256,
                draws: 0,
                last: 0,
                rejects: 256,
                threshold: rejected,
                accepted: 0,
            };
            let mut entry = CappedEntry::new(tape, modulus, 1);
            assert!(entry.next().is_err());
            assert_eq!(entry.remaining_bytes(), 0);
        }
    }
}
