use super::*;
use akita_types::binary::{BinaryCommitmentProfiles, BinaryIndexMap};

fn descriptor(width: usize, logical_len: usize) -> BinarySourceDescriptor {
    BinarySourceDescriptor::new(
        BinaryIndexMap::new(width, logical_len, 8, 2).unwrap(),
        vec![[1; 32], [2; 32]],
        BinaryCommitmentProfiles {
            a: [3; 32],
            b: [4; 32],
        },
    )
    .unwrap()
}

#[test]
fn packed_storage_matches_logical_words_including_partial_carriers_and_all_padding() {
    for width in [1, 8, 16, 128] {
        let per_carrier = 128 / width;
        for len in [1, per_carrier + 1, 8 * per_carrier] {
            let descriptor = descriptor(width, len);
            let mask = u128::MAX >> (128 - width);
            let words = (0..2)
                .map(|owner| {
                    (0..len)
                        .map(|i| ((i as u128 + 11) * (owner + 3) * 0x1020_3040_5060_7081) & mask)
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>();
            // Pack in logical order independently of the signed ring map.
            let carriers = words
                .iter()
                .map(|words| {
                    words
                        .chunks(per_carrier)
                        .map(|chunk| {
                            chunk.iter().enumerate().fold(0, |carrier, (slot, word)| {
                                carrier | (word << (slot * width))
                            })
                        })
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>();
            let logical = BinarySourceInput::Logical(words)
                .prepare(&descriptor)
                .unwrap();
            let packed = BinarySourceInput::Packed {
                logical_len: len,
                carriers: carriers.clone(),
            }
            .prepare(&descriptor)
            .unwrap();
            assert_eq!(logical.carriers, packed.carriers);
            assert_eq!(logical.digest, packed.digest);
            let packed = packed.carriers;
            // Every padded carrier is materialized once, in kernel order, and
            // committed padding carriers are zero.
            let index = descriptor.index_map();
            assert_eq!(packed.len(), 2 * index.padded_carriers());
            for (owner, carriers) in carriers.iter().enumerate() {
                for carrier in 0..index.padded_carriers() {
                    let kernel = index.kernel_carrier_index(carrier).unwrap();
                    assert_eq!(
                        packed[owner * index.padded_carriers() + kernel],
                        carriers.get(carrier).copied().unwrap_or(0)
                    );
                }
            }
        }
    }
}

#[test]
fn kernel_order_matches_the_published_permutation_across_column_blocks() {
    // 16 and 32 columns split into several parallel column blocks; a short
    // logical length leaves whole blocks of padding carriers.
    for (width, columns, padded, len) in [(128, 16, 128, 100), (8, 32, 256, 3000), (1, 2, 16, 2048)]
    {
        let index = BinaryIndexMap::new(width, len, padded, columns).unwrap();
        let descriptor = BinarySourceDescriptor::new(
            index.clone(),
            vec![[1; 32], [2; 32], [5; 32]],
            BinaryCommitmentProfiles {
                a: [3; 32],
                b: [4; 32],
            },
        )
        .unwrap();
        let mask = u128::MAX >> (128 - width);
        let words = (0..3u128)
            .map(|owner| {
                (0..len as u128)
                    .map(|i| (i.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ (owner << 70) ^ i) & mask)
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let packed = BinarySourceInput::Logical(words.clone())
            .prepare(&descriptor)
            .unwrap()
            .carriers;
        // Independent serial scatter through the published index map.
        let per_carrier = 128 / width;
        let mut expected = vec![0u128; 3 * padded];
        for (owner, words) in words.iter().enumerate() {
            for (word, &value) in words.iter().enumerate() {
                let kernel = index.kernel_carrier_index(word / per_carrier).unwrap();
                expected[owner * padded + kernel] |= value << ((word % per_carrier) * width);
            }
        }
        assert_eq!(packed, expected, "width {width} columns {columns}");
        for owner in 0..3 {
            let kernel = &packed[owner * padded..(owner + 1) * padded];
            let mut logical = vec![7u128; 3];
            gather_logical_order(&index, kernel, &mut logical).unwrap();
            assert_eq!(logical.len(), padded);
            for (carrier, &value) in logical.iter().enumerate() {
                assert_eq!(value, kernel[index.kernel_carrier_index(carrier).unwrap()]);
            }
            // The field switch's in-place kernel view encodes the same map.
            let view = akita_types::binary::BinaryKernelCarriers::new(
                std::sync::Arc::new(packed.clone()),
                owner * padded,
                padded,
                index.columns(),
            )
            .unwrap();
            assert_eq!(view.carriers(), kernel);
            assert_eq!(view.to_logical(), logical);
        }
        let mut short = Vec::new();
        assert!(gather_logical_order(&index, &packed[..padded - 1], &mut short).is_err());
        if width < 128 {
            let mut bad = words;
            bad[2][len - 1] = mask + 1;
            assert!(BinarySourceInput::Logical(bad)
                .prepare(&descriptor)
                .is_err());
        }
    }
}

#[test]
fn compact_import_rejects_wrong_lengths_owners_and_nonzero_tail_bits() {
    for width in [1, 8, 16, 128] {
        let per_carrier = 128 / width;
        let logical_len = per_carrier + 1;
        let descriptor = descriptor(width, logical_len);
        let carriers = vec![vec![0, 1]; 2];
        let prepare = |logical_len, carriers| {
            BinarySourceInput::Packed {
                logical_len,
                carriers,
            }
            .prepare(&descriptor)
        };
        assert!(prepare(logical_len, carriers.clone()).is_ok());
        assert!(prepare(logical_len - 1, carriers.clone()).is_err());
        assert!(prepare(logical_len + 1, carriers.clone()).is_err());
        assert!(prepare(usize::MAX, carriers.clone()).is_err());
        assert!(prepare(logical_len, vec![vec![0]; 2]).is_err());
        assert!(prepare(logical_len, vec![vec![0; 3]; 2]).is_err());
        assert!(prepare(logical_len, vec![vec![0; 2]]).is_err());
        if width < 128 {
            let mut bad = carriers.clone();
            bad[1][1] |= 1u128 << width;
            assert!(prepare(logical_len, bad).is_err());
        }
    }
}

#[test]
fn compact_import_enforces_carrier_budget_before_allocation() {
    // One fixed 64 GiB cap, whatever the source's size: one u128 per padded
    // carrier of the largest admitted root (2^32 carriers in total).
    assert_eq!(super::MAX_BINARY_SOURCE_MATERIAL_BYTES, 64 << 30);
    assert_eq!(
        super::MAX_BINARY_SOURCE_MATERIAL_BYTES,
        16 << akita_types::binary::BINARY_ROOT_LOG_CARRIERS.1
    );
    // C = 1024 keeps every source a descriptor can name: one A block up to
    // 2^28 carriers, the evidenced default blocks at 2^29..2^32. 2^33 carriers
    // have no admitted A blocks, hence no descriptor and no import.
    let descriptor = |owners: usize, padded_carriers| {
        BinarySourceDescriptor::new(
            BinaryIndexMap::new(128, 1, padded_carriers, 1024).unwrap(),
            (0..owners)
                .map(|owner| {
                    let mut id = [0; 32];
                    id[..8].copy_from_slice(&(owner as u64).to_le_bytes());
                    id
                })
                .collect(),
            BinaryCommitmentProfiles {
                a: [3; 32],
                b: [4; 32],
            },
        )
    };
    assert!(descriptor(1, 1 << 33).is_err());
    for (owners, padded_carriers, permitted) in [
        (2, 1 << 32, false),
        (257, 1 << 24, false),
        (1, 1 << 32, true),
        (1, 1 << 28, true),
        (1, 1 << 26, true),
        (256, 1 << 24, true),
    ] {
        let count = kernel_carrier_count(&descriptor(owners, padded_carriers).unwrap());
        assert_eq!(count.is_ok(), permitted, "{owners} x {padded_carriers}");
        if permitted {
            assert_eq!(count.unwrap(), owners * padded_carriers);
        }
    }
    // Rejected sizes fail before allocating; permitted small ones allocate.
    for (owners, padded_carriers, permitted) in
        [(2, 1 << 32, false), (1, 1 << 22, true), (2, 1 << 21, true)]
    {
        let descriptor = BinarySourceDescriptor::new(
            BinaryIndexMap::new(128, 1, padded_carriers, 1024).unwrap(),
            (0..owners).map(|owner| [owner as u8; 32]).collect(),
            BinaryCommitmentProfiles {
                a: [3; 32],
                b: [4; 32],
            },
        )
        .unwrap();
        // Each owner supplies one carrier; committed padding fills the rest.
        let carriers = vec![vec![1]; owners];
        let packed = BinarySourceInput::Packed {
            logical_len: 1,
            carriers: carriers.clone(),
        }
        .prepare(&descriptor);
        if permitted {
            let storage = packed.unwrap().carriers;
            let kernel = descriptor.index_map().kernel_carrier_index(0).unwrap();
            assert_eq!(storage.len(), owners * padded_carriers);
            for owner in 0..owners {
                assert_eq!(storage[owner * padded_carriers + kernel], 1);
            }
            assert_eq!(
                storage.iter().filter(|&&carrier| carrier != 0).count(),
                owners
            );
        } else {
            assert!(matches!(
                packed,
                Err(AkitaError::InvalidInput(message))
                    if message == "binary source allocation exceeds its budget"
            ));
            assert!(matches!(
                BinarySourceInput::Logical(carriers).prepare(&descriptor),
                Err(AkitaError::InvalidInput(message))
                    if message == "binary source allocation exceeds its budget"
            ));
        }
    }
}

/// The digest of a compact source tells it from a source with one carrier
/// changed, two carriers swapped or two owners swapped, and a borrowed source
/// gives the carriers and digest of the owned import.
#[test]
fn carrier_digest_separates_changed_and_swapped_carriers() {
    use akita_types::binary::BinaryCarrierSource;
    let descriptor = descriptor(128, 8);
    let carriers = (0..2u128)
        .map(|owner| {
            (0..8u128)
                .map(|i| (i + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ (owner << 100))
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let owned = BinarySourceInput::Packed {
        logical_len: 8,
        carriers: carriers.clone(),
    }
    .prepare(&descriptor)
    .unwrap();
    let borrowed = packed_kernel_carriers(&descriptor, carriers.as_slice()).unwrap();
    assert_eq!(owned.carriers, borrowed.carriers);
    assert_eq!(owned.digest, borrowed.digest);
    let slices = carriers.iter().map(Vec::as_slice).collect::<Vec<_>>();
    assert_eq!(
        packed_kernel_carriers(&descriptor, slices.as_slice())
            .unwrap()
            .digest,
        owned.digest
    );
    let mut changed = carriers.clone();
    changed[1][5] ^= 1 << 77;
    let mut swapped = carriers.clone();
    swapped[0].swap(2, 3);
    let mut owners = carriers.clone();
    owners.swap(0, 1);
    for other in [changed, swapped, owners] {
        let other = packed_kernel_carriers(&descriptor, other.as_slice()).unwrap();
        assert_ne!(other.carriers, owned.carriers);
        assert_ne!(other.digest, owned.digest);
    }
    // Reads outside the source are errors, not panics.
    let mut out = [0u128; 2];
    assert!(carriers.as_slice().read_carriers(0, 7, &mut out).is_err());
    assert!(carriers.as_slice().read_carriers(2, 0, &mut out).is_err());
    assert!(carriers
        .as_slice()
        .read_carriers(0, usize::MAX, &mut out)
        .is_err());
}

/// A carrier half that equals a public key cannot hide the other half
/// (review m1 of the first digest, a multiply-fold with wyhash's constants:
/// `fold(0, x) = 0`). Each half goes through its own bijection, so a change
/// confined to one half of one carrier always changes the digest.
#[test]
fn carrier_digest_sees_either_half_whatever_the_other() {
    let descriptor = descriptor(128, 8);
    let base = (0..2u128)
        .map(|owner| {
            (0..8u128)
                .map(|i| (i + 1) * 0x9e37_79b9 + (owner << 90))
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    // The two halves the first digest's keys blinded, with the other half
    // changed: the same pairs the review's scratch test made collide.
    for (committed, attached) in [
        (
            0xa076_1d64_78bd_642fu128 | (0x1234u128 << 64),
            0xa076_1d64_78bd_642fu128 | (0x9999u128 << 64),
        ),
        (
            (0xe703_7ed1_a0b4_28dbu128 << 64) | 0x1234,
            (0xe703_7ed1_a0b4_28dbu128 << 64) | 0x9999,
        ),
    ] {
        let mut a = base.clone();
        a[0][3] = committed;
        let mut b = base.clone();
        b[0][3] = attached;
        let a = packed_kernel_carriers(&descriptor, a.as_slice()).unwrap();
        let b = packed_kernel_carriers(&descriptor, b.as_slice()).unwrap();
        assert_ne!(a.carriers, b.carriers);
        assert_ne!(a.digest, b.digest);
    }
    // One slot's term: whatever one half holds (zero, all ones, the old keys,
    // the value that cancels this address's key), every single-bit change of
    // the other half changes it.
    for address in [0usize, 1, 5, 1 << 20, (1 << 33) + 7] {
        let low_key = ((address as u64) * 2).wrapping_mul(DIGEST_HALF_KEY);
        let high_key = ((address as u64) * 2 + 1).wrapping_mul(DIGEST_HALF_KEY);
        for fixed in [
            0,
            u64::MAX,
            0xa076_1d64_78bd_642f,
            0xe703_7ed1_a0b4_28db,
            low_key,
            high_key,
        ] {
            for other in [0u64, 0x1234, low_key, high_key, u64::MAX] {
                let low_fixed = (u128::from(other) << 64) | u128::from(fixed);
                let high_fixed = (u128::from(fixed) << 64) | u128::from(other);
                for bit in 0..64 {
                    assert_ne!(
                        carrier_digest(address, low_fixed),
                        carrier_digest(address, low_fixed ^ (1u128 << (64 + bit))),
                    );
                    assert_ne!(
                        carrier_digest(address, high_fixed),
                        carrier_digest(address, high_fixed ^ (1u128 << bit)),
                    );
                }
            }
        }
    }
}

/// One pass reads every carrier exactly once, and the unused high bits are
/// checked on the carriers it writes (review n2). A source that breaks the
/// trait's "every read returns the same carriers" contract, setting unused
/// high bits only after its first `clean` reads, either fails or commits
/// carriers without them; before, the check read the last carriers on their
/// own, so a source that went bad after those reads committed the bits.
#[test]
fn kernel_order_reads_each_carrier_once_and_checks_the_written_tail() {
    use akita_types::binary::BinaryCarrierSource;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Mutex;
    // Counts the reads of every carrier.
    struct Counting<'a>(&'a [Vec<u128>], Mutex<Vec<Vec<usize>>>);
    impl BinaryCarrierSource for Counting<'_> {
        fn polynomials(&self) -> usize {
            self.0.polynomials()
        }
        fn carriers(&self, polynomial: usize) -> usize {
            self.0.carriers(polynomial)
        }
        fn read_carriers(
            &self,
            polynomial: usize,
            first: usize,
            out: &mut [u128],
        ) -> Result<(), AkitaError> {
            for count in &mut self.1.lock().unwrap()[polynomial][first..first + out.len()] {
                *count += 1;
            }
            self.0.read_carriers(polynomial, first, out)
        }
    }
    for width in [1, 8, 128] {
        let per_carrier = 128 / width;
        // Seven carriers per polynomial (the last holds one word), one zero
        // padding carrier.
        let logical_len = 6 * per_carrier + 1;
        let descriptor = descriptor(width, logical_len);
        let carriers = (0..2u128)
            .map(|owner| {
                (0..7u128)
                    .map(|i| if i == 6 { 1 } else { i + 1 + (owner << 40) })
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let counting = Counting(&carriers, Mutex::new(vec![vec![0; 7]; 2]));
        packed_kernel_carriers(&descriptor, &counting).unwrap();
        assert!(counting
            .1
            .lock()
            .unwrap()
            .iter()
            .flatten()
            .all(|&count| count == 1));
        let counting = Counting(&carriers, Mutex::new(vec![vec![0; 7]; 2]));
        packed_kernel_runs(&descriptor, &counting, 1, |_| Ok(())).unwrap();
        assert!(counting
            .1
            .lock()
            .unwrap()
            .iter()
            .flatten()
            .all(|&count| count == 1));
    }

    // Two polynomials of one carrier each; width 8, 3 words: 24 used bits.
    struct Flaky {
        reads: AtomicUsize,
        clean: usize,
    }
    impl BinaryCarrierSource for Flaky {
        fn polynomials(&self) -> usize {
            2
        }
        fn carriers(&self, _: usize) -> usize {
            1
        }
        fn read_carriers(&self, _: usize, _: usize, out: &mut [u128]) -> Result<(), AkitaError> {
            let dirty = self.reads.fetch_add(1, Ordering::SeqCst) >= self.clean;
            out.fill(0xabc | if dirty { 1u128 << 100 } else { 0 });
            Ok(())
        }
    }
    let descriptor = descriptor(8, 3);
    for clean in 0..4 {
        let flaky = || Flaky {
            reads: AtomicUsize::new(0),
            clean,
        };
        match packed_kernel_carriers(&descriptor, &flaky()) {
            Ok(kernel) => {
                assert!(clean >= 2);
                assert!(kernel.carriers.iter().all(|carrier| carrier >> 24 == 0));
            }
            Err(error) => {
                assert!(clean < 2);
                assert!(matches!(error, AkitaError::InvalidInput(message)
                    if message == "packed binary carrier has nonzero unused high bits"));
            }
        }
        let streamed = packed_kernel_runs(&descriptor, &flaky(), 1, |run| {
            assert!(run.iter().all(|carrier| carrier >> 24 == 0));
            Ok(())
        });
        assert_eq!(streamed.is_ok(), clean >= 2);
    }
}

/// Runs of whole kernel columns, at any run width, concatenate to the whole
/// kernel order and carry its digest; padding carriers past the source are zero.
#[test]
fn kernel_runs_concatenate_to_the_whole_kernel_order() {
    for (width, columns, padded, len, owners) in [
        (128, 16, 128, 100, 3),
        (8, 32, 256, 3000, 2),
        (1, 2, 16, 2048, 1),
    ] {
        let descriptor = BinarySourceDescriptor::new(
            BinaryIndexMap::new(width, len, padded, columns).unwrap(),
            (0..owners).map(|owner| [owner as u8 + 1; 32]).collect(),
            BinaryCommitmentProfiles {
                a: [3; 32],
                b: [4; 32],
            },
        )
        .unwrap();
        let per_carrier = 128 / width;
        let count = len.div_ceil(per_carrier);
        let tail_bits = (len % per_carrier) * width;
        let carriers = (0..owners as u128)
            .map(|owner| {
                (0..count)
                    .map(|i| {
                        let carrier =
                            (i as u128 + 7).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ (owner << 90);
                        if i + 1 == count && tail_bits != 0 {
                            carrier & ((1u128 << tail_bits) - 1)
                        } else {
                            carrier
                        }
                    })
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let whole = packed_kernel_carriers(&descriptor, carriers.as_slice()).unwrap();
        for run_columns in [1, 2, 8, 16, 64] {
            let mut runs = Vec::new();
            let digest = packed_kernel_runs(&descriptor, carriers.as_slice(), run_columns, |run| {
                runs.extend_from_slice(run);
                Ok(())
            })
            .unwrap();
            assert_eq!(runs, whole.carriers, "width {width} run {run_columns}");
            assert_eq!(digest, whole.digest);
        }
    }
}
