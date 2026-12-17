use super::*;
use crate::sources::packed_digits::PackedDigitsBacking;
use jolt_field::{One, Prime128Offset275};

type F = Prime128Offset275;

const SERVE: u8 = 0;
const REFUSE_INIT: u8 = 1;
const REFUSE_MATERIALIZE: u8 = 2;
const REFUSE_BIND: u8 = 3;

/// Device emulated on the CPU from the digits' octet classes and a plain
/// field table, declining at the step named by `refuse`.
struct FakeRangeDevice {
    refuse: u8,
    /// Classes of each live octet's digits, two bits per digit, first lowest.
    octet_classes: Vec<usize>,
    round3_tables: (Vec<F>, Vec<F>),
    tau3: F,
    octet_values: Vec<F>,
    table: Vec<F>,
}

fn fake_factory<const REFUSE: u8>(
    backing: PackedDigitsBacking<'_>,
    live: usize,
) -> Result<Option<Box<dyn RangeDevice<F>>>, AkitaError> {
    let encoded = backing.encoded;
    let class = |index: usize| {
        let bit = 3 * index;
        let word = u16::from(encoded[bit / 8])
            | u16::from(encoded.get(bit / 8 + 1).copied().unwrap_or(0)) << 8;
        // Three-bit digits `v` and `-1 - v` share a range image.
        let digit = usize::from((word >> (bit % 8)) & 7);
        if digit < 4 {
            digit
        } else {
            7 - digit
        }
    };
    let octet_classes = (0..live.div_ceil(8))
        .map(|octet| {
            (0..8)
                .filter(|digit| 8 * octet + digit < live)
                .map(|digit| class(8 * octet + digit) << (2 * digit))
                .sum()
        })
        .collect();
    Ok(Some(Box::new(FakeRangeDevice {
        refuse: REFUSE,
        octet_classes,
        round3_tables: (Vec::new(), Vec::new()),
        tau3: F::zero(),
        octet_values: Vec::new(),
        table: Vec::new(),
    })))
}

fn pair_weight(eq_first: &[F], eq_second: &[F], pair: usize) -> F {
    eq_first[pair % eq_first.len()] * eq_second[pair / eq_first.len()]
}

/// `(left, right)` pairs of `values`, an entry past the end reading zero.
fn pairs(values: &[F]) -> impl Iterator<Item = (usize, F, F)> + '_ {
    (0..values.len().div_ceil(2)).map(|pair| {
        let right = values.get(2 * pair + 1).copied().unwrap_or_else(F::zero);
        (pair, values[2 * pair], right)
    })
}

fn taylor_sums(terms: impl Iterator<Item = (F, F, F)>) -> [F; MAX_DIRECT_RANGE_COEFFICIENTS] {
    let mut sums = [<F as Unreduced>::Product::zero(); MAX_DIRECT_RANGE_COEFFICIENTS];
    for (left, right, weight) in terms {
        RangePoly::Quartic.accumulate_entry_terms(&mut sums, left, right - left, weight);
    }
    sums.map(F::reduce_product)
}

fn table_sums(table: &[F], eq_first: &[F], eq_second: &[F]) -> [F; MAX_DIRECT_RANGE_COEFFICIENTS] {
    taylor_sums(
        pairs(table)
            .map(|(pair, left, right)| (left, right, pair_weight(eq_first, eq_second, pair))),
    )
}

fn fold(values: &[F], challenge: F) -> Vec<F> {
    pairs(values)
        .map(|(_, left, right)| left + challenge * (right - left))
        .collect()
}

impl FakeRangeDevice {
    fn octet_weight(&self, octet: usize) -> F {
        let (e_first, e_second) = &self.round3_tables;
        let parity = if octet.is_multiple_of(2) {
            F::one() - self.tau3
        } else {
            self.tau3
        };
        parity * pair_weight(e_first, e_second, octet / 2)
    }
}

impl RangeDevice<F> for FakeRangeDevice {
    fn init_resident_prefix(
        &mut self,
        e_first: &[F],
        e_second: &[F],
        tau3: F,
        tau2: F,
    ) -> Result<Option<Vec<F>>, AkitaError> {
        if self.refuse == REFUSE_INIT {
            return Ok(None);
        }
        self.round3_tables = (e_first.to_vec(), e_second.to_vec());
        self.tau3 = tau3;
        let mut quad_weights = vec![F::zero(); 1 << 8];
        for (octet, &class) in self.octet_classes.iter().enumerate() {
            let weight = self.octet_weight(octet);
            quad_weights[class & 0xff] += (F::one() - tau2) * weight;
            quad_weights[class >> 8] += tau2 * weight;
        }
        Ok(Some(quad_weights))
    }

    fn round2_from_quads(&mut self, quad_values: &[F]) -> Result<[F; 4], AkitaError> {
        Ok(taylor_sums(self.octet_classes.iter().enumerate().map(
            |(octet, &class)| {
                (
                    quad_values[class & 0xff],
                    quad_values[class >> 8],
                    self.octet_weight(octet),
                )
            },
        )))
    }

    fn round3_from_quads(&mut self, quad_values: &[F], r2: F) -> Result<[F; 4], AkitaError> {
        self.octet_values = (0..self.octet_classes.len().next_multiple_of(2))
            .map(|octet| {
                let class = self.octet_classes.get(octet).copied().unwrap_or(0);
                let left = quad_values[class & 0xff];
                left + r2 * (quad_values[class >> 8] - left)
            })
            .collect();
        let (e_first, e_second) = &self.round3_tables;
        let mut sums = table_sums(&self.octet_values, e_first, e_second);
        sums[0] = pairs(&self.octet_values)
            .map(|(pair, left, right)| {
                pair_weight(e_first, e_second, pair)
                    * (RangePoly::Quartic.eval(right) - RangePoly::Quartic.eval(left))
            })
            .sum();
        Ok(sums)
    }

    fn materialize_resident(
        &mut self,
        challenge: F,
        eq_first: &[F],
        eq_second: &[F],
    ) -> Result<Option<[F; 4]>, AkitaError> {
        if self.refuse == REFUSE_MATERIALIZE {
            return Ok(None);
        }
        self.table = fold(&self.octet_values, challenge);
        Ok(Some(table_sums(&self.table, eq_first, eq_second)))
    }

    fn bind(
        &mut self,
        challenge: F,
        eq_first: &[F],
        eq_second: &[F],
    ) -> Result<Option<[F; 4]>, AkitaError> {
        if self.refuse == REFUSE_BIND {
            return Ok(None);
        }
        self.table = fold(&self.table, challenge);
        Ok(Some(table_sums(&self.table, eq_first, eq_second)))
    }

    fn live_entries(&self) -> usize {
        self.table.len()
    }

    fn into_values(self: Box<Self>) -> Result<Vec<F>, AkitaError> {
        Ok(self.table)
    }
}

fn storage(prover: &LowBasisRangeCheckProver<F>) -> &'static str {
    match &prover.range_image {
        LowBasisRangeImageStorage::OctetPrefix(prefix) => match &prefix.state {
            DirectRangePrefixState::Round0 {
                weights: PrefixWeights::Resident(_),
                ..
            }
            | DirectRangePrefixState::Round1 {
                weights: PrefixWeights::Resident(_),
                ..
            }
            | DirectRangePrefixState::Round2 {
                weights: PrefixWeights::Resident(_),
                ..
            }
            | DirectRangePrefixState::Round3Resident { .. } => "resident prefix",
            _ => "host prefix",
        },
        LowBasisRangeImageStorage::Device(_) => "device table",
        LowBasisRangeImageStorage::Materialized(_) => "host table",
    }
}

/// Prove one basis-8 leaf with and without `factory`, compare every round
/// polynomial and the final claim, and return the device prover's storage
/// before the first bind and after each of the next five.
fn storage_with_device(factory: RangeDeviceFactory<F>) -> Vec<&'static str> {
    // 17 live columns of 2^16 digits leave 69,632 entries at the round-3 fold,
    // past the host tail, so the device keeps the table for one bind.
    let (col_bits, ring_bits, live_x_cols) = (5, 16, 17);
    let witness: Vec<i8> = (0..live_x_cols << ring_bits)
        .map(|i| ((i as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 61) as i8 - 4)
        .collect();
    let tau: Vec<F> = (0..col_bits + ring_bits)
        .map(|i| F::from_u64(3 * i as u64 + 43))
        .collect();
    let prover = |factory| {
        LowBasisRangeCheckProver::new_with_device(
            PackedSignedDigits::from_i8_digits(witness.clone(), 3).unwrap(),
            &tau,
            DigitRangePlan::new(8).unwrap(),
            live_x_cols,
            col_bits,
            ring_bits,
            factory,
        )
        .unwrap()
    };
    let mut host = prover(None);
    let mut device = prover(Some(factory));
    let mut storages = vec![storage(&device)];
    for round in 0..col_bits + ring_bits {
        assert_eq!(
            device.round_polynomial().unwrap(),
            host.round_polynomial().unwrap(),
            "round {round}"
        );
        let challenge = F::from_u64(5 * round as u64 + 71);
        device.bind_challenge(challenge).unwrap();
        host.bind_challenge(challenge).unwrap();
        storages.push(storage(&device));
    }
    assert_eq!(
        device.final_range_image_eval().unwrap(),
        host.final_range_image_eval().unwrap()
    );
    storages.truncate(6);
    storages
}

#[test]
fn range_device_matches_host_rounds_and_declines_to_host() {
    let resident = ["resident prefix"; 4];
    assert_eq!(
        storage_with_device(fake_factory::<SERVE>),
        [&resident[..], &["device table", "host table"]].concat()
    );
    assert_eq!(
        storage_with_device(fake_factory::<REFUSE_INIT>),
        [
            "host prefix",
            "host prefix",
            "host prefix",
            "host prefix",
            "host table",
            "host table"
        ]
    );
    assert_eq!(
        storage_with_device(fake_factory::<REFUSE_MATERIALIZE>),
        [&resident[..], &["host table", "host table"]].concat()
    );
    assert_eq!(
        storage_with_device(fake_factory::<REFUSE_BIND>),
        [&resident[..], &["device table", "host table"]].concat()
    );
}
