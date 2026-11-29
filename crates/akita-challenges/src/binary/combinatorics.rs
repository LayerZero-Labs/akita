use akita_error::AkitaError;
use num_bigint::BigUint;
use std::sync::OnceLock;

/// Exact cumulative row `A(t) = sum_{j <= t} binom(degree, j)`.
#[derive(Debug)]
pub(super) struct BinomialCdfRow {
    cumulative: Vec<BigUint>,
    /// Pascal rows `C(c, 0..=c)` for `c < degree`, built on the first colex
    /// unrank. A missing entry `C(c, k)` with `k > c` is zero.
    pascal: OnceLock<Vec<Vec<BigUint>>>,
    /// The same cumulative row and Pascal triangle as fixed-width ranks, when
    /// every entry is below `2^192`; built on the first fixed-width unrank.
    fixed: OnceLock<Option<FixedRankTables>>,
}

/// An integer below `2^192`, `hi * 2^128 + lo`. The field order makes the
/// derived ordering the integer ordering.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct Rank192 {
    hi: u64,
    lo: u128,
}

impl Rank192 {
    /// Little-endian bytes, at most 24 of them.
    pub(super) fn from_le_bytes(bytes: &[u8]) -> Option<Self> {
        if bytes.len() > 24 {
            return None;
        }
        let mut wide = [0u8; 24];
        wide.get_mut(..bytes.len())?.copy_from_slice(bytes);
        let (lo, hi) = wide.split_at(16);
        Some(Self {
            lo: u128::from_le_bytes(lo.try_into().ok()?),
            hi: u64::from_le_bytes(hi.try_into().ok()?),
        })
    }

    fn from_biguint(value: &BigUint) -> Option<Self> {
        Self::from_le_bytes(&value.to_bytes_le())
    }

    fn checked_sub(self, other: Self) -> Option<Self> {
        if self < other {
            return None;
        }
        let (lo, borrow) = self.lo.overflowing_sub(other.lo);
        Some(Self {
            lo,
            hi: self.hi - other.hi - u64::from(borrow),
        })
    }
}

/// Fixed-width copies of a [`BinomialCdfRow`]'s exact tables.
///
/// The Pascal triangle is stored by column, `columns[k][c] = C(c, k)` for
/// `c < degree` (zero when `k > c`), so the colex scan for one `k` reads
/// consecutive entries.
#[derive(Debug)]
pub(super) struct FixedRankTables {
    cumulative: Vec<Rank192>,
    columns: Vec<Vec<Rank192>>,
}

impl FixedRankTables {
    fn ball(&self, cap: usize) -> Rank192 {
        self.cumulative[cap.min(self.cumulative.len() - 1)]
    }

    fn binomial(&self, weight: usize) -> Rank192 {
        match weight {
            0 => Rank192 { hi: 0, lo: 1 },
            weight if weight < self.cumulative.len() => self
                .ball(weight)
                .checked_sub(self.ball(weight - 1))
                .unwrap_or_default(),
            _ => Rank192::default(),
        }
    }

    /// [`BinomialCdfRow::weight_for_ball_rank`] on fixed-width ranks.
    pub(super) fn weight_for_ball_rank(&self, rank: Rank192, cap: usize) -> usize {
        self.cumulative[..=cap].partition_point(|boundary| *boundary <= rank)
    }

    /// `rank - ball(weight - 1)`, the rank inside its weight shell.
    pub(super) fn shell_rank(&self, rank: Rank192, weight: usize) -> Option<Rank192> {
        if weight == 0 {
            Some(rank)
        } else {
            rank.checked_sub(self.ball(weight - 1))
        }
    }

    /// [`BinomialCdfRow::unrank_colex`] on fixed-width ranks, writing the
    /// support into `support[..weight]`: the same scan, comparisons,
    /// subtractions and errors, without allocating.
    pub(super) fn unrank_colex<'s>(
        &self,
        mut rank: Rank192,
        weight: usize,
        support: &'s mut [u16],
    ) -> Result<&'s [u16], AkitaError> {
        let degree = self.cumulative.len() - 1;
        if weight > degree || rank >= self.binomial(weight) {
            return Err(AkitaError::InvalidInput(
                "binary colex rank is out of range".into(),
            ));
        }
        let support = support.get_mut(..weight).ok_or_else(|| {
            AkitaError::InvalidInput("binary colex support buffer is too short".into())
        })?;
        let mut upper = degree;
        for (i, position) in support.iter_mut().enumerate().rev() {
            let k = i + 1;
            let column = self.columns.get(k).ok_or_else(|| {
                AkitaError::InvalidInput("binary colex rank is out of range".into())
            })?;
            let mut c = upper - 1;
            // C(c, k) is zero, hence at most the rank, once c < k.
            while column[c] > rank {
                c -= 1;
            }
            rank = rank.checked_sub(column[c]).ok_or_else(|| {
                AkitaError::InvalidInput("binary colex rank is out of range".into())
            })?;
            *position = u16::try_from(c).map_err(|_| {
                AkitaError::InvalidInput("binary colex position exceeds u16".into())
            })?;
            upper = c;
        }
        Ok(support)
    }
}

impl BinomialCdfRow {
    pub(super) fn new(degree: usize) -> Self {
        let mut cumulative = Vec::with_capacity(degree + 1);
        let mut shell = BigUint::from(1u8);
        let mut total = shell.clone();
        cumulative.push(total.clone());
        for weight in 1..=degree {
            shell *= degree - weight + 1;
            shell /= weight;
            total += &shell;
            cumulative.push(total.clone());
        }
        Self {
            cumulative,
            pascal: OnceLock::new(),
            fixed: OnceLock::new(),
        }
    }

    /// The fixed-width tables, or `None` when an entry needs more than 192 bits.
    pub(super) fn fixed(&self) -> Option<&FixedRankTables> {
        self.fixed
            .get_or_init(|| {
                let cumulative = self
                    .cumulative
                    .iter()
                    .map(Rank192::from_biguint)
                    .collect::<Option<Vec<_>>>()?;
                let pascal = self.pascal();
                let degree = pascal.len();
                let columns = (0..=degree)
                    .map(|k| {
                        pascal
                            .iter()
                            .map(|row| {
                                row.get(k)
                                    .map_or(Some(Rank192::default()), Rank192::from_biguint)
                            })
                            .collect::<Option<Vec<_>>>()
                    })
                    .collect::<Option<Vec<_>>>()?;
                Some(FixedRankTables {
                    cumulative,
                    columns,
                })
            })
            .as_ref()
    }

    fn pascal(&self) -> &[Vec<BigUint>] {
        self.pascal.get_or_init(|| {
            let degree = self.cumulative.len() - 1;
            let mut rows: Vec<Vec<BigUint>> = Vec::with_capacity(degree);
            for c in 0..degree {
                let mut row = Vec::with_capacity(c + 1);
                row.push(BigUint::from(1u8));
                if let Some(previous) = rows.last() {
                    for k in 1..c {
                        row.push(&previous[k - 1] + &previous[k]);
                    }
                    row.push(BigUint::from(1u8));
                }
                rows.push(row);
            }
            rows
        })
    }

    pub(super) fn ball(&self, cap: usize) -> &BigUint {
        &self.cumulative[cap.min(self.cumulative.len() - 1)]
    }

    pub(super) fn binomial(&self, weight: usize) -> BigUint {
        match weight {
            0 => BigUint::from(1u8),
            weight if weight < self.cumulative.len() => self.ball(weight) - self.ball(weight - 1),
            _ => BigUint::from(0u8),
        }
    }

    /// Select the unique shell containing `rank` in the ball through `cap`.
    pub(super) fn weight_for_ball_rank(&self, rank: &BigUint, cap: usize) -> usize {
        debug_assert!(rank < self.ball(cap));
        self.cumulative[..=cap].partition_point(|boundary| boundary <= rank)
    }

    /// Unrank a shell in colex order using exact integers beyond 128 bits.
    ///
    /// The downward scan is the same combinadic rule as the ordinary sparse
    /// decoder. Each chosen element `c` contributes `C(c, k)` to the rank.
    /// The binomials are read from the row's Pascal triangle, so the scan
    /// only compares and subtracts.
    pub(super) fn unrank_colex(
        &self,
        mut rank: BigUint,
        weight: usize,
    ) -> Result<Vec<u16>, AkitaError> {
        let degree = self.cumulative.len() - 1;
        if weight > degree || rank >= self.binomial(weight) {
            return Err(AkitaError::InvalidInput(
                "binary colex rank is out of range".into(),
            ));
        }
        let pascal = self.pascal();
        let mut support = vec![0u16; weight];
        let mut upper = degree;
        for (i, position) in support.iter_mut().enumerate().rev() {
            let k = i + 1;
            let mut c = upper - 1;
            // C(c, k) is zero, hence at most the rank, once c < k.
            while pascal[c].get(k).is_some_and(|value| *value > rank) {
                c -= 1;
            }
            if let Some(value) = pascal[c].get(k) {
                rank -= value;
            }
            *position = u16::try_from(c).map_err(|_| {
                AkitaError::InvalidInput("binary colex position exceeds u16".into())
            })?;
            upper = c;
        }
        Ok(support)
    }

    /// Decode a ball rank in size order and then lexicographic support order.
    pub(super) fn unrank_lex(&self, rank: &BigUint, cap: usize) -> Result<Vec<u16>, AkitaError> {
        if self.cumulative.get(cap).is_none_or(|upper| rank >= upper) {
            return Err(AkitaError::InvalidInput(
                "binary support rank is out of range".into(),
            ));
        }
        let weight = self.weight_for_ball_rank(rank, cap);
        let mut rank = rank.clone();
        if weight > 0 {
            rank -= self.ball(weight - 1);
        }
        let degree = self.cumulative.len() - 1;
        let mut available = degree;
        let mut remaining = weight;
        let mut shell = self.binomial(weight);
        let mut support = Vec::new();
        support
            .try_reserve_exact(weight)
            .map_err(|_| AkitaError::InvalidInput("binary support allocation failed".into()))?;
        while remaining > 0 {
            if available == 0 {
                return Err(AkitaError::InvalidInput(
                    "binary support rank is out of range".into(),
                ));
            }
            // The first lexicographic block has C(n-1,k-1) members.
            let block = &shell * remaining / available;
            if rank < block {
                support.push(u16::try_from(degree - available).map_err(|_| {
                    AkitaError::InvalidInput("binary support position exceeds u16".into())
                })?);
                remaining -= 1;
                shell = block;
            } else {
                rank -= &block;
                shell -= block;
            }
            available -= 1;
        }
        if rank != BigUint::from(0u8) {
            return Err(AkitaError::InvalidInput(
                "binary support rank is out of range".into(),
            ));
        }
        Ok(support)
    }

    #[cfg(test)]
    pub(super) fn rank_lex(&self, support: &[u16], cap: usize) -> Result<BigUint, AkitaError> {
        let degree = self.cumulative.len() - 1;
        if cap > degree
            || support.len() > cap
            || support
                .iter()
                .any(|&position| usize::from(position) >= degree)
            || support.windows(2).any(|pair| pair[0] >= pair[1])
        {
            return Err(AkitaError::InvalidInput(
                "binary support is not canonical".into(),
            ));
        }
        let mut rank = if support.is_empty() {
            BigUint::from(0u8)
        } else {
            self.ball(support.len() - 1).clone()
        };
        let mut remaining = support.len();
        let mut available = degree;
        let mut shell = self.binomial(remaining);
        for &position in support {
            loop {
                let block = &shell * remaining / available;
                let candidate = degree - available;
                available -= 1;
                if candidate == usize::from(position) {
                    shell = block;
                    remaining -= 1;
                    break;
                }
                rank += &block;
                shell -= block;
            }
        }
        Ok(rank)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_lex_ranks_match_exhaustive_subsets() {
        for degree in 1..=8 {
            let row = BinomialCdfRow::new(degree);
            let mut subsets: Vec<Vec<u16>> = (0u16..1u16 << degree)
                .map(|mask| {
                    (0..degree)
                        .filter(|&bit| mask & (1 << bit) != 0)
                        .map(|bit| bit as u16)
                        .collect()
                })
                .collect();
            subsets.sort_by(|left, right| left.len().cmp(&right.len()).then(left.cmp(right)));
            for (index, expected) in subsets.iter().enumerate() {
                let rank = BigUint::from(index);
                assert_eq!(&row.unrank_lex(&rank, degree).unwrap(), expected);
                assert_eq!(row.rank_lex(expected, degree).unwrap(), rank);
            }
        }
    }

    #[test]
    fn tiny_cdf_and_shell_partition_match_exhaustive_subsets() {
        for degree in 1usize..=8 {
            let row = BinomialCdfRow::new(degree);
            for cap in 0..=degree {
                let mut expected_shells = vec![0u64; cap + 1];
                for mask in 0u16..(1u16 << degree) {
                    let weight = mask.count_ones() as usize;
                    if weight <= cap {
                        expected_shells[weight] += 1;
                    }
                }
                let expected_total = expected_shells.iter().sum::<u64>();
                assert_eq!(row.ball(cap), &BigUint::from(expected_total));

                let mut actual_shells = vec![0u64; cap + 1];
                for rank in 0..expected_total {
                    actual_shells[row.weight_for_ball_rank(&BigUint::from(rank), cap)] += 1;
                }
                assert_eq!(actual_shells, expected_shells, "degree={degree}, cap={cap}");
            }
        }
    }

    #[test]
    fn pascal_rows_add_up_to_the_cumulative_shells() {
        for degree in [1usize, 2, 9, 162] {
            let row = BinomialCdfRow::new(degree);
            let pascal = row.pascal();
            assert_eq!(pascal.len(), degree);
            let last = &pascal[degree - 1];
            for weight in 0..=degree {
                // C(degree, w) = C(degree - 1, w) + C(degree - 1, w - 1).
                let zero = BigUint::from(0u8);
                let left = last.get(weight).unwrap_or(&zero);
                let right = weight
                    .checked_sub(1)
                    .and_then(|k| last.get(k))
                    .unwrap_or(&zero);
                assert_eq!(
                    left + right,
                    row.binomial(weight),
                    "degree={degree} w={weight}"
                );
            }
        }
    }

    #[test]
    fn colex_unranking_matches_exhaustive_numeric_bitsets() {
        for degree in 1usize..=9 {
            let row = BinomialCdfRow::new(degree);
            for weight in 0..=degree {
                let mut rank = 0u64;
                for mask in 0u16..1u16 << degree {
                    if mask.count_ones() as usize != weight {
                        continue;
                    }
                    let expected = (0..degree)
                        .filter(|i| mask & (1 << i) != 0)
                        .map(|i| i as u16)
                        .collect::<Vec<_>>();
                    assert_eq!(
                        row.unrank_colex(BigUint::from(rank), weight).unwrap(),
                        expected
                    );
                    rank += 1;
                }
                assert!(row.unrank_colex(BigUint::from(rank), weight).is_err());
            }
            assert!(row.unrank_colex(BigUint::from(0u8), degree + 1).is_err());
        }
    }

    /// The fixed-width tables are an exact copy: the same shell, local rank,
    /// colex support and range errors as the big-integer decoder, at every
    /// shell boundary and at spread ranks inside each shell.
    #[test]
    fn fixed_width_decoding_matches_the_big_integer_decoder() {
        let fixed_rank = |value: &BigUint| Rank192::from_biguint(value).unwrap();
        for degree in [1usize, 9, 64, 162] {
            let row = BinomialCdfRow::new(degree);
            let tables = row.fixed().expect("C(162, k) fits in 192 bits");
            let mut buffer = vec![0u16; degree + 1];
            for cap in [0, degree / 3, degree] {
                let ball = row.ball(cap).clone();
                let mut ranks = vec![BigUint::from(0u8), &ball - 1u8];
                for weight in 0..cap {
                    let boundary = row.ball(weight);
                    ranks.extend([boundary - 1u8, boundary.clone()]);
                }
                for step in 1u32..64 {
                    ranks.push(&ball * step / 64u32);
                }
                for rank in ranks.iter().filter(|rank| *rank < &ball) {
                    let weight = row.weight_for_ball_rank(rank, cap);
                    assert_eq!(tables.weight_for_ball_rank(fixed_rank(rank), cap), weight);
                    let local = if weight == 0 {
                        rank.clone()
                    } else {
                        rank - row.ball(weight - 1)
                    };
                    let fixed_local = tables.shell_rank(fixed_rank(rank), weight).unwrap();
                    assert_eq!(fixed_local, fixed_rank(&local));
                    assert_eq!(
                        tables
                            .unrank_colex(fixed_local, weight, &mut buffer)
                            .unwrap(),
                        row.unrank_colex(local, weight).unwrap().as_slice(),
                        "degree={degree} cap={cap} rank={rank}"
                    );
                }
            }
            for weight in 0..=degree {
                let shell = fixed_rank(&row.binomial(weight));
                assert!(row.unrank_colex(row.binomial(weight), weight).is_err());
                assert!(tables.unrank_colex(shell, weight, &mut buffer).is_err());
            }
            assert!(tables
                .unrank_colex(Rank192::default(), degree + 1, &mut buffer)
                .is_err());
        }
        assert!(BinomialCdfRow::new(486).fixed().is_none());
    }

    #[test]
    fn fixed_width_ranks_order_and_subtract_across_the_word_boundary() {
        let below = Rank192::from_le_bytes(&[0xff; 16]).unwrap();
        let above =
            Rank192::from_le_bytes(&[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]).unwrap();
        assert!(below < above);
        assert_eq!(above.checked_sub(below), Rank192::from_le_bytes(&[1]));
        assert_eq!(below.checked_sub(above), None);
        assert!(Rank192::from_le_bytes(&[0; 25]).is_none());
    }
}
