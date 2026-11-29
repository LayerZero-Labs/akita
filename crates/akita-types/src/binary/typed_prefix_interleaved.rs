//! Stage 3 B/D weight of a digit segment whose root lanes are interleaved.
//!
//! Under interleaved root lanes, digit `c` of lane `l` lies at
//! `start + (l / W) W N + c W + l mod W`, so its root-point equality is
//! `f(l) * z_(l / W)[c]`: the lane factor `f(l) = eq(r_[0,w), l mod W)` times
//! run `l / W`'s coefficient vector ([`SegmentEq`]). A stored column copy
//! `(q, j)` reads `sum_t lambda[t] e[t]` over its digits, where lane
//! `l = q * period + p` and coefficient `c` follow from the slot. Grouping
//! the slots of one period lane gives `sum_p f(l) C_run[p]`, with
//! `C_run[p] = sum_j eq(column point, j) sum_(c of lane p) lambda * z_run[c]`
//! for the piece's columns. The verifier therefore spends one contraction of
//! the piece's `64 * 2^width` slots per run the piece's lanes touch, and one
//! lane factor per lane of the piece, independently of the setup columns,
//! keeping only one run's contraction in memory.

use super::*;
use crate::native_root_relation::SegmentEq;
use akita_algebra::offset_eq::eq_eval_at_index;

impl BinaryTypedPrefix {
    /// B/D weight of one interleaved segment at the prefix point, given the
    /// slot kernel `lambda`, the region views of the prefix point and the
    /// segment's row batches.
    pub(super) fn interleaved_digit_weight<E: Field>(
        &self,
        index: usize,
        segment: &DigitSegment,
        lambda: &[E],
        views: &[(E, Vec<E>)],
        root_point: &[E],
        row_batches: &[E],
    ) -> Result<E, AkitaError> {
        let root = SegmentEq::new(root_point, &segment.lanes)?;
        let count = segment.lane_count();
        let digits = segment.lanes.digits();
        let period = segment.period;
        let mut total = E::zero();
        for piece in self.pieces.iter().filter(|piece| piece.segment == index) {
            let (region_factor, coordinates) =
                views.get(piece.region).ok_or(AkitaError::InvalidProof)?;
            let column_bits =
                checked::sum([SLOT_BITS, piece.width_bits]).ok_or(AkitaError::InvalidProof)?;
            let column_eq = EqPolynomial::evals(
                coordinates
                    .get(SLOT_BITS..column_bits)
                    .ok_or(AkitaError::InvalidProof)?,
            )?;
            let period_point = coordinates
                .get(column_bits..)
                .ok_or(AkitaError::InvalidProof)?;
            let first = piece.base >> column_bits;
            // Lanes run in increasing order, so each run's contraction is
            // computed once per piece.
            let mut contracted: Option<(usize, Vec<E>)> = None;
            let mut sum = E::zero();
            for offset in 0..checked::pow2(piece.period_bits).ok_or(AkitaError::InvalidProof)? {
                let q = checked::sum([piece.q0, offset]).ok_or(AkitaError::InvalidProof)?;
                let mut lanes = E::zero();
                for p in 0..period {
                    let lane = checked::mul_add(q, period, p).ok_or(AkitaError::InvalidProof)?;
                    if lane >= count {
                        break;
                    }
                    let (run, factor) = root.lane(lane / digits, lane % digits)?;
                    if contracted.as_ref().is_none_or(|(open, _)| *open != run) {
                        // `C_run[p] = sum_j eq(column point, j) sum_t lambda[t]
                        // z_run[c]` over the piece's columns and lane `p`'s slots.
                        let z = root.coefficients(run)?;
                        let mut values = vec![E::zero(); period];
                        for (inner, &column_weight) in column_eq.iter().enumerate() {
                            let j = checked::sum([piece.first, inner])
                                .ok_or(AkitaError::InvalidProof)?;
                            for (t, &slot_weight) in lambda.iter().enumerate().take(SLOTS) {
                                let Some((lane_p, coefficient)) = segment.slot_digit(j, t) else {
                                    continue;
                                };
                                *values.get_mut(lane_p).ok_or(AkitaError::InvalidProof)? +=
                                    column_weight
                                        * slot_weight
                                        * *z.get(coefficient).ok_or(AkitaError::InvalidProof)?;
                            }
                        }
                        contracted = Some((run, values));
                    }
                    let values = &contracted.as_ref().ok_or(AkitaError::InvalidProof)?.1;
                    lanes += factor * *values.get(p).ok_or(AkitaError::InvalidProof)?;
                }
                if !lanes.is_zero() {
                    let cell = checked::sum([first, offset]).ok_or(AkitaError::InvalidProof)?;
                    sum += eq_eval_at_index(period_point, cell) * lanes;
                }
            }
            let batch = *row_batches.get(piece.row).ok_or(AkitaError::InvalidProof)?;
            total += batch * *region_factor * sum;
        }
        Ok(total)
    }
}
