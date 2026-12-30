//! Witness caps of one axis: what the next fold must assume about each digit segment and
//! what the level enforces.

use crate::model::{digits_for, field_top_digit, TYPICAL_MARGIN};

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Caps {
    /// Uniform digits (`b^2/12` per cell) and a 1.07 margin on every expected norm.
    /// Completeness is a model of the honest witness, not a proof.
    Typical,
    /// Provable for every witness (worst-case envelopes): the response is capped at
    /// `t * kappa_2^2 * E_s` (one Markov event per fold attempt), every digit at `b/2`, a
    /// field scalar's top digit at its range, a compression digit at 1.
    Provable { markov: f64 },
    /// As `Provable`, with a prover-chosen scalar shift on the lower response planes, sent
    /// in the proof: every lower plane is at most
    /// `N (b^2 + 2) / 12` and the top plane at most `|z|^2 / M^2 + N / 4` for every
    /// witness. `fields` adds the fixed-lift shift on the field digits of `e` and `t` and
    /// one flip bit on the compression digits.
    Shifted { markov: f64, fields: bool },
}

/// Markov margin of the shipped fold grind: `(39/40)^4096 = 2^-149.6`.
pub(crate) const SHIPPED_MARKOV: f64 = 40.0 / 39.0;

/// Squared norm of a digit segment: what the next fold must assume, and what the level
/// enforces.
#[derive(Clone, Copy)]
pub(crate) struct SegmentNorm {
    pub(crate) energy: f64,
    pub(crate) cap: f64,
}

impl Caps {
    pub(crate) fn is_typical(self) -> bool {
        self == Self::Typical
    }

    pub(crate) fn digits(self, log_basis: u32, cells: f64) -> SegmentNorm {
        let basis = f64::from(log_basis).exp2();
        let uniform = cells * basis * basis / 12.0;
        match self {
            Self::Typical => SegmentNorm {
                energy: uniform,
                cap: TYPICAL_MARGIN * uniform,
            },
            Self::Provable { .. } => SegmentNorm {
                energy: 3.0 * uniform,
                cap: 3.0 * uniform,
            },
            Self::Shifted { .. } => {
                let cap = cells * (basis * basis + 2.0) / 12.0;
                SegmentNorm { energy: cap, cap }
            }
        }
    }

    pub(crate) fn shifts_fields(self) -> bool {
        matches!(self, Self::Shifted { fields: true, .. })
    }

    /// Whether a shifted field segment of radix `2^log_basis` stores a carry plane past its
    /// canonical depth, as the production planner does
    /// (`akita_params::shifted_field_segment_digits`): exactly where `log2 b` divides the
    /// field width, for `b >= 4`, at the 128- and 64-bit fields.
    pub(crate) fn field_carry_plane(self, field_bits: u32, log_basis: u32) -> bool {
        self.shifts_fields() && log_basis >= 2 && field_bits % log_basis == 0
    }

    /// The digit planes a field segment of radix `2^log_basis` stores: its canonical depth,
    /// and one carry plane more where [`Self::field_carry_plane`].
    pub(crate) fn field_stored_digits(self, field_bits: u32, log_basis: u32) -> usize {
        digits_for(field_bits, log_basis)
            + usize::from(self.field_carry_plane(field_bits, log_basis))
    }

    /// Squared norm of the balanced digits of `cells / digits` field scalars, `digits` the
    /// planes [`Self::field_stored_digits`] stores.
    pub(crate) fn field_digits(self, field_bits: u32, log_basis: u32, cells: f64) -> SegmentNorm {
        if self.is_typical() {
            return self.digits(log_basis, cells);
        }
        let digits = digits_for(field_bits, log_basis);
        let basis = f64::from(log_basis).exp2();
        if self.field_carry_plane(field_bits, log_basis) {
            // The production carry-plane form: `digits` balanced lower planes after the
            // shift, and a carry plane in `{-1, 0, 1}`, the envelope `n (digits u_b + 1)`.
            let per_scalar = digits as f64 * (basis * basis + 2.0) / 12.0 + 1.0;
            let cap = cells / (digits + 1) as f64 * per_scalar;
            return SegmentNorm { energy: cap, cap };
        }
        let per_scalar = if self.shifts_fields() {
            // Shift on fixed integer lifts: the lower planes reach the
            // uniform value, the top digit moves by at most one past its range `[-D, D]`.
            let top = field_top_digit(field_bits, log_basis) + 1.0;
            (digits - 1) as f64 * (basis * basis + 2.0) / 12.0 + top * top
        } else {
            // Worst case: `(digits - 1) (b/2)^2 + D^2`.
            let top = field_top_digit(field_bits, log_basis);
            (digits - 1) as f64 * (basis / 2.0).powi(2) + top * top
        };
        let cap = cells / digits as f64 * per_scalar;
        SegmentNorm { energy: cap, cap }
    }

    /// Largest absolute value of one field-scalar digit: the top digit's bound, or a lower
    /// plane's `b/2` when there is more than one plane.
    pub(crate) fn field_cell_bound(self, field_bits: u32, log_basis: u32) -> f64 {
        if self.field_carry_plane(field_bits, log_basis) {
            // A carry plane holds `{-1, 0, 1}`; the lower planes are balanced.
            return f64::from(log_basis - 1).exp2();
        }
        let shift = if self.shifts_fields() { 1.0 } else { 0.0 };
        let top = field_top_digit(field_bits, log_basis) + shift;
        if digits_for(field_bits, log_basis) == 1 {
            top
        } else {
            f64::from(log_basis - 1).exp2().max(top)
        }
    }

    /// The same axis without the shift: a commitment made before the mode existed.
    pub(crate) fn without_shift(self) -> Self {
        match self {
            Self::Shifted { markov, .. } => Self::Provable { markov },
            other => other,
        }
    }

    /// Norm of the part of `z` below its top digit plane, per root cell, over `H = (b/2) *
    /// (b^(planes-1) - 1) / (b - 1)`: worst case, or root mean square under a
    /// shift.
    pub(crate) fn low_part_scale(self, log_basis: u32) -> f64 {
        let basis = f64::from(log_basis).exp2();
        match self {
            Self::Typical | Self::Provable { .. } => 1.0,
            Self::Shifted { .. } => ((basis * basis + 2.0) / 12.0).sqrt() / (basis / 2.0),
        }
    }

    /// Enforced cap on `|z|^2` over `kappa_2^2 * |s|^2`.
    pub(crate) fn response_margin(self) -> f64 {
        match self {
            Self::Typical => TYPICAL_MARGIN,
            Self::Provable { markov } | Self::Shifted { markov, .. } => markov,
        }
    }

    /// Energy multiplier of the extension-field tensor packing of a recursive witness:
    /// `(2K-1)/K` for exchangeable coordinates (the production response model), 2 in the
    /// worst case.
    pub(crate) fn tensor_packing(self, extension_degree: usize) -> f64 {
        let degree = extension_degree as f64;
        match self {
            Self::Typical => (2.0 * degree - 1.0) / degree,
            Self::Provable { .. } | Self::Shifted { .. } => {
                if extension_degree > 1 {
                    2.0
                } else {
                    1.0
                }
            }
        }
    }

    pub(crate) fn binary_cell_energy(self) -> f64 {
        if self.is_typical() || self.shifts_fields() {
            0.5
        } else {
            1.0
        }
    }

    pub(crate) fn label(self) -> String {
        match self {
            Self::Typical => "typical".into(),
            Self::Provable { markov } => format!("provable-t{markov:.3}"),
            Self::Shifted {
                markov,
                fields: false,
            } => format!("provable+z-shift-t{markov:.3}"),
            Self::Shifted {
                markov,
                fields: true,
            } => format!("provable+z,e,t-shift-t{markov:.3}"),
        }
    }
}
