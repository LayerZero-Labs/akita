use super::*;

/// Compiled sparse representation of an `R_64`-linear form over `(pads, w_k)`:
/// - `const_term`: constant coefficient `b ∈ F` (multiplies `u` in homogeneous form),
/// - `pad_terms`: `(PadIndex, coeff)` pairs,
/// - `witness_coeff`: coefficient of `Witness(0) = w̃_k(r_2)`.
#[derive(Clone, Debug)]
pub struct CompiledAffineForm<F> {
    /// Constant scalar term `b`.
    pub constant: F,
    /// Pad linear terms `(PadIndex, coeff)`.
    pub pad_terms: Vec<(PadIndex, F)>,
    /// Coefficient on `Witness(0)` (`0` when no witness variable appears).
    pub witness_coeff: F,
}

/// One compiled product pair `(\mu_p, X_p, Y_p)` in `Q_\mu`.
#[derive(Clone, Debug)]
pub struct CompiledProductPair<F> {
    /// Aggregation multiplier `\mu_p` of its parent `ProductRow`.
    pub mu: F,
    /// Public masked constant `\widehat{x}` in `X_p(u, s) = u * \widehat{x} - P_{op}(s)`.
    pub x_masked: F,
    /// Constant-operand index `0..num_operand_pads` in `s_p`.
    pub x_op_index: usize,
    /// Compiled `Y_p(u, s)` affine form.
    pub y_form: CompiledAffineForm<F>,
}

/// Compiled aggregated residual quadratic `Q_\mu(u, s)` derived deterministically
/// from `(relation, pad_setup, rho)`.
#[derive(Clone, Debug)]
pub struct CompiledResidualQuadratic<F: Field> {
    /// Number of `\rho` challenge coordinates `\ell`.
    pub ell: usize,
    /// Local PoW bits protecting `\rho`.
    pub rho_pow_bits: u32,
    /// All product pairs across all `ProductRow`s (`n_\times <= 1024`).
    pub product_pairs: Vec<CompiledProductPair<F>>,
    /// Aggregated scalar constant `\kappa_const = -sum \mu_i z_{i,c} + sum \mu_j a_{j,c}`.
    pub kappa_const: F,
    /// Aggregated linear pad weights for `-\sum \mu_i \Lambda_{z_i} + \sum \mu_j \Lambda_j`.
    pub total_pad_weights: Vec<(PadIndex, F)>,
    /// Aggregated linear weight on `Witness(0) = w̃_k(r_2)`.
    pub total_witness_weight: F,
    /// Per-operand-pad scalarity polynomial multiplier `\mu(base_{op}) * \sigma_{-1}(\rho_scal)`.
    pub scalarity_multipliers: Vec<CyclotomicRing<F, CHALLENGE_RING_DIM>>,
}

/// Local 128-bit work-policy PoW bits for `\ell` aggregation challenges (`2^{-g} \ell / q < 2^{-128}`).
#[must_use]
pub fn aggregation_rho_pow_bits(ell: usize) -> u32 {
    usize::BITS - ell.leading_zeros()
}

/// Compute `\ell` (number of `\rho` coordinates) for a [`ResidualRelation`].
pub fn compute_aggregation_ell<F: Field>(
    relation: &ResidualRelation<F>,
    num_operand_pads: usize,
) -> Result<usize, ZkError> {
    let base_rows = relation.products.len() + relation.affine.len();
    let max_label = if num_operand_pads == 0 {
        base_rows
    } else {
        let base_scal = (base_rows + 1).next_multiple_of(CHALLENGE_RING_DIM);
        base_scal
            .checked_add(num_operand_pads * CHALLENGE_RING_DIM)
            .and_then(|v| v.checked_sub(1))
            .ok_or(ZkError::InvalidRelation {
                reason: "aggregation label space overflow",
            })?
    };
    let ell = if max_label == 0 {
        1
    } else {
        (usize::BITS - max_label.leading_zeros()) as usize
    };
    Ok(ell)
}

fn eval_label_mu<F: Field>(rho: &[F], label: usize) -> F {
    let mut acc = F::one();
    for (bit, &r) in rho.iter().enumerate() {
        if ((label >> bit) & 1) == 1 {
            acc *= r;
        }
    }
    acc
}

fn compile_affine_row<F: Field>(
    row: &AffineRow<F>,
    num_pads: usize,
    allow_witness: bool,
) -> Result<CompiledAffineForm<F>, ZkError> {
    let mut pad_terms = Vec::with_capacity(row.terms.len());
    let mut witness_coeff = F::zero();
    for &(var, coeff) in &row.terms {
        if coeff.is_zero() {
            continue;
        }
        match var {
            ResidualVar::Pad(pad) => {
                if pad.0 >= num_pads {
                    return Err(ZkError::InvalidRelation {
                        reason: "pad index out of range in AffineRow",
                    });
                }
                pad_terms.push((pad, coeff));
            }
            ResidualVar::Witness(idx) => {
                if !allow_witness || idx != 0 {
                    return Err(ZkError::InvalidRelation {
                        reason: "unsupported witness variable index in AffineRow",
                    });
                }
                witness_coeff += coeff;
            }
        }
    }
    Ok(CompiledAffineForm {
        constant: row.constant,
        pad_terms,
        witness_coeff,
    })
}

impl<F: Field + CanonicalEncoding> CompiledResidualQuadratic<F> {
    /// Validate `relation` against `pad_setup` and compile `Q_\mu` from `rho`.
    pub fn compile(
        relation: &ResidualRelation<F>,
        pad_setup: &PadCommitmentSetup<F>,
        has_anchor: bool,
        rho: &[F],
    ) -> Result<Self, ZkError> {
        let params = pad_setup.params();
        if relation.layout.num_pads != params.num_pads {
            return Err(ZkError::InvalidLayout {
                reason: "relation pad count disagrees with PadCommitmentSetup",
            });
        }
        if relation.layout.operand_pads != pad_setup.operand_pads() {
            return Err(ZkError::OperandPadsMismatch);
        }
        let expected_witness = usize::from(has_anchor);
        if relation.num_witness != expected_witness {
            return Err(ZkError::InvalidRelation {
                reason: "relation num_witness disagrees with anchor presence",
            });
        }

        let num_operand_pads = params.num_operand_pads;
        let ell = compute_aggregation_ell(relation, num_operand_pads)?;
        if rho.len() != ell {
            return Err(ZkError::InvalidRelation {
                reason: "rho length mismatch",
            });
        }
        let rho_pow_bits = aggregation_rho_pow_bits(ell);

        let mut product_pairs = Vec::new();
        let mut kappa_const = F::zero();
        let mut pad_weight_accum = vec![F::zero(); params.num_pads];
        let mut total_witness_weight = F::zero();

        // Labels 1..=K_x: ProductRows.
        for (i, prow) in relation.products.iter().enumerate() {
            let mu_i = eval_label_mu(rho, i + 1);
            for pair in prow.pairs() {
                let op = match &pair.x {
                    ProductOperand::Masked(m) => *m,
                    ProductOperand::Affine(_) => {
                        return Err(ZkError::InvalidRelation {
                            reason: "Whiteout requires MaskedSlot product operands",
                        });
                    }
                };
                let Some(PadSlotLocation::ConstOp { op_index }) = pad_setup.pad_location(op.pad)
                else {
                    return Err(ZkError::OperandPadsMismatch);
                };
                let y_form = compile_affine_row(&pair.y, params.num_pads, has_anchor)?;
                product_pairs.push(CompiledProductPair {
                    mu: mu_i,
                    x_masked: op.masked,
                    x_op_index: op_index,
                    y_form,
                });
            }
            let z_form = compile_affine_row(&prow.z, params.num_pads, has_anchor)?;
            kappa_const -= mu_i * z_form.constant;
            for (pad, coeff) in z_form.pad_terms {
                pad_weight_accum[pad.0] -= mu_i * coeff;
            }
            total_witness_weight -= mu_i * z_form.witness_coeff;
        }
        if product_pairs.len() > (1usize << MAX_PRODUCT_SUMCHECK_VARS) {
            return Err(ZkError::InvalidRelation {
                reason: "product pair count exceeds MAX_PRODUCT_SUMCHECK_VARS (1024)",
            });
        }

        // Labels K_x+1 ..= K_x+J: AffineRows.
        let k_prod = relation.products.len();
        for (j, arow) in relation.affine.iter().enumerate() {
            let mu_j = eval_label_mu(rho, k_prod + j + 1);
            let form = compile_affine_row(arow, params.num_pads, has_anchor)?;
            kappa_const += mu_j * form.constant;
            for (pad, coeff) in form.pad_terms {
                pad_weight_accum[pad.0] += mu_j * coeff;
            }
            total_witness_weight += mu_j * form.witness_coeff;
        }

        // Scalarity rows: 64-aligned blocks starting at base_scal.
        let base_scal = (k_prod + relation.affine.len() + 1).next_multiple_of(CHALLENGE_RING_DIM);
        let mut rho_scal_coeffs = [F::zero(); CHALLENGE_RING_DIM];
        for (r, slot) in rho_scal_coeffs.iter_mut().enumerate().skip(1) {
            *slot = eval_label_mu(rho, r);
        }
        let rho_scal_conj = CyclotomicRing::from_coefficients(rho_scal_coeffs).sigma_m1();
        let mut scalarity_multipliers = Vec::with_capacity(num_operand_pads);
        for op_idx in 0..num_operand_pads {
            let base_mu = eval_label_mu(rho, base_scal + op_idx * CHALLENGE_RING_DIM);
            let scaled = CyclotomicRing::from_coefficients(
                rho_scal_conj.coefficients().map(|c| c * base_mu),
            );
            scalarity_multipliers.push(scaled);
        }

        let total_pad_weights: Vec<(PadIndex, F)> = pad_weight_accum
            .into_iter()
            .enumerate()
            .filter(|&(_, c)| !c.is_zero())
            .map(|(idx, c)| (PadIndex(idx), c))
            .collect();

        Ok(Self {
            ell,
            rho_pow_bits,
            product_pairs,
            kappa_const,
            total_pad_weights,
            total_witness_weight,
            scalarity_multipliers,
        })
    }
}
/// Radix-16 reconstruction of a stride-aligned pad polynomial.
#[cfg(feature = "prover")]
fn eval_pad_poly<F: Field>(
    v_p: &[i32],
    offset: impl Fn(usize, usize) -> usize,
) -> CyclotomicRing<F, CHALLENGE_RING_DIM> {
    let radix = F::from_u64(16);
    CyclotomicRing::from_coefficients(core::array::from_fn(|t| {
        (0..PAD_DIGITS_PER_SCALAR).rev().fold(F::zero(), |acc, h| {
            acc.mul_add(
                radix,
                super::ring::field_from_i32_ct::<F>(v_p[offset(h, t)]),
            )
        })
    }))
}

/// Reuse lifted operand pads and converted regular slices across all product rows.
#[cfg(feature = "prover")]
pub(crate) struct PadRingValues<'a, F: Field + CanonicalEncoding> {
    setup: &'a PadCommitmentSetup<F>,
    const_ops: Vec<CyclotomicRing<F, CHALLENGE_RING_DIM>>,
    regular: Vec<CyclotomicRing<F, CHALLENGE_RING_DIM>>,
    mask: CyclotomicRing<F, CHALLENGE_RING_DIM>,
    radix_powers: [F; PAD_DIGITS_PER_SCALAR],
}

#[cfg(feature = "prover")]
impl<'a, F: Field + CanonicalEncoding> PadRingValues<'a, F> {
    pub(crate) fn new(setup: &'a PadCommitmentSetup<F>, v_p: &[i32]) -> Self {
        let params = setup.params();
        let stride = params.stride_to_r64();
        let regular = (0..params.pad_ring_cols * stride)
            .map(|slice| {
                CyclotomicRing::from_coefficients(core::array::from_fn(|t| {
                    let idx = slice / stride * params.ring_dim + t * stride + slice % stride;
                    super::ring::field_from_i32_ct(v_p[idx])
                }))
            })
            .collect();
        let const_ops = (0..params.num_operand_pads)
            .map(|op| eval_pad_poly(v_p, |h, t| params.const_op_scalar_offset(op, h, t)))
            .collect();
        let mask = eval_pad_poly(v_p, |h, t| params.mask_g_scalar_offset(h, t));
        let mut power = F::one();
        let radix_powers = core::array::from_fn(|_| {
            let current = power;
            power *= F::from_u64(16);
            current
        });
        Self {
            setup,
            const_ops,
            regular,
            mask,
            radix_powers,
        }
    }

    fn eval_terms(&self, terms: &[(PadIndex, F)]) -> CyclotomicRing<F, CHALLENGE_RING_DIM> {
        let d = self.setup.params().ring_dim;
        let stride = d / CHALLENGE_RING_DIM;
        let mut betas = alloc::collections::BTreeMap::new();
        let mut acc = CyclotomicRing::<F, CHALLENGE_RING_DIM>::zero();
        for &(pad, coeff) in terms {
            match self.setup.pad_location(pad).expect("validated pad index") {
                PadSlotLocation::ConstOp { op_index } => {
                    acc += CyclotomicRing::from_coefficients(
                        self.const_ops[op_index].coefficients().map(|c| c * coeff),
                    );
                }
                PadSlotLocation::Regular { regular_slot } => {
                    let base = regular_slot * PAD_DIGITS_PER_SCALAR;
                    for (h, &power) in self.radix_powers.iter().enumerate() {
                        let idx = base + h;
                        let lane = idx % d;
                        let slice = idx / d * stride + lane % stride;
                        let beta = betas
                            .entry(slice)
                            .or_insert([F::zero(); CHALLENGE_RING_DIM]);
                        beta[lane / stride] += coeff * power;
                    }
                }
            }
        }
        for (slice, beta) in betas {
            acc += super::ring::mul_r64(
                CyclotomicRing::from_coefficients(beta).sigma_m1(),
                self.regular[slice],
            );
        }
        acc
    }
}

#[cfg(feature = "prover")]
impl<F: Field + CanonicalEncoding> Drop for PadRingValues<'_, F> {
    fn drop(&mut self) {
        for ring in self.const_ops.iter_mut().chain(&mut self.regular) {
            crate::secret::wipe_fields(ring.coefficients_mut());
        }
        crate::secret::wipe_fields(self.mask.coefficients_mut());
    }
}

/// Lift the `HIGH_TO_LOW` multilinear evaluation functional `w̃_k(eval_point_htl)` to `R_64`
/// and evaluate on `v_w: &[i32]` (length `w_k_padded_len`, with active prefix `w_k_len`).
#[cfg(feature = "prover")]
pub(crate) fn eval_anchor_mle_r64_i32<F: Field + CanonicalEncoding + 'static>(
    anchor: &ResidualAnchorSetup<F>,
    eval_point_htl: &[F],
    v_w: &[i32],
) -> CyclotomicRing<F, CHALLENGE_RING_DIM> {
    let d = anchor.ring_dim();
    let log_d = d.trailing_zeros() as usize;
    let stride = d / CHALLENGE_RING_DIM;
    let log_stride = stride.trailing_zeros() as usize;
    let mut point: Vec<_> = eval_point_htl.iter().rev().copied().collect();
    let live = anchor.w_k_len().min(1 << point.len());
    point.resize(point.len().max(log_d), F::zero());
    let eq_hi = crate::sumcheck::eq_table_le(&point[log_d..]);
    let eq_t = crate::sumcheck::eq_table_le(&point[log_stride..log_d]);
    let eq_r = crate::sumcheck::eq_table_le(&point[..log_stride]);

    // Factor the tensor weights across complete rings before multiplying in R_64.
    let full = live / d;
    let contract = |start: usize, rings: &[i32]| {
        use crate::secret::{SecretFields, SmallSignedDot};
        let mut sums: [_; CHALLENGE_RING_DIM] =
            core::array::from_fn(|_| SmallSignedDot::<F, 31>::new());
        for (&weight, ring) in eq_hi[start..].iter().zip(rings.chunks_exact(d)) {
            let radial = core::array::from_fn::<_, 8, _>(|i| {
                eq_r.get(i).copied().unwrap_or_else(F::zero) * weight
            });
            for (sum, lane) in sums.iter_mut().zip(ring.chunks_exact(stride)) {
                for (&value, &w) in lane.iter().zip(radial.iter()) {
                    sum.add(i64::from(value), w);
                }
            }
        }
        SecretFields::new(sums.map(SmallSignedDot::reduce))
    };
    let whole_rings = &v_w[..full * d];
    #[cfg(feature = "parallel")]
    let contracted = if akita_constant_time::in_secret_pool() && full >= 128 {
        use rayon::prelude::*;
        let shard = 32.max(full.div_ceil(rayon::current_num_threads()));
        whole_rings
            .par_chunks(shard * d)
            .enumerate()
            .map(|(i, rings)| contract(i * shard, rings))
            .reduce(
                || crate::secret::SecretFields::new([F::zero(); CHALLENGE_RING_DIM]),
                |mut a, b| {
                    for (dst, &src) in a.iter_mut().zip(b.iter()) {
                        *dst += src;
                    }
                    a
                },
            )
    } else {
        contract(0, whole_rings)
    };
    #[cfg(not(feature = "parallel"))]
    let contracted = contract(0, whole_rings);
    let beta = CyclotomicRing::from_slice(&eq_t).sigma_m1();
    let mut acc = super::ring::mul_r64(beta, CyclotomicRing::from_coefficients(*contracted));
    // The last ring has a truncated weight table but still acts on a full input ring.
    let rem = live % d;
    if rem != 0 {
        let tail = &v_w[full * d..][..d];
        for (r, &weight) in eq_r.iter().enumerate() {
            let beta = CyclotomicRing::from_coefficients(core::array::from_fn(|t| {
                if t * stride + r < rem {
                    eq_hi[full] * eq_t[t] * weight
                } else {
                    F::zero()
                }
            }))
            .sigma_m1();
            let values = crate::secret::SecretFields::new(core::array::from_fn(|t| {
                super::ring::field_from_i32_ct(tail[t * stride + r])
            }));
            acc += super::ring::mul_r64(beta, CyclotomicRing::from_coefficients(*values));
        }
    }
    acc
}

/// Evaluate `X_p(u, v)` and `Y_p(u, v)` in `R_64` for a compiled product pair.
#[cfg(feature = "prover")]
pub(crate) fn eval_pair_xy_r64<F: Field + CanonicalEncoding>(
    pair: &CompiledProductPair<F>,
    u: CyclotomicRing<F, CHALLENGE_RING_DIM>,
    anchor_mle_val: CyclotomicRing<F, CHALLENGE_RING_DIM>,
    pads: &PadRingValues<'_, F>,
) -> (
    CyclotomicRing<F, CHALLENGE_RING_DIM>,
    CyclotomicRing<F, CHALLENGE_RING_DIM>,
) {
    let p_x = pads.const_ops[pair.x_op_index];
    let u_x = CyclotomicRing::from_coefficients(u.coefficients().map(|c| c * pair.x_masked));
    let x_val = u_x - p_x;

    let mut y_val =
        CyclotomicRing::from_coefficients(u.coefficients().map(|c| c * pair.y_form.constant));
    y_val += pads.eval_terms(&pair.y_form.pad_terms);
    if !pair.y_form.witness_coeff.is_zero() {
        y_val += CyclotomicRing::from_coefficients(
            anchor_mle_val
                .coefficients()
                .map(|c| c * pair.y_form.witness_coeff),
        );
    }
    (x_val, y_val)
}

/// Evaluate `\Lambda_tot(v)` in `R_64` on a full Group-0 vector the cached pad rings.
#[cfg(feature = "prover")]
pub(crate) fn eval_lambda_tot_r64<F: Field + CanonicalEncoding>(
    quad: &CompiledResidualQuadratic<F>,
    anchor_mle_val: CyclotomicRing<F, CHALLENGE_RING_DIM>,
    pads: &PadRingValues<'_, F>,
) -> CyclotomicRing<F, CHALLENGE_RING_DIM> {
    let mut acc = pads.eval_terms(&quad.total_pad_weights);
    if !quad.total_witness_weight.is_zero() {
        acc += CyclotomicRing::from_coefficients(
            anchor_mle_val
                .coefficients()
                .map(|c| c * quad.total_witness_weight),
        );
    }
    for (op_idx, scal_mult) in quad.scalarity_multipliers.iter().enumerate() {
        let p_op = pads.const_ops[op_idx];
        acc += super::ring::mul_r64(*scal_mult, p_op);
    }
    acc += pads.mask;
    acc
}

#[cfg(test)]
mod pow_tests {
    use super::aggregation_rho_pow_bits;

    #[test]
    fn aggregation_prices_a_strict_128_bit_bound() {
        assert_eq!(aggregation_rho_pow_bits(0), 0);
        let q = akita_projection::Q128_MODULUS;
        for ell in 1..=32 {
            let g = aggregation_rho_pow_bits(ell);
            // Divide ell*2^128 < q*2^g by 2^g, exactly for this range.
            assert!((ell as u128) << (128 - g) < q);
        }
    }
}
