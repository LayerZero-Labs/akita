use super::*;

/// Radix-16 reconstruction of a stride-aligned pad polynomial.
fn eval_pad_poly<B: Field, E: jolt_field::ExtField<B>>(
    v_p: &[i32],
    offset: impl Fn(usize, usize) -> usize,
) -> CyclotomicRing<E, CHALLENGE_RING_DIM> {
    let digits = PAD_DIGITS_PER_FIELD_ELEMENT / E::DEGREE;
    CyclotomicRing::from_coefficients(core::array::from_fn(|t| {
        E::from_base_fn(|k| {
            (0..digits).rev().fold(B::zero(), |acc, h| {
                acc.mul_add(
                    B::from_u64(16),
                    super::ring::field_from_i32_ct(v_p[offset(k * digits + h, t)]),
                )
            })
        })
    }))
}

/// Reuse lifted operand pads and converted regular slices across all product rows.
pub(crate) struct PadRingValues<'a, F: Field> {
    locations: &'a [PadSlotLocation],
    ring_dim: usize,
    const_ops: Vec<CyclotomicRing<F, CHALLENGE_RING_DIM>>,
    regular: Vec<CyclotomicRing<F, CHALLENGE_RING_DIM>>,
    mask: CyclotomicRing<F, CHALLENGE_RING_DIM>,
    radix_powers: [F; PAD_DIGITS_PER_FIELD_ELEMENT],
}

impl<'a, F: Field> PadRingValues<'a, F> {
    pub(crate) fn new<
        B: Field + CanonicalEncoding,
        const D1: usize,
        const D2: usize,
        const N: usize,
    >(
        setup: &'a PadCommitmentSetup<B, F, D1, D2, N>,
        v_p: &[i32],
    ) -> Self
    where
        F: jolt_field::ExtField<B>,
    {
        let params = setup.params();
        let stride = params.stride_to_r64();
        let regular_len = params.pad_ring_cols * stride;
        let build_regular = |slice: usize| -> CyclotomicRing<F, CHALLENGE_RING_DIM> {
            CyclotomicRing::from_coefficients(core::array::from_fn(|t| {
                let idx = slice / stride * params.ring_dim + t * stride + slice % stride;
                super::ring::field_from_i32_ct(v_p[idx])
            }))
        };
        let build_const_op =
            |op: usize| eval_pad_poly::<B, F>(v_p, |h, t| params.const_op_scalar_offset(op, h, t));
        #[cfg(feature = "parallel")]
        let (regular, const_ops) = if akita_constant_time::in_secret_pool() {
            use rayon::prelude::*;
            let regular = if regular_len >= 64 {
                (0..regular_len)
                    .into_par_iter()
                    .map(build_regular)
                    .collect()
            } else {
                (0..regular_len).map(build_regular).collect()
            };
            let const_ops = if params.num_operand_pads >= 8 {
                (0..params.num_operand_pads)
                    .into_par_iter()
                    .map(build_const_op)
                    .collect()
            } else {
                (0..params.num_operand_pads).map(build_const_op).collect()
            };
            (regular, const_ops)
        } else {
            (
                (0..regular_len).map(build_regular).collect(),
                (0..params.num_operand_pads).map(build_const_op).collect(),
            )
        };
        #[cfg(not(feature = "parallel"))]
        let (regular, const_ops) = (
            (0..regular_len).map(build_regular).collect(),
            (0..params.num_operand_pads).map(build_const_op).collect(),
        );
        let mask = eval_pad_poly::<B, F>(v_p, |h, t| params.mask_g_scalar_offset(h, t));
        let radix_powers = setup.radix_weights();
        Self {
            locations: setup.pad_locations(),
            ring_dim: params.ring_dim,
            const_ops,
            regular,
            mask,
            radix_powers,
        }
    }

    fn eval_terms(&self, terms: &[(PadIndex, F)]) -> CyclotomicRing<F, CHALLENGE_RING_DIM> {
        let d = self.ring_dim;
        let stride = d / CHALLENGE_RING_DIM;
        debug_assert!(d.is_multiple_of(PAD_DIGITS_PER_FIELD_ELEMENT));
        debug_assert!(PAD_DIGITS_PER_FIELD_ELEMENT.is_multiple_of(stride));
        let digits_per_slice = PAD_DIGITS_PER_FIELD_ELEMENT / stride;
        let mut betas = alloc::collections::BTreeMap::new();
        let mut acc = CyclotomicRing::<F, CHALLENGE_RING_DIM>::zero();
        for &(pad, coeff) in terms {
            match self.locations[pad.0] {
                PadSlotLocation::ConstOp { op_index } => {
                    acc += CyclotomicRing::from_coefficients(
                        self.const_ops[op_index].coefficients().map(|c| c * coeff),
                    );
                }
                PadSlotLocation::Regular { regular_slot } => {
                    let base = regular_slot * PAD_DIGITS_PER_FIELD_ELEMENT;
                    let col = base / d;
                    let lane_base = (base % d) / stride;
                    for r in 0..stride {
                        let slice = col * stride + r;
                        let beta = betas
                            .entry(slice)
                            .or_insert_with(|| [F::zero(); CHALLENGE_RING_DIM]);
                        for q in 0..digits_per_slice {
                            beta[lane_base + q] += coeff * self.radix_powers[q * stride + r];
                        }
                    }
                }
            }
        }
        #[cfg(feature = "parallel")]
        if betas.len() >= 8 && akita_constant_time::in_secret_pool() {
            use crate::secret::SecretFields;
            use rayon::prelude::*;
            let entries: Vec<_> = betas.into_iter().collect();
            let sum = entries
                .par_iter()
                .map(|&(slice, beta)| {
                    SecretFields::new(
                        *super::ring::mul_r64(
                            CyclotomicRing::from_coefficients(beta).sigma_m1(),
                            self.regular[slice],
                        )
                        .coefficients(),
                    )
                })
                .reduce(
                    || SecretFields::new([F::zero(); CHALLENGE_RING_DIM]),
                    |mut a, b| {
                        for (dst, &src) in a.iter_mut().zip(b.iter()) {
                            *dst += src;
                        }
                        a
                    },
                );
            acc += CyclotomicRing::from_coefficients(*sum);
            return acc;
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

impl<F: Field> Drop for PadRingValues<'_, F> {
    fn drop(&mut self) {
        for ring in self.const_ops.iter_mut().chain(&mut self.regular) {
            crate::secret::wipe_fields(ring.coefficients_mut());
        }
        crate::secret::wipe_fields(self.mask.coefficients_mut());
    }
}

/// Lift the `HIGH_TO_LOW` multilinear evaluation functional `w̃_k(eval_point_htl)` to `R_64`
/// and evaluate on `v_w: &[i32]` (length `w_k_padded_len`, with active prefix `w_k_len`).
pub(crate) fn eval_residual_mle_r64_i32<
    B: Field + CanonicalEncoding,
    F: jolt_field::Unreduced,
    const D1: usize,
    const D2: usize,
    const N: usize,
>(
    residual: &ResidualCommitmentSetup<B, D1, D2, N>,
    eval_point_htl: &[F],
    v_w: &[i32],
) -> CyclotomicRing<F, CHALLENGE_RING_DIM> {
    let d = residual.ring_dim();
    let log_d = d.trailing_zeros() as usize;
    let stride = d / CHALLENGE_RING_DIM;
    let log_stride = stride.trailing_zeros() as usize;
    let mut point: Vec<_> = eval_point_htl.iter().rev().copied().collect();
    let live = residual.w_k_len().min(1 << point.len());
    point.resize(point.len().max(log_d), F::zero());
    let eq_hi = akita_zk_common::sumcheck::eq_table_le(&point[log_d..]);
    let eq_t = akita_zk_common::sumcheck::eq_table_le(&point[log_stride..log_d]);
    let eq_r = akita_zk_common::sumcheck::eq_table_le(&point[..log_stride]);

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
pub(crate) fn eval_pair_xy_r64<F: Field>(
    pair: &CompiledProductPair<F>,
    u: CyclotomicRing<F, CHALLENGE_RING_DIM>,
    residual_mle_val: CyclotomicRing<F, CHALLENGE_RING_DIM>,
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
            residual_mle_val
                .coefficients()
                .map(|c| c * pair.y_form.witness_coeff),
        );
    }
    (x_val, y_val)
}

/// Evaluate `\Lambda_tot(v)` in `R_64` on a full Group-0 vector the cached pad rings.
pub(crate) fn eval_lambda_tot_r64<F: Field>(
    quad: &CompiledResidualQuadratic<F>,
    residual_mle_val: CyclotomicRing<F, CHALLENGE_RING_DIM>,
    pads: &PadRingValues<'_, F>,
) -> CyclotomicRing<F, CHALLENGE_RING_DIM> {
    let mut acc = pads.eval_terms(&quad.total_pad_weights);
    if !quad.total_witness_weight.is_zero() {
        acc += CyclotomicRing::from_coefficients(
            residual_mle_val
                .coefficients()
                .map(|c| c * quad.total_witness_weight),
        );
    }
    if !quad.scalarity_scales.is_empty() {
        let mut combined = CyclotomicRing::zero();
        for (&scale, pad) in quad.scalarity_scales.iter().zip(&pads.const_ops) {
            combined += pad.scale(&scale);
        }
        acc += super::ring::mul_r64(quad.rho_scal_conj, combined);
    }
    acc += pads.mask;
    acc
}
