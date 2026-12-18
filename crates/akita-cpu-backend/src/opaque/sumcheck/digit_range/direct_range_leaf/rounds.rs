use super::*;
use jolt_poly::OmittedConstantPoly;

impl<E: Field + Ring + Unreduced> LowBasisRangeCheckProver<E> {
    pub(in crate::opaque::sumcheck::digit_range) fn round_polynomial(
        &mut self,
    ) -> Result<OmittedConstantPoly<E>, AkitaError> {
        if let Some(poly) = self.cached_round_poly.take() {
            Ok(poly)
        } else {
            self.compute_current_round_eq_poly_from_state()
        }
    }

    fn compute_current_round_eq_poly_from_state(
        &mut self,
    ) -> Result<OmittedConstantPoly<E>, AkitaError> {
        let kernel = self.round_kernel(self.rounds_completed);
        let rounds_completed = self.rounds_completed;
        let phase = match kernel {
            RoundKernel::OctetPrefix => "octet-prefix",
            RoundKernel::LivePrefix => "live-prefix",
            RoundKernel::Dense => "dense",
        };
        let _span = tracing::info_span!(
            "digit_range_direct_leaf_round",
            round = rounds_completed,
            phase
        )
        .entered();
        let mut storage = std::mem::replace(
            &mut self.range_image,
            LowBasisRangeImageStorage::Materialized(Vec::new()),
        );
        let poly = match (&mut storage, kernel) {
            (LowBasisRangeImageStorage::OctetPrefix(prefix), _) => {
                self.compute_octet_prefix_round(prefix)
            }
            (LowBasisRangeImageStorage::Materialized(range_image), RoundKernel::LivePrefix) => {
                let range_image = range_image.as_slice();
                let precomputation = &self.range_poly;
                let sums = self.compute_round_live_prefix(range_image.len().div_ceil(2), |_| {
                    move |pair, weight, sums| {
                        let left = range_image[2 * pair];
                        let right = range_image
                            .get(2 * pair + 1)
                            .copied()
                            .unwrap_or_else(E::zero);
                        precomputation.accumulate_entry_terms(sums, left, right - left, weight);
                    }
                });
                Ok(precomputation.round_poly_from_sums(&sums, LinearSum::Taylor))
            }
            (LowBasisRangeImageStorage::Materialized(range_image), _) => {
                Ok(compute_range_round_polynomial_from_range_image(
                    &self.split_eq,
                    &self.range_poly,
                    |j| (range_image[2 * j], range_image[2 * j + 1]),
                ))
            }
            // Every device round leaves its successor's polynomial cached.
            (LowBasisRangeImageStorage::Device(_), _) => Err(AkitaError::Internal(
                "range device left no cached round polynomial".into(),
            )),
        };
        self.range_image = storage;
        poly
    }

    /// Keep the table on a device that has just served the next round, or
    /// take it back for the host tail.
    pub(super) fn device_storage(
        &self,
        device: Box<dyn RangeDevice<E>>,
    ) -> Result<LowBasisRangeImageStorage<E>, AkitaError> {
        let next_round = self.rounds_completed + 1;
        Ok(
            if next_round >= LAST_DEVICE_ROUND
                || next_round + 1 >= self.num_vars
                || device.live_entries() <= HOST_TAIL_ENTRIES
            {
                LowBasisRangeImageStorage::Materialized(device.into_values()?)
            } else {
                LowBasisRangeImageStorage::Device(device)
            },
        )
    }
}

/// A prover built by [`LowBasisRangeCheckProver::new`] has no device, so its
/// rounds cannot fail.
impl<E: Field + Ring + Unreduced + Fold> EqFactoredSumcheckInstanceProver<E>
    for LowBasisRangeCheckProver<E>
{
    fn num_rounds(&self) -> usize {
        self.num_vars
    }

    fn degree_bound(&self) -> usize {
        self.basis / 2
    }

    fn input_claim(&self) -> E {
        E::zero()
    }

    fn current_tau(&self) -> E {
        self.split_eq.current_tau()
    }

    fn compute_round_eq_factored(&mut self, round: usize, _claim: E) -> OmittedConstantPoly<E> {
        debug_assert_eq!(round, self.rounds_completed);
        self.round_polynomial()
            .expect("a range prover without a device computes every round")
    }

    fn ingest_challenge(&mut self, round: usize, r: E) {
        debug_assert_eq!(round, self.rounds_completed);
        self.bind_challenge(r)
            .expect("a range prover without a device binds every round");
    }
}

impl<E: Field + Ring + Unreduced + Fold> LowBasisRangeCheckProver<E> {
    pub(in crate::opaque::sumcheck::digit_range) fn bind_challenge(
        &mut self,
        r: E,
    ) -> Result<(), AkitaError> {
        let _span = tracing::info_span!(
            "digit_range_direct_leaf_fold",
            round = self.rounds_completed
        )
        .entered();
        let current_kernel = self.round_kernel(self.rounds_completed);
        let next_kernel = self.round_kernel(self.rounds_completed + 1);
        let storage = std::mem::replace(
            &mut self.range_image,
            LowBasisRangeImageStorage::Materialized(Vec::new()),
        );
        self.range_image = match storage {
            LowBasisRangeImageStorage::OctetPrefix(prefix) => {
                self.ingest_octet_prefix_challenge(prefix, r)?
            }
            LowBasisRangeImageStorage::Materialized(table) => {
                LowBasisRangeImageStorage::Materialized(self.ingest_generic_challenge(
                    table,
                    r,
                    current_kernel,
                    next_kernel,
                ))
            }
            LowBasisRangeImageStorage::Device(mut device) => {
                let (first, second) = self
                    .split_eq
                    .remaining_eq_tables_after(1)
                    .ok_or_else(|| AkitaError::Internal("range device has no next round".into()))?;
                if let Some(sums) = device.bind(r, first, second)? {
                    self.split_eq.bind(r);
                    self.cached_round_poly = Some(
                        self.range_poly
                            .round_poly_from_reduced(|k| sums[k], LinearSum::Taylor),
                    );
                    self.device_storage(device)?
                } else {
                    LowBasisRangeImageStorage::Materialized(self.ingest_generic_challenge(
                        device.into_values()?,
                        r,
                        current_kernel,
                        next_kernel,
                    ))
                }
            }
        };
        if self.in_x_phase() {
            self.live_x_cols = self.live_x_cols.div_ceil(2);
        }
        self.rounds_completed += 1;
        if self.rounds_completed < self.num_vars {
            if self.cached_round_poly.is_none() {
                self.cached_round_poly = Some(self.compute_current_round_eq_poly_from_state()?);
            }
        } else {
            self.cached_round_poly = None;
        }
        Ok(())
    }

    fn ingest_generic_challenge(
        &mut self,
        mut range_image: Vec<E>,
        r: E,
        current: RoundKernel,
        next: RoundKernel,
    ) -> Vec<E> {
        self.split_eq.bind(r);
        let fuse_next_live_prefix =
            current == RoundKernel::LivePrefix && next == RoundKernel::LivePrefix;
        if fuse_next_live_prefix {
            let range_image = range_image.as_slice();
            let (next_range_image, round_poly) = self
                .fuse_live_prefix_and_compute_round(range_image.len().div_ceil(2), |_| {
                    move |entry| fold_prefix_pair_with_zero_padding(range_image, 2 * entry, r)
                });
            self.cached_round_poly = Some(round_poly);
            next_range_image
        } else if current == RoundKernel::LivePrefix {
            Self::fold_live_prefix(&range_image, r)
        } else {
            fold_evals_in_place(&mut range_image, r);
            range_image
        }
    }
}
