#![allow(missing_docs)]

use akita_error::AkitaError;
use akita_params::SumcheckShape;
use akita_prover::sumcheck::{
    prove_eq_factored_sumcheck, prove_sumcheck, EqFactoredSumcheckKernel, SumcheckKernel,
};
use akita_transcript::{new_prover_channel, ProtocolSiteId, ProverChannel, SITE_FAMILY_SUMCHECK};
use akita_types::sumcheck::{SumcheckProverChannel, SumcheckRole};
use jolt_field::{CanonicalEncoding, ExtField, Field, One, Prime128Offset275 as F, Ring, Zero};
use jolt_poly::{OmittedConstantPoly, UnivariatePoly};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

struct ThreadCountingAlloc;

thread_local! {
    static ALLOCS: Cell<Option<usize>> = const { Cell::new(None) };
}

fn record_allocation() {
    // The const, drop-free thread-local cell needs no heap storage. try_with
    // tolerates thread teardown and saturating addition cannot panic on overflow.
    let _ = ALLOCS.try_with(|count| {
        count.set(count.get().map(|n| n.saturating_add(1)));
    });
}

// SAFETY: Every allocation comes from System. Counting neither allocates nor
// unwinds, and we return System's pointers unchanged, including null on failure.
unsafe impl GlobalAlloc for ThreadCountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record_allocation();
        // SAFETY: The caller supplies a valid, nonzero layout. We pass it unchanged.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: The caller returns a live System pointer with its original layout.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        record_allocation();
        // SAFETY: We forward the live System pointer, original layout and caller's
        // valid nonzero new size without changing the pointer's provenance.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static ALLOCATOR: ThreadCountingAlloc = ThreadCountingAlloc;

fn stop_counting() -> usize {
    ALLOCS
        .with(Cell::take)
        .expect("driver did not bind the input claim")
}

struct RecordingNoAllocChannel<const N: usize> {
    state: ProverChannel,
    challenges: [F; N],
    seen_wires: [[F; 3]; N],
    seen_ptrs: [usize; N],
    seen_rounds: usize,
}

impl<const N: usize> RecordingNoAllocChannel<N> {
    fn new(label: &'static [u8], challenges: [F; N]) -> Self {
        Self {
            state: new_prover_channel(label),
            challenges,
            seen_wires: [[F::zero(); 3]; N],
            seen_ptrs: [0; N],
            seen_rounds: 0,
        }
    }
}

impl<const N: usize> SumcheckProverChannel<F> for RecordingNoAllocChannel<N> {
    fn state_mut(&mut self) -> &mut ProverChannel {
        &mut self.state
    }

    fn sumcheck_site(&self, invocation: u32, round: u32, role: SumcheckRole) -> ProtocolSiteId {
        ProtocolSiteId {
            family: SITE_FAMILY_SUMCHECK,
            invocation,
            round,
            detail: role as u32,
            ..ProtocolSiteId::default()
        }
    }

    fn bind_input_claim<Base>(
        &mut self,
        _site: ProtocolSiteId,
        _claim: &F,
    ) -> Result<(), AkitaError>
    where
        Base: Field + CanonicalEncoding,
        F: ExtField<Base>,
    {
        // Both drivers reserve their buffers before binding. Count continuously
        // through every challenge append, kernel completion and driver return.
        ALLOCS.with(|count| assert_eq!(count.replace(Some(0)), None));
        Ok(())
    }

    fn exchange_round_body<Base>(
        &mut self,
        _site: ProtocolSiteId,
        coefficients: &mut [F],
    ) -> Result<(), AkitaError>
    where
        Base: Field + CanonicalEncoding,
        F: ExtField<Base>,
    {
        assert_eq!(coefficients.len(), 3);
        let idx = self.seen_rounds;
        self.seen_ptrs[idx] = coefficients.as_ptr() as usize;
        self.seen_wires[idx].copy_from_slice(coefficients);
        self.seen_rounds += 1;
        Ok(())
    }

    fn round_challenge(&mut self, _invocation: u32, round: u32) -> Result<F, AkitaError> {
        self.challenges
            .get(round as usize)
            .copied()
            .ok_or(AkitaError::InvalidProof)
    }
}

// Build the polynomials before proving so that moving them into the driver
// costs no allocations, even when successive rounds have different widths.
struct StandardKernel<const N: usize> {
    input_claim: F,
    rounds: std::array::IntoIter<(F, UnivariatePoly<F>), N>,
    bound: usize,
}

impl<const N: usize> SumcheckKernel<F> for StandardKernel<N> {
    fn num_rounds(&self) -> usize {
        N
    }

    fn degree_bound(&self) -> usize {
        3
    }

    fn input_claim(&self) -> F {
        self.input_claim
    }

    fn round_polynomial(
        &mut self,
        round: usize,
        claim: F,
    ) -> Result<UnivariatePoly<F>, AkitaError> {
        assert_eq!(round, self.bound);
        let (expected_claim, poly) = self.rounds.next().ok_or(AkitaError::InvalidProof)?;
        assert_eq!(claim, expected_claim);
        Ok(poly)
    }

    fn bind_challenge(&mut self, round: usize, _challenge: F) -> Result<(), AkitaError> {
        assert_eq!(round, self.bound);
        self.bound += 1;
        Ok(())
    }

    fn finish(&mut self) -> Result<(), AkitaError> {
        assert_eq!(self.bound, N);
        Ok(())
    }
}

struct EqKernel<const N: usize> {
    input_claim: F,
    equality: [F; N],
    rounds: std::array::IntoIter<OmittedConstantPoly<F>, N>,
    bound: usize,
}

impl<const N: usize> EqFactoredSumcheckKernel<F> for EqKernel<N> {
    fn num_rounds(&self) -> usize {
        N
    }

    fn degree_bound(&self) -> usize {
        3
    }

    fn input_claim(&self) -> F {
        self.input_claim
    }

    fn current_tau(&self) -> F {
        self.equality[self.bound]
    }

    fn round_polynomial(
        &mut self,
        round: usize,
        _claim: F,
    ) -> Result<OmittedConstantPoly<F>, AkitaError> {
        assert_eq!(round, self.bound);
        self.rounds.next().ok_or(AkitaError::InvalidProof)
    }

    fn bind_challenge(&mut self, round: usize, _challenge: F) -> Result<(), AkitaError> {
        assert_eq!(round, self.bound);
        self.bound += 1;
        Ok(())
    }

    fn finish(&mut self) -> Result<(), AkitaError> {
        assert_eq!(self.bound, N);
        Ok(())
    }
}

#[test]
fn standard_prover_performs_zero_per_round_driver_allocations() {
    let challenges = [2, 5, 11, 17].map(F::from_u64);
    let input_claim = F::from_u64(31);
    let mut claim = input_claim;
    let rounds: [_; 4] = std::array::from_fn(|round| {
        let c0 = F::from_u64(round as u64 + 1);
        let c2 = F::from_u64(round as u64 + 3);
        let c3 = F::from_u64(round as u64 + 5);
        let c1 = claim - c0 - c0 - c2 - c3;
        let poly = UnivariatePoly::new(vec![c0, c1, c2, c3]);
        let previous_claim = claim;
        claim = poly.evaluate(challenges[round]);
        (previous_claim, poly)
    });
    let mut kernel = StandardKernel {
        input_claim,
        rounds: rounds.into_iter(),
        bound: 0,
    };
    let mut channel = RecordingNoAllocChannel::new(b"zero-alloc-std", challenges);
    let (point, final_claim) = prove_sumcheck::<F, F, _, _>(
        &mut kernel,
        &mut channel,
        SumcheckShape::new(4, 3).unwrap(),
        1,
    )
    .unwrap();
    assert_eq!(stop_counting(), 0);
    assert_eq!(point, challenges);
    assert_eq!(final_claim, claim);
}

#[test]
fn eq_factored_prover_performs_zero_per_round_driver_allocations() {
    let equality = [3, 7, 13, 19].map(F::from_u64);
    let challenges = [2, 5, 11, 17].map(F::from_u64);
    let rounds: [_; 4] = std::array::from_fn(|round| {
        OmittedConstantPoly::new(vec![
            F::from_u64(round as u64 + 2),
            F::from_u64(round as u64 + 4),
            F::from_u64(round as u64 + 6),
        ])
    });
    let mut kernel = EqKernel {
        input_claim: F::from_u64(41),
        equality,
        rounds: rounds.into_iter(),
        bound: 0,
    };
    let mut channel = RecordingNoAllocChannel::new(b"zero-alloc-eq", challenges);
    let (point, _) = prove_eq_factored_sumcheck::<F, F, _, _>(
        &mut kernel,
        &equality,
        &mut channel,
        SumcheckShape::new(4, 3).unwrap(),
        2,
    )
    .unwrap();
    assert_eq!(stop_counting(), 0);
    assert_eq!(point, challenges);
}

#[test]
fn standard_prover_zero_alloc_across_empty_short_and_full_outputs() {
    let challenges = [
        F::from_u64(2),
        F::from_u64(5),
        F::from_u64(11),
        F::from_u64(17),
        F::from_u64(7),
        F::from_u64(13),
    ];
    let mut expected_wires = [[F::zero(); 3]; 6];
    let mut full_round_ptrs = [0; 6];
    let mut claim = F::zero();
    let rounds: [_; 6] = std::array::from_fn(|round| {
        let poly = match round {
            // Round 0: empty `UnivariatePoly::zero()` (capacity 0 < 3).
            0 => {
                assert_eq!(claim, F::zero());
                expected_wires[round] = [F::zero(); 3];
                UnivariatePoly::zero()
            }
            // Round 1: full-width 4-coefficient polynomial (capacity 4 >= 3, in-place).
            1 => {
                let c0 = F::from_u64(4);
                let c2 = F::from_u64(6);
                let c3 = F::from_u64(8);
                let c1 = claim - c0 - c0 - c2 - c3;
                let coeffs = vec![c0, c1, c2, c3];
                assert!(coeffs.capacity() >= 3);
                full_round_ptrs[round] = coeffs.as_ptr() as usize;
                expected_wires[round] = [c0, c2, c3];
                UnivariatePoly::new(coeffs)
            }
            // Round 2: short 1-coefficient constant polynomial (capacity 1 < 3).
            2 => {
                let c0 = claim * F::from_u64(2).inverse().unwrap();
                let coeffs = vec![c0];
                assert_eq!(coeffs.capacity(), 1);
                expected_wires[round] = [c0, F::zero(), F::zero()];
                UnivariatePoly::new(coeffs)
            }
            // Round 3: short 2-coefficient linear polynomial (capacity 2 < 3).
            3 => {
                let c0 = F::from_u64(9);
                let c1 = claim - c0 - c0;
                let coeffs = vec![c0, c1];
                assert_eq!(coeffs.capacity(), 2);
                expected_wires[round] = [c0, F::zero(), F::zero()];
                UnivariatePoly::new(coeffs)
            }
            // Round 4: full-width polynomial chosen so `p(r4) == 0`, enabling
            // another empty round afterward to verify padding buffer clearing.
            4 => {
                let c2 = F::from_u64(3);
                let c3 = F::from_u64(5);
                let r = challenges[4];
                let denom = F::one() - F::from_u64(2) * r;
                let num = (claim - c2 - c3) * r + c2 * r * r + c3 * r * r * r;
                let c0 = (F::zero() - num) * denom.inverse().unwrap();
                let c1 = claim - c0 - c0 - c2 - c3;
                let coeffs = vec![c0, c1, c2, c3];
                assert!(coeffs.capacity() >= 3);
                full_round_ptrs[round] = coeffs.as_ptr() as usize;
                expected_wires[round] = [c0, c2, c3];
                UnivariatePoly::new(coeffs)
            }
            // Round 5: empty `UnivariatePoly::zero()` again after non-zero padded rounds.
            5 => {
                assert_eq!(claim, F::zero());
                expected_wires[round] = [F::zero(); 3];
                UnivariatePoly::zero()
            }
            _ => unreachable!(),
        };
        let previous_claim = claim;
        claim = poly.evaluate(challenges[round]);
        (previous_claim, poly)
    });
    let mut kernel = StandardKernel {
        input_claim: F::zero(),
        rounds: rounds.into_iter(),
        bound: 0,
    };
    let mut channel = RecordingNoAllocChannel::new(b"zero-alloc-std-interleaved", challenges);
    let (point, final_claim) = prove_sumcheck::<F, F, _, _>(
        &mut kernel,
        &mut channel,
        SumcheckShape::new(6, 3).unwrap(),
        3,
    )
    .unwrap();
    assert_eq!(stop_counting(), 0);
    assert_eq!(point, challenges);

    assert_eq!(final_claim, F::zero());
    assert_eq!(channel.seen_rounds, 6);
    assert_eq!(channel.seen_wires, expected_wires);
    // Full-width rounds stay zero-copy in place on the kernel's buffer.
    assert_eq!(channel.seen_ptrs[1], full_round_ptrs[1]);
    assert_eq!(channel.seen_ptrs[4], full_round_ptrs[4]);
    // Empty and short rounds all reuse the single pre-reserved padding buffer.
    let pad_ptr = channel.seen_ptrs[0];
    assert_eq!(channel.seen_ptrs[2], pad_ptr);
    assert_eq!(channel.seen_ptrs[3], pad_ptr);
    assert_eq!(channel.seen_ptrs[5], pad_ptr);
}

#[test]
fn eq_factored_prover_zero_alloc_across_empty_short_and_full_outputs() {
    let equality = [
        F::from_u64(3),
        F::from_u64(7),
        F::from_u64(13),
        F::from_u64(19),
        F::from_u64(23),
        F::from_u64(29),
    ];
    let challenges = [
        F::from_u64(2),
        F::from_u64(5),
        F::from_u64(11),
        F::from_u64(17),
        F::from_u64(31),
        F::from_u64(37),
    ];
    let mut expected_wires = [[F::zero(); 3]; 6];
    let mut full_round_ptrs = [0; 6];
    let rounds: [_; 6] = std::array::from_fn(|round| {
        match round {
            // Round 0: empty `OmittedConstantPoly` (capacity 0 < 3).
            0 => {
                expected_wires[round] = [F::zero(); 3];
                OmittedConstantPoly::new(Vec::new())
            }
            // Round 1: short 1-coefficient output (capacity 1 < 3).
            1 => {
                let q1 = F::from_u64(11);
                let coeffs = vec![q1];
                assert_eq!(coeffs.capacity(), 1);
                expected_wires[round] = [q1, F::zero(), F::zero()];
                OmittedConstantPoly::new(coeffs)
            }
            // Round 2: full-width 3-coefficient output (capacity 3 >= 3, in-place).
            2 => {
                let coeffs = vec![F::from_u64(2), F::from_u64(4), F::from_u64(6)];
                assert!(coeffs.capacity() >= 3);
                full_round_ptrs[round] = coeffs.as_ptr() as usize;
                expected_wires[round] = [coeffs[0], coeffs[1], coeffs[2]];
                OmittedConstantPoly::new(coeffs)
            }
            // Round 3: empty `OmittedConstantPoly` again after non-zero short round.
            3 => {
                expected_wires[round] = [F::zero(); 3];
                OmittedConstantPoly::new(Vec::new())
            }
            // Round 4: short 2-coefficient output (capacity 2 < 3).
            4 => {
                let q1 = F::from_u64(13);
                let q2 = F::from_u64(17);
                let coeffs = vec![q1, q2];
                assert_eq!(coeffs.capacity(), 2);
                expected_wires[round] = [q1, q2, F::zero()];
                OmittedConstantPoly::new(coeffs)
            }
            // Round 5: full-width 3-coefficient output (capacity 3 >= 3, in-place).
            5 => {
                let coeffs = vec![F::from_u64(3), F::from_u64(5), F::from_u64(7)];
                assert!(coeffs.capacity() >= 3);
                full_round_ptrs[round] = coeffs.as_ptr() as usize;
                expected_wires[round] = [coeffs[0], coeffs[1], coeffs[2]];
                OmittedConstantPoly::new(coeffs)
            }
            _ => unreachable!(),
        }
    });
    let mut kernel = EqKernel {
        input_claim: F::from_u64(53),
        equality,
        rounds: rounds.into_iter(),
        bound: 0,
    };
    let mut channel = RecordingNoAllocChannel::new(b"zero-alloc-eq-interleaved", challenges);
    let (point, _) = prove_eq_factored_sumcheck::<F, F, _, _>(
        &mut kernel,
        &equality,
        &mut channel,
        SumcheckShape::new(6, 3).unwrap(),
        4,
    )
    .unwrap();
    assert_eq!(stop_counting(), 0);
    assert_eq!(point, challenges);

    assert_eq!(channel.seen_rounds, 6);
    assert_eq!(channel.seen_wires, expected_wires);
    // Full-width rounds stay zero-copy in place on the kernel's buffer.
    assert_eq!(channel.seen_ptrs[2], full_round_ptrs[2]);
    assert_eq!(channel.seen_ptrs[5], full_round_ptrs[5]);
    // Empty and short rounds all reuse the single pre-reserved padding buffer.
    let pad_ptr = channel.seen_ptrs[0];
    assert_eq!(channel.seen_ptrs[1], pad_ptr);
    assert_eq!(channel.seen_ptrs[3], pad_ptr);
    assert_eq!(channel.seen_ptrs[4], pad_ptr);
}
