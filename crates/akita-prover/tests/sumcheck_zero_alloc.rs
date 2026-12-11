#![allow(missing_docs)]

use akita_error::AkitaError;
use akita_prover::sumcheck::{
    prove_eq_factored_sumcheck, prove_sumcheck, EqFactoredSumcheckKernel, SumcheckKernel,
    SumcheckProverChannel, SumcheckRole, SumcheckShape,
};
use akita_transcript::{new_prover_channel, ProtocolSiteId, ProverChannel, SITE_FAMILY_SUMCHECK};
use jolt_field::{CanonicalEncoding, ExtField, Field, One, Prime128Offset275 as F, Ring, Zero};
use jolt_poly::{OmittedConstantPoly, UnivariatePoly};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

struct ThreadCountingAlloc;

thread_local! {
    static COUNTING: Cell<bool> = const { Cell::new(false) };
    static ALLOCS: Cell<usize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for ThreadCountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = COUNTING.try_with(|active| {
            if active.get() {
                let _ = ALLOCS.try_with(|count| count.set(count.get() + 1));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = COUNTING.try_with(|active| {
            if active.get() {
                let _ = ALLOCS.try_with(|count| count.set(count.get() + 1));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static ALLOCATOR: ThreadCountingAlloc = ThreadCountingAlloc;

fn start_counting() {
    ALLOCS.with(|c| c.set(0));
    COUNTING.with(|a| a.set(true));
}

fn stop_counting() -> usize {
    COUNTING.with(|a| a.set(false));
    ALLOCS.with(Cell::get)
}

struct NoAllocChannel {
    state: ProverChannel,
    challenges: [F; 4],
}

impl SumcheckProverChannel<F> for NoAllocChannel {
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
        Ok(())
    }

    fn exchange_round_body<Base>(
        &mut self,
        _site: ProtocolSiteId,
        _coefficients: &mut [F],
    ) -> Result<(), AkitaError>
    where
        Base: Field + CanonicalEncoding,
        F: ExtField<Base>,
    {
        Ok(())
    }

    fn round_challenge(&mut self, _invocation: u32, round: u32) -> Result<F, AkitaError> {
        self.challenges
            .get(round as usize)
            .copied()
            .ok_or(AkitaError::InvalidProof)
    }
}

#[test]
fn standard_prover_performs_zero_per_round_driver_allocations() {
    struct CountingStdKernel {
        round_allocs: Vec<usize>,
    }

    impl SumcheckKernel<F> for CountingStdKernel {
        fn num_rounds(&self) -> usize {
            4
        }

        fn degree_bound(&self) -> usize {
            3
        }

        fn input_claim(&self) -> F {
            F::from_u64(31)
        }

        fn round_polynomial(
            &mut self,
            round: usize,
            claim: F,
        ) -> Result<UnivariatePoly<F>, AkitaError> {
            let c0 = F::from_u64(round as u64 + 1);
            let c2 = F::from_u64(round as u64 + 3);
            let c3 = F::from_u64(round as u64 + 5);
            let c1 = claim - c0 - c0 - c2 - c3;
            let poly = UnivariatePoly::new(vec![c0, c1, c2, c3]);
            // Measure driver allocations from kernel output through challenge binding.
            start_counting();
            Ok(poly)
        }

        fn bind_challenge(&mut self, _round: usize, _challenge: F) -> Result<(), AkitaError> {
            self.round_allocs.push(stop_counting());
            Ok(())
        }

        fn finish(&mut self) -> Result<(), AkitaError> {
            Ok(())
        }
    }

    let mut kernel = CountingStdKernel {
        round_allocs: Vec::with_capacity(4),
    };
    let mut channel = NoAllocChannel {
        state: new_prover_channel(b"zero-alloc-std"),
        challenges: [
            F::from_u64(2),
            F::from_u64(5),
            F::from_u64(11),
            F::from_u64(17),
        ],
    };
    prove_sumcheck(
        &mut kernel,
        &mut channel,
        SumcheckShape::new(4, 3).unwrap(),
        1,
    )
    .unwrap();
    assert_eq!(kernel.round_allocs, vec![0, 0, 0, 0]);
}

#[test]
fn eq_factored_prover_performs_zero_per_round_driver_allocations() {
    struct CountingEqKernel {
        equality: [F; 4],
        round: usize,
        round_allocs: Vec<usize>,
    }

    impl EqFactoredSumcheckKernel<F> for CountingEqKernel {
        fn num_rounds(&self) -> usize {
            4
        }

        fn degree_bound(&self) -> usize {
            3
        }

        fn input_claim(&self) -> F {
            F::from_u64(41)
        }

        fn current_tau(&self) -> F {
            self.equality[self.round]
        }

        fn round_polynomial(
            &mut self,
            round: usize,
            _claim: F,
        ) -> Result<OmittedConstantPoly<F>, AkitaError> {
            let poly = OmittedConstantPoly::new(vec![
                F::from_u64(round as u64 + 2),
                F::from_u64(round as u64 + 4),
                F::from_u64(round as u64 + 6),
            ]);
            // Measure driver allocations from kernel output through challenge binding.
            start_counting();
            Ok(poly)
        }

        fn bind_challenge(&mut self, _round: usize, _challenge: F) -> Result<(), AkitaError> {
            self.round_allocs.push(stop_counting());
            self.round += 1;
            Ok(())
        }

        fn finish(&mut self) -> Result<(), AkitaError> {
            Ok(())
        }
    }

    let equality = [
        F::from_u64(3),
        F::from_u64(7),
        F::from_u64(13),
        F::from_u64(19),
    ];
    let mut kernel = CountingEqKernel {
        equality,
        round: 0,
        round_allocs: Vec::with_capacity(4),
    };
    let mut channel = NoAllocChannel {
        state: new_prover_channel(b"zero-alloc-eq"),
        challenges: [
            F::from_u64(2),
            F::from_u64(5),
            F::from_u64(11),
            F::from_u64(17),
        ],
    };
    prove_eq_factored_sumcheck::<F, F, _, _>(
        &mut kernel,
        &equality,
        &mut channel,
        SumcheckShape::new(4, 3).unwrap(),
        2,
    )
    .unwrap();
    assert_eq!(kernel.round_allocs, vec![0, 0, 0, 0]);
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

#[test]
fn standard_prover_zero_alloc_across_empty_short_and_full_outputs() {
    struct InterleavedStdKernel {
        r4: F,
        round_allocs: Vec<usize>,
        expected_wires: [[F; 3]; 6],
        full_round_ptrs: [usize; 6],
    }

    impl SumcheckKernel<F> for InterleavedStdKernel {
        fn num_rounds(&self) -> usize {
            6
        }

        fn degree_bound(&self) -> usize {
            3
        }

        fn input_claim(&self) -> F {
            F::zero()
        }

        fn round_polynomial(
            &mut self,
            round: usize,
            claim: F,
        ) -> Result<UnivariatePoly<F>, AkitaError> {
            let poly = match round {
                // Round 0: empty `UnivariatePoly::zero()` (capacity 0 < 3).
                0 => {
                    assert_eq!(claim, F::zero());
                    self.expected_wires[round] = [F::zero(); 3];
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
                    self.full_round_ptrs[round] = coeffs.as_ptr() as usize;
                    self.expected_wires[round] = [c0, c2, c3];
                    UnivariatePoly::new(coeffs)
                }
                // Round 2: short 1-coefficient constant polynomial (capacity 1 < 3).
                2 => {
                    let c0 = claim * F::from_u64(2).inverse().unwrap();
                    let coeffs = vec![c0];
                    assert_eq!(coeffs.capacity(), 1);
                    self.expected_wires[round] = [c0, F::zero(), F::zero()];
                    UnivariatePoly::new(coeffs)
                }
                // Round 3: short 2-coefficient linear polynomial (capacity 2 < 3).
                3 => {
                    let c0 = F::from_u64(9);
                    let c1 = claim - c0 - c0;
                    let coeffs = vec![c0, c1];
                    assert_eq!(coeffs.capacity(), 2);
                    self.expected_wires[round] = [c0, F::zero(), F::zero()];
                    UnivariatePoly::new(coeffs)
                }
                // Round 4: full-width polynomial chosen so `p(r4) == 0`, enabling
                // another empty round afterward to verify padding buffer clearing.
                4 => {
                    let c2 = F::from_u64(3);
                    let c3 = F::from_u64(5);
                    let r = self.r4;
                    let denom = F::one() - F::from_u64(2) * r;
                    let num = (claim - c2 - c3) * r + c2 * r * r + c3 * r * r * r;
                    let c0 = (F::zero() - num) * denom.inverse().unwrap();
                    let c1 = claim - c0 - c0 - c2 - c3;
                    let coeffs = vec![c0, c1, c2, c3];
                    assert!(coeffs.capacity() >= 3);
                    self.full_round_ptrs[round] = coeffs.as_ptr() as usize;
                    self.expected_wires[round] = [c0, c2, c3];
                    UnivariatePoly::new(coeffs)
                }
                // Round 5: empty `UnivariatePoly::zero()` again after non-zero padded rounds.
                5 => {
                    assert_eq!(claim, F::zero());
                    self.expected_wires[round] = [F::zero(); 3];
                    UnivariatePoly::zero()
                }
                _ => unreachable!(),
            };
            start_counting();
            Ok(poly)
        }

        fn bind_challenge(&mut self, _round: usize, _challenge: F) -> Result<(), AkitaError> {
            self.round_allocs.push(stop_counting());
            Ok(())
        }

        fn finish(&mut self) -> Result<(), AkitaError> {
            Ok(())
        }
    }

    let challenges = [
        F::from_u64(2),
        F::from_u64(5),
        F::from_u64(11),
        F::from_u64(17),
        F::from_u64(7),
        F::from_u64(13),
    ];
    let mut kernel = InterleavedStdKernel {
        r4: challenges[4],
        round_allocs: Vec::with_capacity(6),
        expected_wires: [[F::zero(); 3]; 6],
        full_round_ptrs: [0; 6],
    };
    let mut channel = RecordingNoAllocChannel::new(b"zero-alloc-std-interleaved", challenges);
    let (_, final_claim) = prove_sumcheck(
        &mut kernel,
        &mut channel,
        SumcheckShape::new(6, 3).unwrap(),
        3,
    )
    .unwrap();

    assert_eq!(final_claim, F::zero());
    assert_eq!(kernel.round_allocs, vec![0, 0, 0, 0, 0, 0]);
    assert_eq!(channel.seen_rounds, 6);
    assert_eq!(channel.seen_wires, kernel.expected_wires);
    // Full-width rounds stay zero-copy in place on the kernel's buffer.
    assert_eq!(channel.seen_ptrs[1], kernel.full_round_ptrs[1]);
    assert_eq!(channel.seen_ptrs[4], kernel.full_round_ptrs[4]);
    // Empty and short rounds all reuse the single pre-reserved padding buffer.
    let pad_ptr = channel.seen_ptrs[0];
    assert_eq!(channel.seen_ptrs[2], pad_ptr);
    assert_eq!(channel.seen_ptrs[3], pad_ptr);
    assert_eq!(channel.seen_ptrs[5], pad_ptr);
}

#[test]
fn eq_factored_prover_zero_alloc_across_empty_short_and_full_outputs() {
    struct InterleavedEqKernel {
        equality: [F; 6],
        round: usize,
        round_allocs: Vec<usize>,
        expected_wires: [[F; 3]; 6],
        full_round_ptrs: [usize; 6],
    }

    impl EqFactoredSumcheckKernel<F> for InterleavedEqKernel {
        fn num_rounds(&self) -> usize {
            6
        }

        fn degree_bound(&self) -> usize {
            3
        }

        fn input_claim(&self) -> F {
            F::from_u64(53)
        }

        fn current_tau(&self) -> F {
            self.equality[self.round]
        }

        fn round_polynomial(
            &mut self,
            round: usize,
            _claim: F,
        ) -> Result<OmittedConstantPoly<F>, AkitaError> {
            let poly = match round {
                // Round 0: empty `OmittedConstantPoly` (capacity 0 < 3).
                0 => {
                    self.expected_wires[round] = [F::zero(); 3];
                    OmittedConstantPoly::new(Vec::new())
                }
                // Round 1: short 1-coefficient output (capacity 1 < 3).
                1 => {
                    let q1 = F::from_u64(11);
                    let coeffs = vec![q1];
                    assert_eq!(coeffs.capacity(), 1);
                    self.expected_wires[round] = [q1, F::zero(), F::zero()];
                    OmittedConstantPoly::new(coeffs)
                }
                // Round 2: full-width 3-coefficient output (capacity 3 >= 3, in-place).
                2 => {
                    let coeffs = vec![F::from_u64(2), F::from_u64(4), F::from_u64(6)];
                    assert!(coeffs.capacity() >= 3);
                    self.full_round_ptrs[round] = coeffs.as_ptr() as usize;
                    self.expected_wires[round] = [coeffs[0], coeffs[1], coeffs[2]];
                    OmittedConstantPoly::new(coeffs)
                }
                // Round 3: empty `OmittedConstantPoly` again after non-zero short round.
                3 => {
                    self.expected_wires[round] = [F::zero(); 3];
                    OmittedConstantPoly::new(Vec::new())
                }
                // Round 4: short 2-coefficient output (capacity 2 < 3).
                4 => {
                    let q1 = F::from_u64(13);
                    let q2 = F::from_u64(17);
                    let coeffs = vec![q1, q2];
                    assert_eq!(coeffs.capacity(), 2);
                    self.expected_wires[round] = [q1, q2, F::zero()];
                    OmittedConstantPoly::new(coeffs)
                }
                // Round 5: full-width 3-coefficient output (capacity 3 >= 3, in-place).
                5 => {
                    let coeffs = vec![F::from_u64(3), F::from_u64(5), F::from_u64(7)];
                    assert!(coeffs.capacity() >= 3);
                    self.full_round_ptrs[round] = coeffs.as_ptr() as usize;
                    self.expected_wires[round] = [coeffs[0], coeffs[1], coeffs[2]];
                    OmittedConstantPoly::new(coeffs)
                }
                _ => unreachable!(),
            };
            start_counting();
            Ok(poly)
        }

        fn bind_challenge(&mut self, _round: usize, _challenge: F) -> Result<(), AkitaError> {
            self.round_allocs.push(stop_counting());
            self.round += 1;
            Ok(())
        }

        fn finish(&mut self) -> Result<(), AkitaError> {
            Ok(())
        }
    }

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
    let mut kernel = InterleavedEqKernel {
        equality,
        round: 0,
        round_allocs: Vec::with_capacity(6),
        expected_wires: [[F::zero(); 3]; 6],
        full_round_ptrs: [0; 6],
    };
    let mut channel = RecordingNoAllocChannel::new(b"zero-alloc-eq-interleaved", challenges);
    prove_eq_factored_sumcheck::<F, F, _, _>(
        &mut kernel,
        &equality,
        &mut channel,
        SumcheckShape::new(6, 3).unwrap(),
        4,
    )
    .unwrap();

    assert_eq!(kernel.round_allocs, vec![0, 0, 0, 0, 0, 0]);
    assert_eq!(channel.seen_rounds, 6);
    assert_eq!(channel.seen_wires, kernel.expected_wires);
    // Full-width rounds stay zero-copy in place on the kernel's buffer.
    assert_eq!(channel.seen_ptrs[2], kernel.full_round_ptrs[2]);
    assert_eq!(channel.seen_ptrs[5], kernel.full_round_ptrs[5]);
    // Empty and short rounds all reuse the single pre-reserved padding buffer.
    let pad_ptr = channel.seen_ptrs[0];
    assert_eq!(channel.seen_ptrs[1], pad_ptr);
    assert_eq!(channel.seen_ptrs[3], pad_ptr);
    assert_eq!(channel.seen_ptrs[4], pad_ptr);
}
