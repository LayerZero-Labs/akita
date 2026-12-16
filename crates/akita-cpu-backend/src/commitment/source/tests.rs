use super::*;
use crate::commitment::{
    ExternalInnerCommitmentInput, ExternalInnerCommitmentOperation, ExternalOperationIdentity,
};
use crate::{DensePoly, OneHotPoly};
use jolt_field::{Fp64, Ring};
use std::sync::atomic::{AtomicUsize, Ordering};

type F = Fp64<4294967197>;

fn plan() -> CommitInnerPlan {
    CommitInnerPlan {
        ring_dimension: 64,
        num_live_blocks: 1,
        n_a: 2,
        num_positions_per_block: 1,
        num_digits_inner: 11,
        log_basis_inner: 3,
        inner_modulus: akita_params::InnerCommitModulus::Field,
    }
}

#[test]
fn only_short_norm_sources_may_use_a_partial_logical_domain() {
    for class in [
        CommitSourceClass::Dense,
        CommitSourceClass::OneHot { chunk_size: 8 },
    ] {
        assert!(CommitSourceDescriptor::new(6, 64, 32, class, "partial").is_err());
    }

    let short =
        CommitSourceDescriptor::new(6, 64, 32, CommitSourceClass::ShortNorm, "partial").unwrap();
    assert_eq!(short.live_coefficient_len(), 32);
    assert_eq!(short.total_coefficient_len(), 64);
}

#[test]
fn short_norm_representation_rejects_forged_extrema_before_dispatch() {
    let error = match ShortNormRepresentation::new(&[0x03], 1, 1, 64, 3, 0, 1) {
        Err(error) => error,
        Ok(_) => panic!("forged short-norm extrema must be rejected"),
    };
    assert!(
        matches!(error, AkitaError::InvalidInput(message) if message.contains("decoded stored bounds"))
    );
}

#[test]
fn short_norm_representation_rejects_hidden_complete_tail_digit() {
    let error = match ShortNormRepresentation::new(&[0x19], 1, 2, 64, 3, 0, 1) {
        Err(error) => error,
        Ok(_) => panic!("stored short-norm extrema must cover every decoded coefficient"),
    };
    assert!(
        matches!(error, AkitaError::InvalidInput(message) if message.contains("decoded stored bounds"))
    );

    let error = match ShortNormRepresentation::new(&[0x19], 1, 1, 64, 3, 0, 1) {
        Err(error) => error,
        Ok(_) => panic!("unused packed bits must use the canonical zero encoding"),
    };
    assert!(
        matches!(error, AkitaError::InvalidInput(message) if message.contains("non-canonical trailing bits"))
    );
}

#[test]
fn dense_source_borrows_coefficients_without_copying() {
    let poly = DensePoly::<F>::from_field_evals(6, vec![F::from_u64(1); 64]).unwrap();
    let descriptor = poly.descriptor().unwrap();
    assert_eq!(descriptor.num_vars(), 6);
    assert_eq!(descriptor.live_coefficient_len(), 64);
    assert_eq!(descriptor.class(), CommitSourceClass::Dense);

    let available = poly.available_polynomial_types(&plan()).unwrap();
    assert_eq!(
        available.as_slice(),
        &[PolynomialType::Dense(DenseType::Coefficients)]
    );
    let selected = available.select(0).unwrap();
    let PolynomialRepresentation::Dense(DenseRepresentation::Coefficients(source)) =
        poly.represent_as(selected, &plan()).unwrap()
    else {
        panic!("dense source selected the wrong physical representation");
    };
    assert!(std::ptr::eq(
        source.coefficients().as_ptr(),
        poly.field_coeffs().as_ptr()
    ));
}

macro_rules! assert_onehot_width {
    ($index:ty, $width:ident, $variant:ident) => {{
        let poly = OneHotPoly::<F, $index>::new(8, vec![None; 8]).unwrap();
        let available = poly.available_polynomial_types(&plan()).unwrap();
        assert_eq!(
            available.as_slice(),
            &[PolynomialType::OneHot(
                OneHotType::new(8, OneHotIndexWidth::$width).unwrap()
            )]
        );
        let selected = available.select(0).unwrap();
        let PolynomialRepresentation::OneHot(representation) =
            poly.represent_as(selected, &plan()).unwrap()
        else {
            panic!("one-hot source selected the wrong representation");
        };
        let UnitPositionSlice::$variant(positions) = representation.positions else {
            panic!("one-hot source widened its stored index type");
        };
        assert_eq!(positions, &[None; 8]);
    }};
}

#[test]
fn onehot_source_preserves_every_stored_index_width_and_none() {
    assert_onehot_width!(u8, U8, U8);
    assert_onehot_width!(u16, U16, U16);
    assert_onehot_width!(u32, U32, U32);
    assert_onehot_width!(usize, Usize, Usize);
}

#[test]
fn source_rejects_plan_extent_mismatch_before_materialization() {
    let poly = DensePoly::<F>::from_field_evals(6, vec![F::from_u64(1); 64]).unwrap();
    let mut wrong = plan();
    wrong.num_live_blocks = 2;
    assert!(matches!(
        poly.available_polynomial_types(&wrong),
        Err(AkitaError::InvalidInput(_))
    ));
}

#[test]
fn recursive_source_exposes_packed_short_norm_without_decoding() {
    let witness = crate::opaque::RecursiveWitnessFlat::from_i8_digits(vec![-2, 0, 3, 1])
        .align_for_commitment_ring_dim(64)
        .unwrap();
    let recursive_plan = CommitInnerPlan {
        ring_dimension: 64,
        num_live_blocks: 1,
        n_a: 2,
        num_positions_per_block: 1,
        num_digits_inner: 2,
        log_basis_inner: 3,
        inner_modulus: akita_params::InnerCommitModulus::Field,
    };
    let available =
        <crate::opaque::RecursiveWitnessFlat as CommitmentSource<F>>::available_polynomial_types(
            &witness,
            &recursive_plan,
        )
        .unwrap();
    let selected = available.select(0).unwrap();
    let PolynomialRepresentation::ShortNorm(representation) =
        <crate::opaque::RecursiveWitnessFlat as CommitmentSource<F>>::represent_as(
            &witness,
            selected,
            &recursive_plan,
        )
        .unwrap()
    else {
        panic!("recursive witness selected the wrong representation");
    };
    assert_eq!(representation.live_coefficient_len(), 4);
    assert_eq!(representation.physical_coefficient_len(), 64);
    assert_eq!(representation.packed_view().bounds().negative_abs_max(), 2);
    assert_eq!(representation.packed_view().bounds().positive_max(), 3);
    assert!(!representation.encoded_bytes().is_empty());
    assert!(representation.packed_view().uses_vector_safe_storage());
}

struct CountingSource {
    onehot: bool,
    coefficients: Vec<F>,
    positions: Vec<Option<u8>>,
    materializations: AtomicUsize,
}

impl DenseCoefficientSource<F> for CountingSource {
    fn coefficients(&self) -> &[F] {
        &self.coefficients
    }
}

impl CommitmentSource<F> for CountingSource {
    fn descriptor(&self) -> Result<CommitSourceDescriptor, AkitaError> {
        CommitSourceDescriptor::new(
            6,
            64,
            64,
            if self.onehot {
                CommitSourceClass::OneHot { chunk_size: 8 }
            } else {
                CommitSourceClass::Dense
            },
            "counting_test_source",
        )
    }

    fn committed_centered_reach(
        &self,
        _modulus: u128,
        _centering_threshold: u128,
    ) -> Result<(u128, u128), AkitaError> {
        Ok((0, 1))
    }

    fn available_polynomial_types(
        &self,
        _plan: &CommitInnerPlan,
    ) -> Result<AvailablePolynomialTypes, AkitaError> {
        AvailablePolynomialTypes::new(vec![if self.onehot {
            PolynomialType::OneHot(OneHotType::new(8, OneHotIndexWidth::U8)?)
        } else {
            PolynomialType::Dense(DenseType::Coefficients)
        }])
    }

    fn represent_as(
        &self,
        selected: PolynomialTypeSelection,
        _plan: &CommitInnerPlan,
    ) -> Result<PolynomialRepresentation<'_, F>, AkitaError> {
        self.materializations.fetch_add(1, Ordering::SeqCst);
        match selected.polynomial_type() {
            PolynomialType::Dense(DenseType::Coefficients) if !self.onehot => Ok(
                PolynomialRepresentation::Dense(DenseRepresentation::Coefficients(self)),
            ),
            PolynomialType::OneHot(_) if self.onehot => {
                Ok(PolynomialRepresentation::OneHot(OneHotRepresentation {
                    positions: UnitPositionSlice::U8(&self.positions),
                    chunk_size: 8,
                    num_vars: 6,
                }))
            }
            _ => Err(AkitaError::InvalidInput(
                "counting source received wrong selection".into(),
            )),
        }
    }
}

#[test]
fn request_compilation_finishes_discovery_before_materialization() {
    let dense = CountingSource {
        onehot: false,
        coefficients: vec![F::from_u64(1); 64],
        positions: Vec::new(),
        materializations: AtomicUsize::new(0),
    };
    let unsupported_onehot = CountingSource {
        onehot: true,
        coefficients: Vec::new(),
        positions: vec![None; 8],
        materializations: AtomicUsize::new(0),
    };
    let sources: [&dyn CommitmentSource<F>; 2] = [&dense, &unsupported_onehot];
    struct TestBackend;
    let capabilities = CommitmentRequestCapabilities::split::<()>(
        BackendKindId::of::<TestBackend>("test").unwrap(),
        vec![PolynomialType::Dense(DenseType::Coefficients)],
    );
    assert!(matches!(
        compile_commitment_request(&plan(), &sources, &capabilities,),
        Err(AkitaError::InvalidInput(_))
    ));
    assert_eq!(dense.materializations.load(Ordering::SeqCst), 0);
    assert_eq!(
        unsupported_onehot.materializations.load(Ordering::SeqCst),
        0
    );

    let supported: [&dyn CommitmentSource<F>; 1] = [&dense];
    let compiled = compile_commitment_request(&plan(), &supported, &capabilities).unwrap();
    assert_eq!(dense.materializations.load(Ordering::SeqCst), 0);
    assert_eq!(compiled.materialize(None).unwrap().len(), 1);
    assert_eq!(dense.materializations.load(Ordering::SeqCst), 1);
}

#[test]
fn onehot_materialization_rejects_positions_outside_the_chunk() {
    let source = CountingSource {
        onehot: true,
        coefficients: Vec::new(),
        positions: vec![Some(0), Some(7), None, Some(8), None, None, None, None],
        materializations: AtomicUsize::new(0),
    };
    let sources: [&dyn CommitmentSource<F>; 1] = [&source];
    struct TestBackend;
    let capabilities = CommitmentRequestCapabilities::split::<()>(
        BackendKindId::of::<TestBackend>("test").unwrap(),
        vec![PolynomialType::OneHot(
            OneHotType::new(8, OneHotIndexWidth::U8).unwrap(),
        )],
    );

    let error = compile_commitment_request(&plan(), &sources, &capabilities)
        .unwrap()
        .materialize(None)
        .err()
        .expect("out-of-range one-hot position must be rejected");
    assert!(
        matches!(error, AkitaError::InvalidInput(message) if message.contains("outside its chunk"))
    );
}

struct ExternalBackend;
struct ExternalFamily(u8);
struct ExternalAlgorithm;
struct ExternalContext;
struct FusedCommand;

struct ExternalOperation;

impl ExternalInnerCommitmentOperation<F> for ExternalOperation {
    fn identity(&self) -> ExternalOperationIdentity {
        ExternalOperationIdentity::of::<ExternalFamily, ExternalAlgorithm, ExternalContext>()
    }

    fn commit_group(
        &self,
        _plan: &CommitInnerPlan,
        _sources: &[ExternalInnerCommitmentInput<'_>],
        _context: &dyn std::any::Any,
    ) -> Result<Vec<akita_types::RingVec<F>>, AkitaError> {
        Err(AkitaError::InvalidInput(
            "source-selection test operation is not executable".into(),
        ))
    }
}

struct ExternalOnlySource {
    live_len: usize,
    payload: ExternalFamily,
    operation: ExternalOperation,
    preparations: AtomicUsize,
}

impl CommitmentSource<F> for ExternalOnlySource {
    fn descriptor(&self) -> Result<CommitSourceDescriptor, AkitaError> {
        CommitSourceDescriptor::new(
            6,
            64,
            self.live_len,
            CommitSourceClass::Dense,
            "external_only_test",
        )
    }

    fn committed_centered_reach(
        &self,
        _modulus: u128,
        _centering_threshold: u128,
    ) -> Result<(u128, u128), AkitaError> {
        Ok((0, 1))
    }

    fn available_polynomial_types(
        &self,
        _plan: &CommitInnerPlan,
    ) -> Result<AvailablePolynomialTypes, AkitaError> {
        AvailablePolynomialTypes::new(Vec::new())
    }

    fn represent_as(
        &self,
        _selected: PolynomialTypeSelection,
        _plan: &CommitInnerPlan,
    ) -> Result<PolynomialRepresentation<'_, F>, AkitaError> {
        Err(AkitaError::InvalidInput(
            "external-only source has no standard representation".into(),
        ))
    }

    fn external_inner_commitment_capability(
        &self,
        backend: BackendKindId,
        _plan: &CommitInnerPlan,
    ) -> Result<Option<ExternalInnerCommitmentCapability>, AkitaError> {
        let expected = BackendKindId::of::<ExternalBackend>("external-test")?;
        Ok((backend == expected).then(|| {
            ExternalInnerCommitmentCapability::new::<
                ExternalFamily,
                ExternalAlgorithm,
                ExternalContext,
            >(expected, "external-test-algorithm")
            .unwrap()
        }))
    }

    fn prepare_external_inner_commitment(
        &self,
        selected: ExternalInnerCommitmentCapability,
        _plan: &CommitInnerPlan,
    ) -> Result<PreparedExternalInnerCommitment<'_, F>, AkitaError> {
        self.preparations.fetch_add(1, Ordering::SeqCst);
        PreparedExternalInnerCommitment::new(selected, &self.payload, &self.operation, None)
    }
}

#[test]
fn external_only_source_is_checked_and_selected() {
    let source = ExternalOnlySource {
        live_len: 64,
        payload: ExternalFamily(7),
        operation: ExternalOperation,
        preparations: AtomicUsize::new(0),
    };
    let sources: [&dyn CommitmentSource<F>; 1] = [&source];
    let backend = BackendKindId::of::<ExternalBackend>("external-test").unwrap();
    let split = CommitmentRequestCapabilities::split::<ExternalContext>(backend, Vec::new());
    let resolved = compile_commitment_request(&plan(), &sources, &split)
        .unwrap()
        .materialize(None)
        .unwrap();
    let external = resolved[0].external().unwrap();
    assert_eq!(external.input().payload::<ExternalFamily>().unwrap().0, 7);
    assert_eq!(source.preparations.load(Ordering::SeqCst), 1);

    let fused =
        CommitmentRequestCapabilities::fused::<ExternalContext, FusedCommand>(backend, Vec::new());
    assert!(compile_commitment_request(&plan(), &sources, &fused,).is_err());
    assert_eq!(source.preparations.load(Ordering::SeqCst), 1);
}

#[test]
fn external_dense_source_refuses_partial_live_extent() {
    let source = ExternalOnlySource {
        live_len: 48,
        payload: ExternalFamily(9),
        operation: ExternalOperation,
        preparations: AtomicUsize::new(0),
    };
    let sources: [&dyn CommitmentSource<F>; 1] = [&source];
    let backend = BackendKindId::of::<ExternalBackend>("external-test").unwrap();
    let split = CommitmentRequestCapabilities::split::<ExternalContext>(backend, Vec::new());
    let whole_block_plan = CommitInnerPlan {
        ring_dimension: 16,
        num_live_blocks: 3,
        n_a: 2,
        num_positions_per_block: 1,
        num_digits_inner: 11,
        log_basis_inner: 3,
        inner_modulus: akita_params::InnerCommitModulus::Field,
    };
    let error = compile_commitment_request(&whole_block_plan, &sources, &split)
        .unwrap()
        .materialize(None)
        .err()
        .expect("partial-domain dense external source must be refused");
    assert!(
        matches!(error, AkitaError::InvalidInput(ref message) if message.contains("complete logical domain")),
        "unexpected error: {error:?}"
    );
    assert_eq!(source.preparations.load(Ordering::SeqCst), 0);
}

struct SignedSource<'a> {
    blocks: SignedBlocks<'a>,
    descriptor_num_vars: usize,
}

impl CommitmentSource<F> for SignedSource<'_> {
    fn descriptor(&self) -> Result<CommitSourceDescriptor, AkitaError> {
        let len = checked_logical_len(self.descriptor_num_vars)?;
        CommitSourceDescriptor::new(
            self.descriptor_num_vars,
            len,
            len,
            CommitSourceClass::Dense,
            "signed-test",
        )
    }

    fn committed_centered_reach(
        &self,
        _modulus: u128,
        _centering_threshold: u128,
    ) -> Result<(u128, u128), AkitaError> {
        Ok((0, 0))
    }

    fn available_polynomial_types(
        &self,
        _plan: &CommitInnerPlan,
    ) -> Result<AvailablePolynomialTypes, AkitaError> {
        Ok(AvailablePolynomialTypes::signed_blocks())
    }

    fn represent_as(
        &self,
        _selected: PolynomialTypeSelection,
        _plan: &CommitInnerPlan,
    ) -> Result<PolynomialRepresentation<'_, F>, AkitaError> {
        Ok(PolynomialRepresentation::signed_blocks(self.blocks))
    }
}

struct TestSignedDecoder;

impl SignedBlockDecoder for TestSignedDecoder {
    fn decode_i8(&self, start: usize, out: &mut [i8]) {
        for (index, value) in out.iter_mut().enumerate() {
            *value = ((start + index) % 3) as i8 - 1;
        }
    }
}

#[test]
fn signed_block_constructors_check_extents_without_decoding() {
    let decoder = TestSignedDecoder;
    for len in [0, 1, 63, 64] {
        let i8_values = vec![-1_i8; len];
        let i16_values = vec![-1_i16; len];
        for blocks in [
            SignedBlocks::i8(&i8_values, 6).unwrap(),
            SignedBlocks::i16(&i16_values, 6).unwrap(),
            SignedBlocks::decoded_i8(&decoder, len, 6).unwrap(),
        ] {
            assert_eq!(blocks.len(), len);
            assert_eq!(blocks.num_vars(), 6);
        }
    }
    assert!(matches!(
        SignedBlocks::i8(&[0; 65], 6),
        Err(AkitaError::InvalidInput(_))
    ));
    assert!(matches!(
        SignedBlocks::i16(&[0; 65], 6),
        Err(AkitaError::InvalidInput(_))
    ));
    assert!(matches!(
        SignedBlocks::decoded_i8(&decoder, 65, 6),
        Err(AkitaError::InvalidInput(_))
    ));
    assert!(matches!(
        SignedBlocks::decoded_i8(&decoder, 0, usize::BITS as usize),
        Err(AkitaError::InvalidInput(_))
    ));
}

#[test]
fn signed_block_compiler_preserves_accepted_interval_and_zero_extension() {
    let backend = BackendKindId::of::<ExternalBackend>("signed-test").unwrap();
    let capabilities = CommitmentRequestCapabilities::split::<ExternalContext>(
        backend,
        AvailablePolynomialTypes::signed_blocks()
            .as_slice()
            .to_vec(),
    );
    let accepted = AcceptedReach {
        modulus: (-F::from_u64(1)).to_u128_checked().unwrap() + 1,
        centering_threshold: akita_params::field_modulus::<F>().unwrap() / 2,
        negative_abs: Some(3),
        positive: Some(2),
    };
    let values = [-1_i8; 7];
    let decoder = TestSignedDecoder;
    for blocks in [
        SignedBlocks::i8(&values, 6).unwrap(),
        SignedBlocks::i16(&[-1; 64], 6).unwrap(),
        SignedBlocks::decoded_i8(&decoder, 0, 6).unwrap(),
    ] {
        let source = SignedSource {
            blocks,
            descriptor_num_vars: 6,
        };
        let sources: [&dyn CommitmentSource<F>; 1] = [&source];
        let resolved = compile_commitment_request(&plan(), &sources, &capabilities)
            .unwrap()
            .materialize(Some(accepted))
            .unwrap();
        assert_eq!(resolved[0].accepted.unwrap().negative_abs, Some(3));
        assert_eq!(resolved[0].accepted.unwrap().positive, Some(2));
        let Some(PolynomialRepresentation::Dense(DenseRepresentation::SignedBlocks(materialized))) =
            resolved[0].representation()
        else {
            panic!("expected the selected signed representation");
        };
        assert_eq!(materialized.len(), blocks.len());
    }
    let source = SignedSource {
        blocks: SignedBlocks::i8(&values, 5).unwrap(),
        descriptor_num_vars: 6,
    };
    let sources: [&dyn CommitmentSource<F>; 1] = [&source];
    assert!(matches!(
        compile_commitment_request(&plan(), &sources, &capabilities)
            .unwrap()
            .materialize(Some(accepted)),
        Err(AkitaError::InvalidInput(_))
    ));
}

#[test]
fn dense_descriptor_and_signed_blocks_admit_only_valid_live_prefixes() {
    // A dense prefix that pads to 2^6 = 64 is admitted; one at or below half
    // the cube is refused, and one-hot sources never admit a partial domain.
    let dense =
        CommitSourceDescriptor::new(6, 64, 48, CommitSourceClass::Dense, "live-prefix").unwrap();
    assert_eq!(dense.live_coefficient_len(), 48);
    assert!(CommitSourceDescriptor::new(6, 64, 32, CommitSourceClass::Dense, "too-short").is_err());
    assert!(CommitSourceDescriptor::new(
        6,
        64,
        48,
        CommitSourceClass::OneHot { chunk_size: 8 },
        "oh"
    )
    .is_err());

    // Exact live buffer and zero-extended buffer with all-zero absent tail succeed.
    let live_only = vec![1_i8; 48];
    let blocks = SignedBlocks::i8_live_prefix(&live_only, 48, 6).unwrap();
    assert_eq!(blocks.live_len(), 48);
    assert_eq!(blocks.len(), 48);

    let mut zero_tail = vec![0_i8; 64];
    zero_tail[..48].fill(1);
    let blocks = SignedBlocks::i8_live_prefix(&zero_tail, 48, 6).unwrap();
    assert_eq!(blocks.live_len(), 48);
    assert_eq!(blocks.len(), 48);

    // Any nonzero entry past `live_len` in an absent slice is refused.
    let mut nonzero_tail = zero_tail.clone();
    nonzero_tail[48] = 1;
    assert!(matches!(
        SignedBlocks::i8_live_prefix(&nonzero_tail, 48, 6),
        Err(AkitaError::InvalidInput(message)) if message.contains("nonzero coefficient")
    ));

    // Owned SignedBlockPoly discards the zero tail and refuses a nonzero tail.
    let poly = crate::custom_source::SignedBlockPoly::i8_live_prefix(zero_tail, 48, 6).unwrap();
    assert_eq!(poly.live_len(), 48);
    assert_eq!(poly.len(), 48);
    assert_eq!(
        <crate::custom_source::SignedBlockPoly as CommitmentSource<F>>::descriptor(&poly)
            .unwrap()
            .live_coefficient_len(),
        48
    );
    assert!(matches!(
        crate::custom_source::SignedBlockPoly::i8_live_prefix(nonzero_tail, 48, 6),
        Err(AkitaError::InvalidInput(_))
    ));
    // Invalid live lengths are refused.
    assert!(crate::custom_source::SignedBlockPoly::i8_live_prefix(vec![0; 64], 0, 6).is_err());
    assert!(crate::custom_source::SignedBlockPoly::i8_live_prefix(vec![0; 64], 32, 6).is_err());
    assert!(crate::custom_source::SignedBlockPoly::i8_live_prefix(vec![0; 64], 65, 6).is_err());

    // i16 and decoded_i8 live-prefix carriers behave identically.
    let mut i16_zero_tail = vec![0_i16; 64];
    i16_zero_tail[..48].fill(-3);
    let i16_blocks = SignedBlocks::i16_live_prefix(&i16_zero_tail, 48, 6).unwrap();
    assert_eq!(i16_blocks.live_len(), 48);
    assert_eq!(i16_blocks.len(), 48);
    let i16_poly =
        crate::custom_source::SignedBlockPoly::i16_live_prefix(i16_zero_tail.clone(), 48, 6)
            .unwrap();
    assert_eq!(i16_poly.live_len(), 48);
    assert_eq!(i16_poly.len(), 48);
    let mut i16_nonzero_tail = i16_zero_tail;
    i16_nonzero_tail[48] = 1;
    assert!(matches!(
        SignedBlocks::i16_live_prefix(&i16_nonzero_tail, 48, 6),
        Err(AkitaError::InvalidInput(message)) if message.contains("nonzero coefficient")
    ));
    assert!(matches!(
        crate::custom_source::SignedBlockPoly::i16_live_prefix(i16_nonzero_tail, 48, 6),
        Err(AkitaError::InvalidInput(message)) if message.contains("nonzero coefficient")
    ));

    let decoder = std::sync::Arc::new(TestSignedDecoder);
    let dec_blocks = SignedBlocks::decoded_i8_live_prefix(decoder.as_ref(), 48, 48, 6).unwrap();
    assert_eq!(dec_blocks.live_len(), 48);
    assert_eq!(dec_blocks.len(), 48);
    let dec_poly =
        crate::custom_source::SignedBlockPoly::decoded_i8_live_prefix(decoder.clone(), 48, 48, 6)
            .unwrap();
    assert_eq!(dec_poly.live_len(), 48);
    assert!(matches!(
        SignedBlocks::decoded_i8_live_prefix(decoder.as_ref(), 49, 48, 6),
        Err(AkitaError::InvalidInput(message)) if message.contains("declared live prefix")
    ));
}

#[test]
fn dense_live_prefix_refuses_ragged_partial_and_unaligned_blocks() {
    let base_plan = CommitInnerPlan {
        ring_dimension: 64,
        num_live_blocks: 4,
        n_a: 2,
        num_positions_per_block: 4,
        num_digits_inner: 1,
        log_basis_inner: 3,
        inner_modulus: akita_params::InnerCommitModulus::Field,
    };

    // Ragged last block: 3 full blocks (12 rings) + 1 partial block of 1 ring = 13 rings = 832 cells inside 2^10 = 1024.
    let ragged =
        CommitSourceDescriptor::new(10, 1024, 13 * 64, CommitSourceClass::Dense, "ragged").unwrap();
    let err = compiler::validate_plan_extents(&ragged, &base_plan).unwrap_err();
    assert!(
        matches!(err, AkitaError::InvalidInput(ref message) if message.contains("whole block boundary")),
        "unexpected error for ragged last block: {err:?}"
    );

    // Live length not a multiple of the ring dimension: 12 * 64 + 17 = 785 inside 2^10 = 1024.
    let unaligned = CommitSourceDescriptor::new(
        10,
        1024,
        12 * 64 + 17,
        CommitSourceClass::Dense,
        "unaligned",
    )
    .unwrap();
    let err = compiler::validate_plan_extents(&unaligned, &base_plan).unwrap_err();
    assert!(
        matches!(err, AkitaError::InvalidInput(ref message) if message.contains("whole block boundary")),
        "unexpected error for non-ring-multiple live_len: {err:?}"
    );

    // Single partial block: 5 rings inside a single block of 8 rings (2^9 = 512 cells).
    let single_block_plan = CommitInnerPlan {
        ring_dimension: 64,
        num_live_blocks: 1,
        n_a: 2,
        num_positions_per_block: 8,
        num_digits_inner: 1,
        log_basis_inner: 3,
        inner_modulus: akita_params::InnerCommitModulus::Field,
    };
    let single_partial =
        CommitSourceDescriptor::new(9, 512, 5 * 64, CommitSourceClass::Dense, "single-partial")
            .unwrap();
    let err = compiler::validate_plan_extents(&single_partial, &single_block_plan).unwrap_err();
    assert!(
        matches!(err, AkitaError::InvalidInput(ref message) if message.contains("whole block boundary")),
        "unexpected error for single partial block: {err:?}"
    );

    // Whole blocks (3 of 4 blocks = 12 rings = 768 cells inside 2^10) are admitted.
    let whole_plan = CommitInnerPlan {
        num_live_blocks: 3,
        ..base_plan
    };
    let whole =
        CommitSourceDescriptor::new(10, 1024, 12 * 64, CommitSourceClass::Dense, "whole").unwrap();
    compiler::validate_plan_extents(&whole, &whole_plan).unwrap();
}
