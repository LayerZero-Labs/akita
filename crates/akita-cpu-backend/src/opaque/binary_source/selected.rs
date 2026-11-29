//! Selected root compilation stays behind the existing opaque witness lease.

use crate::binary_root::CpuSelectedRootSession;
use crate::native_root::CpuSelectedRootWitness;
use crate::opaque::CpuBackend;
use akita_error::AkitaError;
use akita_prover::backend::RelationCompiler;
use akita_types::native_root_relation::SelectedRootRequest;
use jolt_field::{Prime128Offset275 as P, Ring};

#[cfg(test)]
#[path = "selected_prefix_tests.rs"]
pub(super) mod prefix_tests;

/// Coefficients of one admitted selected q28 entry.
const Q28_ENTRY: usize = akita_algebra::ring::trinomial::q28::DEGREE;

/// Admitted entries per decoding piece. A piece owns one disjoint,
/// already initialized slice of the coefficient buffer.
const DECODE_PIECE_ENTRIES: usize = 64;

/// Fill `output` with consecutive 648-coefficient entries in flat order,
/// calling `read_entry(index, slice)` exactly once per entry.
///
/// Pieces run in parallel under the `parallel` feature and share only the
/// immutable reader. Each piece stops at its first failing entry, and the
/// earliest failing piece supplies the error, so the output and error are
/// exactly those of one serial pass for every worker count. Any error rejects
/// the whole operation; the partially written buffer is then discarded.
fn decode_entries(
    output: &mut [u32],
    read_entry: impl Fn(usize, &mut [u32]) -> Result<(), AkitaError> + Sync,
) -> Result<(), AkitaError> {
    if !output.len().is_multiple_of(Q28_ENTRY) {
        return Err(AkitaError::InvalidProof);
    }
    let piece = akita_error::checked::product([DECODE_PIECE_ENTRIES, Q28_ENTRY])
        .ok_or(AkitaError::InvalidProof)?;
    let decode = |(index, chunk): (usize, &mut [u32])| -> Result<(), AkitaError> {
        let first = akita_error::checked::product([index, DECODE_PIECE_ENTRIES])
            .ok_or(AkitaError::InvalidProof)?;
        for (offset, entry) in chunk.chunks_exact_mut(Q28_ENTRY).enumerate() {
            read_entry(
                akita_error::checked::sum([first, offset]).ok_or(AkitaError::InvalidProof)?,
                entry,
            )?;
        }
        Ok(())
    };
    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        let pieces: Vec<Result<(), AkitaError>> = output
            .par_chunks_mut(piece)
            .enumerate()
            .map(decode)
            .collect();
        pieces.into_iter().collect::<Result<(), AkitaError>>()?;
    }
    #[cfg(not(feature = "parallel"))]
    output.chunks_mut(piece).enumerate().try_for_each(decode)?;
    Ok(())
}

/// Decode every admitted RootA entry through its registered namespace reader
/// into one checked buffer in row/column/coefficient order. Returns the
/// buffer with the admitted rank and width. The selected setup roster fixes
/// RootA to q28, degree 648; any other occurrence is refused before reading.
fn decode_selected_root_a(
    matrix: &akita_params::selected_magnetar::AdmittedMatrix,
) -> Result<(Vec<u32>, usize, usize), AkitaError> {
    use akita_params::selected_magnetar::{MatrixPosition, SelectedModulus};
    let _span = tracing::info_span!("selected_root_a_decode").entered();
    let spec = matrix.spec();
    let rank = usize::try_from(spec.shape.rank).map_err(|_| AkitaError::InvalidProof)?;
    let width = usize::try_from(spec.shape.width).map_err(|_| AkitaError::InvalidProof)?;
    if !matches!(spec.position, MatrixPosition::RootA)
        || spec.shape.modulus != SelectedModulus::Q28
        || usize::try_from(spec.shape.degree).ok() != Some(Q28_ENTRY)
        || rank == 0
        || width == 0
    {
        return Err(AkitaError::InvalidInput(
            "selected RootA geometry mismatch".into(),
        ));
    }
    let count =
        akita_error::checked::product([rank, width, Q28_ENTRY]).ok_or(AkitaError::InvalidProof)?;
    let mut coefficients = Vec::new();
    coefficients
        .try_reserve_exact(count)
        .map_err(|_| AkitaError::InvalidProof)?;
    coefficients.resize(count, 0);
    decode_entries(&mut coefficients, |entry, output| {
        let row = u32::try_from(entry / width).map_err(|_| AkitaError::InvalidProof)?;
        let column = u64::try_from(entry % width).map_err(|_| AkitaError::InvalidProof)?;
        matrix.typed_entry(row, column)?.fill_q28(output)
    })?;
    Ok((coefficients, rank, width))
}

impl crate::native_root::CpuSelectedSource {
    /// Commit the exact fixed source geometry using admitted q28 trinomial A
    /// and typed P128 NEGACYCLIC B. No legacy setup expansion is called.
    pub fn commit(
        material: akita_types::binary_source::SelectedSetupMaterial,
        carriers: Vec<u128>,
    ) -> Result<Self, AkitaError> {
        use akita_algebra::{
            binary::BinaryField128,
            ring::{
                balanced_decompose_coefficients_pow2_i8_into,
                cyclotomic::BalancedDecomposePow2Params,
                trinomial::q28::{Q28Polynomial, MODULUS},
            },
        };
        use akita_labinius_prover::{commit_binary_clear_limb_prepared, PreparedLimbCommitMatrix};
        use akita_params::selected_magnetar::{
            MatrixPosition, SelectedCopy, SELECTED_SOURCE_GEOMETRY,
        };
        use akita_types::binary_source::BinaryIndexMap;
        use std::sync::Arc;
        let count = usize::try_from(SELECTED_SOURCE_GEOMETRY.carriers)
            .map_err(|_| AkitaError::InvalidProof)?;
        if carriers.len() != count {
            return Err(AkitaError::InvalidSize {
                expected: count,
                actual: carriers.len(),
            });
        }
        let columns = SELECTED_SOURCE_GEOMETRY.columns as usize;
        let index = BinaryIndexMap::new(128, count, count, columns)?;
        let mut kernel_carriers = Vec::new();
        kernel_carriers
            .try_reserve_exact(count)
            .map_err(|_| AkitaError::InvalidProof)?;
        kernel_carriers.resize(count, 0);
        for (carrier, &value) in carriers.iter().enumerate() {
            *kernel_carriers
                .get_mut(index.kernel_carrier_index(carrier)?)
                .ok_or(AkitaError::InvalidProof)? = value;
        }
        let matrix = material.matrix(SelectedCopy::Protected, MatrixPosition::RootA)?;
        let (coefficients, rank, width) = decode_selected_root_a(&matrix)?;
        // Public q28 transforms are rebuilt for every source and dropped after
        // this commitment; retaining them is a separate, measured decision.
        let prepared = {
            let _span = tracing::info_span!("selected_root_a_prepare").entered();
            PreparedLimbCommitMatrix::prepare(MODULUS, Q28_ENTRY, rank, width, &coefficients)?
        };
        let residues = {
            let _span = tracing::info_span!("selected_root_a_commit").entered();
            commit_binary_clear_limb_prepared::<BinaryField128>(
                &prepared,
                columns,
                &kernel_carriers,
            )?
        };
        drop(prepared);
        let expected = akita_error::checked::product([columns, rank, Q28_ENTRY])
            .ok_or(AkitaError::InvalidProof)?;
        if residues.len() != expected {
            return Err(AkitaError::InvalidProof);
        }
        let params = BalancedDecomposePow2Params::<P>::new(10, 3);
        let mut images = Vec::new();
        let mut digits = Vec::new();
        images
            .try_reserve_exact(expected / 648)
            .map_err(|_| AkitaError::InvalidProof)?;
        digits
            .try_reserve_exact(
                akita_error::checked::product([expected, 10]).ok_or(AkitaError::InvalidProof)?,
            )
            .map_err(|_| AkitaError::InvalidProof)?;
        for coefficients in residues.chunks_exact(648) {
            let polynomial = Q28Polynomial::from_residues(
                coefficients
                    .try_into()
                    .map_err(|_| AkitaError::InvalidProof)?,
            )?;
            let field_coefficients = polynomial
                .centered()
                .map(|value| P::from_i64(i64::from(value)));
            let mut planes = [0i8; 6480];
            balanced_decompose_coefficients_pow2_i8_into(&field_coefficients, &mut planes, &params);
            digits.extend_from_slice(&planes);
            images.push(polynomial);
        }
        let b = material.matrix(SelectedCopy::Protected, MatrixPosition::RootB)?;
        let commitment = super::digit_commitment::selected_digit_commitment(&b, &digits)?;
        Ok(Self {
            material,
            carriers: Arc::from(carriers),
            kernel_carriers: Arc::from(kernel_carriers),
            a_coefficients: Arc::from(coefficients),
            images: Arc::from(images),
            image_digits: Arc::from(digits),
            commitment,
        })
    }
}

impl RelationCompiler<SelectedRootRequest<'_, CpuSelectedRootWitness>> for CpuBackend<P, P> {
    type Output = CpuSelectedRootSession;

    fn compile_relation(
        &self,
        request: SelectedRootRequest<'_, CpuSelectedRootWitness>,
    ) -> Result<Self::Output, AkitaError> {
        let witness = request.witness;
        witness.binding.validate()?;
        self.validate_binding(&witness.binding.operation)?;
        self.validate_binding(&witness.material_handle.binding())?;
        witness
            .material_handle
            .validate_public_commitment(&witness.inner.committed.public.0)?;
        if !request.material.same_material(&witness.binding.material)
            || witness.binding.operation.fold_level() != 0
            || witness.binding.operation.group_index() != Some(1)
            || witness.material_handle.commitment_id()
                != Some(witness.inner.committed.commitment_id)
            || request.linear.table_len()
                != akita_params::layout::selected_response::ROOT_DOMAIN_CELLS
        {
            return Err(AkitaError::InvalidInput(
                "selected root witness/material association mismatch".into(),
            ));
        }
        CpuSelectedRootSession::new(
            witness.binding.clone(),
            witness.digits()?,
            request.linear,
            request.negative_binary,
            request.equality_point,
            request.range_batch,
        )
    }
}

impl<'a> crate::native_root::CpuSelectedProof<'a> {
    /// Construct U from the exact owned source and Carrier endpoint before C0.
    /// The caller must transmit the returned complete D payload before its draw.
    pub fn prepare_selected_root(
        &self,
        terminal: &akita_types::binary_source::SelectedCarrierTerminalClaim,
        channel: &impl akita_transcript::full_prefix::BorrowedPcsChannel,
    ) -> Result<crate::native_root::CpuSelectedRootPreparation<'a>, AkitaError> {
        use akita_params::selected_magnetar::MatrixPosition;
        use akita_types::binary_source::SelectedRootLayout;
        self.validate_context(channel)?;
        let source = self.source;
        let binding = self.bind_commitment(&self.setup.prefix.commitment_handle, 0, channel)?;
        if !source
            .material
            .same_material(terminal.host_claim().material())
            || channel.copy_id() != terminal.host_claim().copy() as u8
            || channel.next_role()? != 516
            || channel.root_commitment() != source.commitment_bytes()
        {
            return Err(AkitaError::InvalidInput(
                "selected root source/Carrier/context mismatch".into(),
            ));
        }
        let context = source.material.bind_context(channel)?;
        let (row_weights, _) = terminal.equality_weights()?;
        let mut partials = vec![0i8; 256 * 162];
        crate::binary_root::evaluation::packed_partial_columns(
            &source.kernel_carriers,
            &row_weights,
            &mut partials,
        )?;
        let layout = SelectedRootLayout::new(source.material.clone())?;
        if layout.index().padded_carriers() != source.kernel_carriers.len() {
            return Err(AkitaError::InvalidProof);
        }
        let matrix = source
            .material
            .matrix(terminal.host_claim().copy(), MatrixPosition::RootD)?;
        let d = super::digit_commitment::selected_digit_commitment(&matrix, &partials)?;
        Ok(crate::native_root::CpuSelectedRootPreparation {
            source,
            binding,
            terminal: terminal.clone(),
            context,
            partials,
            d,
        })
    }
}
impl crate::native_root::CpuSelectedRootPreparation<'_> {
    /// Fold the already fixed source using the exact direct-tape tuple. This
    /// uses the existing packed integer engine and cannot retry a clipped nonce.
    pub fn fold(
        &self,
        challenges: &akita_challenges::Challenges,
        channel: &impl akita_transcript::full_prefix::BorrowedPcsChannel,
    ) -> Result<crate::native_root::CpuSelectedRootRelation, AkitaError> {
        use akita_algebra::{
            binary::BinaryField128, ring::trinomial::module_map::pack_signed_components,
        };
        use akita_challenges::{BinaryChallenge, BinaryChallengeProfile, BinaryScalarRing};
        use akita_params::layout::selected_response::{
            ROOT_HONEST_RESPONSE_ABS_BOUND, ROOT_PHYSICAL_CELLS,
        };
        use akita_types::binary_source::SelectedRootLayout;
        self.binding.require_context(channel)?;
        self.context.require_same(channel)?;
        if channel.next_role()? != 517
            || challenges.num_claims() != 1
            || challenges.num_live_blocks_per_claim() != 256
        {
            return Err(AkitaError::InvalidInput(
                "selected root C0 continuation".into(),
            ));
        }
        let profile = BinaryChallengeProfile::bounded_weight(BinaryScalarRing::Cyclotomic243, 46)?;
        let binary = challenges
            .as_slice()
            .iter()
            .map(|c| BinaryChallenge::try_from_sparse(c, &profile))
            .collect::<Result<Vec<_>, _>>()?;
        let scalar = akita_labinius_prover::fold_kernel::fold_integer::<BinaryField128>(
            &self.source.kernel_carriers,
            16_384,
            256,
            &binary,
            &profile,
        )?;
        let mut response = Vec::new();
        response
            .try_reserve_exact(4096)
            .map_err(|_| AkitaError::InvalidProof)?;
        for components in scalar.chunks_exact(4) {
            let mut lifted = [[0i128; 162]; 4];
            for (target, source) in lifted.iter_mut().zip(components) {
                for (target, &source) in target.iter_mut().zip(source) {
                    *target = i128::from(source);
                }
            }
            let row = pack_signed_components(&lifted)?;
            if row
                .iter()
                .any(|c| c.unsigned_abs() > u128::from(ROOT_HONEST_RESPONSE_ABS_BOUND))
            {
                return Err(AkitaError::InvalidInput(
                    "selected deterministic response bound".into(),
                ));
            }
            response.push(row);
        }
        let layout = SelectedRootLayout::new(self.source.material.clone())?;
        let response_digits = SelectedRootLayout::response_digits(&response)?;
        let carries = crate::binary_root::BinaryEvaluationWitness::build_selected(
            &layout,
            &self.terminal,
            &self.partials,
            &response,
            challenges,
        )?;
        let mut witness = layout.repack([
            &response_digits,
            &self.source.image_digits,
            &self.partials,
            &carries.parity_digits,
            &carries.value_digits,
        ])?;
        if witness
            .get(ROOT_PHYSICAL_CELLS..)
            .ok_or(AkitaError::InvalidProof)?
            .iter()
            .any(|d| *d != 0)
        {
            return Err(AkitaError::InvalidProof);
        }
        witness.truncate(ROOT_PHYSICAL_CELLS);
        Ok(crate::native_root::CpuSelectedRootRelation {
            binding: self.binding.clone(),
            layout,
            response,
            witness,
            a_coefficients: std::sync::Arc::clone(&self.source.a_coefficients),
            images: std::sync::Arc::clone(&self.source.images),
            challenges: challenges.clone(),
        })
    }
}

impl CpuBackend<P, P> {
    /// Scoped typed source length is independent of the ordinary key extent.
    /// Called only by CpuSelectedSetup after deriving its actual admitted key.
    /// No source or key coefficients are fabricated to satisfy a legacy bound.
    pub(crate) fn prepare_selected_typed_prefix(
        &self,
        material: &akita_types::binary_source::SelectedSetupMaterial,
    ) -> Result<akita_prover::PreparedSetupPrefix<P, crate::CommitmentHandle<P, P>>, AkitaError>
    {
        use crate::commitment::{
            CommitmentExecutionPlan, CommitmentExecutor, DenseType, IntoPortableCommitmentState,
            PolynomialType, PortableStatePolicy,
        };
        use crate::opaque::owned::{CommitmentHandle, CommittedSource, OwnedPolynomials};
        use akita_params::{
            layout::selected_response::{
                continuation_resource_plan, typed_prefix_commitment_profile,
                TYPED_PREFIX_NATURAL_CELLS,
            },
            sis::{CommittedSourceClass, CommittedSourceContract},
            DecompositionParams, SetupPrefixSlotId,
        };
        use akita_types::{binary_source::SelectedRootLayout, Commitment};
        use std::sync::Arc;
        let layout = SelectedRootLayout::new(material.clone())?;
        let coefficients = layout.typed_prefix()?.selected_coefficients(&layout)?;
        layout.validate_setup_source_padding(&coefficients)?;
        let id = SetupPrefixSlotId {
            natural_len: TYPED_PREFIX_NATURAL_CELLS,
            commitment_profile: typed_prefix_commitment_profile()?,
        };
        if coefficients.len() != id.n_prefix()? {
            return Err(AkitaError::InvalidSetup(
                "selected typed source extent".into(),
            ));
        }
        let prepared = self.prepared()?;
        // The selected typed source is independently derived. Validate source
        // support and exact physical key separately; never max(source,key).
        super::selected_resource0::validate_slot_source(
            material,
            &id,
            &coefficients,
            prepared.expanded.shared_matrix().num_field_elements(),
        )?;
        let polynomial = crate::DensePoly::from_field_evals(26, coefficients)?;
        let executor = CommitmentExecutor::cpu(
            self,
            prepared,
            &prepared.expanded,
            vec![PolynomialType::Dense(DenseType::Coefficients)],
            PortableStatePolicy,
        )?;
        let (continuation, opening_batch) = continuation_resource_plan()?;
        let plan = CommitmentExecutionPlan::for_relation_group(
            &continuation.root.params,
            &opening_batch,
            0,
            0,
        )?;
        let sources: [&dyn crate::commitment::CommitmentSource<P>; 1] = [&polynomial];
        executor.preflight_portable_export(&plan, &sources)?;
        let (payload, state) = executor.execute_uncompressed(&plan, &sources)?.into_parts();
        let hint = state.into_portable_hint()?;
        let public = akita_types::SetupPrefixVerifierSlot {
            id: id.clone(),
            commitment: akita_types::SetupPrefixPublicCommitment {
                rows: vec![payload.clone()],
            },
        };
        let commitment = payload;
        let producer_contract = CommittedSourceContract::try_new(
            CommittedSourceClass::BalancedSignedDigit,
            DecompositionParams {
                log_basis: id.commitment_profile.inner.digits.log_basis,
                log_commit_bound: 128,
                log_open_bound: None,
            },
        )?;
        let committed = Arc::new(CommittedSource {
            source: Arc::new(OwnedPolynomials {
                polynomials: vec![polynomial],
            }),
            metadata: akita_prover::SourceMetadata::try_new(1, 26)?,
            commitment_id: self.owner().next_operation_id()?,
            parameters: id.commitment_profile,
            producer_contract,
            public: Commitment::new(commitment),
            retained: Some(hint),
        });
        Ok(akita_prover::PreparedSetupPrefix {
            public,
            commitment_handle: CommitmentHandle {
                owner: self.owner_id(),
                committed,
            },
        })
    }
}

/// The same committed polynomial allocation used to produce Header/setupB.
/// Owning the completed registration prevents transferring a math session to
/// another selected material or constructing it from a legacy cache label.
struct SelectedRetainedPrefix {
    _material: akita_types::binary_source::SelectedSetupMaterial,
    source: std::sync::Arc<crate::opaque::owned::CommittedSource<P, P>>,
}
impl crate::opaque::sumcheck::stage3::RetainedSetupTable<P> for SelectedRetainedPrefix {
    fn coefficients(&self) -> &[P] {
        // The only constructor checks this before issuing the private owner.
        self.source.source.retained_coefficients().unwrap_or(&[])
    }
}
impl crate::native_root::CpuSelectedProof<'_> {
    /// Bind the actual A/B/D setup contribution to the committed typed prefix.
    /// No fake generic FoldSchedule or legacy leased session is manufactured.
    #[allow(clippy::too_many_arguments)]
    pub fn begin_prefix_product(
        &self,
        layout: &akita_types::binary_source::SelectedRootLayout,
        rho: &[[P; 648]],
        root_point: &[P],
        alpha: P,
        authentication: [[P; 2]; 2],
        channel: &impl akita_transcript::full_prefix::BorrowedPcsChannel,
    ) -> Result<crate::native_root::CpuSelectedPrefixSession, AkitaError> {
        use crate::opaque::sumcheck::stage3::{SetupProductSource, SetupProductSumcheck};
        use akita_params::layout::selected_response::TYPED_PREFIX_DOMAIN_CELLS;
        self.validate_context(channel)?;
        let setup = self.setup;
        let handle = &setup.prefix.commitment_handle;
        let binding = self.bind_commitment(handle, 0, channel)?;
        if !setup.material.same_material(layout.material())
            || root_point.len() != 25
            || channel.next_role()? != 547
            || handle.owner != setup.backend.owner_id()
            || handle
                .committed
                .source
                .retained_coefficients()
                .is_none_or(|v| v.len() != TYPED_PREFIX_DOMAIN_CELLS)
        {
            return Err(AkitaError::InvalidInput(
                "selected typed-prefix source/context".into(),
            ));
        }
        let typed = layout.typed_prefix()?;
        let product = layout.a_product(rho, root_point)?;
        let weights = typed.prover_weight_blocks(
            &product,
            root_point,
            alpha,
            [&authentication[0], &authentication[1]],
            TYPED_PREFIX_DOMAIN_CELLS,
        )?;
        let source = SelectedRetainedPrefix {
            _material: setup.material.clone(),
            source: std::sync::Arc::clone(&handle.committed),
        };
        let kernel = SetupProductSumcheck::structured(
            SetupProductSource::Retained(std::sync::Arc::new(source)),
            Box::new(weights),
        )?;
        Ok(crate::native_root::CpuSelectedPrefixSession {
            binding,
            material: setup.material.clone(),
            kernel,
        })
    }
}

/// Piece-parallel RootA decoding against one serial pass.
///
/// Injected readers check entry order, piece seams, single reads and error
/// selection without admitting a matrix. The actual admitted reader needs the
/// full registration and is ignored by default for explicit locked runs.
#[cfg(test)]
mod root_a_decode_tests {
    use super::{decode_entries, decode_selected_root_a, DECODE_PIECE_ENTRIES, Q28_ENTRY};
    use akita_error::AkitaError;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Run `check` in local pools of one, two and sixteen workers, or once.
    fn in_worker_pools(check: impl Fn(usize) + Sync) {
        #[cfg(feature = "parallel")]
        for threads in [1, 2, 16] {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| check(threads));
        }
        #[cfg(not(feature = "parallel"))]
        check(1);
    }

    /// Canonical q28 residues keyed by `(entry, coefficient)`.
    fn synthetic(entry: usize, output: &mut [u32]) -> Result<(), AkitaError> {
        if output.len() != Q28_ENTRY {
            return Err(AkitaError::InvalidProof);
        }
        for (t, slot) in output.iter_mut().enumerate() {
            let key = (entry as u64)
                .wrapping_mul(1_000_003)
                .wrapping_add(t as u64 * 7_919);
            *slot = (key % 268_433_353) as u32;
        }
        Ok(())
    }

    fn injected(entry: usize) -> AkitaError {
        AkitaError::InvalidSetup(format!("injected entry {entry} failure"))
    }

    fn serial(entries: usize) -> Vec<u32> {
        let mut output = vec![0; entries * Q28_ENTRY];
        for (entry, chunk) in output.chunks_exact_mut(Q28_ENTRY).enumerate() {
            synthetic(entry, chunk).unwrap();
        }
        output
    }

    fn decode(entries: usize, failing: &[usize]) -> Result<Vec<u32>, AkitaError> {
        let mut output = vec![0; entries * Q28_ENTRY];
        decode_entries(&mut output, |entry, slice| {
            if failing.contains(&entry) {
                return Err(injected(entry));
            }
            synthetic(entry, slice)
        })?;
        Ok(output)
    }

    #[test]
    fn decoded_entries_match_one_serial_pass_and_report_the_earliest_failure() {
        let piece = DECODE_PIECE_ENTRIES;
        in_worker_pools(|threads| {
            for entries in [0, 1, piece - 1, piece, piece + 1, 3 * piece + 5] {
                assert_eq!(
                    decode(entries, &[]).unwrap(),
                    serial(entries),
                    "entries {entries}, workers {threads}"
                );
            }
            let entries = 3 * piece + 5;
            for (failing, first) in [
                (vec![3 * piece + 4, 5, piece + 1], 5),
                (vec![2 * piece, piece], piece),
                (vec![piece, piece - 1], piece - 1),
                (vec![3 * piece + 4], 3 * piece + 4),
            ] {
                assert_eq!(
                    decode(entries, &failing),
                    Err(injected(first)),
                    "failing {failing:?}, workers {threads}"
                );
            }
            let calls: Vec<AtomicUsize> = (0..entries).map(|_| AtomicUsize::new(0)).collect();
            let mut output = vec![0; entries * Q28_ENTRY];
            decode_entries(&mut output, |entry, slice| {
                calls[entry].fetch_add(1, Ordering::Relaxed);
                synthetic(entry, slice)
            })
            .unwrap();
            assert!(
                calls.iter().all(|count| count.load(Ordering::Relaxed) == 1),
                "every entry read exactly once, workers {threads}"
            );
            // A buffer that is not a whole number of entries is refused before any read.
            for len in [1, Q28_ENTRY - 1, Q28_ENTRY + 1] {
                let mut output = vec![0; len];
                assert_eq!(
                    decode_entries(&mut output, |_, _| panic!("no entry may be read")),
                    Err(AkitaError::InvalidProof)
                );
            }
        });
    }

    #[test]
    #[ignore = "full selected registration, 24,576 RootA reads and three source commitments; run explicitly with --ignored under the host lock"]
    fn actual_root_a_decode_preparation_and_source_commitment_agree_across_worker_pools() {
        use crate::native_root::CpuSelectedSource;
        use akita_algebra::ring::trinomial::q28::{Q28Polynomial, MODULUS};
        use akita_labinius_prover::PreparedLimbCommitMatrix;
        use akita_params::selected_magnetar::{
            MatrixPosition, SelectedCopy, SelectedSetupContext, NORMATIVE_DESCRIPTOR_BYTES,
            SELECTED_SETUP_SUITE,
        };
        use akita_types::binary_source::SelectedSetupMaterial;
        use std::sync::Mutex;
        use std::time::Instant;
        let started = Instant::now();
        let material = SelectedSetupMaterial::new(
            SelectedSetupContext::new(SELECTED_SETUP_SUITE, NORMATIVE_DESCRIPTOR_BYTES, [0; 32])
                .unwrap()
                .register()
                .unwrap(),
        );
        let registration_ns = started.elapsed().as_nanos();
        let matrix = material
            .matrix(SelectedCopy::Protected, MatrixPosition::RootA)
            .unwrap();
        // Independent serial oracle: one fresh admitted stream per entry.
        let started = Instant::now();
        let mut oracle = Vec::new();
        for row in 0..6u32 {
            for column in 0..4096u64 {
                let mut entry = [0u32; Q28_ENTRY];
                matrix
                    .typed_entry(row, column)
                    .unwrap()
                    .fill_q28(&mut entry)
                    .unwrap();
                oracle.extend_from_slice(&entry);
            }
        }
        let oracle_ns = started.elapsed().as_nanos();
        assert_eq!(oracle.len(), 6 * 4096 * Q28_ENTRY);
        for position in [
            MatrixPosition::RootB,
            MatrixPosition::RootD,
            MatrixPosition::TerminalA,
        ] {
            let other = material.matrix(SelectedCopy::Protected, position).unwrap();
            assert!(decode_selected_root_a(&other).is_err(), "{position:?}");
        }
        let carriers: Vec<u128> = (0..1u128 << 22)
            .map(|i| i.wrapping_mul(0x9e37_79b9_7f4a_7c15_f39c_c060_5ced_c835) ^ (i << 64))
            .collect();
        type Observed = ([u8; 2048], Vec<Q28Polynomial>, Vec<i8>);
        let reference: Mutex<Option<Observed>> = Mutex::new(None);
        in_worker_pools(|threads| {
            let started = Instant::now();
            let (coefficients, rank, width) = decode_selected_root_a(&matrix).unwrap();
            let decode_ns = started.elapsed().as_nanos();
            assert_eq!((rank, width), (6, 4096));
            assert!(coefficients == oracle, "decode, workers {threads}");
            let started = Instant::now();
            let prepared =
                PreparedLimbCommitMatrix::prepare(MODULUS, Q28_ENTRY, rank, width, &coefficients)
                    .unwrap();
            let prepare_ns = started.elapsed().as_nanos();
            // Every prepared entry inverts to its centered admitted coefficients.
            let mut inverse = [0i32; Q28_ENTRY];
            for (index, (slots, entry)) in prepared
                .matrix_ntt()
                .iter()
                .zip(oracle.chunks_exact(Q28_ENTRY))
                .enumerate()
            {
                prepared
                    .domain()
                    .inverse_centered(slots, &mut inverse)
                    .unwrap();
                for (&value, &residue) in inverse.iter().zip(entry) {
                    let expected = if residue > MODULUS / 2 {
                        i64::from(residue) - i64::from(MODULUS)
                    } else {
                        i64::from(residue)
                    };
                    assert_eq!(i64::from(value), expected, "entry {index}");
                }
            }
            let bytes = (
                prepared.matrix_bytes(),
                prepared.prepared_bytes(),
                prepared.workspace_bytes(),
            );
            drop(prepared);
            let started = Instant::now();
            let source = CpuSelectedSource::commit(material.clone(), carriers.clone()).unwrap();
            let commit_ns = started.elapsed().as_nanos();
            // Observations only: no timing assertion, no full-proof claim.
            println!(
                "selected-root-a-public workers:{threads}; registration-ns:{registration_ns}; serial-oracle-decode-ns:{oracle_ns}; decode-ns:{decode_ns}; prepare-ns:{prepare_ns}; full-source-commit-ns:{commit_ns}; raw-a-bytes:{}; prepared-matrix-bytes:{}; prepared-payload-bytes:{}; workspace-bytes-per-worker:{}",
                coefficients.len() * core::mem::size_of::<u32>(),
                bytes.0,
                bytes.1,
                bytes.2
            );
            assert!(*source.a_coefficients == *oracle.as_slice());
            let observed = (
                source.commitment_bytes(),
                source.images.to_vec(),
                source.image_digits.to_vec(),
            );
            let mut reference = reference.lock().unwrap();
            match reference.as_ref() {
                None => *reference = Some(observed),
                Some(first) => assert!(*first == observed, "source, workers {threads}"),
            }
        });
    }
}

/// Actual admitted source/operation ownership for the new borrowed A view.
/// The context and terminal are component fixtures, not a complete PCS proof;
/// setup/source registration, the owning proof lease and root construction
/// are real. The full native gate independently checks proof/transcript bytes.
#[cfg(test)]
mod reduced_a_lifetime_tests {
    use super::prefix_tests::Context;
    use crate::native_root::{CpuSelectedSetup, CpuSelectedSource};
    use akita_algebra::binary::{BinaryField128 as H, BinaryField162 as H162};
    use akita_challenges::{
        BinaryChallengeProfile, BinaryChallengeSampler, BinaryScalarRing, Challenges,
        SparseChallenge,
    };
    use akita_error::AkitaError;
    use akita_params::selected_magnetar::{
        SelectedCopy, SelectedSetupContext, NORMATIVE_DESCRIPTOR_BYTES, SELECTED_SETUP_SUITE,
    };
    use akita_prover::backend::ProofScopeConsumer;
    use akita_types::binary_source::{
        BinaryProjectionRows, CarrierClaimMetadata, SelectedCarrierClaim, SelectedRootLayout,
        SelectedSetupMaterial,
    };
    use jolt_field::{Prime128Offset275 as P, Ring};
    use std::cell::Cell;

    #[test]
    #[ignore = "actual registered setup/source and live root relation; run explicitly under the host lock"]
    fn reduced_a_view_rejects_foreign_context_expired_owner_and_aborted_relation() {
        let material = SelectedSetupMaterial::new(
            SelectedSetupContext::new(SELECTED_SETUP_SUITE, NORMATIVE_DESCRIPTOR_BYTES, [0; 32])
                .unwrap()
                .register()
                .unwrap(),
        );
        let setup = CpuSelectedSetup::prepare(material.clone()).unwrap();
        let source = CpuSelectedSource::commit(material.clone(), vec![0; 1 << 22]).unwrap();
        let mut header = include_bytes!(
            "../../../../../specs/magnetar-selected/transcript-vectors/trusted-headers/header-0.bin"
        )
        .to_vec();
        let end = header.len();
        header[end - 4096..].copy_from_slice(setup.setup_commitment_bytes());
        let mut context = Context {
            header,
            root: source.commitment_bytes(),
            role: 493,
            copy: 1,
        };
        let proof = setup.begin_opening(&source, &context).unwrap();
        let claim = SelectedCarrierClaim::new(
            material.clone(),
            SelectedCopy::Protected,
            CarrierClaimMetadata {
                claim_id: 52,
                consumer: 1,
                consumption_role: 493,
                length: 1 << 29,
                polynomial: [0x1d; 32],
            },
            &[H::ZERO; 29],
            H::ZERO,
        )
        .unwrap();
        // G is zero, so these zero terminal endpoints are its actual values.
        let terminal = claim
            .terminal(&[H162::ZERO; 7], &[H162::ZERO; 22], H162::ZERO, H162::ZERO)
            .unwrap();
        context.role = 516;
        let preparation = proof.prepare_selected_root(&terminal, &context).unwrap();
        let profile =
            BinaryChallengeProfile::bounded_weight(BinaryScalarRing::Cyclotomic243, 46).unwrap();
        // This component fixture uses the public sampler/draw seam, including
        // its deterministic sign rule. Full selected wire replay is covered by
        // the independent complete two-copy opening gate.
        let mut c0_channel = akita_transcript::new_prover_channel(b"reduced-view-owner-fixture");
        let sampled = BinaryChallengeSampler::new(profile)
            .sample_challenges(
                &mut akita_challenges::ProverFoldDraw::new(&mut c0_channel, 0, 1),
                256,
            )
            .unwrap();
        let challenges = Challenges::from_sparse(
            sampled
                .iter()
                .map(|challenge| SparseChallenge {
                    positions: challenge
                        .terms()
                        .iter()
                        .map(|term| u32::from(term.position))
                        .collect(),
                    coeffs: challenge
                        .terms()
                        .iter()
                        .map(|term| term.coefficient)
                        .collect(),
                })
                .collect(),
            256,
            1,
        )
        .unwrap();
        context.role = 517;
        let relation = preparation.fold(&challenges, &context).unwrap();
        let view = relation.reduced_matrix().unwrap();
        let layout = relation.layout().unwrap();
        let reads = Cell::new(0);
        let observe = |coefficients: &[u32]| -> Result<usize, AkitaError> {
            reads.set(reads.get() + 1);
            assert!(std::ptr::eq(coefficients, source.a_coefficients.as_ref()));
            Ok(coefficients.len())
        };
        assert_eq!(
            view.with_coefficients(&material, &context, observe)
                .unwrap(),
            6 * 4096 * 648
        );
        assert_eq!(reads.get(), 1);
        let foreign = SelectedSetupMaterial::new(material.registration().clone());
        let foreign_layout = SelectedRootLayout::new(foreign.clone()).unwrap();
        assert!(view
            .with_coefficients(foreign_layout.material(), &context, observe)
            .is_err());
        assert_eq!(reads.get(), 1, "foreign owner must not access coefficients");
        for change in 0..3 {
            let mut changed = Context {
                header: context.header.clone(),
                root: context.root,
                role: context.role,
                copy: context.copy,
            };
            match change {
                0 => changed.copy = 2,
                1 => changed.header[end - 1] ^= 1,
                _ => changed.root[0] ^= 1,
            }
            assert!(view
                .with_coefficients(&material, &changed, observe)
                .is_err());
            assert_eq!(
                reads.get(),
                1,
                "foreign full context must not access coefficients"
            );
        }
        assert_eq!(
            view.with_coefficients(&material, &context, observe)
                .unwrap(),
            6 * 4096 * 648
        );

        let pool: Vec<u32> = (0..7 * 6 * 648).map(|i| (i * 17 + 11) as u32).collect();
        let projections = BinaryProjectionRows::selected_q28(&pool).unwrap();
        let batches = [P::from_u64(1); 13];
        let build_relation = |coefficients: &[u32]| {
            layout.relation_reduced_q28(
                &terminal,
                &challenges,
                P::from_u64(1),
                &batches,
                &projections,
                &[0; 7],
                &source.commitment,
                &preparation.d,
                coefficients,
                |x: &P| jolt_field::CanonicalEncoding::to_u128_checked(x),
            )
        };
        // The same view successfully compiles a genuine relation while live.
        let live = view
            .with_coefficients(&material, &context, build_relation)
            .unwrap();
        assert_eq!(live.claim(), P::from_u64(0));
        drop(live);
        // Even if ownership expires during computation, no relation is returned.
        assert!(view
            .with_coefficients(&material, &context, |coefficients| {
                let linear = build_relation(coefficients)?;
                setup.backend.finish_scope(&proof.session)?;
                Ok(linear)
            })
            .is_err());
        assert!(relation.reduced_matrix().is_err());
        let reads_before = reads.get();
        assert!(view
            .with_coefficients(&material, &context, observe)
            .is_err());
        assert_eq!(
            reads.get(),
            reads_before,
            "expired view must not access coefficients"
        );
        assert!(
            view.with_coefficients(&material, &context, build_relation)
                .is_err(),
            "expired view must not compile another relation"
        );
    }
}
