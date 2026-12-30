//! Byte, witness and security model of one fold level under the projected L2 norm check,
//! and of the terminal.
//!
//! Components the mode does not change are priced by the production formulas (payload
//! compression, sumcheck round encoding, extension-opening reduction, grinding nonces,
//! terminal encoding). `calibrate` checks them against the shipped schedules.

use akita_challenges::{
    selective_l2_challenge_config, selective_l2_operator_norm_rejection, SparseChallengeConfig,
};
use akita_params::sis::SisModulusProfileId;
use akita_params::tail_golomb_rice_low_bits::{
    golomb_rice_l2_planner_payload_bytes, rice_low_bits_for_cap, tail_z_planner_bits_per_coord,
    wire_rice_low_bits,
};
use akita_params::{
    extension_opening_reduction_level_bytes, field_bytes, multilinear_point_loss_factor,
    padded_setup_prefix_len, polynomial_identity_loss_factor, ring_switch_alpha_loss_factor,
    terminal_sent_blocks, ChallengeFieldOrder, CommitmentPayloadMode, CommitmentSliceCount,
    CompressionChainPlan, CompressionMapPlan, GrindingRun, GrindingSite, OpeningMethod,
    PolynomialGroupLayout, MAX_COMPRESSION_INPUT_BYTES, TERMINAL_BLOCK_DIGEST_BYTES,
};
use akita_projection::{Q128_MODULUS, Q64_MODULUS};
use akita_sis_estimator::akita::AkitaModulusProfileId;

pub(crate) use crate::caps::{Caps, SegmentNorm, SHIPPED_MARKOV};
use crate::pool::{Draw, PoolFamily, PoolSizing};
use crate::proj::{project, ProjectedSegment, Projection, ProjectionCache, ProjectionLimit};
use crate::setup::{LevelShape, TerminalShape};
use crate::sis::SisTable;
use crate::tail::{CoefficientBound, MAX_GRINDS};
use crate::StudyError;

/// Completeness margin of the typical axis over the expected squared norm.
pub(crate) const TYPICAL_MARGIN: f64 = 1.07;
/// Typical-axis bound on one response cell, in standard deviations. A cell beyond it is a
/// rejected fold nonce.
const TYPICAL_CELL_SIGMAS: f64 = 8.0;
/// Operator-norm filters at 256 and 512, at the production weights: the `projected-l2`
/// rows of `scripts/operator_norm/`, whose certificates prove accepted sets of `2^129.08`
/// and `2^132.01`. The filter leaves `kappa_2` unchanged. `(threshold, certified
/// acceptance)`: the acceptance is the certificate's lower bound on the predicate's rate
/// over the in-range shell, as `code_filter_acceptance` gives it at 64 and 128.
fn research_filter(ring: usize) -> Option<(f64, f64)> {
    match ring {
        256 => Some((11.0, 0.2505)),
        512 => Some((11.0, 0.5959)),
        _ => None,
    }
}

/// Certified lower bound on the code filter's acceptance over the uniform shell: `p0` of
/// `scripts/operator_norm/d64` and `d128`.
fn code_filter_acceptance(ring: usize) -> f64 {
    match ring {
        64 => 0.234_910_65,
        128 => 0.480_273_91,
        _ => 0.0,
    }
}
/// Verifier field multiplications per sumcheck round and degree, and their unit time.
const FIELD_MUL_MS: f64 = 1.0e-4;

/// The response norm route, fixed by the plane count `delta`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ZRoute {
    /// (a) `delta = 1`: `z` itself.
    Direct,
    /// (b) `delta` in {2, 4}: per-plane exact sums and the triangle inequality.
    Triangle,
}

impl ZRoute {
    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::Direct => "a",
            Self::Triangle => "b",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RootPin {
    /// The shipped root commitment is kept: A, B, their bases, ranks and block shape.
    Frozen,
    /// Only the shipped root inner digit base is kept. On the shifted caps axis the root
    /// commitment carries the shifts of its source digits and inner-image digits.
    InnerBasis,
    /// As `InnerBasis`, with no shift in the root commitment: the source and the root
    /// inner-image digits keep their worst-case envelopes.
    InnerBasisNoShift,
    /// As `InnerBasisNoShift`, with the root inner image priced over the setup randomness
    /// of `A` (`SETUP_RANDOM_ROOT_T` times uniform digits), for inputs chosen independently
    /// of the setup: not the standard completeness notion.
    InnerBasisSetupRandom,
}

/// Root inner-image energy over uniform digits for inputs chosen independently of the setup,
/// repeated-block inputs included.
const SETUP_RANDOM_ROOT_T: f64 = 1.29;

impl RootPin {
    /// The root commitment carries no shift.
    pub(crate) fn unshifted(self) -> bool {
        matches!(
            self,
            Self::Frozen | Self::InnerBasisNoShift | Self::InnerBasisSetupRandom
        )
    }
}

/// Largest magnitudes a recursive witness may store.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CellCap {
    /// Largest digit base (log2) of `e`, `t` and quotient digits.
    pub(crate) digit_log_basis: u32,
    /// Bit width of a stored response cell, sign included.
    pub(crate) response_bits: u32,
}

/// What a stored cell's width must hold.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Storage {
    /// Every cell the proved bound admits fits the cell width, and the fold accumulator
    /// `|cell| * blocks * kappa_1` fits i32.
    Proved,
    /// Storage width is a prover performance choice: the honest cell (8 sigma of the
    /// level's own cap) fits the fast width, an exact runtime check moves an attempt that
    /// does not fit to i32 cells and i64 accumulators, and only the proved bound must fit
    /// that fallback.
    Fallback,
}

impl CellCap {
    pub(crate) const I8: Self = Self {
        digit_log_basis: 6,
        response_bits: 8,
    };
    pub(crate) const I16: Self = Self {
        digit_log_basis: 15,
        response_bits: 16,
    };

    pub(crate) fn label(self) -> &'static str {
        match self.digit_log_basis {
            6 => "cells<=2^6/2^8",
            _ => "cells<=2^15",
        }
    }
}

/// What the verifier reads from setup, capped at the baseline's (`SetupAccount`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum VerifierCap {
    /// The sum of every level's direct scan: verifier setup time.
    ScanTotal,
    /// The prefix read more than once (every level's scan but the root's, the terminal A
    /// and every compression map): resident verifier setup.
    Resident,
}

/// Which operator-norm filters the fold challenges carry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum OpNorm {
    /// The filters a digit-range level or a packed draw takes: evaluation-trace draws at 64
    /// and 128, packed draws at 128, 256 and 512 (`filter_family`).
    Code,
    /// `Code`'s filters plus the evaluation-trace filters at 256 and 512. Dev's
    /// `fold_challenge_family` draws them on a projected-L2 level from the certificate rows
    /// the packed 256 and 512 draws use, so they need no code of their own.
    Planned,
}

impl OpNorm {
    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::Code => {
                "code(filters offered: ET 64/128, packed 128/256/512; rank rule, ET 64 shell searched)"
            }
            Self::Planned => {
                "planned(filters offered: code + ET 256/512; rank rule, ET 64 shell searched)"
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Axes {
    pub(crate) caps: Caps,
    pub(crate) opnorm: OpNorm,
    /// `None` leaves the route free.
    pub(crate) z_route: Option<ZRoute>,
    pub(crate) root: RootPin,
    pub(crate) cells: CellCap,
    pub(crate) storage: Storage,
    pub(crate) coefficients: CoefficientBound,
    /// Catalog levels kept as shipped in front of the searched levels.
    pub(crate) prefix: CatalogPrefix,
    /// The schedule fixes the terminal decode width: i32 when the proved coefficient bound
    /// exceeds i16; otherwise the bound on every terminal coefficient must fit
    /// i16 (proved on provable axes, modelled on the typical one).
    pub(crate) terminal_escape: bool,
    /// B and D may sit over ring dimension 32 (the code's outer and opening dispatch arms
    /// start at 64; the Euclidean table and the NTT already cover 32).
    pub(crate) outer_ring_32: bool,
    /// The terminal's Rice low-bit width is the schedule constant `k*`, the least `k < 64`
    /// minimizing the L2 planner bound `P(k)`; otherwise it is the production
    /// rule's width from the response scale.
    pub(crate) rice_searched: bool,
    /// Every recursive witness fits I16 cells, so no level needs I32 witness cells.
    pub(crate) i16_cells_only: bool,
    /// Level 0's `ê` takes the fixed-lift shift, a proof-only scalar; otherwise it keeps
    /// its worst-case envelope.
    pub(crate) level0_e_shift: bool,
    /// The root's first-direct setup capacity may not exceed the baseline's, and the root
    /// may take B slices to meet it.
    pub(crate) setup_capped: bool,
    /// A cap at the baseline's value on what the verifier reads from setup, beside the setup
    /// caps.
    pub(crate) verifier_cap: Option<VerifierCap>,
    /// The root A matrix may sit over ring dimension 1024, beyond the Euclidean width
    /// table's 512.
    pub(crate) root_ring_1024: bool,
    /// The root inner digit base ranges over production's domain for the source, not
    /// only the shipped base.
    pub(crate) root_basis_searched: bool,
    /// Every level keeps the catalog's shape: ring dimensions, positions, packing, B
    /// slices, digit bases and payload mode, and the terminal's ring and positions.
    pub(crate) catalog_shapes: bool,
    /// Every level takes only the forms the production planner's every-level placement
    /// offers: digit bases at most `2^8` (`MAX_I8_LOG_BASIS`), filtered draws at ring
    /// dimension 128 and below, and the response digits of
    /// `ProjectedL2Levels::EVERY_LEVEL_RESPONSE_DIGITS` (one digit, two planes of radix
    /// `2^4`, `2^5` or `2^6`, four planes of radix `2^2`, `2^5` or `2^6`).
    pub(crate) planner_offers: bool,
}

impl Axes {
    pub(crate) fn label(&self) -> String {
        format!(
            "caps={} opnorm={} z={} root={} {} fit={}{}{}{}{}{}{}{}{}{}{}{}{}{}",
            self.caps.label(),
            self.opnorm.label(),
            self.z_route.map_or("free", ZRoute::label),
            match self.root {
                RootPin::Frozen => "frozen",
                RootPin::InnerBasis => "inner-pinned",
                RootPin::InnerBasisNoShift => "inner-pinned,unshifted",
                RootPin::InnerBasisSetupRandom => {
                    "inner-pinned,unshifted,root-t-over-setup-randomness(non-standard completeness)"
                }
            },
            self.cells.label(),
            match self.storage {
                Storage::Proved => "proved",
                Storage::Fallback => "runtime-check+wide-fallback",
            },
            self.coefficients.label(),
            match self.prefix {
                CatalogPrefix::None => String::new(),
                CatalogPrefix::PackedLevels => " packed=catalog-prefix(L-inf range proofs)".into(),
                CatalogPrefix::DigitRange(levels) => {
                    format!(" kept=catalog L0..L{}(digit-range)", levels - 1)
                }
            },
            if self.terminal_escape {
                " terminal=schedule-width"
            } else {
                " terminal=i16-fit"
            },
            if self.outer_ring_32 {
                " B,D ring>=32 (Euclidean keys; Fp64 32 raw only)"
            } else {
                ""
            },
            if self.rice_searched {
                " rice=k*(argmin P(k))"
            } else {
                ""
            },
            if self.level0_e_shift {
                " e0=shifted"
            } else {
                ""
            },
            if self.setup_capped {
                " setup<=baseline first-direct"
            } else {
                ""
            },
            match self.verifier_cap {
                None => "",
                Some(VerifierCap::ScanTotal) => " verifier-scan-total<=baseline",
                Some(VerifierCap::Resident) => " verifier-resident<=baseline",
            },
            if self.root_ring_1024 {
                " root A ring<=1024"
            } else {
                ""
            },
            if self.root_basis_searched {
                " root inner base searched"
            } else {
                ""
            },
            if self.catalog_shapes {
                " shapes=catalog"
            } else {
                ""
            },
            if self.i16_cells_only {
                " witness-cells<=i16"
            } else {
                ""
            },
            if self.planner_offers {
                " planner-offers(bases<=2^8, filters<=128, every-level response digits)"
            } else {
                ""
            },
        )
    }
}

/// Fold challenge family of one challenge ring.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Family {
    pub(crate) kappa2_sq: f64,
    pub(crate) kappa1: f64,
    /// Operator-norm bound used in the A collision: a certified filter's threshold, or
    /// `kappa_1` unfiltered.
    pub(crate) gamma: f64,
    /// An evaluation-trace filter at 256 or 512: a certificate row of the packed draws that
    /// no digit-range level selects.
    pub(crate) beyond_code: bool,
    /// Certified lower bound on the filter's acceptance over the uniform shell; 1 unfiltered.
    pub(crate) acceptance: f64,
    /// The level's filtered draw; `None` for an unfiltered family.
    pub(crate) draw: Option<Draw>,
}

impl Family {
    pub(crate) fn filtered(&self) -> bool {
        self.draw.is_some()
    }
}

/// The filtered family a draw in `ring` may take, `None` where `opnorm` offers no filter;
/// `packed` for a coefficient-packing subring draw.
///
/// `GroupOpenPhaseParams::fold_challenge_family` (dev) draws a selective-L2 filter for
/// evaluation-trace draws at 64 and 128, and a certified filter for packed draws wherever
/// a certificate covers the subring's production shell: 128, and 256 and 512 under
/// `projected-l2`. Packing at 64 keeps the (31, 10) shell, which no certificate covers.
/// `OpNorm::Planned` adds the 256 and 512 filters for evaluation-trace draws, which dev
/// serves on a projected-L2 level from the same certificate rows.
///
/// A filter is a choice, not a default (`DrawChoice`), as the selective-L2 policy filters
/// an evaluation-trace level only on the L2 A route.
pub(crate) fn filter_family(ring: usize, opnorm: OpNorm, packed: bool) -> Option<Family> {
    let planned = opnorm == OpNorm::Planned;
    if let Some(config) = selective_l2_challenge_config(ring) {
        if packed && SparseChallengeConfig::production_for_ring_dim(ring) != Some(config) {
            return None;
        }
        let rejection = selective_l2_operator_norm_rejection(ring, &config)?;
        return Some(Family {
            kappa2_sq: config.challenge_l2_sq_max() as f64,
            kappa1: config.l1_norm() as f64,
            gamma: f64::from(rejection.threshold),
            beyond_code: false,
            acceptance: code_filter_acceptance(ring),
            draw: None,
        });
    }
    let (gamma, acceptance) = research_filter(ring).filter(|_| packed || planned)?;
    Some(Family {
        gamma,
        beyond_code: !packed,
        acceptance,
        ..unfiltered_family(ring)?
    })
}

/// The production shell of `ring`, unfiltered: `Gamma = kappa_1`.
fn unfiltered_family(ring: usize) -> Option<Family> {
    let config = SparseChallengeConfig::production_for_ring_dim(ring)?;
    let kappa1 = config.l1_norm() as f64;
    Some(Family {
        kappa2_sq: config.challenge_l2_sq_max() as f64,
        kappa1,
        gamma: kappa1,
        beyond_code: false,
        acceptance: 1.0,
        draw: None,
    })
}

/// Payload, witness and setup cost of one compressed commitment image.
#[derive(Clone, Copy, Debug)]
pub(crate) struct CompressedImage {
    pub(crate) payload_bytes: usize,
    pub(crate) witness_cells: usize,
    /// Largest setup prefix any map of its chain reads.
    pub(crate) setup_fields: usize,
}

impl CompressedImage {
    fn of_chain(chain: &CompressionChainPlan, field_bytes: usize) -> Option<Self> {
        Some(Self {
            payload_bytes: chain.terminal_coefficients() * field_bytes,
            witness_cells: chain.unpacked_witness_bytes().ok()?,
            setup_fields: chain.max_setup_field_elements().ok()?,
        })
    }

    /// The two-map ladder over a source above `MAX_COMPRESSION_INPUT_BYTES`
    /// (`beyond_cap_maps`); the totals sum the maps as the chain's own accessors do.
    fn beyond_cap(
        profile: SisModulusProfileId,
        source_coefficients: usize,
        field_bytes: usize,
    ) -> Option<Self> {
        let maps = beyond_cap_maps(profile, source_coefficients)?;
        Some(Self {
            payload_bytes: maps[1].output_coefficients() * field_bytes,
            witness_cells: maps.iter().map(|map| map.real_digit_count()).sum(),
            setup_fields: beyond_cap_setup(&maps),
        })
    }
}

/// The two compression maps over a source above `MAX_COMPRESSION_INPUT_BYTES`, which
/// `CompressionChainPlan` refuses, at most `STUDY_COMPRESSION_INPUT_BYTES`: each map is
/// production's (`CompressionMapPlan::new`, with its SIS check) at the ring dimensions of
/// production's chain. Only the study's larger-source sizing reads them.
pub(crate) fn beyond_cap_maps(
    profile: SisModulusProfileId,
    source_coefficients: usize,
) -> Option<[CompressionMapPlan; 2]> {
    let input_cap = compression_input_cap().ok()?;
    let source_bytes = source_coefficients * field_bytes(profile.field_bits());
    if source_bytes <= MAX_COMPRESSION_INPUT_BYTES || source_bytes > input_cap {
        return None;
    }
    let chain = CompressionChainPlan::for_image(profile, 1, 64).ok()?;
    let [first_shape, second_shape] = chain.maps() else {
        return None;
    };
    let first = CompressionMapPlan::new(
        profile,
        source_coefficients,
        first_shape.ring_dimension(),
        1,
    )
    .ok()?;
    let second = CompressionMapPlan::new(
        profile,
        first.output_coefficients(),
        second_shape.ring_dimension(),
        1,
    )
    .ok()?;
    Some([first, second])
}

/// Largest setup prefix of `beyond_cap_maps`'s two maps.
pub(crate) fn beyond_cap_setup(maps: &[CompressionMapPlan; 2]) -> usize {
    maps.iter()
        .map(|map| map.output_rank() * map.input_width() * map.ring_dimension())
        .max()
        .unwrap_or(0)
}

/// Field-dependent constants and the production formulas bound to them.
pub(crate) struct FieldModel {
    pub(crate) bits: u32,
    pub(crate) bytes: usize,
    pub(crate) challenge_bytes: usize,
    pub(crate) challenge_bits: u32,
    pub(crate) claim_ext_degree: usize,
    pub(crate) modulus: u128,
    pub(crate) estimator_profile: AkitaModulusProfileId,
    /// Ring dimensions of the two compression maps: widths of the F and H quotient rows.
    pub(crate) compression_dims: [usize; 2],
    /// `pow_nonce_bytes[loss]`, from the production grinding rule.
    pow_nonce_bytes: Vec<usize>,
    /// `compressed_images[j]`: production compression of an image of
    /// `IMAGE_COEFFICIENT_STEP * j` coefficients, `None` when the chain rejects it.
    compressed_images: Vec<Option<CompressedImage>>,
}

const MAX_TABLED_LOSS: u64 = 8192;

/// Largest compressed B/D image in bytes: production's `MAX_COMPRESSION_INPUT_BYTES`, or
/// `STUDY_COMPRESSION_INPUT_BYTES` to size a larger cap.
fn compression_input_cap() -> Result<usize, StudyError> {
    match std::env::var("STUDY_COMPRESSION_INPUT_BYTES") {
        Ok(bytes) => Ok(bytes.parse::<usize>()?),
        Err(_) => Ok(MAX_COMPRESSION_INPUT_BYTES),
    }
}
/// Coefficient step of the compressed-image table: the narrowest B/D ring, so a rank-3
/// ring-32 image is priced at its own 96 coefficients.
const IMAGE_COEFFICIENT_STEP: usize = 32;
const MAX_TABLED_IMAGE_COEFFICIENTS: usize = 8192;

impl FieldModel {
    /// Bound on a next-witness cell per stored digit bound: over an extension field a
    /// packed coordinate is the difference of two cells.
    pub(crate) fn packed_cell(&self) -> f64 {
        if self.claim_ext_degree > 1 {
            2.0
        } else {
            1.0
        }
    }

    pub(crate) fn new(
        bits: u32,
        challenge_bits: u32,
        claim_ext_degree: usize,
        grinding_order: ChallengeFieldOrder,
    ) -> Result<Self, StudyError> {
        let (modulus, estimator_profile, sis_profile) = match bits {
            128 => (
                Q128_MODULUS,
                AkitaModulusProfileId::Q128Offset6A23801F,
                SisModulusProfileId::Q128Offset6A23801F,
            ),
            64 => (
                Q64_MODULUS,
                AkitaModulusProfileId::Q64Offset59,
                SisModulusProfileId::Q64Offset59,
            ),
            _ => return Err(format!("no model for a {bits}-bit field").into()),
        };
        let chain = CompressionChainPlan::for_image(sis_profile, 1, 64)?;
        let [first, second] = chain.maps() else {
            return Err("compression chain is not two maps".into());
        };
        let pow_nonce_bytes = (0..=MAX_TABLED_LOSS)
            .map(|loss| {
                GrindingRun::proof_of_work(
                    GrindingSite::Stage2Batch { level: 0 },
                    loss.max(1),
                    grinding_order,
                )?
                .nonce_max_bytes()
            })
            .collect::<Result<_, _>>()?;
        let bytes = field_bytes(bits);
        let dims = [first.ring_dimension(), second.ring_dimension()];
        let compressed_images = (0..=MAX_TABLED_IMAGE_COEFFICIENTS / IMAGE_COEFFICIENT_STEP)
            .map(|steps| {
                let coefficients = steps * IMAGE_COEFFICIENT_STEP;
                if coefficients * bytes <= MAX_COMPRESSION_INPUT_BYTES {
                    let chain =
                        CompressionChainPlan::try_for_complete_source(sis_profile, coefficients)
                            .ok()??;
                    CompressedImage::of_chain(&chain, bytes)
                } else {
                    CompressedImage::beyond_cap(sis_profile, coefficients, bytes)
                }
            })
            .collect();
        Ok(Self {
            bits,
            bytes,
            challenge_bytes: field_bytes(challenge_bits),
            challenge_bits,
            claim_ext_degree,
            modulus,
            estimator_profile,
            compression_dims: dims,
            pow_nonce_bytes,
            compressed_images,
        })
    }

    pub(crate) fn compressed_image(&self, coefficients: usize) -> Option<CompressedImage> {
        if !coefficients.is_multiple_of(IMAGE_COEFFICIENT_STEP) {
            return None;
        }
        self.compressed_images
            .get(coefficients / IMAGE_COEFFICIENT_STEP)
            .copied()
            .flatten()
    }

    pub(crate) fn pow_bytes(&self, loss: u64) -> usize {
        self.pow_nonce_bytes[loss.min(MAX_TABLED_LOSS) as usize]
    }

    /// Nonce bytes of `rounds` sumcheck rounds of one degree.
    pub(crate) fn sumcheck_nonce_bytes(&self, rounds: usize, degree: usize) -> usize {
        rounds * polynomial_identity_loss_factor(degree).map_or(0, |loss| self.pow_bytes(loss))
    }

    /// Extension-opening reduction of an evaluation-trace level whose predecessor ran
    /// `predecessor_rounds` relation rounds: `(proof bytes, nonce bytes)`.
    pub(crate) fn extension_opening_reduction(&self, predecessor_rounds: usize) -> (usize, usize) {
        if self.claim_ext_degree == 1 {
            return (0, 0);
        }
        let bytes = extension_opening_reduction_level_bytes(
            self.challenge_bits,
            self.claim_ext_degree,
            PolynomialGroupLayout::singleton(predecessor_rounds),
        )
        .unwrap_or(0);
        let split_bits = self.claim_ext_degree.trailing_zeros() as usize;
        let rounds = predecessor_rounds.saturating_sub(split_bits);
        let nonces = self.pow_bytes(multilinear_point_loss_factor(split_bits).unwrap_or(1))
            + self.sumcheck_nonce_bytes(rounds, 2);
        (bytes, nonces)
    }

    /// Nonces of the sites every fold level has, whatever proves the norms.
    pub(crate) fn level_fixed_nonce_bytes(
        &self,
        ring_dimension: usize,
        blocks: usize,
        relation_rounds: usize,
        compressed: bool,
    ) -> usize {
        // Both opening methods price this site by the native inner ring.
        let alpha = ring_switch_alpha_loss_factor(OpeningMethod::EvaluationTrace, ring_dimension)
            .unwrap_or(1);
        // Fold response search, fold challenge work, ring-switch alpha, the two relation
        // points, the Stage 2 batch and, when compressed, the binary batch.
        2 + fold_work_nonce_bytes(blocks)
            + self.pow_bytes(alpha)
            + self.pow_bytes(relation_rounds as u64)
            + self.pow_bytes(4)
            + self.pow_bytes(1) * (1 + usize::from(compressed))
            + self.sumcheck_nonce_bytes(relation_rounds, 3)
    }
}

/// The fold challenge proof of work is priced against the family's set size; its nonce
/// grows to three bytes near 256 blocks. Calibrated: at most one byte off per level.
fn fold_work_nonce_bytes(blocks: usize) -> usize {
    if blocks >= 256 {
        3
    } else {
        2
    }
}

/// Fold response search and fold challenge work of the terminal fold.
pub(crate) fn terminal_fixed_nonce_bytes(blocks: usize) -> usize {
    2 + fold_work_nonce_bytes(blocks)
}

/// Length prefix and block digest of the terminal message.
pub(crate) const TERMINAL_FRAMING_BYTES: usize = 4 + TERMINAL_BLOCK_DIGEST_BYTES;
/// Largest collision norm squared of the Euclidean width table.
const MAX_LOG2_COLLISION_SQ: f64 = 84.0;
/// Grinding loss of the projection batching challenge, per projection.
const LAMBDA_LOSS: u64 = 160;

/// Per-coordinate magnitude scale of a clear response over its standard deviation.
/// Production takes the scale from its own response-peak model; 4 reproduces the low-bit
/// width and the scheduled budget of every shipped terminal of the three cases.
const TERMINAL_SCALE_SIGMAS: f64 = 4.0;

/// Bytes of a clear response of `coordinates` values under an L2 cap.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ResponseBytes {
    /// Production rule: the scheduled budget or the L2 planner bound at the wire low-bit
    /// width, whichever is smaller.
    pub(crate) bytes: usize,
    /// The L2 planner bound alone at the wire low-bit width.
    pub(crate) planner_bytes: usize,
    pub(crate) low_bits: u32,
    /// The L2 planner bound `P(k*)` at `k*`, the least width minimizing it.
    pub(crate) best_bytes: usize,
    pub(crate) best_low_bits: u32,
}

pub(crate) fn terminal_response_bytes(
    coordinates: usize,
    l2_sq_cap: u128,
) -> Option<ResponseBytes> {
    let sigma = (l2_sq_cap as f64 / coordinates as f64).sqrt();
    let scale = (TERMINAL_SCALE_SIGMAS * sigma).ceil() as u128;
    let low_bits = wire_rice_low_bits(scale);
    let scheduled =
        (coordinates * tail_z_planner_bits_per_coord(rice_low_bits_for_cap(scale))).div_ceil(8);
    let planner_bytes = golomb_rice_l2_planner_payload_bytes(coordinates, l2_sq_cap, low_bits)?;
    let (best_bytes, best_low_bits) = (0..64u32)
        .filter_map(|low_bits| {
            golomb_rice_l2_planner_payload_bytes(coordinates, l2_sq_cap, low_bits)
                .map(|bytes| (bytes, low_bits))
        })
        .min()?;
    Some(ResponseBytes {
        bytes: scheduled.min(planner_bytes),
        planner_bytes,
        low_bits,
        best_bytes,
        best_low_bits,
    })
}

/// Shape of one fold level's next witness and payloads.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Shape {
    pub(crate) blocks: usize,
    pub(crate) positions: usize,
    pub(crate) commit_digits: usize,
    pub(crate) d_a: usize,
    /// Coefficients of one opening value: the packed partial width, or the inner ring.
    pub(crate) partial_width: usize,
    pub(crate) quotient_lift: bool,
    pub(crate) n_a: usize,
    /// Field coefficients of the outer and opening commitment images.
    pub(crate) b_image: usize,
    pub(crate) d_image: usize,
    pub(crate) digits_t: usize,
    pub(crate) digits_e: usize,
    pub(crate) response_planes: usize,
    pub(crate) compressed: bool,
}

/// Next-witness cells by segment.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Cells {
    pub(crate) z: usize,
    pub(crate) e: usize,
    pub(crate) t: usize,
    pub(crate) quotient: usize,
    pub(crate) compression: usize,
}

impl FieldModel {
    pub(crate) fn cells(&self, shape: &Shape) -> Option<Cells> {
        let compression = if shape.compressed {
            self.compressed_image(shape.b_image)?.witness_cells
                + self.compressed_image(shape.d_image)?.witness_cells
        } else {
            0
        };
        let quotient = if shape.quotient_lift {
            let rows = shape.partial_width
                + shape.n_a * shape.d_a
                + shape.b_image
                + shape.d_image
                + if shape.compressed {
                    2 * (self.compression_dims[0] + self.compression_dims[1])
                } else {
                    0
                };
            shape.digits_e * rows
        } else {
            0
        };
        Some(Cells {
            z: shape.positions * shape.commit_digits * shape.d_a * shape.response_planes,
            e: shape.blocks * shape.digits_e * shape.partial_width,
            t: shape.blocks * shape.n_a * shape.digits_t * shape.d_a,
            quotient,
            compression,
        })
    }

    /// Bytes of one commitment image on the wire.
    pub(crate) fn payload_bytes(&self, image: usize, compressed: bool) -> Option<usize> {
        if compressed {
            Some(self.compressed_image(image)?.payload_bytes)
        } else {
            Some(image * self.bytes)
        }
    }

    pub(crate) fn stage2_bytes(&self, rounds: usize) -> usize {
        rounds * 3 * self.challenge_bytes
    }

    /// Clear inner images and opening values of the terminal fold: `(t, e)` bytes.
    pub(crate) fn terminal_clear_bytes(
        &self,
        blocks: usize,
        n_a: usize,
        d_a: usize,
    ) -> Option<(usize, usize)> {
        let sent = terminal_sent_blocks(blocks)?;
        Some((sent * n_a * d_a * self.bytes, sent * d_a * self.bytes))
    }
}

/// A committed witness as the next fold sees it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Witness {
    /// Field-coefficient cells.
    pub(crate) cells: usize,
    /// Squared norm on the caps axis: expected (typical) or enforced cap (provable).
    pub(crate) energy: f64,
    /// Bound on one cell's absolute value.
    pub(crate) cell_bound: f64,
    /// Inner digits per committed field coefficient (above 1 only for a dense root).
    pub(crate) commit_digits: usize,
    /// Relation rounds of the level that produced it (0 for the root source).
    pub(crate) rounds: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Geometry {
    pub(crate) d_a: usize,
    /// Challenge subring of coefficient packing, `None` for the evaluation-trace method.
    pub(crate) subring: Option<usize>,
    pub(crate) positions: usize,
    pub(crate) draw: DrawChoice,
}

/// How a draw chooses its challenge family.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DrawChoice {
    /// The production shell, filtered by the rank rule (`Model::rank_rule`) where the
    /// offered filter keeps that shell: 128, 256 and 512.
    RankRule,
    /// The production shell, unfiltered: what a filtered draw's gain is measured against.
    /// Also searched beside `RankRule` under a tail coefficient bound
    /// (`Model::unfiltered_priced_apart`).
    Unfiltered,
    /// The offered filter's own shell where it differs from the production shell: dev's
    /// (31, 11) selective-L2 shell at evaluation-trace 64. Its larger `kappa`s change the
    /// caps downstream, so the search chooses it.
    FilterShell,
}

/// A same-shell filter's effect on A's rank, which is all it can change.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RankRule {
    pub(crate) filtered_n_a: Option<usize>,
    pub(crate) unfiltered_n_a: Option<usize>,
    /// The filter's pool passes the run-out limit.
    pub(crate) admitted: bool,
}

impl RankRule {
    /// The filter lowers A's rank, or makes A feasible.
    pub(crate) fn wanted(&self) -> bool {
        match (self.filtered_n_a, self.unfiltered_n_a) {
            (Some(filtered), Some(unfiltered)) => filtered < unfiltered,
            (Some(_), None) => true,
            (None, _) => false,
        }
    }

    /// The draw filters exactly when the filter is wanted and its pool passes the run-out limit; a tie
    /// draws unfiltered.
    pub(crate) fn fired(&self) -> bool {
        self.admitted && self.wanted()
    }
}

/// A draw's family and A rank, as `Model::rank_rule` settles them.
struct RankedDraw {
    family: Family,
    n_a: usize,
    log2_a_collision: f64,
    rule: Option<RankRule>,
}

impl Geometry {
    pub(crate) fn ring(&self) -> usize {
        self.subring.unwrap_or(self.d_a)
    }
}

/// One way to store the fold response.
/// Largest terminal response coefficient the verifier decodes. The width is a schedule
/// constant, so no proof carries a tag for it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct TerminalWire {
    pub(crate) limit: f64,
}

impl TerminalWire {
    pub(crate) const I16: Self = Self {
        limit: i16::MAX as f64,
    };
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct ResponseDigits {
    pub(crate) log_basis: u32,
    pub(crate) planes: usize,
    pub(crate) route: ZRoute,
    cells: usize,
    /// Contribution to the next source energy.
    energy: f64,
    /// Lift budget terms: the part that splits with the cells and the part that does not.
    lift_split: f64,
    lift_fixed: f64,
    /// Per-cell worst case of the splitting part, summed: the budget of `1/k` of the cells is
    /// `min(lift_split, lift_split_worst / k)`. A shift bounds a whole plane, not a part.
    lift_split_worst: f64,
    /// Enforced cap on the un-hatted `|z|^2`.
    pub(crate) response_cap: f64,
    pub(crate) cell_bound: f64,
}

/// The free parameters of one fold level.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Choice {
    pub(crate) geometry: Geometry,
    pub(crate) response: ResponseDigits,
    /// Digit bases (log2) of the inner-image and of the opening and quotient digits.
    pub(crate) log_basis_t: u32,
    pub(crate) log_basis_e: u32,
    pub(crate) compressed: bool,
}

/// Root commitment kept from the shipped schedule.
#[derive(Clone, Copy, Debug)]
pub(crate) struct FrozenRoot {
    pub(crate) geometry: Geometry,
    pub(crate) n_a: usize,
    pub(crate) n_b: usize,
    pub(crate) d_b: usize,
    pub(crate) slices: usize,
    pub(crate) log_basis_t: u32,
    /// Bytes of the shipped root range proof and its nonces. The frozen outer commitment
    /// is sized for an L-infinity collision bound and fails Euclidean pricing, so its
    /// inner-image digits keep their range proof.
    pub(crate) range_proof_bytes: usize,
}

/// Leading catalog levels kept as shipped: coefficient packing with L-inf range proofs.
#[derive(Clone, Copy, Debug)]
pub(crate) struct KeptPrefix {
    pub(crate) levels: usize,
    /// Their catalog bytes, less the commitment payload of the witness they hand on, which
    /// the next level prices.
    pub(crate) bytes: usize,
    pub(crate) cells: usize,
    /// No searched level may pack: a kept level ended packing, or the row keeps packing
    /// out of the mode.
    pub(crate) packing_ended: bool,
    /// A kept level carries its payloads raw, so every searched level does too.
    pub(crate) raw_started: bool,
}

/// Catalog levels a row keeps as shipped, in front of the searched levels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CatalogPrefix {
    /// Every level is searched.
    None,
    /// The catalog's leading coefficient-packing levels; no searched level packs.
    PackedLevels,
    /// The catalog's first `k` levels, each on the digit-range check. The searched
    /// projected-L2 levels follow them, so no digit-range Stage-1 prover folds a
    /// projected-L2 level's output.
    DigitRange(usize),
}

pub(crate) struct Model {
    pub(crate) prefix: Option<KeptPrefix>,
    pub(crate) field: FieldModel,
    pub(crate) sis: SisTable,
    pub(crate) axes: Axes,
    pub(crate) frozen_root: Option<FrozenRoot>,
    /// Largest first-direct setup capacity the root may need, when the row caps it.
    pub(crate) setup_cap: Option<usize>,
    /// Largest setup prefix any searched level or the terminal may read, when the row
    /// caps it (`SetupAccount::setup_fields`).
    pub(crate) setup_fields_cap: Option<usize>,
    /// Largest sum of the searched levels' direct verifier scans, when the row caps the
    /// scan total: the baseline's total less the kept levels' scans.
    pub(crate) scan_budget: Option<usize>,
    /// Largest footprint of a searched level below the root, of the terminal A and of any
    /// compression map, when the row caps the verifier's resident prefix
    /// (`SetupAccount::verifier_reused`).
    pub(crate) resident_cap: Option<usize>,
    /// Production's modulus profile, for the setup-sizing functions.
    pub(crate) sis_profile: SisModulusProfileId,
    /// Every level's shape pinned to the catalog's.
    pub(crate) pins: Option<CatalogPins>,
}

/// The catalog's shape of one non-terminal level: what a row on catalog shapes keeps.
#[derive(Clone, Copy, Debug)]
pub(crate) struct LevelPin {
    pub(crate) d_a: usize,
    pub(crate) subring: Option<usize>,
    pub(crate) positions: usize,
    pub(crate) d_b: usize,
    pub(crate) d_d: usize,
    pub(crate) slices: usize,
    pub(crate) log_basis_t: u32,
    pub(crate) log_basis_e: u32,
    pub(crate) compressed: bool,
}

/// The catalog's shapes, level by level, and its terminal geometry.
#[derive(Clone, Debug)]
pub(crate) struct CatalogPins {
    pub(crate) levels: Vec<LevelPin>,
    pub(crate) terminal_d_a: usize,
    pub(crate) terminal_positions: usize,
}

/// What a level costs and what it hands to the next one.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Level {
    pub(crate) geometry: Geometry,
    pub(crate) blocks: usize,
    pub(crate) family: Family,
    pub(crate) rank_rule: Option<RankRule>,
    pub(crate) response: ResponseDigits,
    pub(crate) log_basis_t: u32,
    pub(crate) digits_t: usize,
    pub(crate) log_basis_e: u32,
    pub(crate) digits_e: usize,
    pub(crate) compressed: bool,
    pub(crate) n_a: usize,
    pub(crate) n_b: usize,
    pub(crate) d_b: usize,
    /// B commitment slices: `n_b * slices * d_b` image coefficients.
    pub(crate) slices: usize,
    pub(crate) n_d: usize,
    pub(crate) d_d: usize,
    pub(crate) z_cells: usize,
    pub(crate) e_cells: usize,
    pub(crate) t_cells: usize,
    pub(crate) quotient_cells: usize,
    pub(crate) compression_cells: usize,
    pub(crate) rounds: usize,
    pub(crate) projections: usize,
    pub(crate) projection: Projection,
    /// Why one joint projection was not possible, when it was not.
    pub(crate) joint_limit: Option<ProjectionLimit>,
    pub(crate) log2_lift: f64,
    pub(crate) log2_a_collision: f64,
    pub(crate) log2_b_collision: f64,
    pub(crate) log2_d_collision: f64,
    pub(crate) payload_d_bytes: usize,
    pub(crate) payload_b_bytes: usize,
    pub(crate) projection_bytes: usize,
    pub(crate) norm_sum_bytes: usize,
    /// Range proof kept for a frozen root's inner-image digits.
    pub(crate) range_proof_bytes: usize,
    pub(crate) stage2_bytes: usize,
    pub(crate) evaluation_bytes: usize,
    pub(crate) eor_bytes: usize,
    pub(crate) nonce_bytes: usize,
    pub(crate) verifier_ms: f64,
    pub(crate) output: Witness,
}

impl Level {
    pub(crate) fn bytes(&self) -> usize {
        self.payload_d_bytes
            + self.payload_b_bytes
            + self.projection_bytes
            + self.norm_sum_bytes
            + self.range_proof_bytes
            + self.stage2_bytes
            + self.evaluation_bytes
            + self.eor_bytes
            + self.nonce_bytes
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Terminal {
    pub(crate) d_a: usize,
    pub(crate) n_a: usize,
    pub(crate) blocks: usize,
    pub(crate) positions: usize,
    pub(crate) draw: DrawChoice,
    pub(crate) family: Family,
    pub(crate) rank_rule: Option<RankRule>,
    pub(crate) log2_response_cap: f64,
    pub(crate) log2_a_collision: f64,
    pub(crate) rice_low_bits: u32,
    /// Bytes a searched Rice low-bit width would save over the production rule.
    pub(crate) best_rice_saving: usize,
    /// The bound on one response coefficient (modelled on the typical axis, deterministic
    /// on the provable axes) exceeds the verifier's `i16` decode.
    pub(crate) exceeds_i16: bool,
    /// That bound.
    pub(crate) coefficient_bound: f64,
    pub(crate) t_bytes: usize,
    pub(crate) e_bytes: usize,
    pub(crate) z_bytes: usize,
    pub(crate) framing_bytes: usize,
    pub(crate) eor_bytes: usize,
    pub(crate) nonce_bytes: usize,
}

impl Terminal {
    pub(crate) fn bytes(&self) -> usize {
        self.t_bytes
            + self.e_bytes
            + self.z_bytes
            + self.framing_bytes
            + self.eor_bytes
            + self.nonce_bytes
    }
}

pub(crate) fn ceil_log2(value: usize) -> u32 {
    value.max(1).next_power_of_two().trailing_zeros()
}

/// The largest ring dimension the production planner draws filtered challenges at.
const PLANNER_MAX_FILTER_RING: usize = 128;

pub(crate) fn digits_for(field_bits: u32, log_basis: u32) -> usize {
    field_bits.div_ceil(log_basis) as usize
}

/// Largest canonical top digit `D` of a centred field scalar: the top plane carries the
/// `field_bits - (digits - 1) * log_basis` remaining bits (notes 17 and 22 tabulate it).
pub(crate) fn field_top_digit(field_bits: u32, log_basis: u32) -> f64 {
    let digits = digits_for(field_bits, log_basis) as u32;
    f64::from(field_bits - (digits - 1) * log_basis - 1).exp2()
}

/// Bytes of one exact norm sum bounded by `cap`.
fn sum_bytes(cap: f64) -> usize {
    ((cap.max(1.0).log2() + 1.0) / 8.0).ceil() as usize
}

impl Model {
    /// The filter offered for `geometry`'s draw, and whether it keeps the production shell.
    fn offered_filter(&self, geometry: &Geometry) -> Option<(Family, bool)> {
        let ring = geometry.ring();
        // The production planner filters draws at ring dimension 128 and below.
        if self.axes.planner_offers && ring > PLANNER_MAX_FILTER_RING {
            return None;
        }
        let production = unfiltered_family(ring)?;
        let filter = filter_family(ring, self.axes.opnorm, geometry.subring.is_some())?;
        let same_shell =
            filter.kappa1 == production.kappa1 && filter.kappa2_sq == production.kappa2_sq;
        Some((filter, same_shell))
    }

    /// `filter` drawing `draws` challenges, and whether its pool's run-out is within the
    /// attempt's slack (the pool run-out limit).
    fn with_pool(&self, filter: Family, ring: usize, draws: usize) -> Option<(Family, bool)> {
        let slack = self.attempt_slack(MAX_GRINDS);
        let draw = PoolFamily::of(ring)?.draw(draws, PoolSizing::Code, slack);
        Some((
            Family {
                draw: Some(draw),
                ..filter
            },
            draw.run_out <= slack,
        ))
    }

    /// The shell `geometry`'s draw of `draws` challenges prices its caps and response
    /// with, and the same-shell filter the rank rule may take, with its pool admission.
    fn shell(&self, geometry: &Geometry, draws: usize) -> Option<(Family, Option<(Family, bool)>)> {
        let ring = geometry.ring();
        let offered = self.offered_filter(geometry);
        match geometry.draw {
            DrawChoice::Unfiltered => Some((unfiltered_family(ring)?, None)),
            DrawChoice::RankRule => {
                let filter = offered
                    .filter(|&(_, same_shell)| same_shell)
                    .and_then(|(filter, _)| self.with_pool(filter, ring, draws));
                Some((unfiltered_family(ring)?, filter))
            }
            DrawChoice::FilterShell => {
                let (filter, same_shell) = offered?;
                let (filter, admitted) = self.with_pool(filter, ring, draws)?;
                (!same_shell && admitted).then_some((filter, None))
            }
        }
    }

    /// The family `geometry`'s caps, cells and coefficient tail are priced with: the
    /// shell, or an admitted same-shell filter, whose `kappa`s are the shell's and whose
    /// acceptance and run-out only loosen the tail.
    fn priced_family(&self, geometry: &Geometry, draws: usize) -> Option<Family> {
        let (shell, filter) = self.shell(geometry, draws)?;
        Some(match filter {
            Some((filter, true)) => filter,
            _ => shell,
        })
    }

    /// Whether the filter's own shell passes the run-out limit for `geometry`'s draw of `draws`
    /// challenges; `None` where no such shell is offered.
    pub(crate) fn filter_shell_admitted(&self, geometry: &Geometry, draws: usize) -> Option<bool> {
        let (filter, same_shell) = self.offered_filter(geometry)?;
        if same_shell {
            return None;
        }
        Some(self.with_pool(filter, geometry.ring(), draws)?.1)
    }

    /// Whether the search also prices `geometry`'s draw unfiltered: a filter on the
    /// production shell is offered and the coefficient bound is a tail bound, the one price
    /// an admitted filter changes beyond A's rank. `RankRule` charges that filter's looser
    /// tail whether or not it fires; the deterministic bound reads only the shell's
    /// `kappa`s, so there the two draws price alike.
    pub(crate) fn unfiltered_priced_apart(&self, geometry: &Geometry) -> bool {
        matches!(self.axes.coefficients, CoefficientBound::Tail { .. })
            && self
                .offered_filter(geometry)
                .is_some_and(|(_, same_shell)| same_shell)
    }

    /// Whether the search may choose `geometry`'s draw from the filter's own shell.
    pub(crate) fn filter_shell_offered(&self, geometry: &Geometry) -> bool {
        self.offered_filter(geometry)
            .is_some_and(|(_, same_shell)| !same_shell)
    }

    /// The draw's family and A rank, with `rank` the least A rank at a `log2` squared
    /// collision. Gamma enters the model only through A's collision `64 Gamma^2 cap`, and
    /// a same-shell filter changes no cap or source energy, so the draw filters exactly
    /// when that lowers A's rank (`RankRule::fired`). Under a tail coefficient bound the
    /// admitted filter's tail is priced either way (`priced_family`), and the unfiltered
    /// draw on the shell's tail is `DrawChoice::Unfiltered`.
    fn rank_rule(
        &self,
        geometry: &Geometry,
        draws: usize,
        cap: f64,
        rank: impl Fn(f64) -> Option<usize>,
    ) -> Option<RankedDraw> {
        let (shell, filter) = self.shell(geometry, draws)?;
        let collision = |family: &Family| (64.0 * family.gamma * family.gamma * cap).log2();
        let unfiltered_log2 = collision(&shell);
        let unfiltered_n_a = rank(unfiltered_log2);
        let Some((filter, admitted)) = filter else {
            return Some(RankedDraw {
                family: shell,
                n_a: unfiltered_n_a?,
                log2_a_collision: unfiltered_log2,
                rule: None,
            });
        };
        let filtered_log2 = collision(&filter);
        let rule = RankRule {
            filtered_n_a: rank(filtered_log2),
            unfiltered_n_a,
            admitted,
        };
        Some(if rule.fired() {
            RankedDraw {
                family: filter,
                n_a: rule.filtered_n_a?,
                log2_a_collision: filtered_log2,
                rule: Some(rule),
            }
        } else {
            RankedDraw {
                family: shell,
                n_a: unfiltered_n_a?,
                log2_a_collision: unfiltered_log2,
                rule: Some(rule),
            }
        })
    }

    /// `log2` collision norm squared at which an instance is priced: its power-of-two
    /// bucket, inside the Euclidean table (`ceil_supported_l2_collision_sq`).
    pub(crate) fn priced(&self, log2_collision_sq: f64) -> Option<f64> {
        let bucket = log2_collision_sq.ceil();
        (bucket <= MAX_LOG2_COLLISION_SQ).then_some(bucket)
    }

    /// `(rank, ring dimension, image coefficients)` of the smallest outer or opening
    /// matrix that admits a collision norm on each ring dimension up to the level's A ring
    /// `d_a`, at the `pinned` one when given; smallest image first, ties to the smaller
    /// ring. The level takes the B and D pair of least total image that meets its setup
    /// caps. At equal scalar rank the image is the same on every ring while the setup
    /// footprint halves with each doubling of the ring, so a capped level may need a larger
    /// ring than the one of least image; a larger ring is not always admissible (production
    /// requires the opening width to decompose into D-native subcolumns), so every ring
    /// stays an option.
    fn outer_matrices(
        &self,
        log2_collision_sq: f64,
        compressed: bool,
        pinned: Option<usize>,
        d_a: usize,
    ) -> Vec<(usize, usize, usize)> {
        let Some(priced) = self.priced(log2_collision_sq) else {
            return Vec::new();
        };
        let dimensions: Vec<usize> = match pinned {
            Some(dimension) => vec![dimension],
            None => self
                .axes
                .outer_ring_32
                .then_some(32)
                .into_iter()
                .chain(
                    OUTER_RING_DIMENSIONS
                        .into_iter()
                        .filter(|&dimension| dimension <= d_a),
                )
                .collect(),
        };
        let mut options: Vec<(usize, usize, usize)> = dimensions
            .iter()
            // A compressed source ring element is rebuilt from whole first-map digit
            // blocks (`compression_source_ring_dimension_supported`): Fp64's ladder starts
            // at 64.
            .filter(|&&dimension| {
                !compressed || dimension.is_multiple_of(self.field.compression_dims[0])
            })
            .filter_map(|&dimension| {
                let rank = self.sis.min_rank(dimension, priced)?;
                Some((rank, dimension, rank * dimension))
            })
            .collect();
        options.sort_by_key(|&(_, _, image)| image);
        // Without setup or verifier caps every pair passes and ties go to the smaller ring,
        // so a larger ring of an image already offered can never be chosen.
        if self.setup_fields_cap.is_none()
            && self.setup_cap.is_none()
            && self.scan_budget.is_none()
            && self.resident_cap.is_none()
        {
            options.dedup_by_key(|&mut (_, _, image)| image);
        }
        options
    }

    /// Whether the fold accumulator `|cell| * blocks * kappa_1` of `source` fits i32, or
    /// the axis falls back to i64 accumulators.
    fn accumulator_fits(&self, source: &Witness, blocks: usize, family: &Family) -> bool {
        self.axes.storage == Storage::Fallback
            || source.cell_bound * blocks as f64 * family.kappa1 <= f64::from(i32::MAX)
    }

    /// `(slices, active setup)` of each B slice count in production's domain
    /// (`CommitmentSliceCount::ALL` under `validate_for_commitment`) whose B image the
    /// compression chain admits, fewest slices first.
    pub(crate) fn slice_options(&self, index: usize, shape: &LevelShape) -> Vec<(usize, usize)> {
        let payload_mode = if shape.compressed {
            CommitmentPayloadMode::Compressed
        } else {
            CommitmentPayloadMode::Raw
        };
        CommitmentSliceCount::ALL
            .into_iter()
            .filter(|count| {
                count
                    .validate_for_commitment(index, payload_mode, shape.blocks)
                    .is_ok()
            })
            .map(CommitmentSliceCount::get)
            .filter(|&slices| {
                !shape.compressed
                    || self
                        .field
                        .compressed_image(shape.n_b * slices * shape.d_b)
                        .is_some()
            })
            .filter_map(|slices| {
                let active = LevelShape { slices, ..*shape }
                    .active(self.field.claim_ext_degree)
                    .ok()?;
                Some((slices, active))
            })
            .collect()
    }

    /// B slices of a searched level: one, except at a root whose setup is capped, which
    /// takes the fewest `slice_options` that bring the root's active setup under the cap;
    /// more slices only add image coefficients. `None` when no slice count fits.
    fn root_slices(&self, index: usize, shape: &LevelShape) -> Option<usize> {
        let Some(cap) = self.setup_cap.filter(|_| index == 0) else {
            return Some(1);
        };
        self.slice_options(index, shape)
            .into_iter()
            .find(|&(_, active)| padded_setup_prefix_len(active) <= cap)
            .map(|(slices, _)| slices)
    }

    /// B slices of a level on catalog shapes: the catalog's, or where a grown B rank makes
    /// that image too large for the compression chain, the most slices below it that fit.
    fn pinned_slices(
        &self,
        catalog: usize,
        n_b: usize,
        d_b: usize,
        compressed: bool,
    ) -> Option<usize> {
        std::iter::successors(Some(catalog), |&slices| (slices > 1).then_some(slices / 2)).find(
            |&slices| !compressed || self.field.compressed_image(n_b * slices * d_b).is_some(),
        )
    }

    /// Live blocks of a fold of `source` under `geometry`.
    pub(crate) fn blocks(source: &Witness, geometry: &Geometry) -> usize {
        source.cells.div_ceil(geometry.positions * geometry.d_a)
    }

    /// Ways to store the response of one fold, pruned to the ones no other dominates in
    /// (cells, next-source energy, lift budget, enforced `|z|^2` cap).
    pub(crate) fn response_options(
        &self,
        source: &Witness,
        geometry: &Geometry,
    ) -> Vec<ResponseDigits> {
        let options = self.response_candidates(source, geometry);
        // Exact: a level priced with the dominating option costs no more in any term.
        let dominates = |other: &ResponseDigits, option: &ResponseDigits| {
            other.route == option.route
                && other.planes <= option.planes
                && (other.planes as u32 - 1) * other.log_basis
                    <= (option.planes as u32 - 1) * option.log_basis
                && other.energy <= option.energy
                && other.response_cap <= option.response_cap
                && other.lift_split <= option.lift_split
                && other.lift_fixed <= option.lift_fixed
                && other.lift_split_worst <= option.lift_split_worst
                && other.cell_bound <= option.cell_bound
        };
        (0..options.len())
            .filter(|&index| {
                !(0..options.len()).any(|other| {
                    other != index
                        && dominates(&options[other], &options[index])
                        && (other < index || !dominates(&options[index], &options[other]))
                })
            })
            .map(|index| options[index])
            .collect()
    }

    /// Every way to store the response of one fold that fits the storage cap.
    pub(crate) fn response_candidates(
        &self,
        source: &Witness,
        geometry: &Geometry,
    ) -> Vec<ResponseDigits> {
        let blocks = Self::blocks(source, geometry);
        let Some(family) = self.priced_family(geometry, blocks) else {
            return Vec::new();
        };
        let caps = self.axes.caps;
        if !self.accumulator_fits(source, blocks, &family) {
            return Vec::new();
        }
        let cells = geometry.positions * source.commit_digits * geometry.d_a;
        let n = cells as f64;
        let expected = family.kappa2_sq * source.energy;
        let cap = caps.response_margin() * expected;
        let honest_cell = TYPICAL_CELL_SIGMAS * (expected / n).sqrt() + 1.0;
        let cell_bound = if caps.is_typical() {
            honest_cell
        } else {
            self.coefficient_tail(&family, blocks, source.cell_bound, cells)
                .bound(cap)
        };
        // The accepted response bound fits the i32 response carrier.
        if !caps.is_typical() && cell_bound > f64::from(i32::MAX) {
            return Vec::new();
        }
        let storage_bound = f64::from(self.axes.cells.response_bits - 1).exp2();
        // Whether a plane whose cells are at most `proved`, and honestly at most `honest`,
        // may be stored.
        let fits = |proved: f64, honest: f64| match self.axes.storage {
            Storage::Proved => proved <= storage_bound,
            Storage::Fallback => honest <= storage_bound && proved <= f64::from(i32::MAX),
        };
        let mut options = Vec::new();
        let allowed = |route: ZRoute| self.axes.z_route.is_none_or(|forced| forced == route);
        // The production planner's every-level response digits, as `(planes, log_basis)`.
        let offered = |planes: usize, log_basis: u32| {
            !self.axes.planner_offers
                || matches!((planes, log_basis), (2, 4 | 5 | 6) | (4, 2 | 5 | 6))
        };
        if allowed(ZRoute::Direct) && fits(cell_bound, honest_cell) {
            options.push(ResponseDigits {
                log_basis: 0,
                planes: 1,
                route: ZRoute::Direct,
                cells,
                energy: if caps.is_typical() { expected } else { cap },
                lift_split: if caps.is_typical() { cap } else { 0.0 },
                lift_fixed: if caps.is_typical() { 0.0 } else { cap },
                lift_split_worst: if caps.is_typical() { cap } else { 0.0 },
                response_cap: cap,
                cell_bound,
            });
        }
        let max_log_basis = self.axes.cells.response_bits.min(24);
        // Plane indicators need a power-of-two plane count.
        for planes in [2usize, 4] {
            let mut group: Vec<ResponseDigits> = Vec::new();
            for log_basis in 2..=max_log_basis {
                if !offered(planes, log_basis) {
                    continue;
                }
                let basis = f64::from(log_basis).exp2();
                let top_scale = basis.powi(planes as i32 - 1);
                let top_bound = cell_bound / top_scale + 1.0;
                if !fits(top_bound, honest_cell / top_scale + 1.0) {
                    continue;
                }
                // More planes than the response needs only add cells.
                if cell_bound * basis < top_scale {
                    break;
                }
                let lower_planes = (planes - 1) as f64;
                let lower = caps.digits(log_basis, n);
                let lower_worst = caps.without_shift().digits(log_basis, n);
                // `z = b^(planes-1) * top + low` with `|low_i| <= H`.
                let low_norm =
                    n.sqrt() * caps.low_part_scale(log_basis) * (basis / 2.0) * (top_scale - 1.0)
                        / (basis - 1.0);
                // Top-plane norm and the triangle cap on `|z|^2`.
                let (top, triangle) = if caps.is_typical() {
                    let top = expected / (top_scale * top_scale) + n / 12.0;
                    let mut norm = top_scale * (TYPICAL_MARGIN * top).sqrt();
                    let mut scale = 1.0;
                    for _ in 1..planes {
                        norm += scale * lower.cap.sqrt();
                        scale *= basis;
                    }
                    (top, norm * norm)
                } else {
                    // Minkowski: `|top| <= (sqrt(S) + |low|) / b^(planes-1)`, and the
                    // triangle bound `Z_2 <= sqrt(S) + 2 |low|`, both attained.
                    let carried = (cap.sqrt() + low_norm) / top_scale;
                    let triangle = cap.sqrt() + 2.0 * low_norm;
                    if let Caps::Shifted { .. } = caps {
                        // The greedy shift with recentring meets the top-plane bound.
                        (carried * carried + n / 4.0, triangle * triangle)
                    } else {
                        (carried * carried, triangle * triangle)
                    }
                };
                let typical_top = if caps.is_typical() {
                    TYPICAL_MARGIN * top
                } else {
                    0.0
                };
                if allowed(ZRoute::Triangle) {
                    group.push(ResponseDigits {
                        log_basis,
                        planes,
                        route: ZRoute::Triangle,
                        cells: cells * planes,
                        energy: lower_planes * lower.energy + top,
                        lift_split: lower_planes * lower.cap + typical_top,
                        lift_fixed: if caps.is_typical() { 0.0 } else { top },
                        lift_split_worst: lower_planes * lower_worst.cap + typical_top,
                        response_cap: triangle,
                        cell_bound: (basis / 2.0).max(top_bound),
                    });
                }
            }
            options.extend(group);
        }
        options
    }

    /// Proof bytes the scalar shift adds to one level: the response shift (none
    /// for one plane; on the triangle route the greedy shift, its top plane recentred by
    /// up to `sqrt(S/N)/M` multiples of `M`), one shift per shifted `ê` and `t̂` segment
    /// (level 0's `ê` only with `level0_e_shift`; the root inner-image shift lives in the root
    /// commitment), one flip bit per compression segment, and the linear sums `<z_k, 1>`
    /// that undo the response shift: one per plane on the triangle route.
    #[expect(clippy::too_many_arguments, reason = "the segments of one level")]
    fn shift_bytes(
        &self,
        index: usize,
        source: &Witness,
        family: &Family,
        response: &ResponseDigits,
        field_segments: [(usize, u32); 2],
        compression_cells: usize,
        lift: f64,
    ) -> usize {
        let planes = response.planes;
        let low_bits = (planes as u32 - 1) * response.log_basis;
        let response_shift_bits = match response.route {
            ZRoute::Direct => 0,
            ZRoute::Triangle => {
                let s = self.axes.caps.response_margin() * family.kappa2_sq * source.energy;
                let plane = (response.cells / planes) as f64;
                let s_top = (s / plane).sqrt() / f64::from(low_bits).exp2();
                low_bits + (2.0 * s_top.ceil() + 1.0).log2().ceil() as u32
            }
        };
        let fields = self.axes.caps.shifts_fields();
        let field_shift_bits: u32 = field_segments
            .iter()
            .enumerate()
            .filter(|&(segment, &(cells, _))| {
                fields && cells > 0 && !(index == 0 && (segment == 1 || !self.axes.level0_e_shift))
            })
            .map(|(_, &(_, log_basis))| {
                let digits = digits_for(self.field.bits, log_basis) as u32;
                ((digits - 1) * log_basis + 1).div_ceil(8) * 8
            })
            .sum();
        let linear_sums = match response.route {
            ZRoute::Direct => 0,
            ZRoute::Triangle => planes,
        };
        response_shift_bits.div_ceil(8) as usize
            + (field_shift_bits / 8) as usize
            + usize::from(fields && compression_cells > 0)
            + linear_sums * sum_bytes(lift)
    }

    /// Price one fold level. `None` when a rank, the compression chain or the projection
    /// selector admits no instance.
    #[expect(clippy::too_many_lines, reason = "one level, top to bottom")]
    pub(crate) fn level(
        &self,
        cache: &mut ProjectionCache,
        index: usize,
        source: &Witness,
        choice: &Choice,
    ) -> Option<Level> {
        let Choice {
            geometry,
            response,
            log_basis_t,
            log_basis_e,
            compressed,
        } = choice;
        let (log_basis_t, log_basis_e, compressed) = (*log_basis_t, *log_basis_e, *compressed);
        let field = &self.field;
        let caps = self.axes.caps;
        let blocks = Self::blocks(source, geometry);
        let frozen = self.frozen_root.filter(|_| index == 0);
        let RankedDraw {
            family,
            n_a,
            log2_a_collision,
            rule: rank_rule,
        } = self.rank_rule(geometry, blocks, response.response_cap, |log2| {
            let priced = self.priced(log2)?;
            match frozen {
                Some(frozen) => {
                    (self.sis.threshold(frozen.n_a * geometry.d_a) >= priced).then_some(frozen.n_a)
                }
                None => self.sis.min_rank(geometry.d_a, priced),
            }
        })?;

        // Level 0's `ê` keeps its worst-case envelope unless `level0_e_shift` shifts it.
        let e_caps = if index == 0 && !self.axes.level0_e_shift {
            caps.without_shift()
        } else {
            caps
        };
        // The root inner-image digits are fixed at commitment time: their shift is part of
        // the root commitment, or absent when the root commitment carries none.
        let root_unshifted = index == 0 && self.axes.root.unshifted();
        let t_caps = if root_unshifted {
            caps.without_shift()
        } else {
            caps
        };
        // A shifted segment stores a carry plane where the production planner does.
        let digits_t = t_caps.field_stored_digits(field.bits, log_basis_t);
        let digits_e = e_caps.field_stored_digits(field.bits, log_basis_e);
        let partial_width = geometry
            .subring
            .map_or(geometry.d_a, |subring| field.claim_ext_degree * subring);
        let e_cells = blocks * digits_e * partial_width;
        let t_cells = blocks * n_a * digits_t * geometry.d_a;
        let e_norm = e_caps.field_digits(field.bits, log_basis_e, e_cells as f64);
        let mut t_norm = t_caps.field_digits(field.bits, log_basis_t, t_cells as f64);
        if index == 0 && self.axes.root == RootPin::InnerBasisSetupRandom && !caps.is_typical() {
            let basis = f64::from(log_basis_t).exp2();
            let cap = SETUP_RANDOM_ROOT_T * t_cells as f64 * basis * basis / 12.0;
            t_norm = SegmentNorm { energy: cap, cap };
        }
        let (e_cap, t_cap) = (e_norm.cap, t_norm.cap);

        let pin = match &self.pins {
            Some(pins) => Some(*pins.levels.get(index)?),
            None => None,
        };
        let log2_b_collision = (4.0 * t_cap).log2();
        let b_options = match frozen {
            Some(frozen) => vec![(frozen.n_b, frozen.d_b, frozen.n_b * frozen.d_b)],
            None => self.outer_matrices(
                log2_b_collision,
                compressed,
                pin.map(|pin| pin.d_b),
                geometry.d_a,
            ),
        };
        let log2_d_collision = (4.0 * e_cap).log2();
        let d_options = self.outer_matrices(
            log2_d_collision,
            compressed,
            pin.map(|pin| pin.d_d),
            geometry.d_a,
        );
        // The B and D pair of least total image that meets the setup caps; under a scan
        // budget, of least direct scan among those, since at equal image a level's bytes and
        // next witness are the same. Across images the least image is kept even when a
        // larger one would scan less, so a scan-capped row searches a subset of its space.
        struct Outer {
            /// Total image, then direct scan under a scan budget.
            rank: (usize, usize),
            shape: LevelShape,
            d_image: usize,
            payload_b_bytes: usize,
            payload_d_bytes: usize,
        }
        let scan_ranked = self.scan_budget.is_some();
        let mut outer: Option<Outer> = None;
        for &(n_b, d_b, _) in &b_options {
            for &(n_d, d_d, d_image) in &d_options {
                // B's image is at least `n_b * d_b` (one slice), and only a smaller total, or
                // under a scan budget an equal one, replaces the best pair.
                if outer.as_ref().is_some_and(|best| {
                    let bound = n_b * d_b + d_image;
                    bound > best.rank.0 || (bound == best.rank.0 && !scan_ranked)
                }) {
                    continue;
                }
                let shape = LevelShape {
                    d_a: geometry.d_a,
                    d_b,
                    d_d,
                    n_a,
                    n_b,
                    n_d,
                    positions: geometry.positions,
                    commit_digits: source.commit_digits,
                    blocks,
                    slices: 1,
                    digits_t,
                    digits_e,
                    subring: geometry.subring,
                    compressed,
                };
                let slices = match (frozen, pin) {
                    (Some(frozen), _) => Some(frozen.slices),
                    (None, Some(pin)) => self.pinned_slices(pin.slices, n_b, d_b, compressed),
                    (None, None) => self.root_slices(index, &shape),
                };
                let Some(slices) = slices else {
                    continue;
                };
                let b_image = n_b * slices * d_b;
                let (Some(payload_b_bytes), Some(payload_d_bytes)) = (
                    field.payload_bytes(b_image, compressed),
                    field.payload_bytes(d_image, compressed),
                ) else {
                    continue;
                };
                if self.setup_fields_cap.is_some() || self.resident_cap.is_some() {
                    let chains = if compressed {
                        match (
                            field.compressed_image(b_image),
                            field.compressed_image(d_image),
                        ) {
                            (Some(b), Some(d)) => [b.setup_fields, d.setup_fields],
                            _ => continue,
                        }
                    } else {
                        [0, 0]
                    };
                    let Ok(footprint) = LevelShape { slices, ..shape }
                        .footprint_with(field.claim_ext_degree, chains)
                    else {
                        continue;
                    };
                    // The root's scan streams, so only its compression maps are resident.
                    let resident = if index == 0 {
                        chains[0].max(chains[1])
                    } else {
                        footprint
                    };
                    if self.setup_fields_cap.is_some_and(|cap| footprint > cap)
                        || self.resident_cap.is_some_and(|cap| resident > cap)
                    {
                        continue;
                    }
                }
                let scan = if scan_ranked {
                    let Ok(scan) = LevelShape { slices, ..shape }.active(field.claim_ext_degree)
                    else {
                        continue;
                    };
                    scan
                } else {
                    0
                };
                let rank = (b_image + d_image, scan);
                if outer.as_ref().is_none_or(|best| rank < best.rank) {
                    outer = Some(Outer {
                        rank,
                        shape: LevelShape { slices, ..shape },
                        d_image,
                        payload_b_bytes,
                        payload_d_bytes,
                    });
                }
            }
        }
        let Outer {
            shape,
            d_image,
            payload_b_bytes,
            payload_d_bytes,
            ..
        } = outer?;
        let LevelShape {
            n_b,
            d_b,
            n_d,
            d_d,
            slices,
            ..
        } = shape;
        let b_image = n_b * slices * d_b;
        let shape = Shape {
            blocks,
            positions: geometry.positions,
            commit_digits: source.commit_digits,
            d_a: geometry.d_a,
            partial_width,
            quotient_lift: geometry.subring.is_some(),
            n_a,
            b_image,
            d_image,
            digits_t,
            digits_e,
            response_planes: response.planes,
            compressed,
        };
        let Cells {
            e: e_cells_checked,
            t: t_cells_checked,
            quotient: quotient_cells,
            compression: compression_cells,
            ..
        } = field.cells(&shape)?;
        debug_assert_eq!((e_cells, t_cells), (e_cells_checked, t_cells_checked));

        let z_cells = response.cells;
        let cells = z_cells + e_cells + t_cells + quotient_cells + compression_cells;
        let rounds = ceil_log2(cells) as usize;
        let projection = project(
            cache,
            [
                ProjectedSegment {
                    cells: z_cells,
                    lift_split: response.lift_split,
                    lift_fixed: response.lift_fixed,
                    lift_split_worst: response.lift_split_worst,
                    cell_bound: response.cell_bound,
                },
                ProjectedSegment {
                    cells: e_cells,
                    lift_split: e_cap,
                    lift_fixed: 0.0,
                    lift_split_worst: caps
                        .without_shift()
                        .field_digits(field.bits, log_basis_e, e_cells as f64)
                        .cap,
                    cell_bound: e_caps.field_cell_bound(field.bits, log_basis_e),
                },
                ProjectedSegment {
                    cells: t_cells,
                    lift_split: t_cap,
                    lift_fixed: 0.0,
                    lift_split_worst: caps
                        .without_shift()
                        .field_digits(field.bits, log_basis_t, t_cells as f64)
                        .cap,
                    cell_bound: t_caps.field_cell_bound(field.bits, log_basis_t),
                },
            ],
        )
        .ok()?;
        let lift = response.lift_split + response.lift_fixed + e_cap + t_cap;

        let mut norm_sum_bytes = (response.planes + 2) * projection.count.max(1) * sum_bytes(lift);
        if let Caps::Shifted { .. } = caps {
            norm_sum_bytes += self.shift_bytes(
                index,
                source,
                &family,
                response,
                [(e_cells, log_basis_e), (t_cells, log_basis_t)],
                compression_cells,
                lift,
            );
        }
        let (eor_bytes, eor_nonces) = if geometry.subring.is_none() {
            field.extension_opening_reduction(source.rounds)
        } else {
            (0, 0)
        };
        // Projection sites: the matrix draw, and the batching `lambda` of the image check
        // over `160` independent challenges per projection.
        let projection_nonces =
            field.pow_bytes(1) + field.pow_bytes(LAMBDA_LOSS * projection.count.max(1) as u64);
        let nonce_bytes = field.level_fixed_nonce_bytes(geometry.d_a, blocks, rounds, compressed)
            + projection_nonces
            + eor_nonces;
        let verifier_ms = projection.ms + FIELD_MUL_MS * (4 * rounds) as f64;

        let energy = caps.tensor_packing(field.claim_ext_degree)
            * (response.energy
                + e_norm.energy
                + t_norm.energy
                // Ring-switch quotient digits take no shift, so `E_s` counts their honest
                // worst case.
                + caps
                    .without_shift()
                    .field_digits(field.bits, log_basis_e, quotient_cells as f64)
                    .energy
                + compression_cells as f64 * caps.binary_cell_energy());
        let cell_bound = field.packed_cell()
            * response
                .cell_bound
                .max(t_caps.field_cell_bound(field.bits, log_basis_t))
                .max(e_caps.field_cell_bound(field.bits, log_basis_e));
        if self.axes.i16_cells_only && cell_bound > f64::from(i16::MAX) {
            return None;
        }
        Some(Level {
            geometry: *geometry,
            blocks,
            family,
            rank_rule,
            response: *response,
            log_basis_t,
            digits_t,
            log_basis_e,
            digits_e,
            compressed,
            n_a,
            n_b,
            d_b,
            slices,
            n_d,
            d_d,
            z_cells,
            e_cells,
            t_cells,
            quotient_cells,
            compression_cells,
            rounds,
            projections: projection.count,
            projection: projection.widest,
            joint_limit: projection.joint_limit,
            log2_lift: lift.log2(),
            log2_a_collision,
            log2_b_collision,
            log2_d_collision,
            payload_d_bytes,
            payload_b_bytes: if index == 0 { 0 } else { payload_b_bytes },
            projection_bytes: projection.bytes,
            norm_sum_bytes,
            range_proof_bytes: frozen.map_or(0, |frozen| frozen.range_proof_bytes),
            stage2_bytes: field.stage2_bytes(rounds),
            evaluation_bytes: field.challenge_bytes,
            eor_bytes,
            nonce_bytes,
            verifier_ms,
            output: Witness {
                cells,
                energy,
                cell_bound,
                commit_digits: 1,
                rounds,
            },
        })
    }

    /// Price the terminal fold of `source`: `t`, `e` and the response in the clear.
    /// The terminal response decode this row's axes allow.
    pub(crate) fn terminal_wire(&self) -> TerminalWire {
        if self.axes.terminal_escape {
            TerminalWire {
                limit: f64::from(i32::MAX),
            }
        } else {
            TerminalWire::I16
        }
    }

    pub(crate) fn terminal(
        &self,
        source: &Witness,
        d_a: usize,
        positions: usize,
        draw: DrawChoice,
        wire: TerminalWire,
    ) -> Option<Terminal> {
        let field = &self.field;
        let geometry = Geometry {
            d_a,
            subring: None,
            positions,
            draw,
        };
        let blocks = Self::blocks(source, &geometry);
        let priced = self.priced_family(&geometry, blocks)?;
        if !self.accumulator_fits(source, blocks, &priced) {
            return None;
        }
        let expected = priced.kappa2_sq * source.energy;
        let cap = self.axes.caps.response_margin() * expected;
        let RankedDraw {
            family,
            n_a,
            log2_a_collision,
            rule: rank_rule,
        } = self.rank_rule(&geometry, blocks, cap, |log2| {
            self.sis.min_rank(d_a, self.priced(log2)?)
        })?;
        if let Some(cap) = self
            .setup_fields_cap
            .into_iter()
            .chain(self.resident_cap)
            .min()
        {
            let matrix = TerminalShape {
                d_a,
                n_a,
                width: positions * source.commit_digits,
            };
            if matrix.footprint().ok()? > cap {
                return None;
            }
        }
        let coordinates = positions * d_a;
        let response = terminal_response_bytes(coordinates, cap.ceil() as u128)?;
        let (t_bytes, e_bytes) = field.terminal_clear_bytes(blocks, n_a, d_a)?;
        let (eor_bytes, eor_nonces) = field.extension_opening_reduction(source.rounds);
        // Largest response coefficient the verifier must decode: modelled on the typical
        // axis, deterministic (the L2 cap or the triangle bound over blocks) otherwise.
        let coefficient_bound = if self.axes.caps.is_typical() {
            TYPICAL_CELL_SIGMAS * (expected / coordinates as f64).sqrt()
        } else {
            self.coefficient_tail(&priced, blocks, source.cell_bound, coordinates)
                .bound(cap)
        };
        if coefficient_bound > wire.limit {
            return None;
        }
        // The scheduled budget is a second, heuristic admission event; a provable terminal
        // sizes the payload from the L2 cap alone.
        let ruled_z_bytes = if self.axes.caps.is_typical() {
            response.bytes
        } else {
            response.planner_bytes
        };
        let (rice_low_bits, z_bytes) = if self.axes.rice_searched {
            (response.best_low_bits, response.best_bytes)
        } else {
            (response.low_bits, ruled_z_bytes)
        };
        Some(Terminal {
            d_a,
            n_a,
            blocks,
            positions,
            draw,
            family,
            rank_rule,
            log2_response_cap: cap.log2(),
            log2_a_collision,
            rice_low_bits,
            best_rice_saving: z_bytes.saturating_sub(response.best_bytes),
            exceeds_i16: coefficient_bound > f64::from(i16::MAX),
            coefficient_bound,
            t_bytes,
            e_bytes,
            z_bytes,
            framing_bytes: TERMINAL_FRAMING_BYTES,
            eor_bytes,
            nonce_bytes: terminal_fixed_nonce_bytes(blocks) + eor_nonces,
        })
    }

    /// Sources of every fold of `levels` from `root`, replayed with this model on the same
    /// geometry, response digits and digit bases; the last entry feeds the terminal.
    pub(crate) fn replay(
        &self,
        cache: &mut ProjectionCache,
        root: &Witness,
        levels: &[Level],
    ) -> Option<Vec<Witness>> {
        let mut sources = vec![*root];
        let first = self.prefix.map_or(0, |prefix| prefix.levels);
        for (index, level) in (first..).zip(levels) {
            let source = sources.last()?;
            let response = self
                .response_candidates(source, &level.geometry)
                .into_iter()
                .find(|option| {
                    option.route == level.response.route
                        && option.planes == level.response.planes
                        && option.log_basis == level.response.log_basis
                })?;
            let choice = Choice {
                geometry: level.geometry,
                response,
                log_basis_t: level.log_basis_t,
                log_basis_e: level.log_basis_e,
                compressed: level.compressed,
            };
            let output = self.level(cache, index, source, &choice)?.output;
            sources.push(output);
        }
        Some(sources)
    }
}

/// Ring dimensions of the outer and opening commitments the search places, besides ring
/// 32 on `Axes::outer_ring_32`: production's outer and opening dispatch arms at Fp128 and
/// Fp64 (`akita_params::dispatch` policy), each at most the level's A ring
/// (`CommitmentRingDims::validate_role_projection`).
pub(crate) const OUTER_RING_DIMENSIONS: [usize; 3] = [64, 128, 256];
