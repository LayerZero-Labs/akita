//! Shared-setup accounting of a schedule, by the production sizing functions.
//!
//! A catalog schedule is a `FoldSchedule`, and `catalog` calls the two functions the
//! catalog TSV reports: `setup_matrix_capacity_for_schedule` and
//! `first_direct_setup_capacity_for_schedule`. A searched schedule is not: its levels carry
//! projected-L2 parameters `FoldParams` cannot express. `searched` rebuilds each level's
//! matrix shapes with the production width laws (`CommitmentSliceGeometry`,
//! `opening_d_segment_width`, `CompressionChainPlan`) and reads its setup with the
//! functions those two use on a direct schedule: the first direct edge is the root, and its
//! capacity is the root's active projection (`SetupProjectionGeometry::from_groups`),
//! padded to a power of two.
//!
//! A direct schedule's verifier scans every level's active setup once per proof
//! (`verifier_active_setup_field_len`) and reads the terminal A and the compression maps as
//! stored data. `catalog` checks the rebuilt verifier prefixes against
//! `verifier_setup_matrix_capacity_for_schedule` and
//! `verifier_setup_reused_prefix_capacity_for_schedule`.

use akita_params::layout::setup_projection::SetupProjectionGroupGeometry;
use akita_params::sis::SisModulusProfileId;
use akita_params::{
    commitment_execution_setup_field_elements, opening_d_segment_width, padded_setup_prefix_len,
    setup_matrix_capacity_for_schedule, verifier_setup_matrix_capacity_for_schedule,
    verifier_setup_reused_prefix_capacity_for_schedule, CommitmentRingDims,
    CommitmentSetupMatrixShape, CommitmentSliceCount, CommitmentSliceGeometry,
    CompressionChainPlan, FoldSchedule, OpeningMethod, ScheduleLookupKey, SetupMode,
    SetupProjectionGeometry,
};
use akita_schedules::planner_support::first_direct_setup_capacity_for_schedule;

use crate::baseline::{Baseline, BaselineLevel};
use crate::json::object;
use crate::model::{beyond_cap_maps, beyond_cap_setup, Level, Model};
use crate::search::Plan;
use crate::StudyError;

/// Smallest B or D ring dimension production dispatches.
const MIN_DISPATCHED_RING: usize = 64;

/// Setup footprint of one schedule, in base-field elements.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct SetupAccount {
    /// Padded active setup of the first direct edge, the selection policy's first key.
    pub(crate) first_direct_capacity: usize,
    /// Largest matrix or compression-map footprint of any level: the shared setup vector.
    pub(crate) setup_fields: usize,
    /// The root's A, B and D footprints.
    pub(crate) root: [usize; 3],
    /// Each level's direct verifier scan, root first.
    pub(crate) scans: Vec<usize>,
    /// Each level's setup footprint (its matrices and compression maps), root first, then
    /// the terminal A's: `setup_fields` is their maximum.
    pub(crate) footprints: Vec<usize>,
    /// The terminal A and the largest compression map: setup a verifier reads as stored data.
    pub(crate) stored: usize,
}

impl SetupAccount {
    /// The prefix a schedule-scoped verifier setup holds.
    pub(crate) fn verifier_matrix(&self) -> usize {
        self.scans.iter().copied().fold(self.stored, usize::max)
    }

    /// The prefix a verifier reads more than once: everything but the root's scan, which
    /// can stream.
    pub(crate) fn verifier_reused(&self) -> usize {
        self.scans
            .iter()
            .skip(1)
            .copied()
            .fold(self.stored, usize::max)
    }

    pub(crate) fn json(&self) -> String {
        object(&[
            (
                "first_direct_setup_capacity",
                self.first_direct_capacity.to_string(),
            ),
            ("setup_fields", self.setup_fields.to_string()),
            ("verifier_matrix", self.verifier_matrix().to_string()),
            ("verifier_reused", self.verifier_reused().to_string()),
            (
                "verifier_scan_total",
                self.scans.iter().sum::<usize>().to_string(),
            ),
            (
                "verifier_scans",
                format!(
                    "[{}]",
                    self.scans
                        .iter()
                        .map(usize::to_string)
                        .collect::<Vec<_>>()
                        .join(", ")
                ),
            ),
            (
                "level_footprints",
                format!(
                    "[{}]",
                    self.footprints
                        .iter()
                        .map(usize::to_string)
                        .collect::<Vec<_>>()
                        .join(", ")
                ),
            ),
            (
                "root_footprints",
                object(&[
                    ("A", self.root[0].to_string()),
                    ("B", self.root[1].to_string()),
                    ("D", self.root[2].to_string()),
                ]),
            ),
        ])
    }

    pub(crate) fn label(&self) -> String {
        format!(
            "first-direct 2^{:.0}, setup {} (2^{:.2}), verifier {} reused {} scans {}, root \
             A/B/D 2^{:.2}/2^{:.2}/2^{:.2}",
            (self.first_direct_capacity as f64).log2(),
            self.setup_fields,
            (self.setup_fields as f64).log2(),
            self.verifier_matrix(),
            self.verifier_reused(),
            self.scans.iter().sum::<usize>(),
            (self.root[0] as f64).log2(),
            (self.root[1] as f64).log2(),
            (self.root[2] as f64).log2(),
        )
    }
}

/// Matrix shapes of one non-terminal level of a single-group, single-claim schedule.
#[derive(Clone, Copy, Debug)]
pub(crate) struct LevelShape {
    pub(crate) d_a: usize,
    pub(crate) d_b: usize,
    pub(crate) d_d: usize,
    pub(crate) n_a: usize,
    pub(crate) n_b: usize,
    pub(crate) n_d: usize,
    pub(crate) positions: usize,
    pub(crate) commit_digits: usize,
    pub(crate) blocks: usize,
    pub(crate) slices: usize,
    pub(crate) digits_t: usize,
    pub(crate) digits_e: usize,
    /// Challenge subring of coefficient packing, `None` for the evaluation-trace method.
    pub(crate) subring: Option<usize>,
    pub(crate) compressed: bool,
}

impl LevelShape {
    /// The matrix shapes of a searched `level` whose source has `commit_digits` digits.
    pub(crate) fn of(level: &Level, commit_digits: usize) -> Self {
        Self {
            d_a: level.geometry.d_a,
            d_b: level.d_b,
            d_d: level.d_d,
            n_a: level.n_a,
            n_b: level.n_b,
            n_d: level.n_d,
            positions: level.geometry.positions,
            commit_digits,
            blocks: level.blocks,
            slices: level.slices,
            digits_t: level.digits_t,
            digits_e: level.digits_e,
            subring: level.geometry.subring,
            compressed: level.compressed,
        }
    }

    fn a(&self) -> CommitmentSetupMatrixShape {
        CommitmentSetupMatrixShape {
            rows: self.n_a,
            columns: self.positions * self.commit_digits,
            ring_dimension: self.d_a,
        }
    }

    fn slice_count(&self) -> Result<CommitmentSliceCount, StudyError> {
        Ok(CommitmentSliceCount::try_new(self.slices)?)
    }

    /// B's physical input width in ring elements.
    pub(crate) fn b_width(&self) -> Result<usize, StudyError> {
        Ok(CommitmentSliceGeometry::try_new(
            self.slice_count()?,
            self.blocks,
            1,
            self.n_a,
            self.digits_t,
            self.d_a,
            self.d_b,
        )?
        .physical_input_width())
    }

    /// D's input width in ring elements.
    pub(crate) fn d_width(&self, claim_ext_degree: usize) -> Result<usize, StudyError> {
        let method = self
            .subring
            .map_or(OpeningMethod::EvaluationTrace, |subring| {
                OpeningMethod::SubringCoefficientPacking {
                    challenge_subring_dimension: subring,
                }
            });
        Ok(opening_d_segment_width(
            method,
            claim_ext_degree,
            self.d_a,
            self.d_d,
            self.digits_e,
            self.blocks,
            1,
        )?)
    }

    fn b(&self) -> Result<CommitmentSetupMatrixShape, StudyError> {
        Ok(CommitmentSetupMatrixShape {
            rows: self.n_b,
            columns: self.b_width()?,
            ring_dimension: self.d_b,
        })
    }

    fn d(&self, claim_ext_degree: usize) -> Result<CommitmentSetupMatrixShape, StudyError> {
        Ok(CommitmentSetupMatrixShape {
            rows: self.n_d,
            columns: self.d_width(claim_ext_degree)?,
            ring_dimension: self.d_d,
        })
    }

    /// Active setup of a direct verifier scan of this level. B or D over ring 32 (which
    /// production does not dispatch yet) fails `SetupProjectionGeometry`'s role check; its
    /// active setup is then the largest of the three matrix footprints, which is what
    /// `from_groups` returns whenever every ring dimension divides the others.
    pub(crate) fn active(&self, claim_ext_degree: usize) -> Result<usize, StudyError> {
        let role_dims = CommitmentRingDims {
            inner: self.d_a,
            outer: self.d_b,
            opening: self.d_d,
        };
        let a = self.a();
        let b = self.b()?;
        let d = self.d(claim_ext_degree)?;
        let projected = SetupProjectionGeometry::from_groups(
            role_dims,
            d.rows,
            d.columns,
            &[SetupProjectionGroupGeometry {
                role_dims,
                a_rows: a.rows,
                a_cols: a.columns,
                b_rows: b.rows,
                b_cols: b.columns,
            }],
        );
        match projected {
            Ok(geometry) => Ok(geometry.natural_field_len()),
            Err(_) if self.d_b < MIN_DISPATCHED_RING || self.d_d < MIN_DISPATCHED_RING => {
                Ok(commitment_execution_setup_field_elements(a, Some(b), None)?
                    .max(commitment_execution_setup_field_elements(d, None, None)?))
            }
            Err(error) => Err(error.into()),
        }
    }

    /// Setup of the B and D compression chains, zero when the level is not compressed.
    fn chains(&self, profile: SisModulusProfileId) -> Result<[usize; 2], StudyError> {
        if !self.compressed {
            return Ok([0, 0]);
        }
        let rows = self.slice_count()?.logical_output_rows(self.n_b)?;
        Ok([
            image_setup(profile, rows, self.d_b)?,
            image_setup(profile, self.n_d, self.d_d)?,
        ])
    }

    /// `footprint` with the B and D compression chains' setup given
    /// (`commitment_execution_setup_field_elements` takes the larger of the matrices and
    /// the chain).
    pub(crate) fn footprint_with(
        &self,
        claim_ext_degree: usize,
        [b_chain, d_chain]: [usize; 2],
    ) -> Result<usize, StudyError> {
        let commit = commitment_execution_setup_field_elements(self.a(), Some(self.b()?), None)?;
        let open =
            commitment_execution_setup_field_elements(self.d(claim_ext_degree)?, None, None)?;
        Ok(commit.max(b_chain).max(open).max(d_chain))
    }

    fn root_footprints(&self, claim_ext_degree: usize) -> Result<[usize; 3], StudyError> {
        let size =
            |shape: CommitmentSetupMatrixShape| shape.rows * shape.columns * shape.ring_dimension;
        Ok([
            size(self.a()),
            size(self.b()?),
            size(self.d(claim_ext_degree)?),
        ])
    }
}

/// Setup of compressing an image of `rows` ring elements over `ring_dim`: production's
/// chain, or `beyond_cap_maps` for a source above production's cap that the study's
/// larger-cap sizing admits.
fn image_setup(
    profile: SisModulusProfileId,
    rows: usize,
    ring_dim: usize,
) -> Result<usize, StudyError> {
    match CompressionChainPlan::for_image(profile, rows, ring_dim) {
        Ok(chain) => Ok(chain.max_setup_field_elements()?),
        Err(error) => beyond_cap_maps(profile, rows * ring_dim)
            .map(|maps| beyond_cap_setup(&maps))
            .ok_or_else(|| error.into()),
    }
}

/// The terminal's A matrix.
#[derive(Clone, Copy, Debug)]
pub(crate) struct TerminalShape {
    pub(crate) d_a: usize,
    pub(crate) n_a: usize,
    pub(crate) width: usize,
}

impl TerminalShape {
    pub(crate) fn footprint(&self) -> Result<usize, StudyError> {
        Ok(commitment_execution_setup_field_elements(
            CommitmentSetupMatrixShape {
                rows: self.n_a,
                columns: self.width,
                ring_dimension: self.d_a,
            },
            None,
            None,
        )?)
    }
}

/// Setup of a direct schedule from its level shapes.
pub(crate) fn searched(
    profile: SisModulusProfileId,
    claim_ext_degree: usize,
    levels: &[LevelShape],
    terminal: TerminalShape,
) -> Result<SetupAccount, StudyError> {
    let root = levels.first().ok_or("schedule has no fold")?;
    let terminal = terminal.footprint()?;
    let mut stored = terminal;
    let mut scans = Vec::with_capacity(levels.len());
    let mut footprints = Vec::with_capacity(levels.len() + 1);
    for level in levels {
        let chains = level.chains(profile)?;
        stored = chains.into_iter().fold(stored, usize::max);
        footprints.push(level.footprint_with(claim_ext_degree, chains)?);
        scans.push(level.active(claim_ext_degree)?);
    }
    footprints.push(terminal);
    Ok(SetupAccount {
        first_direct_capacity: padded_setup_prefix_len(scans[0]),
        setup_fields: footprints.iter().copied().max().unwrap_or(terminal),
        root: root.root_footprints(claim_ext_degree)?,
        scans,
        footprints,
        stored,
    })
}

/// Setup of a searched plan: the catalog levels it keeps, then its searched levels.
pub(crate) fn plan(
    baseline: &Baseline,
    model: &Model,
    plan: &Plan,
) -> Result<SetupAccount, StudyError> {
    let first = plan.prefix.map_or(0, |prefix| prefix.levels);
    let mut shapes: Vec<LevelShape> = baseline.levels[..first]
        .iter()
        .map(BaselineLevel::shape)
        .collect();
    let mut source = plan.root.witness;
    for level in &plan.levels {
        shapes.push(LevelShape::of(level, source.commit_digits));
        source = level.output;
    }
    searched(
        model.sis_profile,
        model.field.claim_ext_degree,
        &shapes,
        TerminalShape {
            d_a: plan.terminal.d_a,
            n_a: plan.terminal.n_a,
            width: plan.terminal.positions * source.commit_digits,
        },
    )
}

/// Setup of a catalog schedule rebuilt from its shapes, checked against the production
/// functions on the schedule itself: the two the catalog TSV reports and the verifier's two
/// prefixes.
pub(crate) fn catalog(
    key: &ScheduleLookupKey,
    schedule: &FoldSchedule,
    rebuilt: SetupAccount,
) -> Result<SetupAccount, StudyError> {
    let layout = key.opening_layout()?;
    let production = [
        first_direct_setup_capacity_for_schedule(schedule, &layout)?,
        setup_matrix_capacity_for_schedule(schedule)?.num_field_elements,
        verifier_setup_matrix_capacity_for_schedule(schedule, &layout, SetupMode::Check)?
            .num_field_elements,
        verifier_setup_reused_prefix_capacity_for_schedule(schedule, &layout)?.num_field_elements,
    ];
    let shapes = [
        rebuilt.first_direct_capacity,
        rebuilt.setup_fields,
        rebuilt.verifier_matrix(),
        rebuilt.verifier_reused(),
    ];
    if shapes != production {
        return Err(format!(
            "setup rebuilt from shapes (first-direct, setup, verifier matrix, verifier reused) \
             {shapes:?} != production {production:?}"
        )
        .into());
    }
    Ok(rebuilt)
}

/// Score schedules described in `path`, one per line: `<id> <case>` then, separated by
/// `;`, each non-terminal level's `d_a d_b d_d n_a n_b n_d positions commit_digits blocks
/// slices digits_t digits_e subring compressed` (`subring` 0 for the evaluation-trace
/// method) and last the terminal's `d_a n_a width`. Prints `<id> <first-direct capacity>
/// <setup fields> <root A> <root B> <root D> <stored> <scans> <footprints>` per line,
/// `<scans>` the levels' direct verifier scans and `<footprints>` the levels' then the
/// terminal's setup footprints, each joined by commas.
pub(crate) fn score(path: &str) -> Result<(), StudyError> {
    let contents = std::fs::read_to_string(path)?;
    for line in contents.lines().filter(|line| !line.trim().is_empty()) {
        let mut parts = line.split(';');
        let head: Vec<&str> = parts
            .next()
            .ok_or("empty line")?
            .split_whitespace()
            .collect();
        let [id, case] = head.as_slice() else {
            return Err(format!("line {line}: expected <id> <case>").into());
        };
        let (profile, claim_ext_degree) = crate::baseline::sizing(case.parse()?)?;
        let fields: Vec<Vec<usize>> = parts
            .map(|part| {
                part.split_whitespace()
                    .map(str::parse::<usize>)
                    .collect::<Result<Vec<_>, _>>()
            })
            .collect::<Result<_, _>>()?;
        let (terminal, levels) = fields.split_last().ok_or("no terminal")?;
        let &[d_a, n_a, width] = terminal.as_slice() else {
            return Err(format!("{id}: terminal needs d_a n_a width").into());
        };
        let shapes = levels
            .iter()
            .map(|level| match level.as_slice() {
                &[d_a, d_b, d_d, n_a, n_b, n_d, positions, commit_digits, blocks, slices, digits_t, digits_e, subring, compressed] => {
                    Ok(LevelShape {
                        d_a,
                        d_b,
                        d_d,
                        n_a,
                        n_b,
                        n_d,
                        positions,
                        commit_digits,
                        blocks,
                        slices,
                        digits_t,
                        digits_e,
                        subring: (subring > 0).then_some(subring),
                        compressed: compressed == 1,
                    })
                }
                _ => Err(format!("{id}: a level needs 14 fields")),
            })
            .collect::<Result<Vec<_>, _>>()?;
        let account = searched(
            profile,
            claim_ext_degree,
            &shapes,
            TerminalShape { d_a, n_a, width },
        )?;
        let joined = |values: &[usize]| {
            values
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(",")
        };
        println!(
            "{id} {} {} {} {} {} {} {} {}",
            account.first_direct_capacity,
            account.setup_fields,
            account.root[0],
            account.root[1],
            account.root[2],
            account.stored,
            joined(&account.scans),
            joined(&account.footprints)
        );
    }
    Ok(())
}
