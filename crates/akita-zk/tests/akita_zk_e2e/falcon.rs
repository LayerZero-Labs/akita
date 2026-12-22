use super::*;
use akita_config::proof_optimized::fp64::{DenseBounded, ExtensionField as E, Field as B};
use akita_params::sis::CommittedSourceContract;
use akita_params::zk::{AkitaZkL2Input, AkitaZkL2Plan, DEFAULT_PROJECTION_HONEST_ABORT_BITS};
use akita_params::{FoldSchedule, GroupCommitPhaseParams, OpeningScheduleSelection};
use akita_types::{Commitment, CommittedGroup, RingVec};
use akita_zk::{AkitaZkProfile, CompletionFp64Z26, Q64Ext2Profile};
use jolt_field::ExtField;

const SMALL_FALCON_512: [usize; 4] = [13, 13, 13, 13];
const ARITIES: [usize; 4] = [1, 1, 4, 3];
const CHUNKING: ChunkedWitnessCfg = ChunkedWitnessCfg::default_non_chunked();

#[test]
fn aerie_falcon_response_presets() {
    use akita_zk::{
        completion_fp64_z_width, CompletionFp64Z18, CompletionFp64Z19, CompletionFp64Z20,
    };

    // Extremes across the 58 Falcon-512/1024 aggregate and standalone cases.
    for cap in [178_924, 189_887] {
        assert!(!CompletionFp64Z18::covers_response_box(cap));
        assert!(CompletionFp64Z19::covers_response_box(cap));
        assert_eq!(completion_fp64_z_width(cap), Some(19));
    }
    assert_eq!(CompletionFp64Z19::EXT_DEGREE, Q64Ext2Profile::EXT_DEGREE);
    assert_eq!(
        CompletionFp64Z19::sis_modulus_profile(),
        Q64Ext2Profile::MODULUS_PROFILE
    );
    assert_eq!(
        CompletionFp64Z19::committed_source_contract()
            .unwrap()
            .declared_bounds(),
        (Some(262_144), Some(262_143))
    );
    assert!(!CompletionFp64Z19::covers_response_box(262_144));
    assert!(CompletionFp64Z20::covers_response_box(262_144));
    assert_eq!(completion_fp64_z_width(262_144), Some(20));
}

#[derive(Clone, Copy, Debug)]
struct FalconSource<const WIDTH: u32>;

impl<const WIDTH: u32> CommitmentConfig for FalconSource<WIDTH> {
    type Field = B;
    type ExtField = E;
    const IS_ZK: bool = true;
    const EXT_DEGREE: usize = DenseBounded::EXT_DEGREE;
    const RING_DIMENSION_SCHEDULE: akita_config::RingDimensionSchedule =
        DenseBounded::RING_DIMENSION_SCHEDULE;

    fn schedule_family_name() -> &'static str {
        "test_falcon_zk"
    }

    fn decomposition() -> akita_params::DecompositionParams {
        akita_params::DecompositionParams {
            log_commit_bound: WIDTH,
            ..DenseBounded::decomposition()
        }
    }

    fn ring_challenge_config(
        d: usize,
    ) -> Result<akita_challenges::SparseChallengeConfig, AkitaError> {
        DenseBounded::ring_challenge_config(d)
    }

    fn sis_modulus_profile() -> akita_params::SisModulusProfileId {
        DenseBounded::sis_modulus_profile()
    }

    fn opening_basis_range() -> (u32, u32) {
        DenseBounded::opening_basis_range()
    }

    fn inner_basis_range() -> (u32, u32) {
        DenseBounded::inner_basis_range()
    }

    fn committed_source_class() -> CommittedSourceClass {
        DenseBounded::committed_source_class()
    }
}

type Budget = FalconSource<4>;
type Verifier = akita_verifier::AkitaVerifier<Budget>;
type Compression = TwoLevelBinaryCompression<B, 64, 32, 4>;

fn plan<Cfg: CommitmentConfig>(
    key: &ScheduleLookupKey,
    precommitted: &[CommittedSourceContract],
    cfg: AkitaZkConfig,
) -> Result<FoldSchedule, AkitaError> {
    find_zk_schedule(
        key,
        Cfg::committed_source_contract()?,
        precommitted,
        &policy_of::<Cfg>(CHUNKING),
        Cfg::ring_challenge_config,
        ZkOpeningSchedule::from_config(cfg),
    )
    .map(|result| result.schedule)
}

fn profile(schedule: &FoldSchedule) -> GroupCommitPhaseParams {
    schedule.root.params.own_group().profile
}

fn plan_grouped(
    vars: [usize; 4],
    cfg: AkitaZkConfig,
    producers: &[FoldSchedule; 3],
) -> Result<FoldSchedule, AkitaError> {
    let w14 = FalconSource::<14>::committed_source_contract()?;
    plan::<Budget>(
        &ScheduleLookupKey {
            precommitteds: producers.iter().map(profile).collect(),
            ..ScheduleLookupKey::single(PolynomialGroupLayout::new(vars[3], ARITIES[3]))
        },
        &[w14, w14, Budget::committed_source_contract()?],
        cfg,
    )
}

fn plan_producers(vars: [usize; 4]) -> [FoldSchedule; 3] {
    let cfg = AkitaZkConfig::new(3, 7, 256).unwrap();
    let key = |i: usize| ScheduleLookupKey::single(PolynomialGroupLayout::new(vars[i], ARITIES[i]));
    [
        plan::<FalconSource<14>>(&key(0), &[], cfg).unwrap(),
        plan::<FalconSource<14>>(&key(1), &[], cfg).unwrap(),
        plan::<FalconSource<4>>(&key(2), &[], cfg).unwrap(),
    ]
}

fn statement<'a>(
    selection: OpeningScheduleSelection,
    points: &'a [Vec<E>; 4],
    commitments: &'a [CommittedGroup<B>],
    evaluations: &[E],
) -> GroupBatchStatement<'a, E, B> {
    let mut evaluations = evaluations;
    let groups = points
        .iter()
        .zip(ARITIES)
        .zip(commitments)
        .map(|((point, arity), commitment)| {
            let (group_evals, rest) = evaluations.split_at(arity);
            evaluations = rest;
            PolynomialGroupClaims::new(point.clone(), group_evals.to_vec(), commitment).unwrap()
        })
        .collect();
    GroupBatchStatement::new(selection, OpeningClaims::from_groups(groups).unwrap()).unwrap()
}

fn points(vars: [usize; 4]) -> [Vec<E>; 4] {
    std::array::from_fn(|g| {
        (0..vars[g])
            .map(|i| E::from_base_fn(|k| B::from_u64((3 + 7 * g + 2 * i + k) as u64)))
            .collect()
    })
}

fn count_pads(
    verifier: &Verifier,
    statement: GroupBatchStatement<'_, E, B>,
    compression: &Compression,
) -> Result<PadLayout, AkitaError> {
    let claims = ARITIES.iter().sum();
    let mut count = CommittedPadsView::counting();
    count.take(claims)?;
    let openings = (0..claims)
        .map(|i| AffineRow::masked(E::zero(), PadIndex(i)))
        .collect();
    let layout = verifier.count_masked_prefix(
        &mut count,
        statement,
        openings,
        compression,
        BasisMode::Lagrange,
    )?;
    let mut shape = OperandShapeDomain::new(count.used());
    layout.shape(&mut shape)?;
    Ok(shape.layout()?)
}

fn response_plan(
    geometry: &ResidualGeometry,
    pad_layout: &PadLayout,
) -> Result<(AkitaZkL2Plan, PadCommitmentParams), AkitaError> {
    let q = Q64Ext2Profile::MODULUS_PROFILE;
    let p = &geometry.profile;
    let d = p.inner.matrix.ring_dimension();
    let block_cells = p.inner.matrix.input_width() * d;
    let inner_rank = p.inner.matrix.output_rank();
    let outer_rank = p.outer.matrix.output_rank();
    let pad_shape = PadCommitmentParams::new(q, d, 2, pad_layout)?;
    let mut input = AkitaZkL2Input {
        modulus: q,
        claim_extension_degree: Q64Ext2Profile::EXT_DEGREE,
        ring_dimension: Some(d),
        residual_witness_len: p.blocks.live_blocks * block_cells,
        residual_witness_abs_bound: 1 << (geometry.witness_log_basis - 1),
        residual_block_count: p.blocks.live_blocks,
        residual_block_cells: block_cells,
        min_inner_rows: inner_rank * d,
        outer_slices: 1,
        outer_digits: p.outer.digits.num_digits,
        outer_digit_abs_bound: 1 << (p.outer.digits.log_basis - 1),
        pad_cells: (pad_shape.pad_ring_cols + pad_shape.g_mask_cols) * d,
        operand_pad_cells: pad_shape.operand_pad_cols * d,
        projection_honest_abort_bits: DEFAULT_PROJECTION_HONEST_ABORT_BITS,
    };
    let unpadded_plan = AkitaZkL2Plan::select(&input)?;
    // The admitted B_res can have a larger rank and blinding segment than the
    // response planner's minimum. Charge those extra blinding digits as pads.
    input.pad_cells += p
        .blinding_cols
        .saturating_sub(unpadded_plan.residual_blinding_cols)
        * d;
    let plan = AkitaZkL2Plan::select(&input)?;
    assert!(plan.inner_rank <= inner_rank && plan.outer_rank <= outer_rank);
    assert!(
        plan.residual_blinding_cols * d + input.pad_cells
            >= (p.blinding_cols + pad_shape.pad_ring_cols + pad_shape.g_mask_cols) * d
    );
    let pads = PadCommitmentParams::from_l2_plan(&plan, pad_layout)?;
    Ok((plan, pads))
}

fn catalog(
    schedule: FoldSchedule,
    producers: &[FoldSchedule; 3],
) -> TrustedScheduleCatalog<Budget> {
    let profiles = CommittedGroupBatchProfile::from_profiles(
        producers
            .iter()
            .map(profile)
            .chain([profile(&schedule)])
            .collect(),
    )
    .unwrap();
    TrustedScheduleCatalog::<Budget>::try_from_rows([(profiles, schedule)], CHUNKING).unwrap()
}

fn admission(
    vars: [usize; 4],
    schedule: &FoldSchedule,
    producers: &[FoldSchedule; 3],
) -> Result<(), AkitaError> {
    let cfg = schedule.zk.unwrap().config();
    let geometry = ResidualGeometry::new(
        AdmittedZkSchedule::new(schedule, Budget::committed_source_contract()?, 2)?,
        B::MODULUS_BITS,
    )?;
    let catalog = catalog(schedule.clone(), producers);
    let selection = catalog.catalog().rows().next().unwrap().selection();
    let scheme = AkitaCommitmentScheme::new(catalog);
    let pcs_setup = scheme.setup_prover(*vars.iter().max().unwrap(), ARITIES.iter().sum())?;
    let verifier = scheme.verifier(scheme.setup_verifier(&pcs_setup)?)?;
    let points = points(vars);
    let commitments: Vec<_> = producers
        .iter()
        .map(profile)
        .chain([profile(schedule)])
        .map(|profile| {
            let n = profile
                .outer_compression_plan()
                .unwrap()
                .terminal_coefficients();
            CommittedGroup::new(
                profile,
                Commitment::new(RingVec::from_coeffs(vec![B::zero(); n])),
            )
            .unwrap()
        })
        .collect();
    let seed = pcs_setup.expanded.descriptor().setup_seed.clone();
    let comp = Compression::new(seed.seed, geometry.commitment_len()?)?;
    let pads = count_pads(
        &verifier,
        statement(selection, &points, &commitments, &[E::zero(); 9]),
        &comp,
    )?;
    let cut = &schedule.recursive_folds[cfg.cut_level() as usize - 1];
    let w_k_len = cut.output_witness_len;
    let p = &geometry.profile;
    let d = cfg.residual_ring_dimension();
    let t = p.blocks.live_blocks * p.inner.matrix.output_rank() * d * p.outer.digits.num_digits;
    let r = p.blinding_cols * d;
    eprintln!(
        "cut={} d={} w_k={w_k_len} witness_lb={} t={t} r={r} pads={} ops={} folds={:?}",
        cfg.cut_level(),
        d,
        geometry.witness_log_basis,
        pads.num_pads,
        pads.operand_pads.len(),
        std::iter::once(&schedule.root)
            .chain(&schedule.recursive_folds)
            .map(|fold| (
                fold.output_witness_len,
                fold.params.witness_log_basis(),
                fold.params.d_a()
            ))
            .collect::<Vec<_>>(),
    );
    let (inner_rank, outer_rank) = (p.inner.matrix.output_rank(), p.outer.matrix.output_rank());
    let (plan, pad_params) = response_plan(&geometry, &pads)?;
    let sigma = SigmaParams::from_l2_plan(&plan)?;
    let (fixed, fixed_pads) = PadCommitmentParams::plan_for_residual(&geometry, w_k_len, &pads)?;
    // Less slack can lower the pad rank. Compare the non-blinding lengths
    // and require both planners to agree exactly with their own setups.
    assert_eq!(
        fixed.n_z - fixed_pads.blinding_cols * d,
        plan.n_z - pad_params.blinding_cols * d
    );
    let fixed_setup = AkitaZkSetup::<Q64Ext2Profile, ()>::new_verifier_only(
        seed.clone(),
        fixed_pads,
        &pads,
        Some((geometry.clone(), w_k_len)),
        SigmaParams::from_l2_plan(&fixed)?,
        (),
    )?;
    assert_eq!(fixed.n_z, fixed_setup.layout().n_z);
    eprintln!(
        "fixed N={} H_z={} box={} ranks={:?}",
        fixed.n_z,
        fixed.z_l2_sq_bound,
        fixed.z_linf_bound,
        (inner_rank, outer_rank, fixed_pads.rank_p)
    );
    assert!(fixed.z_linf_bound <= plan.z_linf_bound);
    assert!(akita_zk::CompletionFp64Z19::covers_response_box(
        plan.z_linf_bound
    ));
    let (lo, hi) = CompletionFp64Z26::committed_source_contract()?.declared_bounds();
    assert!(
        lo.unwrap() >= u128::from(sigma.z_linf_bound)
            && hi.unwrap() >= u128::from(sigma.z_linf_bound)
    );
    let zk_setup = AkitaZkSetup::<Q64Ext2Profile, ()>::new_verifier_only(
        seed,
        pad_params,
        &pads,
        Some((geometry, w_k_len)),
        sigma,
        (),
    )?;
    let layout = zk_setup.layout();
    assert_eq!(plan.n_z, layout.n_z);
    eprintln!(
        "pass N={} H_z={} Q_z={} box={} z={} aux={} topology={} radices={:?} ranks={:?}",
        layout.n_z,
        plan.z_l2_sq_bound,
        plan.projection.q_z_upper(),
        plan.z_linf_bound,
        plan.projection.nu_z(),
        layout.nu_aux,
        plan.projection.topology().name,
        plan.projection.radices(),
        (inner_rank, outer_rank, pad_params.rank_p)
    );
    Ok(())
}

#[test]
fn falcon_q64_schedule_admission() {
    run_on_large_stack(|| {
        for (signatures, vars, cut) in [
            (16, SMALL_FALCON_512, 3),
            (256, [17, 13, 17, 13], 3),
            (1024, [19, 13, 19, 13], 3),
            (4096, [21, 14, 21, 13], 4),
            (32768, [24, 17, 24, 15], 5),
        ] {
            eprintln!("Falcon-512, {signatures} signatures");
            admit_at_cut(vars, cut, &plan_producers(vars)).unwrap();
        }
    });
}

fn admit_at_cut(
    vars: [usize; 4],
    cut: u32,
    producers: &[FoldSchedule; 3],
) -> Result<(), AkitaError> {
    let cfg = AkitaZkConfig::new(cut, 7, 128)?;
    let schedule = plan_grouped(vars, cfg, producers)?;
    admission(vars, &schedule, producers)
}

#[test]
fn falcon_512_q64_65536_schedule_admission() {
    run_on_large_stack(|| {
        let vars = [25, 18, 25, 16];
        eprintln!("Falcon-512, 65536 signatures");
        admit_at_cut(vars, 6, &plan_producers(vars)).unwrap();
    });
}

#[test]
fn falcon_1024_q64_65536_schedule_admission() {
    run_on_large_stack(|| {
        let vars = [26, 18, 26, 16];
        eprintln!("Falcon-1024, 65536 signatures");
        let producers = plan_producers(vars);
        for cut in 5..=7 {
            match admit_at_cut(vars, cut, &producers) {
                Ok(()) => return,
                Err(error) => eprintln!("cut={cut} d=128 {error}"),
            }
        }
        panic!("no schedule for Falcon-1024 at 65536 signatures in cuts 5..=7");
    });
}

#[test]
fn falcon_q64_cut_five_schedule_admission() {
    run_on_large_stack(|| {
        eprintln!("Falcon-512, 16 signatures");
        admit_at_cut(SMALL_FALCON_512, 5, &plan_producers(SMALL_FALCON_512)).unwrap();
    });
}

fn commit_producer<Cfg: CommitmentConfig<Field = B, ExtField = E>>(
    backend: &CpuBackend<B, E>,
    schedule: FoldSchedule,
    source: &akita_cpu_backend::SourceHandle<B, E>,
) -> akita_cpu_backend::CommitOutput<B, E> {
    let profile = CommittedGroupBatchProfile::from_profiles(vec![profile(&schedule)]).unwrap();
    let catalog =
        TrustedScheduleCatalog::<Cfg>::try_from_rows([(profile, schedule)], CHUNKING).unwrap();
    backend
        .commit(
            &catalog,
            source,
            GroupContext::scheduler_without_precommitted_groups(),
        )
        .unwrap()
}

#[test]
fn falcon_q64_four_group_roundtrip() {
    use akita_cpu_backend::custom_source::SignedBlockPoly;
    use akita_params::PrecommittedGroupProfiles;
    use akita_zk::{CompletionFp64Aux2, CompletionFp64Z19};

    run_on_large_stack(|| {
        let vars = SMALL_FALCON_512;
        let cfg = AkitaZkConfig::new(3, 7, 128).unwrap();
        let producers = plan_producers(vars);
        let schedule = plan_grouped(vars, cfg, &producers).unwrap();
        let geometry = ResidualGeometry::new(
            AdmittedZkSchedule::new(&schedule, Budget::committed_source_contract().unwrap(), 2)
                .unwrap(),
            B::MODULUS_BITS,
        )
        .unwrap();
        let w_k_len = schedule.recursive_folds[cfg.cut_level() as usize - 1].output_witness_len;

        let catalog = catalog(schedule.clone(), &producers);
        let selection = catalog.catalog().rows().next().unwrap().selection();
        let scheme = AkitaCommitmentScheme::new(catalog.clone());
        let num_polys = ARITIES.iter().sum();
        let setup = scheme
            .setup_prover(*vars.iter().max().unwrap(), num_polys)
            .unwrap();
        let verifier = scheme
            .verifier(scheme.setup_verifier(&setup).unwrap())
            .unwrap();
        let backend = CpuBackend::<B, E>::new(Arc::clone(&setup.expanded)).unwrap();
        let points = points(vars);
        let mut evaluations = Vec::with_capacity(num_polys);
        let sources: [_; 4] = std::array::from_fn(|group| {
            let width: u32 = if group < 2 { 14 } else { 4 };
            let half = 1i16 << (width - 1);
            let weights = akita_params::lagrange_weights(&points[group]).unwrap();
            let polys = (0..ARITIES[group])
                .map(|poly| {
                    let signed: Vec<i16> = (0..1usize << vars[group])
                        .map(|i| {
                            ((i * (poly * 2 + 3) + 37 * group) % (2 * half) as usize) as i16 - half
                        })
                        .collect();
                    evaluations.push(weights.iter().zip(&signed).fold(
                        E::zero(),
                        |sum, (&w, &v)| {
                            sum + w * E::from_base_fn(|k| {
                                if k != 0 {
                                    B::zero()
                                } else if v < 0 {
                                    -B::from_u64(u64::from(v.unsigned_abs()))
                                } else {
                                    B::from_u64(v as u64)
                                }
                            })
                        },
                    ));
                    SignedBlockPoly::i16(signed, vars[group]).unwrap()
                })
                .collect();
            backend.import_source(polys).unwrap()
        });
        assert!(evaluations
            .iter()
            .all(|e| e.base_coefficient(1) != B::zero()));

        let [s1, slack, s2] = producers;
        let a = commit_producer::<FalconSource<14>>(&backend, s1, &sources[0]);
        let b = commit_producer::<FalconSource<14>>(&backend, slack, &sources[1]);
        let c = commit_producer::<Budget>(&backend, s2, &sources[2]);
        let pre = PrecommittedGroupProfiles::from_profiles(
            [&a, &b, &c]
                .map(|out| *out.committed_group.profile())
                .into(),
        )
        .unwrap();
        let d = backend
            .commit(
                &catalog,
                &sources[3],
                GroupContext::scheduler_with_precommitted_groups(&pre),
            )
            .unwrap();
        let (commitments, handles): (Vec<_>, Vec<_>) = [a, b, c, d]
            .into_iter()
            .map(|out| (out.committed_group, out.private_handle))
            .unzip();
        let public_statement = || statement(selection, &points, &commitments, &[E::zero(); 9]);
        let make_opening = || {
            let mut claim_values = evaluations.as_slice();
            let claims = points
                .iter()
                .zip(ARITIES)
                .zip(&commitments)
                .map(|((point, arity), commitment)| {
                    let (evals, rest) = claim_values.split_at(arity);
                    claim_values = rest;
                    PolynomialGroupClaims::new(point.clone(), evals.to_vec(), commitment.clone())
                        .unwrap()
                })
                .collect();
            akita_prover::SelectedProverOpeningData::from_committed_claims::<Budget>(
                OpeningClaims::from_groups(claims).unwrap(),
                handles.clone(),
                &catalog,
            )
            .unwrap()
        };
        let opening = make_opening();
        let prefix_ids = akita_config::required_setup_prefix_slot_ids_for_schedule(
            &schedule,
            opening.opening_layout(),
        )
        .unwrap();
        let prefixes = backend
            .import_setup_prefixes(&setup.prefix_slots, &prefix_ids)
            .unwrap();

        let seed = setup.expanded.descriptor().setup_seed.clone();
        let compressor = Compression::new(seed.seed, geometry.commitment_len().unwrap()).unwrap();
        let pad_layout = count_pads(&verifier, public_statement(), &compressor).unwrap();
        let (plan, pad_params) =
            PadCommitmentParams::plan_for_residual(&geometry, w_k_len, &pad_layout).unwrap();
        assert!(CompletionFp64Z19::covers_response_box(plan.z_linf_bound));
        let sigma = SigmaParams::from_l2_plan(&plan).unwrap();
        let make_setup = |setup_seed, sigma, pcs| {
            AkitaZkSetup::<Q64Ext2Profile, _>::new_verifier_only(
                setup_seed,
                pad_params,
                &pad_layout,
                Some((geometry.clone(), w_k_len)),
                sigma,
                pcs,
            )
            .unwrap()
        };
        let shape_setup = AkitaZkSetup::<Q64Ext2Profile, ()>::new_verifier_only(
            seed.clone(),
            pad_params,
            &pad_layout,
            Some((geometry.clone(), w_k_len)),
            sigma.clone(),
            (),
        )
        .unwrap();
        let nu_z = plan.projection.nu_z() as usize;
        let nu_aux = shape_setup.layout().nu_aux;
        let z = plan_z_catalog::<CompletionFp64Z19>(nu_z, CHUNKING);
        let aux =
            plan_aux_catalog::<CompletionFp64Z19, CompletionFp64Aux2>(nu_z, nu_aux, CHUNKING, &z);
        let completion = RealAkitaCompletionHarness::new(nu_z, nu_aux, z, aux);

        let prover_setup = AkitaZkSetup::<Q64Ext2Profile, _>::new_verifier_only(
            seed.clone(),
            pad_params,
            &pad_layout,
            Some((geometry.clone(), w_k_len)),
            sigma.clone(),
            completion.prover_pcs(),
        )
        .unwrap();
        let verifier_setup = make_setup(seed.clone(), sigma.clone(), completion.verifier_pcs());
        let domain = b"akita-zk-falcon-512-16";
        let prove = |opening| {
            let mut rng = ChaCha20Rng::from_seed([23; 32]);
            let start = std::time::Instant::now();
            let (proof, timings) = prove_standalone_zk_opening(
                domain,
                setup.expanded.descriptor(),
                &catalog,
                &verifier,
                &backend,
                &prefixes,
                opening,
                public_statement(),
                &evaluations,
                &pad_layout,
                &prover_setup,
                BasisMode::Lagrange,
                &mut rng,
            )
            .unwrap();
            let nanos = start.elapsed().as_nanos();
            assert!(timings.akita_zk.sigma_attempts >= 1);
            (proof, nanos, timings)
        };
        let (proof, _prove_ns, _timings) = prove(opening);

        let verify = |verifier, statement, setup, proof: &_| {
            verify_standalone_zk_opening(
                domain,
                verifier,
                statement,
                num_polys,
                &pad_layout,
                setup,
                proof,
                BasisMode::Lagrange,
            )
        };
        verify(&verifier, public_statement(), &verifier_setup, &proof).unwrap();
        #[cfg(feature = "parallel")]
        if std::env::var_os("AKITA_ZK_BENCH_FALCON").is_some() {
            use akita_zk::backend::measure_verification;
            use std::time::Instant;

            println!("Falcon standalone prover: total_ns={_prove_ns}, {_timings:?}");
            let reps = std::env::var("AKITA_ZK_BENCH_FALCON_PROVE_REPS")
                .ok()
                .and_then(|value| value.parse::<usize>().ok())
                .unwrap_or(1);
            for _ in 1..reps {
                let (proof, prove_ns, timings) = prove(make_opening());
                verify(&verifier, public_statement(), &verifier_setup, &proof).unwrap();
                println!("Falcon standalone prover: total_ns={prove_ns}, {timings:?}");
            }
            for threads in [1, 16] {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .unwrap();
                pool.install(|| {
                    verify(&verifier, public_statement(), &verifier_setup, &proof).unwrap();
                    for _ in 0..10 {
                        let statement = public_statement();
                        let start = Instant::now();
                        let (result, phases) = measure_verification(|| {
                            verify(&verifier, statement, &verifier_setup, &proof)
                        });
                        let total_ns = start.elapsed().as_nanos();
                        result.unwrap();
                        println!("Falcon standalone verifier ({threads}T): total_ns={total_ns}, {phases:?}");
                    }
                });
            }
        }
        let mut wrong_claim = proof.clone();
        wrong_claim.masked_evals[2] += E::from_base_fn(|_| B::one());
        assert!(verify(&verifier, public_statement(), &verifier_setup, &wrong_claim).is_err());
        let mut wrong_pad = proof.clone();
        wrong_pad.pad_commitment.payload[0] += B::one();
        assert!(verify(&verifier, public_statement(), &verifier_setup, &wrong_pad).is_err());

        let mut other_seed = seed.clone();
        other_seed.seed[0] ^= 1;
        let wrong_seed_setup = make_setup(other_seed, sigma.clone(), completion.verifier_pcs());
        assert!(matches!(
            verify(&verifier, public_statement(), &wrong_seed_setup, &proof),
            Err(jolt_zk::masking::ZkError::InvalidRelation { .. })
        ));

        let larger_bound = u128::from(sigma.sigma).div_ceil(4) + 1;
        let different_width =
            SigmaParams::from_bounds::<Q64Ext2Profile>(plan.n_z, larger_bound.pow(2)).unwrap();
        let different_width = make_setup(seed.clone(), different_width, completion.verifier_pcs());
        assert!(verify(&verifier, public_statement(), &different_width, &proof).is_err());
        let wrong_cut = cfg.cut_level() + 1;
        let mut wrong_geometry = geometry;
        wrong_geometry.cut_level = wrong_cut;
        wrong_geometry.config =
            AkitaZkConfig::new(wrong_cut, 7, cfg.residual_ring_dimension()).unwrap();
        let wrong_cut_setup = AkitaZkSetup::<Q64Ext2Profile, _>::new_verifier_only(
            seed,
            pad_params,
            &pad_layout,
            Some((wrong_geometry, w_k_len)),
            sigma,
            completion.verifier_pcs(),
        )
        .unwrap();
        assert!(verify(&verifier, public_statement(), &wrong_cut_setup, &proof).is_err());
    });
}
