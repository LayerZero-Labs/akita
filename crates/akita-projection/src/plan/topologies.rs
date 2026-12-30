//! The pinned certified topologies: the four-group primaries and the Q64
//! fallbacks, each with its exact-rational certificate and honest-cap tiers.

use super::{CertifiedTopology, HonestCapTier, CERTIFIED_SOUNDNESS_BITS};

/// Exact-rational honest-cap tiers for 3-layer `FB 4g × (43, 43, 40)`.
const THREE_LAYER_TIERS: &[HonestCapTier] = &[
    HonestCapTier {
        abort_bits: 40,
        moment_order: 27,
        mult_num: 456_451_947_108_476,
    },
    HonestCapTier {
        abort_bits: 64,
        moment_order: 36,
        mult_num: 776_323_059_970_315,
    },
    HonestCapTier {
        abort_bits: 80,
        moment_order: 42,
        mult_num: 1_033_061_247_539_865,
    },
    HonestCapTier {
        abort_bits: 128,
        moment_order: 57,
        mult_num: 2_030_074_128_612_032,
    },
    HonestCapTier {
        abort_bits: 129,
        moment_order: 58,
        mult_num: 2_054_617_581_090_480,
    },
];

/// Exact-rational honest-cap tiers for 2-layer `FB 4g × (43, 40)`.
const TWO_LAYER_TIERS: &[HonestCapTier] = &[
    HonestCapTier {
        abort_bits: 40,
        moment_order: 35,
        mult_num: 13_016_445_601_829,
    },
    HonestCapTier {
        abort_bits: 64,
        moment_order: 47,
        mult_num: 19_566_030_814_941,
    },
    HonestCapTier {
        abort_bits: 80,
        moment_order: 55,
        mult_num: 24_313_246_733_535,
    },
    HonestCapTier {
        abort_bits: 128,
        moment_order: 77,
        mult_num: 40_430_542_550_388,
    },
    HonestCapTier {
        abort_bits: 129,
        moment_order: 77,
        mult_num: 40_796_137_772_823,
    },
];

/// Primary 3-layer topology `FB 4g × (43, 43, 40)` for `nu_z ∈ 14..=26`.
///
/// Pinned by `fastbool-params certify --groups 4 --widths 43,43,40`:
/// - `rho_exact = (1/1024)^3 * (33/32)^767 ≈ 16.56756354678`
/// - `peak = (121*43/500)^2 * (121*40/500) = 131_024_651_560 / 125_000_000`
///
/// `scripts/projection_certificates/topology_bound.py` bounds its soundness by
/// `2^-143.06` under Aerie's scalar constant, collapse term included; zero PoW
/// bits are required on `seed_Pi`.
pub const TOPOLOGY_3L_4X_43_43_40: CertifiedTopology = CertifiedTopology {
    name: "FB 4g x (43, 43, 40)",
    certificate_hash: "f0737abc72ed49c37946",
    groups: 4,
    num_layers: 3,
    widths: [43, 43, 40],
    rho_grid_exponent: 767,
    rho_lb_num: 305_617_604_672_382_441_787,
    soundness_bits: CERTIFIED_SOUNDNESS_BITS,
    comparison_peak_num: 131_024_651_560,
    comparison_peak_den: 125_000_000,
    honest_tiers: THREE_LAYER_TIERS,
};

/// Small-domain 2-layer topology `FB 4g × (43, 40)` for `nu_z ∈ 10..=13`.
///
/// Pinned by `fastbool-params certify --groups 4 --widths 43,40`:
/// - `rho_exact = (1/1024)^2 * (33/32)^476 ≈ 2.19101720722`
/// - `peak = (121*43/500) * (121*40/500) = 25_182_520 / 250_000`
///
/// `scripts/projection_certificates/topology_bound.py` bounds its soundness by
/// `2^-143.21` under Aerie's scalar constant, collapse term included; zero PoW
/// bits are required on `seed_Pi`.
pub const TOPOLOGY_2L_4X_43_40: CertifiedTopology = CertifiedTopology {
    name: "FB 4g x (43, 40)",
    certificate_hash: "674909441219c29aa3ad",
    groups: 4,
    num_layers: 2,
    widths: [43, 40, 0],
    rho_grid_exponent: 476,
    rho_lb_num: 40_417_133_682_737_454_730,
    soundness_bits: CERTIFIED_SOUNDNESS_BITS,
    comparison_peak_num: 25_182_520,
    comparison_peak_den: 250_000,
    honest_tiers: TWO_LAYER_TIERS,
};

/// Q64 fallback topology `FB 4g × (64, 64)`.
pub const TOPOLOGY_2L_4X_64_64: CertifiedTopology = CertifiedTopology {
    name: "FB 4g x (64, 64)",
    certificate_hash: "4c48cb2aefd83ff69cd8",
    groups: 4,
    num_layers: 2,
    widths: [64, 64, 0],
    rho_grid_exponent: 595,
    rho_lb_num: 1_573_536_916_251_643_566_847,
    soundness_bits: CERTIFIED_SOUNDNESS_BITS,
    comparison_peak_num: 59_969_536,
    comparison_peak_den: 250_000,
    honest_tiers: &[
        HonestCapTier {
            abort_bits: 40,
            moment_order: 41,
            mult_num: 22_372_835_684_455,
        },
        HonestCapTier {
            abort_bits: 64,
            moment_order: 55,
            mult_num: 31_781_153_723_242,
        },
        HonestCapTier {
            abort_bits: 80,
            moment_order: 63,
            mult_num: 38_387_050_661_537,
        },
        HonestCapTier {
            abort_bits: 128,
            moment_order: 87,
            mult_num: 60_021_499_393_507,
        },
        HonestCapTier {
            abort_bits: 129,
            moment_order: 87,
            mult_num: 60_501_613_266_105,
        },
    ],
};

/// Q64 fallback topology `FB 4g × (56, 56, 56)`.
pub const TOPOLOGY_3L_4X_56_56_56: CertifiedTopology = CertifiedTopology {
    name: "FB 4g x (56, 56, 56)",
    certificate_hash: "2e05739c6adcc387bd81",
    groups: 4,
    num_layers: 3,
    widths: [56, 56, 56],
    rho_grid_exponent: 884,
    rho_lb_num: 11_188_242_471_578_394_020_025,
    soundness_bits: CERTIFIED_SOUNDNESS_BITS,
    comparison_peak_num: 311_114_456_576,
    comparison_peak_den: 125_000_000,
    honest_tiers: &[
        HonestCapTier {
            abort_bits: 40,
            moment_order: 30,
            mult_num: 815_601_349_062_588,
        },
        HonestCapTier {
            abort_bits: 64,
            moment_order: 40,
            mult_num: 1_315_321_197_492_959,
        },
        HonestCapTier {
            abort_bits: 80,
            moment_order: 46,
            mult_num: 1_703_404_735_490_053,
        },
        HonestCapTier {
            abort_bits: 128,
            moment_order: 63,
            mult_num: 3_152_495_240_423_714,
        },
        HonestCapTier {
            abort_bits: 129,
            moment_order: 63,
            mult_num: 3_187_371_561_613_058,
        },
    ],
};

/// Q64 fallback topology `FB 2g × (128, 128)`.
pub const TOPOLOGY_2L_2X_128_128: CertifiedTopology = CertifiedTopology {
    name: "FB 2g x (128, 128)",
    certificate_hash: "93325168a9bfa4b88718",
    groups: 2,
    num_layers: 2,
    widths: [128, 128, 0],
    rho_grid_exponent: 641,
    rho_lb_num: 6_480_658_963_886_814_869_163,
    soundness_bits: CERTIFIED_SOUNDNESS_BITS,
    comparison_peak_num: 239_878_144,
    comparison_peak_den: 250_000,
    honest_tiers: &[
        HonestCapTier {
            abort_bits: 40,
            moment_order: 52,
            mult_num: 57_732_728_502_070,
        },
        HonestCapTier {
            abort_bits: 64,
            moment_order: 69,
            mult_num: 75_917_986_654_652,
        },
        HonestCapTier {
            abort_bits: 80,
            moment_order: 80,
            mult_num: 88_098_932_455_673,
        },
        HonestCapTier {
            abort_bits: 128,
            moment_order: 108,
            mult_num: 125_853_941_803_002,
        },
        HonestCapTier {
            abort_bits: 129,
            moment_order: 108,
            mult_num: 126_664_273_693_277,
        },
    ],
};

/// Q64 fallback for high-energy Whiteout responses. The FastBool certifier
/// gives 137.35 bits at grid exponent 727 with a degree-768 Taylor bound.
pub(super) const TOPOLOGY_2L_1X_384_384: CertifiedTopology = CertifiedTopology {
    name: "FB 1g x (384, 384)",
    certificate_hash: "53cc43b0d638ec6fa1d3",
    groups: 1,
    num_layers: 2,
    widths: [384, 384, 0],
    rho_grid_exponent: 727,
    rho_lb_num: 91_394_458_040_589_702_792_138,
    soundness_bits: CERTIFIED_SOUNDNESS_BITS,
    comparison_peak_num: 2_158_903_296,
    comparison_peak_den: 250_000,
    honest_tiers: &[
        HonestCapTier {
            abort_bits: 40,
            moment_order: 82,
            mult_num: 322_185_469_224_514,
        },
        HonestCapTier {
            abort_bits: 64,
            moment_order: 108,
            mult_num: 384_010_886_213_873,
        },
        HonestCapTier {
            abort_bits: 80,
            moment_order: 122,
            mult_num: 422_940_100_411_161,
        },
        HonestCapTier {
            abort_bits: 128,
            moment_order: 161,
            mult_num: 535_055_244_698_229,
        },
        HonestCapTier {
            abort_bits: 129,
            moment_order: 162,
            mult_num: 537_350_327_982_219,
        },
    ],
};

/// Wider Q64 fallback for Whiteout. The FastBool certifier gives 145.10 bits
/// at grid exponent 750 with a degree-768 Taylor bound.
pub(super) const TOPOLOGY_2L_1X_512_512: CertifiedTopology = CertifiedTopology {
    name: "FB 1g x (512, 512)",
    certificate_hash: "a870d04b466b99e0e5b2",
    groups: 1,
    num_layers: 2,
    widths: [512, 512, 0],
    rho_grid_exponent: 750,
    rho_lb_num: 185_477_390_742_217_875_034_231,
    soundness_bits: CERTIFIED_SOUNDNESS_BITS,
    comparison_peak_num: 3_838_050_304,
    comparison_peak_den: 250_000,
    honest_tiers: &[
        HonestCapTier {
            abort_bits: 40,
            moment_order: 94,
            mult_num: 523_586_699_915_463,
        },
        HonestCapTier {
            abort_bits: 64,
            moment_order: 122,
            mult_num: 611_204_572_694_875,
        },
        HonestCapTier {
            abort_bits: 80,
            moment_order: 138,
            mult_num: 665_677_206_872_828,
        },
        HonestCapTier {
            abort_bits: 128,
            moment_order: 181,
            mult_num: 820_127_480_862_310,
        },
        HonestCapTier {
            abort_bits: 129,
            moment_order: 182,
            mult_num: 823_257_323_484_168,
        },
    ],
};
