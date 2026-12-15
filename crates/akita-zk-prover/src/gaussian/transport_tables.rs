//! Certified Q192 tables and two-prime CRT-NTT constants for candidate C1 (`TransportMod5`).

use super::cdt::CdtTable;
use super::fixed::U192;

/// Number of pairs $K = 14$ in the alternating series $G(u'; r')$ ($\varepsilon_{\mathsf{step}} < 2^{-172.98}$).
pub(crate) const TRANSPORT_SERIES_PAIRS: usize = 14;

/// $\lfloor \ln(2) \cdot 2^{192} \rfloor$ in little-endian 64-bit limbs.
pub(crate) const LN2_Q192: U192 = [
    0x40f3_4326_7298_b62d,
    0xc9e3_b398_03f2_f6af,
    0xb172_17f7_d1cf_79ab,
];

/// $1.0$ in Q2.190 fixed point ($2^{190}$).
pub(crate) const ONE_Q2_190: U192 = [0, 0, 1u64 << 62];

/// Certified 14-entry Q192 survival CDT for $|Y|$ where $Y \leftarrow D_{\mathbb{Z}, 0.9}$.
///
/// Entry `k - 1` holds $\lfloor 2^{192} \Pr[|Y| \ge k] \rfloor$ for $k = 1, \dots, 14$.
/// Tail past 14 is $4.256 \times 10^{-61} = 2^{-200.55}$.
/// Zero-rejection sampling: draw 192-bit `coin` and 1 sign bit `b`, set
/// `mag = D09_CDT.view().scalar(0, coin)`, and return `(if b == 1 { -mag } else { mag }) * 5`.
/// Because $+0 = -0 = 0$ already carries exact mass $1 - T_1 / 2^{192} = 1 / Z_{0.9}$,
/// every $k \ge 1$ receives exact mass $w_k / Z_{0.9}$ on each sign with zero restarts.
/// Total variation across 64 coordinates is $< 64 (14 \cdot 2^{-193} + 2^{-200.55}) < 2^{-183} < 2^{-182}$.
pub(super) const D09_CDT_ROWS: [U192; 14] = [
    [
        0xe3fc_984a_1b45_584d,
        0x1f5d_f39d_e768_d192,
        0x8e85_ea92_1950_487f,
    ], // k >= 1
    [
        0x0998_eeb1_05fd_44ab,
        0x7af5_85a8_2ce5_ded7,
        0x141a_3ff3_ea85_69e4,
    ], // k >= 2
    [
        0x7ccf_e2ed_596c_94dc,
        0x9b60_a6e8_dec7_68f3,
        0x00e3_9b43_d05c_e51a,
    ], // k >= 3
    [
        0x5079_1caf_7ddd_6519,
        0xd802_4084_e73b_b6b9,
        0x0002_fef3_0d6e_ca2b,
    ], // k >= 4
    [
        0xb786_6278_4e6c_98ac,
        0x7599_cbcf_0ed2_047a,
        0x0000_02f4_f49d_f2a0,
    ], // k >= 5
    [
        0x9bb7_36f0_fae3_80ab,
        0x8052_6db6_de7f_a908,
        0x0000_0000_d9cb_e830,
    ], // k >= 6
    [
        0xc00e_872f_8d01_777d,
        0xa913_48d1_49b0_5bc9,
        0x0000_0000_0012_3e5d,
    ], // k >= 7
    [
        0x8379_fff0_27d5_a50a,
        0xd87a_d6c9_49a7_0cad,
        0x0000_0000_0000_0071,
    ], // k >= 8
    [
        0xe8d3_4ef9_fd61_c977,
        0x00ce_b797_4074_a67b,
        0x0000_0000_0000_0000,
    ], // k >= 9
    [
        0x4410_648a_ae39_d213,
        0x0000_006d_36ae_2b8a,
        0x0000_0000_0000_0000,
    ], // k >= 10
    [
        0xfe2e_17d9_0f8b_55e1,
        0x0000_0000_0010_c9dc,
        0x0000_0000_0000_0000,
    ], // k >= 11
    [
        0xc03b_1690_1d1f_9199,
        0x0000_0000_0000_0000,
        0x0000_0000_0000_0000,
    ], // k >= 12
    [
        0x0000_0280_6c81_abe9,
        0x0000_0000_0000_0000,
        0x0000_0000_0000_0000,
    ], // k >= 13
    [
        0x0000_0000_0002_6ccb,
        0x0000_0000_0000_0000,
        0x0000_0000_0000_0000,
    ], // k >= 14
];

pub(super) static D09_CDT: CdtTable<14> = CdtTable::new(D09_CDT_ROWS);

/// Two 31-bit CRT-NTT primes $\equiv 1 \pmod{128}$ with product $P \approx 2^{62.00}$.
pub(super) const CRT_P1: u64 = 2_147_483_137; // 0x7ffffe01
pub(super) const CRT_P2: u64 = 2_147_479_937; // 0x7ffff181
pub(super) const CRT_PSI1: u64 = 1_024_629_013;
pub(super) const CRT_PSI1_INV: u64 = 1_352_271_828;
pub(super) const CRT_INV64_1: u64 = 2_113_928_713;
pub(super) const CRT_PSI2: u64 = 1_036_818_207;
pub(super) const CRT_PSI2_INV: u64 = 966_908_215;
pub(super) const CRT_INV64_2: u64 = 2_113_925_563;
pub(super) const CRT_P1_INV_MOD_P2: u64 = 85_228_110;
pub(super) const CRT_PRODUCT: u128 = (CRT_P1 as u128) * (CRT_P2 as u128);
pub(super) const CRT_HALF_PRODUCT: u128 = CRT_PRODUCT / 2;
