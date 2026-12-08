use super::*;

/// Falcon base standard deviation `σ_0 = 1.55`.
pub const BASE_SIGMA_155: f64 = 1.55;

/// Minimum supported standard deviation for [`sample_gaussian_i32_vec`].
pub const MIN_GAUSSIAN_SIGMA: f64 = BASE_SIGMA_155;

/// Maximum supported standard deviation for `i32` Gaussian samples (`2^28`).
pub const MAX_GAUSSIAN_SIGMA: f64 = (1u64 << 28) as f64;

/// Default Rayon chunk size for parallel Gaussian sampling (`16,384` samples).
const SAMPLE_CHUNK_LEN: usize = 1 << 14;
/// 128-bit CDT for the half-Gaussian `D^+_{1.55}` (`CDF[z] = round(2^128 * Pr[X > z])`).
const CDF_155: [u128; 20] = [
    0x9731fa96ce33beaa95f28503ccbda2bd,
    0x4214fc88358f5c62562d6660c3b9627a,
    0x147e977a5722be70c3cb084413c6ee77,
    0x04640a0062b029f1f7674972e3a73e45,
    0x00a394528f410338ff27d65380a14596,
    0x0010001e4da95f7f3594a26e72c04c13,
    0x00010b80b7d8b376c18e52feafb788e6,
    0x00000b9d275b606fc6c1975553efed8f,
    0x0000005593dd7d688ec1eaed32a05634,
    0x00000001a14ef4311fbfda53c04cc460,
    0x0000000005411dc0f7a28b70dbd116df,
    0x00000000000b2fbfa8f5ea4ddcbbfb6d,
    0x0000000000000fb8fabc64e100b39745,
    0x000000000000000e9561792db7c6525f,
    0x000000000000000008ecd7725eb87a20,
    0x000000000000000000039a7e0798ac30,
    0x0000000000000000000000f5afb9e664,
    0x0000000000000000000000002b29083d,
    0x00000000000000000000000000050040,
    0x00000000000000000000000000000062,
];

/// 128-bit CDT for the half-Gaussian `D^+_{3.10}` (272-bit coset smoothing).
const CDF_310: [u128; 41] = [
    0xc59f6fed948999df80343392656c2459,
    0x8e348bb4d9b05d96915fa7c04a45af4d,
    0x5ecbe1984caf69deeee5cdd0e4217f49,
    0x3a3f4000b22eac3dba82366eac165ee7,
    0x20dabc3d086ee5ae7d52aa9913d9c57e,
    0x10f4d51b1b0dbdcf13ce293b1cd56d05,
    0x07fc88996effc570b5cdeab746ad3d65,
    0x036cf81d9b2bce2ad06c20e6f9b8e34e,
    0x0155fc0a2edb4e0e1c437068c32d06b2,
    0x007913cadb93b50fc24072a24642e417,
    0x0026dfe11cabb544421814904209cd8f,
    0x000b4f0638db463d0b8bf871057e08a1,
    0x0002fa7377858b49966738c2407ee91c,
    0x0000b5ae22e0137ec2660f1b9bc5be8e,
    0x00002725d59c2a5b4fab1125d28f3328,
    0x0000079fe38084a36a33bac86cf3ebb7,
    0x000001577b9ad947c8ae440f768e1fd6,
    0x00000036986825be190c3f629c3aabdd,
    0x00000007d5f941614274c443cefdc2c4,
    0x0000000103e9f7450fcd30bdc249aecf,
    0x000000001e6568222b50fc1f494f2be0,
    0x00000000033534f22e76ba754fff049f,
    0x00000000004e322c769567a37726a6e3,
    0x000000000006b7a076556de7e0137046,
    0x00000000000085402d05e83e1f18e1fd,
    0x000000000000095019398ba1e1d1c611,
    0x000000000000009645a0b0840de29aee,
    0x00000000000000088aa1041e2bd3c214,
    0x00000000000000007012e124d38a30cd,
    0x0000000000000000052deabf0228b648,
    0x000000000000000000373f32532601bb,
    0x00000000000000000002134b788924c8,
    0x0000000000000000000011fe2d2fa6d5,
    0x00000000000000000000008ca0372281,
    0x000000000000000000000003dec58634,
    0x000000000000000000000000189455e1,
    0x000000000000000000000000008cb5fc,
    0x0000000000000000000000000002d617,
    0x00000000000000000000000000000d31,
    0x00000000000000000000000000000037,
    0x00000000000000000000000000000001,
];

/// 128-bit CDT for the half-Gaussian `D^+_{4.40}`.
const CDF_440: [u128; 58] = [
    0xd56fd0a82395f84713ab1c5f18ba7f7d,
    0xabf56fe1fcf80a95206c0ead6f84f425,
    0x8592b335702b4d4166fb94301e65eda0,
    0x63d665671333dd60138f42273dc1fa35,
    0x47ae68faf49a71cd50a436bf0c3f6edf,
    0x315d5e535215bdfa15d066cea3aa9665,
    0x20912c17640182de9af6a7b4fc36dbb6,
    0x148f5d80b55f3dc5c8e4767a4f268850,
    0x0c68cc55ef3b5e022d1c3781665a40d0,
    0x0727b1f936666d726dd988ac304db646,
    0x03f03a71773383d7d6b3b6289121595a,
    0x02117bbc257d5ba4636ac19fea6dee7b,
    0x010929ddaf69c5a212dee50216da5d16,
    0x007e9395664469ad63211036a0502a0d,
    0x003992348e8620eaa6012a7a7e0a8403,
    0x0018f10beeceedfa458fa4d335fbb389,
    0x000a4a0e624d7a0e1e72142a1a526d81,
    0x00040a776854ac60d788240e2b18ebd3,
    0x000182ab7670906e3e2c2d398aa00163,
    0x00008988af3e83f28eb01eb094f34304,
    0x00002e8ad74e67df9fba753d4adc3b8b,
    0x00000efb8b6777d2ea7aa124c553fcfd,
    0x000004965eb3b9a1c91b6564d6cdfb29,
    0x00000155f419f1492ea34b260707c690,
    0x0000005eae69c7e6ff6a9913029da966,
    0x00000018ed0be05c2c40d92400341b8d,
    0x000000063d17b0fab56c68aab2960656,
    0x000000017bffbb341ae4f9b47b587bc0,
    0x0000000055f1adf147178020c83361d8,
    0x000000001279c654a455969d26829904,
    0x0000000003c661d0f32d3d4b3e78cdb1,
    0x0000000000bba73b71e60dd75a8879b6,
    0x000000000022a1025ed93c9068e008f0,
    0x000000000006129851016ede346f65e7,
    0x000000000001030ded9fd8b7e9d969e0,
    0x0000000000002904ce03d3ab377ad991,
    0x000000000000062bd98602dc7107c7f9,
    0x00000000000000e1d650b31162193fdd,
    0x000000000000001eac218a6cbae058b9,
    0x0000000000000003f535a4b952279c48,
    0x00000000000000007c35e90db9102879,
    0x00000000000000000e7758dbb5ddbe59,
    0x00000000000000000199bf63365217b5,
    0x0000000000000000002b116a5d562ef3,
    0x000000000000000000044ce20b5dc9d3,
    0x00000000000000000000686bb3a8cba4,
    0x0000000000000000000009689810f696,
    0x0000000000000000000000ce26954925,
    0x000000000000000000000010c2a77dc8,
    0x0000000000000000000000014b5ad845,
    0x000000000000000000000000184e8c84,
    0x00000000000000000000000001b192de,
    0x000000000000000000000000001cb204,
    0x0000000000000000000000000001cdcc,
    0x00000000000000000000000000001b93,
    0x00000000000000000000000000000190,
    0x00000000000000000000000000000016,
    0x00000000000000000000000000000001,
];

/// 128-bit CDT for the half-Gaussian `D^+_{6.20}`.
const CDF_620: [u128; 81] = [
    0xe10bfa6a6c0ad54ed29db208f6383170,
    0xc27e5be3a0e2ea6852f776c7db36c69b,
    0xa51c1351da8b902be3153e85b30c4493,
    0x899371f190187e21e3e6ac3608d07bb5,
    0x70703fb4baffdf600d9341067a52730e,
    0x5a13f805c2b9eeb6af73d26e48013991,
    0x46b2d2c87cca887c0c24f5b3985d906c,
    0x36557d1330c3c2a26e76c9c32bafffd0,
    0x28debc3e479b2b44c93ca6c37daf1746,
    0x1e13c2068207f2ebe782b9e54339b394,
    0x15a5c851c7ec9ab8c939d76296bb85de,
    0x0f3b9d3b7e12d09dcb52c997a95ccfb8,
    0x0a7a0d861acedd9aa7a8ac3aaaa0fa0e,
    0x070a7ddb09f1a6f57bf1a47c4854052d,
    0x049f6aa5b3d067bcf0193e95aade496f,
    0x02f6df6d7e7830c3fb308b9348b09cc5,
    0x01db35843b2232e5744d7f84c12cbe9a,
    0x01228b01f0d6aa602c6523aea7f56f8b,
    0x00ad696fe0c4673c41601e543c773f23,
    0x006506677d55b0e9e57b24383059c7da,
    0x0039705673549529eb3796f03710a9e9,
    0x001fde45e89292fbbf79d05f0c79cade,
    0x001140886259967193fa8cc915d21d49,
    0x00091caba2747b92a9cc19c4bccb4e58,
    0x0004b1ebc2864fc24e1e46254ae2724e,
    0x00025c1b783d3ca6c23ebb8d09f486d5,
    0x0001282a9fbfb0069b765792af22e843,
    0x00008d9dac067dac2f85b30cd67e013a,
    0x0000420a8fdfa6495aaf0d97b0ae79e0,
    0x00001e08d73828733ead97cf20f9d2be,
    0x00000d51ee7bd36bc8342565b307de33,
    0x000005c2a5ef90a664025f4f63f2bea5,
    0x0000026dd3a7f9462bed39f13ae58b92,
    0x000000ffaa1b3f12ea07e7b99fabac9e,
    0x000000667d0232a7f579d24b8bd3472c,
    0x000000280e498d543f2ff510f821a630,
    0x0000000f433b45c11aa0135e2bae8780,
    0x00000005ab6a3ca8296243e362ba2be5,
    0x000000020d9b0dc3f3ba96ae531f05b8,
    0x00000000b98cf861824c10c80eb78977,
    0x000000003fda9cc802a566cf21fce7f2,
    0x00000000156b9852a7313df6d48ba2f9,
    0x0000000007011a98997b5bb88ad6cc27,
    0x00000000023b87966c8ef22ab022d835,
    0x0000000000b1908f0f52642ec08ab77a,
    0x000000000035c575c9ae88be7554f1cc,
    0x00000000000fdf10186684fd29f6efa9,
    0x00000000000490e6a579838cf5d8011f,
    0x00000000000147c2a513c2455253fccb,
    0x000000000000599300b2b9622af5c2df,
    0x00000000000017dbe5564ffb6328ab1f,
    0x00000000000006319c12f73f7567e130,
    0x00000000000001912c3ff543a89c4f07,
    0x0000000000000062ebfd677297bc7b8d,
    0x0000000000000017c5bcbee8e67c52b1,
    0x0000000000000005914fefa13e8649d6,
    0x0000000000000001455354efb44668ee,
    0x0000000000000000485da42ff78c32c8,
    0x00000000000000000faffaa1217f6682,
    0x000000000000000003506a78f2ef5270,
    0x000000000000000000aeabde2dd530ce,
    0x000000000000000000230b882812d87f,
    0x00000000000000000006da1fb71f877a,
    0x000000000000000000014e39b4b554d0,
    0x000000000000000000003e0ef91be70b,
    0x000000000000000000000b3aa238960e,
    0x0000000000000000000001fadff41a91,
    0x0000000000000000000000571850c12e,
    0x00000000000000000000000e955647f6,
    0x0000000000000000000000026128a9e3,
    0x00000000000000000000000060db61d2,
    0x0000000000000000000000000f01cf2d,
    0x00000000000000000000000002440c19,
    0x000000000000000000000000005556fb,
    0x000000000000000000000000000c3c1e,
    0x0000000000000000000000000001b590,
    0x00000000000000000000000000003b91,
    0x000000000000000000000000000007e7,
    0x00000000000000000000000000000105,
    0x00000000000000000000000000000021,
    0x00000000000000000000000000000004,
];
/// Constant-time full-table scan over a 128-bit CDT.
#[inline]
fn sample_cdt_ct(table: &[u128], rng: &mut impl RngCore) -> u32 {
    let u = u128::from(rng.next_u64()) | (u128::from(rng.next_u64()) << 64);
    let mut z = 0u32;
    for &entry in table {
        z += ct_lt_u128(u, entry);
    }
    z
}

/// Precomputed public sampler parameters for a target `sigma >= 1.55`.
#[derive(Clone, Copy, Debug)]
struct SamplerPlan {
    /// Power-of-two coset shift `m >= 0` (`S = 2^m`).
    shift_m: u32,
    /// Proposal CDT table (`CDF_155`, `CDF_310`, `CDF_440`, or `CDF_620`).
    table: &'static [u128],
    /// `ceil(2^64 / (2 * sigma_base^2))` in Q64 (always `< 2^62`).
    inv_2sigma_base_sq_q64: u64,
    /// `floor(2^64 / (2 * sigma_prop^2))` in Q64 (always `< 2^62`).
    inv_2sigma_prop_sq_q64: u64,
}

impl SamplerPlan {
    fn for_sigma(sigma: f64) -> Result<Self, WhiteoutProverError> {
        if !sigma.is_finite() || sigma < MIN_GAUSSIAN_SIGMA || sigma > MAX_GAUSSIAN_SIGMA {
            return Err(WhiteoutProverError::InvalidParameters(format!(
                "gaussian sigma {sigma} must be finite and in [{MIN_GAUSSIAN_SIGMA}, {MAX_GAUSSIAN_SIGMA}]"
            )));
        }

        // For sigma < 3.10: no coset shift (m = 0, exact centered discrete Gaussian).
        // For sigma >= 3.10: pick m = floor(log2(sigma / 3.10)) so sigma_base = sigma / 2^m
        // lies in [3.10, 6.20), guaranteeing >= 272 bits of coset smoothing.
        let (shift_m, sigma_base, sigma_prop, table): (u32, f64, f64, &'static [u128]) =
            if sigma < 3.10 {
                if (sigma - 1.55).abs() <= 1e-12 {
                    (0, 1.55, 1.55, &CDF_155)
                } else {
                    (0, sigma, 3.10, &CDF_310)
                }
            } else {
                let ratio = sigma / 3.10;
                let mut m = ratio.log2().floor().max(0.0) as u32;
                let mut base = sigma / (1u64 << m) as f64;
                // Handle floating-point boundary rounding around powers of two.
                while base >= 6.20 {
                    m += 1;
                    base = sigma / (1u64 << m) as f64;
                }
                while m > 0 && base < 3.10 - 1e-12 {
                    m -= 1;
                    base = sigma / (1u64 << m) as f64;
                }
                if base <= 3.10 + 1e-12 {
                    (m, base.min(3.10), 3.10, &CDF_310)
                } else if base <= 4.40 {
                    (m, base, 4.40, &CDF_440)
                } else {
                    (m, base, 6.20, &CDF_620)
                }
            };

        let scale64 = (1u128 << 64) as f64;
        let inv_base = (scale64 / (2.0 * sigma_base * sigma_base)).ceil() as u64;
        let inv_prop = (scale64 / (2.0 * sigma_prop * sigma_prop)).floor() as u64;
        debug_assert!(inv_base >= inv_prop);

        Ok(Self {
            shift_m,
            table,
            inv_2sigma_base_sq_q64: inv_base,
            inv_2sigma_prop_sq_q64: inv_prop,
        })
    }

    /// Sample one `i32` from `D_sigma` in constant time per rejection trial.
    #[inline]
    fn sample_one(&self, rng: &mut impl RngCore, bit_buf: &mut u64, bit_pos: &mut u32) -> i32 {
        let m = self.shift_m;
        let u: u32 = if m == 0 {
            0
        } else {
            let mask = (1u32 << m) - 1;
            rng.next_u32() & mask
        };
        // Exact representation of c = u / 2^m in Q32 (m <= 28 < 32).
        let c_q32: u64 = if m == 0 { 0 } else { u64::from(u) << (32 - m) };

        loop {
            if *bit_pos >= 64 {
                *bit_buf = rng.next_u64();
                *bit_pos = 0;
            }
            let b = (*bit_buf & 1) as u32;
            *bit_buf >>= 1;
            *bit_pos += 1;

            let k_raw = sample_cdt_ct(self.table, rng);
            // Branchless bimodal fold:
            //   b = 0 => k_out = -k_raw (<= 0), |k_out - c| = k_raw + c
            //   b = 1 => k_out = k_raw + 1 (>= 1), |k_out - c| = k_raw + (1 - c)
            let b_mask_i32 = 0i32.wrapping_sub(b as i32);
            let k_out = (b_mask_i32 & (2 * k_raw as i32)) - (k_raw as i32) + (b as i32);

            let b_mask_u64 = 0u64.wrapping_sub(u64::from(b));
            let one_minus_c = (1u64 << 32) - c_q32;
            let frac_q32 = c_q32 ^ ((c_q32 ^ one_minus_c) & b_mask_u64);
            let dist_q32 = (u64::from(k_raw) << 32) + frac_q32;
            let dist_sq_q64 = u128::from(dist_q32) * u128::from(dist_q32);

            let term1 = mul_u128_u64_shr64(dist_sq_q64, self.inv_2sigma_base_sq_q64);
            let term2 =
                u128::from(k_raw) * u128::from(k_raw) * u128::from(self.inv_2sigma_prop_sq_q64);
            let under = ct_lt_u128(term1, term2);
            let x_q64 = ct_select_u128(under, 0, term1.wrapping_sub(term2));

            if ber_exp_ct(x_q64, rng) == 1 {
                let val = (i64::from(k_out) << m) - i64::from(u);
                if val >= i64::from(i32::MIN) && val <= i64::from(i32::MAX) {
                    return val as i32;
                }
            }
        }
    }
}

/// Sample `len` independent coordinates from the centered discrete Gaussian `D_sigma`
/// over `Z`, returning `Vec<i32>`.
///
/// Supports any `sigma` in `[1.55, 2^28]`, including exact power-of-two multiples
/// `1.55 * 2^k` (for `k >= 1`, `sigma / 2^{k-1} = 3.10` hits the 41-entry L1-resident
/// `CDF_310` table with 88.6% acceptance and >272 bits of coset smoothing).
///
/// Independent 32-byte per-chunk seeds are drawn sequentially from `rng` first,
/// and all chunk sampling runs in parallel inside [`akita_constant_time::run_secret`].
///
/// # Errors
///
/// Returns [`WhiteoutProverError::InvalidParameters`] if `sigma` is out of range, or
/// [`WhiteoutProverError::SecretPool`] if the constant-time worker pool fails to start.
pub fn sample_gaussian_i32_vec<R: RngCore + CryptoRng>(
    len: usize,
    sigma: f64,
    rng: &mut R,
) -> Result<Vec<i32>, WhiteoutProverError> {
    let plan = SamplerPlan::for_sigma(sigma)?;
    if len == 0 {
        return Ok(Vec::new());
    }

    let num_chunks = len.div_ceil(SAMPLE_CHUNK_LEN);
    let mut chunk_seeds = Vec::with_capacity(num_chunks);
    for _ in 0..num_chunks {
        let mut seed = [0u8; 32];
        rng.fill_bytes(&mut seed);
        chunk_seeds.push(seed);
    }

    run_secret(move || {
        let mut out = vec![0i32; len];
        #[cfg(feature = "parallel")]
        {
            out.par_chunks_mut(SAMPLE_CHUNK_LEN)
                .zip(chunk_seeds.par_iter())
                .for_each(|(chunk, seed)| {
                    let mut local_rng = ChaCha20Rng::from_seed(*seed);
                    let mut bit_buf = 0u64;
                    let mut bit_pos = 64u32;
                    for slot in chunk.iter_mut() {
                        *slot = plan.sample_one(&mut local_rng, &mut bit_buf, &mut bit_pos);
                    }
                });
        }
        #[cfg(not(feature = "parallel"))]
        {
            for (chunk, seed) in out.chunks_mut(SAMPLE_CHUNK_LEN).zip(chunk_seeds.iter()) {
                let mut local_rng = ChaCha20Rng::from_seed(*seed);
                let mut bit_buf = 0u64;
                let mut bit_pos = 64u32;
                for slot in chunk.iter_mut() {
                    *slot = plan.sample_one(&mut local_rng, &mut bit_buf, &mut bit_pos);
                }
            }
        }
        out
    })
    .map_err(|err| WhiteoutProverError::SecretPool(err.to_string()))
}
