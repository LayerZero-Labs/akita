use akita_types::PairedFieldPages;
use jolt_field::{CanonicalEncoding, Field, MulBaseUnreduced, Zero};

/// The caller has validated the power table and computed one weight per
/// complete ring in at most two page-aligned pages.
pub(super) fn contract<F, E, const D: usize>(
    generator: &PairedFieldPages<F>,
    first_page: usize,
    rings_per_page: usize,
    powers: &[E],
    weights: &[E],
) -> E
where
    F: Field + CanonicalEncoding,
    E: MulBaseUnreduced<F>,
{
    let first = weights.len().min(rings_per_page);
    let pages = [
        (first_page, first * D),
        (first_page + 1, (weights.len() - first) * D),
    ];
    let mut dots = [E::Product::zero(), E::Product::zero()];
    let mut live = [false; 2];
    let mut sum = E::zero();
    generator.visit(pages, |lane, index, value| {
        // Rejection advances neither the coefficient nor its power.
        let col = index % D;
        let ring = lane * rings_per_page + index / D;
        if col == 0 {
            live[lane] = !weights[ring].is_zero();
        }
        if !live[lane] {
            return;
        }
        dots[lane] += powers[col].mul_base_unreduced(value);
        if col + 1 == D {
            let dot = std::mem::replace(&mut dots[lane], E::Product::zero());
            sum += weights[ring] * E::reduce_product(dot);
        }
    });
    sum
}

#[cfg(test)]
mod tests {
    use super::*;
    use jolt_field::{Ext2, ExtField, Prime64Offset59, Ring};

    #[test]
    fn streamed_pair_contracts_the_same_rows_as_the_materialized_oracle() {
        type F = Prime64Offset59;
        type E = Ext2<F>;
        const D: usize = 64;
        let seed = akita_types::AkitaSetupSeed::shake256_paged_v1([0x35; 32]);
        let sha3 = std::arch::is_aarch64_feature_detected!("sha3");
        if std::env::var_os("AKITA_REQUIRE_AARCH64_SHA3").is_some() {
            assert!(
                sha3,
                "AArch64 SHA3 feature is required by AKITA_REQUIRE_AARCH64_SHA3"
            );
        }
        if std::env::var_os("AKITA_REQUIRE_NO_AARCH64_SHA3").is_some() {
            assert!(
                !sha3,
                "AArch64 SHA3 feature must be absent under AKITA_REQUIRE_NO_AARCH64_SHA3"
            );
        }
        if !sha3 {
            return;
        }
        let generator = PairedFieldPages::<F>::new(&seed).unwrap();
        let page_size = seed.derivation.page_field_elements();
        let rings_per_page = page_size / D;
        let powers = akita_algebra::ring::scalar_powers(E::new(F::from_u64(5), F::from_u64(7)), D);
        for rings in [1, rings_per_page, rings_per_page + 1, 2 * rings_per_page] {
            let weights = (0..rings)
                .map(|i| {
                    if i % 5 == 2 {
                        E::zero()
                    } else {
                        E::from_u64((i + 1) as u64)
                    }
                })
                .collect::<Vec<_>>();
            let mut stored = vec![F::zero(); rings * D];
            akita_types::derive_public_matrix_range(255 * page_size, &mut stored, &seed).unwrap();
            let expected = stored
                .chunks_exact(D)
                .zip(&weights)
                .fold(E::zero(), |acc, (row, w)| {
                    let dot = row
                        .iter()
                        .zip(&powers)
                        .fold(E::zero(), |s, (&x, &p)| s + E::lift_base(x) * p);
                    acc + *w * dot
                });
            assert_eq!(
                contract::<F, E, D>(&generator, 255, rings_per_page, &powers, &weights),
                expected
            );
        }
    }
}
