use super::*;
use akita_error::AkitaError;
use akita_zk_common::pad_commit::matrix::PadMatrixImpl;
use akita_zk_common::TwoLevelBinaryCompression;

/// Prepare the public CRT-NTT matrices before starting a proof.
///
/// # Errors
///
/// Returns the first error from building a prepared matrix.
pub fn prepare_prover<
    F: Field + CanonicalEncoding,
    E: jolt_field::ExtField<F>,
    Pcs,
    const D: usize,
    const D1: usize,
    const D2: usize,
    const N: usize,
    const S: usize,
>(
    setup: &ProfileSetup<F, E, Pcs, D, D1, D2, N, S>,
) -> Result<(), AkitaError> {
    fn prepare_compression<
        F: Field + CanonicalEncoding,
        const D1: usize,
        const D2: usize,
        const N: usize,
    >(
        compression: &TwoLevelBinaryCompression<F, D1, D2, N>,
    ) -> Result<(), AkitaError> {
        compression.k1_ntt()?;
        compression.k2_ntt()?;
        Ok(())
    }
    macro_rules! prepare_matrices {
        ($matrix:expr, $variants:ident, |$m:ident| $body:block) => {
            match $matrix {
                $variants::D128($m) => $body,
                $variants::D256($m) => $body,
                $variants::D512($m) => $body,
            }
        };
    }

    let pad = setup.pad_setup();
    let first = setup.first_msg_setup();
    let residual = setup.residual_setup();
    let prepare_pad = || {
        prepare_matrices!(pad.matrix(), PadMatrixImpl, |m| {
            m.prepare_prefix()?;
            m.a_extra_ntt()?;
        });
        prepare_compression(pad.compression())
    };
    let prepare_first = || {
        first.a_fm_ntt()?;
        prepare_compression(first.compression())
    };
    let prepare_residual = || {
        residual.map_or(Ok(()), |residual| {
            prepare_compression(residual.u_res_compression())
        })
    };
    #[cfg(feature = "parallel")]
    let (pad, (first, residual)) =
        rayon::join(prepare_pad, || rayon::join(prepare_first, prepare_residual));
    #[cfg(not(feature = "parallel"))]
    let (pad, (first, residual)) = (prepare_pad(), (prepare_first(), prepare_residual()));
    pad.and(first).and(residual)
}
