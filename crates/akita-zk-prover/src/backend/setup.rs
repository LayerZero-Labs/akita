use super::*;
use akita_zk_common::pad_commit::matrix::PadMatrixImpl;
use akita_zk_common::sigma::anchor::matrix::AnchorMatrixImpl;
use akita_zk_common::TwoLevelBinaryCompression;

/// Prepare the public CRT-NTT matrices before starting a proof.
pub fn prepare_prover<
    F: Field + CanonicalEncoding,
    E: jolt_field::ExtField<F>,
    Pcs,
    const D: usize,
    const D1: usize,
    const D2: usize,
    const N: usize,
>(
    setup: &ProfileSetup<F, E, Pcs, D, D1, D2, N>,
) {
    fn prepare_compression<
        F: Field + CanonicalEncoding,
        const D1: usize,
        const D2: usize,
        const N: usize,
    >(
        compression: &TwoLevelBinaryCompression<F, D1, D2, N>,
    ) {
        compression.k1_ntt();
        compression.k2_ntt();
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
    let anchor = setup.anchor_setup();
    let prepare_pad = || {
        prepare_matrices!(pad.matrix(), PadMatrixImpl, |m| {
            m.a_p_ntt();
            m.a_extra_ntt();
        });
        prepare_compression(pad.compression());
    };
    let prepare_first = || {
        first.a_d_ntt();
        prepare_compression(first.compression());
    };
    let prepare_anchor = || {
        if let Some(anchor) = anchor {
            prepare_matrices!(anchor.matrix(), AnchorMatrixImpl, |m| {
                m.prepared(false);
                m.prepared(true);
            });
            prepare_compression(anchor.u_a_compression());
        }
    };
    #[cfg(feature = "parallel")]
    rayon::join(prepare_pad, || rayon::join(prepare_first, prepare_anchor));
    #[cfg(not(feature = "parallel"))]
    {
        prepare_pad();
        prepare_first();
        prepare_anchor();
    }
}
