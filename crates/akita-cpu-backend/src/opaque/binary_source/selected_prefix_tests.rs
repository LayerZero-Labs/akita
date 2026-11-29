//! Actual retained-source math tests, not a complete selected PCS provider.
use crate::native_root::CpuSelectedSetup;
use akita_error::AkitaError;
use akita_params::selected_magnetar::{
    MatrixPosition, SelectedCopy, SelectedSetupContext, NORMATIVE_DESCRIPTOR_BYTES,
    SELECTED_SETUP_SUITE,
};
use akita_sumcheck::SumcheckKernel;
use akita_transcript::full_prefix::{BackendQuery, BorrowedPcsChannel, ChallengeTape};
use akita_types::binary_source::{SelectedRootLayout, SelectedSetupMaterial};
use jolt_field::{Prime128Offset275 as P, Ring};

/// A context-only fixture emits no query/proof and cannot replace the real
/// enclosing driver. Header bytes were produced by the actual the copy driver encoder.
pub(in crate::opaque::binary_source) struct Context {
    pub(in crate::opaque::binary_source) header: Vec<u8>,
    pub(in crate::opaque::binary_source) root: [u8; 2048],
    pub(in crate::opaque::binary_source) role: u32,
    pub(in crate::opaque::binary_source) copy: u8,
}
impl BorrowedPcsChannel for Context {
    fn copy_id(&self) -> u8 {
        self.copy
    }
    fn suite(&self) -> &[u8] {
        SELECTED_SETUP_SUITE
    }
    fn header(&self) -> &[u8] {
        &self.header
    }
    fn root_commitment(&self) -> &[u8] {
        &self.root
    }
    fn next_role(&self) -> Result<u32, AkitaError> {
        Ok(self.role)
    }
    fn absorb(&mut self, _: u32, _: &[u8]) -> Result<(), AkitaError> {
        Err(AkitaError::InvalidProof)
    }
    fn backend<R>(
        &mut self,
        _: BackendQuery,
        _: Option<u64>,
        _: impl FnOnce(&mut ChallengeTape) -> Result<R, AkitaError>,
    ) -> Result<(u64, R), AkitaError> {
        Err(AkitaError::InvalidProof)
    }
    fn carrier_b162(
        &mut self,
        _: u32,
        _: usize,
        _: Option<u64>,
    ) -> Result<(u64, Vec<[u8; 21]>), AkitaError> {
        Err(AkitaError::InvalidProof)
    }
}

#[test]
fn actual_retained_prefix_product_keeps_zero_factor_endpoint_and_cap_owner() {
    let material = SelectedSetupMaterial::new(
        SelectedSetupContext::new(SELECTED_SETUP_SUITE, NORMATIVE_DESCRIPTOR_BYTES, [0; 32])
            .unwrap()
            .register()
            .unwrap(),
    );
    let setup = CpuSelectedSetup::prepare(material.clone()).unwrap();
    let layout = SelectedRootLayout::new(material.clone()).unwrap();
    let mut header = include_bytes!(
        "../../../../../specs/magnetar-selected/transcript-vectors/trusted-headers/header-0.bin"
    )
    .to_vec();
    let end = header.len();
    header[end - 4096..].copy_from_slice(setup.setup_commitment_bytes());
    let mut context = Context {
        header,
        root: [0; 2048],
        role: 493,
        copy: 1,
    };
    let source =
        crate::native_root::CpuSelectedSource::commit(material.clone(), vec![0; 1 << 22]).unwrap();
    context.root = source.commitment_bytes();
    let proof = setup.begin_opening(&source, &context).unwrap();
    context.role = 547;
    let mut entry = [0; 648];
    material
        .matrix(SelectedCopy::Protected, MatrixPosition::RootA)
        .unwrap()
        .typed_entry(0, 0)
        .unwrap()
        .fill_q28(&mut entry)
        .unwrap();
    let first = if entry[0] > 268_433_353 / 2 {
        i128::from(entry[0]) - 268_433_353
    } else {
        i128::from(entry[0])
    };
    for nonzero in [false, true] {
        let mut rho = vec![[P::from_u64(0); 648]; 6];
        if nonzero {
            rho[0][0] = P::from_u64(1);
        }
        let mut session = proof
            .begin_prefix_product(
                &layout,
                &rho,
                &[P::from_u64(0); 25],
                P::from_u64(0),
                [[P::from_u64(0); 2]; 2],
                &context,
            )
            .unwrap();
        assert!(session.material().same_material(&material));
        assert!(session.setup_prefix_evaluation().is_err());
        assert_eq!(session.num_rounds(), 26);
        assert_eq!(session.degree_bound(), 2);
        let mut claim = session.input_claim();
        assert_eq!(
            claim,
            if nonzero {
                P::from_i128(first)
            } else {
                P::from_u64(0)
            }
        );
        for round in 0..26 {
            let p = session.round_polynomial(round, claim).unwrap();
            assert_eq!(
                p.evaluate(P::from_u64(0)) + p.evaluate(P::from_u64(1)),
                claim
            );
            claim = p.evaluate(P::from_u64(0));
            session.bind_challenge(round, P::from_u64(0)).unwrap();
        }
        session.finish().unwrap();
        assert_eq!(
            session.setup_prefix_evaluation().unwrap(),
            P::from_i128(first)
        );
        assert_eq!(
            claim,
            if nonzero {
                P::from_i128(first)
            } else {
                P::from_u64(0)
            }
        );
    }
    let rho = vec![[P::from_u64(0); 648]; 6];
    let foreign =
        SelectedRootLayout::new(SelectedSetupMaterial::new(material.registration().clone()))
            .unwrap();
    assert!(proof
        .begin_prefix_product(
            &foreign,
            &rho,
            &[P::from_u64(0); 25],
            P::from_u64(0),
            [[P::from_u64(0); 2]; 2],
            &context
        )
        .is_err());
    context.role = 546;
    assert!(proof
        .begin_prefix_product(
            &layout,
            &rho,
            &[P::from_u64(0); 25],
            P::from_u64(0),
            [[P::from_u64(0); 2]; 2],
            &context
        )
        .is_err());
    context.role = 547;
    context.header[end - 1] ^= 1;
    assert!(proof
        .begin_prefix_product(
            &layout,
            &rho,
            &[P::from_u64(0); 25],
            P::from_u64(0),
            [[P::from_u64(0); 2]; 2],
            &context
        )
        .is_err());
    context.header[end - 1] ^= 1;
    let mut pending = proof
        .begin_prefix_product(
            &layout,
            &rho,
            &[P::from_u64(0); 25],
            P::from_u64(0),
            [[P::from_u64(0); 2]; 2],
            &context,
        )
        .unwrap();
    use akita_prover::backend::ProofScopeConsumer;
    setup.backend.finish_scope(&proof.session).unwrap();
    assert!(pending.round_polynomial(0, P::from_u64(0)).is_err());
    assert!(pending.bind_challenge(0, P::from_u64(0)).is_err());
    assert!(pending.finish().is_err());
    assert!(pending.setup_prefix_evaluation().is_err());
}
