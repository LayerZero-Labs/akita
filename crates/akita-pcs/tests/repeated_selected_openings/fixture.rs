use akita_cpu_backend::native_root::{CpuSelectedSetup, CpuSelectedSource};
use akita_params::selected_magnetar::{
    SelectedSetupContext, NORMATIVE_DESCRIPTOR_BYTES, SELECTED_SETUP_SUITE,
};
use akita_types::binary_source::SelectedSetupMaterial;
use jolt_transcript::full_prefix::{FullPrefix, TranscriptLimits};

pub(super) struct Fixture {
    pub(super) material: SelectedSetupMaterial,
    pub(super) source: CpuSelectedSource,
    pub(super) setup: CpuSelectedSetup,
    pub(super) header: Vec<u8>,
    pub(super) root: [u8; 2048],
}
impl Fixture {
    pub(super) fn new() -> Self {
        let started = std::time::Instant::now();
        let material = SelectedSetupMaterial::new(
            SelectedSetupContext::new(SELECTED_SETUP_SUITE, NORMATIVE_DESCRIPTOR_BYTES, [0; 32])
                .unwrap()
                .register()
                .unwrap(),
        );
        let registration_ms = started.elapsed().as_millis();
        let source_start = std::time::Instant::now();
        // Full2^22-carrier source, with a nonzero nonsymmetric polynomial word.
        let mut carriers = vec![0u128; 1 << 22];
        carriers[0] = 2; // G has exactly bit1 set; no source domain is shortened.
        let source = CpuSelectedSource::commit(material.clone(), carriers).unwrap();
        let source_ms = source_start.elapsed().as_millis();
        let setup_start = std::time::Instant::now();
        let setup = CpuSelectedSetup::prepare(material.clone()).unwrap();
        let mut header = include_bytes!(
            "../../../../specs/magnetar-selected/transcript-vectors/trusted-headers/header-0.bin"
        )
        .to_vec();
        let end = header.len();
        header[end - 4096..].copy_from_slice(setup.setup_commitment_bytes());
        let root = source.commitment_bytes();
        println!(
            "repeated-openings-cold-registration-ms:{registration_ms}; source-commit-ms:{source_ms}; setup-ms:{}",
            setup_start.elapsed().as_millis()
        );
        let metadata: serde_json::Value =
            serde_json::from_str(include_str!("frontend-shapes.json")).unwrap();
        println!(
            "repeated-openings-fixed-identities:{}",
            serde_json::json!({
                "geometry": metadata["geometry"], "catalog_id": metadata["catalog_id"],
                "setup_id": metadata["setup_id"], "layout_id": metadata["layout_id"],
                "certificate_bundle_sha256": metadata["certificate_bundle_sha256"],
                "catalog_artifact_sha256": metadata["source_sha256"],
                "source_hashes": metadata["source_hashes"]
            })
        );
        println!("repeated-openings-pins:akita-runtime-base=eed92e6df36ce8f288ceee5f0d1735116dd7e8e5;jolt=84710fe27b8476c4621ac460d39fd8cfb0a5e8fa;transcript=Keccak;keccak256-digests=OFF;production-admission=false;synthetic-application=true");
        Self {
            material,
            source,
            setup,
            header,
            root,
        }
    }
    pub(super) fn prefix(&self) -> FullPrefix {
        FullPrefix::new(
            SELECTED_SETUP_SUITE,
            &self.header,
            &self.root,
            TranscriptLimits {
                max_payload_bytes: 1 << 20,
                max_input_bytes: 1 << 24,
                max_raw_tape_bytes: 1 << 24,
            },
        )
        .unwrap()
    }
}
