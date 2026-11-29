//! Frozen selected PCS contract input and the admission-registry seam.
//!
//! These vendored projections are derived from reviewed downstream inputs. They
//! are available without a downstream checkout or a frontend crate dependency.
//! the admission registry owns the exact position-bound registry; this module does not admit a
//! selected proof, implement a verifier, or select a security fallback.

/// SHA-256 of the complete reviewed source profile, before projection.
pub const SOURCE_PROFILE_SHA256: &str =
    "59440e7e11b9eb4a186dcc06565beb11e63014c7deee39aae4451f1bc9c96b37";
/// SHA-256 of the complete reviewed source descriptor, before projection.
pub const SOURCE_DESCRIPTOR_SHA256: &str =
    "337abe94b7c9dafbb813894cb9c2065b7de47f1b4f50ccec21da3a0b8cf1de5e";
/// Source and projection identities checked by the offline bundle validator.
pub const CONTRACT_MANIFEST_JSON: &str =
    include_str!("../../../specs/magnetar-selected/manifest.json");
/// Exact PCS descriptor tables, including all 601 ordered physical roles.
pub const PCS_DESCRIPTOR_JSON: &str =
    include_str!("../../../specs/magnetar-selected/descriptor-pcs.json");
/// Exact profile geometry, setup, codecs, response bounds and pricing summary.
pub const PCS_PROFILE_JSON: &str =
    include_str!("../../../specs/magnetar-selected/profile-pcs.json");

#[path = "binary_setup/selected.rs"]
mod selected_setup;
pub use selected_setup::{
    RegisteredSelectedSetup, SelectedEntryStream, SelectedSetupContext, SetupValidationSummary,
    NORMATIVE_DESCRIPTOR_BYTES, ORDINARY_PAGE_COEFFICIENTS, ORDINARY_SHARED_PREFIX_COEFFICIENTS,
    SELECTED_SETUP_SUITE, SETUP_GRAMMAR_VERSION,
};

use akita_error::AkitaError;
use sha3::{Digest, Sha3_256};

/// Registered trusted setup entropy fixed before adversary preprocessing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RegisteredSetupSeed([u8; 32]);
impl RegisteredSetupSeed {
    /// Validate the selected registered seed; no prover-chosen seed is admitted.
    pub fn from_bytes(seed: [u8; 32]) -> Result<Self, AkitaError> {
        if seed != [0; 32] {
            return Err(invalid("unregistered selected setup seed"));
        }
        Ok(Self(seed))
    }
    /// Bytes used by the frozen typed-entry and ordinary-page XOF maps.
    pub const fn bytes(&self) -> &[u8; 32] {
        &self.0
    }
}
/// The unique selected seed. Copy identity never enters setup expansion.
pub const REGISTERED_SETUP_SEED: RegisteredSetupSeed = RegisteredSetupSeed([0; 32]);

/// Physical source geometry; this does not claim a selected PCS implementation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SelectedSourceGeometry {
    pub carriers: u64,
    pub columns: u32,
    pub word_bits: u16,
    pub prime_planes: u16,
}
/// Exact reviewed T15/G29 application's PCS source geometry.
pub const SELECTED_SOURCE_GEOMETRY: SelectedSourceGeometry = SelectedSourceGeometry {
    carriers: 1 << 22,
    columns: 256,
    word_bits: 128,
    prime_planes: 0,
};

/// Explicit roster member; both members reuse the same setup coefficients.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum SelectedCopy {
    Protected = 1,
    Second = 2,
}
impl TryFrom<u8> for SelectedCopy {
    type Error = AkitaError;
    fn try_from(value: u8) -> Result<Self, Self::Error> {
        match value {
            1 => Ok(Self::Protected),
            2 => Ok(Self::Second),
            _ => Err(invalid("copy outside the selected roster")),
        }
    }
}

/// Role and exact source position, distinct even when two tuples coincide.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MatrixPosition {
    RootA,
    RootB,
    RootD,
    SetupPrefixA,
    SetupPrefixB,
    FinalA(u8),
    FinalB(u8),
    SharedD(u8),
    TerminalA,
}
/// The two coefficient characteristics in the frozen setup inventory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SelectedModulus {
    Q28,
    P128,
}
impl SelectedModulus {
    pub const fn value(self) -> u128 {
        match self {
            Self::Q28 => crate::sis::selected_q28::MODULUS as u128,
            Self::P128 => u128::MAX - 274,
        }
    }
}
/// All fields of the exact covered lattice tuple, including its collision bound.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MatrixShape {
    pub modulus: SelectedModulus,
    pub degree: u32,
    pub rank: u32,
    pub width: u64,
    pub coefficient_bound: u128,
}
/// One exact occurrence and its index in the frozen all24 certificate list.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MatrixSpec {
    pub position: MatrixPosition,
    pub shape: MatrixShape,
    pub certificate_index: u8,
}
/// Exact input occurrence roster, derived from the digest-pinned source bundle.
pub const MATRIX_SPECS: [MatrixSpec; 24] = [
    MatrixSpec {
        position: MatrixPosition::RootD,
        shape: MatrixShape {
            modulus: SelectedModulus::P128,
            degree: 64,
            rank: 2,
            width: 648,
            coefficient_bound: 7,
        },
        certificate_index: 0,
    },
    MatrixSpec {
        position: MatrixPosition::RootB,
        shape: MatrixShape {
            modulus: SelectedModulus::P128,
            degree: 64,
            rank: 2,
            width: 155520,
            coefficient_bound: 7,
        },
        certificate_index: 1,
    },
    MatrixSpec {
        position: MatrixPosition::RootA,
        shape: MatrixShape {
            modulus: SelectedModulus::Q28,
            degree: 648,
            rank: 6,
            width: 4096,
            coefficient_bound: 24116880,
        },
        certificate_index: 2,
    },
    MatrixSpec {
        position: MatrixPosition::SetupPrefixA,
        shape: MatrixShape {
            modulus: SelectedModulus::P128,
            degree: 256,
            rank: 7,
            width: 12288,
            coefficient_bound: 2080374660,
        },
        certificate_index: 3,
    },
    MatrixSpec {
        position: MatrixPosition::SetupPrefixB,
        shape: MatrixShape {
            modulus: SelectedModulus::P128,
            degree: 64,
            rank: 4,
            width: 157696,
            coefficient_bound: 63,
        },
        certificate_index: 4,
    },
    MatrixSpec {
        position: MatrixPosition::FinalA(0),
        shape: MatrixShape {
            modulus: SelectedModulus::P128,
            degree: 256,
            rank: 7,
            width: 2048,
            coefficient_bound: 32505732,
        },
        certificate_index: 5,
    },
    MatrixSpec {
        position: MatrixPosition::FinalB(0),
        shape: MatrixShape {
            modulus: SelectedModulus::P128,
            degree: 64,
            rank: 3,
            width: 38808,
            coefficient_bound: 63,
        },
        certificate_index: 6,
    },
    MatrixSpec {
        position: MatrixPosition::SharedD(0),
        shape: MatrixShape {
            modulus: SelectedModulus::P128,
            degree: 64,
            rank: 3,
            width: 14036,
            coefficient_bound: 63,
        },
        certificate_index: 7,
    },
    MatrixSpec {
        position: MatrixPosition::FinalA(1),
        shape: MatrixShape {
            modulus: SelectedModulus::P128,
            degree: 64,
            rank: 19,
            width: 8192,
            coefficient_bound: 53477172,
        },
        certificate_index: 8,
    },
    MatrixSpec {
        position: MatrixPosition::FinalB(1),
        shape: MatrixShape {
            modulus: SelectedModulus::P128,
            degree: 64,
            rank: 3,
            width: 22154,
            coefficient_bound: 63,
        },
        certificate_index: 9,
    },
    MatrixSpec {
        position: MatrixPosition::SharedD(1),
        shape: MatrixShape {
            modulus: SelectedModulus::P128,
            degree: 64,
            rank: 3,
            width: 1166,
            coefficient_bound: 63,
        },
        certificate_index: 10,
    },
    MatrixSpec {
        position: MatrixPosition::FinalA(2),
        shape: MatrixShape {
            modulus: SelectedModulus::P128,
            degree: 64,
            rank: 17,
            width: 2048,
            coefficient_bound: 53477172,
        },
        certificate_index: 11,
    },
    MatrixSpec {
        position: MatrixPosition::FinalB(2),
        shape: MatrixShape {
            modulus: SelectedModulus::P128,
            degree: 64,
            rank: 3,
            width: 8976,
            coefficient_bound: 63,
        },
        certificate_index: 12,
    },
    MatrixSpec {
        position: MatrixPosition::SharedD(2),
        shape: MatrixShape {
            modulus: SelectedModulus::P128,
            degree: 64,
            rank: 3,
            width: 528,
            coefficient_bound: 63,
        },
        certificate_index: 13,
    },
    MatrixSpec {
        position: MatrixPosition::FinalA(3),
        shape: MatrixShape {
            modulus: SelectedModulus::P128,
            degree: 64,
            rank: 17,
            width: 2048,
            coefficient_bound: 53477172,
        },
        certificate_index: 14,
    },
    MatrixSpec {
        position: MatrixPosition::FinalB(3),
        shape: MatrixShape {
            modulus: SelectedModulus::P128,
            degree: 64,
            rank: 3,
            width: 2992,
            coefficient_bound: 63,
        },
        certificate_index: 15,
    },
    MatrixSpec {
        position: MatrixPosition::SharedD(3),
        shape: MatrixShape {
            modulus: SelectedModulus::P128,
            degree: 64,
            rank: 3,
            width: 176,
            coefficient_bound: 63,
        },
        certificate_index: 16,
    },
    MatrixSpec {
        position: MatrixPosition::FinalA(4),
        shape: MatrixShape {
            modulus: SelectedModulus::P128,
            degree: 64,
            rank: 17,
            width: 1024,
            coefficient_bound: 53477172,
        },
        certificate_index: 17,
    },
    MatrixSpec {
        position: MatrixPosition::FinalB(4),
        shape: MatrixShape {
            modulus: SelectedModulus::P128,
            degree: 64,
            rank: 3,
            width: 3740,
            coefficient_bound: 63,
        },
        certificate_index: 18,
    },
    MatrixSpec {
        position: MatrixPosition::SharedD(4),
        shape: MatrixShape {
            modulus: SelectedModulus::P128,
            degree: 64,
            rank: 3,
            width: 220,
            coefficient_bound: 63,
        },
        certificate_index: 19,
    },
    MatrixSpec {
        position: MatrixPosition::FinalA(5),
        shape: MatrixShape {
            modulus: SelectedModulus::P128,
            degree: 64,
            rank: 17,
            width: 1024,
            coefficient_bound: 53477172,
        },
        certificate_index: 20,
    },
    MatrixSpec {
        position: MatrixPosition::FinalB(5),
        shape: MatrixShape {
            modulus: SelectedModulus::P128,
            degree: 64,
            rank: 3,
            width: 2618,
            coefficient_bound: 63,
        },
        certificate_index: 21,
    },
    MatrixSpec {
        position: MatrixPosition::SharedD(5),
        shape: MatrixShape {
            modulus: SelectedModulus::P128,
            degree: 64,
            rank: 3,
            width: 154,
            coefficient_bound: 63,
        },
        certificate_index: 22,
    },
    MatrixSpec {
        position: MatrixPosition::TerminalA,
        shape: MatrixShape {
            modulus: SelectedModulus::P128,
            degree: 64,
            rank: 17,
            width: 1024,
            coefficient_bound: 53477172,
        },
        certificate_index: 23,
    },
];

/// Canonical source-inventory JSON for selected-catalog cross-checks; no new wire framing.
pub const MATRIX_INVENTORY_TRACE: &str = r#"[{"bound":"Linf(7)","degree":64,"location":"binary root D","modulus":"Q128Offset275","rank":2,"width":648},{"bound":"Linf(7)","degree":64,"location":"binary initial B","modulus":"Q128Offset275","rank":2,"width":155520},{"bound":"Linf(24116880)","degree":648,"location":"binary initial A","modulus":"q28","rank":6,"width":4096},{"bound":"Linf(2080374660)","degree":256,"location":"recursive fold 0 setup prefix A","modulus":"Q128Offset275","rank":7,"role":"Inner","width":12288},{"bound":"Linf(63)","degree":64,"location":"recursive fold 0 setup prefix B","modulus":"Q128Offset275","rank":4,"role":"Outer","width":157696},{"bound":"Linf(32505732)","degree":256,"location":"recursive fold 0 final group A","modulus":"Q128Offset275","rank":7,"role":"Inner","width":2048},{"bound":"Linf(63)","degree":64,"location":"recursive fold 0 final group B","modulus":"Q128Offset275","rank":3,"role":"Outer","width":38808},{"bound":"Linf(63)","degree":64,"location":"recursive fold 0 shared D","modulus":"Q128Offset275","rank":3,"role":"Open","width":14036},{"bound":"Linf(53477172)","degree":64,"location":"recursive fold 1 final group A","modulus":"Q128Offset275","rank":19,"role":"Inner","width":8192},{"bound":"Linf(63)","degree":64,"location":"recursive fold 1 final group B","modulus":"Q128Offset275","rank":3,"role":"Outer","width":22154},{"bound":"Linf(63)","degree":64,"location":"recursive fold 1 shared D","modulus":"Q128Offset275","rank":3,"role":"Open","width":1166},{"bound":"Linf(53477172)","degree":64,"location":"recursive fold 2 final group A","modulus":"Q128Offset275","rank":17,"role":"Inner","width":2048},{"bound":"Linf(63)","degree":64,"location":"recursive fold 2 final group B","modulus":"Q128Offset275","rank":3,"role":"Outer","width":8976},{"bound":"Linf(63)","degree":64,"location":"recursive fold 2 shared D","modulus":"Q128Offset275","rank":3,"role":"Open","width":528},{"bound":"Linf(53477172)","degree":64,"location":"recursive fold 3 final group A","modulus":"Q128Offset275","rank":17,"role":"Inner","width":2048},{"bound":"Linf(63)","degree":64,"location":"recursive fold 3 final group B","modulus":"Q128Offset275","rank":3,"role":"Outer","width":2992},{"bound":"Linf(63)","degree":64,"location":"recursive fold 3 shared D","modulus":"Q128Offset275","rank":3,"role":"Open","width":176},{"bound":"Linf(53477172)","degree":64,"location":"recursive fold 4 final group A","modulus":"Q128Offset275","rank":17,"role":"Inner","width":1024},{"bound":"Linf(63)","degree":64,"location":"recursive fold 4 final group B","modulus":"Q128Offset275","rank":3,"role":"Outer","width":3740},{"bound":"Linf(63)","degree":64,"location":"recursive fold 4 shared D","modulus":"Q128Offset275","rank":3,"role":"Open","width":220},{"bound":"Linf(53477172)","degree":64,"location":"recursive fold 5 final group A","modulus":"Q128Offset275","rank":17,"role":"Inner","width":1024},{"bound":"Linf(63)","degree":64,"location":"recursive fold 5 final group B","modulus":"Q128Offset275","rank":3,"role":"Outer","width":2618},{"bound":"Linf(63)","degree":64,"location":"recursive fold 5 shared D","modulus":"Q128Offset275","rank":3,"role":"Open","width":154},{"bound":"Linf(53477172)","degree":64,"location":"terminal fold A","modulus":"Q128Offset275","rank":17,"role":"Inner","width":1024}]"#;
/// SHA3-256 diagnostic cache identity of the complete trace, independent of feature flags.
/// It is not an adversarial commitment or a replacement transcript binding.
pub fn matrix_inventory_digest() -> [u8; 32] {
    Sha3_256::digest(MATRIX_INVENTORY_TRACE.as_bytes()).into()
}

/// Untrusted request checked against a caller's expected role and current copy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MatrixAdmissionRequest {
    pub copy: SelectedCopy,
    pub position: MatrixPosition,
    pub shape: MatrixShape,
}
/// Context carrying one exact source/copy identity after fail-closed validation.
#[derive(Clone, Debug)]
pub struct SelectedSetupRegistry {
    copy: SelectedCopy,
    registration: RegisteredSelectedSetup,
}
impl SelectedSetupRegistry {
    pub fn new(
        copy: u8,
        geometry: SelectedSourceGeometry,
        registration: RegisteredSelectedSetup,
    ) -> Result<Self, AkitaError> {
        if geometry != SELECTED_SOURCE_GEOMETRY {
            return Err(invalid("selected source/profile identity mismatch"));
        }
        Ok(Self {
            copy: SelectedCopy::try_from(copy)?,
            registration,
        })
    }
    /// A tuple is covered only at this exact position and current copy.
    pub fn admit(
        &self,
        expected_position: MatrixPosition,
        request: MatrixAdmissionRequest,
    ) -> Result<AdmittedMatrix, AkitaError> {
        let spec = MATRIX_SPECS
            .iter()
            .find(|spec| spec.position == expected_position)
            .ok_or_else(|| invalid("matrix position is outside the selected inventory"))?;
        if request.copy != self.copy
            || request.position != expected_position
            || request.shape != spec.shape
        {
            return Err(invalid("matrix tuple is not covered at this role/copy"));
        }
        Ok(AdmittedMatrix {
            spec: *spec,
            registration: self.registration.clone(),
            copy: self.copy,
        })
    }
    pub const fn copy(&self) -> SelectedCopy {
        self.copy
    }
}
/// Setup access capability that cannot be constructed from an arbitrary tuple.
#[derive(Clone, Debug)]
pub struct AdmittedMatrix {
    spec: MatrixSpec,
    registration: RegisteredSelectedSetup,
    copy: SelectedCopy,
}
impl AdmittedMatrix {
    pub const fn spec(&self) -> MatrixSpec {
        self.spec
    }
    pub const fn copy(&self) -> SelectedCopy {
        self.copy
    }
    /// Successful in-process common registration retained by this access capability.
    pub fn registration(&self) -> &RegisteredSelectedSetup {
        &self.registration
    }
    /// Row-major index into the common flat ordinary prefix (or a typed matrix).
    pub fn coefficient_index(
        &self,
        row: u32,
        column: u64,
        coefficient: u32,
    ) -> Result<u64, AkitaError> {
        let shape = self.spec.shape;
        if row >= shape.rank || column >= shape.width || coefficient >= shape.degree {
            return Err(invalid(
                "setup coefficient address is outside the admitted matrix",
            ));
        }
        u64::from(row)
            .checked_mul(shape.width)
            .and_then(|x| x.checked_add(column))
            .and_then(|x| x.checked_mul(u64::from(shape.degree)))
            .and_then(|x| x.checked_add(u64::from(coefficient)))
            .ok_or_else(|| invalid("setup coefficient address overflow"))
    }
    pub fn coefficient_count(&self) -> Result<u64, AkitaError> {
        u64::from(self.spec.shape.rank)
            .checked_mul(self.spec.shape.width)
            .and_then(|x| x.checked_mul(u64::from(self.spec.shape.degree)))
            .ok_or_else(|| invalid("setup coefficient count overflow"))
    }
}
fn invalid(reason: &str) -> AkitaError {
    AkitaError::InvalidSetup(reason.into())
}
