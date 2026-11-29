//! Test-only physical shapes copied from the independent frozen selected-catalog catalog.
//! Error-bound numerators are deliberately absent from this representation.
use akita_error::AkitaError;
use akita_transcript::full_prefix::BackendQuery;
use std::sync::OnceLock;

#[derive(Debug)]
pub(super) struct PhysicalShape {
    pub(super) role: u32,
    pub(super) codec: String,
    pub(super) dimension: usize,
    pub(super) raw_bytes: u64,
    pub(super) protected_bits: u8,
    pub(super) protected_nonce_limit: u64,
    pub(super) site: String,
}
impl PhysicalShape {
    pub(super) fn bits(&self, copy: u8) -> Result<u8, AkitaError> {
        match copy {
            1 => Ok(self.protected_bits),
            2 => Ok(0),
            _ => Err(AkitaError::InvalidProof),
        }
    }
    pub(super) fn nonce_limit(&self, copy: u8) -> Result<u64, AkitaError> {
        match copy {
            1 => Ok(self.protected_nonce_limit),
            2 => Ok(1),
            _ => Err(AkitaError::InvalidProof),
        }
    }
}

pub(super) fn shapes() -> &'static [PhysicalShape] {
    static SHAPES: OnceLock<Vec<PhysicalShape>> = OnceLock::new();
    SHAPES.get_or_init(|| {
        let frozen: serde_json::Value =
            serde_json::from_str(include_str!("t22-physical-shapes.json")).unwrap();
        let rows = frozen["roles"].as_array().unwrap();
        assert_eq!(rows.len(), 601);
        rows.iter()
            .enumerate()
            .map(|(index, row)| {
                let shape = PhysicalShape {
                    role: row[0].as_u64().unwrap().try_into().unwrap(),
                    codec: row[1].as_str().unwrap().to_owned(),
                    dimension: row[2].as_u64().unwrap().try_into().unwrap(),
                    raw_bytes: row[3].as_u64().unwrap(),
                    protected_bits: row[4].as_u64().unwrap().try_into().unwrap(),
                    protected_nonce_limit: row[5].as_u64().unwrap(),
                    site: row[6].as_str().unwrap().to_owned(),
                };
                assert_eq!(shape.role as usize, 516 + index);
                assert!(shape.dimension > 0 && shape.protected_nonce_limit > 0);
                shape
            })
            .collect()
    })
}

/// Enforce the independent role shape and nonce cap before touching the tape.
pub(super) fn require_query(
    copy: u8,
    query: BackendQuery,
    nonce: Option<u64>,
) -> Result<&'static PhysicalShape, AkitaError> {
    let index = query
        .role
        .checked_sub(516)
        .ok_or(AkitaError::InvalidProof)?;
    let shape = shapes()
        .get(index as usize)
        .ok_or(AkitaError::InvalidProof)?;
    let bits = shape.bits(copy)?;
    let nonce_limit = shape.nonce_limit(copy)?;
    if query.copy != copy
        || query.role != shape.role
        || query.raw_bytes != shape.raw_bytes
        || query.grind_bits != bits
        || nonce.is_some_and(|value| value >= nonce_limit)
    {
        return Err(AkitaError::InvalidProof);
    }
    Ok(shape)
}

#[test]
fn frozen_shapes_check_all_601_roles_without_security_debits() {
    for copy in [1, 2] {
        for shape in shapes() {
            let query = BackendQuery {
                copy,
                role: shape.role,
                raw_bytes: shape.raw_bytes,
                grind_bits: shape.bits(copy).unwrap(),
            };
            assert!(require_query(copy, query, Some(0)).is_ok());
            assert!(require_query(copy, query, Some(shape.nonce_limit(copy).unwrap())).is_err());
            assert!(require_query(
                copy,
                BackendQuery {
                    raw_bytes: query.raw_bytes + 1,
                    ..query
                },
                None
            )
            .is_err());
            assert!(require_query(
                copy,
                BackendQuery {
                    grind_bits: query.grind_bits ^ 1,
                    ..query
                },
                None
            )
            .is_err());
        }
    }
    let evaluation_batch = &shapes()[57];
    assert_eq!(evaluation_batch.role, 573);
    assert_eq!(evaluation_batch.codec, "P128");
    assert_eq!(evaluation_batch.dimension, 1);
    assert_eq!(evaluation_batch.raw_bytes, 4096);
    assert_eq!(evaluation_batch.site, "EvaluationBatch { level: 1 }");
}

#[test]
fn independent_two_residual_bound_allows_beta_zero_root() {
    use jolt_field::{Prime128Offset275 as P, Ring};
    let one = P::from_u64(1);
    let zero = P::from_u64(0);
    for (r0, r1, root) in [
        (zero, P::from_u64(9), 0),
        (-P::from_u64(6), P::from_u64(2), 3),
    ] {
        let mut roots = Vec::new();
        for beta in 0..8 {
            let beta = P::from_u64(beta);
            let coefficients = [one, beta];
            let residual = coefficients[0] * r0 + coefficients[1] * r1;
            assert_eq!(residual, r0 + beta * r1);
            if residual == zero {
                roots.push(beta);
            }
        }
        assert_eq!(roots, vec![P::from_u64(root)]);
    }
    // R0=0,R1!=0 at beta0 is an accounted root, not a reason to reject beta0.
    assert_eq!(one * zero + zero * P::from_u64(9), zero);
    assert_ne!(one * P::from_u64(5) + zero * P::from_u64(9), zero);
}
