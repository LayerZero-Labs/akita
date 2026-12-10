use super::*;
use akita_params::{zk::HiddenRows, AjtaiLevelShape};
use jolt_field::{
    Prime128Offset275, Prime128Offset6A23801F, Prime32Offset99, Prime64Offset59, Zero,
};
use rand::{rngs::StdRng, SeedableRng};

type F = Prime128Offset275;
const D: usize = 64;

fn backing() -> Arc<FlatMatrix<F>> {
    let mut rng = StdRng::seed_from_u64(0xc03);
    Arc::new(FlatMatrix::from_flat_data(
        (0..4 * 7 * D).map(|_| F::random(&mut rng)).collect(),
    ))
}

#[test]
fn identity_keeps_a_b_and_pad_hidden_row_separate() {
    let field = backing();
    let a = MatrixWindow {
        ring_d: D,
        stride: 7,
        rows: 0..2,
        columns: 0..3,
    };
    // B reinterprets the same prefix with a different full row width.
    let b = MatrixWindow {
        ring_d: D,
        stride: 5,
        rows: 0..3,
        columns: 0..5,
    };
    let shape = AjtaiLevelShape {
        ring_d: D,
        rank: 3,
        message_columns: 4,
        randomness_columns: 3,
        hidden: HiddenRows::StrideZero(1),
    };
    let first =
        PreparedWindow::<F, D>::new(field.clone(), NttCacheMode::Negacyclic, a.clone()).unwrap();
    let windows: Vec<_> = [
        a.clone(),
        b,
        shape.commitment_window().unwrap(),
        shape.hidden_window().unwrap().unwrap(),
    ]
    .into_iter()
    .map(|w| first.with_window(w).unwrap())
    .collect();
    for (i, left) in windows.iter().enumerate() {
        assert!(PreparedWindow::same_matrix(left, &Arc::clone(left)));
        assert!(core::ptr::eq(left.rows(), first.rows()));
        assert_eq!(
            left.field_view().unwrap().as_slice().as_ptr().cast::<F>(),
            field.as_field_slice().as_ptr()
        );
        for (j, right) in windows.iter().enumerate() {
            assert_eq!(PreparedWindow::same_matrix(left, right), i == j);
        }
    }
    let same = first.with_window(a.clone()).unwrap();
    assert!(!Arc::ptr_eq(&same, &windows[0]));
    assert!(PreparedWindow::same_matrix(&same, &windows[0]));
    let separate_field = Arc::new(field.as_ref().clone());
    let distinct =
        PreparedWindow::new(separate_field, NttCacheMode::Negacyclic, a.clone()).unwrap();
    assert!(!PreparedWindow::same_matrix(&distinct, &same));
    let separate_cache = PreparedWindow::new(field, NttCacheMode::BothTransforms, a).unwrap();
    assert!(!core::ptr::eq(separate_cache.rows(), same.rows()));
    assert!(!PreparedWindow::same_matrix(&separate_cache, &same));
    // Mirror the future grouping caller: the duplicate A joins A, never B/A_p/L.
    let mut groups: Vec<Arc<PreparedWindow<F, D>>> = Vec::new();
    for matrix in windows.iter().chain([&same, &distinct]) {
        if !groups
            .iter()
            .any(|group| PreparedWindow::same_matrix(group, matrix))
        {
            groups.push(matrix.clone());
        }
    }
    assert_eq!(groups.len(), 5);
}

#[test]
fn same_shape_with_different_cache_rows_has_different_identity() {
    let window = MatrixWindow {
        ring_d: D,
        stride: 1,
        rows: 0..1,
        columns: 0..1,
    };
    let zero = CyclotomicRing::<F, D>::zero();
    let one = CyclotomicRing::<F, D>::one();
    let prepare = |ring| {
        let field = Arc::new(FlatMatrix::from_ring_slice(&[ring]));
        PreparedWindow::new(field, NttCacheMode::Negacyclic, window.clone()).unwrap()
    };
    let zero_matrix = prepare(zero);
    let unit_matrix = prepare(one);
    assert!(!PreparedWindow::same_matrix(&zero_matrix, &unit_matrix));
    for (matrix, expected) in [(zero_matrix, zero), (unit_matrix, one)] {
        assert_eq!(matrix.transposed(&[one]).unwrap(), [expected]);
        assert_eq!(
            matrix.combine_columns(&[one.coeffs[0]]).unwrap(),
            [expected]
        );
    }
}

fn products<F: Field + CanonicalEncoding + WithAccumulator>() {
    let mut rng = StdRng::seed_from_u64(0xc03);
    let field = Arc::new(FlatMatrix::from_flat_data(
        (0..4 * 7 * D).map(|_| F::random(&mut rng)).collect(),
    ));
    let window = MatrixWindow {
        ring_d: D,
        stride: 7,
        rows: 1..4,
        columns: 2..6,
    };
    let prepared = PreparedWindow::new(field, NttCacheMode::Negacyclic, window.clone()).unwrap();
    let weights: Vec<_> = (0..3).map(|_| CyclotomicRing::random(&mut rng)).collect();
    let mut expected = vec![CyclotomicRing::<F, D>::zero(); 4];
    for (row, weight) in window.rows.clone().zip(&weights) {
        for (dst, entry) in expected
            .iter_mut()
            .zip(&prepared.field_view().unwrap().row(row).unwrap()[2..6])
        {
            *dst += *entry * *weight;
        }
    }
    assert_eq!(prepared.transposed(&weights).unwrap(), expected);
    let scales: Vec<_> = (0..4).map(|_| F::random(&mut rng)).collect();
    let field_view = prepared.field_view().unwrap();
    let expected: Vec<_> = window
        .rows
        .clone()
        .map(|row| {
            field_view.row(row).unwrap()[2..6]
                .iter()
                .zip(&scales)
                .fold(CyclotomicRing::<F, D>::zero(), |acc, (entry, scale)| {
                    acc + entry.scale(scale)
                })
        })
        .collect();
    assert_eq!(prepared.combine_columns(&scales).unwrap(), expected);
    let expected: Vec<_> = window
        .rows
        .clone()
        .map(|row| {
            field_view.row(row).unwrap()[3..5]
                .iter()
                .zip(&scales[1..3])
                .fold(CyclotomicRing::<F, D>::zero(), |acc, (entry, scale)| {
                    acc + entry.scale(scale)
                })
        })
        .collect();
    assert_eq!(
        prepared.combine_column_range(1..3, &scales[1..3]).unwrap(),
        expected
    );
    assert!(prepared.transposed(&weights[..2]).is_err());
    assert!(prepared.combine_columns(&scales[..2]).is_err());
    assert!(prepared.combine_column_range(0..5, &scales).is_err());
    assert!(prepared
        .combine_column_range(core::ops::Range { start: 3, end: 2 }, &[])
        .is_err());
    let empty_rows = MatrixWindow {
        rows: 2..2,
        ..window.clone()
    };
    assert_eq!(
        prepared
            .with_window(empty_rows)
            .unwrap()
            .transposed(&[])
            .unwrap(),
        vec![CyclotomicRing::zero(); 4]
    );
    let empty_columns = MatrixWindow {
        columns: 2..2,
        ..window
    };
    assert!(prepared
        .with_window(empty_columns)
        .unwrap()
        .transposed(&weights)
        .unwrap()
        .is_empty());
}

#[test]
fn prepared_products_match_reference_on_offset_windows() {
    products::<Prime32Offset99>();
    products::<Prime64Offset59>();
    products::<Prime128Offset275>();
    products::<Prime128Offset6A23801F>();
}

#[test]
fn constructor_rejects_short_prefix_unsupported_modes_and_bad_windows() {
    let field = backing();
    let window = MatrixWindow {
        ring_d: D,
        stride: 7,
        rows: 1..4,
        columns: 2..6,
    };
    let short = Arc::new(FlatMatrix::from_flat_data(vec![F::zero(); 7 * D]));
    assert!(PreparedWindow::<F, D>::new(short, NttCacheMode::Negacyclic, window.clone()).is_err());
    for mode in [
        NttCacheMode::Cyclic,
        NttCacheMode::I16TailBothTransforms,
        NttCacheMode::ExactNegacyclic {
            width: 7,
            rhs_abs_bound: 128,
        },
    ] {
        assert!(PreparedWindow::<F, D>::new(field.clone(), mode, window.clone()).is_err());
    }
    let prepared =
        PreparedWindow::<F, D>::new(field.clone(), NttCacheMode::Negacyclic, window.clone())
            .unwrap();
    for bad in [
        MatrixWindow {
            ring_d: D * 2,
            ..window.clone()
        },
        MatrixWindow {
            rows: 0..5,
            ..window.clone()
        },
        MatrixWindow {
            rows: 0..usize::MAX,
            ..window.clone()
        },
        MatrixWindow {
            columns: 0..8,
            ..window.clone()
        },
    ] {
        assert!(
            PreparedWindow::<F, D>::new(field.clone(), NttCacheMode::Negacyclic, bad.clone())
                .is_err()
        );
        assert!(prepared.with_window(bad).is_err());
    }
    assert!(RingMatrixView::<F, 0>::from_field_slice(&[], 1, 1).is_err());
    assert_eq!(
        prepared
            .field_view()
            .unwrap()
            .as_slice()
            .as_ptr()
            .cast::<F>(),
        field.as_field_slice().as_ptr()
    );
}
