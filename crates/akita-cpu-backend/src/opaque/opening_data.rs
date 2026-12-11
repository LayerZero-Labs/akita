use akita_types::RingVec;
use jolt_field::Field;
use std::ops::{Deref, DerefMut};

/// Owns prepared opening material through witness assembly. Clones inherit
/// the wipe policy, so each copy is cleared on drop.
#[derive(Clone)]
pub(crate) struct OpeningData<T> {
    value: T,
    wipe: Option<fn(&mut T)>,
}

impl<T> OpeningData<T> {
    pub(crate) fn new(value: T, secret: bool, wipe: fn(&mut T)) -> Self {
        Self {
            value,
            wipe: secret.then_some(wipe),
        }
    }

    pub(crate) fn is_secret(&self) -> bool {
        self.wipe.is_some()
    }
}

impl<T: Copy> OpeningData<Vec<T>> {
    pub(crate) fn coordinates(values: Vec<T>, secret: bool) -> Self {
        Self::new(values, secret, |values| {
            use zeroize::Zeroize;
            values.clear();
            values.spare_capacity_mut().zeroize();
        })
    }

    pub(super) fn take_coordinates(mut self) -> Vec<T> {
        std::mem::take(&mut self.value)
    }
}

impl<T: std::fmt::Debug> std::fmt::Debug for OpeningData<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.is_secret() {
            f.write_str("[REDACTED]")
        } else {
            self.value.fmt(f)
        }
    }
}

impl<T: PartialEq> PartialEq for OpeningData<T> {
    fn eq(&self, other: &Self) -> bool {
        self.value == other.value
    }
}

impl<T: Eq> Eq for OpeningData<T> {}

impl<F: Field> OpeningData<Vec<RingVec<F>>> {
    pub(super) fn evaluation_rows(rows: Vec<RingVec<F>>, secret: bool) -> Self {
        Self::new(rows, secret, |rows| {
            for row in rows {
                row.zeroize_coeffs();
            }
        })
    }

    /// The terminal-native caller has validated that these rows are public.
    pub(super) fn into_terminal_rows(mut self) -> Vec<RingVec<F>> {
        std::mem::take(&mut self.value)
    }
}

impl<T> Deref for OpeningData<T> {
    type Target = T;

    fn deref(&self) -> &T {
        &self.value
    }
}

impl<T> DerefMut for OpeningData<T> {
    fn deref_mut(&mut self) -> &mut T {
        &mut self.value
    }
}

impl<T> Drop for OpeningData<T> {
    fn drop(&mut self) {
        if let Some(wipe) = self.wipe {
            wipe(&mut self.value);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::opaque::SubringCoefficientPackingPartials;
    use akita_params::SubringCoefficientPackingGeometry;
    use jolt_field::{One, Prime128Offset6A23801F as F};
    use std::cell::Cell;

    #[test]
    fn secret_packing_partials_and_witness_assembly_clone_use_wiping_drop() {
        let geometry = SubringCoefficientPackingGeometry::try_new(1, 128, 64).unwrap();
        let coordinates = vec![F::one(); geometry.partial_base_field_width()];
        let clear =
            SubringCoefficientPackingPartials::new(geometry, 1, coordinates.clone()).unwrap();
        let secret = SubringCoefficientPackingPartials::from_coordinates(
            geometry,
            1,
            OpeningData::coordinates(coordinates.clone(), true),
        )
        .unwrap();
        assert!(!clear.is_secret());
        assert!(secret.clone().is_secret());
        assert!(format!("{secret:?}").contains("[REDACTED]"));
        assert_eq!(secret.coordinates(), coordinates);

        let wipes = Cell::new(0);
        let original = OpeningData::coordinates(coordinates, true);
        for unwind in [false, true] {
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _assembly =
                    OpeningData::new((original.clone(), &wipes), true, |(copy, count)| {
                        let wipe = copy.wipe.expect("assembly clone retains the wipe policy");
                        wipe(&mut copy.value);
                        assert!(copy.is_empty());
                        count.set(count.get() + 1);
                    });
                assert!(!unwind, "exercise the assembly guard during unwind");
            }));
            assert_eq!(result.is_err(), unwind);
        }
        assert_eq!(wipes.get(), 2);
    }
}
