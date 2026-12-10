use super::SubringCoefficientPackingPartials;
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

impl<F: Field> OpeningData<Vec<SubringCoefficientPackingPartials<F>>> {
    pub(super) fn coefficient_partials(
        partials: Vec<SubringCoefficientPackingPartials<F>>,
        secret: bool,
    ) -> Self {
        Self::new(partials, secret, |partials| {
            for partial in partials {
                partial.zeroize_coordinates();
            }
        })
    }
}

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
    use akita_params::SubringCoefficientPackingGeometry;
    use jolt_field::{One, Prime128Offset6A23801F as F};
    use std::cell::Cell;

    #[test]
    fn secret_packing_partials_and_witness_assembly_clone_use_wiping_drop() {
        let geometry = SubringCoefficientPackingGeometry::try_new(1, 128, 64).unwrap();
        let coordinates = vec![F::one(); geometry.partial_base_field_width()];
        let partial = SubringCoefficientPackingPartials::new(geometry, 1, coordinates).unwrap();
        assert!(!OpeningData::coefficient_partials(vec![partial.clone()], false).is_secret());
        let original = OpeningData::coefficient_partials(vec![partial], true);
        let wipes = Cell::new(0);

        for unwind in [false, true] {
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _assembly =
                    OpeningData::new((original.clone(), &wipes), true, |(copy, count)| {
                        let wipe = copy.wipe.expect("assembly clone retains the wipe policy");
                        wipe(&mut copy.value);
                        assert!(copy[0].coordinates().is_empty());
                        count.set(count.get() + 1);
                    });
                assert!(!unwind, "exercise the assembly guard during unwind");
            }));
            assert_eq!(result.is_err(), unwind);
        }
        assert_eq!(wipes.get(), 2);
        assert_eq!(
            original[0].coordinates(),
            vec![F::one(); geometry.partial_base_field_width()]
        );
    }
}
