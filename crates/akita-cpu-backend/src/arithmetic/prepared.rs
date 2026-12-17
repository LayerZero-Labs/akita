use super::compression_cache::CompressionNttCache;
#[cfg(target_arch = "aarch64")]
use super::exact_i16::tiled::TiledI16Key;
use super::CpuBackend;
use crate::arithmetic::requirements::RoutedNttRequirement;
use crate::device_buffers::device_shared_buffers;
use crate::kernels::linear::{
    digit_mat_vec_prefix_field_device, selected_crt_i8_capacity_profile, CrtI8CapacityProfile,
    DigitMatVecDevice, DIGIT_MAT_VEC_FIELD_DEVICE,
};
use crate::opaque::ComputeBackendSetup;
use akita_error::AkitaError;
use akita_params::dispatch_for_field;
use akita_types::{
    prepare_ntt_cache, prepare_page_aligned_cyclic_ntt_cache, AkitaExpandedSetup, NttCacheKey,
    NttCacheMode, NttTransformDomain, PreparedNttCache,
};
use jolt_field::{CanonicalEncoding, Field};
use std::any::Any;
use std::collections::HashMap;
#[cfg(test)]
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

/// CPU-prepared setup keyed by runtime ring dimension.
///
/// NTT caches are keyed by [`NttCacheKey`] and built lazily. Each ring
/// dimension/domain pair retains only its largest requested prefix; a covering
/// value also serves smaller requests. Cold acquisitions may build duplicate
/// candidates without waiting for in-flight builds. Diagnostic compression
/// caches remain in a separate namespace.
#[derive(Debug)]
pub struct CpuPreparedSetup<F: Field> {
    pub(crate) expanded: Arc<AkitaExpandedSetup<F>>,
    pub(super) shared_ntt: Mutex<HashMap<NttCacheKey, Arc<ErasedCpuNttCache>>>,
    pub(super) compression_ntt: CompressionNttCache,
    #[cfg(target_arch = "aarch64")]
    pub(super) tiled_i16: Mutex<HashMap<TiledI16Key, Arc<ErasedCpuNttCache>>>,
    ntt_i8_capacity_by_ring_d: Mutex<HashMap<usize, CrtI8CapacityProfile>>,
    /// Digit mat-vec devices by ring dimension, each with the matrix prefix it
    /// covers; a `None` device records a decline. Lock order: the map, then a
    /// record; builds run under the record lock only.
    digit_mat_vec_devices: Mutex<HashMap<usize, Arc<DigitMatVecDeviceRecord>>>,
    #[cfg(test)]
    pub(super) ntt_slot_build_count: AtomicUsize,
}

type DigitMatVecDeviceRecord = Mutex<(usize, Option<Arc<dyn DigitMatVecDevice>>)>;

type DigitMatVecDeviceBuild<'a> =
    &'a dyn Fn() -> Result<Option<Arc<dyn DigitMatVecDevice>>, AkitaError>;

pub(super) struct ErasedCpuNttCache {
    pub(super) ring_d: usize,
    pub(super) cache_bytes: usize,
    pub(super) cache: Arc<dyn Any + Send + Sync>,
}

impl core::fmt::Debug for ErasedCpuNttCache {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        formatter
            .debug_struct("ErasedCpuNttCache")
            .field("ring_d", &self.ring_d)
            .field("cache_bytes", &self.cache_bytes)
            .finish_non_exhaustive()
    }
}

/// CRT/NTT profile and universal i8 capacity metadata for a prepared setup.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PreparedCrtNttProfile {
    /// Stable profile identifier used by benchmark/report tooling.
    pub profile_id: &'static str,
    /// Number of CRT primes in the selected profile.
    pub num_primes: usize,
    /// Maximum bit length of a CRT prime modulus.
    pub prime_modulus_bits: u32,
    /// Signed storage width used by the CRT NTT representation.
    pub limb_bits: u32,
    /// Largest balanced i8 log basis accepted by prover i8 kernels.
    pub max_i8_log_basis: u32,
    /// Safe accumulation width for balanced i8 digits at `max_i8_log_basis`.
    pub balanced_digit_safe_width: usize,
    /// Safe accumulation width for raw signed i8 recursive-witness inputs.
    pub raw_i8_safe_width: usize,
}

/// One initialized exact-prefix NTT cache entry for diagnostics and profiling.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PreparedNttCacheMetric {
    /// Exact cache identity.
    pub key: NttCacheKey,
    /// Bytes used by materialized transform vectors, excluding map metadata.
    pub cache_bytes: usize,
}

impl From<CrtI8CapacityProfile> for PreparedCrtNttProfile {
    fn from(profile: CrtI8CapacityProfile) -> Self {
        Self {
            profile_id: profile.profile_id,
            num_primes: profile.num_primes,
            prime_modulus_bits: profile.prime_modulus_bits,
            limb_bits: profile.limb_bits,
            max_i8_log_basis: profile.max_i8_log_basis,
            balanced_digit_safe_width: profile.balanced_digit_safe_width,
            raw_i8_safe_width: profile.raw_i8_safe_width,
        }
    }
}

impl<F: Field + CanonicalEncoding> CpuPreparedSetup<F> {
    /// Expanded setup backing source-specific CPU commitment kernels.
    pub fn expanded(&self) -> &AkitaExpandedSetup<F> {
        &self.expanded
    }

    pub(crate) fn new(expanded: Arc<AkitaExpandedSetup<F>>) -> Self {
        Self {
            expanded,
            shared_ntt: Mutex::new(HashMap::new()),
            compression_ntt: CompressionNttCache::default(),
            #[cfg(target_arch = "aarch64")]
            tiled_i16: Mutex::new(HashMap::new()),
            ntt_i8_capacity_by_ring_d: Mutex::new(HashMap::new()),
            digit_mat_vec_devices: Mutex::new(HashMap::new()),
            #[cfg(test)]
            ntt_slot_build_count: AtomicUsize::new(0),
        }
    }

    #[cfg(test)]
    pub(crate) fn ntt_slot_build_count(&self) -> usize {
        self.ntt_slot_build_count.load(Ordering::Relaxed)
    }

    pub(crate) fn with_shared_ntt<const D: usize, R>(
        &self,
        key: NttCacheKey,
        f: impl FnOnce(&PreparedNttCache<D>) -> Result<R, AkitaError>,
    ) -> Result<R, AkitaError> {
        if key.ring_d != D {
            return Err(AkitaError::InvalidSetup(
                "NTT prefix requirement ring dimension does not match kernel".into(),
            ));
        }
        let required_num_field_elements = key.num_field_elements()?;
        if required_num_field_elements > self.expanded.shared_matrix.num_field_elements() {
            return Err(AkitaError::InvalidSetup(format!(
                "NTT prefix requires {required_num_field_elements} field elements but setup has {}",
                self.expanded.shared_matrix.num_field_elements()
            )));
        }
        let slot = prepare_ntt_slot_on_prepared(self, key)?;
        if slot.ring_d != D {
            return Err(AkitaError::Internal(format!(
                "prepared CPU NTT ring_d mismatch: stored {}, requested {D}",
                slot.ring_d
            )));
        }
        let typed = slot
            .cache
            .downcast_ref::<PreparedNttCache<D>>()
            .ok_or_else(|| AkitaError::Internal("prepared CPU NTT type mismatch".into()))?;
        f(typed)
    }

    /// The digit mat-vec device for the first `num_elements` rings at
    /// `ring_d`: the recorded one when its prefix covers them, otherwise what
    /// `build` returns, which replaces the record.
    pub(crate) fn digit_mat_vec_device(
        &self,
        ring_d: usize,
        num_elements: usize,
        build: Option<DigitMatVecDeviceBuild<'_>>,
    ) -> Result<Option<Arc<dyn DigitMatVecDevice>>, AkitaError> {
        let record = {
            let mut records = self
                .digit_mat_vec_devices
                .lock()
                .map_err(|_| AkitaError::Internal("digit mat-vec device lock poisoned".into()))?;
            match (records.get(&ring_d), build) {
                (Some(record), _) => Arc::clone(record),
                (None, None) => return Ok(None),
                (None, Some(_)) => Arc::clone(records.entry(ring_d).or_default()),
            }
        };
        let mut record = record
            .lock()
            .map_err(|_| AkitaError::Internal("digit mat-vec device lock poisoned".into()))?;
        if record.0 >= num_elements {
            return Ok(record.1.clone());
        }
        let Some(build) = build else {
            return Ok(None);
        };
        let device = build()?;
        *record = (num_elements, device.clone());
        Ok(device)
    }

    pub(crate) fn prewarm_digit_mat_vec_device(
        &self,
        ring_d: usize,
        max_elements: usize,
    ) -> Result<(), AkitaError> {
        let Some(&factory) = DIGIT_MAT_VEC_FIELD_DEVICE.get() else {
            return Ok(());
        };
        let num_elements = self
            .expanded
            .shared_matrix
            .num_field_elements()
            .checked_div(ring_d)
            .unwrap_or(0)
            .min(max_elements);
        if num_elements == 0 {
            return Ok(());
        }
        dispatch_for_field!(ProtocolDispatchSlot::Ntt, F, ring_d, |RING_D| {
            self.digit_mat_vec_device(
                RING_D,
                num_elements,
                Some(&|| {
                    digit_mat_vec_prefix_field_device::<F, RING_D>(
                        &self.expanded,
                        num_elements,
                        factory,
                    )
                }),
            )
            .map(drop)
        })
    }

    /// Copies each of `donor`'s digit mat-vec devices whose prefix covers more
    /// rings than this setup's record. Both setups must hold the same matrix.
    pub(crate) fn adopt_digit_mat_vec_devices(&self, donor: &Self) -> Result<(), AkitaError> {
        let poisoned = || AkitaError::Internal("digit mat-vec device lock poisoned".into());
        let mut donated = Vec::new();
        for (&ring_d, record) in donor
            .digit_mat_vec_devices
            .lock()
            .map_err(|_| poisoned())?
            .iter()
        {
            let (num_elements, device) = &*record.lock().map_err(|_| poisoned())?;
            if let Some(device) = device {
                donated.push((ring_d, *num_elements, Arc::clone(device)));
            }
        }
        let mut records = self.digit_mat_vec_devices.lock().map_err(|_| poisoned())?;
        for (ring_d, num_elements, device) in donated {
            let mut record = records
                .entry(ring_d)
                .or_default()
                .lock()
                .map_err(|_| poisoned())?;
            if record.0 < num_elements {
                *record = (num_elements, Some(device));
            }
        }
        Ok(())
    }

    pub(super) fn with_compression_ntt<const D: usize, R>(
        &self,
        input_width: usize,
        domains: super::compression_cache::CompressionNttDomains,
        f: impl FnOnce(&PreparedNttCache<D>) -> Result<R, AkitaError>,
    ) -> Result<R, AkitaError> {
        self.compression_ntt
            .with_ntt(self.expanded.as_ref(), input_width, domains, f)
    }

    /// In-memory byte footprint of all shared setup NTT caches.
    #[cfg(test)]
    pub(crate) fn shared_ntt_cache_bytes(&self) -> usize {
        self.shared_ntt
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .map(|slot| slot.cache_bytes)
            .sum()
    }

    /// Drop built shared-matrix NTT slots and digit mat-vec devices, and return
    /// the slots' byte footprint.
    ///
    /// Compression transforms remain resident. Active readers keep released
    /// slots alive through their `Arc`; callers that need an empty cache must
    /// invoke this at a quiescent lifecycle boundary.
    pub(crate) fn drop_built_ntt_slots(&self) -> Result<usize, AkitaError> {
        let mut freed = 0usize;
        let mut cache = self
            .shared_ntt
            .lock()
            .map_err(|_| AkitaError::Internal("NTT cache lock poisoned".into()))?;
        for slot in cache.values() {
            freed = freed.checked_add(slot.cache_bytes).ok_or_else(|| {
                AkitaError::Internal("released shared matrix NTT cache bytes overflow".into())
            })?;
        }
        let retired = std::mem::take(&mut *cache);
        drop(cache);
        drop(retired);
        if DIGIT_MAT_VEC_FIELD_DEVICE.get().is_some() {
            let devices =
                std::mem::take(&mut *self.digit_mat_vec_devices.lock().map_err(|_| {
                    AkitaError::Internal("digit mat-vec device lock poisoned".into())
                })?);
            drop(devices);
        }
        #[cfg(target_arch = "aarch64")]
        {
            let tiled = std::mem::take(
                &mut *self
                    .tiled_i16
                    .lock()
                    .map_err(|_| AkitaError::Internal("tiled i16 cache lock poisoned".into()))?,
            );
            for slot in tiled.values() {
                freed = freed.checked_add(slot.cache_bytes).ok_or_else(|| {
                    AkitaError::Internal("released shared matrix NTT cache bytes overflow".into())
                })?;
            }
        }
        if freed > 0 {
            tracing::info!(freed_bytes = freed, "dropped built shared matrix NTT slots");
        }
        Ok(freed)
    }

    /// Initialized shared NTT cache entries in deterministic reporting order.
    pub(crate) fn shared_ntt_cache_metrics(
        &self,
    ) -> Result<Vec<PreparedNttCacheMetric>, AkitaError> {
        let cache = self
            .shared_ntt
            .lock()
            .map_err(|_| AkitaError::Internal("NTT cache lock poisoned".into()))?;
        let mut metrics = cache
            .iter()
            .map(|(key, slot)| PreparedNttCacheMetric {
                key: *key,
                cache_bytes: slot.cache_bytes,
            })
            .collect::<Vec<_>>();
        metrics.sort_by_key(|metric| {
            let domain = match metric.key.domain {
                NttTransformDomain::Negacyclic => 0,
                NttTransformDomain::Cyclic => 1,
                NttTransformDomain::I16TailBothTransforms => 2,
                NttTransformDomain::ExactNegacyclicI16 { .. } => 3,
            };
            (metric.key.ring_d, domain, metric.key.num_ring_elements)
        });
        Ok(metrics)
    }

    /// In-memory byte footprint of exact-prefix compression NTT caches.
    pub(crate) fn compression_ntt_cache_bytes(&self) -> usize {
        self.compression_ntt.cache_bytes()
    }

    /// Complete in-memory byte footprint of all CPU NTT caches.
    #[cfg(test)]
    pub(crate) fn ntt_cache_bytes(&self) -> Result<usize, AkitaError> {
        self.shared_ntt_cache_bytes()
            .checked_add(self.compression_ntt_cache_bytes())
            .ok_or_else(|| AkitaError::InvalidSetup("CPU NTT cache bytes overflow".into()))
    }

    /// CRT/NTT profile and universal i8 capacity metadata for ring degree `D`.
    pub(crate) fn shared_ntt_profile(
        &self,
        ring_d: usize,
    ) -> Result<PreparedCrtNttProfile, AkitaError> {
        self.ntt_i8_capacity_by_ring_d
            .lock()
            .map_err(|_| AkitaError::Internal("NTT profile lock poisoned".into()))?
            .get(&ring_d)
            .copied()
            .map(Into::into)
            .ok_or_else(|| {
                AkitaError::InvalidSetup(format!(
                    "prepared setup has no CRT/i8 capacity profile for ring_d={ring_d}"
                ))
            })
    }
}

fn build_ntt_slot_for_key<F: Field + CanonicalEncoding>(
    expanded: &AkitaExpandedSetup<F>,
    key: NttCacheKey,
) -> Result<ErasedCpuNttCache, AkitaError> {
    dispatch_for_field!(ProtocolDispatchSlot::Ntt, F, key.ring_d, |RING_D| {
        let view = expanded
            .shared_matrix()
            .ring_view::<RING_D>(1, key.num_ring_elements)?;
        let mode = match key.domain {
            NttTransformDomain::Negacyclic => NttCacheMode::Negacyclic,
            NttTransformDomain::Cyclic => NttCacheMode::Cyclic,
            NttTransformDomain::I16TailBothTransforms => NttCacheMode::I16TailBothTransforms,
            NttTransformDomain::ExactNegacyclicI16 {
                width,
                rhs_abs_bound,
            } => NttCacheMode::ExactNegacyclic {
                width,
                rhs_abs_bound,
            },
        };
        let cache = Arc::new(if mode == NttCacheMode::Cyclic && device_shared_buffers() {
            prepare_page_aligned_cyclic_ntt_cache(view)?
        } else {
            prepare_ntt_cache(view, mode)?
        });
        Ok(ErasedCpuNttCache {
            ring_d: RING_D,
            cache_bytes: cache.cache_bytes(),
            cache,
        })
    })
}

fn record_ntt_profile_on_prepared<F: Field>(
    prepared: &CpuPreparedSetup<F>,
    key: NttCacheKey,
    profile: CrtI8CapacityProfile,
) -> Result<(), AkitaError> {
    prepared
        .ntt_i8_capacity_by_ring_d
        .lock()
        .map_err(|_| AkitaError::Internal("NTT profile lock poisoned".into()))?
        .entry(key.ring_d)
        .or_insert(profile);
    Ok(())
}

fn crt_i8_profile<F: Field + CanonicalEncoding>(
    ring_d: usize,
) -> Result<CrtI8CapacityProfile, AkitaError> {
    dispatch_for_field!(ProtocolDispatchSlot::Ntt, F, ring_d, |RING_D| {
        selected_crt_i8_capacity_profile::<F, RING_D>()
    })
}

fn prepare_ntt_slot_on_prepared<F: Field + CanonicalEncoding>(
    prepared: &CpuPreparedSetup<F>,
    requested_key: NttCacheKey,
) -> Result<Arc<ErasedCpuNttCache>, AkitaError> {
    let profile = crt_i8_profile::<F>(requested_key.ring_d)?;
    let mut retired = Vec::new();
    let slot = crate::cache::get_or_build(
        &prepared.shared_ntt,
        "NTT cache lock poisoned",
        |cache| covering_ntt_slot(cache, requested_key),
        || {
            #[cfg(test)]
            {
                prepared
                    .ntt_slot_build_count
                    .fetch_add(1, Ordering::Relaxed);
                crate::cache::tests::run_build_hook()?;
            }
            build_ntt_slot_for_key(prepared.expanded.as_ref(), requested_key)
        },
        |cache, candidate| publish_ntt_slot(cache, requested_key, candidate, &mut retired),
    )?;
    drop(retired);
    record_ntt_profile_on_prepared(prepared, requested_key, profile)?;
    Ok(slot)
}

/// Smallest cached slot of `requested`'s ring dimension and domain whose
/// prefix covers the requested one.
fn covering_ntt_slot(
    cache: &HashMap<NttCacheKey, Arc<ErasedCpuNttCache>>,
    requested: NttCacheKey,
) -> Option<Arc<ErasedCpuNttCache>> {
    cache
        .iter()
        .filter(|(key, _)| {
            key.ring_d == requested.ring_d
                && key.domain == requested.domain
                && key.num_ring_elements >= requested.num_ring_elements
        })
        .min_by_key(|(key, _)| key.num_ring_elements)
        .map(|(_, slot)| Arc::clone(slot))
}

/// Insert `slot` and move the smaller prefixes of its ring dimension and
/// domain to `retired`, which the caller drops after releasing the lock.
fn publish_ntt_slot(
    cache: &mut HashMap<NttCacheKey, Arc<ErasedCpuNttCache>>,
    published: NttCacheKey,
    slot: Arc<ErasedCpuNttCache>,
    retired: &mut Vec<Arc<ErasedCpuNttCache>>,
) {
    cache.insert(published, slot);
    cache.retain(|key, slot| {
        let keep = key.ring_d != published.ring_d
            || key.domain != published.domain
            || key.num_ring_elements >= published.num_ring_elements;
        if !keep {
            retired.push(Arc::clone(slot));
        }
        keep
    });
}

impl<F: Field + CanonicalEncoding, E> CpuBackend<F, E> {
    /// Extension seam: external compute devices (a16z/jolt#2604).
    ///
    /// Adopt the shared-matrix NTT slots, tiled commit matrices and digit
    /// mat-vec devices `donor` has built when both backends own the same
    /// public matrix, and return whether they do. A donor slot this backend
    /// already covers is skipped; an adopted slot retires this backend's
    /// smaller prefixes of its ring dimension and domain, as a build would.
    /// Adopted entries share the donor's allocations.
    ///
    /// Backends own the same public matrix when their setups have equal seeds
    /// and equal matrix lengths. This relies on the [`AkitaExpandedSetup`]
    /// contract that the matrix is the seed's derived stream, which the
    /// checked constructors enforce and
    /// [`AkitaExpandedSetup::from_trusted_seed_derived_parts_unchecked`] and
    /// the public fields leave to the caller. A slot is a deterministic
    /// function of its matrix prefix, so an adopted slot equals the one this
    /// backend would build.
    pub fn adopt_shared_transforms(&self, donor: &Self) -> Result<bool, AkitaError> {
        let prepared = self.prepared()?;
        let donor = donor.prepared()?;
        let (ours, theirs) = (prepared.expanded.as_ref(), donor.expanded.as_ref());
        if ours.descriptor().setup_seed != theirs.descriptor().setup_seed
            || ours.shared_matrix().num_field_elements()
                != theirs.shared_matrix().num_field_elements()
        {
            return Ok(false);
        }
        let slots = donor
            .shared_ntt
            .lock()
            .map_err(|_| AkitaError::Internal("NTT cache lock poisoned".into()))?
            .clone();
        for &key in slots.keys() {
            record_ntt_profile_on_prepared(prepared, key, crt_i8_profile::<F>(key.ring_d)?)?;
        }
        let mut retired = Vec::new();
        {
            let mut cache = prepared
                .shared_ntt
                .lock()
                .map_err(|_| AkitaError::Internal("NTT cache lock poisoned".into()))?;
            for (key, slot) in slots {
                if covering_ntt_slot(&cache, key).is_none() {
                    publish_ntt_slot(&mut cache, key, slot, &mut retired);
                }
            }
        }
        drop(retired);
        #[cfg(target_arch = "aarch64")]
        {
            let poisoned = || AkitaError::Internal("tiled i16 cache lock poisoned".into());
            let tiled = donor.tiled_i16.lock().map_err(|_| poisoned())?.clone();
            let mut cache = prepared.tiled_i16.lock().map_err(|_| poisoned())?;
            for (key, matrix) in tiled {
                cache.entry(key).or_insert(matrix);
            }
        }
        prepared.adopt_digit_mat_vec_devices(donor)?;
        Ok(true)
    }
}

fn ensure_ntt_slot_on_prepared<F: Field + CanonicalEncoding>(
    prepared: &CpuPreparedSetup<F>,
    key: NttCacheKey,
) -> Result<(), AkitaError> {
    prepare_ntt_slot_on_prepared(prepared, key).map(|_| ())
}

pub(super) fn validate_digit_row_request(
    row_len: usize,
    row_width: usize,
    total_ring_elements: usize,
) -> Result<(), AkitaError> {
    if row_width == 0 {
        return Err(AkitaError::InvalidSetup(
            "prepared setup row width must be nonzero".to_string(),
        ));
    }
    let required = row_len.checked_mul(row_width).ok_or_else(|| {
        AkitaError::InvalidSetup(format!(
            "digit row request overflows: row_len={row_len} row_width={row_width}"
        ))
    })?;
    if required > total_ring_elements {
        return Err(AkitaError::InvalidSetup(format!(
            "digit row request needs {required} setup ring elements but prepared setup has {total_ring_elements}"
        )));
    }
    Ok(())
}

impl<F, E> ComputeBackendSetup<F> for CpuBackend<F, E>
where
    F: Field + CanonicalEncoding,
{
    type PreparedSetup = CpuPreparedSetup<F>;

    #[cfg(test)]
    fn prepare_expanded(
        &self,
        expanded: Arc<AkitaExpandedSetup<F>>,
    ) -> Result<Self::PreparedSetup, AkitaError> {
        Ok(CpuPreparedSetup::new(expanded))
    }

    fn ensure_ntt_slot(
        &self,
        prepared: &Self::PreparedSetup,
        key: NttCacheKey,
    ) -> Result<(), AkitaError> {
        ensure_ntt_slot_on_prepared(prepared, key)
    }

    fn ntt_requirement_is_cached(
        &self,
        _prepared: &Self::PreparedSetup,
        requirement: RoutedNttRequirement,
    ) -> Result<bool, AkitaError> {
        Ok(self.ntt_operation_uses_cache(requirement.cluster, requirement.routing_extent))
    }

    #[cfg(test)]
    fn release_built_ntt_slots(&self, prepared: &Self::PreparedSetup) -> Result<usize, AkitaError> {
        prepared.drop_built_ntt_slots()
    }

    fn prepared_expanded_setup<'a>(
        &self,
        prepared: &'a Self::PreparedSetup,
    ) -> &'a AkitaExpandedSetup<F> {
        prepared.expanded.as_ref()
    }
}
