//! Direct terminal checks over the revealed terminal response.

pub(crate) mod direct;
mod ntt;

#[cfg(feature = "labinius-trinomial")]
pub(crate) mod selected_cache;
