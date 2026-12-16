//! Binary (postcard) encoding of the zero-knowledge configuration, the codec of the verifier catalog view.

use akita_params::zk::{AkitaZkConfig, SigmaSamplerMode};
use serde::Serialize;

/// The four serialized fields of the configuration before the sampler mode existed.
#[derive(Serialize)]
struct FourFieldEncoding {
    cut_level: u32,
    response_digits: u32,
    rej1_alpha: u32,
    residual_ring_dimension: usize,
}

fn four_fields(rej1_alpha: u32) -> Vec<u8> {
    postcard::to_allocvec(&FourFieldEncoding {
        cut_level: 3,
        response_digits: 7,
        rej1_alpha,
        residual_ring_dimension: 256,
    })
    .unwrap()
}

#[test]
fn default_mode_binary_bytes_equal_the_four_field_encoding_and_round_trip() {
    let cfg = AkitaZkConfig::new(3, 7, 32, 256).unwrap();
    let bytes = postcard::to_allocvec(&cfg).unwrap();
    assert_eq!(bytes, four_fields(32));
    let (decoded, rest): (AkitaZkConfig, &[u8]) = postcard::take_from_bytes(&bytes).unwrap();
    assert!(rest.is_empty());
    assert_eq!(decoded, cfg);
}

#[test]
fn transport_mode_binary_encoding_round_trips_with_four_fields() {
    let cfg =
        AkitaZkConfig::new_with_sampler(3, 7, 32, 256, SigmaSamplerMode::TransportMod5).unwrap();
    let bytes = postcard::to_allocvec(&cfg).unwrap();
    assert_eq!(bytes, four_fields(32 | (1 << 24)));
    let (decoded, rest): (AkitaZkConfig, &[u8]) = postcard::take_from_bytes(&bytes).unwrap();
    assert!(rest.is_empty());
    assert_eq!(decoded, cfg);
    assert_eq!(decoded.rej1_alpha(), 32);
    assert_eq!(decoded.sampler_mode(), SigmaSamplerMode::TransportMod5);
}

#[test]
fn binary_word_with_unknown_mode_tag_is_rejected() {
    let bytes = four_fields(32 | (2 << 24));
    assert!(postcard::from_bytes::<AkitaZkConfig>(&bytes).is_err());
}
