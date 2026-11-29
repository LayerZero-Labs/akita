# Binary-root direct challenge tape

The binary-source root fold decodes its column challenges from one direct transcript tape (below), in place of a
squeezed seed expanded by indexed SHAKE256. It does not admit a PCS proof or change the 128-bit classical / 169-bit
quantum lattice policy. Other seed samplers remain in their original paths.

## Binary full support ball

`BinaryChallengeSampler::decode_direct_tape` accepts only the existing
degree-162 bounded-weight-46 profile, with cardinality
107268495235892251993000716928106195079952. A count W uses exactly
`18 * (4*W + 1024)` bytes. Each consecutive 18-byte little-endian slot supplies
its low 137 rank bits; its upper seven bits are ignored. Ranks at least the
cardinality are rejected. The first W accepted ranks select increasing weight
intervals, then colex subsets within each interval. The existing support-indexed
`Shake256V1` sign map is applied unchanged. It is a separate deterministic
helper namespace, not a seed expander for the support distribution.

The binary-source root fold (`FoldChallengeDistribution::BinaryRoot`, family
identity `\x01akita/binary-root/phi243/bounded46/direct-tape-v1`) uses this
codec. Its W = columns * polynomials coordinates decode from one message
of `18 * (4*W + 1024)` bytes, squeezed at the fold-challenge site right after
the response nonce and fold proof of work, where it previously squeezed a
32-byte seed for indexed SHAKE256 expansion. The prover preview, live replay
and verifier squeeze the same tape. An exhausted tape is a failed response
candidate for the prover and a rejection for the verifier. Proof bytes keep
their length; challenge values and every later squeeze change.

The decoder scans at most the finite pool of `4*W + 1024` slots and returns `None` on exhaustion. It rejects wrong
lengths, profiles, zero counts, arithmetic overflow and tapes above 2^24 bytes
before allocating outputs. The byte-slice API consumes a complete bounded tape;
it does not expose a lazy XOF reader. Downstream transcript code supplies the
raw tape after its separate gate prefix.

## Retained conditional data and evidence

Binary upper alignment bits, rejected ranks, acceptance positions and the
unused tail do not change when an accepted coordinate is refreshed.

`crates/akita-challenges/tests/direct_tape.rs` supplies a pinned raw-tape output hash, exhaustive small colex checks,
rank and shell boundaries above u128, nuisance preservation, wrong-profile/length tests and finite-pool exhaustion.
The pinned hash is SHA-256 of the decoded output for the SHAKE256 tape of the input label
`binary-source/direct-vector/v1` (36864 bytes): `f8fba71f32914a81c85d52eb49de242c8613443ed2846672fabaf72af093af1d`.
Its chain of trust: the same decoder first reproduced the independently (Python) derived hash
`1f6ba943902f811b1a92d2bfc6ead6d6e03f21cdc829358215623ddc5070702f` of an earlier input label, and the neutral
label's hash was then derived with that decoder. Binary output serializes LE16 weight followed by (LE16 position,
signed i8) terms. These are codec vectors, not full protocol or production-admission evidence.
