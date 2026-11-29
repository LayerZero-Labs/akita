# Selected direct challenge tapes

This confidential selected codec implements the frozen PCS bundle in
`specs/magnetar-selected`. It does not admit a PCS proof or change the selected
128-bit classical / 169-bit quantum lattice policy. The binary-source root
fold also decodes its column challenges with the binary codec (below); the
other unselected seed samplers remain in their original paths.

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
codec too. Its W = columns * polynomials coordinates decode from one message
of `18 * (4*W + 1024)` bytes, squeezed at the fold-challenge site right after
the response nonce and fold proof of work, where it previously squeezed a
32-byte seed for indexed SHAKE256 expansion. The prover preview, live replay
and verifier squeeze the same tape. An exhausted tape is a failed response
candidate for the prover and a rejection for the verifier. Proof bytes keep
their length; challenge values and every later squeeze change.

The selected root has W=256, 2048 slots and 36864 raw bytes. The decoder scans
at most that finite pool and returns `None` on exhaustion. It rejects wrong
lengths, profiles, zero counts, arithmetic overflow and tapes above 2^24 bytes
before allocating outputs. The byte-slice API consumes a complete bounded tape;
it does not expose a lazy XOF reader. Downstream transcript code supplies the
raw tape after its separate gate prefix.

## Root projection

`BinaryChallengeSampler::decode_projection_tape` reads one global 439552-byte
pool of 109888 LE32 slots. Accept x below 4294933648 = 16*q, q=268433353, and
emit x modulo q. The first 27216 accepted residues form seven consecutive rows
of 3888 coordinates. There is no cursor restart or separate pool per row.
Wrong lengths error and fewer than 27216 accepted slots return `None`.

## Ordinary dyadic folds

`SparseChallengeStream::selected_ordinary` uses the existing canonical sparse
stream with rejection `None`. D64 fixes (31,10), with 87 support-rank bits and
41 sign bits; D128 fixes (31,0), with 98 support-rank bits and 31 sign bits.
Each coordinate consumes exactly 128 or 129 contiguous little-endian bits,
with signs low and the colex rank high. It uses the first power-of-two subset
of the shell, not the complete shell. No operator-norm predicate or measured
acceptance rate participates.

The first joint fold uses D128 for all 319 coordinates: 256 setup coordinates
then 63 ordinary coordinates. Their fixed byte ranges are 4128 and 1016 bytes,
total 5144. The final high bit is nuisance. No intervening seed, draw, filter
or padding slot is introduced. Existing sparse decoding owns all arithmetic.

## Retained conditional data and evidence

Binary upper alignment bits, rejected ranks, acceptance positions and the
unused tail do not change when an accepted coordinate is refreshed. Projection
likewise retains rejected slots, the global acceptance pattern and the tail.
Every projection residue has exactly 16 raw accepted preimages; an inverse
conditional sampler may choose among them with private helper coins. Once
fixed, a coordinate refresh replaces c+u*q by c'+u*q, retaining that same
quotient u along with every other coordinate and nuisance. Those coins are
simulator randomness and add no public challenge entropy or work credit.
Neither decoder provides a cryptographic random source for such coins.
Ordinary coordinate refresh preserves its peers and the final word padding.

`selected_direct_tape` supplies independent Python-derived raw-tape output
hashes, exhaustive small colex checks, rank and shell boundaries above u128,
all 16 projection preimages, row-boundary and coordinate mutations, nuisance
preservation, wrong-profile/length/codec tests and finite-pool exhaustion.
The fixed vector hashes are over SHAKE256 with 32 output bytes; inputs are
`magnetar/T46/direct-vector/v1` (36864 bytes),
`magnetar/T46/projection-vector/v1` (439552 bytes), and ordinary byte i is
`(73*i+19) mod 256`. Binary output serializes LE16 weight followed by
(LE16 position, signed i8) terms; ordinary output uses LE32 positions;
projection output is consecutive LE32 residues. These are codec vectors,
not full protocol or production-admission evidence.
