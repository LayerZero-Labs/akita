# Protocol v9 compatibility fixture

Protocol v9 changes the transcript domains for every field. Extension-field
packing folds also send a collapse message and work nonce before the opening
payload. Instance descriptors and trusted schedules now use epoch 7.
Regenerate proofs and trusted schedules together.

`proof-v8.bin` is the 42,590-byte Keccak proof from the `fp128_onehot final=12:1`
case in `crates/akita-pcs/tests/golden_proof_digests.rs` at commit
`f7b9878ba935a367879a9aec031417b16663f0e1`. Its SHA3-256 digest is
`79d815aed68966d9b08bbf2cf9ac7e305e8e10ce660187e0300316741abab9ef`.
The test checks the current proof and rejects the previous proof for the
same opening. This case keeps the packing geometry fixed across epochs.
The same test records the v9 digests. Preserve the original v8 bytes.
