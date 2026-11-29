//! Carrier-level binary field switching inside the caller's transcript.

#[cfg(target_arch = "x86_64")]
use akita_algebra::binary::BinaryField162;
use akita_algebra::binary::{
    field_switch::{batched_weights, carrier128, partial_evaluations},
    BinaryField128 as H, PackedBinary162,
};
use akita_error::AkitaError;
use akita_transcript::ProofChannel;
use akita_types::binary_source::{
    field_switch_challenge, field_switch_partials, field_switch_round, field_switch_terminal,
    BinaryKernelCarriers, BinarySourceDescriptor, BinaryTerminalClaim, BinaryWordClaim,
};

/// Carrier order of the field-switch source.
#[derive(Clone, Copy)]
enum Carriers<'a> {
    /// Padded carriers in the descriptor's low-column-bit order.
    Logical(&'a [u128]),
    /// Kernel order: column runs of `len / columns` rows.
    Kernel(&'a [u128], usize),
}

/// Prove one word claim after its statement has been bound by the opening.
/// `source` contains padded carriers in the descriptor's low-column-bit order.
/// The returned terminal must be authenticated by the owning grouped root.
pub fn prove_field_switch(
    descriptor: &BinarySourceDescriptor,
    claim: &BinaryWordClaim,
    source: &[u128],
    channel: &mut impl ProofChannel,
) -> Result<BinaryTerminalClaim, AkitaError> {
    claim.validate(descriptor)?;
    let point = claim.carrier_point(descriptor)?;
    if carrier128::available() && point.len() >= 2 {
        return prove_fused(
            descriptor,
            claim,
            &point,
            Carriers::Logical(source),
            channel,
        );
    }
    prove_reference(descriptor, claim, &point, source, channel)
}

/// [`prove_field_switch`] from the commitment's kernel-order carriers, without
/// a logical-order copy on the fused path.
pub fn prove_field_switch_kernel(
    descriptor: &BinarySourceDescriptor,
    claim: &BinaryWordClaim,
    source: &BinaryKernelCarriers,
    channel: &mut impl ProofChannel,
) -> Result<BinaryTerminalClaim, AkitaError> {
    claim.validate(descriptor)?;
    let point = claim.carrier_point(descriptor)?;
    if source.columns() != descriptor.index_map().columns() {
        return Err(AkitaError::InvalidInput(
            "field-switch source column count mismatch".into(),
        ));
    }
    if carrier128::available() && point.len() >= 2 && source.columns() >= 2 {
        let carriers = Carriers::Kernel(source.carriers(), source.columns());
        return prove_fused(descriptor, claim, &point, carriers, channel);
    }
    prove_reference(descriptor, claim, &point, &source.to_logical(), channel)
}

/// The same proof with the pass-fused carrier kernels: column sums split by
/// carrier parity give the partials and the first round, one pass binds the
/// first variable, and each later pass binds and computes the next round.
fn prove_fused(
    descriptor: &BinarySourceDescriptor,
    claim: &BinaryWordClaim,
    point: &[H],
    source: Carriers<'_>,
    channel: &mut impl ProofChannel,
) -> Result<BinaryTerminalClaim, AkitaError> {
    let span = tracing::info_span!("binary_field_switch_partials").entered();
    let columns = match source {
        Carriers::Logical(carriers) => carrier128::CarrierColumns::new(carriers, point)?,
        Carriers::Kernel(carriers, count) => {
            carrier128::CarrierColumns::new_kernel(carriers, count, point)?
        }
    };
    let partials = columns.partials();
    drop(span);
    if claim.reconstructed_value(descriptor, &partials)? != claim.decoded_value() {
        return Err(AkitaError::InvalidInput(
            "incorrect binary word claim".into(),
        ));
    }
    let partials = field_switch_partials(channel, partials.values())?;
    let lambda = (0..7)
        .map(|_| field_switch_challenge(channel))
        .collect::<Result<Vec<_>, _>>()?;
    let mut product = partials.batch(&lambda)?;
    let _span = tracing::info_span!("binary_field_switch_rounds").entered();
    let mut z = Vec::with_capacity(point.len());
    let [c0, c2] = columns.first_message(&lambda)?;
    let coordinate = field_switch_round(channel, &mut product, c0, c2)?;
    z.push(coordinate);
    #[cfg(target_arch = "x86_64")]
    let value = implicit_rounds(
        source,
        point,
        &lambda,
        coordinate,
        &mut product,
        &mut z,
        channel,
    )?;
    #[cfg(not(target_arch = "x86_64"))]
    let value = {
        let (mut a, mut b, mut message) = tracing::info_span!("binary_field_switch_bind")
            .in_scope(|| match source {
                Carriers::Logical(carriers) => {
                    carrier128::bind_first(carriers, point, &lambda, coordinate)
                }
                Carriers::Kernel(carriers, count) => {
                    carrier128::bind_first_kernel(carriers, count, point, &lambda, coordinate)
                }
            })?;
        let (mut spare_a, mut spare_b) = (Vec::new(), Vec::new());
        loop {
            let coordinate = field_switch_round(channel, &mut product, message[0], message[1])?;
            z.push(coordinate);
            if let [even, odd] = a[..] {
                break even + coordinate * (even + odd);
            }
            message = carrier128::fold_round(&a, &b, coordinate, &mut spare_a, &mut spare_b)?;
            std::mem::swap(&mut a, &mut spare_a);
            std::mem::swap(&mut b, &mut spare_b);
        }
    };
    drop(_span);
    field_switch_terminal(
        channel, descriptor, claim, point, &lambda, &z, product, value,
    )
}

/// The rounds after the first on x86-64, with the batched weights kept
/// implicit (`carrier128::fold_round_implicit`): each pass stores only the
/// bound source table, which halves the memory traffic and allocations of the
/// passes on hosts where memory, not carryless multiplication, bounds them.
/// Returns the terminal value of the bound source.
#[cfg(target_arch = "x86_64")]
fn implicit_rounds(
    source: Carriers<'_>,
    point: &[H],
    lambda: &[BinaryField162],
    coordinate: BinaryField162,
    product: &mut BinaryField162,
    z: &mut Vec<BinaryField162>,
    channel: &mut impl ProofChannel,
) -> Result<BinaryField162, AkitaError> {
    let (mut a, mut weights, mut message) = tracing::info_span!("binary_field_switch_bind")
        .in_scope(|| match source {
            Carriers::Logical(carriers) => {
                carrier128::bind_first_implicit(carriers, point, lambda, coordinate)
            }
            Carriers::Kernel(carriers, count) => {
                carrier128::bind_first_kernel_implicit(carriers, count, point, lambda, coordinate)
            }
        })?;
    let mut spare = Vec::new();
    loop {
        let coordinate = field_switch_round(channel, product, message[0], message[1])?;
        z.push(coordinate);
        if let [even, odd] = a[..] {
            return Ok(even + coordinate * (even + odd));
        }
        message = carrier128::fold_round_implicit(&a, &mut weights, coordinate, &mut spare)?;
        std::mem::swap(&mut a, &mut spare);
    }
}

/// The table-materializing prover; also the oracle for the fused kernels.
fn prove_reference(
    descriptor: &BinarySourceDescriptor,
    claim: &BinaryWordClaim,
    point: &[H],
    source: &[u128],
    channel: &mut impl ProofChannel,
) -> Result<BinaryTerminalClaim, AkitaError> {
    let mut equality = Vec::new();
    let span = tracing::info_span!("binary_field_switch_partials").entered();
    let partials = partial_evaluations::<H>(source, point, &mut equality)?;
    drop(span);
    if claim.reconstructed_value(descriptor, &partials)? != claim.decoded_value() {
        return Err(AkitaError::InvalidInput(
            "incorrect binary word claim".into(),
        ));
    }
    let partials = field_switch_partials(channel, partials.values())?;
    let lambda = (0..7)
        .map(|_| field_switch_challenge(channel))
        .collect::<Result<Vec<_>, _>>()?;
    let mut product = partials.batch(&lambda)?;
    let _span = tracing::info_span!("binary_field_switch_rounds").entered();
    let mut a = PackedBinary162::new();
    a.refill_binary_words(source);
    let mut b = PackedBinary162::new();
    batched_weights::<H>(&equality, &lambda, &mut b)?;
    let mut z = Vec::with_capacity(point.len());
    for _ in point {
        let [c0, _, c2] = a.round_product(&b, product).ok_or_else(|| {
            AkitaError::Internal("invalid field-switch sumcheck table shape".into())
        })?;
        let coordinate = field_switch_round(channel, &mut product, c0, c2)?;
        a.fold_in_place(coordinate);
        b.fold_in_place(coordinate);
        z.push(coordinate);
    }
    let value = a
        .get(0)
        .ok_or_else(|| AkitaError::Internal("empty carrier terminal".into()))?;
    field_switch_terminal(
        channel, descriptor, claim, point, &lambda, &z, product, value,
    )
}
