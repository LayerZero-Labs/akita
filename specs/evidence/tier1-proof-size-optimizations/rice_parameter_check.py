#!/usr/bin/env python3
"""Checks of the two Rice parameter rules of the proof-size
specs (the parts are listed in README.md).

Part 5 fixes the Rice parameter of the carry payload with the rule

    rice(x) = smallest k with x * 10^8 <= 12863^2 * 4^k

for a variance bound x. For a centered Gaussian with standard deviation
sigma, rounded to integers, zigzag mapped and Rice coded with k low bits,
the expected length is smallest at the smallest k with
sigma <= 1.2863 * 2^k. The script

  1. finds, for each k from 2 to 10, the sigma at which k and k + 1 cost the
     same, and checks that it is 1.2863 * 2^k to within 0.005 * 2^k for k
     below 5 and to within 0.0001 * 2^k from k = 5 on; it also checks one
     variance next to a crossover where the rule is not the minimizer;
  2. checks the rule against a direct search on a grid of sigma;
  3. checks that the integer form rice(x) is the same rule.

Part 6 sends a one-byte Rice parameter in front of the terminal response
and accepts only the canonical one: the smallest k of the window
[max(0, k_s - 4), k_s + 2] that minimizes the payload, where k_s is the
scheduled parameter. The script

  4. checks that the window has at most seven values and contains k_s, so
     the canonical payload is never longer than today's;
  5. encodes random responses, decodes them, and checks that the verifier's
     three steps accept exactly one of the byte strings that the window's
     parameters give for the same response;
  6. checks that one pass over the response gives the bit count of every
     window parameter;
  7. reads the census and checks that the window contains the model's
     minimizer on every Euclidean-route terminal, and prints the bytes that
     the model saves on each profile. The census finds its minimizer by a
     direct search over [k_s - 3, k_s + 3] at the model variance rounded to
     thousandths. The script checks that the integer rule
     rice(ceil(3900 S / (4120 N))), which Alternative 1 of the spec would
     schedule, gives the same parameter on every one of those terminals;
  8. reads the measured payloads and checks that the canonical parameter of
     each proof is the integer rule at the measured mean square,
     rice(ceil(||z||^2 / N));
  9. checks the example of Invariant 1 on one infinity-route terminal of the
     census (8,192 coordinates, cap 1,981, scheduled parameter 8, budget
     12,288 B): the response with every coordinate equal to 512 takes
     13,312 B at the scheduled parameter, which `main` rejects, and
     12,288 B at parameter 9, which is canonical and fits the budget of
     Part 6 with its header byte.

It needs only the Python standard library.

    python3 specs/evidence/tier1-proof-size-optimizations/rice_parameter_check.py
"""
import csv
import math
import os
import random

THRESHOLD = 1.2863
HERE = os.path.dirname(os.path.abspath(__file__))
CENSUS = os.path.join(HERE, "sizing-census-72d0519a4.tsv")


def expected_bits(sigma, k):
    limit = int(12 * sigma) + 2
    total = weighted = 0.0
    for value in range(-limit, limit + 1):
        p = math.exp(-value * value / (2 * sigma * sigma))
        mapped = 2 * value if value >= 0 else -2 * value - 1
        total += p
        weighted += p * ((mapped >> k) + 1 + k)
    return weighted / total


def rule(sigma):
    k = 0
    while sigma > THRESHOLD * (1 << k):
        k += 1
    return k


def rice(variance):
    """The integer rule of Part 5."""
    k = 0
    while variance * 10**8 > 12863**2 * 4**k:
        k += 1
    return k


def zigzag(value):
    return 2 * value if value >= 0 else -2 * value - 1


def unzigzag(mapped):
    return mapped >> 1 if mapped % 2 == 0 else -((mapped + 1) >> 1)


def window(scheduled):
    high = scheduled + 2
    return max(0, high - 6), high


def bits(z, k):
    return sum((zigzag(v) >> k) + 1 + k for v in z)


def all_bits(z, low, high):
    """Bit count for every parameter of the window in one pass over z."""
    totals = [0] * (high - low + 1)
    for v in z:
        mapped = zigzag(v) >> low
        for index in range(high - low + 1):
            totals[index] += mapped + 1 + low + index
            mapped >>= 1
    return totals


def canonical(z, scheduled):
    low, high = window(scheduled)
    totals = all_bits(z, low, high)
    return low + totals.index(min(totals))


def encode(z, k):
    """[k: u8] followed by the Rice code of z, zero padded to a byte."""
    stream = []
    for v in z:
        mapped = zigzag(v)
        stream += [1] * (mapped >> k) + [0]
        stream += [(mapped >> i) & 1 for i in range(k)]
    stream += [0] * (-len(stream) % 8)
    body = bytes(sum(bit << i for i, bit in enumerate(stream[j:j + 8])) for j in range(0, len(stream), 8))
    return bytes([k]) + body


def verify(payload, count, scheduled):
    """The verifier of Part 6. Returns z, or None when it rejects."""
    low, high = window(scheduled)
    k = payload[0]
    if not low <= k <= high:
        return None
    stream = [(byte >> i) & 1 for byte in payload[1:] for i in range(8)]
    position, z = 0, []
    for _ in range(count):
        quotient = 0
        while position < len(stream) and stream[position]:
            quotient, position = quotient + 1, position + 1
        position += 1
        if position + k > len(stream):
            return None
        low_bits = sum(stream[position + i] << i for i in range(k))
        position += k
        z.append(unzigzag((quotient << k) | low_bits))
    # padding is zero and shorter than a byte
    if len(stream) - position >= 8 or any(stream[position:]):
        return None
    return z if k == canonical(z, scheduled) else None


def check_threshold():
    for k in range(2, 11):
        low, high = 0.5 * (1 << k), 4.0 * (1 << k)
        for _ in range(50):
            mid = (low + high) / 2
            if expected_bits(mid, k) < expected_bits(mid, k + 1):
                low = mid
            else:
                high = mid
        ratio = low / (1 << k)
        print(f"k = {k}: k and k + 1 cost the same at sigma = {low:.3f} = {ratio:.4f} * 2^k")
        assert abs(ratio - THRESHOLD) < 5e-3 if k < 5 else abs(ratio - THRESHOLD) < 1e-4, (k, ratio)
    checked = 0
    sigma = 6.0
    while sigma < 1500:
        best = min(range(0, 14), key=lambda k: expected_bits(sigma, k))
        # skip sigma within 0.5 percent of a threshold, where the two costs tie
        near = any(abs(sigma / (THRESHOLD * (1 << k)) - 1) < 5e-3 for k in range(14))
        if not near:
            assert best == rule(sigma) == rice(math.ceil(sigma * sigma)), (sigma, best, rule(sigma))
            checked += 1
        sigma *= 1.07
    print(f"rule equals the direct search at {checked} values of sigma")
    # next to a crossover the integer rule is not the exact minimizer
    x = 108434
    gap = expected_bits(math.sqrt(x), 9) - expected_bits(math.sqrt(x), 8)
    assert rice(x) == 9 and 0 < gap < 1e-5, (rice(x), gap)
    print(f"variance {x}: the rule gives 9, and 8 is shorter by {gap:.8f} bits per coordinate")


def check_canonical():
    rng = random.Random(6)
    accepted = 0
    for scheduled in range(0, 13):
        low, high = window(scheduled)
        assert low <= scheduled <= high and high - low <= 6
        for sigma in (0.3, 0.7 * 2**scheduled, 1.3 * 2**scheduled, 3.1 * 2**scheduled):
            z = [round(rng.gauss(0, sigma)) for _ in range(257)]
            assert all_bits(z, low, high) == [bits(z, k) for k in range(low, high + 1)]
            best = canonical(z, scheduled)
            assert bits(z, best) <= bits(z, scheduled)
            assert all(bits(z, k) > bits(z, best) for k in range(low, best))
            payloads = {k: encode(z, k) for k in range(low, high + 1)}
            results = {k: verify(payloads[k], len(z), scheduled) for k in payloads}
            assert results[best] == z
            assert all(result is None for k, result in results.items() if k != best)
            # a header outside the window is rejected before decoding
            assert verify(bytes([high + 1]) + payloads[best][1:], len(z), scheduled) is None
            accepted += 1
    print(f"canonical parameter: {accepted} responses, one accepted byte string each")


def check_census():
    saved = {}
    with open(CENSUS) as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            if row["level"] != "T" or row["route"] != "L2":
                continue
            scheduled, best = int(row["z_rice_low_bits"]), int(row["rice_best"])
            low, high = window(scheduled)
            assert low <= best <= high, row["logical_key"]
            coords = int(row["z_coords"])
            # the integer rule at the model variance is the census minimizer
            model_variance = -(-(int(row["response_l2_sq_cap"]) * 3900) // (4120 * coords))
            assert rice(model_variance) == best, row["logical_key"]
            gain = math.floor(coords * (float(row["rice_bits"]) - float(row["rice_best_bits"])) / 8) - 1
            saved.setdefault(row["profile"], []).append(gain)
    for profile, gains in sorted(saved.items()):
        gains.sort()
        print(f"{profile}: {len(gains)} Euclidean-route terminals, model bytes saved after the header byte "
              f"min/median/max {gains[0]}/{gains[len(gains) // 2]}/{gains[-1]}")


def check_measured():
    """Real proofs: the canonical parameter, the rule, and the bytes saved."""
    import re
    with open(os.path.join(HERE, "replan", "rice-measured.txt")) as handle:
        for line in handle:
            head = re.match(r"(\S+) coords=(\d+) sched_k=(\d+) payload=(\d+) budget=(\d+) l2sq=(\d+)", line)
            if not head:
                continue
            case = head.group(1)
            coords, scheduled, payload, budget, l2_sq = (int(head.group(i)) for i in range(2, 7))
            sizes = {int(k): int(v) for k, v in re.findall(r" k(\d+)=(\d+)", line)}
            assert sizes[scheduled] == payload
            low, high = window(scheduled)
            best = min((k for k in sizes if low <= k <= high), key=lambda k: (sizes[k], k))
            assert best == rice(math.ceil(l2_sq / coords)), case
            print(f"{case}: scheduled {scheduled} at {payload} B, canonical {best} at {sizes[best]} B, "
                  f"change with the header byte {sizes[best] + 1 - payload:+d} B, "
                  f"budget minus payload {budget - payload} B")


def check_admission_example():
    rows = []
    with open(CENSUS) as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            if (row["level"], row["route"], row["z_coords"], row["z_rice_low_bits"]) == ("T", "Linf", "8192", "8"):
                rows.append(row)
    assert len(rows) == 1
    row = rows[0]
    cap, budget = int(row["z_linf_cap"]), int(row["z_bytes"])
    assert (cap, budget) == (1981, 12288)
    z = [512] * 8192
    assert all(abs(v) <= cap for v in z)
    low, high = window(8)
    size = {k: -(-bits(z, k) // 8) for k in range(low, high + 1)}
    assert size[8] == 13312 > budget
    assert canonical(z, 8) == 9 and size[9] == size[10] == 12288 == budget
    assert size[9] + 1 == budget + 1
    print(f"{row['logical_key']}: every coordinate 512, {size[8]} B at the scheduled parameter 8 "
          f"(budget {budget} B), {size[9]} B at the canonical parameter 9, "
          f"{size[9] + 1} B with the header against the budget {budget + 1} B of Part 6")


def main():
    check_threshold()
    check_canonical()
    check_census()
    check_measured()
    check_admission_example()
    print("all checks hold")


if __name__ == "__main__":
    main()
