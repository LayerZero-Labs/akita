#!/usr/bin/env python3
"""Compare d128/moments_mod.cpp with exhaustive enumeration at the shapes the certificates use.

usage: validate_moment_generator.py

check_cert.py proves that a certificate's moments are the generator's outputs; that they are
the moments of the shell rests on the generator. For each case (d, w, m) below this compiles
the generator, runs it for the weight-w shell of Z[x]/(x^d + 1) through moment m, and compares
every residue with sum over supports of E_signs[X^k] mod p, X = c(a) c(a^-1) for a primitive
2d-th root a mod p, enumerated over every support and sign vector. d = 256 and d = 512 are the
dimensions of the D256 and D512 certificates; the small shells exercise weights up to 8. The
whole run takes about a minute. d128/validate_moment_generator.py is the d = 8, w = 3 check
through moment 4 that the D128 certificate cites.
"""
import itertools
import subprocess
import tempfile
from pathlib import Path

# A prime below 2^61 congruent to 1 modulo 4096, one of the D256 and D512 moduli.
PRIME = 2305843009213616129
CASES = [(256, 2, 12), (512, 2, 12), (16, 6, 12), (16, 8, 12), (32, 4, 12), (64, 3, 12)]


def least_non_residue(prime):
    return next(g for g in range(2, prime) if pow(g, (prime - 1) // 2, prime) == prime - 1)


def exhaustive(d, w, max_moment, prime, generator):
    root = pow(generator, (prime - 1) // (2 * d), prime)
    assert pow(root, d, prime) == prime - 1
    powers = [pow(root, e, prime) for e in range(2 * d)]
    inverse_sign_count = pow(2**w, prime - 2, prime)
    totals = [0] * (max_moment + 1)
    for support in itertools.combinations(range(d), w):
        for signs in itertools.product((-1, 1), repeat=w):
            value = sum(s * powers[p] for s, p in zip(signs, support)) % prime
            conjugate = sum(s * powers[(2 * d - p) % (2 * d)] for s, p in zip(signs, support))
            squared = value * conjugate % prime
            power = 1
            for k in range(max_moment + 1):
                totals[k] += power
                power = power * squared % prime
    return {k: total * inverse_sign_count % prime for k, total in enumerate(totals)}


def main():
    generator = least_non_residue(PRIME)
    source = Path(__file__).resolve().parent / "d128" / "moments_mod.cpp"
    with tempfile.TemporaryDirectory(prefix="akita-opnorm-") as build_dir:
        executable = Path(build_dir) / "moments_mod"
        subprocess.run(
            ["c++", "-O3", "-std=c++20", str(source), "-o", str(executable)], check=True
        )
        for d, w, max_moment in CASES:
            arguments = [str(PRIME), str(generator), str(max_moment), str(d), str(w)]
            lines = subprocess.run(
                [str(executable), *arguments], check=True, capture_output=True, text=True
            ).stdout.splitlines()[1:]
            generated = {int(line.split()[0]): int(line.split()[1]) for line in lines}
            expected = exhaustive(d, w, max_moment, PRIME, generator)
            assert generated == expected, f"d={d}, w={w}: {generated} != {expected}"
            print(f"PASS: generator matches exhaustive d={d}, w={w} shell through moment "
                  f"{max_moment}")


if __name__ == "__main__":
    main()
