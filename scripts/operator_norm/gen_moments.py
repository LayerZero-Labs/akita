#!/usr/bin/env python3
"""Generate the modular spectral moments of a signed-unit shell.

usage: gen_moments.py D W DEGREE DIRECTORY [JOBS]

Compiles d128/moments_mod.cpp and runs it for the weight-W shell of Z[x]/(x^D + 1) once
per prime, writing DIRECTORY/moments_<prime>.txt with the residues of
C(D, W) * E[X^m] for m = 0..DEGREE, where X = |c(zeta)|^2 at a primitive 2D-th root zeta.

The primes are the largest primes below 2^61 that are congruent to 1 modulo 4096, in
decreasing order: as many as make their product exceed the a priori numerator bound
C(D, W) * W^(2 DEGREE), and one more that make_cert.py and check_cert.py use only as an
independent check. For each prime the least quadratic non-residue g is passed as the
generator; g^((p - 1) / (2 D)) is then a primitive 2D-th root for every power of two
D <= 2048.
"""
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from math import comb
from pathlib import Path

from check_cert import is_prime

ROOT_ORDER = 4096


def primes_with_generators(bound):
    """Primes in decreasing order whose product exceeds `bound`, then one more."""
    chosen, product = [], 1
    prime = (1 << 61) - (1 << 61) % ROOT_ORDER + 1
    while True:
        prime -= ROOT_ORDER
        if not is_prime(prime):
            continue
        generator = next(g for g in range(2, prime) if pow(g, (prime - 1) // 2, prime) == prime - 1)
        chosen.append((prime, generator))
        if product > bound:
            return chosen
        product *= prime


def main():
    if len(sys.argv) not in (5, 6):
        raise SystemExit(__doc__)
    d, w, degree = (int(argument) for argument in sys.argv[1:4])
    directory = Path(sys.argv[4])
    jobs = int(sys.argv[5]) if len(sys.argv) == 6 else 1
    primes = primes_with_generators(comb(d, w) * (w * w) ** degree)
    source = Path(__file__).resolve().parent / "d128" / "moments_mod.cpp"
    with tempfile.TemporaryDirectory(prefix="akita-opnorm-") as build_dir:
        executable = Path(build_dir) / "moments_mod"
        subprocess.run(
            ["c++", "-O3", "-std=c++20", str(source), "-o", str(executable)], check=True
        )

        def run(prime_and_generator):
            prime, generator = prime_and_generator
            arguments = [str(prime), str(generator), str(degree), str(d), str(w)]
            result = subprocess.run(
                [str(executable), *arguments], check=True, capture_output=True, text=True
            )
            (directory / f"moments_{prime}.txt").write_text(result.stdout)
            print(f"moments_{prime}.txt", flush=True)

        with ThreadPoolExecutor(jobs) as executor:
            list(executor.map(run, primes))
    print(f"{len(primes) - 1} reconstruction primes and one check prime")


if __name__ == "__main__":
    main()
