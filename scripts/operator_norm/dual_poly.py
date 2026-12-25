"""Exact construction of the dual polynomial of a certificate from its interpolation nodes.

make_cert.py chooses the nodes in floating point and builds the polynomial with these
functions; derive_dual.py rebuilds it from the nodes a certificate records. Standard library
only.
"""
from fractions import Fraction as F
from math import comb, floor

COEFFICIENT_BITS = 256
SHIFT = F(1, 1 << 64)


def interpolation_conditions(nodes, t, B, endpoints):
    """(point, value, derivative or None) for each condition of the module docstring of
    make_cert.py, in increasing order of the point."""
    conditions = [(node, F(0) if node < t else F(1), F(0)) for node in nodes]
    conditions.append((t, F(1), None))
    if 0 in endpoints:
        conditions.append((F(0), F(0), None))
    if B in endpoints:
        conditions.append((F(B), F(1), None))
    return sorted(conditions, key=lambda condition: condition[0])


def hermite_interpolant(conditions):
    """Monomial coefficients of the least-degree polynomial meeting `conditions`, a list of
    (point, value, derivative or None), by Newton divided differences with repeated points."""
    points, values, derivatives = [], [], {}
    for point, value, derivative in conditions:
        repeats = 1 if derivative is None else 2
        points += [point] * repeats
        values += [value] * repeats
        if derivative is not None:
            derivatives[point] = derivative
    n = len(points)
    for level in range(1, n):
        for i in range(n - 1, level - 1, -1):
            if points[i] == points[i - level]:
                values[i] = derivatives[points[i]]
            else:
                values[i] = (values[i] - values[i - 1]) / (points[i] - points[i - level])
    polynomial = [values[n - 1]]
    for i in range(n - 2, -1, -1):
        shifted = [F(0)] * (len(polynomial) + 1)
        for j, coefficient in enumerate(polynomial):
            shifted[j + 1] += coefficient
            shifted[j] -= points[i] * coefficient
        shifted[0] += values[i]
        polynomial = shifted
    return polynomial


def chebyshev_coefficients(polynomial, B):
    """Exact change of basis from sum_i p_i x^i to sum_j r_j T_j(2 x / B - 1)."""
    n = len(polynomial) - 1
    in_z = [F(0)] * (n + 1)
    for i, coefficient in enumerate(polynomial):
        for j in range(i + 1):
            in_z[j] += coefficient * F(B, 2) ** i * comb(i, j)
    result = [F(0)] * (n + 1)
    power = [F(1)] + [F(0)] * n  # z^k in the Chebyshev basis
    for k in range(n + 1):
        for j in range(k + 1):
            result[j] += in_z[k] * power[j]
        # z T_0 = T_1 and z T_j = (T_{j+1} + T_{j-1}) / 2.
        following = [F(0)] * (n + 2)
        following[1] += power[0]
        for j in range(1, k + 1):
            following[j + 1] += power[j] / 2
            following[j - 1] += power[j] / 2
        power = following[: n + 1]
    return result


def round_and_shift(coefficients):
    """Round each coefficient to the nearest multiple of 2^-COEFFICIENT_BITS and add SHIFT to
    the constant one. |T_j| <= 1 on [-1, 1], so the rounding moves the polynomial by at most
    len(coefficients) / 2^(COEFFICIENT_BITS + 1) there, which is less than SHIFT."""
    assert SHIFT > F(len(coefficients), 2 << COEFFICIENT_BITS)
    unit = 1 << COEFFICIENT_BITS
    rounded = [F(floor(coefficient * unit + F(1, 2)), unit) for coefficient in coefficients]
    rounded[0] += SHIFT
    return rounded


def dual_coefficients(nodes, t, B, endpoints):
    """The certificate's coefficients r_0..r_n of sum_j r_j T_j(2x/B - 1): the Hermite
    interpolant at the nodes, rounded and shifted."""
    polynomial = hermite_interpolant(interpolation_conditions(nodes, t, B, endpoints))
    return round_and_shift(chebyshev_coefficients(polynomial, B))
