#!/usr/bin/env python3
"""Independent integer-mod-P oracle for a NONADMITTED four-cell root fixture.

This reads no Rust/generator implementation. The fixture tests the frozen
integrand, little-endian folding and degree18 coefficients, not PCS admission.
"""
import json
import sys

P = (1 << 128) - 275

def integrand(w, linear, negative, equality, other):
    products = []
    for low, high in ((-8, 8), (-4, 4)):
        value = 1
        for root in range(low, high):
            value = value * (w - root) % P
        products.append(value)
    return (linear*w + negative*w*(w+1) + 11*equality*((1-other)*products[0]+other*products[1])) % P

def interpolate(values):
    result = [0]*len(values)
    for i, y in enumerate(values):
        numerator, denominator = [1], 1
        for j in range(len(values)):
            if i == j:
                continue
            product = [0]*(len(numerator)+1)
            for k, coefficient in enumerate(numerator):
                product[k] = (product[k]-j*coefficient) % P
                product[k+1] = (product[k+1]+coefficient) % P
            numerator = product
            denominator = denominator*(i-j) % P
        scale = y*pow(denominator, -1, P) % P
        result = [(a+scale*c) % P for a, c in zip(result, numerator)]
    return result

def fixture():
    tables = [[-8, 7, 0, -1], [2, 3, 5, 7], [0, 0, 17, 19], [2, -4, -3, 6], [0, 0, 1, 1]]
    rounds = []
    for challenge in (5, 7):
        values = []
        for x in range(19):
            total = 0
            for i in range(0, len(tables[0]), 2):
                point = [(v[i]+(v[i+1]-v[i])*x) % P for v in tables]
                total = (total+integrand(*point)) % P
            values.append(total)
        rounds.append(interpolate(values))
        tables = [[(v[i]+(v[i+1]-v[i])*challenge) % P for i in range(0, len(v), 2)] for v in tables]
    return {"nonadmitted_fixture": True, "domain": 4, "initial_claim": P-2,
            "challenges": [5, 7], "round_coefficients": rounds,
            "witness_endpoint": tables[0][0], "output_claim": integrand(*(v[0] for v in tables))}

if __name__ == '__main__':
    data = fixture()
    if sys.argv[1:] == ['--rust']:
        print('// Generated independent NONADMITTED arithmetic fixture; see selected-root-kernel-reference.py.')
        print('const ROUND_COEFFICIENTS: [[u128; 19]; 2] = '+str(data['round_coefficients'])+';')
        print('const OUTPUT_CLAIM: u128 = '+str(data['output_claim'])+';')
        print('const WITNESS_ENDPOINT: u128 = '+str(data['witness_endpoint'])+';')
    elif not sys.argv[1:]:
        print(json.dumps(data, indent=2))
    else:
        raise SystemExit('usage: selected-root-kernel-reference.py [--rust]')
