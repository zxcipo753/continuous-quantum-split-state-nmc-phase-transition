#!/usr/bin/env python3
"""Exact finite checks for the statistical and computational constructions.

Part I covers channel identities, stopping, coherent histories and rate constraints.
Part II covers sampling, headers, authentication and joint-record identities.
Part III covers matched prefixes, initialization, label and parameter examples,
and an independent small authentication and stopping calculation.
Part IV checks paired columns, coherent openings, the ordered resolvent
identity, small polynomial evaluations, rectangles and rate arithmetic.

The lattice sampler, shift checks and small signed-header routines adapt
Qian Peng and Peiwei Wu, Continuous Split-State Non-Malleable Codes under
Persistent Entanglement, Part II (CC BY 4.0, https://creativecommons.org/licenses/by/4.0/).
https://doi.org/10.5281/zenodo.25823447
Changes include the payload-free signed string, key lengths, both storage
allocations, the authentication circuits and the quantum transcript tests.
No test of a hardness assumption or assertion of practical security.
"""

from bisect import bisect_right
from collections import Counter, defaultdict
from fractions import Fraction as F
from itertools import accumulate, permutations, product
from math import factorial
from random import Random
from typing import NamedTuple


if not __debug__:
    raise RuntimeError("Run without -O so that all exact assertions are active.")


def check(condition, reason):
    if not condition:
        raise AssertionError(reason)


# Part I. Statistical channels and storage.

def pairs(n):
    return product(range(n), repeat=2)


def basis(d, t):
    return list(product(range(d), repeat=t))


def partial_choi(state, keep):
    """Unnormalized partial trace, with sparse matrices indexed by tuples."""
    out = defaultdict(F)
    for (x, y), z in state.items():
        if all(x[i] == y[i] for i in range(len(x)) if i not in keep):
            out[tuple(x[i] for i in keep), tuple(y[i] for i in keep)] += z
    return out


def trace(state):
    return sum(z for (x, y), z in state.items() if x == y)


def bell_score(state, d, j):
    marginal = partial_choi(state, [0, j+1])
    return sum(marginal[(a, a), (b, b)] for a, b in pairs(d)) / d


def pure_uniform(words):
    return {(x, y): F(1, len(words)) for x, y in product(words, repeat=2)}


def honest_reads(d, t):
    # Gram columns of the d-normalized Bell embeddings, allowing BOT=d.
    cols = {}
    for j in range(t):
        for v in basis(d+1, t-1):
            cols[j, v] = {(a,)+v[:j]+(a,)+v[j:] for a in range(d)}
    rows = {c: sum(F(len(v & w), d) for w in cols.values()) for c, v in cols.items()}
    for (_, v), z in rows.items():
        check(z == 1 + F(t-1-v.count(d), d), "BOT changes the row sum")
    check(max(rows.values()) == 1+F(t-1, d), "Bell operator bound")
    # Positive Choi matrix: sum outer products over spectator permutations.
    rho = defaultdict(F)
    for v in basis(d, t-1):
        vector = defaultdict(int)
        for w in permutations(v):
            for j in range(t):
                for x in cols[j, w]:
                    vector[x] += 1
        for x, y in product(vector, repeat=2):
            rho[x, y] += vector[x]*vector[y]
    z = trace(rho)
    rho = {key: val/z for key, val in rho.items()}
    ref = partial_choi(rho, [0])
    check(all(ref[(a,), (b,)] == F(int(a == b), d) for a, b in pairs(d)), "TP")
    optimum = F(d+t-1, d*t)
    check(all(bell_score(rho, d, i) == optimum for i in range(t)), "attainment")
    # For the delayed channel, the prefix has no correlation with the reference.
    delayed = pure_uniform(cols[t-1, (0,)*(t-1)])
    for j in range(t):
        check(bell_score(delayed, d, j) == (1 if j == t-1 else F(1, d*d)), "routing")
    prefix = partial_choi(delayed, list(range(t)))
    check(trace(prefix) == 1 and len(prefix) == d, "prefix size")
    check(all(x == y and x[1:] == (0,)*(t-1) and z == F(1, d)
              for (x, y), z in prefix.items()), "prefix decoupling")
    # Perform a basis-copy isometry and discard its one extra memory register.
    ghz = pure_uniform([(a,)*(t+2) for a in range(d)])
    measured = partial_choi(ghz, list(range(t+1)))
    check(all(bell_score(measured, d, i) == F(1, d) for i in range(t)), "dephasing")
    return optimum


def stopped_test(t):
    # Two actual local list isometries on the toy encoding |x> -> |x,x>.
    # The decoder accepts equal basis labels coherently and rejects inequality.
    # This toy has no non-malleability guarantee.
    bot = 2
    def list_isometry(x, side, fail, release):
        ls = [0]*t
        if fail < t:
            ls[fail] = side
        if release < t:
            ls[release] = x
        return ls, x if release == t else 0

    for j in range(t+1):
        route = t-1 if j == t else min(j+1, t)
        words = []
        for a in range(2):
            left, ma = list_isometry(a, 0, j, route)
            right, mb = list_isometry(a, 1, j, route)
            record, trash, dead = [], [ma, mb], False
            for x, y in zip(left, right):
                dead |= x != y
                record.append(bot if dead else x)
                trash.extend((x, y) if dead else (0, 0))
            if j+1 < t:
                check(left[j+1] == right[j+1] == a, "valid submission following rejection")
                check(record[j+1] == bot, "no reopening")
            words.append((a,)+tuple(record)+tuple(trash))
        rho = partial_choi(pure_uniform(words), list(range(t+1)))
        check(trace(rho) == 1, "stopped trace")
        for x, y in rho:
            check(all(x[i+1] == y[i+1] == bot for i in range(j, t)), "dead suffix")
        if j < t:
            check(all(x == y and v == F(1, 2) for (x, y), v in rho.items()), "erasure")
        else:
            check(bell_score(rho, 2, route) == 1, "surviving output")
    # Test each one-slot inverse on the four matrix units. The tensor identity
    # follows analytically by factorization.
    # Trace loss represents rejection, with no renormalization.
    for i in range(t):
        eta, fallback = F(i+1, 2*i+5), F(1, 5)
        success = eta + fallback
        for j in range(4):
            x = [F(int(l == j)) for l in range(4)]
            def dep(matrix):
                tr = matrix[0]+matrix[3]
                return [tr/2, F(0), F(0), tr/2]
            y = [eta*a + fallback*b for a, b in zip(x, dep(x))]
            recovered = [(a - fallback*b/success)/eta for a, b in zip(y, dep(y))]
            check(x == recovered and success < 1, "subchannel inverse on matrix units")
    # Exhaust the weights of a memoryless rejection process. A successful
    # prefix has its original mass, including all later continuation events.
    alpha = [F(i+2, i+4) for i in range(t)]
    masses = defaultdict(F)
    for path in product([False, True], repeat=t):
        p = F(1)
        for ok, a in zip(path, alpha):
            p *= a if ok else 1-a
        s = next((i for i, ok in enumerate(path) if not ok), t)
        masses[s] += p
    prefix = F(1)
    for i in range(t):
        check(masses[i] == prefix - prefix*alpha[i], "prefix subtraction")
        prefix *= alpha[i]
    check(masses[t] == prefix and sum(masses.values()) == 1, "terminal mass")


def joint_witness(t):
    if t == 1:
        return
    # A uniformly random Pauli label and the corresponding encrypted qubit.
    # Both individual slots are independent of the input. Joint decryption
    # recovers an ebit. Here the first slot dimension is four (a toy wire).
    rho = defaultdict(F)
    for x, z in pairs(2):
        for a, b in pairs(2):
            rho[(a, 2*x+z, a^x), (b, 2*x+z, b^x)] += F((-1)**(z*(a+b)), 8)
    for slot, d in ((1, 4), (2, 2)):
        marginal = partial_choi(rho, [0, slot])
        for a, b in pairs(2):
            for x, y in pairs(d):
                check(marginal[(a, x), (b, y)] == F(int(a == b and x == y), 2*d),
                      "marginal privacy")
    decoded = defaultdict(F)
    for ((a, key, l), (b, key2, r)), p in rho.items():
        x, z = divmod(key, 2)
        check(key == key2, "classical key")
        decoded[(a, l^x), (b, r^x)] += p*(-1)**(z*((l^x)+(r^x)))
    check(bell_score(decoded, 2, 0) == 1, "joint output keeps the entire input")


def pauli_history(t):
    # One extracted qubit, t-1 gauge qubits, one external spectator qubit.
    # Test all extracted-qubit matrix units at equal gauge indices. Unequal
    # gauge indices vanish on tracing. Spectator labels repeat the coefficient.
    n = 2**(t+1)
    copies = 0
    for x, y in pairs(n):
        a, b = x & 1, y & 1
        if (x >> 1) & ((1 << (t-1))-1) != (y >> 1) & ((1 << (t-1))-1):
            continue
        for i, j in pairs(2):
            for l, m in pairs(2):
                # sqrt(2)|i><j| has coefficient (-1)^(j*z)/sqrt(2)
                # in {X^u Z^z}. Two 1/sqrt(2)'s combine to 1/2.
                u, v = i^j, l^m
                actual = sum(F((-1)**((j+a)*z+(m+b)*w), 8) *
                             int((a^u) == (b^v)) for z, w in pairs(2))
                expected = F(int(i == l and j == a and m == b), 2)
                check(actual == expected, "Pauli to matrix-unit change")
                copies += 1
    # Exact Pauli twirl of a cross matrix, testing all four single-qubit units.
    for a, b in pairs(2):
        for i, j in pairs(2):
            value = sum(F((-1)**(z*(a+b)), 4)*int((a^u, b^u) == (i, j))
                        for u, z in pairs(2))
            check(value == F(int(a == b and i == j), 2), "Pauli twirl")
    return copies


def asymmetric_cross(t):
    # Test the one-sided twirl for a maximally entangled h on QD and l supported
    # on an initial r-dimensional diagonal. Both have a fixed E factor.
    n = 1 << t
    for r in (1, n//2, n):
        partial_sqrt_norm = sum(F(1, n*n) for _ in range(n))
        check(partial_sqrt_norm == F(1, n), "order witness for h")
        mean = F(0)
        for u, v in pairs(n):
            # X^u Z^v, phases cancel in the squared overlap.
            inner = sum((-1)**(bin(v & i).count("1")) for i in range(r) if i^u == i)
            mean += F(inner*inner, n*r*n*n)
        check(mean == F(1, n*n) and mean <= F(1, n), "asymmetric twirl")
    # Test a signed row-span projection on two real 4-dimensional amplitude rows with unequal
    # diagonal densities. Their cross can nevertheless be exactly scalar.
    f = [F(z, 5) for z in (1, 2, 2, 4)]
    g = [F(z, 5) for z in (4, 2, 2, 1)]
    if t > 1:
        g[0], g[t-1] = g[t-1], g[0]
    # Columns index the discarded side. First flag has four columns,
    # second has the old discarded label, old input and fresh Bell half.
    def flagged(v, sign, i):
        row = [F(int(j == i))*v[i] for j in range(4)]
        return row + [sign*v[j]*int(j == k and p == i)/2
                      for j, k, p in product(range(4), repeat=3)]
    def dot(x, y):
        return sum(a*b for a, b in zip(x, y))
    s = [flagged(f, 1, i) for i in range(4)]
    l = [flagged(g, -1, i) for i in range(4)]
    for i, j in pairs(4):
        check(dot(s[i], l[j]) == int(i == j)*(f[i]*g[i]-dot(f, g)/4),
              "signed flag cross matrix")
        if i != j:
            check(dot(l[i], l[j]) == 0, "projector rows")
    # P projects onto the row span of l, so (I-P)l=0.
    loss = sum(dot(s[i], l[j])**2/dot(l[j], l[j]) for i, j in pairs(4))
    err = sum(abs(dot(s[i], l[i])) for i in range(4))
    check(loss <= err and (err == 0) == (t == 1), "discarded-side separation")
    return err


def successive_cuts():
    # W has six lab columns. Its j-th column has O2=j and is supported on
    # |00>,|11> of O1 x input copy. Store its outer product, avoiding roots.
    # It is the Bell insertion of an actual contraction, as checked below.
    def projector(a, b):
        return [[F(x*y, a*a+b*b) for y in (a, b)] for x in (a, b)]

    def times(x, mat):
        return [[x*z for z in row] for row in mat]

    def mul(l, r):
        return [[sum(l[i][k]*r[k][j] for k in range(2)) for j in range(2)]
                for i in range(2)]

    phi = projector(1, 1)
    extra = times(F(4, 7), projector(1, -2))
    cols = [phi] + [extra]*5
    # Tracing O1 leaves a diagonal matrix on O2 x input copy.
    def norm_m1(columns):
        return max(c[i][i] for c in columns for i in range(2))

    before = norm_m1(cols)
    # Unfolding multiplies squared column norms by two. Outputs are orthogonal.
    check(2*before == 1 and before < F(3, 5), "valid V and first cut")
    # Tracing O2 gives a two-dimensional support on O1 x input copy.
    m2 = [[sum(c[i][j] for c in cols) for j in range(2)] for i in range(2)]
    low, high = projector(3, 1), projector(1, -3)
    check(mul(m2, low) == times(F(6, 7), low), "low spectral value")
    check(mul(m2, high) == times(3, high), "high spectral value")
    def cut(p):
        return [mul(mul(p, c), p) for c in cols]
    after = norm_m1(cut(low))
    check(after == F(18, 25) > F(3, 5), "second cut spoils the first")
    check(2*norm_m1(cut(high)) <= 8, "unfolding bound for high projection")
    for orig, hi, lo in zip(cols, cut(high), cut(low)):
        check(sum(orig[i][i] - hi[i][i] - lo[i][i] for i in range(2)) == 0,
              "cut energy identity")
    return before, after


def counting(t):
    # Finite lattice check of the last entropy argument, in half-information units.
    minimum = 1000
    k = 6
    for a, b in product(range((t+1)*k+1), repeat=2):
        for ia in range(k+1):
            for ib in range(k-ia+1):
                x, y = k-ib, k-ia
                if a < x or b < y or a+b < k:
                    continue
                if ia > max(0, a-t*x) or ib > max(0, b-t*y):
                    continue
                if any(max(0, a-r*x)+max(0, b-(t-r)*y) < k for r in range(t+1)):
                    continue
                minimum = min(minimum, a+b)
    check(minimum == (t+1)*k, "discrete necessary inequalities")
    return F(k, minimum)


def statistical_checks():
    for t in (1, 2, 3):
        vals = [honest_reads(d, t) for d in (2, 3)]
        stopped_test(t)
        joint_witness(t)
        units = pauli_history(t)
        err = asymmetric_cross(t)
        print("T=%d  Bell optimum d=2,3: %s, %s   history entries=%d   flag error=%s   lattice rate=%s"
              % (t, vals[0], vals[1], units, err, counting(t)))
    print("Two-slot environmental norm before/after second cut: %s -> %s" % successive_cuts())
    print("PASS  exact finite channel, reference, stopping and entropy checks")


# Part II. Classical parameters, authentication and ordered records.

def params(lam):
    r = (lam - 1).bit_length()
    v = 1 << r
    B = v * v
    w = 8 * r
    q = 1 << w
    h = lam * w
    c = (lam + 1) * w
    M = c + 4 * lam
    a = 3 * h
    d = 2 * a + 4 * lam
    D = d + a - 1
    H = 4 * h**2 + 2 * h * D * c + D + h * D * M
    return r, v, B, w, q, h, c, M, a, d, D, H


def check_lengths():
    # Reference lengths from the field counts on both sides of width changes.
    fixtures = {
        16: (512, 544, 608, 1536, 3136, 4671, 4057125439),
        17: (680, 720, 788, 2040, 4148, 6187, 9375408267),
        32: (1280, 1320, 1448, 3840, 7808, 11647, 60951123327),
        33: (1584, 1632, 1764, 4752, 9636, 14387, 114593182835),
        1025: (90200, 90288, 94388, 270600, 545300, 815899, 20235757852743099),
    }
    lengths = set(range(16, 513))
    for j in range(4, 21):
        lengths.update(i for i in (2**j - 1, 2**j, 2**j + 1) if i >= 16)
    for lam in sorted(lengths):
        r, v, B, w, q, h, c, M, a, d, D, H = params(lam)
        check(v // 2 < lam <= v and q == v**8, "polynomial modulus")
        check(4 * lam <= 2 * h and M <= 2 * h, "sample projection")
        check(4 * M * B < q and 2 * h * B <= 16 * v**4, "noise budget")
        check(4 * (4 * h * B + 1) < q, "uniform column probability")
        # Certify 2 h rho < 1/4, without materializing very large powers.
        check((8 * h).bit_length() <= B // 2 - 1, "two-sided tail")
        p_M = M * (2 * r + 2) + 2 * lam
        # A rational upper bound for log2(2B+1) is 2r + 3/2.
        check((2*B+1)**2 < 2**(4*r+3), "product alphabet bound")
        check(2*p_M - M*(4*r+3) > 4*lam, "setup grid margin")
        check(4*h - 4*lam*(4*r+3) > 16*(r-1)*lam, "pad grid margin")
        check(B // 2 - 1 >= 4 * lam, "truncation below rounding bound")
        check((2 * h * (2 * B + 2)).bit_length() <= 2 * lam,
              "product sampling error bound")
        # Each of the two statistical costs is below 2^(-lambda/2) on
        # this grid, using T = h*D as a concrete horizon for the second.
        squared_bits = ((h * D)**2).bit_length()
        check(squared_bits <= M - c - lam, "array error after all entries")
        check(squared_bits <= d - 2*a - lam, "prefix error after h*D steps")
        # Count source bits by actual row widths and binary opening lengths.
        cols = (lam+1)*w
        hash_images = 2*h*lam*w
        signature = h*(2*h)
        array_and_local = h*(d+a-1)*(2*cols+M)
        serialized = hash_images + signature + array_and_local + (d+a-1)
        check(H == serialized, "serialized length")
        if lam in fixtures:
            check((h,c,M,a,d,D,H) == fixtures[lam], "parameter transition fixture")
        crs = 2 * h**2 + 4 * lam * h + 2 * h * M * c
        check(crs <= 2 * H, "public string length")
        # Count encoded fields before computing the limiting-family rate.
        t = lam
        k = lam * (H + 2*t)
        width = H + 2*t + k
        check(F(k, 2*width) == F(1, 2) - F(1, 2*(lam+1)), "balanced rate")
        check(F(k, width+H) > F(lam, lam+2), "unbalanced rate")
        check(F(2*H, 4*H+2*t) == 1/(2+F(t,H)), "no balancing field")
        check(F(k, width+H+crs) > F(lam, lam+4), "charged CRS")
        for size in (1, h, 2*H, k):
            ell = 2*t*size+t*t+2*(size+2*t)
            check(ell == (t+size)**2-size**2+2*size+4*t, "key layout")
            J = (ell+h-1)//h
            check((J-1)*h < ell <= J*h, "expansion length")
    print("PASS size, sampling and rate inequalities at", len(lengths), "parameters")


def make_weights(lam):
    _, _, B, *_ = params(lam)
    L = 4 * B
    weights = []
    for z in range(B + 1):
        num = den = 1
        for j in range(L, 0, -1):
            den *= j * 2 * B
            num = den - z * z * num
        check(num >= 0, "Taylor upper polynomial")
        weights.append((num << (4 * lam)) // den)
    check(den == (2 * B)**L * factorial(L), "Taylor denominator")
    check(weights[0] == 1 << (4 * lam), "central mass")
    check(all(x >= y for x, y in zip(weights, weights[1:])), "weight order")
    check((B**(2 * (L + 1)) << (4 * lam)) <
          (2 * B)**(L + 1) * factorial(L + 1), "Taylor remainder")
    return tuple(reversed(weights[1:])) + tuple(weights)


def sample(weights, count, p, u):
    """Lexicographic inverse CDF, returning zero-based alphabet indices."""
    cumulative = tuple(accumulate(weights))
    total = cumulative[-1]
    check(total > 0 and 0 <= u < (1 << p), "sampler domain")
    suffix = total**count
    index = (u * suffix) >> p
    result = []
    for _ in range(count):
        suffix //= total
        digit = bisect_right(cumulative, index // suffix)
        before = cumulative[digit] - weights[digit]
        check(weights[digit] > 0, "selected a zero mass")
        index = (index - before * suffix) // weights[digit]
        check(0 <= index < suffix, "conditional index")
        result.append(digit)
    return tuple(result)


def check_grid():
    weights = (1, 0, 3, 2)
    words = tuple(product(range(len(weights)), repeat=3))
    true = {t: F(weights[t[0]] * weights[t[1]] * weights[t[2]], sum(weights)**3)
            for t in words}
    cumulative = tuple(accumulate(true.values()))
    for p in (3, 7, 12):
        counts = Counter()
        for u in range(1 << p):
            word = sample(weights, 3, p, u)
            check(word == words[bisect_right(cumulative, F(u, 1 << p))],
                  "product inverse CDF")
            counts[word] += 1
        tv = sum(abs(F(counts[t], 1 << p) - true[t]) for t in words) / 2
        targets = {3: F(125,216), 7: F(5,128), 12: F(121,110592)}
        check(tv == targets[p], "exact grid discrepancy")
        for word, prob in true.items():
            check(abs(counts[word] - prob*(1 << p)) < 1, "individual interval")
    print("PASS inverse CDF including zero weights and boundary points")


def dot(u, v):
    check(len(u) == len(v), "dot product dimensions")
    return sum(i * j for i, j in zip(u, v))


def bits(z, length):
    return tuple((z >> (length - 1 - j)) & 1 for j in range(length))


def pack(values, width):
    word = 0
    for x in values:
        check(0 <= x < (1 << width), "canonical residue")
        word = (word << width) | x
    return word


def uniform_matrix(rng, rows, columns, q):
    return tuple(tuple(rng.randrange(q) for _ in range(columns)) for _ in range(rows))


def binding(A, s, e, q):
    check(len(A) == len(e), "error vector length")
    return tuple(row + ((dot(row, s) + err) % q,) for row, err in zip(A, e))


def commit(P, u, coins, q):
    image = [dot(col, coins) % q for col in zip(*P)]
    image[-1] = (image[-1] + u * (q // 2)) % q
    return tuple(image)


def extract(commitment, s, q):
    value = (commitment[-1] - dot(commitment[:-1], s)) % q
    return int(abs(value - q // 2) < min(value, q - value))


def stretch(G, w, weights, seed):
    lam = len(G[0])
    h = lam * w
    q = 1 << w
    check(0 <= seed < 1 << (3 * h), "seed length")
    s = tuple((seed >> (2 * h + (lam - 1 - i) * w)) % q for i in range(lam))
    grid = sample(weights, 4 * lam, 2 * h, seed % (1 << (2 * h)))
    center = len(weights) // 2
    return pack(((dot(row, s) + x - center) % q for row, x in zip(G, grid)), w)


def pad(G, w, weights, seed, k):
    h = w * len(G[0])
    length = 0
    output = 0
    while length < k:
        value = stretch(G, w, weights, seed)
        seed, block = divmod(value, 1 << h)
        output = (output << h) | block
        length += h
    return output >> (length - k)


def check_real_arithmetic():
    rng = Random(658)
    lam = 16
    r, _, B, w, q, h, c, M, _, _, _, H = params(lam)
    weights = make_weights(lam)
    p = M * (2 * r + 2) + 2 * lam
    random_index = rng.getrandbits(p)
    sampled = tuple(x - B for x in sample(weights, M, p, random_index))
    check(-B <= min(sampled) < 0 < max(sampled) <= B, "signed bounded sample")
    # Direct product interval using integer prefix ranks, independent of
    # inverse-CDF digit selection, including the large 608-coordinate case.
    low, multiplicity, total = 0, 1, sum(weights)
    for z in sampled:
        low = low*total + multiplicity*sum(weights[:z+B])
        multiplicity *= weights[z+B]
    replay = random_index * total**M
    check(low << p <= replay < (low+multiplicity) << p, "sample interval")
    A = uniform_matrix(rng, M, lam, q)
    s = tuple(rng.randrange(q) for _ in range(lam))
    for e in (sampled, (B,) * M, (-B,) * M, (B, -B) * (M // 2)):
        P = binding(A, s, e, q)
        for coins in [(0,) * M, (1,) * M] + [bits(rng.getrandbits(M), M) for _ in range(12)]:
            noise = dot(e, coins)
            check(abs(noise) <= M * B, "noise addition")
            for u in (0, 1):
                entry = commit(P, u, coins, q)
                check(len(entry) * w == c, "commitment length")
                check((entry[-1] - dot(entry[:-1], s)) % q ==
                      (u * (q // 2) + noise) % q, "trapdoor identity")
                check(extract(entry, s, q) == u, "rounding to correct bit")
    G = uniform_matrix(rng, 4 * lam, lam, q)
    seed = rng.getrandbits(3 * h)
    # Choose the authentication key length for k=29 rather than a plaintext length.
    k = 2*lam*29 + lam**2 + 2*(29+2*lam)
    mask = pad(G, w, weights, seed, k)
    out = stretch(G, w, weights, seed)
    check(mask >> (k - h) == out % (1 << h), "first pad block")
    check(mask % (1 << (k - h)) == pad(G, w, weights, out >> h, k - h),
          "pad iteration")
    check(pad(G, w, weights, seed, k - 3) == mask >> 3, "pad truncation")
    print("PASS lambda=16 sampler, pad and trapdoor with noise up to",
          M * B, "below q/4 =", q // 4)
    print("PASS lambda=16 overhead H =", H, "bits per share, balanced rate =",
          F(lam, 2 * (lam + 1)))


def check_hiding():
    # One output residue. Exhaust both the statistical and the lifted laws.
    q, M = 4, 5
    coins = tuple(product((0, 1), repeat=M))
    total = len(coins)
    keys = 0
    tv_sum = collision_sum = 0
    for column in product(range(q), repeat=M):
        keys += 1
        images = [dot(column, l) % q for l in coins]
        count = Counter(images)
        collision_sum += F(sum(num**2 for num in count.values()), total**2)
        tv = sum(abs(F(count[v], total) - F(1, q)) for v in range(q)) / 2
        tv_sum += tv
        for u in (0, 1):
            # Enumerate the forward law and the new joint law on (entry, coins).
            forward, lifted = Counter(), Counter()
            for l in coins:
                value = (sum(i*j for i,j in zip(column, l)) + u*(q//2)) % q
                forward[value,l] += F(1, total)
            for t in range(q):
                fiber = [l for l in coins if (dot(column,l)+u*(q//2)) % q == t]
                if not fiber:
                    fiber = [(0,)*M]
                for l in fiber:
                    lifted[t,l] += F(1, q*len(fiber))
            check(sum(lifted.values()) == 1, "lifted normalization")
            for t in range(q):
                if count[(t-u*(q//2)) % q] == 0:
                    check(lifted[t, (0,)*M] == F(1,q), "empty fiber convention")
            joint = sum(abs(forward[z]-lifted[z]) for z in forward.keys() | lifted.keys())/2
            check(joint == tv, "opening lift including empty fibers")
    check((tv_sum / keys, collision_sum / keys) == (F(261,4096), F(35,128)),
          "mean distance and collision probability")
    check(collision_sum / keys == F(1, total) + (1 - F(1, total)) / q,
          "unit difference collision identity")
    check(4 * (tv_sum / keys)**2 <= F(q, total), "hiding bound")
    print("PASS", keys, "toy keys, lifted joint laws, mean TV 261/4096,"
          " mean collision probability 35/128")


def shifted_key(x, y, a, d):
    return tuple(sum(x[i] * y[i+j] for i in range(d)) % 2 for j in range(a))


def polynomial_product(x, v):
    result = 0
    while v:
        if v & 1:
            result ^= x
        x <<= 1
        v >>= 1
    return result


def check_shifts():
    cases = 0
    for a in range(1, 5):
        for d in range(1, 9):
            D = d + a - 1
            for v in range(1, 1 << a):
                images = {polynomial_product(x, v) for x in range(1 << d)}
                check(len(images) == 1 << d and max(images) < 1 << D,
                      "rank of a nonzero combination of shifts")
                cases += 1
    for x in product((0, 1), repeat=4):
        for y in product((0, 1), repeat=4):
            K = shifted_key(x, y, 2, 3)
            for v in product((0, 1), repeat=2):
                L = polynomial_product(pack(x[:3][::-1], 1), pack(v[::-1], 1))
                check(dot(K, v) % 2 == dot(y, bits(L, 4)[::-1]) % 2,
                      "binary character representation")
    print("PASS", cases, "full-rank shift maps and the phase identity")


def check_classical_identities():
    """The unit-coordinate and slot-counting facts used by the signature proof."""
    q = 8
    # Uniformity of a linear combination that contains a unit, also over Z/8.
    for v in product((-1,0,1),repeat=3):
        if any(v):
            count = Counter(dot(x,v)%q for x in product(range(q),repeat=3))
            check(count == Counter({i:q*q for i in range(q)}), "uniform linear image")
    # For every length-four column over Z/4, compute the conditional law
    # given a slot image. The average optimal exact-guess probability is
    # the number of occupied images divided by the size of the domain.
    for col in product(range(4), repeat=4):
        counts = Counter(dot(z,col)%4 for z in product((0,1),repeat=4))
        best = sum(F(c,16)*F(1,c) for c in counts.values())
        check(best == F(len(counts),16) and best <= F(1,4), "unrevealed slot bound")
    print("PASS 26 unit-coordinate laws and 256 finite signing-slot counts")


def parity(word):
    return bin(word).count("1") & 1


def sign(word):
    return 1 - 2*parity(word)


def mv(rows, x):
    return sum(parity(r & x) << i for i, r in enumerate(rows))


def mtv(rows, x):
    value = 0
    for i, row in enumerate(rows):
        if (x >> i) & 1:
            value ^= row
    return value


def triples(k, t):
    for rows in product(range(1 << k), repeat=2*t):
        for c in product(range(1 << t), repeat=t):
            yield rows[:t], rows[t:], c


def auth_map(k, t, triple, alpha=0, gamma=0, z=0, phase=0):
    """Rows of 2^(t/2) E, indexed by the occupied computational basis words.

    Each occupied row has one nonzero entry. Low bits carry the data.
    z and phase also let us project onto every rejecting tag outcome.
    """
    A, B, C = triple
    rows = {}
    for x, s in product(range(1 << k), range(1 << t)):
        word = ((x ^ mtv(B, s)) | ((z ^ mv(A, x) ^ mv(C, s)) << k)
                | (s << (k+t)))
        rows[word ^ alpha] = x, sign(s & phase)*sign(word & gamma)
    check(len(rows) == 1 << (k+t), "basis circuit injectivity")
    return rows


def project_pauli(rows, shift, phase):
    """Integer entries of 2^t E* P E, obtained directly from amplitudes."""
    result = Counter()
    for word, (x, amp) in rows.items():
        target = rows.get(word ^ shift)
        if target is not None:
            z, b = target
            result[z, x] += b * amp * sign(phase & word)
    return {ij: u for ij, u in result.items() if u}


def syndrome(k, t, triple, shift, phase):
    A, B, C = triple
    mask = (1 << k)-1
    tags = (1 << t)-1
    u, v, w = shift & mask, (shift >> k) & tags, shift >> (k+t)
    f, g, j = phase & mask, (phase >> k) & tags, phase >> (k+t)
    return (v ^ mv(A, u ^ mtv(B, w)) ^ mv(C, w),
            j ^ mv(B, f) ^ mtv(C, g))


def check_purity():
    tested = 0
    for k, t in ((1, 1), (2, 1), (1, 2)):
        n, dim = k+2*t, 1 << k
        N = 1 << n
        accepted = Counter()
        count = 0
        for tr in triples(k, t):
            count += 1
            rows = auth_map(k, t, tr)
            check(project_pauli(rows, 0, 0) == {(i,i): 1 << t for i in range(dim)},
                  "perfect recovery")
            for shift, phase in product(range(N), repeat=2):
                if shift == phase == 0:
                    continue
                tested += 1
                direct = project_pauli(rows, shift, phase)
                passed = syndrome(k, t, tr, shift, phase) == (0, 0)
                check(bool(direct) == passed, "two-syndrome predicate")
                if passed:
                    accepted[shift,phase] += 1
                    check(len(direct) == dim and all(abs(q)==1 << t for q in direct.values())
                          and len({i for i,j in direct}) == len({j for i,j in direct}) == dim,
                          "accepted Pauli is unitary")
        check(count == 1 << (2*t*k+t*t), "uniform matrix count")
        check(max(accepted.values())*(1 << t) == count, "strong purity testing, sharp")
    print("PASS", tested, "Pauli/circuit pairs at (k,t)=(1,1),(2,1),(1,2)")


def small_keys():
    return product(triples(1, 1), range(8), range(8))


def check_pad():
    paulis = list(product(range(8), repeat=2))
    signs = [[sign(a & g)*sign(b & u) for a,b in paulis] for u,g in paulis]
    for i, j in product(range(64), repeat=2):
        check(dot(signs[i], signs[j]) == 64*(i == j), "symplectic characters")
    for tr in triples(1, 1):
        twirl = Counter()
        raw = auth_map(1, 1, tr)
        base = [project_pauli(raw, *p) for p in paulis]
        for j, (a,b) in enumerate(paulis):
            rows = auth_map(1, 1, tr, a, b)
            for i, p in enumerate(paulis):
                check(project_pauli(rows, *p) ==
                      {pair: signs[i][j]*v for pair,v in base[i].items()},
                      "actual pad conjugation including phase")
            for u,(x,r) in rows.items():
                for v,(y,s) in rows.items():
                    twirl[x,y,u,v] += r*s
        for x,y,u,v in product(range(2), range(2), range(8), range(8)):
            check(twirl[x,y,u,v] == 16*(x == y and u == v),
                  "full ciphertext depolarization on matrix units")
    print("PASS all 512 one-qubit keys, signed Pauli conjugations and pad decoupling")


def gram(columns):
    return [[sum(a*y.get(z,0) for z,a in x.items()) for y in columns] for x in columns]


def is_scaled_isometry(columns, scale):
    return all(g == scale*(i == j) for i,row in enumerate(gram(columns))
               for j,g in enumerate(row))


def det(a):
    if not a:
        return 1
    return sum((-1)**j*x*det([r[:j]+r[j+1:] for r in a[1:]])
               for j,x in enumerate(a[0]))


def psd(a):
    n = len(a)
    if not all(a[i][j] == a[j][i] for i,j in product(range(n), repeat=2)):
        return False
    for mask in range(1,1 << n):
        s = [i for i in range(n) if mask & (1 << i)]
        if det([[a[i][j] for j in s] for i in s]) < 0:
            return False
    return True


def instrument():
    """An isometry C,L -> C',E where E contains a past qubit and a future block.

    Two (3,4,5) rotations and binary controlled gates. All amplitudes
    have common denominator 25. The first returned physical word is c.
    """
    cols = []
    for l in range(2):
        for word in range(8):
            col = Counter()
            for branch,amp in ((0,3), (1,4*sign(word & 1))):
                c = word ^ branch
                early = l ^ (c & 1)
                c ^= l << 1
                for bit,coef in ((0,3), (1,4)):
                    future = bit ^ (c & 2) ^ ((early ^ parity(c & 5)) << 2)
                    c_out = c ^ (bit << 2)
                    e = early + 2*future
                    col[c_out,e] += amp*coef
            cols.append(col)
    check(is_scaled_isometry(cols, 25**2), "test instrument isometry")
    return cols


def partial_environment(cols):
    """Trace out the low output qubit, retaining *all* input matrix units."""
    out = Counter()
    for i, col in enumerate(cols):
        for j, row in enumerate(cols):
            for a,v in col.items():
                for b,w in row.items():
                    if (a ^ b) & 1 == 0:
                        out[i,j,a >> 1,b >> 1] += v*w
    return out


def ideal_coefficient(V):
    cols = [Counter() for _ in range(4)]
    for l,w in product(range(2), range(8)):
        for (c,e), v in V[w+8*l].items():
            if c == w:
                for m in (0,1):
                    cols[m+2*l][m+2*e] += v
    return cols  # denominator 8*25


def project_first(V, enc, dec):
    cols = [Counter() for _ in range(4)]
    for w,(x,a) in enc.items():
        for l in (0,1):
            for (c,e),v in V[w+8*l].items():
                if c in dec:
                    y,b = dec[c]
                    cols[x+2*l][y+2*e] += 4*a*b*v
    return cols  # same denominator 8*25


def routed_test(W, dec):
    """Pair M and L with separate references. Compare real to expanded dummy.

    W describes the accepted middle call. Its output is y (slot 2) and
    e = slot 1 + twice a further ciphertext. In the simulation the true
    message goes to y and the discarded dummy is kept as a purifier g.
    """
    vecs = []
    scores = []
    for sim in (False,True):
        v = Counter()
        for m,l in product((0,1), repeat=2):
            for j,value in W[2*l + (0 if sim else m)].items():
                y,g = (m,j&1) if sim else (j&1,0)
                v[m,l,y,g,j>>1] += value
        vecs.append(v)
        # Joint Bell test on R,Y2 and Y1,Y3, zero on any erasure.
        amplitudes = Counter()
        for (r,l,y,g,e),a in v.items():
            if r == y and e>>1 in dec:
                late,sgn = dec[e>>1]
                if late == e&1:
                    amplitudes[l,g] += sgn*a
        scores.append(sum(a*a for a in amplitudes.values()))
    # Squared full trace norm of the difference of the two pure substates.
    gg = gram(vecs)
    sq = (gg[0][0]+gg[1][1])**2 - 4*gg[0][1]**2
    check(sq >= 0, "trace-norm radicand")
    return sq, scores[0]-scores[1]


def check_instrument():
    V = instrument()
    identity = ideal_coefficient(V)
    scale = (8*25)**2
    # Independent Pauli expansion of V. Tr(P^* V) has denominator 25.
    fourier = {}
    for u,v in product(range(8),repeat=2):
        cols = [Counter(), Counter()]
        for l,w in product(range(2),range(8)):
            for (c,e),a in V[w+8*l].items():
                if c == w ^ u:
                    cols[l][e] += sign(v & w)*a
        fourier[u,v] = cols
    gs = {p: gram(c) for p,c in fourier.items()}
    for i,j in product(range(2),repeat=2):
        check(sum(g[i][j] for g in gs.values()) == scale*(i==j), "operator Parseval")
    total_gram = [[0]*4 for _ in range(4)]
    rhs = [[0]*4 for _ in range(4)]
    acc, rej, pre = Counter(), Counter(), Counter()
    third = Counter()
    squared = joint = 0
    for tr,a,b in small_keys():
        enc = auth_map(1, 1, tr, a, b)
        decoders = [auth_map(1,1,tr,a,b,z,p) for z,p in product(range(2),repeat=2)]
        W = [project_first(V,enc,dec) for dec in decoders]
        sq,score = routed_test(W[0],enc)
        squared += sq
        joint += score
        # Input and verification both use the same key. Do not average amplitudes.
        error = [{r: x.get(r,0)-y.get(r,0) for r in x.keys() | y.keys()}
                 for x,y in zip(W[0],identity)]
        gram_error = gram(error)
        for i,j in product(range(4),repeat=2):
            total_gram[i][j] += gram_error[i][j]
        acc.update(partial_environment(W[0]))
        for rejected in W[1:]:
            rej.update(partial_environment(rejected))
        # Direct trace before verification. Factor 32 = (8*25)^2 / (2*25^2).
        tmp = [Counter() for _ in range(4)]
        for w,(x,s) in enc.items():
            for l in (0,1):
                for (c,e),val in V[w+8*l].items():
                    tmp[x+2*l][c,e] += s*val
        direct = Counter()
        for i,j in product(range(4),repeat=2):
            for (c,e),v in tmp[i].items():
                for (d,f),u in tmp[j].items():
                    if c==d:
                        direct[i,j,e,f] += 32*v*u
        all_syndromes = Counter()
        for cols in W:
            all_syndromes.update(partial_environment(cols))
        # Python 3.8 distinguishes an explicit zero from a missing Counter entry.
        check(all(all_syndromes[u] == direct[u]
                  for u in all_syndromes.keys() | direct.keys()),
              "complete verification marginal before averaging")
        pre.update(direct)
        # On a first pass, a later original-tag verification uses that same key.
        for z,dec in enumerate(decoders):
            for i,col in enumerate(W[0]):
                out = Counter()
                for j,value in col.items():
                    if j >> 2 in dec:
                        dest,amp = dec[j >> 2]
                        out[(j & 3)+4*dest] += value*amp
                third[z==0,i] += sum(v*v for v in out.values())
    for tr in triples(1,1):
        for p,g in gs.items():
            if p == (0,0) or syndrome(1,1,tr,*p) != (0,0):
                continue
            for i,j in product(range(4),repeat=2):
                if i%2 == j%2:
                    rhs[i][j] += 64*g[i//2][j//2]
    check(total_gram == rhs, "exact Pauli diagonalization of Z*Z with a spectator")
    gap = [[(i==j)*256*scale - total_gram[i][j] for j in range(4)] for i in range(4)]
    check(psd(gap) and any(total_gram[i][i] > 0 for i in range(4)), "Pauli error Gram bound")
    check(all(acc[u]+rej[u] == pre[u] for u in acc.keys() | rej.keys() | pre.keys()),
          "rejection by subtraction, retaining coherences")
    for i,j,e,f in product(range(4),range(4),range(16),range(16)):
        for label,values in (("pretest",pre),("accept",acc),("reject",rej)):
            check(values[i,j,e,f] == (i%2==j%2)*values[i & 2,j & 2,e,f],
                  "key-forgotten "+label+" environment independent of the logical input")
    for i in range(4):
        yes = sum(acc[i,i,e,e] for e in range(16))
        no = sum(rej[i,i,e,e] for e in range(16))
        check(yes+no == 512*scale and min(yes,no)>0, "first use normalization")
        check(third[True,i]+third[False,i] == 2*yes, "later same-key test after pass")
    check(all(sum(third[ok,i] for i in range(4))>0 for ok in (True,False)),
          "both later outcomes exercised")
    # This averages per-key squared trace norms before continuation.
    # 4 from the two input Bell pairs, 2 from the final verification
    # and 4 from two Bell projections. Keys are a classical direct sum.
    delta = F(joint,512*32*scale)
    mean_sq = F(squared,512*(4*scale)**2)
    check(mean_sq == F(1480403, 6250000), "mean squared purified accepting distance")
    check(0 < delta**2 <= mean_sq <= 16*F(1,2), "joint effect and mean squared per-key trace norm")
    check(delta == F(-2937,160000), "joint Bell test fixture")
    print("PASS first-use environment on all matrix units, same-key continuation on basis inputs")
    print("PASS three-slot real versus routed joint Bell test, signed change",delta)


class Header(NamedTuple):
    vk: tuple
    left: tuple
    right: tuple
    signature: tuple


class Share(NamedTuple):
    header: Header
    vector: tuple
    coins: tuple


def check_headers():
    # Reduced dimensions for control flow. No security claim at these sizes.
    rng = Random(804)
    w = h = 6
    q = 1 << w
    M, d, a, ell = 4, 4, 3 * h, 9
    D = d + a - 1
    U = uniform_matrix(rng, 2 * h, 1, q)
    G = uniform_matrix(rng, 4, 1, q)
    weights = (1, 3, 4, 3, 1)

    def compress(z):
        return dot(tuple(row[0] for row in U), bits(z, 2 * h)) % q

    def digest(data):
        padded = data + (0,) * (-len(data) % h)
        state = 0
        for offset in range(0, len(padded), h):
            state = compress((state << h) + pack(padded[offset:offset+h], 1))
        return bits(state, h)

    def make_signer():
        sk = tuple(rng.getrandbits(2 * h) for _ in range(2 * h))
        vk = tuple(compress(z) for z in sk)
        return sk, vk

    def tag(vk):
        return digest(bits(pack(vk, h), 2 * h * h))

    def digest_word(header):
        data = ()
        for array in (header.left, header.right):
            data += tuple(b for entry in array for value in entry for b in bits(value, w))
        return digest(data)

    def auth_key(x, y):
        return pad(G, w, weights, pack(shifted_key(x, y, a, d), 1), ell)

    def make_array(x, tau, coins):
        return tuple(commit(public[i, tau[i]], x[j], coins[i * D + j], q)
                     for i in range(h) for j in range(D))

    def encode(signer):
        sk, vk = signer
        tau = tag(vk)
        x, y = (bits(rng.getrandbits(D), D) for _ in range(2))
        lx, ly = (tuple(bits(rng.getrandbits(M), M) for _ in range(h * D))
                  for _ in range(2))
        header = Header(vk, make_array(x, tau, lx),
                        make_array(y, tau, ly), ())
        sig = tuple(sk[2*i + b] for i, b in enumerate(digest_word(header)))
        header = header._replace(signature=sig)
        return Share(header, x, lx), Share(header, y, ly)

    def step(pair, use_template):
        left, right = pair
        head = left.header
        if head != right.header or len(head.signature) != h:
            return "BOT"
        tau = tag(head.vk)
        if any(compress(head.signature[i]) != head.vk[2*i+b]
               for i, b in enumerate(digest_word(head))):
            return "BOT"
        if (make_array(left.vector, tau, left.coins) != head.left or
                make_array(right.vector, tau, right.coins) != head.right):
            return "BOT"
        if use_template and tau == tau0:
            return "original" if head[:-1] == original[0].header[:-1] else "BOT"
        return auth_key(left.vector, right.vector)

    def read_other_tag(header):
        tau = tag(header.vk)
        row = next(i for i in range(h) if tau[i] != tau0[i])
        secret = trap[row, tau[row]]
        return tuple(tuple(extract(entry, secret, q)
                           for entry in arr[row * D:(row + 1) * D])
                     for arr in (header.left, header.right))

    for mode in ("binding", "selective", "uniform"):
        signer = make_signer()
        tau0 = tag(signer[1])
        public, trap = {}, {}
        for i, b in product(range(h), range(2)):
            if mode == "uniform" or (mode == "selective" and b == tau0[i]):
                public[i, b] = uniform_matrix(rng, M, 2, q)
            else:
                A = uniform_matrix(rng, M, 1, q)
                trap[i, b] = (rng.randrange(q),)
                errors = tuple(rng.randrange(-2, 3) for _ in range(M))
                public[i, b] = binding(A, trap[i, b], errors, q)
        for tau in product((0, 1), repeat=h):
            if tau == tau0 or mode == "uniform":
                continue
            i = next(i for i in range(h) if tau[i] != tau0[i])
            key = i, tau[i]
            check(key in trap, "binding row at first differing position")
            for coins in product((0, 1), repeat=M):
                for bit in (0, 1):
                    entry = commit(public[key], bit, coins, q)
                    check(extract(entry, trap[key], q) == bit, "all changed tags")
        original = encode(signer)
        other = make_signer()
        check(tag(other[1]) != tau0, "distinct header tags for test")
        replacement = encode(other)
        l, r = original
        x0 = auth_key(l.vector,r.vector)
        x1 = auth_key(replacement[0].vector,replacement[1].vector)
        check(step(original,False)==x0 and step(original,True)=="original",
              "original key and template decision")
        check(step(replacement,False)==step(replacement,True)==x1,
              "different-tag key")
        if mode != "uniform":
            xx,yy = read_other_tag(replacement[0].header)
            check((xx,yy) == (replacement[0].vector,replacement[1].vector)
                  and auth_key(xx,yy)==x1, "binding row determines precisely the key")
        broken = l._replace(vector=(l.vector[0]^1,)+l.vector[1:])
        bad_head = l.header._replace(signature=l.header.signature[1:])
        check(step((l._replace(header=bad_head), r._replace(header=bad_head)), False)=="BOT",
              "invalid signature length")
        check(step((broken,r),False)==step((l,replacement[1]),True)=="BOT",
              "opening failure and mismatch")
        # A small, explicitly separate check of the original-tag equality rule.
        check(step(encode(signer),True)=="BOT", "different unsigned pair at original tag")

        def from_key(key):
            b = bits(key,ell)
            tr = tuple((j,) for j in b[:3])
            return auth_map(1,1,tr,pack(b[3:6],1),pack(b[6:],1))

        def record(path,templated):
            live, routed = True, False
            result, calls = [], 0
            for pair,shift in path:
                if not live:
                    result.append("BOT")
                    continue
                calls += 1
                act = step(pair,templated)
                key = x0 if act == "original" else act
                if key == "BOT":
                    live = False
                else:
                    # A distinct encoded qubit is supplied on each call.
                    block = from_key(key)
                    accepted = project_pauli(block,shift,0)
                    if shift == 0:
                        check(accepted == {(0,0):2,(1,1):2}, "both logical columns")
                    if shift == 2:
                        check(not accepted, "computational tag flip")
                    live = bool(accepted)
                if not live:
                    result.append("BOT")
                elif act == "original" and not routed:
                    routed = True
                    result.append("route")
                else:
                    result.append("literal")
            return result,calls

        path = [(replacement,0),(original,0),(replacement,0),(original,0),
                (original,2),(replacement,0),(original,0)]
        check(record(path,True) == (["literal","route","literal","literal"]+["BOT"]*3,5),
              "at most one route, later success retained, true quantum death")
        check(record(path,False) == (["literal"]*4+["BOT"]*3,5),
              "actual death is triggered by verification failure alone")
        check(record([((broken,r),0),(original,0)],True)==(["BOT","BOT"],1),
              "classical failure permanently disables later calls")
    print("PASS signed arrays, changed-tag key extraction, one route, both failure modes")


def check_joint_delivery():
    # Bell(R,M) and Bell(literal 1,literal 3), followed by a rejection.
    # Encode all three qubits and decode with both returned keys.
    key, new = ((1,), (0,), (1,)), ((0,), (1,), (1,))
    rows = [auth_map(1,1,new,3,5), auth_map(1,1,key,1,7), auth_map(1,1,new,3,5)]
    raw = Counter()
    for a,b,c in product(*rows):
        i,r = rows[0][a]
        j,s = rows[1][b]
        u,v = rows[2][c]
        if u == i:
            raw[j,a,b,c] += r*s*v
    check(sum(x*x for x in raw.values()) == 32, "physical joint state norm")
    decoded = Counter()
    for (ref,a,b,c),amp in raw.items():
        i,r = rows[0][a]
        j,s = rows[1][b]
        u,v = rows[2][c]
        decoded[ref,i,j,u,"BOT","BOT"] += amp*r*s*v
    expected = {(ref,z,ref,z,"BOT","BOT"):8 for ref,z in product(range(2),repeat=2)}
    check(dict(decoded)==expected, "two Bell pairs across the stopping record")

    # Equal-marginal control. A two-bit Pauli key and its encrypted partner
    # each decouple from R, although the pair jointly restores Bell(R,M).
    first, second, recovered = Counter(), Counter(), Counter()
    for a,b,i,j in product(range(2), repeat=4):
        phase = sign((i ^ j) & b)
        if i == j:
            first[i,j,a,b] += phase
        second[i,j,i ^ a,j ^ a] += phase
        recovered[i,j,i,j] += phase*sign((i ^ j) & b)
    check(all(first[i,j,a,b]==(i==j) for i,j,a,b in product(range(2),repeat=4)),
          "key and reference are independent")
    check(all(second[i,j,u,v]==2*(i==j and u==v)
              for i,j,u,v in product(range(2),repeat=4)), "ciphertext and reference")
    check(dict(recovered)=={(i,j,i,j):4 for i,j in product(range(2),repeat=2)},
          "joint decryption preserves all Bell coherences")
    # Z^b |+> versus Z^b |->, with the common normalization left out.
    averages = [Counter(),Counter()]
    for b in (0,1):
        vectors = [(1,sign(b ^ x)) for x in (0,1)]
        check(dot(*vectors)==0, "orthogonality when the bit is visible")
        for x in (0,1):
            for i,j in product(range(2),repeat=2):
                averages[x][i,j] += vectors[x][i]*vectors[x][j]
    check(averages[0]==averages[1], "coinciding densities when the bit is forgotten")
    print("PASS delayed delivery and entangled replacements, marginal-security control")


def mm(a,b):
    return tuple(tuple(dot(r,c) for c in zip(*b)) for r in a)


def two_round_record():
    """Check matched prefixes and the seed estimate without inserting a code or making a security assumption.

    The input is GHZ on Alice, Bob and R. At step one Alice emits a
    computational copy of her bit coherently, keeping the memory. At step
    two she returns the memory. Filtering is a binary diagonal quantum
    instrument. Bob's second instrument acts on his surviving first qubit.
    All branch numerators exclude the initial 1/sqrt(2).
    """
    d = 6
    n = 1 << d
    scale = 5*25*5  # Alice report, Bob report, verification
    den = 2*scale**4*50
    ident = ((1,0),(0,1))
    paths = [(i,) for i in (0,1)]+list(product((0,1),repeat=2))

    def alice(x,u,p):
        flipped = parity(x & (43 if len(p)==1 else 53)) ^ u ^ (sum(p) & 1)
        return (4,3) if flipped else (3,4)

    def bob(y,p):
        # A weak measurement in a rotated basis, followed by fresh control.
        bv = parity(y & (19 if len(p)==1 else 47)) ^ (p[0] if len(p)==2 else 0)
        c,s = ((3,4),(4,-3))[parity(y & (29 if len(p)==1 else 57)) ^ (len(p)-1)]
        r,t = ((3,4),(4,3))[p[-1] ^ bv]
        return ((r*c,-r*s),(t*s,t*c))

    def filt(u,p):
        # Key selected by candidate u for header 0, fixed for header 1.
        key = u if p[-1]==0 else 1
        v = key ^ (len(p)-1)
        return ((3,4),(4,-3))[v]

    def act(state,a,b):
        return tuple(tuple(a[r]*dot(state[r],row) for row in b) for r in range(2))

    def diag(state,a):
        return tuple(tuple(a[r]*s for s in state[r]) for r in (0,1))

    def direct(x,y,u):
        # Measured in the actual stopped execution. Failure discards all
        # future systems. F0=|1><1|, F1 projects on (3|00>+4|11>)/5,
        # F2 projects on (|000>+|111>)/sqrt(2).
        score = mass = 0
        def visit(state,prefix):
            nonlocal score,mass
            depth = len(prefix)
            for l,r in product((0,1), repeat=2):
                p = prefix+(l,)
                new = act(state,alice(x,u,p),bob(y,prefix+(r,)))
                f = filt(u,p)
                reject = (abs(f[1]),abs(f[0])) if l==r else (5,5)
                dead = diag(new,reject)
                w0,w1 = (dot(z,z)*scale**(2*(1-depth)) for z in dead)
                mass += w0+w1
                score += 50*w1 if depth==0 else 18*w0+32*w1
                if l != r:
                    continue
                live = diag(new,f)
                if depth==0:
                    visit(live,p)
                else:
                    score += 25*sum((v+w)**2 for v,w in zip(*live))
                    mass += sum(dot(z,z) for z in live)
        visit(ident,())
        check(mass*50==den, "normalization of the direct stopped experiment")
        return score

    def alice_pullbacks(x,u):
        out = {}
        for p in paths:
            v = [1,1]
            for j in range(1,len(p)+1):
                a,f = alice(x,u,p[:j]),filt(u,p[:j])
                v = [v[i]*a[i]*f[i] for i in (0,1)]
            # Compress the full F_j - F_{j-1} tensor identity to the
            # supported subspace. The first memory is unobserved at j=1.
            q = ((18,0),(0,-18)) if len(p)==1 else ((7,25),(25,-7))
            op = [[v[i]*v[z]*q[i][z] for z in (0,1)] for i in (0,1)]
            sq = mm(op,op)
            check(psd([[(i==z)*v[i]**2*(50*25**len(p))**2 - sq[i][z]
                        for z in (0,1)] for i in (0,1)]), "operator-valued path contraction")
            out[p] = op
        return out

    def bob_effects(y):
        out = {}
        for p in paths:
            k = ident
            for j in range(1,len(p)+1):
                k = mm(bob(y,p[:j]),k)
            out[p] = mm(tuple(zip(*k)),k)
        for level in (1,2):
            for i,j in product(range(2), repeat=2):
                check(sum(e[i][j] for p,e in out.items() if len(p)==level)
                      == (i==j)*25**(2*level), "Bob POVM sums to identity")
        return out

    btable = [bob_effects(y) for y in range(n)]
    totals = [0,0]
    signed = Counter()
    witnessed = False
    for x,u in product(range(n),range(2)):
        aops = alice_pullbacks(x,u)
        for y,bops in enumerate(btable):
            g = [0,0]
            for p in paths:
                j = len(p)-1
                op,eff = aops[p],bops[p]
                witnessed |= bool(op[0][1]*eff[0][1])
                g[j] += sum(op[i][l]*eff[i][l] for i,l in product(range(2),repeat=2)) \
                        * scale**(2*(1-j))
            score = direct(x,y,u)
            check(score == den//2 + sum(g), "joint record versus prefix sum")
            match = parity(x & y)==u
            totals[0] += score*match
            totals[1] += score
            for j,z in enumerate(g):
                signed[j,u] += z*sign(x & y)
    check(witnessed, "off-diagonal contributions to the joint test are present")
    check(all(F(v,n*n*den)**2 <= F(1,1 << d) for v in signed.values()),
          "prefix character bound")
    delta = F(2*totals[0]-totals[1],2*n*n*den)
    check(delta == sum(F(v*sign(u),2*n*n*den) for (j,u),v in signed.items()),
          "character expansion equals the actual seed change")
    check(0 < abs(delta) <= F(2,1 << (d//2)), "joint seed estimate")
    check(delta == F(-2226019691,9765625000000), "fixed exact transcript fixture")
    print("PASS",2*n*n,"two-call GHZ records versus prefix effects, signed change",delta)


def computational_checks():
    check_lengths()
    check_grid()
    check_real_arithmetic()
    check_hiding()
    check_shifts()
    check_classical_identities()
    check_purity()
    check_pad()
    check_instrument()
    check_headers()
    check_joint_delivery()
    two_round_record()


# Part III. Three shares without setup.

def transpose(a):
    return [list(row) for row in zip(*a)]


def identity(n):
    return [[F(i == j) for j in range(n)] for i in range(n)]


def scale(a, c):
    return [[x*c for x in row] for row in a]


def add(*terms):
    return [[sum(col) for col in zip(*rows)] for rows in zip(*terms)]


def sub(a, b):
    return add(a, scale(b, -1))


def mul(a, b):
    check(len(a[0]) == len(b), "matrix product dimensions")
    cols = transpose(b)
    return [[sum(x*y for x, y in zip(row, col)) for col in cols] for row in a]


def sandwich(a, r):
    return mul(mul(a, r), transpose(a))


def matrix_trace(a):
    return sum(a[i][i] for i in range(len(a)))


def inverse(a):
    n = len(a)
    aug = [list(map(F, row)) + e for row, e in zip(a, identity(n))]
    for j in range(n):
        k = next(i for i in range(j, n) if aug[i][j])
        aug[j], aug[k] = aug[k], aug[j]
        pivot = aug[j][j]
        aug[j] = [x/pivot for x in aug[j]]
        for i in range(n):
            if i != j and aug[i][j]:
                factor = aug[i][j]
                aug[i] = [x-factor*y for x, y in zip(aug[i], aug[j])]
    return [row[n:] for row in aug]


def leq(a, b, label):
    """PSD by exact Schur complements, allowing null pivots."""
    r = sub(b, a)
    check(r == transpose(r), label+" (symmetry)")
    while r:
        v = r[0][0]
        check(v >= 0, label)
        if v == 0:
            check(not any(r[0]), label+" (null row)")
            r = [row[1:] for row in r[1:]]
        else:
            r = [[x-row[0]*y/v for x, y in zip(row[1:], r[0][1:])]
                 for row in r[1:]]


def outer(u):
    return [[x*y for y in u] for x in u]


def householder(v):
    return sub(identity(len(v)), scale(outer(v), F(2, sum(x*x for x in v))))


def words(i):
    return list(product(range(2), repeat=i))


def check_prefixes():
    # A nontracial reduced density on two qubits. Measuring a purification
    # in four different rational frames steers it into a family of ensembles.
    n, depth, ny = 4, 3, 4
    eye = identity(n)
    zero = scale(eye, 0)
    factor = [[F(v) for v in row] for row in
              [[3, 0, 0, 0], [1, 1, 0, 0], [0, 1, 2, 0], [2, 0, 1, 1]]]
    normalizer = matrix_trace(sandwich(factor, eye))
    rho = scale(sandwich(factor, eye), F(1, normalizer))
    r_y = {}
    for y in range(ny):
        f = householder([1+y, 2, 3-y, 2*y-1])
        states = transpose(mul(factor, f))
        for r in words(depth):
            r_y[y, r] = zero
        # Repeated outcomes, absent outcomes and one globally null leaf.
        assignments = [(0, 1, 2, 3), (0, 2, 4, 6), (1, 5, 4, 5), (6, 3, 2, 1)]
        for v, idx in zip(states, assignments[y]):
            r = words(depth)[idx]
            block = scale(outer(v), F(1, normalizer))
            r_y[y, r] = add(r_y[y, r], block)
        for i in range(depth-1, -1, -1):
            for r in words(i):
                r_y[y, r] = add(r_y[y, r+(0,)], r_y[y, r+(1,)])
        check(r_y[y, ()] == rho, "no signalling for each input")

    rs = [r for i in range(depth+1) for r in words(i)]
    avg = {r: scale(add(*(r_y[y, r] for y in range(ny))), F(1, ny)) for r in rs}
    check(avg[(1, 1, 1)] == zero, "unattained full prefix")
    check(any(mul(rho, v) != mul(v, rho) for v in avg.values()),
            "noncommuting test data")

    def trace_third(block):
        return [[sum(block[2*i+k][2*j+k] for k in range(2))
                 for j in range(2)] for i in range(2)]

    # For a fixed input the guessing POVM is independent of y. Build it
    # by grouping the columns of an orthogonal matrix.
    for delta in [F(1, 4), F(1, 37), F(1, 4096)]:
        g = {(): eye}
        diff = {}
        for r in rs:
            if r:
                # Equivalent to the square-root formula on the support.
                g[r] = mul(avg[r], inverse(add(avg[r], scale(rho, delta))))
                check(mul(g[r], add(avg[r], scale(rho, delta))) == avg[r],
                      "right inverse order")
                diff[r] = sub(g[r], g[r[:-1]])
            clean, residual = g[r], sub(eye, g[r])
            leq(sandwich(clean, rho), scale(avg[r], 1/(4*delta)), "filter on the common density")
            leq(sandwich(clean, avg[r]), avg[r], "filter on the averaged block")
            leq(sandwich(residual, avg[r]), scale(rho, delta/4), "residual on the averaged block")
            if r:
                leq(sandwich(diff[r], avg[r]), scale(rho, delta), "averaged difference")
        check(any(a != transpose(a) for a in g.values()), "asymmetric operator")
        for i in range(1, depth+1):
            check(sum(matrix_trace(trace_third(avg[b])) for b in words(i-1)) == 1,
                  "parent witness trace")
            for b in words(i-1):
                for y in range(ny):
                    value = add(*(sandwich(diff[b+(l,)], r_y[y, b+(l,)])
                                  for l in (0, 1)))
                    leq(value, scale(avg[b], 1/delta), "conditional difference by parent")
                    leq(trace_third(value), scale(trace_third(avg[b]), 1/delta),
                        "parent witness after tracing the third memory")
            mass = sum(matrix_trace(sandwich(diff[r], avg[r])) for r in words(i))
            check(0 <= mass <= 4, "difference mass")
            for trial in range(3):
                basis = householder([trial+1, -1, i, 3])
                effects = [outer(u) for u in basis]
                check(add(*effects) == eye, "POVM completeness")
                success = F(0)
                for j, effect in enumerate(effects):
                    r = words(i)[(j*3+trial) % (2**i)]
                    success += matrix_trace(mul(effect, sandwich(diff[r], avg[r])))
                check(0 <= success <= delta, "guessing bound")
        for r in words(depth):
            check(add(eye, *(diff[r[:i]] for i in range(1, depth+1))) == g[r],
                    "amplitude telescope")
            for y in range(ny):
                leq(sandwich(g[r], r_y[y, r]), scale(avg[r], 1/(4*delta)),
                    "terminal witness")

        # One fixed measurement with a full-word guess. Sum its effects by
        # prefix, then project each difference on nested matching events.
        leaves = words(depth)
        effects = {r: zero for r in leaves}
        for trial in range(2):
            for j, row in enumerate(householder([2+trial, -2, depth, 1])):
                effects[leaves[2*j+trial]] = scale(outer(row), F(1, 2))
        for i in reversed(range(depth)):
            for r in words(i):
                effects[r] = add(effects[r+(0,)], effects[r+(1,)])
        check(effects[()] == eye, "complete nested measurement")

        def overlap(effect, left, state, right):
            return matrix_trace(mul(mul(effect, left), mul(state, transpose(right))))

        sum_diagonal = F(0)
        sum_gram = F(0)
        for i in range(1, depth+1):
            local = sum(overlap(effects[r], diff[r], avg[r], diff[r]) for r in words(i))
            full = sum(overlap(effects[r], diff[r[:i]], avg[r], diff[r[:i]]) for r in leaves)
            check(0 <= full <= local <= delta, "full projection inside prefix projection")
            sum_diagonal += full
            for j in range(1, depth+1):
                sum_gram += sum(overlap(effects[r], diff[r[:i]], avg[r], diff[r[:j]])
                                for r in leaves)
        direct = sum(overlap(effects[r], sub(g[r], eye), avg[r], sub(g[r], eye))
                     for r in leaves)
        check(direct == sum_gram, "projected telescope with all cross terms")
        check(0 <= direct <= depth*sum_diagonal <= depth*depth*delta,
              "projected norm bound")

    # Common-purification factorization with a rectangular, rank-deficient seed block.
    omega = [[F(3, 5), F(0)], [F(0), F(4, 5)]]
    k = [[F(1, 3), F(1, 4)], [F(2, 3), F(1, 2)], [F(0), F(0)]]
    leq(mul(transpose(k), k), identity(2), "seed contraction")
    target = scale(mul(omega, transpose(k)), F(1, 8))
    leq(mul(target, transpose(target)), scale(mul(omega, transpose(omega)), F(1, 64)),
        "seed domination")
    check(scale(mul(inverse(omega), target), 8) == transpose(k), "seed factor")
    print("PASS  noncommuting filters, nested projections, guessing, telescoping and seed factor")


def check_labels():
    # Toy graph of an injective map in its second argument, not an extractor.
    def label(x, y):
        u = (x*y+x+y) % 2
        return u, y ^ ((x+u) % 4)

    def recover(x, c):
        return c[1] ^ ((x+c[0]) % 4)

    for x, y, xp, yp in product(range(4), repeat=4):
        z = label(x, y)
        check(recover(x, z) == y, "inverse")
        for cp in product(range(2), range(4)):
            c = None if cp == z else cp
            r = None if yp == y else yp
            if r is None:
                match = (xp == x and c is None)
            else:
                match = (c == label(xp, r))
            genuine = cp == label(xp, yp)
            check(not match or genuine, "matched implies genuine")
            if match:
                check((None if c is None else recover(xp, c)) == r,
                        "reconstruction of marked word")
            if genuine and not match:
                check((cp == z and (xp, yp) != (x, y)) or (yp == y and xp != x),
                        "two discarded cases")
    for width in range(1, 6):
        for difference in range(1, 2**width):
            count = sum(bin(mask & difference).count("1") % 2 == 0
                        for mask in range(2**width))
            check(2*count == 2**width, "fingerprint")
            check(count**3 * 8 == 2**(3*width), "three independent rows")

    for a in range(1, 6):
        for d in range(1, 8):
            for e in range(1, 2**a):
                coeffs = [polynomial_product(y, e) for y in range(2**d)]
                check(len(set(coeffs)) == 2**d and max(coeffs) < 2**(a+d-1),
                        "character rank")
    # Test the bit order against a direct window implementation.
    for y, w, e in product(range(16), range(64), range(8)):
        seed = sum(parity(y & (w >> j)) << j for j in range(3))
        check(parity(seed & e) == parity(polynomial_product(y, e) & w),
                "bit window identity")
    # Keeping the source-side copy X would invalidate the extraction claim.
    # Compute the full l1 gap of (Z,X,Y) from (uniform_3,X,Y).
    gap = sum(abs(F(int(z == label(x, y)), 16) - F(1, 128))
              for x, y in product(range(4), repeat=2)
              for z in product(range(2), range(4)))
    check(gap == 2*(1-F(1, 8)), "retaining both arguments")
    print("PASS  marked matches, injective recovery, fingerprints and character ranks")


def check_parameters():
    for lam in (16, 17, 23, 31, 32, 33, 64, 127, 256, 1025, 2**20):
        r = (lam-1).bit_length()
        p0 = 2**r
        h = 8*lam*r
        a = (4*lam+3)*h
        nu = p0**6
        L = nu+1
        p, t, s, n, m = (p0**j for j in (16, 52, 110, 178, 188))
        d = n-a+1
        q = 1 << (4*L*p).bit_length()
        budget = 16*p
        H = (L+3)*s
        B = 2*budget+2*p+2*nu+10+20*(q*q+2)*(L+1)*H
        check(q > 4*L*p and q <= 16*p0**22, "advice alphabet")
        check(8*(1+(m-1).bit_length())*4*t*t <= s and (2*t)**4 >= m, "grid")
        check(7**8*2 < 8**8, "number of grids")
        check(3*(1+3*m.bit_length()) < t, "seeded error")
        check(B <= 2**18*p0**166 and n-B >= 2*s+t and m-B-n >= n+t, "entropy")
        check(H-2*s >= s+t and m-1 >= H+t and 24*(budget+p+nu) < t, "transfer")
        check(160*(q*q+5) < t and 4*(nu+m.bit_length()+10) < p, "aggregate error")
        check(a <= p0**5 and 2*d >= n and d+a-1 == n and m >= n+s, "word sizes")
        k = lam*(2*m+n+2*lam)
        check(F(k, k+2*m+n+2*lam) == F(lam, lam+1), "storage rate")
        first = k+n+2*lam
        check(first % 2 == 0 and first//2 >= m, "classical padding fits")
        for copies in (2, 3):
            rate = F(k, copies*first)
            check(F(lam, copies*(lam+1)) < rate < F(1, copies),
                  "half-rate and equal-length allocations")
        check(F(m, k) <= F(1, 2*lam), "relative length of each classical word")
        ell = 2*lam*k+lam*lam+2*(k+2*lam)
        steps = (ell+h-1)//h
        padded = 2**(steps-1).bit_length()
        check(steps <= padded < 2*steps, "uniform selection")
        check(4*lam*lam*8*r+3*h == a and 4*h == 4*lam*8*r, "LWE bit counts")
        check(4*lam*(2*r+2)-2*h <= -8*(r-1)*lam, "sampler precision")
        # Compare exponents without constructing the actual exponential errors.
        for power in (1, 7, 100, 1000):
            horizon = lam**power
            check(2*(a+2*horizon.bit_length()+10+lam) < nu, "horizon exponent")
        if lam == 16:
            check(lam**7 > L, "horizon exceeds L")
    # Exact integer sizes for representative remaining grid populations.
    for count in range(1, 4097):
        check(8*((count+7)//8-1) < count, "numerical overlap budget")
    print("PASS  11 parameter sets, entropy and error margins, rates and bit counts")


def check_sampler():
    # Tiny Taylor weights and product law for checking the bounded rank algorithm.
    b, precision, width, depth = 4, 9, 11, 3
    weights = []
    for z in range(-b, b+1):
        x = F(-z*z, 2*b)
        taylor = sum(x**j / factorial(j) for j in range(4*b+1))
        weights.append(int(2**precision * taylor))
    check(weights == weights[::-1] and min(weights) > 0, "sampler weights")
    W = sum(weights)
    bins, size = Counter(), 2**width
    outcomes = []
    for coin in range(size):
        rank = coin*W**depth//size
        outcome = []
        for j in range(depth, 0, -1):
            for index, weight in enumerate(weights):
                span = weight*W**(j-1)
                if rank < span:
                    outcome.append(index)
                    rank //= weight
                    break
                rank -= span
        check(rank == 0 and len(outcome) == depth, "rank range")
        outcomes.append(tuple(outcome))
        check(outcomes[-1] == sample(weights, depth, width, coin),
              "two implementations of rank selection")
        bins[outcomes[-1]] += 1
    cumulative = 0
    ceil_grid = lambda k: (k*size+W**depth-1)//W**depth
    for outcome in product(range(len(weights)), repeat=depth):
        count = 1
        for i in outcome:
            count *= weights[i]
        lo, hi = ceil_grid(cumulative), ceil_grid(cumulative+count)
        exact = hi-lo
        # Independent lexicographic endpoints test each coin, even if a
        # permutation of the sampler outputs would preserve the histogram.
        check(all(outcomes[u] == outcome for u in range(lo, hi)), "coin membership")
        check(bins[outcome] == exact, "half-open product intervals")
        check(abs(F(exact, size)-F(count, W**depth)) <= F(1, size), "grid error")
        cumulative += count
    check(cumulative == W**depth, "total weight")
    print("PASS  2,048 toy coins, individual membership and all 729 interval counts")


def check_authentication():
    # One data qubit and one tag in each basis. Basis order x,z,s.
    # Use the real X^u Z^f representatives. Global Pauli phases are immaterial.
    def mapped(x, z, s, a, b, c):
        return 4*(x ^ (b*s))+2*(z ^ (a*x) ^ (c*s))+s

    def compression(a, b, c, shift, phase):
        # Two factors 1/sqrt(2) from the plus ancilla.
        code = [[mapped(x, 0, s, a, b, c) for s in range(2)] for x in range(2)]
        return [[F(sum((-1)**parity(w & phase) for w in code[x]
                       if (w ^ shift) in code[y]), 2)
                 for x in range(2)] for y in range(2)]

    matrices = words(3)
    labels = list(product(range(8), repeat=2))
    eye, zero = identity(2), scale(identity(2), 0)
    accept = Counter()
    compressed = {}
    for a, b, c in matrices:
        check(len({mapped(x, z, s, a, b, c) for x, z, s in words(3)}) == 8,
                "tag permutation")
        for shift, phase in labels:
            u, v, w = shift >> 2, (shift >> 1) & 1, shift & 1
            f, g, h = phase >> 2, (phase >> 1) & 1, phase & 1
            passes = (v ^ (a*(u ^ (b*w))) ^ (c*w)) == 0 and (h ^ (b*f) ^ (c*g)) == 0
            op = compression(a, b, c, shift, phase)
            compressed[(a, b, c), (shift, phase)] = op
            check(mul(transpose(op), op) == (eye if passes else zero),
                    "syndrome versus direct isometry")
            accept[shift, phase] += int(passes)
    check(accept[0, 0] == 8 and max(accept[l] for l in labels[1:]) == 4,
            "purity test probability")

    def sign(label, pad):
        u, v = label
        alpha, gamma = pad
        return (-1)**parity((alpha & v) ^ (gamma & u))

    chars = [[sign(label, pad) for pad in labels] for label in labels]
    check(mul(chars, transpose(chars)) == scale(identity(64), 64),
            "all pad characters orthogonal")

    # A toy Stinespring contraction with two environment components. Its
    # operator norm is at most one by the triangle inequality on these terms.
    data = [((0, 0), 0, F(1, 3)), ((4, 0), 0, F(1, 5)),
            ((0, 4), 1, F(1, 4)), ((1, 6), 1, F(1, 6))]
    check(sum(abs(c) for _, _, c in data) <= 1, "toy contraction")
    # Use rows indexed by (environment, output message).
    wi = scale(eye, F(1, 3)) + zero  # vertical concatenation of row blocks
    energy = zero
    traced = [[F(0) for _ in range(4)] for _ in range(4)]
    largest = F(0)
    for mat in matrices:
        for pad in labels:
            branch = [zero, zero]
            for label, env, coeff in data:
                branch[env] = add(branch[env], scale(compressed[mat, label],
                                                    coeff*sign(label, pad)))
            amp = branch[0] + branch[1]
            residual = sub(amp, wi)
            gram = mul(transpose(residual), residual)
            energy = add(energy, gram)
            largest = max(largest, matrix_trace(gram))
            # Tracing out the logical qubit on each input matrix unit.
            for a, b in product(range(2), repeat=2):
                block = mul(transpose(branch[b]), branch[a])
                for x, y in product(range(2), repeat=2):
                    traced[2*a+b][2*x+y] += block[y][x]
    count = len(matrices)*len(labels)
    energy = scale(energy, F(1, count))
    expected = sum(F(accept[l], 8)*c*c for l, _, c in data if l != (0, 0))
    check(energy == scale(eye, expected), "key-retaining second moment")
    check(0 < matrix_trace(energy) < largest and expected <= F(1, 2), "per-key variation")
    for a, b, x, y in product(range(2), repeat=4):
        prediction = sum(F(accept[l], 8)*c*c for l, e, c in data if a == b == e)
        check(traced[2*a+b][2*x+y]/count == (prediction if x == y else 0),
                "traced acceptance on input matrix units")
    print("PASS  512 matrix/Pauli tests, pad orthogonality and joint acceptance identities")


def check_stopping():
    # Entangled two-qubit branch with one of the qubits traced out at a stop.
    bell = scale(outer([1, 0, 0, 1]), F(1, 2))
    xi2 = scale(bell, F(1, 3))
    xi1 = add(scale(identity(2), F(1, 6)), scale(outer([0, 1]), F(1, 4)))
    xi0 = F(1)
    reduced = [[sum(xi2[2*i+k][2*j+k] for k in (0, 1)) for j in (0, 1)]
               for i in (0, 1)]
    d0, d1, d2 = F(1, 7), scale(outer([1, -1]), F(1, 2)), bell
    d1i = [[d1[i//2][j//2] * (i % 2 == j % 2) for j in range(4)] for i in range(4)]
    direct = (d0*(xi0-matrix_trace(xi1)) + matrix_trace(mul(d1, sub(xi1, reduced)))
              + matrix_trace(mul(d2, xi2)))
    telescope = (d0*xi0 + matrix_trace(mul(sub(d1, scale(identity(2), d0)), xi1))
                 + matrix_trace(mul(sub(d2, d1i), xi2)))
    check(direct == telescope, "stopped instrument")
    print("PASS  stopped-record identity with a Bell branch")


def three_share_checks():
    check_prefixes()
    check_labels()
    check_parameters()
    check_sampler()
    check_authentication()
    check_stopping()


# Part IV. Coherent openings and the simultaneous list comparison.

ZERO = F(0)
ONE = F(1)


def matrix(h, w, entry):
    return [[F(entry(i, j)) for j in range(w)] for i in range(h)]


def diagonal(xs):
    return matrix(len(xs), len(xs), lambda i, j: xs[i] if i == j else 0)


def plus(a, b, coeff=ONE):
    assert len(a) == len(b) and len(a[0]) == len(b[0])
    return [[x + coeff * y for x, y in zip(ra, rb)] for ra, rb in zip(a, b)]


def difference(a, b):
    return plus(a, b, -ONE)


def sparse_product(a, b):
    assert len(a[0]) == len(b)
    out = [[ZERO] * len(b[0]) for _ in a]
    rows = [[(j, t) for j, t in enumerate(r) if t] for r in b]
    for i, r in enumerate(a):
        for k, u in enumerate(r):
            if u:
                for j, t in rows[k]:
                    out[i][j] += u * t
    return out


def chain(first, *others):
    for item in others:
        first = sparse_product(first, item)
    return first


def kron(a, b):
    return matrix(len(a)*len(b), len(a[0])*len(b[0]),
                  lambda i, j: a[i//len(b)][j//len(b[0])] *
                  b[i % len(b)][j % len(b[0])])


def square(a):
    return sparse_product(a, transpose(a))


def frob2(a):
    return sum(t*t for r in a for t in r)


def checked_inverse(a):
    result = inverse(a)
    assert sparse_product(a, result) == identity(len(a))
    return result


def require_psd(a):
    assert a == transpose(a)
    r = [row[:] for row in a]
    for k in range(len(r)):
        pivot = r[k][k]
        assert pivot >= 0
        if not pivot:
            assert not any(r[k][k:])
            continue
        for i in range(k+1, len(r)):
            if r[i][k]:
                c = r[i][k]/pivot
                for j in range(k+1, len(r)):
                    r[i][j] -= c * r[k][j]


def paired_columns():
    # Count the joint law of one selected column and its public matrix.
    for q, m in ((4, 4), (8, 3)):
        cols = list(product((0, 1), repeat=m))
        target = q//2
        mu = F(len(cols)-1, q)
        sums = [[ZERO]*len(cols) for _ in range(3)]
        for p in product(range(q), repeat=m):
            vals = [sum(u*v for u, v in zip(p, l)) % q for l in cols]
            for i, z in enumerate(vals):
                count = vals.count((z+target) % q)
                sums[0][i] += count
                sums[1][i] += (count-mu)**2
                sums[2][i] += abs(count/mu-1)
                for j, t in enumerate(vals):
                    if (t-z) % q == target:
                        assert i != j and (z+target) % q == t
                        assert (t+target) % q == z
        for i in range(len(cols)):
            assert sums[0][i]/q**m == mu
            assert sums[1][i]/q**m == mu*(ONE-ONE/q)
            assert (sums[2][i]/q**m)**2 * mu <= 1
    # Scalar rounding with a short error for every possible opening.
    for m, q in [(4, 64)]:
        for errors in product(range(-2, 3), repeat=m):
            for l in product((0, 1), repeat=m):
                for bit in (0, 1):
                    z = (sum(x*y for x, y in zip(errors, l))+bit*q//2) % q
                    assert int(q//4 <= z < 3*q//4) == bit
    print("Paired openings and binding-row rounding passed")


def field_mul(a, b, bits):
    poly = {2: 0b111, 3: 0b1011, 4: 0b10011}[bits]
    ans = 0
    while b:
        if b & 1:
            ans ^= a
        a <<= 1
        if a >> bits:
            a ^= poly
        b >>= 1
    return ans


def character_checks():
    for bits in (2, 3, 4):
        n = 1 << bits
        for x in range(1, n):
            assert sorted(field_mul(x, y, bits) for y in range(n)) == list(range(n))
        for a in range(1, bits):
            r = 1 << a
            labels = [[field_mul(x, y, bits) % r for y in range(n)]
                      for x in range(n)]
            for row in labels[1:]:
                assert all(row.count(v) == n//r for v in range(r))
            for d in range(1, r):
                chars = [[(-1)**bin(d & z).count("1") for z in row]
                         for row in labels]
                assert sparse_product(transpose(chars), chars) == scale(identity(n), n)
            for v in range(r):
                for row in labels:
                    for z in row:
                        assert sum((-1)**bin(d & (v ^ z)).count("1")
                                   for d in range(1, r)) == r*int(z == v)-1
    print("Field fibers and character dephasing passed over GF(4), GF(8), GF(16)")


def pauli(d, u, z):
    return matrix(d, d, lambda i, j: (-1)**bin(j & z).count("1")
                  if i == (j ^ u) else 0)


def partial_trace_last(t, d):
    n = len(t)//d
    return matrix(n, n, lambda i, j: sum(t[i*d+k][j*d+k] for k in range(d)))


def commitment(d, keys):
    # Keys have square cardinality so all amplitudes are rational.
    div = {4: 2, 16: 4}[len(keys)]
    return scale([row for u, z in keys for row in pauli(d, u, z)], F(1, div))


def check_twirl():
    for d in (2, 4):
        keys = list(product(range(d), repeat=2))
        j = commitment(d, keys)
        assert sparse_product(transpose(j), j) == identity(d)
        # Include a spectator. Compute on every system matrix unit.
        for i, k in product(range(d), repeat=2):
            a = matrix(d, d, lambda s, t: s == i and t == k)
            b = matrix(2, 2, lambda s, t: 1+3*s-2*t)
            op = kron(a, b)
            jj = kron(j, identity(2))
            compression = chain(transpose(jj), kron(identity(len(keys)), op), jj)
            assert compression == kron(scale(identity(d), F(i == k, d)), b)
        if d == 2:
            assert sparse_product(transpose(kron(j, j)), kron(j, j)) == identity(4)
    print("One- and two-qubit coherent openings, tensor isometry and Pauli twirl passed")


def rotation(x, y, z):
    return [[F(x, z), F(-y, z)], [F(y, z), F(x, z)]]


def branches(p):
    # Each 4 by 2 contraction outputs qubit D and qubit F, in this order.
    rotations = [rotation(*t) for t in
                 ((3, 4, 5), (5, 12, 13), (0, 1, 1), (-4, 3, 5))]
    operators = []
    for y in range(4):
        coeff = [F(3, 5), F(4, 5)]
        copy = matrix(4, 2, lambda i, j: (i == 3*j)*coeff[(p+j+y) % 2])
        operators.append(chain(kron(rotations[(y+p) % 4], rotations[(y+2*p) % 4]),
                               copy, rotations[y]))
    return operators


def test_resolvent():
    # Use unweighted coordinates throughout. If D_w^2=M then
    # D_w^{-1} h(D_w B D_w) D_w = I - delta (B M + delta I)^{-1}.
    lab = [branches(0), branches(1)]
    for y in range(4):
        assert plus(*(chain(transpose(lst[y]), lst[y]) for lst in lab)) == identity(2)
    rho = scale(identity(2), F(1, 2))
    j = commitment(2, list(product(range(2), repeat=2)))
    j_alt = commitment(2, [(0, 0), (0, 0), (0, 1), (1, 0)])
    sum_trace = ZERO
    noncommuting = 0
    tests = 0
    for ops in lab:
        # Natural order y,D,F for L. Reorder to y,F,D to trace out D.
        big_l = scale([row for op in ops for row in op], F(1, 2))
        reorder = [4*y+2*d+f for y, f, d in product(range(4), range(2), range(2))]
        lt = [big_l[i] for i in reorder]
        b0 = scale(partial_trace_last(square(lt), 2), F(1, 2))
        omega = partial_trace_last(chain(lt, rho, transpose(lt)), 2)
        sum_trace += matrix_trace(omega)
        require_psd(b0)
        require_psd(difference(identity(8), b0))
        for y in range(4):
            block = [[b0[2*y+i][2*y+k] for k in range(2)] for i in range(2)]
            require_psd(difference(scale(identity(2), F(1, 4)), block))

        def open_rows(com):
            out = []
            for op in ops:
                # y,Z,F to y,F,Z
                rows = chain(kron(transpose(com), identity(2)), kron(identity(4), op))
                out.extend(rows[i] for i in (0, 2, 1, 3))
            return scale(out, F(1, 2))

        ww = open_rows(j)
        assert square(ww) == kron(b0, identity(2))
        alt = open_rows(j_alt)
        alt_gram = square(alt)
        alt_terms = []
        for u, z in [(0, 0), (0, 0), (0, 1), (1, 0)]:
            t = kron(identity(8), pauli(2, u, z))
            alt_terms.append(chain(transpose(t), square(lt), t))
        mean = scale(plus(plus(*alt_terms[:2]), plus(*alt_terms[2:])), F(1, 4))
        assert mean == alt_gram
        assert frob2(difference(mean, square(ww))) > 0
        # Test the independent-pair expansion of the squared error.
        vec = matrix(16, 1, lambda i, k: F(1-2*(i % 2), 4))
        errors = [sparse_product(difference(u, square(ww)), vec) for u in alt_terms]
        cross = sum(sparse_product(transpose(u), v)[0][0] for u, v in product(errors, repeat=2))/16
        assert cross == frob2(sparse_product(difference(mean, square(ww)), vec))

        # Entangled initial state on C,B. The support of C depends on x.
        for x, v in product((1, 2, 3), (0, 1)):
            psi = matrix(8, 1, lambda i, k: F((-1)**((i//2) & x), 2)
                         if (i//2 + x) % 2 == (i % 2) else 0)
            assert frob2(psi) == 1
            assert partial_trace_last(square([[psi[2*c+b][0]]
                       for b in range(2) for c in range(4)]), 4) == rho
            for opening in (ww, alt):
                phi = sparse_product(opening, psi)
                require_psd(difference(omega, partial_trace_last(square(phi), 2)))
            f = [2*int(field_mul(x, y, 2) % 2 == v)-1 for y in range(4)]
            weights = [1+F(z, 2) for z in f]
            assert sum(weights) == 4
            mat = diagonal([z for z in weights for _ in range(2)])
            fx = diagonal([z for z in f for _ in range(2)])
            mf = diagonal([z/w for z, w in zip(f, weights) for _ in range(2)])
            assert sparse_product(mat, mf) == fx
            test = pauli(2, 1, 0)
            phi = sparse_product(ww, psi)
            signed = chain(transpose(phi), kron(fx, test), phi)[0][0]
            direct = sum(f[y]*chain(transpose(phi[4*y:4*y+4]), kron(identity(2), test),
                                     phi[4*y:4*y+4])[0][0] for y in range(4))
            assert signed == direct
            for delta in (F(1, 2), F(1, 9)):
                eye = identity(8)
                k0 = checked_inverse(plus(b0, eye, delta))
                hx = checked_inverse(plus(sparse_product(b0, mat), eye, delta))
                ax = plus(eye, hx, -delta)
                h0 = plus(eye, k0, -delta)
                assert difference(ax, h0) == scale(chain(hx, b0, fx, k0), delta/2)
                assert sparse_product(mat, ax) == sparse_product(transpose(ax), mat)
                if sparse_product(mat, b0) != sparse_product(b0, mat):
                    noncommuting += 1
                    assert ax != transpose(ax)
                # Check the input-side regularization and its spectral bound.
                s = chain(transpose(ww), kron(mat, identity(2)), ww)
                reg = checked_inverse(plus(s, eye, delta))
                left = sparse_product(ww, plus(eye, reg, -delta))
                assert left == sparse_product(kron(ax, identity(2)), ww)
                residue = difference(ww, left)
                gap = difference(scale(eye, delta/4),
                                 chain(transpose(residue), kron(mat, identity(2)), residue))
                require_psd(gap)
                tests += 1
    assert sum_trace == 1 and noncommuting == tests == 24
    print("Gram blocks, coherent domination and 24 ordered resolvent tests passed")


def stopped_and_trial():
    # Signed tests on a reference and two successful slots can detect a Bell state.
    bell = scale(matrix(4, 4, lambda i, j: i in (0, 3) and j in (0, 3)), F(1, 2))
    mixed = scale(identity(2), F(1, 2))
    assert partial_trace_last(bell, 2) == mixed and square(bell) == bell
    d0 = [[F(1, 4)]]
    d1 = diagonal([ONE, ZERO])
    for q1, q2 in product((ZERO, F(1, 3), ONE), repeat=2):
        xi1 = scale(mixed, q1)
        xi2 = scale(bell, q1*q2)
        direct = (1-q1)*d0[0][0]+matrix_trace(sparse_product(d1, difference(xi1, partial_trace_last(xi2, 2))))
        direct += matrix_trace(sparse_product(bell, xi2))
        tel = d0[0][0]+matrix_trace(sparse_product(difference(d1, scale(identity(2), d0[0][0])), xi1))
        tel += matrix_trace(sparse_product(difference(bell, kron(d1, identity(2))), xi2))
        assert direct == tel
    # A list of trials with literal collisions, two stars and a rejection.
    # The toy key map here has no extractor-security claim.
    total = ZERO

    def effect(v, mark, y):
        prefix = []
        for value in mark:
            z = v if value is None else value
            if (z+len(prefix)+y) % 5 == 4:
                break
            prefix.append(z)
        return F((sum((i+1)*z for i, z in enumerate(prefix)) + len(prefix)+v) % 11, 11)

    for x, y in product(range(4), repeat=2):
        seed = field_mul(x, y, 2)
        mark = [None, field_mul(x ^ 1, y, 2), None, field_mul(x, y ^ 2, 2)]
        vals = [effect(v, mark, y) for v in range(4)]
        signed = sum((int(seed == v)-F(1, 4))*vals[v] for v in range(4))
        assert signed == vals[seed]-sum(vals)/4
        total += signed
    assert total != 0
    print("Absorbing-prefix and starred-trial identities passed")


def rectangle_checks():
    # Two rows, two columns. Tabulate exactly when the equality table
    # can select the complement of a single rectangle.
    shapes = [0, 0, 0]
    trials = 0
    pairs = list(product(range(2), repeat=2))
    for values in product(range(3), repeat=4):
        g = dict(zip(pairs, values))
        eq = [z for z in range(2) if g[0, z] == g[1, z]]
        shapes[len(eq)] += 1
        if len(eq) == 2:
            assert all(g[0, y] == g[x, y] for x, y in pairs)
        elif not eq:
            for t in range(3):
                for x, y in pairs:
                    other = next((r for r in range(2) if g[r, y] == t), 2)
                    matches = sum(color[x] == color[other]
                                  for color in product(range(2), repeat=3))
                    assert matches == 4*(1+int(g[x, y] == t))
        else:
            columns = (eq[0], 1-eq[0])
            rectangles = list(product(range(4), repeat=2))
            for rects in product(rectangles, repeat=2):
                for x, y in pairs:
                    full = 1
                    for a, b in rects:
                        row = (a >> x) & 1
                        col = columns[(b >> y) & 1]
                        full *= int(g[row, col] == g[0, col])
                    assert full == int(not any(((a >> x) & 1) and
                                               ((b >> y) & 1) for a, b in rects))
                    trials += 1
    assert shapes == [36, 36, 9] and trials == 36864
    print("81 local tables and 36,864 two-rectangle identities passed")


def check_unchanged_pairs():
    """Check the correction in the rectangle estimate on a four-by-four table."""
    # The toy public value is the output itself. Rows 0 and 1 agree in
    # column 0 and disagree in column 1. The tag supplied from row 0 is 0.
    masks = (0, 1, 5, 6, 15)
    trials = 0
    signs = set()
    for a, b, c, d in product(masks, repeat=4):
        for v in range(4):
            ordinary = marked = exceptions = 0
            for x, y in product(range(4), repeat=2):
                label = x*y % 4
                selected = (((a >> x) & 1, (b >> y) & 1),
                            ((c >> x) & 1, (d >> y) & 1))
                raw = all(i*j == 0 for i, j in selected)
                star = all((v if (i, j) == (x, y) else i*j) == 0
                           for i, j in selected)
                if label == v or (x, y) not in selected:
                    assert raw == star
                exceptions += (x, y) in selected
                # Multiply both signed expectations by 4*16.
                weight = 4*int(label == v) - 1
                ordinary += weight*raw
                marked += weight*star
            assert abs(ordinary-marked) <= exceptions <= 4
            signs.add((ordinary > marked) - (ordinary < marked))
            trials += 1
    assert signs == {-1, 0, 1} and trials == 2500
    print("PASS  2,500 signed comparisons with unchanged pairs")


def scales():
    for lam in (16, 17, 31, 32, 33, 64, 127, 128, 257, 512, 1024):
        r = (lam-1).bit_length()
        h = 8*r*lam
        c = h+8*r
        m = c+4*lam
        a = (4*lam+3)*h
        n = 1 << (12*a-1).bit_length()
        H = 4*h*h+2*h*n*c+n+h*n*m
        b = lam**2*(H+a+2*lam)
        k = 2*b-a-2*lam
        crs = 2*h*h + 4*n*h*m*c
        if lam == 16:
            assert (H, b+H, k, crs) == (455268106240, 117003912093696,
                                         233097287940576, 355142256295936)
        # Charge the setup once as well. The envelope is uniform at
        # powers of two and immediately after a change of bit width.
        assert m < 2*c and crs <= 2*c*H
        overhead = F(crs, k)
        assert overhead <= F(2*c, 2*lam**2-1) <= F(9*r, lam)
        charged = F(k, 2*(b+H)+crs)
        assert 1/charged == 1 + F(2*H+a+2*lam, k) + overhead
        assert charged >= 1/(1 + F(2, 2*lam**2-1) + F(9*r, lam))
        print("lambda=%d  CRS/k=%s  rate with setup=%s" % (lam, overhead, charged))
        assert 12*a <= n < 24*a and m <= 2*h
        assert m*(1 << (2*r)) < 1 << (8*r-2)
        assert b-a+b == k+2*lam and b >= a
        rate = F(k, 2*(b+H))
        assert F(1, 2) < 1-F(1, lam**2) <= rate < 1
        assert rate == 1 - F(2*H+a+2*lam, 2*(b+H))
        assert charged < rate
        # Size exponents, without materializing any full-size quantum channel.
        assert n//2-3*a >= 3*a
        for bound in (1, 2, lam**3, lam**350):
            scale_param = 1 << r
            while scale_param**313 < bound:
                scale_param *= 2
            t = scale_param**313
            long_word = scale_param**2110
            s = scale_param**735
            row = 128*t*s
            moment = scale_param**1055
            assert t >= bound and 2*moment*row <= long_word
            assert scale_param >= lam
            assert scale_param//2 < lam or (scale_param//2)**313 < bound
            assert 4*(t+1)*scale_param**418 < s
            assert 128*scale_param**724 < s
            assert 2*(64*t)*s == row
            assert t*scale_param**418*row == 128*scale_param**724*moment
            d_u = m*h+h+m*(2*r+2)+2*lam+a*m
            assert 2*(a+d_u) < scale_param**418
            header = c*(m+a)
            size = 2*long_word+header+2*lam
            assert F(lam*size, (lam+1)*size) == F(lam, lam+1)
            payload = lam*(2*long_word+2*lam)
            assert F(payload, payload+2*long_word+2*lam) == F(lam, lam+1)
            assert F(1, 3) < F(payload, 2*(long_word+payload+2*lam)) < F(1, 2)
    print("Rate and width checks passed at 11 scales and 44 horizon choices")


def check_schedule():
    """Use log n as the integer input. No string of length n is built."""
    for power in range(1, 12):
        threshold = 1 << (128*power)
        for log_n, expected in ((threshold-1, power-1), (threshold, power),
                                (threshold+1, power)):
            g = 1 << ((log_n.bit_length()-1)//128)
            assert g == 1 << expected
            assert g**128 <= log_n < (2*g)**128
    # Large feasible exponents for n=2^(g^128). Count only in logarithms.
    for power in (512, 1024, 2048):
        g = 1 << power
        log_n = g**128
        log_p = (log_n+999)//1000
        for horizon in (1, 2, 3, 32):
            inv_cutoff = (g << 30)*1000*(g*g*horizon+1)*(horizon+1)
            d_exp = (8192*inv_cutoff-1).bit_length()
            gamma_exp = (131072*inv_cutoff-1).bit_length()
            assert (1 << d_exp) > 4000*inv_cutoff
            assert (1 << gamma_exp) > 64000*inv_cutoff
            kappa_exp = 200+20*(d_exp+gamma_exp)
            depth = 1 << (1+kappa_exp)
            loss = 4*(depth+1)*kappa_exp
            assert depth < log_n-12*log_p
            assert depth*(128*power) < log_p and loss < log_p
            assert horizon**5 < g*g
    print("PASS  dyadic schedule boundaries and logarithmic depth budgets")


def check_moments():
    """Four-wise evaluation over GF(4) and centered noncommuting words."""
    field = range(4)
    rows = []
    for coeffs in product(field, repeat=4):
        values = []
        for a in field:
            y = 0
            for coeff in reversed(coeffs):
                y = field_mul(y, a, 2) ^ coeff
            values.append(y)
        rows.append(tuple(values))
    assert len(set(rows)) == 4**4
    # X,Z,-X,-Z have mean zero. Use the actual order of each matrix word.
    x = pauli(2, 1, 0)
    z = pauli(2, 0, 1)
    gates = [x, z, scale(x, -1), scale(z, -1)]
    assert mul(x, z) != mul(z, x)
    products = {w: chain(*(gates[i] for i in w)) for w in product(field, repeat=4)}
    singleton = 0
    for word in product(field, repeat=4):
        if 1 not in Counter(word).values():
            continue
        total = add(*(products[tuple(row[i] for i in word)] for row in rows))
        assert total == [[0, 0], [0, 0]]
        singleton += 1
    assert singleton == 216
    print("PASS  256 cubic evaluations and 216 singleton fourth-moment words")


def main():
    print("Part I. Statistical coding")
    statistical_checks()
    check_schedule()
    print("Part II. Two shares with a public reference string")
    computational_checks()
    print("Part III. Three shares without setup")
    three_share_checks()
    print("Part IV. Equal quantum shares and prescribed horizons")
    paired_columns()
    character_checks()
    check_twirl()
    test_resolvent()
    stopped_and_trial()
    check_moments()
    rectangle_checks()
    check_unchanged_pairs()
    scales()
    print("PASS (exact finite checks only)")


if __name__ == "__main__":
    main()
