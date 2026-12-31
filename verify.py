#!/usr/bin/env python3
"""Exact finite checks for the statistical and computational constructions.

Part I covers channel identities, stopping, coherent histories and rate constraints.
Part II covers sampling, headers, authentication and joint-record identities.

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
    print("PASS (exact finite checks only)")


def main():
    print("Part I. Statistical coding")
    statistical_checks()
    print("Part II. Computational coding")
    computational_checks()


if __name__ == "__main__":
    main()
