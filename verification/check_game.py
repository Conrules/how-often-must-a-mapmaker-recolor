"""Finite tests for the mapmaker paper. Python 3.10+, no dependencies.
The number of colourings is evaluated by independent set partitions.
All displayed inequalities are checked with integer arithmetic.
"""
from collections import Counter
from itertools import combinations, product, permutations
from math import perm, prod
from functools import lru_cache


def graphs(n):
    pairs = tuple(combinations(range(n), 2))
    for z in range(1 << len(pairs)):
        adj = [0] * n
        for i, (u, v) in enumerate(pairs):
            if (z >> i) & 1:
                adj[u] |= 1 << v
                adj[v] |= 1 << u
        yield tuple(adj)


def partitions(mask, adj, top, groups=()):
    """Generate all partitions of a vertex set into <=top independent sets."""
    if not mask:
        yield groups
        return
    bit = mask & -mask
    v = bit.bit_length() - 1
    mask ^= bit
    for i, g in enumerate(groups):
        if not g & adj[v]:
            yield from partitions(mask, adj, top, groups[:i]+(g | bit,)+groups[i+1:])
    if len(groups) < top:
        yield from partitions(mask, adj, top, groups+(bit,))


def optimum(k, s):
    d = 1
    for j in range(2, k-s+1):
        if perm(k, j)**(s+d) > perm(k, d)**(s+j):
            d = j
    return d


def count_test():
    counts = Counter()
    for n in range(1, 6):
        V = (1 << n) - 1
        for adj in graphs(n):
            counts['graphs'] += 1
            @lru_cache(None)
            def profile(mask):
                return Counter(len(p) for p in partitions(mask, adj, n))
            def chrompoly(mask, k):
                return sum(perm(k, size)*ways for size, ways in profile(mask).items())
            alpha = max(z.bit_count() for z in range(1, V+1) if profile(z)[1])
            q, b = divmod(n, alpha)
            components, rem = [], V
            while rem:
                W = rem & -rem
                while True:
                    Y = W
                    for i in range(n):
                        if W & (1 << i):
                            Y |= adj[i]
                    if Y == W:
                        break
                    W = Y
                rem ^= W
                components.append(W)
            balanced = (len(components) == alpha and
                        all(W.bit_count() in (q, q+1) for W in components) and
                        all(adj[i] | (1 << i) == W for W in components
                            for i in range(n) if W & (1 << i)))
            for k in (3, 4, 5):
                P = chrompoly(V, k)
                if not P:
                    continue
                bound = perm(k, q)**(alpha-b) * perm(k, q+1)**b
                assert P <= bound and (P == bound) == balanced
                counts['independence_bounds'] += 1
                counts['tight'] += int(P == bound)
                for s in range(1, k-1):
                    good = [z for z in range(1, V+1) if min(profile(z)) <= s]
                    m = max(z.bit_count() for z in good)
                    d = optimum(k, s)
                    for z in good:
                        if z.bit_count() == m:
                            R = V ^ z
                            assert chrompoly(R, k)**(s+d) <= perm(k, d)**n
                            counts['phase_bounds'] += 1
    print('colour counts', dict(counts))


def powers_test(k, dim):
    words = list(product(range(k), repeat=dim))
    adj = [sum(1 << i for i, y in enumerate(words)
               if all(a != b for a, b in zip(x, y))) for x in words]
    slices = [[sum(1 << i for i, x in enumerate(words) if x[j] == a)
               for a in range(k)] for j in range(dim)]
    counts = Counter()
    for partition in partitions((1 << len(words))-1, adj, 2*k-2):
        # For some coordinate every value has a nonempty colour class
        # used exclusively on that slice. Colour names are immaterial.
        assert any(all(any(not (g & ~A) for g in partition)
                       for A in row) for row in slices)
        counts[len(partition)] += 1
    print('K', k, 'power', dim, 'partitions by number of colours', dict(counts))


def exclusion_test():
    k, m, b, r = 3, 4, 3, 4
    d = b-(m-k)
    inputs = list(permutations(range(k), b))
    responses = list(permutations(range(m), b))
    options = []
    for image in permutations(range(m), k):
        supported = {}
        for a in responses:
            ok = [i for i, word in enumerate(inputs)
                  if all(t not in image or image[x] == t for x, t in zip(word, a))]
            assert len(ok) <= perm(k-d, b-d)
            supported[a] = ok
        options.append(supported)
    stats = Counter()
    # Every possible response is equivalent under renaming to one
    # whose first block is (0,1,2). Work with the full union of bad sets.
    for tail in product(responses, repeat=r-1):
        answer = (responses[0],) + tail
        bad = set()
        for candidate in options:
            bad.update(product(*(candidate[a] for a in answer)))
        assert len(bad)*perm(k, d)**r <= perm(m, k)*len(inputs)**r
        stats[len(bad)] += 1
    print('four triangles, |Omega| =', len(inputs)**r,
          'response count by excluded state count', dict(sorted(stats.items())))


def palette_test():
    """Check the 2k-1 rule for every graph on 6 vertices, with 3 terminals."""
    checked = 0
    count = 0
    for adj in graphs(6):
        witness = next(partitions(63, adj, 3), None)
        if witness is None:
            continue
        count += 1
        colour = [next(i for i, part in enumerate(witness) if part & (1 << v))
                  for v in range(6)]
        for labels in partitions(7, adj, 3):
            if any(all(adj[v] & A for A in labels)
                   for v in range(3, 6)) and len(labels) == 3:
                continue
            out = [next(i for i, part in enumerate(labels) if part & (1 << v))
                   for v in range(3)]
            for v in range(3, 6):
                if colour[v] == 0:
                    used = {out[u] for u in range(3) if (adj[v] >> u) & 1}
                    out.append(min(set(range(3)) - used))
                else:
                    out.append(2 + colour[v])
            assert all(out[u] != out[v] for u, v in combinations(range(6), 2)
                       if (adj[u] >> v) & 1)
            assert max(out) <= 4
            checked += 1
    print('5-colour extension: graphs', count, 'precolourings', checked)


def rates():
    print('k  s  block-size  factor  rate')
    for k in range(3, 11):
        for s in range(1, k-1):
            d = optimum(k, s)
            print(k, s, d+s, perm(k, d), f'{perm(k, d)**(1/(s+d)):.8f}')


if __name__ == '__main__':
    assert __debug__
    count_test()
    powers_test(3, 2)
    powers_test(4, 2)
    powers_test(3, 3)
    exclusion_test()
    palette_test()
    rates()
