"""Cubic physical Hamiltonian and bounded-degree A/W tie graph."""

from collections import Counter
from itertools import combinations
from math import prod


def snake(shape):
    if len(shape) == 1:
        return [(i,) for i in range(shape[0])]
    sub = snake(shape[1:])
    return [(i,) + p for i in range(shape[0]) for p in (sub if i % 2 == 0 else sub[::-1])]


def couplings(coordinates, j1=1.0, j2=0.5):
    lookup = {p: i for i, p in enumerate(coordinates)}
    dimension = len(coordinates[0])
    offsets = []
    for a in range(dimension):
        delta = [0] * dimension
        delta[a] = 1
        offsets.append((delta, j1))
    for a, b in combinations(range(dimension), 2):
        for sign in (-1, 1):
            delta = [0] * dimension
            delta[a] = 1
            delta[b] = sign
            offsets.append((delta, j2))
    result = []
    for p, i in lookup.items():
        for delta, value in offsets:
            q = tuple(x + y for x, y in zip(p, delta))
            if value and q in lookup:
                result.append((*sorted((i, lookup[q])), float(value)))
    return sorted(result)


def zip_group(coordinates, pair):
    p, q = (coordinates[i] for i in pair)
    axes = [a for a in range(len(p)) if p[a] != q[a]]
    if len(axes) != 1 or abs(p[axes[0]] - q[axes[0]]) != 1:
        raise ValueError("A tie must connect nearest-neighbor grid sites")
    a = axes[0]
    # Across one recursive snake interface, all ties are nested. Keep a
    # separate zipper for each interface to avoid carrying one leg per tie.
    return (a,) + p[:a] + (min(p[a], q[a]),)


def tie_graph(shape, guard=2):
    """Maximum-cardinality matching: at most one outgoing/incoming tie/site.

    This chooses state connectivity only. Hamiltonian bonds are independent.
    Source/receiver copies are distinct: a physical site can have both ties.
    """
    coords = snake(shape)
    n = len(coords)
    candidates = {i: [] for i in range(n)}
    for i, j, _ in couplings(coords, 1.0, 0.0):
        if j > i + 1 and i >= guard and j < n - guard:
            candidates[i].append(j)
    for i in candidates:
        # Alternate preference between interplane and in-plane ties; the
        # augmenting paths still maximize the number of supported ties.
        preferred = sum(coords[i]) % 2
        candidates[i].sort(key=lambda j: (zip_group(coords, (i, j))[0] != preferred, j))
    matched = {}

    def augment(i, visited):
        for j in candidates[i]:
            if j in visited:
                continue
            visited.add(j)
            if j not in matched or augment(matched[j], visited):
                matched[j] = i
                return True
        return False

    for i in range(n):
        augment(i, set())
    ties = sorted((i, j) for j, i in matched.items())
    groups = [zip_group(coords, t) for t in ties]
    assert len({i for i, j in ties}) == len(ties) == len({j for i, j in ties})
    for group in set(groups):
        pairs = sorted(t for t, g in zip(ties, groups) if g == group)
        assert all(b[1] < a[1] for a, b in zip(pairs, pairs[1:])), ("Non-nested zipper", group)
    open_counts = []
    for cut in range(n + 1):
        open_counts.append(len({g for (i, j), g in zip(ties, groups) if i < cut <= j}))
    assert max(open_counts, default=0) <= 2 * (len(shape) - 1)
    return dict(
        shape=list(shape),
        sites=prod(shape),
        ties=ties,
        zip_groups=groups,
        tie_counts_by_axis=dict(Counter(g[0] for g in groups)),
        max_open_zippers=max(open_counts, default=0),
        max_crossing_ties=max(sum(i < cut <= j for i, j in ties) for cut in range(n + 1)),
        boundary_guard=guard,
        selection="maximum matching of non-backbone nearest-neighbor bonds",
    )
