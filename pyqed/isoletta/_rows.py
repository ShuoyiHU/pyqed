"""Contract frozen rows in physical column order with rank-capped operator MPS."""

from collections import Counter, OrderedDict, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from hashlib import blake2b
from time import perf_counter

import numpy as np

from ._row_action import RowOperator, column_contract, combine_terms
from ._row_fit import compress


@dataclass
class Boundary:
    cores: list
    labels: list


@lru_cache(None)
def basis(q):
    ans = [np.eye(q, dtype=complex) / np.sqrt(q)]
    for k in range(1, q):
        a = np.zeros((q, q), complex)
        a[np.arange(k), np.arange(k)] = 1
        a[k, k] = -k
        ans.append(a / np.sqrt(k * (k + 1)))
    for i in range(q):
        for j in range(i + 1, q):
            a = np.zeros((q, q), complex)
            a[i, j] = a[j, i] = 1 / np.sqrt(2)
            b = np.zeros((q, q), complex)
            b[i, j] = 1j / np.sqrt(2)
            b[j, i] = -1j / np.sqrt(2)
            ans.extend((a, b))
    return np.asarray(ans)


SPIN = (
    np.array([[0, 1], [1, 0]]) * 0.5,
    np.array([[0, -1j], [1j, 0]]) * 0.5,
    np.diag([0.5, -0.5]),
)


@lru_cache(maxsize=32)
def identity_matrix(q):
    matrix = np.eye(q)
    matrix.flags.writeable = False
    return matrix


IDENTITY = identity_matrix(2)


def owner_partition(net):
    width = net.shape[1]
    y = net.site_of[net.center] // width
    parts = {"top": set(), "bottom": set(), "active": set()}
    for node in net.nodes:
        rows = (
            {net.site_of[node] // width}
            if node.startswith("A")
            else {s // width for i, j in net.ties if node == f"W{j}" for s in (i, j)}
        )
        part = "active" if y in rows else "top" if max(rows) < y else "bottom"
        parts[part].add(node)
    physical = {
        int(e[1:]): node for node in net.nodes for e in net.labels[node] if e.startswith("p")
    }
    return parts, physical


class RowCache:
    def __init__(self, budget):
        self.rows = OrderedDict()
        self.stats = Counter()
        self.budget = budget
        self.used = 0

    def get(self, key):
        if key in self.rows:
            self.rows.move_to_end(key)
            self.stats["hits"] += 1
            return self.rows[key][0]

    def put(self, key, state):
        size = sum(c.nbytes for t in [state[0], *state[1].values()] if t for c in t)
        if size > self.budget:
            return
        while self.used + size > self.budget:
            self.used -= self.rows.popitem(last=False)[1][1]
        self.rows[key] = (state, size)
        self.used += size
        self.stats["peak_bytes"] = max(self.stats["peak_bytes"], self.used)


class StripRegion:
    """Rows strictly upstream of the active A row and its incident W tensors."""

    def __init__(self, net, nodes, rank, stats, max_bytes, store):
        self.store = store
        self.net = net
        self.nodes = nodes
        self.stats = stats
        self.rank = rank
        self.max_bytes = max_bytes
        self.cache = {}
        self.factor_cache = {}
        self.pos = {n: i for i, n in enumerate(net.order)}
        self.edges = sorted(
            (e for e, ab in net.edges.items() if len(nodes.intersection(ab)) == 1),
            key=lambda e: (net.coordinates[net.site_of[net.edges[e][0]]][1], e),
        )
        if any(min(net.edges[e], key=self.pos.get) not in nodes for e in self.edges):
            raise ValueError("Frozen rows are not upstream of the center")
        self.identity = Boundary([], self.edges)
        self.spin_sites = {
            node: tuple(int(e[1:]) for e in net.labels[node] if e.startswith("p")) for node in nodes
        }
        self.transfer_cache = {}
        self.transfer_bytes = 0
        self.transfer_budget = min(8 * 1024**2, max_bytes // 16)
        self.ready = False

    def local_transfer(self, node, ops):
        """One frozen site's double layer in Hermitian coordinates."""
        insertions = tuple(ops.get(site, -1) for site in self.spin_sites[node])
        key = (node, insertions)
        cached = self.transfer_cache.get(key)
        if cached is not None:
            self.stats["transfer_hits"] += 1
            return cached
        labs = list(self.net.labels[node])
        tensor = self.net.arrays[node]
        if tensor.size**2 * tensor.itemsize > self.max_bytes:
            raise MemoryError("Single-node double layer exceeds max_cut_bytes")
        n = tensor.ndim
        a = np.tensordot(tensor.conj(), tensor, axes=0)
        a = a.transpose([j for i in range(n) for j in (i, n + i)]).reshape(
            tuple(d * d for d in tensor.shape)
        )
        for e in list(labs):
            if e.startswith("p"):
                s = int(e[1:])
                op = SPIN[ops[s]] if s in ops else IDENTITY
                axis = labs.index(e)
                a = np.tensordot(a, op.reshape(-1), axes=(axis, 0))
                labs.remove(e)
        for axis, e in enumerate(labs):
            f = basis(self.net.dimensions[e]).reshape(self.net.dimensions[e] ** 2, -1)
            # Upstream emits operator coefficients; downstream consumes them.
            outgoing = self.pos[node] < self.pos[self.net.neighbor(e, node)]
            rotation = f.conj() if outgoing else f
            a = np.moveaxis(np.tensordot(a, rotation, axes=(axis, 1)), -1, axis)
        imag = np.linalg.norm(a.imag) / max(np.linalg.norm(a), 1e-300)
        self.stats["max_discarded_imaginary_relative"] = max(
            self.stats["max_discarded_imaginary_relative"], float(imag)
        )
        if imag > 2e-12:
            raise ArithmeticError(("non-Hermitian local transfer", node, imag))
        # Copy out the real coefficients. A .real view retains the complex parent.
        tensor = a.real.copy(order="K")
        result = tensor, tuple(labs)
        self.stats["transfer_builds"] += 1
        if self.transfer_bytes + tensor.nbytes <= self.transfer_budget:
            self.transfer_cache[key] = result
            self.transfer_bytes += tensor.nbytes
        return result

    def factors(self, b, prefix):
        if id(b) in self.factor_cache:
            return self.factor_cache[id(b)][1]

        arrays = []
        labels = []
        for k, (e, core) in enumerate(zip(b.labels, b.cores)):
            a = np.einsum("lam,aij->lijm", core, basis(self.net.dimensions[e]), optimize=True)
            labs = [prefix + str(k), "b:" + e, "k:" + e, prefix + str(k + 1)]
            if k == 0:
                a = a[0]
                labs = labs[1:]
            if k == len(b.cores) - 1:
                a = a[..., 0]
                labs = labs[:-1]
            arrays.append(a)
            labels.append(labs)
        result = arrays, labels
        self.factor_cache[id(b)] = (b, result)
        return result

    def geometry(self, top):
        net = self.net
        width = net.shape[1]
        attach = {f"W{j}": j if top else i for i, j in net.ties}
        cells = defaultdict(list)
        where = {}
        for v in sorted(self.nodes):
            y, x = net.coordinates[attach[v] if v.startswith("W") else net.site_of[v]]
            key = (y if top else net.shape[0] - 1 - y, x)
            where[v] = key
            cells[key].append(v)
        for y in range(1 + max(k[0] for k in cells)):
            row = []
            for x in range(width):
                block = cells[y, x]
                if not block or len(block) > 2 or not block[0].startswith("A"):
                    raise ValueError(("unsupported frozen cell", block))
                legs = [None] * 4
                for v in block:
                    for e in net.labels[v]:
                        if e.startswith("p"):
                            continue
                        w = net.neighbor(e, v)
                        if w in block:
                            continue
                        if w in where:
                            j, k = where[w]
                            axis = {(0, -1): 0, (-1, 0): 1, (1, 0): 2, (0, 1): 3}[j - y, k - x]
                        else:
                            axis = 2
                        if legs[axis] is not None or (axis == 2 and self.pos[v] >= self.pos[w]):
                            raise ValueError(("non-row or noncausal edge", e, v, w, axis))
                        legs[axis] = e
                row.append((block, legs))
            yield row

    def transfer(self, block, legs, ops):
        a, l = self.local_transfer(block[0], ops)
        for v in block[1:]:
            b, h = self.local_transfer(v, ops)
            (e,) = set(l) & set(h)
            a = np.tensordot(a, b, axes=(l.index(e), h.index(e)))
            l = tuple(k for k in l + h if k != e)
        order = [l.index(e) for e in legs if e is not None]
        return a.transpose(order).reshape(
            tuple(self.net.dimensions[e] ** 2 if e is not None else 1 for e in legs)
        )

    def advance(self, row, seen, state, terms):
        old, opened = state
        stats = self.store.stats
        stats["builds"] += 1
        by_site = {
            site: x
            for x, (block, _) in enumerate(row)
            for v in block
            for site in self.spin_sites[v]
        }
        now = seen | by_site.keys()
        tiles = {}
        products = {}
        product_bytes = 0
        # No insertion and identity on every upstream leg implies identity
        # on every downstream leg. Stop at the first insertion in snake order.
        apos = [self.pos[block[0]] for block, _ in row]
        forward = apos[0] < apos[-1]
        if sorted(apos, reverse=not forward) != apos:
            raise ValueError("row is not a single directed chain")

        def apply(src, ops, weight=1.0):
            nonlocal product_bytes
            local = defaultdict(list)
            for s, c in ops.items():
                local[by_site[s]].append((s, c))
            first = (min(local) if forward else max(local)) if src is None else None
            out = []
            for x, (block, legs) in enumerate(row):
                if first is not None and (x < first if forward else x > first):
                    stats["identity_skips"] += 1
                    pair = ("identity", x)
                    if pair not in products:
                        d = self.net.dimensions[legs[2]] if legs[2] else 1
                        z = np.zeros((1, d * d, 1))
                        z[0, 0, 0] = np.sqrt(d)
                        products[pair] = z
                    out.append(products[pair])
                    continue
                key = x, tuple(sorted(local[x]))
                if key not in tiles:
                    tiles[key] = self.transfer(block, legs, dict(local[x]))
                tile = tiles[key]
                a = None if src is None else src[x]
                pair = key, id(a), x == first
                if pair not in products:
                    l, i, o, b = tile.shape
                    if a is None:
                        z = tile[:, 0, :, :] * i**0.25
                        if x == first:
                            z = z[:1, :, :] * l**0.25 if forward else z[:, :, :1] * b**0.25
                    else:
                        u, d, v = a.shape
                        if d != i:
                            raise ValueError(("row input mismatch", i, d))
                        required = u * l * o * v * b * 8
                        if product_bytes + required > self.max_bytes:
                            raise MemoryError("Row products exceed the local memory budget")
                        z = np.einsum("aib,lior->alobr", a, tile, optimize=True).reshape(
                            u * l, o, v * b
                        )
                        stats["product_flops"] += 2 * z.size * i
                    product_bytes += z.nbytes
                    stats["peak_product_elements"] = max(stats["peak_product_elements"], z.size)
                    products[pair] = z
                else:
                    stats["product_reuse"] += 1
                out.append(products[pair])
            if weight != 1:
                out[0] = weight * out[0]
            return out

        contributions = [apply(old, {})] if old is not None else []
        pending = set()
        for sites, c, w in terms:
            here = set(sites) & now
            if not here:
                continue
            if len(here) < len(sites):
                pending.update((s, c) for s in here)
            elif here - seen:
                prior = here & seen
                src = opened[next(iter(prior)), c] if prior else None
                contributions.append(apply(src, dict.fromkeys(here - seen, c), w))

        def pack(ts):
            return compress(ts, self.rank, True, stats)

        H = pack(contributions)
        next_open = {}
        for s, c in sorted(pending):
            t = apply(opened[s, c], {}) if s in seen else apply(None, {s: c})
            next_open[s, c] = pack([t])
        stats["peak_products_bytes"] = max(
            stats["peak_products_bytes"], sum(a.nbytes for a in products.values())
        )
        if any(not np.isfinite(a).all() for a in products.values()):
            raise FloatingPointError("Nonfinite row core")
        return H, next_open

    def boundary(self, cores, labels):
        if [e for e in labels if e is not None] != self.edges:
            raise ValueError(("misordered row", labels, self.edges))
        out = []
        for e, a in zip(labels, cores):
            if e is not None:
                out.append(a)
            elif out:
                out[-1] = np.tensordot(out[-1], a[:, 0, :], axes=1)
            else:  # leading singleton left, handled below
                continue
        if labels[0] is None:
            for i in reversed(range(next(i for i, e in enumerate(labels) if e is not None))):
                out[0] = np.tensordot(cores[i][:, 0, :], out[0], axes=1)
        return Boundary(cores=out, labels=list(self.edges))

    def completed(self, terms):
        if self.ready or not self.nodes:
            return self.cache.get("Hdone")
        start = perf_counter()
        top = "A0" in self.nodes
        h = blake2b(digest_size=32)
        h.update(repr((top, self.rank, True, tuple(terms))).encode())
        state = (None, {})
        seen = set()
        for row in self.geometry(top):
            h.update(repr(row).encode())
            for block, _ in row:
                for v in block:
                    a = self.net.arrays[v]
                    dirs = tuple(
                        (
                            e,
                            self.pos[v] < self.pos[self.net.neighbor(e, v)]
                            if not e.startswith("p")
                            else None,
                        )
                        for e in self.net.labels[v]
                    )
                    h.update(repr((v, a.shape, a.dtype.str, dirs)).encode())
                    h.update(a.tobytes())
            key = h.digest()
            hit = self.store.get(key)
            if hit is None:
                state = self.advance(row, seen, state, terms)
                self.store.put(key, state)
            else:
                state = hit
            seen.update(s for block, _ in row for v in block for s in self.spin_sites[v])
        labels = [legs[2] for _, legs in row]
        H, opened = state
        if H is not None:
            self.cache["Hdone"] = self.boundary(H, labels)
        for pair, t in opened.items():
            self.cache[(pair,)] = self.boundary(t, labels)
        self.stats["region_seconds"] += perf_counter() - start
        self.ready = True
        return self.cache.get("Hdone")

    def operator(self, ops):
        return self.cache[tuple(sorted(ops.items()))] if ops else self.identity


def _row_bonds(coordinates, j2):
    # Preserve the production sum order. Near a degenerate singular value,
    # reordering additions can change the retained subspace of a capped fit.
    index = {site: i for i, site in enumerate(coordinates)}
    for y, x in sorted(index):
        for dy, dx, value in ((0, 1, 1.0), (1, 0, 1.0), (1, 1, j2), (1, -1, j2)):
            neighbor = (y + dy, x + dx)
            if value and neighbor in index:
                i, j = sorted((index[y, x], index[neighbor]))
                yield i, j, float(value)


class RowEngine:
    def __init__(self, net, rank, j2, field, max_bytes, budget):
        self.net = net
        self.rank = rank
        self.max_bytes = max_bytes
        self.max_elements = min(max_bytes // 16, 64 * 1024**2)
        self.regions = {}
        self.horizontal_cache = OrderedDict()
        self.conjugates = {}
        self.horizontal_bytes = 0
        self.horizontal_budget = min(budget // 4, 64 * 1024**2)
        self.rowcache = RowCache(budget - self.horizontal_budget)
        self.stats = Counter()
        self.plans = OrderedDict()
        if field is None:
            self.terms = [
                ((i, j), a, J) for i, j, J in _row_bonds(net.coordinates, j2) for a in range(3)
            ]
        else:
            self.terms = [((i, j), 2, -4.0 * J) for i, j, J in _row_bonds(net.coordinates, 0.0)]
            self.terms.extend(((i,), 0, -2.0 * field) for i in range(net.nsites))

    def operator(self):
        return RowOperator(self)

    def get_region(self, nodes):
        key = tuple(sorted(nodes))
        n = self.net
        pos = {node: i for i, node in enumerate(n.order)}
        signature = tuple(
            (
                v,
                tuple(n.labels[v]),
                n.arrays[v].shape,
                n.arrays[v].dtype.str,
                blake2b(n.arrays[v].tobytes(), digest_size=16).digest(),
            )
            for v in key
        )
        edges = tuple(
            sorted(
                (e, tuple(sorted(ab, key=pos.get)), n.dimensions[e])
                for e, ab in n.edges.items()
                if nodes.intersection(ab)
            )
        )
        entry = self.regions.get(key)
        if entry is not None and entry[:2] == (signature, edges):
            self.stats["region_reuses"] += 1
            return entry[2]
        self.horizontal_cache.clear()
        self.horizontal_bytes = 0
        region = StripRegion(n, nodes, self.rank, self.stats, self.max_bytes, self.rowcache)
        self.regions[key] = (signature, edges, region)
        self.stats["region_builds"] += 1
        return region

    def column_factors(self, arrays, labels, columns, roles):
        """Exact horizontal prefix/suffix reuse. No horizontal SVD or rank cut."""
        width = self.net.shape[1]
        xc = self.net.coordinates[self.net.site_of[self.net.center]][1]
        groups = [[] for _ in range(width)]
        for a, ls, x, role in zip(arrays, labels, columns, roles):
            groups[x].append((a, ls, role))

        def side(order):
            previous = []
            for x in order:
                factors = previous + groups[x]
                if not factors:
                    continue
                va, la, _ = map(list, zip(*factors))
                counts = Counter(e for ls in la for e in ls)
                out = [e for e, count in counts.items() if count == 1]
                key = tuple(
                    (id(a), self.active_hash.get(id(a)), tuple(ls), role) for a, ls, role in factors
                )
                if key in self.horizontal_cache:
                    a = self.horizontal_cache[key][1]
                    self.horizontal_cache.move_to_end(key)
                    self.stats["horizontal_hits"] += 1
                else:
                    a = column_contract(va, la, out, self.plans, self.max_elements, self.stats)
                    self.stats["horizontal_contractions"] += 1
                    if a.nbytes <= self.horizontal_budget:
                        while (
                            self.horizontal_cache
                            and self.horizontal_bytes + a.nbytes > self.horizontal_budget
                        ):
                            _, (_, v) = self.horizontal_cache.popitem(last=False)
                            self.horizontal_bytes -= v.nbytes
                        self.horizontal_cache[key] = (tuple(va), a)
                        self.horizontal_bytes += a.nbytes
                    self.stats["horizontal_peak_bytes"] = max(
                        self.stats["horizontal_peak_bytes"], self.horizontal_bytes
                    )
                self.stats["max_horizontal_elements"] = max(
                    self.stats["max_horizontal_elements"], a.size
                )
                previous = [(a, out, ("prefix", "horizontal"))]
            return previous

        final = side(range(xc)) + groups[xc] + side(range(width - 1, xc, -1))
        va, la, rs = map(list, zip(*final))
        return va, la, rs

    def prepare(self):
        terms_h = self.terms
        n = self.net
        parts, physical = owner_partition(n)
        allowed = {tuple(sorted(parts[p])) for p in ("top", "bottom")}
        self.regions = {k: v for k, v in self.regions.items() if k in allowed}
        frozen_start = perf_counter()
        regions = {p: self.get_region(parts[p]) for p in ("top", "bottom")}
        self.stats["frozen_seconds"] += perf_counter() - frozen_start
        regionof = {
            s: next(p for p, ns in parts.items() if node in ns) for s, node in physical.items()
        }
        # Guard cached horizontal prefixes against in-place edits as well as
        # replacement. Live references in each entry prevent recycling ids.
        self.active_hash = {}
        self.conjugates = {
            v: pair for v, pair in self.conjugates.items() if v in parts["active"] and v != n.center
        }
        fixed = []
        fixedls = []
        fixedcols = []
        fixedroles = []
        for node in sorted(parts["active"]):
            if node == n.center:
                continue

            value = n.arrays[node]
            digest = blake2b(value.tobytes(), digest_size=16).digest()
            self.active_hash[id(value)] = digest
            fingerprint = (value.shape, value.dtype.str, digest)
            if node not in self.conjugates or self.conjugates[node][0] != fingerprint:
                self.conjugates[node] = (fingerprint, value.conj())
            for tag, a in [("b:", self.conjugates[node][1]), ("k:", value)]:
                fixed.append(a)
                fixedls.append([tag + e for e in n.labels[node]])
                fixedcols.append(n.coordinates[n.site_of[node]][1])
                fixedroles.append(("bra" if tag == "b:" else "ket", node))
        activephys = sorted(s for s, p in regionof.items() if p == "active")
        output = [tag + e for tag in ("b:", "k:") for e in n.labels[n.center]]
        terms = []

        def add(ops, coeff=1.0, done=None):
            arrays = list(fixed)
            labels = [list(ls) for ls in fixedls]
            columns = list(fixedcols)
            roles = list(fixedroles)
            identify = {}
            for p, region in regions.items():
                frozen_start = perf_counter()
                b = (
                    region.completed(terms_h)
                    if p == done
                    else region.operator({s: a for s, a in ops.items() if regionof[s] == p})
                )
                self.stats["frozen_seconds"] += perf_counter() - frozen_start
                if b is None:
                    return
                if b is region.identity:
                    # Frozen norm = exact identity by the checked isometries.
                    # Identify the two ends rather than multiplying dense I.
                    for edge in b.labels:
                        identify["k:" + edge] = "b:" + edge
                    continue
                unpack_start = perf_counter()
                vs, ls = region.factors(b, p)
                arrays.extend(vs)
                labels.extend(ls)
                self.stats["boundary_unpack_seconds"] += perf_counter() - unpack_start
                columns.extend(
                    [n.coordinates[n.site_of[n.edges[e][0]]][1] for e in b.labels]
                    if b.cores
                    else [0]
                )
                roles.extend([("boundary", p)] * len(vs))
            for s in activephys:
                if s not in ops and physical[s] != n.center:
                    identify["k:p" + str(s)] = "b:p" + str(s)
                    continue
                arrays.append(SPIN[ops[s]] if s in ops else IDENTITY)
                labels.append(["b:p" + str(s), "k:p" + str(s)])
                columns.append(n.coordinates[s][1])
                roles.append(("operator", str(s)))
            # Center indices must remain distinct even when a boundary norm
            # supplies identity on them: retain that 2-index identity explicitly.
            for source, target in list(identify.items()):
                if source in output or target in output:
                    edge = source[2:]
                    arrays.append(identity_matrix(n.dimensions[edge]))
                    labels.append([target, source])
                    columns.append(n.coordinates[n.site_of[n.center]][1])
                    roles.append(("boundary", "identity"))
                    del identify[source]
            labels = [[identify.get(e, e) for e in ls] for ls in labels]
            tick = perf_counter()

            va, la, rs = self.column_factors(arrays, labels, columns, roles)
            terms.append((coeff, va, la, rs))
            self.stats["local_seconds"] += perf_counter() - tick

        for p in regions:
            add({}, done=p)
        for sites, component, weight in terms_h:
            owners = {regionof[site] for site in sites}
            if owners != {"top"} and owners != {"bottom"}:
                add(dict.fromkeys(sites, component), weight)

        terms, _ = combine_terms(terms, min(32 * 1024**2, self.max_bytes // 8))
        return terms, output[: len(output) // 2], output[len(output) // 2 :]
