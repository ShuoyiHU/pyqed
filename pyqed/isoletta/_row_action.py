"""Bounded contraction plans and a complex single-site Hamiltonian."""

from collections import defaultdict
from functools import lru_cache
from math import prod

import numpy as np
import opt_einsum as oe
from scipy import linalg
from scipy.sparse.linalg import LinearOperator, eigsh


def combine_terms(terms, byte_budget):
    """Regroup only terms with identical indices and identical other operands.

    The input and each intermediate group hold live references to every
    operand, so object identity is safe within this one prepared operator.
    """
    families = defaultdict(list)
    for term in terms:
        weight, values, labels, roles = term
        key = (tuple(map(tuple, labels)), tuple(roles), tuple(v.shape for v in values))
        families[key].append(term)

    result = []
    bytes_created = 0
    for family in families.values():
        while len(family) > 1:
            identities = [tuple(map(id, term[1])) for term in family]
            best_groups = None
            best_score = 0
            for slot in range(len(identities[0])):
                groups = defaultdict(list)
                for i, ids in enumerate(identities):
                    groups[ids[:slot] + ids[slot + 1 :]].append(i)
                savings = len(family) - len(groups)
                if savings > best_score:
                    best_groups, best_slot, best_score = groups, slot, savings
            if best_groups is None:
                break
            merged = []
            for indices in best_groups.values():
                first = family[indices[0]]
                if len(indices) == 1:
                    merged.append(first)
                    continue
                operands = [family[i][1][best_slot] for i in indices]
                weights = [family[i][0] for i in indices]
                dtype = np.result_type(*[op.dtype for op in operands], *weights)
                nbytes = prod(operands[0].shape) * dtype.itemsize
                # Leave space for both the accumulator and multiplication scratch.
                if bytes_created + 2 * nbytes > byte_budget:
                    merged.extend(family[i] for i in indices)
                    continue
                combined = np.zeros(operands[0].shape, dtype=dtype)
                for weight, op in zip(weights, operands):
                    combined += op if weight == 1 else weight * op
                values = list(first[1])
                values[best_slot] = combined
                merged.append((1.0, values, first[2], first[3]))
                bytes_created += nbytes
            if len(merged) == len(family):
                break
            family = merged
        result.extend(family)
    return result, bytes_created


def equation(labels, output):
    names = list(dict.fromkeys(e for ls in labels for e in ls))
    symbol = {e: oe.get_symbol(i) for i, e in enumerate(names)}
    return (
        ",".join("".join(symbol[e] for e in ls) for ls in labels)
        + "->"
        + "".join(symbol[e] for e in output)
    )


def vector_first(eq, shapes):
    left, output = eq.split("->")
    live = left.split(",")
    dims = {e: d for ls, shape in zip(live, shapes) for e, d in zip(ls, shape)}
    path = []
    active = len(live) - 1
    while len(live) > 1:
        candidates = []
        for i in range(len(live)):
            if i == active:
                continue
            common = set(live[i]) & set(live[active])
            needed = set(output + "".join(ls for j, ls in enumerate(live) if j not in (i, active)))
            union = set(live[i] + live[active])
            result = union & needed
            candidates.append(
                (
                    not bool(common),
                    prod(dims[e] for e in union),
                    prod(dims[e] for e in result),
                    i,
                    "".join(e for e in dict.fromkeys(live[i] + live[active]) if e in result),
                )
            )
        _, _, _, i, out = min(candidates)
        path.append((i, active))
        live = [ls for j, ls in enumerate(live) if j not in (i, active)] + [out]
        active = len(live) - 1
    return path


def size_first(eq, shapes):
    left, output = eq.split("->")
    live = left.split(",")
    dims = {e: d for ls, shape in zip(live, shapes) for e, d in zip(ls, shape)}
    path = []
    while len(live) > 1:
        options = []
        for i in range(len(live)):
            for j in range(i):
                union = set(live[i] + live[j])
                needed = set(output + "".join(ls for k, ls in enumerate(live) if k not in (i, j)))
                result = union & needed
                options.append(
                    (
                        not bool(set(live[i]) & set(live[j])),
                        prod(dims[e] for e in result),
                        prod(dims[e] for e in union),
                        j,
                        i,
                        "".join(e for e in dict.fromkeys(live[j] + live[i]) if e in result),
                    )
                )
        _, _, _, j, i, out = min(options)
        path.append((j, i))
        live = [ls for k, ls in enumerate(live) if k not in (i, j)] + [out]
    return path


def choose_plan(labels, shapes, output, limit):
    return _plan(equation(labels, output), tuple(shapes), limit)


@lru_cache(maxsize=4096)
def _plan(eq, shapes, limit):
    candidates = []
    for method in ("greedy", vector_first(eq, shapes), size_first(eq, shapes)):
        _, info = oe.contract_path(eq, *shapes, shapes=True, optimize=method)
        if info.largest_intermediate <= limit:
            candidates.append(info)
    if not candidates:
        raise MemoryError("No contraction path within max_cut_bytes")
    return min(candidates, key=lambda x: x.opt_cost)


def column_contract(arrays, labels, output, plans, limit, stats):
    eq = equation(labels, output)
    shapes = tuple(a.shape for a in arrays)
    key = eq, shapes, limit
    if key not in plans:
        info = _plan(eq, shapes, limit)
        plans[key] = (
            oe.contract_expression(eq, *shapes, optimize=info.path),
            int(info.opt_cost),
        )
        if len(plans) > 512:
            plans.popitem(last=False)
    plans.move_to_end(key)
    expr, flops = plans[key]
    stats["column_flops"] += flops
    return expr(*arrays, backend="numpy")


@lru_cache(maxsize=8192)
def compiled_node(eq, shapes):
    # Each node is already a prescribed contraction; never optimize it again.
    path = [tuple(range(len(shapes)))]
    _, detail = oe.contract_path(eq, *shapes, shapes=True, optimize=path)
    lhs, out = eq.split("->")
    dims = {e: d for ls, shape in zip(lhs.split(","), shapes) for e, d in zip(ls, shape)}
    return (
        tuple(dims[e] for e in out),
        int(detail.opt_cost),
        oe.contract_expression(eq, *shapes, optimize=path),
    )


class ConstantCache:
    def __init__(self, budget=256 * 1024**2):
        self.values = {}
        self.bytes = 0
        self.budget = budget
        self.hits = 0
        self.flops = 0


class Graph:
    def __init__(self, values, labels, shape, variable, output, cache, limit):
        shapes = [v.shape for v in values] + [shape]
        info = choose_plan(labels + [variable], shapes, output, limit)
        # refs are either immutable arrays or dynamic intermediate indices.
        self.constants = list(values)
        live = [("const", i) for i in range(len(values))] + [("dynamic", 0)]
        keys = [("leaf", id(a), tuple(ls)) for a, ls in zip(values, labels)] + [None]
        ss = list(shapes)
        self.operations = []
        self.flops = 0
        self.prep_flops = 0
        for positions, removed, eq, remaining, blas in info.contraction_list:
            refs = [live[i] for i in positions]
            ks = tuple(keys[i] for i in positions)
            subshapes = [ss[i] for i in positions]
            oshape, node_flops, expression = compiled_node(eq, tuple(subshapes))
            constant = all(ref[0] == "const" for ref in refs)
            ck = ("constant", eq, ks) if constant else None
            array = None
            if constant and ck in cache.values:
                array = cache.values[ck]
                cache.hits += 1
            elif constant and prod(oshape) * 16 <= cache.budget - cache.bytes:
                array = expression(*[self.constants[i] for _, i in refs], backend="numpy")
                cache.values[ck] = array
                cache.bytes += array.nbytes
                cache.flops += node_flops
                self.prep_flops += node_flops
            if array is not None:
                newref = ("const", len(self.constants))
                self.constants.append(array)
            else:
                newref = ("dynamic", len(self.operations) + 1)
                self.operations.append((expression, refs))
                self.flops += node_flops
            for i in sorted(positions, reverse=True):
                live.pop(i)
                keys.pop(i)
                ss.pop(i)
            live.append(newref)
            keys.append(ck)
            ss.append(oshape)
        self.final = live[0]
        self.last_use = {}
        for k, (eq, refs) in enumerate(self.operations, 1):
            for typ, i in refs:
                if typ == "dynamic":
                    self.last_use[i] = k

    def __call__(self, x):
        dynamic = {0: x}
        for k, (eq, refs) in enumerate(self.operations, 1):
            arrays = [self.constants[i] if typ == "const" else dynamic[i] for typ, i in refs]
            dynamic[k] = eq(*arrays, backend="numpy")
            for typ, i in refs:
                if typ == "dynamic" and self.last_use.get(i) == k and ("dynamic", i) != self.final:
                    dynamic.pop(i, None)
        typ, i = self.final
        return self.constants[i] if typ == "const" else dynamic[i]


def _start(matrix, initial):
    """Seed a disconnected zero-support block of an explicit Hamiltonian."""
    support = np.flatnonzero(initial)
    missing = np.flatnonzero(initial == 0)
    if matrix is None or not len(missing):
        return initial.copy()
    chunk = max(1, 131072 // len(support))
    for i in range(0, len(missing), chunk):
        if np.any(matrix[np.ix_(missing[i : i + chunk], support)]):
            return initial.copy()
    rng = np.random.default_rng(81347)
    added = rng.normal(size=len(missing))
    if np.iscomplexobj(initial):
        added = added + 1j * rng.normal(size=len(missing))
    v = initial.copy()
    v[missing] = added * (1e-3 * np.linalg.norm(v) / np.linalg.norm(added))
    return v / np.linalg.norm(v)


class RowOperator:
    """Use a dense local matrix only if its work fits the matvec budget."""

    def __init__(self, engine):
        before = engine.stats.copy()
        self.shape = engine.net.arrays[engine.net.center].shape
        self.size = prod(self.shape)
        self.calls = 0
        terms, output, variable = engine.prepare()
        limit = engine.max_elements
        cache = ConstantCache(min(engine.max_bytes // 4, 256 * 1024**2))
        small = self.size <= 2048 and self.size**2 <= limit
        if small:
            direct = iterative = 0
            try:
                for _, values, labels, _ in terms:
                    shapes = [a.shape for a in values]
                    direct += choose_plan(
                        labels + [[]], shapes + [()], output + variable, limit
                    ).opt_cost
                    iterative += choose_plan(
                        labels + [variable], shapes + [self.shape], output, limit
                    ).opt_cost
                small = direct <= (self.size if self.size <= 64 else 8) * iterative
            except MemoryError:
                small = False
        self.graphs = []
        self.matrix = None
        if small:
            self.matrix = np.zeros((self.size, self.size), complex)
            for weight, values, labels, _ in terms:
                g = Graph(values, labels, (), [], output + variable, cache, limit)
                self.matrix += weight * g(np.array(1.0)).reshape(self.matrix.shape)
        else:
            for weight, values, labels, _ in terms:
                g = Graph(values, labels, self.shape, variable, output, cache, limit)
                self.graphs.append((weight, g))
        self.stats = {
            "environment_seconds": engine.stats["frozen_seconds"] - before["frozen_seconds"],
            "reused_tensors": engine.stats["horizontal_hits"] - before["horizontal_hits"],
            "column_flops": engine.stats["column_flops"] - before["column_flops"],
            "boundary_rank": engine.rank,
            "row_fit_cumulative": dict(engine.rowcache.stats),
            "matvec_flops": 2 * self.size**2 if small else sum(g.flops for _, g in self.graphs),
        }

    @staticmethod
    def flat(a):
        return a.reshape(-1)

    def action(self, x):
        self.calls += 1
        if self.matrix is not None:
            return self.matrix @ x.reshape(-1)
        a = x.reshape(self.shape)
        y = np.zeros(self.shape, complex)
        for weight, g in self.graphs:
            y += weight * g(a)
        return y.reshape(-1)

    def solve(self, a, seed):
        old = self.flat(a)
        before = float(np.vdot(old, self.action(old)).real)
        rng = np.random.default_rng(417)
        x, y = [rng.normal(size=self.size) + 1j * rng.normal(size=self.size) for _ in range(2)]
        hx, hy = self.action(x), self.action(y)
        skew = float(
            abs(np.vdot(x, hy) - np.vdot(hx, y))
            / max(np.linalg.norm(hx) * np.linalg.norm(y), 1e-300)
        )
        if self.size <= 64:
            if self.matrix is None:
                self.matrix = np.column_stack([self.action(x) for x in np.eye(self.size)])
            values, vectors = linalg.eigh(self.matrix, subset_by_index=(0, min(1, self.size - 1)))
        else:
            op = LinearOperator((self.size, self.size), matvec=self.action, dtype=complex)
            values, vectors = eigsh(
                op,
                k=1,
                which="SA",
                tol=1e-12,
                maxiter=max(1000, 5 * self.size),
                v0=_start(self.matrix, old),
            )
        v = vectors[:, 0]
        energy = float(values[0])
        residual = float(np.linalg.norm(self.action(v) - energy * v))
        overlap = np.vdot(v, old)
        if abs(overlap):
            v = v * (overlap / abs(overlap))
        if (
            not np.isfinite([energy, before, residual, skew]).all()
            or skew > 1e-10
            or residual > 1e-9
            or energy > before + 1e-10
        ):
            raise ArithmeticError(("Fitted local solve", energy, before, residual, skew))
        return v.reshape(self.shape), dict(
            energy=energy,
            energy_before_solve=before,
            center_dimension=self.size,
            matvecs=self.calls,
            residual=residual,
            skew=skew,
            operator_bytes=0 if self.matrix is None else self.matrix.nbytes,
            storage="matrix_free" if self.matrix is None else "matrix",
            **self.stats,
        )
