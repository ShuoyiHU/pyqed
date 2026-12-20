"""A/W tensor graph with explicit labels and a single isometric center."""

import json
from copy import deepcopy
from graphlib import TopologicalSorter
from itertools import product
from math import prod
from time import perf_counter

import numpy as np
import opt_einsum as oe

from .geometry import snake


class Contractions:
    """Shape/label-keyed contraction plans; values are never cached."""

    def __init__(self, max_intermediate_elements=32_000_000):
        self.plans = {}
        self.profile = {}
        self.max_intermediate_elements = int(max_intermediate_elements)

    def contract(self, arrays, labels, output=(), *, stage="contract", backend="numpy"):
        names = list(dict.fromkeys(x for group in labels for x in group))
        mapping = {x: oe.get_symbol(i) for i, x in enumerate(names)}
        expression = ",".join("".join(mapping[x] for x in group) for group in labels)
        expression += "->" + "".join(mapping[x] for x in output)
        shapes = tuple(tuple(a.shape) for a in arrays)
        key = expression, shapes
        if key not in self.plans:
            begin = perf_counter()
            path, info = oe.contract_path(expression, *shapes, shapes=True, optimize="greedy")
            if int(info.largest_intermediate) > self.max_intermediate_elements:
                path, info = oe.contract_path(expression, *shapes, shapes=True, optimize="auto-hq")
            if int(info.largest_intermediate) > self.max_intermediate_elements:
                raise MemoryError(
                    "%s contraction needs %d intermediate elements; limit %d. No rank was reduced."
                    % (stage, int(info.largest_intermediate), self.max_intermediate_elements)
                )
            plan = oe.contract_expression(expression, *shapes, optimize=path)
            self.plans[key] = plan, int(info.largest_intermediate), float(info.opt_cost)
            row = self.profile.setdefault(
                stage,
                dict(
                    calls=0,
                    seconds=0.0,
                    plan_seconds=0.0,
                    max_intermediate_elements=0,
                    planned_work=0.0,
                    max_output_elements=0,
                ),
            )
            row["plan_seconds"] += perf_counter() - begin
            row["max_intermediate_elements"] = max(
                row["max_intermediate_elements"], int(info.largest_intermediate)
            )
        row = self.profile.setdefault(
            stage,
            dict(
                calls=0,
                seconds=0.0,
                plan_seconds=0.0,
                max_intermediate_elements=0,
                planned_work=0.0,
                max_output_elements=0,
            ),
        )
        begin = perf_counter()
        plan, intermediate, work = self.plans[key]
        result = plan(*arrays, backend=backend)
        row["calls"] += 1
        row["seconds"] += perf_counter() - begin
        row["planned_work"] += work
        row["max_intermediate_elements"] = max(row["max_intermediate_elements"], intermediate)
        row["max_output_elements"] = max(row["max_output_elements"], int(prod(result.shape)))
        return result


class ChainState:
    """A linked-W state, including any open transfers. Indices start at zero."""

    def __init__(self, shape, *, ties, physical_dim=2):
        self.shape = tuple(shape)
        self.coordinates = snake(self.shape)
        self.nsites = len(self.coordinates)
        self.physical_dim = int(physical_dim)
        pairs = [tuple(sorted(map(int, edge))) for edge in ties]
        if len({i for i, j in pairs}) != len(pairs):
            raise ValueError("Only one opening per site is supported")
        if len(set(pairs)) != len(pairs):
            raise ValueError("duplicate tie")
        if any(i < 0 or j >= self.nsites or j <= i + 1 for i, j in pairs):
            raise ValueError("ties must connect nonadjacent backbone sites")
        if len({j for _, j in pairs}) != len(pairs):
            raise ValueError("this A--W layout permits one incoming tie per physical site")
        self.ties = sorted(pairs)
        receivers = {j: k for k, (_, j) in enumerate(self.ties)}
        self.edges = {}
        self.kinds = {}
        for i in range(self.nsites - 1):
            self._edge("b%d" % i, "A%d" % i, "A%d" % (i + 1), "backbone")
        for k, (i, j) in enumerate(self.ties):
            self._edge("t%d" % k, "A%d" % i, "W%d" % j, "tie")
            self._edge("v%d" % j, "W%d" % j, "A%d" % j, "internal")
        self.nodes = []
        self.physical_node = {}
        self.labels = {}
        self.site_of = {}
        for i in range(self.nsites):
            a = "A%d" % i
            if i in receivers:
                w = "W%d" % i
                self.nodes.append(w)
                self.labels[w] = ["t%d" % receivers[i], "p%d" % i, "v%d" % i]
                self.site_of[w] = i
                self.physical_node[i] = w
            else:
                self.physical_node[i] = a
            self.nodes.append(a)
            self.site_of[a] = i
            self.labels[a] = ["b%d" % (i - 1)] if i else []
            self.labels[a] += ["v%d" % i if i in receivers else "p%d" % i]
            self.labels[a] += ["b%d" % i] if i + 1 < self.nsites else []
            self.labels[a] += ["t%d" % k for k, (source, _) in enumerate(self.ties) if source == i]
        self.order = list(self.nodes)
        self.dimensions = {"p%d" % i: self.physical_dim for i in range(self.nsites)}
        self.arrays = {}
        self.caps = {}
        self.work = Contractions()
        self.energy = None
        self.direction = -1

    def copy(self):
        """Copy tensors and graph without duplicating cached contraction plans."""
        return deepcopy(self, {id(self.work): Contractions(self.work.max_intermediate_elements)})

    def _edge(self, label, left, right, kind):
        self.edges[label] = left, right
        self.kinds[label] = kind

    @property
    def center(self):
        return self.order[-1]

    def neighbor(self, edge, node):
        a, b = self.edges[edge]
        return b if a == node else a

    def groups(self, node, order=None):
        order = self.order if order is None else order
        positions = {name: i for i, name in enumerate(order)}
        inputs, outputs = [], []
        for label in self.labels[node]:
            if label.startswith("p") or positions[self.neighbor(label, node)] < positions[node]:
                inputs.append(label)
            else:
                outputs.append(label)
        return inputs, outputs

    def matrix(self, node, array=None, order=None):
        if array is None:
            array = self.arrays[node]
        incoming, outgoing = self.groups(node, order)
        axes = [self.labels[node].index(x) for x in incoming + outgoing]
        rows = prod(array.shape[self.labels[node].index(x)] for x in incoming)
        return array.transpose(axes).reshape(rows, -1)

    def tensor(self, node, matrix, dimensions=None, order=None):
        dimensions = self.dimensions if dimensions is None else dimensions
        incoming, outgoing = self.groups(node, order)
        labels = incoming + outgoing
        return matrix.reshape(tuple(dimensions[x] for x in labels)).transpose(
            [labels.index(x) for x in self.labels[node]]
        )

    @staticmethod
    def _allocate(capacities, rows, minimum=None, priorities=None):
        if not capacities:
            return ()
        minimum = (1,) * len(capacities) if minimum is None else tuple(minimum)
        priorities = (0,) * len(capacities) if priorities is None else tuple(priorities)
        if prod(minimum) > rows:
            raise ValueError("existing outgoing ranks exceed input dimension")
        best = None
        # Enumerate all but one dimension; fill the last to its feasible maximum.
        for prefix in product(
            *(range(lo, min(hi, rows) + 1) for lo, hi in zip(minimum[:-1], capacities[:-1]))
        ):
            count = prod(prefix)
            tail = min(capacities[-1], rows // count)
            if tail < minimum[-1]:
                continue
            values = prefix + (tail,)
            key = (prod(values), sum(p * np.log(v) for p, v in zip(priorities, values)), values)
            if best is None or key > best[0]:
                best = key, values
        return best[1]

    def isometry_errors(self):
        """Check every tensor, constructing the graph order only once."""
        positions = {name: i for i, name in enumerate(self.order)}
        errors = {}
        for node in self.order:
            incoming = []
            outgoing = []
            labels = self.labels[node]
            array = self.arrays[node]
            for label in labels:
                if label.startswith("p") or positions[self.neighbor(label, node)] < positions[node]:
                    incoming.append(label)
                else:
                    outgoing.append(label)
            axes = [labels.index(e) for e in incoming + outgoing]
            rows = prod(array.shape[labels.index(e)] for e in incoming)
            matrix = array.transpose(axes).reshape(rows, -1)
            if node == self.center:
                errors[node] = abs(float(np.vdot(matrix, matrix).real) - 1.0)
            else:
                errors[node] = float(
                    np.linalg.norm(matrix.conj().T @ matrix - np.eye(matrix.shape[1]))
                )
        return errors

    def save(self, path):
        meta = dict(
            shape=self.shape,
            ties=self.ties,
            physical_dim=self.physical_dim,
            order=self.order,
            dimensions=self.dimensions,
            caps=self.caps,
            labels=self.labels,
            edges=self.edges,
            kinds=self.kinds,
            energy=self.energy,
            direction=self.direction,
            profile=self.work.profile,
            format="w_chain_v1",
        )
        np.savez_compressed(path, metadata=json.dumps(meta), **self.arrays)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data["metadata"]))
            net = cls(meta["shape"], ties=meta["ties"], physical_dim=meta["physical_dim"])
            net.arrays = {n: data[n].copy() for n in net.nodes}
            for key in [
                "order",
                "dimensions",
                "caps",
                "energy",
                "direction",
                "labels",
                "edges",
                "kinds",
            ]:
                if key in meta:
                    setattr(net, key, meta[key])
            net.edges = {e: tuple(pair) for e, pair in net.edges.items()}
            net.work.profile = meta.get("profile", {})
        return net

    def dense(self):
        """Return amplitudes in lattice row-major order for small-system checks."""
        if self.nsites > 16:
            raise ValueError("Dense checks are limited to 16 spins")
        out = [f"p{self.coordinates.index(site)}" for site in sorted(self.coordinates)]
        return self.work.contract(
            [self.arrays[k] for k in self.nodes], [self.labels[k] for k in self.nodes], out
        ).reshape(-1)


def _initial_chart(net, caps):
    """Build the seeded product with the center at the last snake site."""
    pred = {n: [] for n in net.nodes}
    for i in range(net.nsites - 1):
        pred[f"A{i + 1}"].append(f"A{i}")
    for i, j in net.ties:
        pred[f"W{j}"].append(f"A{i}")
        pred[f"A{j}"].append(f"W{j}")
    order = list(TopologicalSorter(pred).static_order())
    dims = {f"p{i}": net.physical_dim for i in range(net.nsites)}
    edge_caps = {e: caps[net.kinds[e]] for e in net.edges}
    if not net.ties:
        # A tie-free chain cannot have Schmidt rank larger than either
        # physical side of a cut. The forward allocation alone only sees
        # one side and can otherwise make the very first reverse QR
        # infeasible (e.g. a four-column isometry on a two-state end site).
        # This removes redundant columns, not any MPS-D physical states.
        for i in range(net.nsites - 1):
            edge = f"b{i}"
            edge_caps[edge] = min(
                edge_caps[edge], net.physical_dim ** min(i + 1, net.nsites - i - 1)
            )
    for node in order:
        incoming, outgoing = net.groups(node, order)
        rows = prod(dims[e] for e in incoming)
        sizes = net._allocate(
            [edge_caps[e] for e in outgoing],
            rows,
            priorities=[int(net.kinds[e] != "backbone") for e in outgoing],
        )
        dims.update(zip(outgoing, sizes))
        assert prod(sizes) <= rows
    return order, dims


def product_state(shape, D, ties, seed, *, polarized=False):
    """Néel or uniform +Z product with seeded orthonormal completion."""
    net = ChainState(shape, ties=ties, physical_dim=2)
    caps = dict(backbone=D, tie=2, internal=4)
    net.order, net.dimensions = _initial_chart(net, caps)
    net.caps = caps.copy()
    rng = np.random.default_rng(seed)
    for node in net.order:
        incoming, outgoing = net.groups(node)
        rows, cols = (prod(net.dimensions[e] for e in edges) for edges in (incoming, outgoing))
        physical_indices = [
            sum(net.coordinates[net.site_of[node]]) % 2
            if e.startswith("p") and not polarized
            else 0
            for e in incoming
        ]
        position = np.ravel_multi_index(physical_indices, [net.dimensions[e] for e in incoming])
        q = np.zeros((rows, cols))
        q[position, 0] = 1.0
        if cols > 1:
            available = np.arange(rows) != position
            q[available, 1:] = np.linalg.qr(rng.normal(size=(rows - 1, cols - 1)), mode="reduced")[
                0
            ]
        net.arrays[node] = net.tensor(node, q)
    return net
