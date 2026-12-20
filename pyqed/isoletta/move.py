"""Local SVD center moves with a bounded auxiliary chain between W tensors.

No region fitting, no physical block reconstruction, no global state vector.
Two successive SVDs at a branch; endpoint contraction and SVD on arrival.
The expanded endpoint block is resolved before exposing a single-site center.
"""

from graphlib import TopologicalSorter
from math import prod
from time import perf_counter

import numpy as np
from scipy import linalg

from .split import split


def leading_left(matrix, count):
    """Thin SVD, completing unused columns only when count exceeds thin width."""
    u, s, vh = linalg.svd(matrix, full_matrices=False, check_finite=False)
    if count > u.shape[1]:
        # At this point rows > columns; completion costs rows^2, never columns^2.
        u = linalg.qr(
            np.concatenate([u, np.eye(matrix.shape[0], dtype=matrix.dtype)], axis=1),
            mode="economic",
        )[0]
    return u[:, :count], s


class WChainMover:
    def __init__(self, case, chi, *, normalize=True):
        self.case = case
        self.chi = chi
        self.normalize = normalize

    def __call__(self, net, target, index=0):
        started = perf_counter()
        source = net.center
        dest = f"A{target}"
        j = net.site_of[source]
        direction = 1 if target > j else -1
        if abs(target - j) != 1:
            raise ValueError("Center must move one backbone site")
        pos = {n: i for i, n in enumerate(net.order)}
        arrows = {e: tuple(sorted(pair, key=pos.get)) for e, pair in net.edges.items()}
        records = []
        net.caps["aux"] = self.chi

        def put(n, t, legs):
            net.arrays[n] = t
            net.labels[n] = list(legs)

        def edge(e, a, b, kind):
            pair = tuple(sorted((a, b), key=lambda n: net.site_of[n]))

            net.edges[e] = pair
            net.kinds[e] = kind
            arrows[e] = (a, b)

        def contract(items, out, stage):
            return net.work.contract([x[0] for x in items], [x[1] for x in items], out, stage=stage)

        def rowpair(k):
            if "zip_groups" in self.case:
                return tuple(self.case["zip_groups"][k])
            return tuple(net.site_of[f"A{i}"] // net.shape[1] for i in net.ties[k])

        def log_svd(kind, shape, weight, error, tick, **extra):
            records.append(
                dict(
                    kind=kind,
                    matrix_shape=list(shape),
                    input_norm_squared=weight,
                    discarded_weight=error,
                    relative_squared_error=error / max(weight, 1e-300),
                    svd_work_scale=int(prod(shape) * min(shape)),
                    matrix_elements=int(prod(shape)),
                    seconds=perf_counter() - tick,
                    **extra,
                )
            )

        eb = f"b{min(j, target)}"
        aux = [e for e in net.labels[source] if net.kinds.get(e) == "aux"]
        opening = [k for k, (i, r) in enumerate(net.ties) if (r if direction < 0 else i) == j]
        if len(opening) > 1:
            raise ValueError("Multiple opening ties at one site are unsupported")
        if opening:
            k = opening[0]
            i, r = net.ties[k]
            w = f"W{r}"
            eo = f"v{r}" if direction < 0 else f"t{k}"
            ziplegs = [e for e in aux if rowpair(int(e[1:])) == rowpair(k)]
            if len(ziplegs) > 1:
                raise ArithmeticError("More than one incoming auxiliary in a row pair")
            carry = [e for e in aux if e not in ziplegs]
            rows = [e for e in net.labels[source] if e not in [eb, eo] + aux]
            cols = [eb] + carry + [eo] + ziplegs
            sizes = lambda ls: [net.dimensions[e] for e in ls]
            labels = net.labels[source]
            matrix = (
                net.arrays[source]
                .transpose([labels.index(e) for e in rows + cols])
                .reshape(prod(sizes(rows)), -1)
            )
            tick = perf_counter()
            secondary_cap = (
                self.case["requested_v"]
                if direction < 0
                else self.case.get("forward_u", net.caps["tie"])
            )
            # Allocate the outgoing W leg first. The returning leg has
            # its own cap and is determined only after the endpoint merge.
            v = min(secondary_cap, matrix.shape[0])
            choices = [(min(net.caps["backbone"], matrix.shape[0] // v), v)]
            q, X, Y, nb, secondary, split_info = split(
                matrix, sizes(cols), len(carry), choices, self.chi, True
            )
            projection = split_info["projection_error"]
            tail = split_info["separation_error"]
            keep = Y.shape[-1]
            newaux = f"z{k}"
            oldb = "old_backbone"
            oldv = "old_secondary"
            W, wl = net.arrays[w], net.labels[w]
            wout = [e for e in wl if e != eo] + [eo] + ziplegs + [newaux]
            Wnew = contract(
                [(W, [oldv if e == eo else e for e in wl]), (Y, [eo, oldv] + ziplegs + [newaux])],
                wout,
                "w_chain_attach",
            )
            N, nl = net.arrays[dest], net.labels[dest]
            nout = [e for e in nl if e != eb] + [eb] + carry + [newaux]
            Cnew = contract(
                [(N, [oldb if e == eb else e for e in nl]), (X, [eb, oldb] + carry + [newaux])],
                nout,
                "w_chain_absorb",
            )
            net.dimensions.update({eb: nb, eo: secondary, newaux: keep})
            put(source, q.reshape(*sizes(rows), nb, secondary), rows + [eb, eo])
            put(w, Wnew, wout)
            put(dest, Cnew, nout)
            edge(eb, source, dest, "backbone")
            edge(eo, source, w, net.kinds[eo])
            edge(newaux, w, dest, "aux")
            for e in ziplegs:
                edge(e, net.neighbor(e, source), w, "aux")
            for e in carry:
                edge(e, net.neighbor(e, source), dest, "aux")
            log_svd(
                "branch",
                split_info["residual_shape"],
                float(np.vdot(matrix, matrix).real),
                projection + tail,
                tick,
                projection_error=projection,
                separation_error=tail,
                split_optimization=split_info,
                projection_matrix_shape=list(matrix.shape),
                projection_work_scale=int(matrix.size * min(matrix.shape)),
                retained_chi=keep,
                new_backbone=nb,
                new_secondary=secondary,
                retained_singular_values=split_info["retained_singular_values"],
                discarded_singular_values=split_info["discarded_singular_values"],
                zipped_aux=ziplegs,
                carried_aux=carry,
            )
        else:
            rows = [e for e in net.labels[source] if e not in [eb] + aux]
            cols = [eb] + aux
            labels = net.labels[source]
            rs = [net.dimensions[e] for e in rows]
            cs = [net.dimensions[e] for e in cols]
            matrix = (
                net.arrays[source]
                .transpose([labels.index(e) for e in rows + cols])
                .reshape(prod(rs), prod(cs))
            )
            keep = min(net.caps["backbone"], matrix.shape[0])
            tick = perf_counter()
            q, s = leading_left(matrix, keep)
            R = q.conj().T @ matrix
            N, nl = net.arrays[dest], net.labels[dest]
            out = [e for e in nl if e != eb] + [eb] + aux
            Cnew = contract(
                [
                    (N, ["old_backbone" if e == eb else e for e in nl]),
                    (R.reshape(keep, *cs), [eb, "old_backbone"] + aux),
                ],
                out,
                "w_chain_backbone",
            )
            net.dimensions[eb] = keep
            put(source, q.reshape(*rs, keep), rows + [eb])
            put(dest, Cnew, out)
            edge(eb, source, dest, "backbone")
            for e in aux:
                edge(e, net.neighbor(e, source), dest, "aux")
            log_svd(
                "backbone",
                matrix.shape,
                float(np.vdot(matrix, matrix).real),
                float(np.linalg.norm(matrix - q @ R) ** 2),
                tick,
                new_backbone=keep,
            )

        # Arrival at an opposite endpoint: merge immediately. A alone has a
        # nonidentity norm environment until the shared original+aux legs close.
        closing = [
            k
            for k, (i, r) in enumerate(net.ties)
            if (i if direction < 0 else r) == target and f"z{k}" in net.labels[dest]
        ]
        for k in closing:
            i, r = net.ties[k]
            w = f"W{r}"
            a = f"z{k}"
            closed = f"t{k}" if direction < 0 else f"v{r}"
            row = [f"p{r}", f"v{r}" if direction < 0 else f"t{k}"]
            C, cl = net.arrays[dest], net.labels[dest]
            W, wl = net.arrays[w], net.labels[w]
            shared = set(cl) & set(wl)
            if shared != {a, closed}:
                raise ArithmeticError(("Wrong endpoint legs", w, shared))
            cols = [e for e in cl if e not in shared] + [
                e for e in wl if e not in shared and e not in row
            ]
            tick = perf_counter()
            T = contract([(C, cl), (W, wl)], row + cols, "w_chain_resolve")
            rd = [net.dimensions[e] for e in row]
            cd = [net.dimensions[e] for e in cols]
            M = T.reshape(prod(rd), prod(cd))
            keep = min(net.caps[net.kinds[closed]], M.shape[0])
            q, s = leading_left(M, keep)
            R = q.conj().T @ M
            put(w, q.reshape(*rd, keep), row + [closed])
            put(dest, R.reshape(keep, *cd), [closed] + cols)
            net.dimensions[closed] = keep
            edge(closed, w, dest, net.kinds[closed])
            for e in wl:
                if e not in shared and e not in row:
                    edge(e, net.neighbor(e, w), dest, net.kinds[e])
            for mapping in [net.edges, net.kinds, net.dimensions, arrows]:
                del mapping[a]
            log_svd(
                "endpoint",
                M.shape,
                float(np.vdot(M, M).real),
                float(np.linalg.norm(M - q @ R) ** 2),
                tick,
                tie_index=k,
                retained_tie_dimension=keep,
            )

        pred = {n: [] for n in net.nodes}
        for e, (a, b) in arrows.items():
            pred[b].append(a)
        net.order = list(TopologicalSorter(pred).static_order())
        if net.center != dest:
            raise ArithmeticError(("Wrong final center", net.center, dest))
        # Check graph incidence, not just array shapes.
        incidence = {e: set() for e in net.edges}
        for n in net.nodes:
            for e in net.labels[n]:
                if e in incidence:
                    incidence[e].add(n)
        for e, pair in net.edges.items():
            if incidence[e] != set(pair):
                raise ArithmeticError(("Graph incidence", e))
        for n in net.nodes:
            if net.arrays[n].shape != tuple(net.dimensions[e] for e in net.labels[n]):
                raise ArithmeticError(("Shape", n))
        errors = {n: e for n, e in net.isometry_errors().items() if n != dest}
        iso = max(errors.values(), default=0.0)
        if iso > 1e-9:
            raise ArithmeticError(("Isometry lost", errors))
        norm = float(np.linalg.norm(net.arrays[dest]))
        if norm < 1e-14:
            raise FloatingPointError("Move discarded the full state")
        if self.normalize:
            net.arrays[dest] = net.arrays[dest] / norm
        naux = sum(net.kinds.get(e) == "aux" for e in net.labels[dest])
        maximum_aux = self.case.get("max_center_aux", 2)
        if naux > maximum_aux:
            raise ArithmeticError(("Too many center auxiliary legs", naux, maximum_aux))
        if target in [0, net.nsites - 1] and any(k == "aux" for k in net.kinds.values()):
            raise ArithmeticError("Unresolved ties at turnaround")
        return dict(
            kind="w_chain_svd",
            source=source,
            target=dest,
            records=records,
            seconds=perf_counter() - started,
            retained_norm_squared=norm**2,
            center_aux_legs=naux,
            active_aux_edges=sum(k == "aux" for k in net.kinds.values()),
            max_isometry_error=iso,
            chi=self.chi,
        )
