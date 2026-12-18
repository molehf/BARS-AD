"""Pearson dependency graph, motif ranking and online feedback."""

from itertools import combinations

import numpy as np


def generate_motifs(edges, N, include_wedge=True, include_triangle=True):
    """From an edge list, generate connected 2-3 node motifs.

    Returns dict with keys 'edge', 'wedge', 'triangle'. Each value is a list
    of tuples (sorted node tuples).
    """
    edge_set = set(tuple(sorted(e)) for e in edges)
    motifs = {"edge": list(edge_set)}

    if not (include_wedge or include_triangle):
        return motifs

    # adjacency for fast neighbour lookup
    adj = {i: set() for i in range(N)}
    for i, j in edge_set:
        adj[i].add(j)
        adj[j].add(i)

    wedges = set()
    triangles = set()
    for i in range(N):
        nbrs = sorted(adj[i])
        for a in range(len(nbrs)):
            for b in range(a + 1, len(nbrs)):
                u, v = nbrs[a], nbrs[b]
                # wedge centered at i: (i, u, v)
                wedge = tuple(sorted((i, u, v)))
                if include_wedge:
                    wedges.add(wedge)
                if include_triangle and (u in adj[v]):
                    triangles.add(wedge)

    motifs["wedge"] = list(wedges)
    motifs["triangle"] = list(triangles)
    return motifs


class LinUCBPolicy:
    def __init__(self, n_motifs, d=2, alpha=1.0, reg=1.0):
        self.M = n_motifs
        self.d = d
        self.alpha = alpha
        self.A = np.array([np.eye(d) * reg for _ in range(n_motifs)])  # (M, d, d)
        self.b = np.zeros((n_motifs, d))
        self.theta = np.zeros((n_motifs, d))
        self._update_theta()

    def _update_theta(self):
        for a in range(self.M):
            self.theta[a] = np.linalg.solve(self.A[a], self.b[a])

    def select(self, contexts, budget, available_idx=None):
        """Rank candidates by the contextual upper confidence bound."""
        if available_idx is None:
            available_idx = list(range(self.M))
        idx = np.asarray(available_idx, dtype=np.intp)
        x = np.asarray(contexts, dtype=np.float64)[idx]
        theta = self.theta[idx]
        mean = np.einsum("ij,ij->i", x, theta)
        solved = np.linalg.solve(self.A[idx], x[:, :, None])[:, :, 0]
        var = np.einsum("ij,ij->i", x, solved)
        scores = mean + self.alpha * np.power(np.maximum(var, 0.0), 0.5)
        order = np.argsort(scores)[::-1]
        return [available_idx[i] for i in order[:budget]]

    def update(self, motif_idx, context, reward):
        """Update arm statistics after observing a reward."""
        x = np.asarray(context, dtype=np.float64).reshape(-1)
        self.A[motif_idx] += np.outer(x, x)
        self.b[motif_idx] += reward * x
        self.theta[motif_idx] = np.linalg.solve(self.A[motif_idx], self.b[motif_idx])


def unique_motif_selection(order, motifs, budget):
    """Scan ranked motifs under a budget on their unique endpoints."""
    if budget < 1:
        raise ValueError("Positive unique-variable budget required")
    nodes, selected = set(), []
    for idx in order:
        union = nodes | set(motifs[idx])
        if len(union) <= budget and union != nodes:
            selected.append(int(idx))
            nodes = union
    return selected, sorted(nodes)


def correlation_edges(normal, threshold):
    """Return pairs whose absolute fitted Pearson correlation exceeds threshold."""
    columns = normal.shape[1]
    if columns < 2:
        return []
    correlation = np.abs(np.corrcoef(normal.T))
    return [(i, j) for i, j in combinations(range(columns), 2)
            if correlation[i, j] > threshold]


class FeedbackSelector:
    """Select motifs from current node evidence and previously observed drift."""

    def __init__(self, motifs, budget, normal_evidence):
        self.motifs = motifs
        self.budget = budget
        self.normal_evidence = normal_evidence
        self.policy = LinUCBPolicy(len(motifs))
        self.drift = np.zeros(len(motifs), dtype=float)
        self.previous_nodes = []
        self.previous_motifs = []
        self.previous_contexts = np.empty((0, 2))
        self.groups = []
        self.edge_to_motifs = {}
        for size in (2, 3):
            indices = [i for i, motif in enumerate(motifs) if len(motif) == size]
            if indices:
                nodes = np.asarray([motifs[i] for i in indices], dtype=np.intp)
                self.groups.append((indices, nodes))
        for index, motif in enumerate(motifs):
            for edge in combinations(motif, 2):
                self.edge_to_motifs.setdefault(edge, []).append(index)

    def select(self, evidence):
        if self.previous_motifs:
            previous = self.previous_nodes
            gain = float(evidence[previous].mean()) - float(self.normal_evidence[previous].mean())
            reward = float(np.tanh(gain))
            for index, context in zip(self.previous_motifs, self.previous_contexts):
                self.policy.update(index, context, reward)

        contexts = np.zeros((len(self.motifs), 2), dtype=float)
        contexts[:, 1] = self.drift
        for indices, nodes in self.groups:
            contexts[indices, 0] = evidence[nodes].mean(axis=1)

        order = self.policy.select(contexts, len(self.motifs)) if self.motifs else []
        accepted, nodes = unique_motif_selection(order, self.motifs, self.budget)
        if not nodes:
            nodes = sorted(np.argsort(-evidence, kind="stable")[:self.budget].tolist())
        self.previous_nodes = nodes
        self.previous_motifs = accepted
        self.previous_contexts = contexts[accepted]
        return nodes

    def observe_drift(self, edge_values):
        values_by_motif = {}
        for edge, value in edge_values.items():
            for index in self.edge_to_motifs.get(edge, ()):
                values_by_motif.setdefault(index, []).append(value)
        for index, values in values_by_motif.items():
            self.drift[index] = np.mean(values)
