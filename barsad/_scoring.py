"""Node-deviation and conditional-transition scores on uploaded payloads."""

import numpy as np


def quantile_bins(residuals, Q=8):
    """Compute Q quantile bin edges from normal residuals (per variable).

    residuals: (T, N) normal training residuals.
    Returns: bin_edges (N, Q+1) where bin_edges[i] are edges for variable i.
    """
    N = residuals.shape[1]
    edges = np.zeros((N, Q + 1), dtype=np.float64)
    for i in range(N):
        r = residuals[:, i]
        # quantile bins
        qs = np.linspace(0, 1, Q + 1)
        edges[i] = np.quantile(r, qs)
        # guarantee strictly increasing
        for k in range(1, Q + 1):
            if edges[i, k] <= edges[i, k - 1]:
                edges[i, k] = edges[i, k - 1] + 1e-8
    return edges


def discretize(residuals, bin_edges):
    """Discretize residuals (T, N) into state indices (T, N) in [0, Q-1]."""
    T, N = residuals.shape
    Q = bin_edges.shape[1] - 1
    states = np.zeros((T, N), dtype=np.int32)
    for i in range(N):
        # np.digitize returns 1..Q; subtract 1 for 0-indexed
        s = np.digitize(residuals[:, i], bin_edges[i, 1:-1])
        states[:, i] = np.clip(s, 0, Q - 1)
    return states


def conditional_transition(states_i, states_j, lag, Q):
    """Compute T(j_t | i_{t-l}) as a (Q, Q) matrix (vectorized).

    Row = state of i at t-l, col = state of j at t.
    Returns transition probabilities (row-normalized) with Laplace smoothing.
    """
    si = states_i[:len(states_i) - lag]
    sj = states_j[lag:]
    # counts[si, sj] using bincount trick
    flat = si * Q + sj
    counts = np.bincount(flat, minlength=Q * Q).reshape(Q, Q).astype(np.float64)
    counts += 1.0  # Laplace smoothing
    row_sums = counts.sum(axis=1, keepdims=True)
    return counts / row_sums


def js_divergence(P, Q):
    """Jensen-Shannon divergence between two probability distributions (same shape)."""
    M = 0.5 * (P + Q)
    # KL(P || M) and KL(Q || M), summing over the last axis
    def kl(A, B):
        # avoid log(0)
        mask = A > 0
        return np.sum(np.where(mask, A * np.log(np.where(mask, A / np.where(B > 0, B, 1e-12), 1.0)), 0.0), axis=-1)
    return 0.5 * np.mean(kl(P, M) + kl(Q, M))


class RelationTokenizer:
    def __init__(self, Q=8, lags=(1, 2, 4, 8)):
        self.Q = Q
        self.lags = list(lags)
        self.bin_edges = None
        self.baseline_T = None  # dict {(i,j,l): (Q,Q) baseline transition}
        self.edges = None
        self.N = None

    def fit(self, normal_residuals, edges=None):
        """Estimate quantile bins and baseline conditional transitions.

        edges: list of (i,j) pairs to compute baseline for. If None, all pairs.
        """
        self.N = normal_residuals.shape[1]
        self.bin_edges = quantile_bins(normal_residuals, self.Q)
        states = discretize(normal_residuals, self.bin_edges)

        if edges is None:
            edges = [(i, j) for i in range(self.N) for j in range(self.N) if i != j]
        self.edges = edges

        self.baseline_T = {}
        for (i, j) in edges:
            for l in self.lags:
                self.baseline_T[(i, j, l)] = conditional_transition(
                    states[:, i], states[:, j], l, self.Q
                )
        return self


class NodeScorer:
    """Existing signed marginal max, mean per window, fitted H0 normalization."""

    def __init__(self, normal_residual):
        self.mu = normal_residual.mean(axis=0)
        self.sd = np.maximum(normal_residual.std(axis=0), 1e-8)
        self.reference_z = (normal_residual - self.mu) / self.sd
        self.cache = {}

    def score(self, payload, nodes):
        key = tuple(nodes)
        if not nodes:
            return 0.0
        if key not in self.cache:
            values = self.reference_z[:, nodes].max(axis=1)
            self.cache[key] = (float(values.mean()), max(float(values.std()), 1e-8))
        mu, sd = self.cache[key]
        z = (payload.astype(float) - self.mu[nodes]) / self.sd[nodes]
        return float((z.max(axis=1).mean() - mu) / sd)


class RestrictedRelationScorer:
    def __init__(self, normal_residual, edges, W, hop, lags):
        self.lags = tuple(int(l) for l in lags)
        self.tok = RelationTokenizer(Q=6, lags=self.lags).fit(normal_residual, edges=edges)
        self.edges = sorted(edges)
        self.edge_cache = {}
        nodes = list(range(normal_residual.shape[1]))
        # H0 windows must sit on the SAME (W, hop) grid as the streamed statistic,
        # otherwise the null law belongs to a different observation protocol.
        step = int(hop) if hop else int(W)
        limit = (len(normal_residual) // W) * W
        starts = list(range(0, limit, step))
        raw = np.array([self._values(normal_residual[s:s + W], nodes, self.edges)
                        for s in starts]) if starts else np.zeros((0, len(self.edges)))
        if self.edges:
            mean, sd = raw.mean(axis=0), raw.std(axis=0)
            floor = max(0.1 * float(np.median(sd)), 0.05 * np.log(2), 1e-8)
            self.h0 = {e: (float(mean[i]), max(float(sd[i]), floor))
                       for i, e in enumerate(self.edges)}
        else:
            self.h0 = {}

    def _values(self, payload, nodes, edges):
        if not edges:
            return []
        states = discretize(payload, self.tok.bin_edges[nodes])
        idx = {n: i for i, n in enumerate(nodes)}
        if len(payload) <= max(self.tok.lags):
            return [0.0] * len(edges)
        values = []
        for i, j in edges:
            values.append(float(np.mean([
                js_divergence(conditional_transition(states[:, idx[i]], states[:, idx[j]],
                                                     lag, self.tok.Q),
                              self.tok.baseline_T[(i, j, lag)])
                for lag in self.tok.lags])))
        return values

    def score_full(self, payload, nodes):
        """Return maximum drift, observed edge count and standardized drift by edge.

        The per-edge values feed the detection-feedback loop, which needs the
        realised drift of the edges inside the current selection.
        """
        key = tuple(nodes)
        if key not in self.edge_cache:
            selected = set(nodes)
            self.edge_cache[key] = [e for e in self.edges if set(e) <= selected]
        edges = self.edge_cache[key]
        values = self._values(payload, nodes, edges)
        if not edges:
            return 0.0, 0, {}
        z = [(value - self.h0[e][0]) / self.h0[e][1] for value, e in zip(values, edges)]
        return float(max(z)), len(edges), {e: float(zi) for e, zi in zip(edges, z)}
