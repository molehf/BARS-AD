"""Array-based interface for budgeted sensing, scoring and optional calibration."""

from numbers import Integral

import numpy as np

from ._calibration import ScoreCalibration
from ._edge import CausalEdge
from ._reconstruction import RelationalDeepDetector
from ._scoring import NodeScorer, RestrictedRelationScorer
from ._selection import FeedbackSelector, correlation_edges, generate_motifs


_RELATION_LAGS = (1, 2, 4)


def _integer(name, value, minimum):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer of at least {minimum}")
    return int(value)


def _matrix(values):
    data = np.asarray(values, dtype=float)
    if data.ndim != 2 or min(data.shape) == 0 or not np.isfinite(data).all():
        raise ValueError("Expected a nonempty, finite (samples, variables) array")
    return data


class BarsAD:
    """Fit on normal observations and score windows under a unique-variable budget."""

    def __init__(self, *, window_length, hop, budget, graph_threshold=0.3, warmup=50,
                 reconstruction_epochs=12, reconstruction_seed=0, training_budget=None,
                 reference_limit=None):
        self.window_length = _integer("window_length", window_length, max(_RELATION_LAGS) + 1)
        self.hop = _integer("hop", hop, 1)
        if self.hop > self.window_length:
            raise ValueError("hop must not exceed window_length")
        self.budget = _integer("budget", budget, 1)
        self.training_budget = self.budget if training_budget is None else _integer(
            "training_budget", training_budget, self.budget
        )
        self.graph_threshold = float(graph_threshold)
        if not 0.0 <= self.graph_threshold <= 1.0:
            raise ValueError("graph_threshold must be between 0 and 1")
        self.warmup = _integer("warmup", warmup, 0)
        self.reconstruction_epochs = _integer("reconstruction_epochs", reconstruction_epochs, 1)
        self.reconstruction_seed = _integer("reconstruction_seed", reconstruction_seed, 0)
        self.reference_limit = None if reference_limit is None else _integer(
            "reference_limit", reference_limit, self.warmup + self.window_length
        )
        self._edge = None
        self._calibration = None

    def fit(self, normal):
        """Fit references on a normal (samples, variables) array."""
        normal = _matrix(normal)
        if len(normal) < self.warmup + self.window_length:
            raise ValueError("Normal fitting data must contain a full window after warmup")
        columns = normal.shape[1]
        if self.training_budget > columns:
            raise ValueError("training_budget and budget must fit within the input columns")
        if np.any(normal.max(axis=0) == normal.min(axis=0)):
            raise ValueError("Remove constant columns using the normal fitting segment")
        edge = CausalEdge(warmup=self.warmup).fit(normal)
        normal_output = edge.transform(normal[:self.reference_limit])
        reference = normal_output["residual"][self.warmup:]
        edges = correlation_edges(normal, self.graph_threshold)
        by_kind = generate_motifs(edges, columns)
        motifs = sorted({motif for group in by_kind.values() for motif in group})
        node = NodeScorer(reference)
        relation = RestrictedRelationScorer(
            reference, edges, self.window_length, self.hop, _RELATION_LAGS
        )
        reconstruction = RelationalDeepDetector(
            epochs=self.reconstruction_epochs, seed=self.reconstruction_seed
        ).fit(reference, edges, self.window_length, self.training_budget)

        self._columns = columns
        self._normal_evidence = normal_output["evidence"][self.warmup:].mean(axis=0)
        self._motifs = motifs
        self._node = node
        self._relation = relation
        self._reconstruction = reconstruction
        self._edge = edge
        self._calibration = None
        return self

    def calibrate(self, normal, *, quantile, min_cell):
        """Fit score normalization and alarm thresholds on a separate normal segment."""
        if not 0.0 < quantile < 1.0:
            raise ValueError("quantile must be between 0 and 1")
        min_cell = _integer("min_cell", min_cell, 1)
        self._calibration = ScoreCalibration(self._score(normal), quantile, min_cell)
        return self

    def score_windows(self, observations):
        """Score one independent segment and return records in decision order."""
        rows = self._score(observations)
        if self._calibration is not None:
            for row in rows:
                self._calibration.apply(row)
        return rows

    def _score(self, observations):
        if self._edge is None:
            raise RuntimeError("Call fit() before scoring or calibration")
        observations = _matrix(observations)
        if observations.shape[1] != self._columns:
            raise ValueError("Use the fitted variable columns in their original order")

        output = self._edge.transform(observations, reset=True)
        residual = output["residual"].astype(np.float32)
        evidence = output["evidence"]
        selector = FeedbackSelector(self._motifs, self.budget, self._normal_evidence)
        rows = []
        for start in self._window_starts(len(observations)):
            end = min(start + self.window_length, len(observations))
            summary = evidence[start:end].mean(axis=0).astype(np.float32).astype(float)
            nodes = selector.select(summary)
            payload = residual[start:end, nodes]
            score = self._node.score(payload, nodes)
            relation, observed_edges, drift = self._relation.score_full(payload, nodes)
            reconstruction, _ = self._reconstruction.score(payload, nodes)
            selector.observe_drift(drift)
            rows.append(dict(
                start=start, end=end, nodes=nodes, observed_edges=observed_edges,
                node_score=score, relation_score=relation, reconstruction_score=reconstruction,
                application_bytes=65 + 4 * self._columns + (2 + 4 * (end - start)) * len(nodes),
            ))
        return rows

    def _window_starts(self, length):
        width = self.window_length
        if self.hop == width:
            return range(0, length, width)
        final_start = max(0, length - width)
        starts = list(range(0, final_start + 1, self.hop))
        if starts[-1] != final_start:
            starts.append(final_start)
        return starts
