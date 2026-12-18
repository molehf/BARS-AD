"""Cell-wise normalization and empirical quantile alarms."""

from collections import defaultdict

import numpy as np


_CHANNELS = ("node_score", "relation_score", "reconstruction_score")


def _cell(row):
    return len(row["nodes"]), row["end"] - row["start"]


class ScoreCalibration:
    def __init__(self, rows, quantile, min_cell):
        grouped = defaultdict(list)
        for row in rows:
            grouped[_cell(row)].append([row[key] for key in _CHANNELS])
        self.stats = {}
        self.thresholds = {}
        by_length = defaultdict(dict)
        for (size, length), values in grouped.items():
            by_length[length][size] = np.asarray(values, dtype=float)

        for length, cells in by_length.items():
            supported = {size: values for size, values in cells.items()
                         if len(values) >= min_cell}
            pooled = np.concatenate(list(cells.values()))
            floor = 1e-3 * np.maximum(pooled.std(axis=0), 1e-12)
            for size, values in cells.items():
                center = values.mean(axis=0)
                if size in supported:
                    scale = np.maximum(values.std(axis=0), 1e-8)
                    fused = self._fuse(values, center, scale)
                    self.thresholds.setdefault(length, {})[size] = float(
                        np.quantile(fused, quantile, method="higher")
                    )
                elif supported:
                    nearest = min(supported, key=lambda d: (abs(d - size), d))
                    scale = np.maximum(supported[nearest].std(axis=0), floor)
                else:
                    scale = floor
                self.stats[(size, length)] = (center, scale)

    @staticmethod
    def _fuse(values, center, scale):
        return np.sum((values - center) / scale * (1.0 / len(_CHANNELS)), axis=-1)

    def apply(self, row):
        size, length = _cell(row)
        stats = self.stats.get((size, length))
        values = np.asarray([row[key] for key in _CHANNELS], dtype=float)
        score = float(self._fuse(values, *stats)) if stats is not None else 0.0

        candidates = self.thresholds.get(length)
        threshold = None
        if candidates:
            nearest = min(candidates, key=lambda d: (abs(d - size), d))
            threshold = candidates[nearest]
        row.update(fused_score=score, threshold=threshold,
                   alarm=None if threshold is None else score > threshold)
