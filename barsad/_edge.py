"""Causal edge prediction and residual evidence."""

import numpy as np
from scipy.signal import lfilter


class CausalEdge:
    """Fixed training scales, causal EWMA residual/evidence, explicit reset.

    Reset uses the fitted normal mean for the predictor and zero evidence.
    Transform never fits scales. Continuation is explicit with reset=False.
    """

    def __init__(self, alpha=0.3, ewma_evidence=0.3, warmup=50):
        self.alpha = alpha
        self.ewma_evidence = ewma_evidence
        self.warmup = warmup

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        if len(X) <= self.warmup or not np.isfinite(X).all():
            raise ValueError("Finite normal fitting samples beyond warmup required")
        self.initial = X.mean(axis=0)
        raw, _ = self._raw(X, self.initial)
        self.sigma = np.maximum(raw[self.warmup:].std(axis=0), 1e-6)
        self.reset()
        return self

    def reset(self):
        self.predictor_state = self.initial.copy()
        self.evidence_state = np.zeros_like(self.initial)
        self.samples_seen = 0

    def _raw(self, X, initial):
        alpha = self.alpha
        after, state = lfilter([alpha], [1.0, -(1.0 - alpha)], X, axis=0,
                              zi=((1.0 - alpha) * initial)[None, :])
        before = np.vstack([initial, after[:-1]])
        return X - before, state[0] / (1.0 - alpha)

    def transform(self, X, reset=True):
        X = np.asarray(X, dtype=float)
        if reset:
            self.reset()
        if len(X) == 0:
            return {"residual": X.copy(), "evidence": X.copy()}
        raw, self.predictor_state = self._raw(X, self.predictor_state)
        residual = raw / self.sigma
        alpha = self.ewma_evidence
        evidence, state = lfilter([alpha], [1.0, -(1.0 - alpha)],
                                 np.abs(residual), axis=0,
                                 zi=((1.0 - alpha) * self.evidence_state)[None, :])
        self.evidence_state = state[0] / (1.0 - alpha)
        self.samples_seen += len(X)
        return {"residual": residual, "evidence": evidence}
