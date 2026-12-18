"""Temporal graph autoencoder and selected-payload reconstruction score."""

import numpy as np


def _torch():
    try:
        import torch
    except Exception as exc:  # pragma: no cover - exercised only without torch
        raise RuntimeError(
            "The relational deep detector requires torch in this interpreter") from exc
    return torch


def _build_module(hidden, latent, kernel):
    torch = _torch()
    nn = torch.nn
    pad = kernel // 2

    class TemporalGraphAE(nn.Module):
        def __init__(self):
            super().__init__()
            self.latent = latent
            self.encoder = nn.Sequential(
                nn.Conv1d(1, hidden, kernel, padding=pad), nn.ReLU(),
                nn.Conv1d(hidden, latent, kernel, padding=pad), nn.ReLU())
            self.decoder = nn.Sequential(
                nn.Conv1d(latent, hidden, kernel, padding=pad), nn.ReLU(),
                nn.Conv1d(hidden, 1, kernel, padding=pad))

        def forward(self, x, adj):
            """x: (B, d, 1, L); adj: (B, d, d) row-stochastic graph operator."""
            B, d, _, L = x.shape
            z = self.encoder(x.reshape(B * d, 1, L)).reshape(B, d, self.latent, L)
            z = z + torch.einsum("bij,bjkl->bikl", adj, z)   # GNN step 1
            z = z + torch.einsum("bij,bjkl->bikl", adj, z)   # GNN step 2
            out = self.decoder(z.reshape(B * d, self.latent, L))
            return out.reshape(B, d, 1, L)

    return TemporalGraphAE()


def _adjacency(nodes, edges):
    """Row-stochastic (I + A) over the selected nodes; identity if no edge."""
    d = len(nodes)
    index = {int(n): i for i, n in enumerate(nodes)}
    op = np.eye(d, dtype=np.float32)
    for i, j in edges:
        a, b = index.get(int(i)), index.get(int(j))
        if a is None or b is None or a == b:
            continue
        op[a, b] = 1.0
        op[b, a] = 1.0
    op /= op.sum(axis=1, keepdims=True)
    return op


class RelationalDeepDetector:
    def __init__(self, hidden=16, latent=6, kernel=5, epochs=12, lr=3e-3,
                 batch=32, seed=0, max_train_windows=800):
        self.hidden = int(hidden)
        self.latent = int(latent)
        self.kernel = int(kernel)
        self.epochs = int(epochs)
        self.lr = float(lr)
        self.batch = int(batch)
        self.seed = int(seed)
        self.max_train_windows = int(max_train_windows)
        self.model = None
        self.edges = []
        self.W = None
        self.N = None

    def fit(self, normal_residual, edges, W, budget_max):
        """Fit on NORMAL reference residuals; never sees a test window."""
        torch = _torch()
        ref = np.ascontiguousarray(normal_residual, dtype=np.float32)
        T, N = ref.shape
        self.W = int(W)
        self.N = int(N)
        self.edges = [(int(i), int(j)) for i, j in sorted(edges)]
        torch.manual_seed(self.seed)
        gen = np.random.default_rng(self.seed)
        self.model = _build_module(self.hidden, self.latent, self.kernel)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)

        span = T - self.W
        if span <= 0:
            starts = [0]
        else:
            stride = max(1, span // self.max_train_windows)
            starts = list(range(0, span + 1, stride))
        sizes = sorted(set(int(s) for s in (2, 3, 5, budget_max)
                           if 2 <= s <= min(budget_max, N)))
        if not sizes:
            sizes = [min(max(budget_max, 1), N)]

        self.model.train()
        for _ in range(self.epochs):
            for lo in range(0, len(starts), self.batch):
                block = starts[lo:lo + self.batch]
                d = int(gen.choice(sizes))          # one subset size per batch
                xs, adjs = [], []
                for a in block:
                    nodes = gen.choice(N, d, replace=False)
                    window = ref[a:a + self.W][:, nodes]        # (L, d)
                    xs.append(window.T)                          # (d, L)
                    adjs.append(_adjacency(nodes.tolist(), self.edges))
                x = torch.from_numpy(np.ascontiguousarray(np.stack(xs)))[:, :, None, :]
                adj = torch.from_numpy(np.stack(adjs))
                recon = self.model(x, adj)
                optimizer.zero_grad()
                torch.mean((recon - x) ** 2).backward()
                optimizer.step()
        self.model.eval()
        return self

    def score(self, payload, nodes):
        """Mean squared reconstruction error of one uploaded window.

        ``payload`` is the received payload matrix (L, d) of the selected
        variables; ``nodes`` the matching variable ids.  Only edges inside the
        selection are used, so the cloud never sees an unselected relation.
        """
        torch = _torch()
        if self.model is None:
            raise RuntimeError("fit() must run before score()")
        nodes = [int(n) for n in nodes]
        if not nodes or len(payload) < 1:
            return 0.0, 0
        selected = set(nodes)
        local_edges = [(i, j) for i, j in self.edges if i in selected and j in selected]
        x = np.asarray(payload, dtype=np.float32).T[None, :, None, :]      # (1,d,1,L)
        adj = _adjacency(nodes, local_edges)[None, :, :]
        with torch.no_grad():
            recon = self.model(torch.from_numpy(np.ascontiguousarray(x)),
                               torch.from_numpy(np.ascontiguousarray(adj))).numpy()
        return float(np.mean((x - recon) ** 2)), len(local_edges)
