"""Single-visit gauge/readout solvers for NDIF-P2-02 (zero local base-model weights).

Fits and applies strictly single-visit operators mapping an intermediate state x_v in R^d
to Inkling-2-Mini's native Coda/lm_head coordinate space R^d, cleanly separating four
competing mechanistic hypotheses:

  1. Identity-anchored Orthogonal Procrustes Q_v in O(d):
       min_{Q^T Q = I} ||X Q - Y||_F^2 + lambda ||Q - I||_F^2
     Tests the strict orthogonal rotational-gauge hypothesis (all singular values = 1).

  2. Identity-anchored Ridge Linear Transport W_v in R^{d x d}:
       min_W ||X W - Y||_F^2 + lambda ||W - I||_F^2
     Solved exactly via Woodbury identity. Tests general linear GL(d) / affine alignment
     versus strict orthogonal rotation O(d).

  3. Unsupervised General-Text Tuned Lens:
     Uses solver (1) or (2) trained ONLY on benign general text pairs (x_v -> h_47),
     with zero arithmetic or state-tracking supervision.

  4. Nonlinear Residual MLP (rank-64 bottleneck):
       f(x) = x + W_2 GELU(W_1 x + b_1) + b_2
     Tests whether nonlinear single-visit decoding captures intermediate structure missed
     by both O(d) and GL(d) linear maps.
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


def unweighted_rms_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)


def fit_orthogonal_procrustes(
    X: torch.Tensor,
    Y: torch.Tensor,
    *,
    lam: float = 10.0,
) -> torch.Tensor:
    """Exact global minimizer over O(d) of ||X Q - Y||_F^2 + lam * ||Q - I||_F^2.

    Uses exact thin-QR subspace reduction on span(X, Y) (rank <= 2N) so solving in D=2304
    reduces to an exact <= 2N x 2N SVD while remaining bit-equivalent to full D x D SVD.
    X, Y: [N, D] float32 (RMS-normalized recommended).
    Returns Q of shape [D, D] with Q^T Q = I (acts as row-vector map x @ Q).
    """
    Xf = unweighted_rms_norm(X.float())
    Yf = unweighted_rms_norm(Y.float())
    n, d = Xf.shape
    eye_d = torch.eye(d, dtype=torch.float32, device=Xf.device)
    if 2 * n < d:
        basis = torch.cat([Xf.T, Yf.T], dim=1)  # [D, 2N]
        B, _ = torch.linalg.qr(basis, mode="reduced")  # [D, r]
        r = B.shape[1]
        eye_r = torch.eye(r, dtype=torch.float32, device=Xf.device)
        M_sub = ((Xf @ B).T @ (Yf @ B)) + float(lam) * eye_r
        U, _, Vh = torch.linalg.svd(M_sub, full_matrices=True)
        Q_sub = U @ Vh
        return eye_d + B @ (Q_sub - eye_r) @ B.T
    M = (Xf.T @ Yf) + float(lam) * eye_d
    U, _, Vh = torch.linalg.svd(M, full_matrices=True)
    return U @ Vh


def apply_rbf_kernel_ridge(
    X_train: torch.Tensor,
    Y_train: torch.Tensor,
    X_eval: torch.Tensor,
    *,
    lam: float = 1.0,
    gamma: float | None = None,
) -> torch.Tensor:
    """Closed-form nonlinear RBF Kernel Ridge readout anchored to identity on the RMS-sphere.

    f(x) = x + sum_i k(x, x_i) alpha_i, where (K + lam I) alpha = Y - X.
    Directly tests whether nonlinear single-visit decoding improves paired correctness over
    O(d) orthogonal rotation and GL(d) linear transport with zero autograd or optimizer noise.
    """
    Xtr = unweighted_rms_norm(X_train.float())
    Ytr = unweighted_rms_norm(Y_train.float())
    Xev = unweighted_rms_norm(X_eval.float())
    n = Xtr.shape[0]
    d2_tr = torch.cdist(Xtr, Xtr, p=2.0).pow(2)
    if gamma is None:
        med = d2_tr[d2_tr > 1e-6].median().item() if (d2_tr > 1e-6).any() else float(Xtr.shape[1])
        gamma = 1.0 / max(1e-6, med)
    K_tr = torch.exp(-gamma * d2_tr)
    alpha = torch.linalg.solve(
        K_tr + float(lam) * torch.eye(n, dtype=torch.float32, device=Xtr.device),
        Ytr - Xtr,
    )
    d2_ev = torch.cdist(Xev, Xtr, p=2.0).pow(2)
    K_ev = torch.exp(-gamma * d2_ev)
    return Xev + K_ev @ alpha


def fit_identity_anchored_ridge(
    X: torch.Tensor,
    Y: torch.Tensor,
    *,
    lam: float = 25.0,
    center_bias: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact Woodbury solution to min_{W,b} ||X W + b - Y||_F^2 + lam * ||W - I||_F^2.

    Returns (W [D, D], b [D]) for row-vector map x @ W + b.
    """
    Xf = unweighted_rms_norm(X.float())
    Yf = unweighted_rms_norm(Y.float())
    n, d = Xf.shape
    if center_bias:
        xm = Xf.mean(dim=0, keepdim=True)
        ym = Yf.mean(dim=0, keepdim=True)
        Xc = Xf - xm
        Yc = Yf - ym
    else:
        xm = torch.zeros(1, d, dtype=torch.float32, device=Xf.device)
        ym = torch.zeros(1, d, dtype=torch.float32, device=Xf.device)
        Xc, Yc = Xf, Yf

    # Solve (Xc^T Xc + lam I) Delta = Xc^T (Yc - Xc) via Woodbury (n x n system)
    gram = (Xc @ Xc.T) + float(lam) * torch.eye(n, dtype=torch.float32, device=Xf.device)
    rhs = Yc - Xc
    alpha = torch.linalg.solve(gram, rhs)  # [N, D]
    delta_W = Xc.T @ alpha                 # [D, D]
    W = torch.eye(d, dtype=torch.float32, device=Xf.device) + delta_W
    b = (ym - xm @ W).squeeze(0) if center_bias else torch.zeros(d, dtype=torch.float32, device=Xf.device)
    return W, b


class ResidualMLPLens(nn.Module):
    """Compact deterministic residual MLP: f(x) = x + W2 GELU(W1 RMS(x) + b1) + b2."""

    def __init__(self, d_model: int = 2304, hidden_dim: int = 64):
        super().__init__()
        self.fc1 = nn.Linear(d_model, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, d_model)
        # Near-zero init on output head so training starts cleanly at identity
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xn = unweighted_rms_norm(x.float())
        return xn + self.fc2(F.gelu(self.fc1(xn)))


def fit_residual_mlp(
    X: torch.Tensor,
    Y: torch.Tensor,
    *,
    hidden_dim: int = 64,
    steps: int = 250,
    lr: float = 3e-3,
    weight_decay: float = 1e-2,
    seed: int = 20261224,
) -> ResidualMLPLens:
    """Fit a deterministic residual MLP aligning X -> Y on the RMS-sphere (cosine + MSE)."""
    torch.manual_seed(seed)
    Xf = unweighted_rms_norm(X.float())
    Yf = unweighted_rms_norm(Y.float())
    model = ResidualMLPLens(d_model=Xf.shape[1], hidden_dim=hidden_dim)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    model.train()
    for _ in range(steps):
        opt.zero_grad()
        pred = unweighted_rms_norm(model(Xf))
        # Cosine alignment loss on RMS-sphere
        loss = (1.0 - F.cosine_similarity(pred, Yf, dim=-1)).mean() + 0.1 * F.mse_loss(pred, Yf)
        loss.backward()
        opt.step()
    model.eval()
    return model


def fit_block_weighted_ridge(
    blocks_list: Sequence[torch.Tensor],
    Y: torch.Tensor,
    *,
    lam: float = 25.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fit a linear transport directly on concatenated single-visit block features [N, K*D] -> [N, D].

    Uses all available blocks at a fixed visit v (e.g. [b_0, b_1, b_2, h] -> 4*D),
    testing whether separating blocks linearly outperforms averaging them before linear transport.
    """
    feats = torch.stack([
        torch.cat([unweighted_rms_norm(b.float()) for b in blk], dim=-1)
        for blk in blocks_list
    ], dim=0)  # [N, K*D]
    Yf = unweighted_rms_norm(Y.float())
    n, fdim = feats.shape
    xm = feats.mean(dim=0, keepdim=True)
    ym = Yf.mean(dim=0, keepdim=True)
    Xc = feats - xm
    Yc = Yf - ym
    gram = (Xc @ Xc.T) + float(lam) * torch.eye(n, dtype=torch.float32, device=feats.device)
    alpha = torch.linalg.solve(gram, Yc)
    W = Xc.T @ alpha  # [K*D, D]
    b = (ym - xm @ W).squeeze(0)
    return W, b
