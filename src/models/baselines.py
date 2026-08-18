"""Baseline models for conformal prediction on traffic graphs.

Models
------
DiagGRU     – GRU with no graph convolution and diagonal covariance.
GCNRank0    – GCN encoder + GRU + diagonal covariance (rank-0 approximation).
KalmanFCP   – Graph-LGSSM with steady-state Kalman gain via Riccati iteration.
StaticCGIF  – Training-block sample mean / covariance (time-invariant baseline).
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.linalg import eigh


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _diag_gaussian_nll(
    y: torch.Tensor,    # (N,)
    mu: torch.Tensor,   # (N,)
    d: torch.Tensor,    # (N,)  positive diagonal variances
) -> torch.Tensor:
    """Diagonal Gaussian NLL: ½ ‖(y−μ)/√d‖² + ½ Σ log d_i."""
    return 0.5 * (((y - mu) ** 2) / d).sum() + 0.5 * d.log().sum()


def _init_linear_glorot(linear: nn.Linear) -> None:
    nn.init.xavier_uniform_(linear.weight)
    nn.init.zeros_(linear.bias)


def _init_gru_cell(gru: nn.GRUCell, h: int) -> None:
    """Glorot input weights, orthogonal recurrent weights, z-gate bias = 1."""
    nn.init.xavier_uniform_(gru.weight_ih)
    nn.init.orthogonal_(gru.weight_hh)
    nn.init.zeros_(gru.bias_ih)
    nn.init.zeros_(gru.bias_hh)
    with torch.no_grad():
        gru.bias_ih[h: 2 * h].fill_(1.0)


def _train_rnn_model(
    model: nn.Module,
    loss_fn,                  # callable(model, Y_chunk, A) -> scalar tensor
    Y_train: np.ndarray,
    A_tilde: np.ndarray | None,
    n_epochs: int,
    lr: float,
    batch_size: int,
    bptt: int,
    grad_clip: float,
    device: str,
    seed: int,
    verbose: bool,
    label: str,
) -> nn.Module:
    """Generic BPTT training loop shared by all sequential baselines."""
    torch.manual_seed(seed)
    model = model.to(device)
    model.train()

    Y = torch.tensor(Y_train, dtype=torch.float32, device=device)
    A = (
        torch.tensor(A_tilde, dtype=torch.float32, device=device)
        if A_tilde is not None
        else None
    )
    T = Y.shape[0]
    max_start = max(T - bptt, 1)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for epoch in range(n_epochs):
        starts = torch.randint(0, max_start, (batch_size,))
        optimizer.zero_grad()
        epoch_loss = torch.zeros(1, device=device)

        for s in starts:
            s = int(s)
            Y_chunk = Y[s: s + bptt]
            chunk_loss = loss_fn(model, Y_chunk, A) / batch_size
            epoch_loss = epoch_loss + chunk_loss

        epoch_loss.backward()
        nn.utils.clip_grad_norm_(
            model.parameters(), max_norm=grad_clip, norm_type=float("inf")
        )
        optimizer.step()

        if verbose:
            print(f"[{label}] epoch {epoch + 1:>4d}/{n_epochs}  loss={epoch_loss.item():.4f}")

    model.eval()
    return model


# ---------------------------------------------------------------------------
# DiagGRU
# ---------------------------------------------------------------------------

class DiagGRU(nn.Module):
    """GRU with no graph mixing and diagonal predictive covariance.

    Architecture (one time step)
    ----------------------------
    1. Linear projection: z_t = GELU(W_in x_t + b_in),   x_t ∈ ℝ^N,  z_t ∈ ℝ^h
    2. GRU: h_t = GRU(z_t, h_{t-1})
    3. Mean head: μ_t = W_μ h_t + b_μ     ∈ ℝ^N
    4. Diag head: d_t = softplus(W_d h_t + b_d) + ε_d  ∈ ℝ^N

    Parameters
    ----------
    N : int  Number of sensors.
    h : int  Hidden / latent dimension.
    eps_d : float  Minimum diagonal variance floor.
    """

    def __init__(self, N: int, h: int = 32, eps_d: float = 1e-4):
        super().__init__()
        self.N = N
        self.h = h
        self.eps_d = eps_d

        self.W_in = nn.Linear(N, h)
        self.gru = nn.GRUCell(input_size=h, hidden_size=h)
        self.W_mu = nn.Linear(h, N)
        self.W_d = nn.Linear(h, N)

        self._init_weights()

    def _init_weights(self) -> None:
        _init_linear_glorot(self.W_in)
        _init_linear_glorot(self.W_mu)
        _init_linear_glorot(self.W_d)
        _init_gru_cell(self.gru, self.h)

    def init_hidden(self, batch_size: int = 1) -> torch.Tensor:
        """Zero initial hidden state, shape (batch_size, h)."""
        return torch.zeros(batch_size, self.h)

    def forward_step(
        self,
        x_t: torch.Tensor,     # (N,)
        h_prev: torch.Tensor,  # (1, h)
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """One-step forward. Returns (mu_t, d_t, h_t)."""
        z_t = F.gelu(self.W_in(x_t))               # (h,)
        h_t = self.gru(z_t.unsqueeze(0), h_prev)   # (1, h)
        h_flat = h_t.squeeze(0)                     # (h,)
        mu_t = self.W_mu(h_flat)                    # (N,)
        d_t = F.softplus(self.W_d(h_flat)) + self.eps_d  # (N,)
        return mu_t, d_t, h_t

    def run_sequence(
        self,
        Y: torch.Tensor,              # (T, N)
        h_init: torch.Tensor = None,  # (1, h)
        teacher_forcing: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run over a sequence; returns (mus, ds, h_final).

        Parameters
        ----------
        Y : torch.Tensor, shape (T, N)
        h_init : optional initial hidden state
        teacher_forcing : if True feed Y[t-1] at step t; else feed mu[t-1]

        Returns
        -------
        mus : (T, N), ds : (T, N), h_final : (1, h)
        """
        T, N = Y.shape
        device = Y.device
        h_t = self.init_hidden(1).to(device) if h_init is None else h_init
        zeros = torch.zeros(N, device=device, dtype=Y.dtype)

        mus_list, ds_list = [], []
        for t in range(T):
            x_t = zeros if t == 0 else (Y[t - 1] if teacher_forcing else mus_list[-1].detach())
            mu_t, d_t, h_t = self.forward_step(x_t, h_t)
            mus_list.append(mu_t)
            ds_list.append(d_t)

        return torch.stack(mus_list), torch.stack(ds_list), h_t


# ---------------------------------------------------------------------------
# GCNRank0
# ---------------------------------------------------------------------------

class GCNRank0(nn.Module):
    """GCN encoder with diagonal-only (rank-0) predictive covariance.

    Architecture (one time step)
    ----------------------------
    1. GCN: Z_t = GELU(Ã x_t W_gcn + b_gcn),  Z_t ∈ ℝ^{N×h}
    2. Mean pool: z̄_t = Z_t.mean(0)           ∈ ℝ^h
    3. GRU: h_t = GRU(z̄_t, h_{t-1})
    4. μ_t = W_μ h_t + b_μ                    ∈ ℝ^N
    5. d_t = softplus(W_d h_t + b_d) + ε_d   ∈ ℝ^N

    Parameters
    ----------
    N : int  Number of graph nodes.
    h : int  Hidden dimension.
    eps_d : float  Diagonal variance floor.
    """

    def __init__(self, N: int, h: int = 32, eps_d: float = 1e-4):
        super().__init__()
        self.N = N
        self.h = h
        self.eps_d = eps_d

        self.W_gcn = nn.Parameter(torch.empty(1, h))
        self.b_gcn = nn.Parameter(torch.zeros(h))
        self.gru = nn.GRUCell(input_size=h, hidden_size=h)
        self.W_mu = nn.Linear(h, N)
        self.W_d = nn.Linear(h, N)

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.xavier_uniform_(self.W_gcn)
        _init_linear_glorot(self.W_mu)
        _init_linear_glorot(self.W_d)
        _init_gru_cell(self.gru, self.h)

    def init_hidden(self, batch_size: int = 1) -> torch.Tensor:
        return torch.zeros(batch_size, self.h)

    def forward_step(
        self,
        x_t: torch.Tensor,      # (N,)
        h_prev: torch.Tensor,   # (1, h)
        A_tilde: torch.Tensor,  # (N, N)
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """One-step forward. Returns (mu_t, d_t, h_t)."""
        ax = A_tilde @ x_t.unsqueeze(1)              # (N, 1)
        Z_t = F.gelu(ax @ self.W_gcn + self.b_gcn)  # (N, h)
        zbar = Z_t.mean(dim=0, keepdim=True)         # (1, h)
        h_t = self.gru(zbar, h_prev)                 # (1, h)
        h_flat = h_t.squeeze(0)
        mu_t = self.W_mu(h_flat)                     # (N,)
        d_t = F.softplus(self.W_d(h_flat)) + self.eps_d  # (N,)
        return mu_t, d_t, h_t

    def run_sequence(
        self,
        Y: torch.Tensor,              # (T, N)
        A_tilde: torch.Tensor,        # (N, N)
        h_init: torch.Tensor = None,
        teacher_forcing: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run over a sequence; returns (mus, ds, h_final)."""
        T, N = Y.shape
        device = Y.device
        h_t = self.init_hidden(1).to(device) if h_init is None else h_init
        zeros = torch.zeros(N, device=device, dtype=Y.dtype)

        mus_list, ds_list = [], []
        for t in range(T):
            x_t = zeros if t == 0 else (Y[t - 1] if teacher_forcing else mus_list[-1].detach())
            mu_t, d_t, h_t = self.forward_step(x_t, h_t, A_tilde)
            mus_list.append(mu_t)
            ds_list.append(d_t)

        return torch.stack(mus_list), torch.stack(ds_list), h_t


# ---------------------------------------------------------------------------
# KalmanFCP
# ---------------------------------------------------------------------------

class KalmanFCP:
    """Graph linear Gaussian state-space model with steady-state Kalman gain.

    State-space model
    -----------------
    X_t = F X_{t-1} + ε_Q,   ε_Q ~ N(0, σ_Q² I_N)
    Y_t = X_t       + ε_R,   ε_R ~ N(0, σ_R² I_N)   (C = I_N)

    Transition matrix::

        F = ρ_scale · Ã / λ_max(Ã)

    The steady-state prediction error covariance P_∞ and Kalman gain K_∞
    are obtained by iterating the discrete Riccati equation until convergence.

    Parameters
    ----------
    N : int
        State / observation dimension.
    A_tilde : np.ndarray, shape (N, N)
        Symmetrically normalised adjacency.
    rho_scale : float
        Spectral radius of F.
    sigma_Q : float
        Process noise standard deviation.
    sigma_R : float
        Observation noise standard deviation.
    """

    def __init__(
        self,
        N: int,
        A_tilde: np.ndarray,
        rho_scale: float = 0.8,
        sigma_Q: float = 1.0,
        sigma_R: float = 1.0,
    ):
        self.N = N
        self.rho_scale = rho_scale
        self.sigma_Q = sigma_Q
        self.sigma_R = sigma_R

        eigvals = eigh(A_tilde, eigvals_only=True)
        lambda_max = float(eigvals.max())
        if lambda_max < 1e-8:
            lambda_max = 1.0

        self.F = rho_scale * A_tilde / lambda_max   # (N, N)
        self.Q = (sigma_Q ** 2) * np.eye(N)         # process noise cov
        self.R = (sigma_R ** 2) * np.eye(N)         # obs noise cov

        # Set by compute_steady_state
        self.P_pred_ss: np.ndarray | None = None
        self.P_update_ss: np.ndarray | None = None
        self.K_ss: np.ndarray | None = None

    def compute_steady_state(
        self, max_iter: int = 10_000, tol: float = 1e-9
    ) -> None:
        """Run Riccati iteration until the update covariance converges.

        Starting from P_{update} = Q, iterates

        .. code-block:: text

            P_pred   = F P_update F^T + Q
            K        = P_pred (P_pred + R)^{-1}          (C = I)
            P_update = (I − K) P_pred

        until max(|P_update_new − P_update|) < tol or ``max_iter`` is reached.
        Stores the steady-state quantities ``P_pred_ss``, ``P_update_ss``,
        and ``K_ss`` as instance attributes.
        """
        N = self.N
        P_update = self.Q.copy()
        I_N = np.eye(N)

        for _ in range(max_iter):
            P_pred = self.F @ P_update @ self.F.T + self.Q
            S = P_pred + self.R                     # (N, N), C = I
            K = np.linalg.solve(S.T, P_pred.T).T   # P_pred @ S^{-1}
            P_update_new = (I_N - K) @ P_pred

            if np.max(np.abs(P_update_new - P_update)) < tol:
                P_update = P_update_new
                break
            P_update = P_update_new

        self.P_pred_ss = P_pred
        self.P_update_ss = P_update
        self.K_ss = K

    def run_inference(
        self, Y: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """One-step-ahead Kalman filter predictions using steady-state gain.

        At each time step t the one-step-ahead predictive distribution is

        .. code-block:: text

            Y_t | Y_{1:t-1} ~ N(F m_{t-1|t-1},  P_∞_pred)

        Parameters
        ----------
        Y : np.ndarray, shape (T, N)
            Observation sequence.

        Returns
        -------
        mus    : np.ndarray, shape (T, N)   — predictive means
        Sigmas : np.ndarray, shape (T, N, N) — predictive covariances (constant)
        m_final : np.ndarray, shape (N,)    — last filter state m_{T|T}
        """
        if self.K_ss is None:
            self.compute_steady_state()

        T, N = Y.shape
        m = np.zeros(N)                              # m_{0|0}

        mus = np.empty((T, N))
        Sigmas = np.empty((T, N, N))

        for t in range(T):
            m_hat = self.F @ m                       # one-step prediction
            mus[t] = m_hat
            Sigmas[t] = self.P_pred_ss

            # Update with observed Y_t
            innovation = Y[t] - m_hat
            m = m_hat + self.K_ss @ innovation       # m_{t|t}

        return mus, Sigmas, m


# ---------------------------------------------------------------------------
# StaticCGIF
# ---------------------------------------------------------------------------

class StaticCGIF:
    """Static covariance baseline: training-block mean and sample covariance.

    No temporal model is learned.  For all time steps the predicted
    distribution is N(μ_train, Σ_train) where μ_train and Σ_train are the
    sample mean and covariance estimated from the training block.

    Attributes
    ----------
    mean_ : np.ndarray, shape (N,) or None before fitting.
    cov_  : np.ndarray, shape (N, N) or None before fitting.
    """

    def __init__(self):
        self.mean_: np.ndarray | None = None
        self.cov_: np.ndarray | None = None

    def fit(self, Y_train: np.ndarray) -> None:
        """Estimate mean and covariance from the training block.

        Parameters
        ----------
        Y_train : np.ndarray, shape (T_train, N)
            Training observations (should be NaN-free and normalised).
        """
        self.mean_ = Y_train.mean(axis=0)
        self.cov_ = np.cov(Y_train.T, bias=False)
        if self.cov_.ndim == 0:            # N=1 edge case
            self.cov_ = self.cov_.reshape(1, 1)

    def predict(
        self, Y: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return constant (mean, cov) predictions for every time step.

        Parameters
        ----------
        Y : np.ndarray, shape (T, N)
            Sequence to predict for (values not used; only shape matters).

        Returns
        -------
        means : np.ndarray, shape (T, N)
        covs  : np.ndarray, shape (T, N, N)
        """
        if self.mean_ is None or self.cov_ is None:
            raise RuntimeError("Call fit() before predict().")
        T = Y.shape[0]
        means = np.tile(self.mean_, (T, 1))
        covs = np.tile(self.cov_, (T, 1, 1))
        return means, covs


# ---------------------------------------------------------------------------
# Training functions
# ---------------------------------------------------------------------------

def train_diag_gru(
    model: DiagGRU,
    Y_train: np.ndarray,
    n_epochs: int = 60,
    lr: float = 1e-3,
    batch_size: int = 64,
    bptt: int = 24,
    grad_clip: float = 5.0,
    device: str = "cpu",
    seed: int = 42,
    verbose: bool = False,
) -> DiagGRU:
    """Train DiagGRU with truncated BPTT and diagonal Gaussian NLL.

    Parameters
    ----------
    model : DiagGRU
    Y_train : np.ndarray, shape (T_train, N)
        Normalised training observations.
    n_epochs, lr, batch_size, bptt, grad_clip, device, seed :
        Same semantics as :func:`train_gnf <src.models.gnf.train_gnf>`.
    verbose : bool  Print per-epoch loss if True.

    Returns
    -------
    DiagGRU  Trained model in eval mode.
    """
    def loss_fn(m: DiagGRU, Y_chunk: torch.Tensor, _A) -> torch.Tensor:
        h0 = m.init_hidden(1).to(Y_chunk.device)
        mus, ds, _ = m.run_sequence(Y_chunk, h_init=h0, teacher_forcing=True)
        T_c = Y_chunk.shape[0]
        return torch.stack([
            _diag_gaussian_nll(Y_chunk[t], mus[t], ds[t]) for t in range(T_c)
        ]).mean()

    return _train_rnn_model(
        model, loss_fn, Y_train, None,
        n_epochs, lr, batch_size, bptt, grad_clip, device, seed, verbose,
        label="DiagGRU",
    )


def train_gcn_rank0(
    model: GCNRank0,
    Y_train: np.ndarray,
    A_tilde: np.ndarray,
    n_epochs: int = 60,
    lr: float = 1e-3,
    batch_size: int = 64,
    bptt: int = 24,
    grad_clip: float = 5.0,
    device: str = "cpu",
    seed: int = 42,
    verbose: bool = False,
) -> GCNRank0:
    """Train GCNRank0 with truncated BPTT and diagonal Gaussian NLL.

    Parameters
    ----------
    model : GCNRank0
    Y_train : np.ndarray, shape (T_train, N)
    A_tilde : np.ndarray, shape (N, N)
        Symmetrically normalised adjacency.
    n_epochs, lr, batch_size, bptt, grad_clip, device, seed :
        Same semantics as :func:`train_gnf <src.models.gnf.train_gnf>`.
    verbose : bool

    Returns
    -------
    GCNRank0  Trained model in eval mode.
    """
    def loss_fn(m: GCNRank0, Y_chunk: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
        h0 = m.init_hidden(1).to(Y_chunk.device)
        mus, ds, _ = m.run_sequence(Y_chunk, A, h_init=h0, teacher_forcing=True)
        T_c = Y_chunk.shape[0]
        return torch.stack([
            _diag_gaussian_nll(Y_chunk[t], mus[t], ds[t]) for t in range(T_c)
        ]).mean()

    return _train_rnn_model(
        model, loss_fn, Y_train, A_tilde,
        n_epochs, lr, batch_size, bptt, grad_clip, device, seed, verbose,
        label="GCNRank0",
    )
