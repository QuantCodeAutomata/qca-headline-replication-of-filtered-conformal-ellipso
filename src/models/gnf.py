"""Graph Neural Filter (GNF): GCN encoder + GRU + low-rank-plus-diagonal covariance."""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class GNFModel(nn.Module):
    """Graph Neural Filter with low-rank-plus-diagonal covariance output.

    Architecture (one time step)
    ----------------------------
    1. **GCN encoder**::

           Z_t = GELU(Ã x_t W_gcn + b_gcn)   # x_t ∈ ℝ^N,  Z_t ∈ ℝ^{N×h}

       where Ã is the (N×N) symmetrically normalised adjacency and W_gcn is
       a (1×h) projection applied after graph convolution.

    2. **Mean pool**::

           z̄_t = (1/N) 1_N^T Z_t             # ℝ^{1×h}

    3. **GRU hidden state update**::

           h_t = GRU(z̄_t, h_{t-1})            # ℝ^{1×h}

    4. **Output heads** (applied to h_t flattened to ℝ^h)::

           μ̂_t   = W_μ h_t + b_μ             # ℝ^N  (mean)
           d_t    = softplus(W_d h_t + b_d) + ε_d  # ℝ^N  (diagonal ≥ ε_d)
           vec_L  = W_L h_t + b_L             # ℝ^{N·r}
           L_t    = reshape(vec_Lt, N, r)      # ℝ^{N×r}

    5. **Predictive covariance**::

           Σ̂_t = diag(d_t) + L_t L_t^T       # ℝ^{N×N}

    Parameters
    ----------
    N : int
        Number of graph nodes (sensors).
    h : int
        GRU / hidden dimension (default 32).
    r : int
        Low-rank factor dimension (default 4).  Set to 0 for diagonal only.
    eps_d : float
        Minimum diagonal variance (default 1e-4).
    """

    def __init__(self, N: int, h: int = 32, r: int = 4, eps_d: float = 1e-4):
        super().__init__()
        self.N = N
        self.h = h
        self.r = r
        self.eps_d = eps_d

        # GCN: W_gcn (1, h), b_gcn (h,)
        self.W_gcn = nn.Parameter(torch.empty(1, h))
        self.b_gcn = nn.Parameter(torch.zeros(h))

        # Recurrent core: input = mean-pooled GCN output (h-dim)
        self.gru = nn.GRUCell(input_size=h, hidden_size=h)

        # Output heads
        self.W_mu = nn.Linear(h, N)
        self.W_d = nn.Linear(h, N)
        if r > 0:
            self.W_L = nn.Linear(h, N * r)
        else:
            self.W_L = None

        self._init_weights()

    # ------------------------------------------------------------------
    # Initialization
    # ------------------------------------------------------------------

    def _init_weights(self) -> None:
        """Glorot for linear weights, orthogonal for GRU recurrent weights.

        The GRU update-gate (z-gate) bias is initialised to 1.0 so the gate
        starts in the "pass-through" position, aiding early-training stability.
        All other biases are initialised to 0.
        """
        nn.init.xavier_uniform_(self.W_gcn)

        nn.init.xavier_uniform_(self.W_mu.weight)
        nn.init.xavier_uniform_(self.W_d.weight)
        nn.init.zeros_(self.W_mu.bias)
        nn.init.zeros_(self.W_d.bias)

        if self.W_L is not None:
            nn.init.xavier_uniform_(self.W_L.weight)
            nn.init.zeros_(self.W_L.bias)

        # GRU weights
        nn.init.xavier_uniform_(self.gru.weight_ih)
        nn.init.orthogonal_(self.gru.weight_hh)
        nn.init.zeros_(self.gru.bias_ih)
        nn.init.zeros_(self.gru.bias_hh)

        # Update-gate bias (indices h : 2h in the gate ordering r, z, n)
        with torch.no_grad():
            self.gru.bias_ih[self.h: 2 * self.h].fill_(1.0)

    # ------------------------------------------------------------------
    # Hidden state
    # ------------------------------------------------------------------

    def init_hidden(self, batch_size: int = 1) -> torch.Tensor:
        """Return a zero initial hidden state of shape (batch_size, h)."""
        return torch.zeros(batch_size, self.h)

    # ------------------------------------------------------------------
    # Single-step forward
    # ------------------------------------------------------------------

    def forward_step(
        self,
        x_t: torch.Tensor,       # (N,)
        h_prev: torch.Tensor,    # (1, h)
        A_tilde: torch.Tensor,   # (N, N)
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """One-step GNF forward pass.

        Parameters
        ----------
        x_t : torch.Tensor, shape (N,)
            Current (or teacher-forced previous) graph signal.
        h_prev : torch.Tensor, shape (1, h)
            Previous GRU hidden state.
        A_tilde : torch.Tensor, shape (N, N)
            Symmetrically normalised adjacency.

        Returns
        -------
        mu_t : torch.Tensor, shape (N,)
        d_t  : torch.Tensor, shape (N,)   — diagonal variance entries
        L_t  : torch.Tensor, shape (N, r) — low-rank factor (or (N, 0))
        h_t  : torch.Tensor, shape (1, h) — updated hidden state
        """
        # GCN: (N, N) @ (N, 1) -> (N, 1); (N, 1) @ (1, h) -> (N, h)
        ax = (A_tilde @ x_t.unsqueeze(1))          # (N, 1)
        Z_t = F.gelu(ax @ self.W_gcn + self.b_gcn) # (N, h)

        # Mean pool over nodes
        zbar = Z_t.mean(dim=0, keepdim=True)        # (1, h)

        # GRU update
        h_t = self.gru(zbar, h_prev)                # (1, h)

        # Output heads
        h_flat = h_t.squeeze(0)                     # (h,)
        mu_t = self.W_mu(h_flat)                    # (N,)
        d_t = F.softplus(self.W_d(h_flat)) + self.eps_d  # (N,)

        if self.W_L is not None:
            vec_L = self.W_L(h_flat)                # (N * r,)
            L_t = vec_L.view(self.N, self.r)        # (N, r)
        else:
            L_t = torch.zeros(self.N, 0, device=x_t.device)

        return mu_t, d_t, L_t, h_t

    # ------------------------------------------------------------------
    # Covariance utilities
    # ------------------------------------------------------------------

    def compute_cov(
        self,
        d_t: torch.Tensor,  # (N,)
        L_t: torch.Tensor,  # (N, r)
    ) -> torch.Tensor:
        """Full predictive covariance Σ = diag(d) + L L^T, shape (N, N)."""
        return torch.diag(d_t) + L_t @ L_t.T

    def woodbury_inverse(
        self,
        d: torch.Tensor,   # (N,)
        L: torch.Tensor,   # (N, r)
    ) -> torch.Tensor:
        """Efficient inverse via the Woodbury matrix identity.

        (D + L L^T)^{-1} = D^{-1} − D^{-1} L (I + L^T D^{-1} L)^{-1} L^T D^{-1}

        Parameters
        ----------
        d : torch.Tensor, shape (N,)
            Diagonal entries of D (must be > 0).
        L : torch.Tensor, shape (N, r)
            Low-rank factor.

        Returns
        -------
        torch.Tensor, shape (N, N)
        """
        d_inv = 1.0 / d                             # (N,)
        D_inv_L = d_inv.unsqueeze(1) * L            # (N, r)
        r = L.shape[1]
        M = torch.eye(r, device=d.device, dtype=d.dtype) + L.T @ D_inv_L  # (r, r)
        if r == 0:
            return torch.diag(d_inv)
        M_inv = torch.linalg.inv(M)                 # (r, r)
        return torch.diag(d_inv) - D_inv_L @ M_inv @ D_inv_L.T

    def log_det_diag_plus_lr(
        self,
        d: torch.Tensor,   # (N,)
        L: torch.Tensor,   # (N, r)
    ) -> torch.Tensor:
        """log det(D + L L^T) via the matrix determinant lemma.

        log det(D + L L^T) = Σ_i log d_i + log det(I_r + L^T D^{-1} L)
        """
        log_det_D = d.log().sum()
        r = L.shape[1]
        if r == 0:
            return log_det_D
        d_inv = 1.0 / d
        D_inv_L = d_inv.unsqueeze(1) * L            # (N, r)
        M = torch.eye(r, device=d.device, dtype=d.dtype) + L.T @ D_inv_L
        _, log_det_M = torch.linalg.slogdet(M)
        return log_det_D + log_det_M

    def gaussian_nll(
        self,
        y: torch.Tensor,    # (N,)
        mu: torch.Tensor,   # (N,)
        d: torch.Tensor,    # (N,)
        L: torch.Tensor,    # (N, r)
    ) -> torch.Tensor:
        """Gaussian negative log-likelihood (without additive constant).

        𝓛 = ½ (y−μ)^T Σ^{-1} (y−μ) + ½ log det Σ

        Parameters
        ----------
        y  : torch.Tensor, shape (N,)
        mu : torch.Tensor, shape (N,)
        d  : torch.Tensor, shape (N,)  — diagonal variance
        L  : torch.Tensor, shape (N, r) — low-rank factor

        Returns
        -------
        torch.Tensor scalar
        """
        res = y - mu                                   # (N,)
        Sigma_inv = self.woodbury_inverse(d, L)        # (N, N)
        quad = res @ Sigma_inv @ res                   # scalar
        log_det = self.log_det_diag_plus_lr(d, L)     # scalar
        return 0.5 * (quad + log_det)

    # ------------------------------------------------------------------
    # Sequence-level forward
    # ------------------------------------------------------------------

    def run_sequence(
        self,
        Y: torch.Tensor,                # (T, N)
        A_tilde: torch.Tensor,          # (N, N)
        h_init: torch.Tensor = None,    # (1, h) or None
        teacher_forcing: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run GNF over a full sequence, returning predictions at every step.

        With teacher forcing (``teacher_forcing=True``), the input at step *t*
        is the *actual* observation Y[t-1] (Y[-1] = **0** for t=0).  Without
        teacher forcing, the model's own mean prediction is fed back.

        Parameters
        ----------
        Y : torch.Tensor, shape (T, N)
        A_tilde : torch.Tensor, shape (N, N)
        h_init : torch.Tensor, shape (1, h) or None
            Initial hidden state; zeros if None.
        teacher_forcing : bool

        Returns
        -------
        mus    : torch.Tensor, shape (T, N)
        ds     : torch.Tensor, shape (T, N)
        Ls     : torch.Tensor, shape (T, N, r)
        h_final: torch.Tensor, shape (1, h)
        """
        T, N = Y.shape
        device = Y.device

        h_t = self.init_hidden(1).to(device) if h_init is None else h_init
        zeros = torch.zeros(N, device=device, dtype=Y.dtype)

        mus_list: list[torch.Tensor] = []
        ds_list:  list[torch.Tensor] = []
        Ls_list:  list[torch.Tensor] = []

        for t in range(T):
            if t == 0:
                x_t = zeros
            elif teacher_forcing:
                x_t = Y[t - 1]
            else:
                x_t = mus_list[-1].detach()

            mu_t, d_t, L_t, h_t = self.forward_step(x_t, h_t, A_tilde)
            mus_list.append(mu_t)
            ds_list.append(d_t)
            Ls_list.append(L_t)

        mus = torch.stack(mus_list, dim=0)    # (T, N)
        ds  = torch.stack(ds_list,  dim=0)    # (T, N)
        Ls  = torch.stack(Ls_list,  dim=0)    # (T, N, r)

        return mus, ds, Ls, h_t


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_gnf(
    model: GNFModel,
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
) -> GNFModel:
    """Train a GNF with truncated BPTT and Adam.

    Each epoch samples ``batch_size`` random windows of length ``bptt`` from
    the training sequence.  Every window starts with a fresh zero hidden state
    (h_0 = 0) as described in the paper.  Gradients are clipped by global
    infinity norm before each parameter update.

    Parameters
    ----------
    model : GNFModel
        Un-trained GNF instance.
    Y_train : np.ndarray, shape (T_train, N)
        Normalised training observations.
    A_tilde : np.ndarray, shape (N, N)
        Symmetrically normalised adjacency.
    n_epochs : int
        Number of training epochs.
    lr : float
        Adam learning rate.
    batch_size : int
        Windows sampled per gradient step.
    bptt : int
        Truncation length (time steps per window).
    grad_clip : float
        Maximum infinity norm of the gradient vector.
    device : str
        Torch device string (``'cpu'`` or ``'cuda'``).
    seed : int
        Torch random seed.
    verbose : bool
        Print per-epoch loss if True.

    Returns
    -------
    GNFModel
        Trained model, frozen in eval mode.
    """
    torch.manual_seed(seed)
    model = model.to(device)
    model.train()

    Y = torch.tensor(Y_train, dtype=torch.float32, device=device)
    A = torch.tensor(A_tilde, dtype=torch.float32, device=device)
    T = Y.shape[0]

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    max_start = max(T - bptt, 1)

    for epoch in range(n_epochs):
        starts = torch.randint(0, max_start, (batch_size,), generator=None)
        optimizer.zero_grad()
        epoch_loss = torch.zeros(1, device=device)

        for s in starts:
            s = int(s)
            Y_chunk = Y[s: s + bptt]            # (bptt, N)
            T_chunk = Y_chunk.shape[0]

            h0 = model.init_hidden(1).to(device)
            mus, ds, Ls, _ = model.run_sequence(
                Y_chunk, A, h_init=h0, teacher_forcing=True
            )

            chunk_nll = torch.stack([
                model.gaussian_nll(Y_chunk[t], mus[t], ds[t], Ls[t])
                for t in range(T_chunk)
            ]).mean()

            epoch_loss = epoch_loss + chunk_nll / batch_size

        epoch_loss.backward()
        nn.utils.clip_grad_norm_(
            model.parameters(), max_norm=grad_clip, norm_type=float("inf")
        )
        optimizer.step()

        if verbose:
            print(f"[GNF] epoch {epoch + 1:>4d}/{n_epochs}  loss={epoch_loss.item():.4f}")

    model.eval()
    return model


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

def run_gnf_inference(
    model: GNFModel,
    Y: np.ndarray,
    A_tilde: np.ndarray,
    h_init: np.ndarray = None,
    device: str = "cpu",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run frozen GNF chronologically with one-step-ahead no-look-ahead.

    The model receives the *actual* observation at t−1 as its input at step t
    (teacher forcing), so predictions are strictly causal.

    Parameters
    ----------
    model : GNFModel
        Trained model (should be in eval mode).
    Y : np.ndarray, shape (T, N)
        Observation sequence to run inference on.
    A_tilde : np.ndarray, shape (N, N)
        Symmetrically normalised adjacency.
    h_init : np.ndarray, shape (1, h) or None
        Initial hidden state; zeros if None.
    device : str
        Torch device string.

    Returns
    -------
    mus     : np.ndarray, shape (T, N)
    ds      : np.ndarray, shape (T, N)
    Ls      : np.ndarray, shape (T, N, r)
    h_final : np.ndarray, shape (1, h)
    """
    model.eval()
    model = model.to(device)

    Y_t = torch.tensor(Y, dtype=torch.float32, device=device)
    A_t = torch.tensor(A_tilde, dtype=torch.float32, device=device)

    if h_init is not None:
        h0 = torch.tensor(h_init, dtype=torch.float32, device=device)
    else:
        h0 = model.init_hidden(1).to(device)

    with torch.no_grad():
        mus, ds, Ls, h_final = model.run_sequence(
            Y_t, A_t, h_init=h0, teacher_forcing=True
        )

    return (
        mus.cpu().numpy(),
        ds.cpu().numpy(),
        Ls.cpu().numpy(),
        h_final.cpu().numpy(),
    )
