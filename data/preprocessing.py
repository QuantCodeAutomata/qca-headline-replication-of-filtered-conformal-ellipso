"""Full data preprocessing pipeline for traffic graph datasets."""

import os
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.preprocessing import StandardScaler


def load_metr_la(data_dir: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load METR-LA dataset from npz or h5 format.

    Searches ``data_dir`` for ``metr-la.h5``, ``metr_la.npz``, or
    ``metr-la.npz`` and loads whichever is found first.

    Parameters
    ----------
    data_dir:
        Directory containing the dataset files.

    Returns
    -------
    data : np.ndarray, shape (T, N_total)
        Raw speed readings (mph).
    timestamps : np.ndarray, shape (T,)
        Unix timestamps or DatetimeIndex values as int64.
    distances_matrix : np.ndarray, shape (N_total, N_total)
        Pairwise sensor distances in miles.
    """
    h5_path = os.path.join(data_dir, "metr-la.h5")
    npz_paths = [
        os.path.join(data_dir, "metr_la.npz"),
        os.path.join(data_dir, "metr-la.npz"),
    ]

    if os.path.exists(h5_path):
        df = pd.read_hdf(h5_path)
        data = df.values.astype(np.float32)
        timestamps = np.array(df.index.astype(np.int64))
    else:
        loaded = False
        for p in npz_paths:
            if os.path.exists(p):
                npz = np.load(p, allow_pickle=True)
                data = npz["data"].astype(np.float32)
                timestamps = (
                    npz["timestamps"].astype(np.int64)
                    if "timestamps" in npz
                    else np.arange(data.shape[0], dtype=np.int64)
                )
                loaded = True
                break
        if not loaded:
            raise FileNotFoundError(
                f"METR-LA dataset not found in {data_dir}. "
                "Expected metr-la.h5, metr_la.npz, or metr-la.npz."
            )

    dist_path = os.path.join(data_dir, "distances_la_2012.csv")
    if os.path.exists(dist_path):
        dist_df = pd.read_csv(dist_path, index_col=0)
        distances_matrix = dist_df.values.astype(np.float32)
    else:
        N = data.shape[1]
        distances_matrix = np.zeros((N, N), dtype=np.float32)

    return data, timestamps, distances_matrix


def load_pems_bay(data_dir: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load PEMS-BAY dataset from h5 format.

    Parameters
    ----------
    data_dir:
        Directory containing the dataset files.

    Returns
    -------
    data : np.ndarray, shape (T, N_total)
        Raw speed readings (mph).
    timestamps : np.ndarray, shape (T,)
        Unix timestamps as int64.
    distances_matrix : np.ndarray, shape (N_total, N_total)
        Pairwise sensor distances.
    """
    h5_path = os.path.join(data_dir, "pems-bay.h5")
    npz_path = os.path.join(data_dir, "pems_bay.npz")

    if os.path.exists(h5_path):
        df = pd.read_hdf(h5_path)
        data = df.values.astype(np.float32)
        timestamps = np.array(df.index.astype(np.int64))
    elif os.path.exists(npz_path):
        npz = np.load(npz_path, allow_pickle=True)
        data = npz["data"].astype(np.float32)
        timestamps = (
            npz["timestamps"].astype(np.int64)
            if "timestamps" in npz
            else np.arange(data.shape[0], dtype=np.int64)
        )
    else:
        raise FileNotFoundError(
            f"PEMS-BAY dataset not found in {data_dir}. "
            "Expected pems-bay.h5 or pems_bay.npz."
        )

    dist_path = os.path.join(data_dir, "distances_bay_2017.csv")
    if os.path.exists(dist_path):
        dist_df = pd.read_csv(dist_path, index_col=0)
        distances_matrix = dist_df.values.astype(np.float32)
    else:
        N = data.shape[1]
        distances_matrix = np.zeros((N, N), dtype=np.float32)

    return data, timestamps, distances_matrix


def remove_leading_trailing_missing(data: np.ndarray) -> np.ndarray:
    """Remove leading and trailing rows where every sensor is missing (NaN).

    Parameters
    ----------
    data : np.ndarray, shape (T, N)
        Input data, possibly containing NaN.

    Returns
    -------
    np.ndarray
        Data with all-NaN prefix and suffix rows removed.
    """
    all_nan = np.all(np.isnan(data), axis=1)
    valid = np.where(~all_nan)[0]
    if len(valid) == 0:
        return data
    return data[valid[0]: valid[-1] + 1]


def sentinel_to_nan(data: np.ndarray, sentinel: float = -99.0) -> np.ndarray:
    """Replace sentinel codes with NaN.

    Parameters
    ----------
    data : np.ndarray
        Input data array.
    sentinel : float
        Sentinel value to replace (default -99.0).

    Returns
    -------
    np.ndarray
        Data with sentinel values replaced by NaN.
    """
    result = data.copy().astype(np.float64)
    result[result <= sentinel] = np.nan
    return result


def impute_missing(
    data: np.ndarray,
    train_end_idx: int,
    max_ffill: int = 3,
) -> np.ndarray:
    """Impute missing values using forward-fill and training-block median.

    Missing runs of length <= ``max_ffill`` are replaced by the last valid
    observation before the run (forward fill).  Longer runs and any leading
    NaNs that cannot be forward-filled are replaced with the per-sensor
    median computed over the training block ``data[:train_end_idx]``.

    Parameters
    ----------
    data : np.ndarray, shape (T, N)
        Input data, with NaN indicating missing values.
    train_end_idx : int
        Exclusive end index of the training block used to compute medians.
    max_ffill : int
        Maximum run length to forward-fill (default 3).

    Returns
    -------
    np.ndarray
        Data with missing values imputed, same shape as input.
    """
    result = data.copy().astype(np.float64)
    T, N = result.shape

    train_medians = np.nanmedian(result[:train_end_idx], axis=0)

    for j in range(N):
        col = result[:, j]
        nan_mask = np.isnan(col)
        if not nan_mask.any():
            continue

        i = 0
        while i < T:
            if nan_mask[i]:
                start = i
                while i < T and nan_mask[i]:
                    i += 1
                end = i
                run_len = end - start

                if run_len <= max_ffill and start > 0:
                    col[start:end] = col[start - 1]
                else:
                    col[start:end] = train_medians[j]
            else:
                i += 1

        result[:, j] = col

    return result


def chronological_split(
    T: int, fracs: tuple = (0.7, 0.1, 0.1, 0.1)
) -> dict:
    """Compute chronological train/val/cal/test split indices.

    Parameters
    ----------
    T : int
        Total number of time steps.
    fracs : tuple of float
        Fraction for each split: (train, val, cal, test).
        Must sum to 1.

    Returns
    -------
    dict
        Keys ``train``, ``val``, ``cal``, ``test``, each mapping to a
        ``(start, end)`` tuple of integer indices (end is exclusive).
    """
    assert abs(sum(fracs) - 1.0) < 1e-9, "fracs must sum to 1"
    keys = ["train", "val", "cal", "test"]
    boundaries = [0]
    cumulative = 0.0
    for f in fracs:
        cumulative += f
        boundaries.append(int(round(cumulative * T)))
    boundaries[-1] = T
    return {k: (boundaries[i], boundaries[i + 1]) for i, k in enumerate(keys)}


def select_busiest_k(
    data_train: np.ndarray,
    k: int,
    criterion: str = "mean_magnitude",
) -> np.ndarray:
    """Select the top-*k* sensors by a training-block criterion.

    Parameters
    ----------
    data_train : np.ndarray, shape (T_train, N)
        Training block observations (NaN-free expected).
    k : int
        Number of sensors to select.
    criterion : str
        ``'mean_magnitude'``: rank by mean absolute value.
        ``'variance'``: rank by variance.

    Returns
    -------
    np.ndarray, shape (k,)
        Sorted array of selected sensor indices (ascending order).
    """
    if criterion == "mean_magnitude":
        scores = np.nanmean(np.abs(data_train), axis=0)
    elif criterion == "variance":
        scores = np.nanvar(data_train, axis=0)
    else:
        raise ValueError(f"Unknown criterion: {criterion!r}")

    top_k = np.argsort(scores)[::-1][:k]
    return np.sort(top_k)


def zscore_normalize(
    data: np.ndarray,
    train_indices: np.ndarray,
    selected_sensors: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Z-score normalize using training-block statistics.

    Parameters
    ----------
    data : np.ndarray, shape (T, N)
        Full data array (all splits).
    train_indices : np.ndarray, shape (T_train,)
        Row indices belonging to the training block.
    selected_sensors : np.ndarray, shape (k,)
        Column indices of sensors to keep.

    Returns
    -------
    normalized : np.ndarray, shape (T, k)
        Data for selected sensors, z-score normalized.
    means : np.ndarray, shape (k,)
        Per-sensor training mean.
    stds : np.ndarray, shape (k,)
        Per-sensor training standard deviation (floored at 1e-8).
    """
    sub = data[:, selected_sensors]
    train_block = sub[train_indices]

    means = np.nanmean(train_block, axis=0)
    stds = np.nanstd(train_block, axis=0)
    stds = np.where(stds < 1e-8, 1.0, stds)

    normalized = (sub - means) / stds
    return normalized, means, stds


def normalize_adjacency(A: np.ndarray) -> np.ndarray:
    """Symmetric normalized adjacency: D̃^{-½} (A + I) D̃^{-½}.

    Parameters
    ----------
    A : np.ndarray, shape (N, N)
        Adjacency matrix (without self-loops).

    Returns
    -------
    np.ndarray, shape (N, N)
        Symmetrically normalized adjacency with added self-loops.
    """
    N = A.shape[0]
    A_hat = A + np.eye(N)
    d = A_hat.sum(axis=1)
    d_inv_sqrt = np.where(d > 0, d ** -0.5, 0.0)
    D_inv_sqrt = np.diag(d_inv_sqrt)
    return D_inv_sqrt @ A_hat @ D_inv_sqrt


def build_gaussian_kernel_adjacency(
    distances: np.ndarray,
    selected_sensors: np.ndarray,
    sigma_d: float = None,
    kappa: float = 0.1,
) -> np.ndarray:
    """Build Gaussian-kernel adjacency for selected sensors.

    Computes W_{ij} = exp(-d_{ij}^2 / σ_d^2), thresholds entries below
    ``kappa`` to zero, then applies symmetric normalization
    D̃^{-½} (A + I) D̃^{-½}.

    Parameters
    ----------
    distances : np.ndarray, shape (N_total, N_total)
        Full pairwise distance matrix.
    selected_sensors : np.ndarray, shape (k,)
        Indices of sensors to include.
    sigma_d : float or None
        Bandwidth.  If ``None``, computed as std of non-zero off-diagonal
        distances in the sub-matrix.
    kappa : float
        Threshold below which weights are set to zero (default 0.1).

    Returns
    -------
    np.ndarray, shape (k, k)
        Normalized adjacency matrix.
    """
    D = distances[np.ix_(selected_sensors, selected_sensors)].astype(np.float64)

    if sigma_d is None:
        mask = D > 0
        nonzero = D[mask]
        sigma_d = float(nonzero.std()) if len(nonzero) > 0 else 1.0
        if sigma_d < 1e-8:
            sigma_d = 1.0

    W = np.exp(-(D ** 2) / (sigma_d ** 2))
    np.fill_diagonal(W, 0.0)
    W[W < kappa] = 0.0

    return normalize_adjacency(W)


def build_correlation_adjacency(
    data_train: np.ndarray,
    k_neighbors: int = 8,
    tau: float = 0.3,
) -> np.ndarray:
    """Build Pearson-correlation adjacency for non-graph-native datasets.

    For each sensor, keeps the top-``k_neighbors`` neighbours whose
    |ρ| ≥ ``tau``, symmetrizes, then applies symmetric normalization.

    Parameters
    ----------
    data_train : np.ndarray, shape (T_train, N)
        Training block observations (should be NaN-free).
    k_neighbors : int
        Maximum neighbours to retain per sensor (default 8).
    tau : float
        Minimum absolute correlation threshold (default 0.3).

    Returns
    -------
    np.ndarray, shape (N, N)
        Normalized adjacency matrix.
    """
    N = data_train.shape[1]
    corr = np.corrcoef(data_train.T)

    A = np.zeros((N, N), dtype=np.float64)
    for i in range(N):
        row = np.abs(corr[i]).copy()
        row[i] = 0.0
        top_idx = np.argsort(row)[::-1][:k_neighbors]
        for j in top_idx:
            if row[j] >= tau:
                A[i, j] = row[j]

    A = np.maximum(A, A.T)
    return normalize_adjacency(A)


def preprocess_dataset(
    dataset_name: str,
    data_dir: str,
    n_eval: int,
    use_source_graph: bool = True,
    sensor_criterion: str = "mean_magnitude",
    log_transform: bool = False,
) -> dict:
    """Full preprocessing pipeline for a traffic dataset.

    Steps
    -----
    1. Load raw data and distances.
    2. Replace sentinels with NaN.
    3. Remove leading/trailing all-NaN rows.
    4. Compute chronological splits (70/10/10/10).
    5. Impute missing values (forward-fill ≤3, else training median).
    6. Optionally apply log1p transform.
    7. Select ``n_eval`` busiest sensors from training block.
    8. Z-score normalize selected sensors.
    9. Build normalized adjacency (Gaussian kernel or correlation).

    Parameters
    ----------
    dataset_name : str
        ``'metr-la'`` or ``'pems-bay'``.
    data_dir : str
        Directory containing the raw dataset files.
    n_eval : int
        Number of sensors (nodes) to select for evaluation.
    use_source_graph : bool
        If ``True``, build adjacency from distance matrix (Gaussian kernel).
        If ``False``, build from Pearson correlation on training block.
    sensor_criterion : str
        Sensor selection criterion: ``'mean_magnitude'`` or ``'variance'``.
    log_transform : bool
        If ``True``, apply ``log1p`` before normalization.

    Returns
    -------
    dict with keys:

    * ``data_splits`` – dict with keys ``train``, ``val``, ``cal``, ``test``,
      each an ``(T_split, N_eval)`` float64 array of *normalized* values.
    * ``adj`` – normalized adjacency ``(N_eval, N_eval)``.
    * ``selected_sensors`` – ``(N_eval,)`` sensor index array.
    * ``means``, ``stds`` – ``(N_eval,)`` arrays for inverse transform.
    * ``split_indices`` – dict of ``(start, end)`` index pairs (before split).
    """
    name = dataset_name.lower().replace("_", "-")
    if name == "metr-la":
        data, timestamps, distances = load_metr_la(data_dir)
    elif name == "pems-bay":
        data, timestamps, distances = load_pems_bay(data_dir)
    else:
        raise ValueError(f"Unknown dataset: {dataset_name!r}")

    data = sentinel_to_nan(data)
    data = remove_leading_trailing_missing(data)
    T = data.shape[0]

    split_indices = chronological_split(T)
    train_start, train_end = split_indices["train"]

    data = impute_missing(data, train_end_idx=train_end)

    if log_transform:
        data = np.log1p(np.clip(data, 0, None))

    train_block = data[train_start:train_end]
    selected_sensors = select_busiest_k(train_block, k=n_eval, criterion=sensor_criterion)

    train_row_idx = np.arange(train_start, train_end)
    normalized, means, stds = zscore_normalize(data, train_row_idx, selected_sensors)

    if use_source_graph and distances.any():
        adj = build_gaussian_kernel_adjacency(distances, selected_sensors)
    else:
        adj = build_correlation_adjacency(normalized[train_start:train_end])

    def _slice(key: str) -> np.ndarray:
        s, e = split_indices[key]
        return normalized[s:e]

    data_splits = {k: _slice(k) for k in ("train", "val", "cal", "test")}

    return {
        "data_splits": data_splits,
        "adj": adj,
        "selected_sensors": selected_sensors,
        "means": means,
        "stds": stds,
        "split_indices": split_indices,
    }
