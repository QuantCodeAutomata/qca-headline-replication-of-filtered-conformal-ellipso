import numpy as np
import sys
sys.path.insert(0, '/workspace/project')
from data.preprocessing import (
    remove_leading_trailing_missing,
    sentinel_to_nan,
    impute_missing,
    chronological_split,
    select_busiest_k,
    zscore_normalize,
    normalize_adjacency,
    build_gaussian_kernel_adjacency,
)


def test_sentinel_to_nan_replaces_sentinel():
    data = np.array([[1.0, -99.0], [2.0, 3.0]])
    result = sentinel_to_nan(data)
    assert np.isnan(result[0, 1])
    assert result[0, 0] == 1.0


def test_sentinel_to_nan_preserves_valid():
    data = np.array([[1.0, 2.0], [3.0, 4.0]])
    result = sentinel_to_nan(data)
    assert not np.any(np.isnan(result))


def test_remove_leading_trailing_missing_removes_all_nan_rows():
    data = np.array([[np.nan, np.nan], [1.0, 2.0], [3.0, 4.0], [np.nan, np.nan]])
    result = remove_leading_trailing_missing(data)
    assert result.shape[0] == 2


def test_remove_leading_trailing_missing_no_missing():
    data = np.array([[1.0, 2.0], [3.0, 4.0]])
    result = remove_leading_trailing_missing(data)
    assert result.shape == data.shape


def test_impute_missing_short_gaps_forward_filled():
    data = np.array([[1.0], [np.nan], [np.nan], [4.0]])
    result = impute_missing(data, train_end_idx=4, max_ffill=3)
    # Gap of 2 NaNs -> forward filled
    assert not np.any(np.isnan(result))


def test_impute_missing_long_gaps_median_filled():
    data = np.array([[1.0], [np.nan], [np.nan], [np.nan], [np.nan], [np.nan], [7.0]])
    # Training median is 1.0, gap of 5 > 3
    result = impute_missing(data, train_end_idx=7, max_ffill=3)
    assert not np.any(np.isnan(result))


def test_chronological_split_fractions():
    splits = chronological_split(T=1000)
    assert splits['train'][0] == 0
    assert splits['test'][1] == 1000
    # Check no overlap
    assert splits['train'][1] == splits['val'][0]
    assert splits['val'][1] == splits['cal'][0]
    assert splits['cal'][1] == splits['test'][0]


def test_chronological_split_sum():
    T = 1000
    splits = chronological_split(T=T)
    total = sum(e - s for s, e in splits.values())
    assert total == T


def test_select_busiest_k_returns_k():
    data = np.random.randn(100, 10)
    indices = select_busiest_k(data, k=3)
    assert len(indices) == 3


def test_select_busiest_k_selects_highest_magnitude():
    data = np.zeros((100, 5))
    data[:, 0] = 100.0  # busiest
    indices = select_busiest_k(data, k=1)
    assert 0 in indices


def test_zscore_normalize_zero_mean_unit_std():
    data = np.random.randn(100, 5) * 3 + 2
    normalized, means, stds = zscore_normalize(data, np.arange(100), np.arange(5))
    assert abs(normalized.mean()) < 0.1
    assert abs(normalized.std() - 1.0) < 0.1


def test_normalize_adjacency_symmetric():
    A = np.array([[0.0, 0.5, 0.0], [0.5, 0.0, 0.3], [0.0, 0.3, 0.0]])
    A_norm = normalize_adjacency(A)
    assert A_norm.shape == (3, 3)
    # Should be symmetric
    assert np.allclose(A_norm, A_norm.T, atol=1e-6)


def test_normalize_adjacency_no_nan():
    A = np.eye(5)
    A_norm = normalize_adjacency(A)
    assert not np.any(np.isnan(A_norm))


def test_build_gaussian_kernel_adjacency_threshold():
    N = 10
    distances = np.random.rand(N, N) * 10
    distances = (distances + distances.T) / 2
    np.fill_diagonal(distances, 0)
    selected = np.arange(N)
    A_norm = build_gaussian_kernel_adjacency(distances, selected)
    assert A_norm.shape == (N, N)
    assert not np.any(np.isnan(A_norm))
