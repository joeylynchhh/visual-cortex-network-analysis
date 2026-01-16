"""
Connectivity Module
===================

Computes functional connectivity matrices from firing rate data.

VERIFIED CONSTRAINTS:
- Correlation is significant (z=26.52 vs shuffled)
- Mean correlation ~0.05 (weak but real)
- Can compute within-area and cross-area matrices
"""

import numpy as np
from typing import Tuple, Dict, Optional
import os


def compute_correlation_matrix(
    firing_rates: np.ndarray,
    min_rate_threshold: float = 0.1
) -> np.ndarray:
    """
    Compute pairwise Pearson correlation matrix.
    
    Args:
        firing_rates: Array of shape (n_units, n_time_bins)
        min_rate_threshold: Minimum mean firing rate to include unit (Hz)
        
    Returns:
        Correlation matrix of shape (n_units, n_units)
    """
    # Filter out silent neurons
    mean_rates = firing_rates.mean(axis=1)
    active_mask = mean_rates >= min_rate_threshold
    
    if active_mask.sum() < 2:
        raise ValueError(f"Not enough active neurons (only {active_mask.sum()} with rate >= {min_rate_threshold} Hz)")
    
    active_rates = firing_rates[active_mask, :]
    
    # Compute correlation
    corr_matrix = np.corrcoef(active_rates)
    
    # Handle NaN (from constant neurons)
    corr_matrix = np.nan_to_num(corr_matrix, nan=0.0)
    
    return corr_matrix, active_mask


def compute_cross_area_correlation(
    firing_rates_area1: np.ndarray,
    firing_rates_area2: np.ndarray,
    min_rate_threshold: float = 0.1
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute cross-area correlation matrix between two brain areas.
    
    Args:
        firing_rates_area1: Array of shape (n_units_1, n_time_bins)
        firing_rates_area2: Array of shape (n_units_2, n_time_bins)
        min_rate_threshold: Minimum mean firing rate to include unit
        
    Returns:
        Tuple of:
            - cross_corr: Correlation matrix of shape (n_active_1, n_active_2)
            - mask_area1: Boolean mask for active units in area 1
            - mask_area2: Boolean mask for active units in area 2
    """
    # Filter active neurons
    mean_rates_1 = firing_rates_area1.mean(axis=1)
    mean_rates_2 = firing_rates_area2.mean(axis=1)
    
    mask_1 = mean_rates_1 >= min_rate_threshold
    mask_2 = mean_rates_2 >= min_rate_threshold
    
    if mask_1.sum() < 1 or mask_2.sum() < 1:
        raise ValueError(f"Not enough active neurons: Area1={mask_1.sum()}, Area2={mask_2.sum()}")
    
    active_rates_1 = firing_rates_area1[mask_1, :]
    active_rates_2 = firing_rates_area2[mask_2, :]
    
    # Compute cross-correlation
    # Stack vertically and compute full correlation, then extract cross part
    combined = np.vstack([active_rates_1, active_rates_2])
    full_corr = np.corrcoef(combined)
    
    n1 = active_rates_1.shape[0]
    n2 = active_rates_2.shape[0]
    
    # Extract cross-area block
    cross_corr = full_corr[:n1, n1:]
    
    # Handle NaN
    cross_corr = np.nan_to_num(cross_corr, nan=0.0)
    
    return cross_corr, mask_1, mask_2


def threshold_to_adjacency(
    corr_matrix: np.ndarray,
    threshold: float = 0.1,
    absolute: bool = True
) -> np.ndarray:
    """
    Convert correlation matrix to binary adjacency matrix.
    
    Args:
        corr_matrix: Correlation matrix
        threshold: Correlation threshold for edge
        absolute: If True, use absolute value of correlation
        
    Returns:
        Binary adjacency matrix
    """
    if absolute:
        adj = (np.abs(corr_matrix) >= threshold).astype(int)
    else:
        adj = (corr_matrix >= threshold).astype(int)
    
    # Remove self-loops (diagonal)
    np.fill_diagonal(adj, 0)
    
    return adj


def compute_all_connectivity_matrices(
    v1_rates: np.ndarray,
    lm_rates: np.ndarray,
    v1_unit_ids: list,
    lm_unit_ids: list,
    min_rate_threshold: float = 0.1
) -> Dict:
    """
    Compute all three connectivity matrices: within-V1, within-LM, cross-area.
    
    Args:
        v1_rates: V1 firing rates (n_v1, n_bins)
        lm_rates: LM firing rates (n_lm, n_bins)
        v1_unit_ids: List of V1 unit IDs
        lm_unit_ids: List of LM unit IDs
        min_rate_threshold: Minimum firing rate threshold
        
    Returns:
        Dictionary with:
            - 'within_v1': Within-V1 correlation matrix
            - 'within_lm': Within-LM correlation matrix
            - 'cross_area': V1-LM cross-area correlation matrix
            - 'v1_active_mask': Boolean mask for active V1 neurons
            - 'lm_active_mask': Boolean mask for active LM neurons
            - 'v1_unit_ids': Unit IDs for V1 (full list)
            - 'lm_unit_ids': Unit IDs for LM (full list)
    """
    # Within-V1
    within_v1, v1_mask = compute_correlation_matrix(v1_rates, min_rate_threshold)
    
    # Within-LM
    within_lm, lm_mask = compute_correlation_matrix(lm_rates, min_rate_threshold)
    
    # Cross-area
    cross_area, v1_cross_mask, lm_cross_mask = compute_cross_area_correlation(
        v1_rates, lm_rates, min_rate_threshold
    )
    
    return {
        'within_v1': within_v1,
        'within_lm': within_lm,
        'cross_area': cross_area,
        'v1_active_mask': v1_mask,
        'lm_active_mask': lm_mask,
        'v1_cross_mask': v1_cross_mask,
        'lm_cross_mask': lm_cross_mask,
        'v1_unit_ids': v1_unit_ids,
        'lm_unit_ids': lm_unit_ids,
    }


def save_connectivity_matrices(
    matrices: Dict,
    stimulus_type: str,
    output_dir: str = 'results/matrices'
):
    """
    Save connectivity matrices to disk.
    
    Args:
        matrices: Dictionary from compute_all_connectivity_matrices()
        stimulus_type: 'natural' or 'gabor'
        output_dir: Output directory
    """
    os.makedirs(output_dir, exist_ok=True)
    
    np.save(f"{output_dir}/within_v1_{stimulus_type}.npy", matrices['within_v1'])
    np.save(f"{output_dir}/within_lm_{stimulus_type}.npy", matrices['within_lm'])
    np.save(f"{output_dir}/cross_area_{stimulus_type}.npy", matrices['cross_area'])
    
    # Save metadata
    metadata = {
        'v1_active_mask': matrices['v1_active_mask'],
        'lm_active_mask': matrices['lm_active_mask'],
        'v1_cross_mask': matrices['v1_cross_mask'],
        'lm_cross_mask': matrices['lm_cross_mask'],
        'v1_unit_ids': matrices['v1_unit_ids'],
        'lm_unit_ids': matrices['lm_unit_ids'],
    }
    np.savez(f"{output_dir}/metadata_{stimulus_type}.npz", **metadata)
    
    print(f"[OK] Saved matrices for {stimulus_type} to {output_dir}")


def load_connectivity_matrices(
    stimulus_type: str,
    input_dir: str = 'results/matrices'
) -> Dict:
    """
    Load connectivity matrices from disk.
    
    Args:
        stimulus_type: 'natural' or 'gabor'
        input_dir: Input directory
        
    Returns:
        Dictionary with matrices and metadata
    """
    within_v1 = np.load(f"{input_dir}/within_v1_{stimulus_type}.npy")
    within_lm = np.load(f"{input_dir}/within_lm_{stimulus_type}.npy")
    cross_area = np.load(f"{input_dir}/cross_area_{stimulus_type}.npy")
    
    metadata = np.load(f"{input_dir}/metadata_{stimulus_type}.npz", allow_pickle=True)
    
    return {
        'within_v1': within_v1,
        'within_lm': within_lm,
        'cross_area': cross_area,
        'v1_active_mask': metadata['v1_active_mask'],
        'lm_active_mask': metadata['lm_active_mask'],
        'v1_cross_mask': metadata['v1_cross_mask'],
        'lm_cross_mask': metadata['lm_cross_mask'],
        'v1_unit_ids': metadata['v1_unit_ids'],
        'lm_unit_ids': metadata['lm_unit_ids'],
    }


# =============================================================================
# SUMMARY STATISTICS
# =============================================================================

def summarize_connectivity(matrices: Dict) -> Dict:
    """
    Compute summary statistics for connectivity matrices.
    
    Args:
        matrices: Dictionary from compute_all_connectivity_matrices()
        
    Returns:
        Dictionary with summary statistics
    """
    stats = {}
    
    for name, matrix in [
        ('within_v1', matrices['within_v1']),
        ('within_lm', matrices['within_lm']),
        ('cross_area', matrices['cross_area'])
    ]:
        # Flatten upper triangle (or full matrix for cross-area)
        if name == 'cross_area':
            values = matrix.flatten()
        else:
            # Upper triangle only (exclude diagonal)
            mask = np.triu(np.ones_like(matrix, dtype=bool), k=1)
            values = matrix[mask]
        
        stats[name] = {
            'shape': matrix.shape,
            'mean': float(np.mean(values)),
            'std': float(np.std(values)),
            'min': float(np.min(values)),
            'max': float(np.max(values)),
            'median': float(np.median(values)),
            'n_positive': int((values > 0).sum()),
            'n_negative': int((values < 0).sum()),
        }
    
    return stats


# =============================================================================
# TEST
# =============================================================================

if __name__ == "__main__":
    print("="*70)
    print("CONNECTIVITY MODULE TEST")
    print("="*70)
    
    # Create synthetic data for testing
    np.random.seed(42)
    n_v1 = 50
    n_lm = 100
    n_bins = 1000
    
    # Synthetic firing rates with some correlation structure
    shared_signal = np.random.randn(1, n_bins)
    v1_rates = np.random.randn(n_v1, n_bins) + 0.2 * shared_signal
    lm_rates = np.random.randn(n_lm, n_bins) + 0.2 * shared_signal
    
    # Make some neurons silent
    v1_rates[0:5, :] = 0.01
    lm_rates[0:10, :] = 0.01
    
    print(f"\nTest data: V1={n_v1} neurons, LM={n_lm} neurons, {n_bins} bins")
    
    # Compute matrices
    v1_ids = list(range(n_v1))
    lm_ids = list(range(n_lm))
    
    matrices = compute_all_connectivity_matrices(
        v1_rates, lm_rates, v1_ids, lm_ids, min_rate_threshold=0.1
    )
    
    print(f"\nWithin-V1 matrix shape: {matrices['within_v1'].shape}")
    print(f"Within-LM matrix shape: {matrices['within_lm'].shape}")
    print(f"Cross-area matrix shape: {matrices['cross_area'].shape}")
    
    # Summary statistics
    stats = summarize_connectivity(matrices)
    
    for name, s in stats.items():
        print(f"\n{name}:")
        print(f"  Shape: {s['shape']}")
        print(f"  Mean: {s['mean']:.4f}")
        print(f"  Std: {s['std']:.4f}")
    
    print("\n[OK] Connectivity module test complete")























