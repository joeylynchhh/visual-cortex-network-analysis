"""
Data Loading Module
===================

Loads and filters neurons from Allen Visual Behavior Neuropixels dataset.

VERIFIED CONSTRAINTS (from data verification):
- Use cache.get_unit_table() for area mapping (has 'structure_acronym')
- Quality filter: units['quality'] == 'good'
- V1 = 'VISp', LM = 'VISl'
- Expected after filtering: ~56 V1, ~154 LM neurons per session
"""

import numpy as np
import pandas as pd
from typing import Dict, Tuple, List, Optional


def load_cache(cache_dir: str = 'data/allen_cache/'):
    """
    Load Allen Visual Behavior Neuropixels cache.
    
    Args:
        cache_dir: Path to cache directory
        
    Returns:
        cache: VisualBehaviorNeuropixelsProjectCache object
    """
    from allensdk.brain_observatory.behavior.behavior_project_cache import (
        VisualBehaviorNeuropixelsProjectCache
    )
    
    cache = VisualBehaviorNeuropixelsProjectCache.from_s3_cache(
        cache_dir=cache_dir
    )
    return cache


def get_session_list(cache) -> pd.DataFrame:
    """
    Get table of all available ecephys sessions.
    
    Args:
        cache: Allen cache object
        
    Returns:
        DataFrame with session metadata
    """
    return cache.get_ecephys_session_table()


def load_session(cache, session_id: int):
    """
    Load a specific ecephys session.
    
    Args:
        cache: Allen cache object
        session_id: Ecephys session ID
        
    Returns:
        session: BehaviorEcephysSession object
    """
    return cache.get_ecephys_session(ecephys_session_id=session_id)


def get_units_with_areas(cache, session_id: int, quality_filter: bool = True) -> pd.DataFrame:
    """
    Get units for a session with brain area information.
    
    IMPORTANT: session.get_units() does NOT have area column.
    Must use cache.get_unit_table() and filter by session_id.
    
    Args:
        cache: Allen cache object
        session_id: Ecephys session ID
        quality_filter: If True, keep only 'good' quality units
        
    Returns:
        DataFrame with unit info including 'structure_acronym' column
    """
    # Get global unit table (has area info)
    unit_table = cache.get_unit_table()
    
    # Filter to this session
    session_units = unit_table[unit_table['ecephys_session_id'] == session_id].copy()
    
    # Apply quality filter
    if quality_filter and 'quality' in session_units.columns:
        session_units = session_units[session_units['quality'] == 'good'].copy()
    
    return session_units


def get_area_neurons(
    units: pd.DataFrame, 
    area: str
) -> pd.DataFrame:
    """
    Filter units to a specific brain area.
    
    Args:
        units: DataFrame from get_units_with_areas()
        area: Brain area acronym (e.g., 'VISp' for V1, 'VISl' for LM)
        
    Returns:
        Filtered DataFrame
    """
    return units[units['structure_acronym'] == area].copy()


def get_spike_times(session, unit_ids: List[int]) -> Dict[int, np.ndarray]:
    """
    Get spike times for specified units.
    
    Args:
        session: BehaviorEcephysSession object
        unit_ids: List of unit IDs to get spikes for
        
    Returns:
        Dictionary mapping unit_id -> array of spike times
    """
    all_spike_times = session.spike_times
    
    return {uid: all_spike_times[uid] for uid in unit_ids if uid in all_spike_times}


def get_stimulus_presentations(session) -> pd.DataFrame:
    """
    Get stimulus presentation table.
    
    Args:
        session: BehaviorEcephysSession object
        
    Returns:
        DataFrame with stimulus presentation info
    """
    return session.stimulus_presentations


def get_stimulus_times(
    stim_presentations: pd.DataFrame,
    stimulus_type: str
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Get start and end times for a specific stimulus type.
    
    Args:
        stim_presentations: DataFrame from get_stimulus_presentations()
        stimulus_type: 'natural' for natural images, 'gabor' for gabors
        
    Returns:
        Tuple of (start_times, end_times) arrays
    """
    if stimulus_type == 'natural':
        # Natural images have stimulus_name containing 'Natural_Images'
        mask = stim_presentations['stimulus_name'].str.contains('Natural_Images', na=False)
    elif stimulus_type == 'gabor':
        # Gabors have stimulus_name containing 'gabor'
        mask = stim_presentations['stimulus_name'].str.contains('gabor', na=False)
    else:
        raise ValueError(f"Unknown stimulus_type: {stimulus_type}. Use 'natural' or 'gabor'.")
    
    filtered = stim_presentations[mask]
    
    return filtered['start_time'].values, filtered['end_time'].values


def compute_firing_rates(
    spike_times_dict: Dict[int, np.ndarray],
    t_start: float,
    t_end: float,
    bin_size: float = 0.050
) -> Tuple[np.ndarray, np.ndarray, List[int]]:
    """
    Compute firing rates for all units in specified time window.
    
    Args:
        spike_times_dict: Dictionary mapping unit_id -> spike times
        t_start: Start time in seconds
        t_end: End time in seconds
        bin_size: Bin size in seconds (default 50ms)
        
    Returns:
        Tuple of:
            - firing_rates: Array of shape (n_units, n_bins)
            - time_bins: Array of bin edges
            - unit_ids: List of unit IDs (row order)
    """
    n_bins = int((t_end - t_start) / bin_size)
    time_bins = np.linspace(t_start, t_end, n_bins + 1)
    
    unit_ids = list(spike_times_dict.keys())
    firing_rates = np.zeros((len(unit_ids), n_bins))
    
    for i, uid in enumerate(unit_ids):
        spikes = spike_times_dict[uid]
        # Filter spikes to time window
        spikes_in_window = spikes[(spikes >= t_start) & (spikes < t_end)]
        # Histogram
        counts, _ = np.histogram(spikes_in_window, bins=time_bins)
        # Convert to rate (Hz)
        firing_rates[i, :] = counts / bin_size
    
    return firing_rates, time_bins, unit_ids


def compute_firing_rates_for_stimulus(
    spike_times_dict: Dict[int, np.ndarray],
    stim_start_times: np.ndarray,
    stim_end_times: np.ndarray,
    bin_size: float = 0.050
) -> Tuple[np.ndarray, List[int]]:
    """
    Compute firing rates during stimulus presentations.
    
    Concatenates all stimulus periods into one continuous rate matrix.
    
    Args:
        spike_times_dict: Dictionary mapping unit_id -> spike times
        stim_start_times: Array of stimulus start times
        stim_end_times: Array of stimulus end times
        bin_size: Bin size in seconds
        
    Returns:
        Tuple of:
            - firing_rates: Array of shape (n_units, n_total_bins)
            - unit_ids: List of unit IDs
    """
    unit_ids = list(spike_times_dict.keys())
    all_rates = []
    
    for start, end in zip(stim_start_times, stim_end_times):
        # Skip very short stimuli
        if end - start < bin_size:
            continue
            
        rates, _, _ = compute_firing_rates(
            spike_times_dict, start, end, bin_size
        )
        all_rates.append(rates)
    
    if len(all_rates) == 0:
        raise ValueError("No valid stimulus periods found")
    
    # Concatenate along time axis
    firing_rates = np.concatenate(all_rates, axis=1)
    
    return firing_rates, unit_ids


# =============================================================================
# CONVENIENCE FUNCTION: Load everything for a session
# =============================================================================

def load_session_data(
    cache_dir: str = 'data/allen_cache/',
    session_id: Optional[int] = None,
    quality_filter: bool = True
) -> Dict:
    """
    Load all necessary data for analysis.
    
    Args:
        cache_dir: Path to Allen cache
        session_id: Session ID (if None, uses first available)
        quality_filter: If True, keep only 'good' quality units
        
    Returns:
        Dictionary with:
            - 'session': Session object
            - 'v1_units': V1 units DataFrame
            - 'lm_units': LM units DataFrame
            - 'v1_spike_times': Dict of V1 spike times
            - 'lm_spike_times': Dict of LM spike times
            - 'stim_presentations': Stimulus presentations DataFrame
            - 'session_id': Session ID used
    """
    print("Loading cache...")
    cache = load_cache(cache_dir)
    
    # Get session ID if not provided
    if session_id is None:
        sessions = get_session_list(cache)
        session_id = int(sessions.index[0])
        print(f"Using first session: {session_id}")
    
    print(f"Loading session {session_id}...")
    session = load_session(cache, session_id)
    
    print("Getting units with area info...")
    units = get_units_with_areas(cache, session_id, quality_filter=quality_filter)
    
    # Filter by area
    v1_units = get_area_neurons(units, 'VISp')
    lm_units = get_area_neurons(units, 'VISl')
    
    print(f"  V1 neurons: {len(v1_units)}")
    print(f"  LM neurons: {len(lm_units)}")
    
    # Get spike times
    print("Getting spike times...")
    v1_spike_times = get_spike_times(session, list(v1_units.index))
    lm_spike_times = get_spike_times(session, list(lm_units.index))
    
    # Get stimulus presentations
    print("Getting stimulus presentations...")
    stim_presentations = get_stimulus_presentations(session)
    
    return {
        'session': session,
        'v1_units': v1_units,
        'lm_units': lm_units,
        'v1_spike_times': v1_spike_times,
        'lm_spike_times': lm_spike_times,
        'stim_presentations': stim_presentations,
        'session_id': session_id,
    }


# =============================================================================
# TEST FUNCTION
# =============================================================================

if __name__ == "__main__":
    print("="*70)
    print("DATA LOADING MODULE TEST")
    print("="*70)
    
    data = load_session_data()
    
    print(f"\n[OK] Loaded session {data['session_id']}")
    print(f"  V1 neurons: {len(data['v1_units'])}")
    print(f"  LM neurons: {len(data['lm_units'])}")
    print(f"  V1 spike times: {len(data['v1_spike_times'])} units")
    print(f"  LM spike times: {len(data['lm_spike_times'])} units")
    print(f"  Stimulus presentations: {len(data['stim_presentations'])}")
    
    # Test stimulus filtering
    stim = data['stim_presentations']
    natural_starts, natural_ends = get_stimulus_times(stim, 'natural')
    gabor_starts, gabor_ends = get_stimulus_times(stim, 'gabor')
    
    print(f"\n  Natural image presentations: {len(natural_starts)}")
    print(f"  Gabor presentations: {len(gabor_starts)}")
    
    print("\n[OK] Data loading test complete")























