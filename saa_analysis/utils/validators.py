"""
Validation utilities for SAA Fiber Photometry Analysis
Validates data structures, mouse counts, epocs, and file formats
"""

import numpy as np
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def validate_epocs(data, required_epocs, optional_epocs=None):
    """
    Validate that required epocs exist in TDT data.
    
    Args:
        data: TDT data structure
        required_epocs: List of required epoc names (e.g., ['CS__'])
        optional_epocs: List of optional epoc names (e.g., ['Shck'])
        
    Raises:
        ValueError: If required epoc is missing
    """
    if optional_epocs is None:
        optional_epocs = []
    
    # Check if data has epocs attribute
    if not hasattr(data, 'epocs'):
        raise ValueError("TDT data structure has no 'epocs' attribute")
    
    # Check required epocs
    missing_required = []
    for epoc_name in required_epocs:
        if not hasattr(data.epocs, epoc_name):
            missing_required.append(epoc_name)
    
    if missing_required:
        available = list(data.epocs.keys()) if hasattr(data.epocs, 'keys') else []
        raise ValueError(
            f"Required epoc(s) missing: {missing_required}\n"
            f"Available epocs: {available}"
        )
    
    logger.debug(f"✓ All required epocs present: {required_epocs}")
    
    # Check optional epocs (just warn)
    for epoc_name in optional_epocs:
        if not hasattr(data.epocs, epoc_name):
            logger.warning(f"Optional epoc '{epoc_name}' not found")
        else:
            logger.debug(f"✓ Optional epoc present: {epoc_name}")


def validate_streams(data, required_streams):
    """
    Validate that required streams exist in TDT data.
    
    Args:
        data: TDT data structure
        required_streams: List of required stream names (e.g., ['_465A', '_405A'])
        
    Raises:
        ValueError: If required stream is missing
    """
    # Check if data has streams attribute
    if not hasattr(data, 'streams'):
        raise ValueError("TDT data structure has no 'streams' attribute")
    
    # Check required streams
    missing_streams = []
    for stream_name in required_streams:
        if not hasattr(data.streams, stream_name):
            missing_streams.append(stream_name)
    
    if missing_streams:
        available = list(data.streams.keys()) if hasattr(data.streams, 'keys') else []
        raise ValueError(
            f"Required stream(s) missing: {missing_streams}\n"
            f"Available streams: {available}"
        )
    
    logger.debug(f"✓ All required streams present: {required_streams}")


def validate_mouse_counts(cohort_data, tdt_tanks):
    """
    Validate that mice in cohort Excel have corresponding TDT tanks.
    
    Args:
        cohort_data: Parsed cohort data (dict from CohortParser)
        tdt_tanks: List of TDT tank info dicts (from FolderScanner)
        
    Raises:
        ValueError: If mice in Excel have no TDT tanks
    """
    # Get mice from cohort data
    excel_mice = set()
    for cohort_info in cohort_data.values():
        for animal in cohort_info['animals']:
            excel_mice.add(animal['animal'])
    
    # Get mice from TDT tanks
    tdt_mice = set(tank['mouse_id'] for tank in tdt_tanks)
    
    # Mice in Excel but no TDT tanks - ERROR
    missing_tanks = excel_mice - tdt_mice
    if missing_tanks:
        raise ValueError(
            f"ERROR: Mice in cohort Excel have no TDT tanks:\n"
            f"  {sorted(missing_tanks)}\n"
            f"Please check that TDT tank folders exist for all mice in cohort file."
        )
    
    # TDT tanks but not in Excel - WARNING
    extra_tanks = tdt_mice - excel_mice
    if extra_tanks:
        logger.warning(
            f"TDT tanks found for mice not in cohort Excel (will be skipped):\n"
            f"  {sorted(extra_tanks)}"
        )
    
    logger.info(f"✓ Validation passed: {len(tdt_mice)} mice have both Excel entry and TDT tanks")
    
    return True


def validate_signal_quality(signal, min_length=1000, max_nan_percent=5.0):
    """
    Validate signal quality.
    
    Args:
        signal: Signal array
        min_length: Minimum required length
        max_nan_percent: Maximum allowed percentage of NaN values
        
    Raises:
        ValueError: If signal quality is insufficient
    """
    # Check length
    if len(signal) < min_length:
        raise ValueError(
            f"Signal too short: {len(signal)} samples (minimum {min_length})"
        )
    
    # Check for NaN values
    nan_count = np.sum(np.isnan(signal))
    nan_percent = (nan_count / len(signal)) * 100
    
    if nan_percent > max_nan_percent:
        raise ValueError(
            f"Too many NaN values: {nan_percent:.1f}% "
            f"(maximum allowed: {max_nan_percent}%)"
        )
    
    # Check for Inf values
    inf_count = np.sum(np.isinf(signal))
    if inf_count > 0:
        raise ValueError(f"Signal contains {inf_count} Inf values")
    
    # Check for constant signal (could indicate hardware problem)
    if np.std(signal) == 0:
        raise ValueError("Signal is constant (zero variance)")
    
    logger.debug(
        f"✓ Signal quality OK: length={len(signal)}, "
        f"NaN={nan_percent:.2f}%, range=[{np.min(signal):.2f}, {np.max(signal):.2f}]"
    )


def validate_timestamps(cs_onset, cs_offset):
    """
    Validate CS timestamps.
    
    Args:
        cs_onset: Array of CS onset times
        cs_offset: Array of CS offset times
        
    Raises:
        ValueError: If timestamps are invalid
    """
    # Check same length
    if len(cs_onset) != len(cs_offset):
        raise ValueError(
            f"CS onset and offset arrays have different lengths: "
            f"{len(cs_onset)} vs {len(cs_offset)}"
        )
    
    # Check that onset < offset for each trial
    for i, (onset, offset) in enumerate(zip(cs_onset, cs_offset)):
        if onset >= offset:
            raise ValueError(
                f"Trial {i+1}: CS onset ({onset:.2f}s) >= CS offset ({offset:.2f}s)"
            )
    
    # Check for reasonable durations (CS should be <= 15s for SAA)
    durations = cs_offset - cs_onset
    max_duration = np.max(durations)
    
    if max_duration > 20:
        logger.warning(
            f"Very long CS duration detected: {max_duration:.2f}s "
            f"(expected <= 15s for SAA)"
        )
    
    # Check for negative timestamps
    if np.any(cs_onset < 0):
        logger.warning("Negative CS onset times detected")
    
    logger.debug(
        f"✓ Timestamps valid: {len(cs_onset)} trials, "
        f"durations: [{np.min(durations):.2f}, {np.max(durations):.2f}]s"
    )


def validate_trial_classification(failed_indices, successful_indices, total_trials):
    """
    Validate trial classification results.
    
    Args:
        failed_indices: List of failed trial indices
        successful_indices: List of successful trial indices
        total_trials: Total number of trials
        
    Raises:
        ValueError: If classification is invalid
    """
    n_failed = len(failed_indices)
    n_successful = len(successful_indices)
    n_classified = n_failed + n_successful
    
    # Check that all trials are classified
    if n_classified != total_trials:
        raise ValueError(
            f"Not all trials classified: {n_classified}/{total_trials}\n"
            f"Failed: {n_failed}, Successful: {n_successful}"
        )
    
    # Check for duplicates
    if len(set(failed_indices)) != n_failed:
        raise ValueError("Duplicate indices in failed trials")
    
    if len(set(successful_indices)) != n_successful:
        raise ValueError("Duplicate indices in successful trials")
    
    # Check for overlap
    overlap = set(failed_indices) & set(successful_indices)
    if overlap:
        raise ValueError(f"Trials classified as both failed and successful: {overlap}")
    
    # Check indices are valid
    all_indices = failed_indices + successful_indices
    if min(all_indices) < 0:
        raise ValueError("Negative trial index found")
    
    if max(all_indices) >= total_trials:
        raise ValueError(f"Trial index {max(all_indices)} exceeds total trials {total_trials}")
    
    logger.debug(
        f"✓ Classification valid: {n_failed} failed, {n_successful} successful "
        f"(total {total_trials})"
    )


def validate_snippet_dimensions(snippets, expected_length=None):
    """
    Validate snippet array dimensions.
    
    Args:
        snippets: 2D array (n_trials × n_timepoints)
        expected_length: Expected number of timepoints (optional)
        
    Raises:
        ValueError: If dimensions are invalid
    """
    if snippets is None or len(snippets) == 0:
        raise ValueError("Snippets array is empty")
    
    # Check 2D
    if snippets.ndim != 2:
        raise ValueError(f"Snippets must be 2D array, got {snippets.ndim}D")
    
    n_trials, n_timepoints = snippets.shape
    
    # Check consistent length
    if expected_length is not None and n_timepoints != expected_length:
        raise ValueError(
            f"Unexpected snippet length: {n_timepoints} "
            f"(expected {expected_length})"
        )
    
    # Check for NaN trials
    nan_trials = np.any(np.isnan(snippets), axis=1)
    n_nan_trials = np.sum(nan_trials)
    
    if n_nan_trials > 0:
        logger.warning(f"{n_nan_trials}/{n_trials} snippets contain NaN values")
    
    logger.debug(f"✓ Snippets valid: shape={snippets.shape}")


def validate_config(config, required_keys):
    """
    Validate configuration dictionary.
    
    Args:
        config: Configuration dictionary
        required_keys: List of required keys (can be nested, e.g., 'signal.gcamp_stream')
        
    Raises:
        ValueError: If required keys are missing
    """
    missing_keys = []
    
    for key in required_keys:
        # Handle nested keys
        keys = key.split('.')
        value = config
        
        try:
            for k in keys:
                value = value[k]
        except (KeyError, TypeError):
            missing_keys.append(key)
    
    if missing_keys:
        raise ValueError(f"Missing required config keys: {missing_keys}")
    
    logger.debug(f"✓ Config valid: all {len(required_keys)} required keys present")


def validate_file_exists(filepath, file_type='file'):
    """
    Validate that a file or directory exists.
    
    Args:
        filepath: Path to file or directory
        file_type: 'file' or 'directory'
        
    Raises:
        FileNotFoundError: If file/directory doesn't exist
    """
    filepath = Path(filepath)
    
    if not filepath.exists():
        raise FileNotFoundError(f"{file_type.capitalize()} not found: {filepath}")
    
    if file_type == 'file' and not filepath.is_file():
        raise ValueError(f"Path exists but is not a file: {filepath}")
    
    if file_type == 'directory' and not filepath.is_dir():
        raise ValueError(f"Path exists but is not a directory: {filepath}")
    
    logger.debug(f"✓ {file_type.capitalize()} exists: {filepath}")


def validate_cohort_data(cohort_data):
    """
    Validate cohort data structure.
    
    Args:
        cohort_data: Parsed cohort data dictionary
        
    Raises:
        ValueError: If cohort data is invalid
    """
    if not cohort_data:
        raise ValueError("Cohort data is empty")
    
    total_animals = 0
    
    for cohort_id, cohort_info in cohort_data.items():
        # Check structure
        if 'cohort_name' not in cohort_info:
            raise ValueError(f"Cohort {cohort_id} missing 'cohort_name'")
        
        if 'animals' not in cohort_info:
            raise ValueError(f"Cohort {cohort_id} missing 'animals'")
        
        # Check animals
        animals = cohort_info['animals']
        
        if not animals:
            logger.warning(f"Cohort {cohort_id} has no animals")
            continue
        
        # Validate each animal entry
        for animal in animals:
            required_fields = ['animal', 'sex', 'subject_id', 'group']
            
            for field in required_fields:
                if field not in animal:
                    raise ValueError(
                        f"Animal entry missing '{field}' in cohort {cohort_id}"
                    )
        
        total_animals += len(animals)
    
    logger.debug(
        f"✓ Cohort data valid: {len(cohort_data)} cohorts, "
        f"{total_animals} total animals"
    )


def validate_metrics(metrics):
    """
    Validate calculated metrics (AUC, Ymax).
    
    Args:
        metrics: Dictionary of metrics
        
    Raises:
        ValueError: If metrics are invalid
    """
    if not metrics:
        raise ValueError("Metrics dictionary is empty")
    
    # Check for required metric types
    required_types = ['auc', 'ymax']
    
    for metric_type in required_types:
        if metric_type not in metrics:
            logger.warning(f"Metric type '{metric_type}' not found in results")
    
    # Check for NaN/Inf values
    for metric_type, values in metrics.items():
        if isinstance(values, (list, np.ndarray)):
            if np.any(np.isnan(values)):
                logger.warning(f"NaN values found in {metric_type}")
            
            if np.any(np.isinf(values)):
                logger.warning(f"Inf values found in {metric_type}")
    
    logger.debug(f"✓ Metrics valid: {len(metrics)} metric types")


def validate_session_type(session_str):
    """
    Validate session type string.
    
    Args:
        session_str: Session string (e.g., 'SAA1', 'LTM1')
        
    Returns:
        bool: True if valid
        
    Raises:
        ValueError: If session type is invalid
    """
    valid_sessions = [
        'SAA1', 'SAA2', 'SAA3',
        'LTM1', 'LTM2', 'LTM28D',
        'PAVLOVIAN'
    ]
    
    session_upper = session_str.upper()
    
    if session_upper not in valid_sessions:
        logger.warning(
            f"Unusual session type: {session_str}\n"
            f"Expected one of: {valid_sessions}"
        )
    
    return True