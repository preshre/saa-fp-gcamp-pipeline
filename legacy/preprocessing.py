"""
Signal preprocessing functions for fiber photometry data
Standalone preprocessing utilities (can be used independently)
"""

import numpy as np
from scipy.signal import butter, filtfilt, savgol_filter
from scipy.optimize import curve_fit
import logging

logger = logging.getLogger(__name__)


def lowpass_filter(signal, control, fs, cutoff=4, order=2):
    """
    Apply Butterworth lowpass filter to signals.
    
    Args:
        signal: GCaMP signal array
        control: Isosbestic control signal array
        fs: Sampling frequency (Hz)
        cutoff: Cutoff frequency (Hz), default 4
        order: Filter order, default 2
        
    Returns:
        tuple: (filtered_signal, filtered_control)
    """
    # Design Butterworth filter
    nyquist = fs / 2.0
    normalized_cutoff = cutoff / nyquist
    
    if normalized_cutoff >= 1.0:
        logger.warning(f"Cutoff {cutoff}Hz >= Nyquist {nyquist}Hz, skipping filter")
        return signal, control
    
    b, a = butter(order, normalized_cutoff, btype='low')
    
    # Apply zero-phase filter
    signal_filtered = filtfilt(b, a, signal)
    control_filtered = filtfilt(b, a, control)
    
    logger.debug(f"Applied {order}th order Butterworth filter at {cutoff}Hz")
    
    return signal_filtered, control_filtered


def photobleaching_correction(signal, control, time):
    """
    Correct for photobleaching using double exponential fit.
    
    Args:
        signal: Filtered GCaMP signal
        control: Filtered control signal
        time: Time vector (seconds)
        
    Returns:
        tuple: (signal_corrected, control_corrected, signal_fit, control_fit)
    """
    def double_exponential(t, a, b, c, d, e):
        """Double exponential decay function: a*exp(-b*t) + c*exp(-d*t) + e"""
        return a * np.exp(-b * t) + c * np.exp(-d * t) + e
    
    # Initial parameter guess
    p0 = [signal[0], 0.001, signal[0], 0.0001, signal[-1]]
    
    try:
        # Fit signal
        popt_signal, _ = curve_fit(
            double_exponential, 
            time, 
            signal, 
            p0=p0, 
            maxfev=10000
        )
        signal_fit = double_exponential(time, *popt_signal)
        signal_corrected = signal - signal_fit
        
        # Fit control
        popt_control, _ = curve_fit(
            double_exponential,
            time,
            control,
            p0=p0,
            maxfev=10000
        )
        control_fit = double_exponential(time, *popt_control)
        control_corrected = control - control_fit
        
        logger.debug("Photobleaching correction: double exponential fit successful")
        
    except RuntimeError as e:
        logger.warning(f"Photobleaching fit failed: {e}, using mean subtraction")
        
        # Fallback: simple mean subtraction
        signal_corrected = signal - np.mean(signal)
        control_corrected = control - np.mean(control)
        signal_fit = np.ones_like(signal) * np.mean(signal)
        control_fit = np.ones_like(control) * np.mean(control)
    
    return signal_corrected, control_corrected, signal_fit, control_fit


def motion_correction(signal_corrected, control_corrected, signal_fit):
    """
    Correct for motion artifacts using linear regression.
    
    Returns:
        tuple: (dff, Y_dF_all, Y_fit_all)
    """
    # Linear regression: signal = slope * control + intercept
    slope, intercept = np.polyfit(control_corrected, signal_corrected, 1)
    
    # Predicted signal from control
    Y_fit_all = slope * control_corrected + intercept
    
    # Motion-corrected signal
    Y_dF_all = signal_corrected - Y_fit_all
    
    # Calculate dF/F
    dff = Y_dF_all / signal_fit * 100
    
    # Handle NaN and Inf values
    dff = np.nan_to_num(dff, nan=0.0, posinf=0.0, neginf=0.0)
    
    logger.debug(f"Motion correction: slope={slope:.4f}, intercept={intercept:.4f}")
    
    return dff, Y_dF_all, Y_fit_all  # ← RETURN 3 VALUES!


def calculate_zscore(signal):
    """
    Calculate z-score normalization of signal.
    
    Args:
        signal: Input signal (e.g., dF/F)
        
    Returns:
        numpy.ndarray: Z-scored signal
    """
    mean_val = np.mean(signal)
    std_val = np.std(signal)
    
    if std_val == 0:
        logger.warning("Standard deviation is zero, returning zeros")
        return np.zeros_like(signal)
    
    zscore = (signal - mean_val) / std_val
    
    return zscore


def remove_artifacts(signal, threshold=10, method='interpolate'):
    """
    Detect and remove large deflection artifacts.
    
    Args:
        signal: Input signal
        threshold: Z-score threshold for artifact detection
        method: 'interpolate' or 'nan' (how to handle artifacts)
        
    Returns:
        numpy.ndarray: Cleaned signal
    """
    # Calculate z-scores for artifact detection
    z = calculate_zscore(signal)
    
    # Find artifacts (absolute z-score > threshold)
    artifacts = np.abs(z) > threshold
    
    n_artifacts = np.sum(artifacts)
    
    if n_artifacts == 0:
        return signal
    
    logger.info(f"Found {n_artifacts} artifact points ({n_artifacts/len(signal)*100:.2f}%)")
    
    if method == 'interpolate':
        # Interpolate across artifacts
        indices = np.arange(len(signal))
        good_indices = indices[~artifacts]
        good_values = signal[~artifacts]
        
        if len(good_indices) < 2:
            logger.warning("Too few good points for interpolation, returning original")
            return signal
        
        signal_clean = np.interp(indices, good_indices, good_values)
        
    elif method == 'nan':
        # Set artifacts to NaN
        signal_clean = signal.copy()
        signal_clean[artifacts] = np.nan
    
    else:
        raise ValueError(f"Unknown method: {method}. Use 'interpolate' or 'nan'")
    
    return signal_clean


def apply_savgol_filter(signal, window_length=5001, polyorder=3):
    """
    Apply Savitzky-Golay filter for smoothing.
    
    Args:
        signal: Input signal
        window_length: Length of filter window (must be odd)
        polyorder: Polynomial order
        
    Returns:
        numpy.ndarray: Smoothed signal
    """
    # Ensure window length is odd
    if window_length % 2 == 0:
        window_length += 1
    
    # Ensure window length doesn't exceed signal length
    if window_length > len(signal):
        window_length = len(signal) if len(signal) % 2 == 1 else len(signal) - 1
    
    signal_smooth = savgol_filter(signal, window_length, polyorder)
    
    logger.debug(f"Applied Savitzky-Golay filter: window={window_length}, order={polyorder}")
    
    return signal_smooth


def full_preprocessing_pipeline(signal_raw, control_raw, fs, time, config=None):
    """
    Complete preprocessing pipeline combining all steps.
    
    Args:
        signal_raw: Raw GCaMP signal
        control_raw: Raw isosbestic control signal
        fs: Sampling frequency
        time: Time vector
        config: Optional configuration dict
        
    Returns:
        dict: All preprocessing outputs {
            'dff': dF/F signal,
            'zscore': z-scored signal,
            'signal_lp': lowpass filtered signal,
            'control_lp': lowpass filtered control,
            'signal_corrected': photobleaching corrected,
            'control_corrected': photobleaching corrected,
            'signal_fit': fitted signal,
            'control_fit': fitted control
        }
    """
    logger.info("Starting preprocessing pipeline...")
    
    # Default config
    if config is None:
        config = {'lowpass_filter_hz': 4}
    
    cutoff = config.get('lowpass_filter_hz', 4)
    
    # Step 1: Lowpass filter
    logger.debug("  Step 1/5: Lowpass filtering")
    signal_lp, control_lp = lowpass_filter(signal_raw, control_raw, fs, cutoff)
    
    # Step 2: Photobleaching correction
    logger.debug("  Step 2/5: Photobleaching correction")
    signal_corr, control_corr, signal_fit, control_fit = photobleaching_correction(
        signal_lp, control_lp, time
    )
    
    # Step 3: Motion correction
    logger.debug("  Step 3/5: Motion correction")
    dff = motion_correction(signal_corr, control_corr, signal_fit)
    
    # Step 4: Z-score
    logger.debug("  Step 4/5: Z-score normalization")
    zscore = calculate_zscore(dff)
    
    # Step 5: Artifact removal
    logger.debug("  Step 5/5: Artifact removal")
    dff_clean = remove_artifacts(dff, threshold=10)
    
    logger.info("Preprocessing complete")
    
    return {
        'dff': dff_clean,
        'zscore': zscore,
        'signal_lp': signal_lp,
        'control_lp': control_lp,
        'signal_corrected': signal_corr,
        'control_corrected': control_corr,
        'signal_fit': signal_fit,
        'control_fit': control_fit
    }


def normalize_to_baseline(signal, baseline_start, baseline_end, fs):
    """
    Normalize signal to a baseline period.
    
    Args:
        signal: Input signal
        baseline_start: Baseline start time (seconds)
        baseline_end: Baseline end time (seconds)
        fs: Sampling frequency
        
    Returns:
        numpy.ndarray: Baseline-normalized signal
    """
    # Convert times to indices
    start_idx = int(baseline_start * fs)
    end_idx = int(baseline_end * fs)
    
    # Ensure valid indices
    start_idx = max(0, start_idx)
    end_idx = min(len(signal), end_idx)
    
    # Calculate baseline mean
    baseline_mean = np.mean(signal[start_idx:end_idx])
    
    if baseline_mean == 0:
        logger.warning("Baseline mean is zero, returning original signal")
        return signal
    
    # Normalize
    signal_normalized = (signal - baseline_mean) / baseline_mean * 100
    
    return signal_normalized