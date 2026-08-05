"""
Base Mouse class for fiber photometry preprocessing
Contains all signal preprocessing methods (protocol-agnostic)
UPDATED: Added Savitzky-Golay filter application after z-score
"""

import numpy as np
from scipy.signal import butter, filtfilt, savgol_filter
from scipy.optimize import curve_fit
import logging
from abc import ABC, abstractmethod


class BaseMouse(ABC):
    """
    Base class for fiber photometry analysis.
    Contains all preprocessing methods that work for any protocol (PTC, SAA, etc.)
    """
    
    def __init__(self):
        """Initialize base mouse."""
        self.logger = logging.getLogger(self.__class__.__name__)
        
        # Data attributes
        self.signal_raw = None
        self.control_raw = None
        self.signal_lp = None
        self.control_lp = None
        self.signal_corrected = None
        self.control_corrected = None
        self.dff = None
        self.zscore = None
        self.savgol_zscore = None       # Savgol filtered z-score (5000 frames) - for snippets
        self.savgol_zscore_1000 = None  # Savgol filtered z-score (1000 frames) - for whole session plots
        self.time = None
        self.fs = None
    
    @abstractmethod
    def load_data(self):
        """Protocol-specific data loading - must be implemented by subclass."""
        pass
    
    @abstractmethod
    def extract_timestamps(self):
        """Protocol-specific timestamp extraction - must be implemented by subclass."""
        pass
    
    def preprocess_signals(self, cutoff_hz=4):
        """
        Complete preprocessing pipeline.
        
        Args:
            cutoff_hz: Lowpass filter cutoff frequency (default 4Hz)
            
        Returns:
            dict with all preprocessing results
        """
        self.logger.info("Starting signal preprocessing...")
        
        # Step 1: Lowpass filter
        self.logger.debug("  Step 1/6: Lowpass filtering (4Hz Butterworth)")
        self.signal_lp, self.control_lp = self._lowpass_filter(
            self.signal_raw, self.control_raw, self.fs, cutoff_hz
        )
        
        # Step 2: Photobleaching correction
        self.logger.debug("  Step 2/6: Photobleaching correction (double exponential)")
        self.signal_corrected, self.control_corrected, signal_fit, control_fit = \
            self._photobleaching_correction(self.signal_lp, self.control_lp, self.time)
        
        # Step 3: Motion correction
        self.logger.debug("  Step 3/6: Motion correction (linear regression)")
        self.dff = self._motion_correction(
            self.signal_corrected, self.control_corrected, signal_fit
        )
        
        # Step 4: Remove large deflection artifacts (moved ahead of z-scoring —
        # previously this ran last and its cleaned dff was discarded, so artifact
        # removal never reached zscore/savgol_zscore, the signals every PETH/AUC/
        # heatmap downstream actually reads. Now the cleaned dff is what gets
        # z-scored, so artifact removal is no longer a no-op.)
        self.logger.debug("  Step 4/6: Artifact removal")
        self.dff = self._remove_artifacts(self.dff)
        
        # Step 5: Z-score normalization
        self.logger.debug("  Step 5/6: Z-score normalization")
        self.zscore = self._calculate_zscore(self.dff)
        
        # Step 6: Apply Savitzky-Golay filter
        self.logger.debug("  Step 6/6: Savitzky-Golay smoothing")
        # window_length=1001 frames (~0.98s at ~1017Hz, half-window ~0.49s).
        # Provides light smoothing for clean PETH traces.
        # Note: max possible peak smear is ~0.49s — any pre-AR activity closer than
        # that to t=0 should be interpreted with caution as it may be filter artifact.
        # savgol_zscore and savgol_zscore_1000 are currently computed with the same
        # window (1001) — the original intent of a heavier/lighter smoothing split
        # between them was never wired up; both attributes are kept for downstream
        # API compatibility but are presently identical.
        self.savgol_zscore = self._apply_savgol_filter(self.zscore, window_length=1001)
        self.savgol_zscore_1000 = self._apply_savgol_filter(self.zscore, window_length=1001)
        
        self.logger.info("Preprocessing complete")
        
        return {
            'dff': self.dff,
            'zscore': self.zscore,
            'savgol_zscore': self.savgol_zscore,
            'savgol_zscore_1000': self.savgol_zscore_1000,
            'signal_lp': self.signal_lp,
            'control_lp': self.control_lp
        }
    
    def _lowpass_filter(self, signal, control, fs, cutoff=4):
        """
        Apply Butterworth lowpass filter.
        
        Args:
            signal: GCaMP signal
            control: Isosbestic control
            fs: Sampling frequency
            cutoff: Cutoff frequency (Hz)
            
        Returns:
            Filtered signal and control
        """
        # Design 2nd order Butterworth filter
        nyquist = fs / 2.0
        normalized_cutoff = cutoff / nyquist
        b, a = butter(2, normalized_cutoff, btype='low')
        
        # Apply filter (zero-phase)
        signal_filtered = filtfilt(b, a, signal)
        control_filtered = filtfilt(b, a, control)
        
        return signal_filtered, control_filtered
    
    def _photobleaching_correction(self, signal, control, time):
        """
        Correct photobleaching using double exponential fit.
        
        Args:
            signal: Filtered signal
            control: Filtered control
            time: Time vector
            
        Returns:
            Corrected signal, corrected control, fitted signal, fitted control
        """
        def double_exponential(t, a, b, c, d, e):
            """Double exponential decay function."""
            return a * np.exp(-b * t) + c * np.exp(-d * t) + e
        
        # Initial parameters
        p0 = [signal[0], 0.001, signal[0], 0.0001, signal[-1]]
        
        try:
            # Fit signal
            popt_sig, _ = curve_fit(
                double_exponential, time, signal, 
                p0=p0, maxfev=10000
            )
            signal_fit = double_exponential(time, *popt_sig)
            signal_corrected = signal - signal_fit
            
            # Fit control
            popt_ctrl, _ = curve_fit(
                double_exponential, time, control,
                p0=p0, maxfev=10000
            )
            control_fit = double_exponential(time, *popt_ctrl)
            control_corrected = control - control_fit
            
        except RuntimeError as e:
            self.logger.warning(f"Photobleaching fit failed: {e}, using original signals")
            signal_corrected = signal - np.mean(signal)
            control_corrected = control - np.mean(control)
            signal_fit = np.ones_like(signal) * np.mean(signal)
            control_fit = np.ones_like(control) * np.mean(control)
        
        return signal_corrected, control_corrected, signal_fit, control_fit
    
    def _motion_correction(self, signal_corrected, control_corrected, signal_fit):
        """
        Correct motion artifacts using linear regression.
        
        Args:
            signal_corrected: Photobleaching-corrected signal
            control_corrected: Photobleaching-corrected control
            signal_fit: Fitted signal from photobleaching step
            
        Returns:
            dF/F signal
        """
        # Linear regression: signal = slope * control + intercept
        slope, intercept = np.polyfit(control_corrected, signal_corrected, 1)
        
        # Predicted signal from control
        predicted = slope * control_corrected + intercept
        
        # Calculate dF/F
        # dF/F = (signal - predicted) / baseline * 100
        dff = (signal_corrected - predicted) / signal_fit * 100
        
        # Handle NaN and Inf
        dff = np.nan_to_num(dff, nan=0.0, posinf=0.0, neginf=0.0)
        
        return dff
    
    def _calculate_zscore(self, dff):
        """
        Calculate z-score normalization.
        
        Args:
            dff: dF/F signal
            
        Returns:
            Z-scored signal
        """
        mean_dff = np.mean(dff)
        std_dff = np.std(dff)
        
        if std_dff == 0:
            self.logger.warning("Standard deviation is zero, returning zeros")
            return np.zeros_like(dff)
        
        zscore = (dff - mean_dff) / std_dff
        return zscore
    
    def _apply_savgol_filter(self, signal, window_length=5001, polyorder=3):
        """
        Apply Savitzky-Golay filter for smoothing (NEW!).
        
        This filter smooths the data while preserving important features like peaks.
        Applied AFTER z-score calculation.
        
        Args:
            signal: Input signal (typically z-score)
            window_length: Length of filter window (must be odd), default 5001
            polyorder: Polynomial order, default 3
            
        Returns:
            Smoothed signal
        """
        # Ensure window length is odd
        if window_length % 2 == 0:
            window_length += 1
        
        # Ensure window length doesn't exceed signal length
        if window_length > len(signal):
            window_length = len(signal) if len(signal) % 2 == 1 else len(signal) - 1
            self.logger.warning(f"Window length reduced to {window_length} (signal length)")
        
        # Ensure minimum window length
        if window_length < polyorder + 2:
            window_length = polyorder + 3
            if window_length % 2 == 0:
                window_length += 1
            self.logger.warning(f"Window length increased to {window_length} (minimum for polyorder)")
        
        try:
            signal_smooth = savgol_filter(signal, window_length, polyorder)
            self.logger.debug(f"Applied Savgol filter: window={window_length}, polyorder={polyorder}")
            return signal_smooth
        except Exception as e:
            self.logger.error(f"Savgol filter failed: {e}, returning original signal")
            return signal
    
    def _remove_artifacts(self, dff, threshold=10):
        """
        Remove large deflection artifacts by interpolation.
        
        Args:
            dff: dF/F signal
            threshold: Z-score threshold for artifact detection
            
        Returns:
            Cleaned dF/F signal
        """
        # Calculate z-scores
        z = self._calculate_zscore(dff)
        
        # Find artifacts (absolute z-score > threshold)
        artifacts = np.abs(z) > threshold
        
        if np.any(artifacts):
            n_artifacts = np.sum(artifacts)
            self.logger.info(f"Found {n_artifacts} artifact points ({n_artifacts/len(dff)*100:.2f}%), interpolating...")
            
            # Interpolate across artifacts
            indices = np.arange(len(dff))
            good_indices = indices[~artifacts]
            good_values = dff[~artifacts]
            
            if len(good_indices) < 2:
                self.logger.warning("Too few good points, skipping artifact removal")
                return dff
            
            dff_clean = np.interp(indices, good_indices, good_values)
            return dff_clean
        
        return dff
    
    def extract_snippet(self, signal, trigger_times, pre_time, post_time):
        """
        Extract signal snippets around trigger times.
        
        Args:
            signal: Full signal (dF/F or z-score)
            trigger_times: Array of trigger times (seconds)
            pre_time: Time before trigger (seconds)
            post_time: Time after trigger (seconds)
            
        Returns:
            snippets: 2D array (n_trials × n_timepoints)
            snippet_time: Time vector for snippets
        """
        # Calculate indices
        pre_idx = int(pre_time * self.fs)
        post_idx = int(post_time * self.fs)
        snippet_length = pre_idx + post_idx
        
        snippets = []
        
        for trigger_time in trigger_times:
            # Convert time to index
            trigger_idx = int(trigger_time * self.fs)
            
            # Extract snippet
            start_idx = trigger_idx - pre_idx
            end_idx = trigger_idx + post_idx
            
            # Check bounds
            if start_idx < 0 or end_idx > len(signal):
                self.logger.warning(f"Snippet at {trigger_time}s out of bounds, skipping")
                continue
            
            snippet = signal[start_idx:end_idx]
            
            # Ensure correct length
            if len(snippet) == snippet_length:
                snippets.append(snippet)
            else:
                self.logger.warning(f"Snippet length mismatch at {trigger_time}s, skipping")
        
        if not snippets:
            return np.array([]), np.array([])
        
        snippets = np.array(snippets)
        snippet_time = np.linspace(-pre_time, post_time, snippet_length)
        
        return snippets, snippet_time