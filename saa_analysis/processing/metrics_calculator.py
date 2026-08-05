"""
Metrics calculator for SAA fiber photometry analysis
Calculates AUC, Ymax, and other metrics for snippets and sub-epochs
"""

import numpy as np
try:
    from scipy.integrate import trapz
except ImportError:
    from scipy.integrate import trapezoid as trapz
import logging


class MetricsCalculator:
    """
    Calculate metrics (AUC, Ymax) for fiber photometry snippets.
    Handles sub-epoch calculations for Excel output.
    """
    
    def __init__(self, fs):
        """
        Initialize metrics calculator.
        
        Args:
            fs: Sampling frequency (Hz)
        """
        self.fs = fs
        self.logger = logging.getLogger(self.__class__.__name__)
    
    def calculate_auc(self, signal, time=None):
        """
        Calculate area under curve (AUC) using trapezoidal integration.
        
        Args:
            signal: 1D signal array
            time: Optional time vector (if None, uses sample indices)
            
        Returns:
            float: AUC value
        """
        if time is None:
            # Use sample indices (normalized by sampling rate)
            auc = trapz(signal) / self.fs
        else:
            # Use actual time vector
            auc = trapz(signal, time)
        
        return auc
    
    def calculate_ymax(self, signal):
        """
        Calculate maximum value (Ymax) in signal.
        
        Args:
            signal: 1D signal array
            
        Returns:
            float: Maximum value
        """
        return np.max(signal)
    
    def calculate_ymin(self, signal):
        """
        Calculate minimum value in signal.
        
        Args:
            signal: 1D signal array
            
        Returns:
            float: Minimum value
        """
        return np.min(signal)
    
    def calculate_mean(self, signal):
        """
        Calculate mean value of signal.
        
        Args:
            signal: 1D signal array
            
        Returns:
            float: Mean value
        """
        return np.mean(signal)
    
    def calculate_sub_epoch_metrics(self, signal, time, sub_epoch_duration=5):
        """
        Calculate metrics for sub-epochs (5s intervals).
        
        Args:
            signal: 1D signal array
            time: Time vector (seconds)
            sub_epoch_duration: Duration of each sub-epoch (seconds)
            
        Returns:
            dict: Metrics for each sub-epoch {
                'sub_epoch_1': {'auc': ..., 'ymax': ...},
                'sub_epoch_2': {...},
                'sub_epoch_3': {...}
            }
        """
        # Determine number of sub-epochs
        total_duration = time[-1] - time[0]
        n_sub_epochs = int(np.ceil(total_duration / sub_epoch_duration))
        
        metrics = {}
        
        for i in range(n_sub_epochs):
            start_time = time[0] + i * sub_epoch_duration
            end_time = start_time + sub_epoch_duration
            
            # Get indices for this sub-epoch
            mask = (time >= start_time) & (time < end_time)
            
            if not np.any(mask):
                # No data in this sub-epoch
                metrics[f'sub_epoch_{i+1}'] = {
                    'auc': np.nan,
                    'ymax': np.nan
                }
                continue
            
            sub_signal = signal[mask]
            sub_time = time[mask]
            
            # Calculate metrics
            metrics[f'sub_epoch_{i+1}'] = {
                'auc': self.calculate_auc(sub_signal, sub_time),
                'ymax': self.calculate_ymax(sub_signal)
            }
        
        return metrics
    
    def calculate_epoch_metrics(self, signal, time, epoch_name):
        """
        Calculate metrics for an entire epoch (15s).
        
        Args:
            signal: 1D signal array
            time: Time vector
            epoch_name: Name of epoch (e.g., 'Pre-CS', 'CS', 'Post-CS')
            
        Returns:
            dict: Epoch metrics {
                'auc_15s': float,
                'ymax_15s': float,
                'mean': float
            }
        """
        return {
            'auc_15s': self.calculate_auc(signal, time),
            'ymax_15s': self.calculate_ymax(signal),
            'mean': self.calculate_mean(signal)
        }
    
    def calculate_trial_metrics(self, snippet, snippet_time, trial_type='failed', cs_duration=None):
        """
        Calculate all metrics for a single trial.
        
        Args:
            snippet: 1D signal snippet for one trial
            snippet_time: Time vector for snippet
            trial_type: 'failed' or 'successful'
            cs_duration: CS duration (for successful trials, marks when AR happened)
            
        Returns:
            dict: Complete metrics for trial organized by epoch
        """
        metrics = {}
        
        if trial_type == 'failed':
            # Failed trials: Pre-CS, CS, Post-CS (all 15s each, fixed positions)
            epochs = {
                'Pre-CS': (-15, 0),
                'CS': (0, 15),
                'Post-CS': (15, 30)
            }
            
            for epoch_name, (start, end) in epochs.items():
                # Extract epoch data
                mask = (snippet_time >= start) & (snippet_time < end)
                epoch_signal = snippet[mask]
                epoch_time = snippet_time[mask]
                
                # Calculate sub-epoch metrics (5s intervals)
                sub_metrics = self.calculate_sub_epoch_metrics(epoch_signal, epoch_time, sub_epoch_duration=5)
                
                # Calculate epoch metrics (15s total)
                epoch_metrics = self.calculate_epoch_metrics(epoch_signal, epoch_time, epoch_name)
                
                metrics[epoch_name] = {
                    'sub_epochs': sub_metrics,
                    'epoch_total': epoch_metrics
                }
        
        else:  # successful
            # Successful trials have different structure:
            # - Pre-CS: -15 to 0 (fixed)
            # - CS: 0 to 15 (fixed structure, but sub-epochs after AR are NA)
            # - Post-CS: AR to AR+15 (VARIABLE start based on when shuttling happened)
            
            if cs_duration is None:
                raise ValueError("cs_duration required for successful trials")
            
            # Pre-CS epoch (fixed: -15 to 0)
            pre_cs_mask = (snippet_time >= -15) & (snippet_time < 0)
            pre_cs_signal = snippet[pre_cs_mask]
            pre_cs_time = snippet_time[pre_cs_mask]
            
            pre_cs_sub_metrics = self.calculate_sub_epoch_metrics(pre_cs_signal, pre_cs_time, sub_epoch_duration=5)
            pre_cs_epoch_metrics = self.calculate_epoch_metrics(pre_cs_signal, pre_cs_time, 'Pre-CS')
            
            metrics['Pre-CS'] = {
                'sub_epochs': pre_cs_sub_metrics,
                'epoch_total': pre_cs_epoch_metrics
            }
            
            # CS epoch (fixed structure 0-15s, but mark sub-epochs after AR as NA)
            cs_mask = (snippet_time >= 0) & (snippet_time < 15)
            cs_signal = snippet[cs_mask]
            cs_time = snippet_time[cs_mask]
            
            cs_sub_metrics = self.calculate_sub_epoch_metrics(cs_signal, cs_time, sub_epoch_duration=5)
            
            # Mark sub-epochs after shuttling as NA
            for sub_epoch_num in range(1, 4):
                sub_key = f'sub_epoch_{sub_epoch_num}'
                if sub_key in cs_sub_metrics:
                    sub_epoch_start = (sub_epoch_num - 1) * 5  # 0, 5, 10
                    
                    # If this sub-epoch starts at or after AR time, mark as NA
                    if sub_epoch_start >= cs_duration:
                        cs_sub_metrics[sub_key]['auc'] = np.nan
                        cs_sub_metrics[sub_key]['ymax'] = np.nan
            
            cs_epoch_metrics = self.calculate_epoch_metrics(cs_signal, cs_time, 'CS')
            
            metrics['CS'] = {
                'sub_epochs': cs_sub_metrics,
                'epoch_total': cs_epoch_metrics
            }
            
            # Post-CS epoch (VARIABLE: starts at cs_duration, goes for 15s)
            # This is the key difference from failed trials!
            post_cs_start = cs_duration
            post_cs_end = cs_duration + 15
            
            post_cs_mask = (snippet_time >= post_cs_start) & (snippet_time < post_cs_end)
            post_cs_signal = snippet[post_cs_mask]
            post_cs_time = snippet_time[post_cs_mask]
            
            # Recalibrate time to start at 0 for sub-epoch calculation
            post_cs_time_relative = post_cs_time - post_cs_start
            
            post_cs_sub_metrics = self.calculate_sub_epoch_metrics(
                post_cs_signal, 
                post_cs_time_relative,  # Time relative to AR (0 to 15)
                sub_epoch_duration=5
            )
            post_cs_epoch_metrics = self.calculate_epoch_metrics(post_cs_signal, post_cs_time_relative, 'Post-CS')
            
            metrics['Post-CS'] = {
                'sub_epochs': post_cs_sub_metrics,
                'epoch_total': post_cs_epoch_metrics
            }
        
        return metrics
    
    def calculate_all_trials_metrics(self, snippets, snippet_time, trial_type='failed', cs_durations=None):
        """
        Calculate metrics for all trials.
        
        Args:
            snippets: 2D array (n_trials × n_timepoints)
            snippet_time: Time vector
            trial_type: 'failed' or 'successful'
            cs_durations: Array of CS durations for each trial (for successful trials only)
            
        Returns:
            list: List of metrics dicts, one per trial
        """
        all_metrics = []
        
        for i, snippet in enumerate(snippets):
            cs_duration = cs_durations[i] if cs_durations is not None else None
            trial_metrics = self.calculate_trial_metrics(snippet, snippet_time, trial_type, cs_duration)
            all_metrics.append(trial_metrics)
        
        return all_metrics
    
    def calculate_ymin_post_ar(self, snippet, snippet_time, cs_duration):
        """
        Calculate Y-min (minimum value) in the 5-second post-AR window.
        
        For successful trials only - extracts minimum value in [AR, AR+5s].
        
        Args:
            snippet: 1D signal snippet for one trial
            snippet_time: Time vector for snippet  
            cs_duration: When AR occurred (seconds into trial)
            
        Returns:
            float: Minimum value in 5s post-AR window, or NaN if no data
        """
        # Post-AR window: from AR time to AR+5s
        post_ar_start = cs_duration
        post_ar_end = cs_duration + 5.0
        
        # Extract window
        mask = (snippet_time >= post_ar_start) & (snippet_time < post_ar_end)
        
        if not np.any(mask):
            return np.nan
        
        post_ar_signal = snippet[mask]
        
        return self.calculate_ymin(post_ar_signal)
    
    def calculate_average_metrics(self, all_trial_metrics):
        """
        Calculate average metrics across all trials.
        
        Args:
            all_trial_metrics: List of metrics dicts from calculate_all_trials_metrics
            
        Returns:
            dict: Average metrics across trials
        """
        if not all_trial_metrics:
            return {}
        
        # Get epoch names from first trial
        epoch_names = list(all_trial_metrics[0].keys())
        
        avg_metrics = {}
        
        for epoch_name in epoch_names:
            # Get sub-epoch names
            sub_epoch_names = list(all_trial_metrics[0][epoch_name]['sub_epochs'].keys())
            
            avg_sub_epochs = {}
            for sub_name in sub_epoch_names:
                # Collect values across trials
                auc_values = []
                ymax_values = []
                
                for trial_metrics in all_trial_metrics:
                    sub_data = trial_metrics[epoch_name]['sub_epochs'][sub_name]
                    if not np.isnan(sub_data['auc']):
                        auc_values.append(sub_data['auc'])
                    if not np.isnan(sub_data['ymax']):
                        ymax_values.append(sub_data['ymax'])
                
                # Calculate averages
                avg_sub_epochs[sub_name] = {
                    'auc': np.mean(auc_values) if auc_values else np.nan,
                    'ymax': np.mean(ymax_values) if ymax_values else np.nan
                }
            
            # Epoch totals
            auc_15s_values = [t[epoch_name]['epoch_total']['auc_15s'] for t in all_trial_metrics]
            ymax_15s_values = [t[epoch_name]['epoch_total']['ymax_15s'] for t in all_trial_metrics]
            
            avg_metrics[epoch_name] = {
                'sub_epochs': avg_sub_epochs,
                'epoch_total': {
                    'auc_15s': np.mean(auc_15s_values),
                    'ymax_15s': np.mean(ymax_15s_values)
                }
            }
        
        return avg_metrics
    
    def format_for_excel_output(self, all_trial_metrics, trial_classifications):
        """
        Format metrics for Excel output matching template structure.
        
        Args:
            all_trial_metrics: List of metrics dicts
            trial_classifications: List of trial classification results
            
        Returns:
            dict: Formatted data ready for Excel writing {
                'trial_data': [...],  # Data for each trial
                'averages': {...}  # Average across trials
            }
        """
        # This will be used by excel_writer.py to fill the templates
        # organized by trial number (chronological order)
        
        formatted = {
            'trial_data': [],
            'averages': self.calculate_average_metrics(all_trial_metrics)
        }
        
        for i, (trial_metrics, classification) in enumerate(zip(all_trial_metrics, trial_classifications)):
            formatted['trial_data'].append({
                'trial_number': i + 1,
                'trial_type': classification['type'],
                'cs_duration': classification['duration'],
                'metrics': trial_metrics
            })
        
        return formatted