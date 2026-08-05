"""
Trial classification for SAA experiments
Classifies trials as failed or successful based on CS duration
"""

import numpy as np
import logging


class TrialClassifier:
    """
    Classify SAA trials as failed or successful.
    
    Rules:
    - Failed trial: CS duration >= threshold (mouse didn't shuttle, got shock)
    - Successful trial: CS duration < threshold (mouse shuttled, avoided shock)
    """
    
    def __init__(self, threshold_sec=14.9):
        """
        Initialize classifier.
        
        Args:
            threshold_sec: CS duration threshold (default 14.9s)
        """
        self.threshold = threshold_sec
        self.logger = logging.getLogger(self.__class__.__name__)
    
    def classify_trial(self, cs_onset, cs_offset):
        """
        Classify a single trial.
        
        Args:
            cs_onset: CS onset time (seconds)
            cs_offset: CS offset time (seconds)
            
        Returns:
            dict: {
                'type': 'failed' or 'successful',
                'duration': float (CS duration in seconds),
                'ar_time': float or None (AR time for successful trials)
            }
        """
        duration = cs_offset - cs_onset
        
        if duration >= self.threshold:
            # Failed trial
            return {
                'type': 'failed',
                'duration': duration,
                'ar_time': None
            }
        else:
            # Successful trial - mouse shuttled at CS offset
            return {
                'type': 'successful',
                'duration': duration,
                'ar_time': cs_offset  # AR time = when mouse shuttled = CS offset
            }
    
    def classify_all_trials(self, cs_onset_times, cs_offset_times):
        """
        Classify all trials in a session.
        
        Args:
            cs_onset_times: Array of CS onset times
            cs_offset_times: Array of CS offset times
            
        Returns:
            dict: {
                'failed_indices': list of failed trial indices,
                'successful_indices': list of successful trial indices,
                'ar_times': array of AR times for successful trials,
                'classifications': list of classification dicts
            }
        """
        if len(cs_onset_times) != len(cs_offset_times):
            raise ValueError(
                f"CS onset and offset arrays must have same length. "
                f"Got {len(cs_onset_times)} onsets and {len(cs_offset_times)} offsets"
            )
        
        failed_indices = []
        successful_indices = []
        ar_times = []
        classifications = []
        
        for i, (onset, offset) in enumerate(zip(cs_onset_times, cs_offset_times)):
            result = self.classify_trial(onset, offset)
            classifications.append(result)
            
            if result['type'] == 'failed':
                failed_indices.append(i)
                self.logger.debug(
                    f"Trial {i+1}: FAILED (duration={result['duration']:.2f}s)"
                )
            else:
                successful_indices.append(i)
                ar_times.append(result['ar_time'])
                self.logger.debug(
                    f"Trial {i+1}: SUCCESSFUL (shuttled at {result['duration']:.2f}s)"
                )
        
        self.logger.info(
            f"Classification complete: {len(failed_indices)} failed, "
            f"{len(successful_indices)} successful trials"
        )
        
        return {
            'failed_indices': failed_indices,
            'successful_indices': successful_indices,
            'ar_times': np.array(ar_times),
            'classifications': classifications
        }
    
    def get_trial_type_mask(self, cs_onset_times, cs_offset_times):
        """
        Get boolean masks for failed and successful trials.
        
        Args:
            cs_onset_times: Array of CS onset times
            cs_offset_times: Array of CS offset times
            
        Returns:
            tuple: (failed_mask, successful_mask) - boolean arrays
        """
        n_trials = len(cs_onset_times)
        failed_mask = np.zeros(n_trials, dtype=bool)
        successful_mask = np.zeros(n_trials, dtype=bool)
        
        for i, (onset, offset) in enumerate(zip(cs_onset_times, cs_offset_times)):
            duration = offset - onset
            
            if duration >= self.threshold:
                failed_mask[i] = True
            else:
                successful_mask[i] = True
        
        return failed_mask, successful_mask