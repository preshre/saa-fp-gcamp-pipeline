"""
Post-AR Shuttle Extractor
Matches fiber photometry successful trials with behavioral CSV data
to extract post-AR shuttling timestamps
"""

import numpy as np
import logging
from pathlib import Path
from ..ingest.behavioral_csv_parser import BehavioralCSVParser


class PostARShuttleExtractor:
    """
    Extract post-AR shuttling data for successful trials.
    
    Matches FibPho AR times with behavioral CSV AR times,
    then extracts shuttling events in 15s post-AR window.
    """
    
    def __init__(self, behavior_data_root):
        """
        Initialize shuttle extractor.
        
        Args:
            behavior_data_root: Root path to behavioral data folder
                               (PL_SIStag.TSC.GCaMP SAA_gs Behavior/)
        """
        self.behavior_data_root = Path(behavior_data_root)
        self.parser = BehavioralCSVParser()
        self.logger = logging.getLogger(self.__class__.__name__)
        
        self.ar_tolerance = 0.5  # ±0.5 second tolerance for AR matching
    
    def find_behavioral_csv(self, mouse_id, session):
        """
        Find behavioral CSV file for given mouse and session.
        
        Searches through cohort folder structure:
        behavior_root/
          └── [cohort_folder]/
              └── [session]/
                  └── csv files/
                      └── *_[mouse_id].csv
        
        Args:
            mouse_id: Mouse ID (e.g., "C410", "B712")
            session: Session name (e.g., "SAA1", "SAA2")
            
        Returns:
            Path to CSV file or None if not found
        """
        try:
            # Search all cohort folders
            for cohort_folder in self.behavior_data_root.iterdir():
                if not cohort_folder.is_dir():
                    continue
                
                # Skip the cohorts info Excel file
                if cohort_folder.suffix == '.xlsx':
                    continue
                
                # Look for session folder
                session_folder = cohort_folder / session / 'csv files'
                
                if not session_folder.exists():
                    continue
                
                # Look for mouse CSV file
                # Format: YYYY_MM_DD__HH_MM_SS_MOUSEID.csv
                csv_files = list(session_folder.glob(f'*_{mouse_id}.csv'))
                
                if csv_files:
                    csv_path = csv_files[0]
                    self.logger.debug(f"Found behavioral CSV: {csv_path}")
                    return csv_path
            
            self.logger.warning(
                f"Behavioral CSV not found for {mouse_id} - {session} "
                f"in {self.behavior_data_root}"
            )
            return None
            
        except Exception as e:
            self.logger.error(f"Error finding behavioral CSV: {e}")
            return None
    
    def match_ar_times(self, fibpho_ar_times, behavior_ar_times):
        """
        Match FibPho AR times with behavioral AR times.
        
        Uses tolerance to account for small timing differences between systems.
        
        Args:
            fibpho_ar_times: List of AR times from fiber photometry
            behavior_ar_times: List of AR times from behavioral CSV
            
        Returns:
            dict: Mapping {fibpho_ar_idx: behavior_ar_time}
        """
        matches = {}
        
        for i, fibpho_ar in enumerate(fibpho_ar_times):
            # Find closest behavioral AR time
            if not behavior_ar_times:
                continue
            
            diffs = [abs(fibpho_ar - beh_ar) for beh_ar in behavior_ar_times]
            min_diff_idx = np.argmin(diffs)
            min_diff = diffs[min_diff_idx]
            
            if min_diff <= self.ar_tolerance:
                matches[i] = behavior_ar_times[min_diff_idx]
                self.logger.debug(
                    f"Matched FibPho AR #{i} ({fibpho_ar:.1f}s) with "
                    f"behavioral AR ({behavior_ar_times[min_diff_idx]:.1f}s), "
                    f"diff={min_diff:.2f}s"
                )
            else:
                self.logger.warning(
                    f"FibPho AR #{i} ({fibpho_ar:.1f}s) has no close behavioral match "
                    f"(closest: {behavior_ar_times[min_diff_idx]:.1f}s, "
                    f"diff={min_diff:.2f}s > {self.ar_tolerance}s)"
                )
        
        return matches
    
    def extract_shuttles_for_session(self, mouse_id, session, 
                                     successful_trial_indices, ar_times, 
                                     all_trial_classifications):
        """
        Extract post-AR shuttles for all successful trials in a session.
        
        Args:
            mouse_id: Mouse ID
            session: Session name
            successful_trial_indices: Indices of successful trials (0-based)
            ar_times: AR times from FibPho for successful trials
            all_trial_classifications: Classifications for ALL trials
            
        Returns:
            dict: {
                'trial_numbers': [2, 3, 5, ...],  # Actual trial numbers (1-based)
                'cs_times': [120.5, 180.3, ...],  # Will be None (filled later)
                'ar_times': [128.5, 188.7, ...],  # AR times
                'shuttles': [[130, 132], [], [250], ...],  # Shuttle times per trial
                'shuttle_counts': [2, 0, 1, ...]  # Count per trial
            }
        """
        # Find behavioral CSV
        csv_path = self.find_behavioral_csv(mouse_id, session)
        
        if csv_path is None:
            self.logger.warning(
                f"No behavioral data for {mouse_id} - {session}, "
                f"skipping shuttling analysis"
            )
            return None
        
        # Parse CSV
        df = self.parser.parse_csv(csv_path)
        if df is None:
            return None
        
        # Extract behavioral AR times
        behavior_ar_times = self.parser.find_ar_times(df)
        
        if not behavior_ar_times:
            self.logger.warning(f"No AR times found in {csv_path}")
            return None
        
        # Match FibPho AR times with behavioral AR times
        ar_matches = self.match_ar_times(ar_times, behavior_ar_times)
        
        # Extract shuttles for each successful trial
        trial_numbers = []
        matched_ar_times = []
        shuttles_per_trial = []
        
        for trial_idx_in_successful, fibpho_ar in zip(
            range(len(successful_trial_indices)), ar_times
        ):
            # Get actual trial number (1-based)
            actual_trial_idx = successful_trial_indices[trial_idx_in_successful]
            actual_trial_number = actual_trial_idx + 1  # Convert to 1-based
            
            trial_numbers.append(actual_trial_number)
            
            # Check if we have a behavioral match for this AR
            if trial_idx_in_successful not in ar_matches:
                self.logger.debug(
                    f"Trial #{actual_trial_number}: No behavioral match, "
                    f"no shuttles recorded"
                )
                matched_ar_times.append(fibpho_ar)
                shuttles_per_trial.append([])
                continue
            
            # Get matched behavioral AR time
            behavior_ar = ar_matches[trial_idx_in_successful]
            matched_ar_times.append(behavior_ar)
            
            # Extract post-AR shuttles
            shuttles = self.parser.find_post_ar_shuttles(df, behavior_ar)
            shuttles_per_trial.append(shuttles)
            
            self.logger.debug(
                f"Trial #{actual_trial_number}: AR={behavior_ar:.1f}s, "
                f"{len(shuttles)} shuttles: {shuttles}"
            )
        
        # Calculate counts
        shuttle_counts = [len(s) for s in shuttles_per_trial]
        
        result = {
            'trial_numbers': trial_numbers,
            'cs_times': [None] * len(trial_numbers),  # Will be filled from FibPho
            'ar_times': matched_ar_times,
            'shuttles': shuttles_per_trial,
            'shuttle_counts': shuttle_counts
        }
        
        self.logger.info(
            f"{mouse_id} - {session}: Extracted shuttles for {len(trial_numbers)} trials, "
            f"total shuttles: {sum(shuttle_counts)}"
        )
        
        return result