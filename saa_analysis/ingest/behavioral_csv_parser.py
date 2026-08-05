"""
Behavioral CSV Parser for GraphicState Output Files
Parses behavioral data to extract AR times and post-AR shuttling events
"""

import pandas as pd
import numpy as np
import logging
from pathlib import Path


class BehavioralCSVParser:
    """
    Parse GraphicState CSV files to extract behavioral events.
    
    Focus on:
    - AR (Active Response) times: Exit from "Avoidance" state
    - Post-AR shuttles: Left/Right Entry events in 15s post-AR window
    """
    
    def __init__(self):
        self.logger = logging.getLogger(self.__class__.__name__)
    
    def parse_csv(self, csv_path):
        """
        Parse GraphicState CSV file.
        
        Args:
            csv_path: Path to CSV file
            
        Returns:
            pd.DataFrame with relevant columns
        """
        try:
            # Read CSV file
            # GraphicState CSVs have inconsistent headers, so we'll read raw
            df = pd.read_csv(csv_path, header=None)
            
            # Columns we care about:
            # Column 1 (index 1): Timestamp (seconds)
            # Column 2 (index 2): Event type (Entry/Exit/Input)
            # Column 4 (index 4): Event description
            
            # Give columns meaningful names
            df.columns = ['row_num', 'timestamp', 'event_type', 'state_id', 
                         'description', 'extra1', 'extra2', 'extra3', 'extra4', 'extra5'][:len(df.columns)]
            
            self.logger.debug(f"Parsed CSV with {len(df)} rows")
            
            return df
            
        except Exception as e:
            self.logger.error(f"Error parsing CSV {csv_path}: {e}")
            return None
    
    def find_ar_times(self, df):
        """
        Find Active Response (AR) times from behavioral data.
        
        AR is identified by:
        - Event type = "Exit"
        - Description = "Avoidance"
        
        Args:
            df: Parsed behavioral DataFrame
            
        Returns:
            list: AR timestamps
        """
        try:
            # Find rows where Exit from Avoidance state
            ar_rows = df[
                (df['event_type'].str.strip() == 'Exit') & 
                (df['description'].str.strip() == 'Avoidance')
            ]
            
            ar_times = ar_rows['timestamp'].tolist()
            
            self.logger.info(f"Found {len(ar_times)} AR events")
            self.logger.debug(f"AR times: {ar_times}")
            
            return ar_times
            
        except Exception as e:
            self.logger.error(f"Error finding AR times: {e}")
            return []
    
    def find_post_ar_shuttles(self, df, ar_time, window_duration=15.0, min_offset=1.0):
        """
        Find shuttling events in post-AR window.
        EXCLUDES the shuttle at AR time (the avoidance response itself).
        
        Shuttles are identified by:
        - Event type = "Input"
        - Description = "Left Entry" OR "Right Entry"
        - Timestamp in (ar_time + min_offset, ar_time + window_duration]
        
        Args:
            df: Parsed behavioral DataFrame
            ar_time: AR timestamp (seconds)
            window_duration: Duration of post-AR window (default 15s)
            min_offset: Minimum time after AR to start counting (default 1.0s)
                       This excludes the AR shuttle itself
            
        Returns:
            list: Shuttle timestamps in post-AR window (excluding AR shuttle)
        """
        try:
            # Start counting shuttles AFTER the AR response (not at AR time)
            window_start = ar_time + min_offset  # Exclude AR shuttle
            window_end = ar_time + window_duration
            
            # Find Input events (Left Entry or Right Entry) in time window
            shuttle_rows = df[
                (df['event_type'].str.strip() == 'Input') &
                (
                    (df['description'].str.strip() == 'Left Entry') |
                    (df['description'].str.strip() == 'Right Entry')
                ) &
                (df['timestamp'] > window_start) &  # STRICT > to exclude AR time
                (df['timestamp'] <= window_end)
            ]
            
            shuttle_times = shuttle_rows['timestamp'].tolist()
            
            self.logger.debug(
                f"Found {len(shuttle_times)} shuttles in ({window_start:.1f}, {window_end:.1f}]s "
                f"(excluding AR shuttle): {shuttle_times}"
            )
            
            return shuttle_times
            
        except Exception as e:
            self.logger.error(f"Error finding post-AR shuttles: {e}")
            return []
    
    def extract_trial_data(self, df, trial_number=None):
        """
        Extract complete trial information including CS times, AR time, and shuttles.
        
        Args:
            df: Parsed behavioral DataFrame
            trial_number: Optional trial number to extract (0-indexed)
            
        Returns:
            dict: Trial data with cs_onset, cs_offset, ar_time, shuttles
        """
        try:
            # Find all AR times
            ar_times = self.find_ar_times(df)
            
            if not ar_times:
                self.logger.warning("No AR times found in behavioral data")
                return None
            
            # Find CS onset times (Entry to "CS (Tone)" state)
            cs_onset_rows = df[
                (df['event_type'].str.strip() == 'Entry') & 
                (df['description'].str.strip() == 'CS (Tone)')
            ]
            cs_onset_times = cs_onset_rows['timestamp'].tolist()
            
            # Find CS offset times (Exit from "CS (Tone)" state)
            cs_offset_rows = df[
                (df['event_type'].str.strip() == 'Exit') & 
                (df['description'].str.strip() == 'CS (Tone)')
            ]
            cs_offset_times = cs_offset_rows['timestamp'].tolist()
            
            self.logger.debug(f"Found {len(cs_onset_times)} CS onsets, {len(ar_times)} ARs")
            
            # Package data
            trial_data = {
                'cs_onset_times': cs_onset_times,
                'cs_offset_times': cs_offset_times,
                'ar_times': ar_times,
                'n_trials': len(cs_onset_times)
            }
            
            return trial_data
            
        except Exception as e:
            self.logger.error(f"Error extracting trial data: {e}")
            return None