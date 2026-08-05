"""
Folder scanner to find TDT tanks in experiment directory
Scans recursively and matches tanks to mice from cohort data
"""

import os
from pathlib import Path
import logging


class FolderScanner:
    """
    Scan directory structure and find all TDT tanks.
    Maps tanks to mouse IDs and session types.
    Validates that mice in cohort file have corresponding TDT tanks.
    """
    
    def __init__(self, experiment_path, cohort_data):
        """
        Initialize scanner.
        
        Args:
            experiment_path: Path to experiment folder
            cohort_data: Parsed cohort data from CohortParser
        """
        self.experiment_path = Path(experiment_path)
        self.cohort_data = cohort_data
        self.logger = logging.getLogger(self.__class__.__name__)
        self.valid_mice = self._get_valid_mice()
    
    def _get_valid_mice(self):
        """
        Extract set of non-excluded mouse IDs from cohort data.
        Excluded mice (group field starts with 'Exclude') are skipped entirely —
        they will not be scanned, processed, or appear in any output.
        """
        mice = set()
        for cohort_info in self.cohort_data.values():
            for animal in cohort_info['animals']:
                if not animal.get('exclude', False):
                    mice.add(animal['animal'])
        return mice
    
    def scan(self):
        """
        Scan for TDT tanks and return metadata.
        
        Returns:
            List[Dict]: [
                {
                    'mouse_id': 'B712',
                    'session': 'SAA1',
                    'tdt_path': Path(...),
                    'is_train': True,
                    'is_pavlovian': False,
                    'metadata': {...}  # From cohort file
                },
                ...
            ]
        """
        tanks = []
        
        self.logger.info(f"Scanning {self.experiment_path} for TDT tanks...")
        
        # Walk directory tree
        for root, dirs, files in os.walk(str(self.experiment_path)):
            root_lower = root.lower()
            
            # Skip unwanted folders
            skip_keywords = ['archive', 'habituation', 'backup', 'old']
            if any(keyword in root_lower for keyword in skip_keywords):
                continue
            
            # Check if this is a TDT tank (contains .tev files)
            if any(file.endswith('.tev') for file in files):
                # Extract mouse ID from folder name
                folder_name = os.path.basename(root)
                
                # Handle different naming patterns
                # Common patterns: B712_SAA1-250318-154704 or B712-SAA1-250318
                parts = folder_name.replace('_', '-').split('-')
                mouse_id = parts[0]
                
                # Skip if not in cohort file
                if mouse_id not in self.valid_mice:
                    self.logger.debug(f"Skipping {mouse_id} - not in cohort file")
                    continue
                
                # Determine session type from path
                session = self._extract_session_type(root)
                
                # Get metadata from cohort data
                metadata = self._get_mouse_metadata(mouse_id)
                
                if metadata is None:
                    self.logger.warning(f"No metadata found for {mouse_id}, skipping")
                    continue
                
                # Add tank info
                tanks.append({
                    'mouse_id': mouse_id,
                    'session': session,
                    'tdt_path': Path(root),
                    'is_train': 'ltm' not in root_lower,
                    'is_pavlovian': 'pavlovian' in root_lower,
                    'metadata': metadata
                })
        
        self.logger.info(f"Found {len(tanks)} TDT tanks")
        
        # Summary by session
        sessions = {}
        for tank in tanks:
            session = tank['session']
            sessions[session] = sessions.get(session, 0) + 1
        
        for session, count in sorted(sessions.items()):
            self.logger.info(f"  {session}: {count} tanks")
        
        # Validate that all mice have tanks
        self._validate_mice_have_tanks(tanks)
        
        return tanks
    
    def _extract_session_type(self, path):
        """
        Extract session type (SAA1, SAA2, LTM1, etc.) from path.
        
        Args:
            path: Full path to TDT tank
            
        Returns:
            Session type string
        """
        path_upper = path.upper()
        
        # Check for specific session types in order
        session_types = ['SAA1', 'SAA2', 'SAA3', 'LTM1', 'LTM2', 'LTM28D', 'PAVLOVIAN']
        
        for session in session_types:
            if session in path_upper:
                return session
        
        # If no exact match, try to infer
        if 'SAA' in path_upper and 'LTM' not in path_upper:
            return 'SAA_UNKNOWN'
        elif 'LTM' in path_upper:
            return 'LTM_UNKNOWN'
        
        return 'UNKNOWN'
    
    def _get_mouse_metadata(self, mouse_id):
        """
        Get mouse metadata from cohort data.
        
        Args:
            mouse_id: Mouse ID to look up
            
        Returns:
            Metadata dict or None if not found
        """
        for cohort_info in self.cohort_data.values():
            for animal in cohort_info['animals']:
                if animal['animal'] == mouse_id:
                    return animal
        return None
    
    def _validate_mice_have_tanks(self, tanks):
        """
        Validate that all mice in cohort file have TDT tanks.
        
        Args:
            tanks: List of found TDT tanks
            
        Raises:
            ValueError: If mice in cohort file have no TDT tanks
        """
        # Get mice with tanks
        mice_with_tanks = set(tank['mouse_id'] for tank in tanks)
        
        # Find mice in Excel but no tanks
        missing_tanks = self.valid_mice - mice_with_tanks
        
        if missing_tanks:
            raise ValueError(
                f"ERROR: The following non-excluded mice in cohort Excel have no TDT tanks:\n"
                f"  {sorted(missing_tanks)}\n"
                f"Please check that TDT tank folders exist for all included mice."
            )
        
        # Find tanks for mice not in Excel (just warning)
        extra_tanks = mice_with_tanks - self.valid_mice
        if extra_tanks:
            self.logger.warning(
                f"TDT tanks found for mice not in cohort Excel (will be skipped): "
                f"{sorted(extra_tanks)}"
            )
        
        self.logger.info(
            f"✓ Validation passed: {len(mice_with_tanks)} mice found in both "
            f"cohort Excel and TDT folders"
        )