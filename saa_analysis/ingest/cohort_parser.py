"""
Cohort Excel file parser for SAA experiments
Parses cohort metadata from Excel files with multiple cohort sections
UPDATED: Track "Exclude" flag for quality control (process individually, skip in groups)
"""

import pandas as pd
from pathlib import Path
import logging


class CohortParser:
    """
    Parse cohort information from Excel files.
    Handles variable number of cohorts and dynamic sheet structure.
    """
    
    def __init__(self, experiment_path):
        """
        Initialize parser.
        
        Args:
            experiment_path: Path to experiment folder containing cohort Excel file
        """
        self.experiment_path = Path(experiment_path)
        self.logger = logging.getLogger(self.__class__.__name__)
        self.cohort_file = self._find_cohort_file()
    
    def _find_cohort_file(self):
        """
        Find the single cohort Excel file in experiment directory.
        
        Returns:
            Path to cohort Excel file
            
        Raises:
            FileNotFoundError: If no cohort file found
            ValueError: If multiple cohort files found
        """
        # Look for files with "Cohort" or "Analysis" in name
        patterns = ['*Cohort*.xlsx', '*Analysis*.xlsx', '*cohort*.xlsx', '*analysis*.xlsx']
        excel_files = []
        
        for pattern in patterns:
            excel_files.extend(list(self.experiment_path.glob(pattern)))
        
        # Remove duplicates and temp files
        excel_files = list(set(excel_files))
        excel_files = [f for f in excel_files if not f.name.startswith('~$')]
        
        if len(excel_files) == 0:
            raise FileNotFoundError(
                f"No cohort Excel file found in {self.experiment_path}\n"
                f"Expected file with 'Cohort' or 'Analysis' in name"
            )
        elif len(excel_files) > 1:
            raise ValueError(
                f"Multiple cohort files found: {[f.name for f in excel_files]}\n"
                f"Please ensure only ONE cohort metadata file exists"
            )
        
        self.logger.info(f"Found cohort file: {excel_files[0].name}")
        return excel_files[0]
    
    def parse(self):
        """
        Parse cohort Excel file and return structured data.
        
        Quality Control:
        - Mice with "Exclude" in Group field are flagged with exclude=True
        - These mice ARE processed for individual analysis
        - But SHOULD BE SKIPPED for group analysis (handled by group_analyzer)
        
        Returns:
            dict: {
                'CT1': {
                    'cohort_name': '20240317 PL_SIStag.TSC.GCaMP8 CT1 SAA',
                    'animals': [
                        {
                            'animal': 'B712',
                            'sex': 'M',
                            'subject_id': 'CT1_A1',
                            'group': 'PL_SIStag.GCaMP8m',
                            'exclude': False  # NEW: Quality control flag
                        },
                        {
                            'animal': 'B999',
                            'sex': 'F',
                            'subject_id': 'CT1_A9',
                            'group': 'Exclude_PL_SIStag.GCaMP8m',
                            'exclude': True  # Will be skipped in group analysis
                        },
                        ...
                    ]
                },
                'CT2': {...},
                ...
            }
        """
        # Read Excel file without headers
        df = pd.read_excel(self.cohort_file, sheet_name=0, header=None)
        
        # Find cohort header rows (contain "CT" and "SAA")
        cohort_rows = []
        for idx, row in df.iterrows():
            cell_value = str(row[0])
            if 'CT' in cell_value and 'SAA' in cell_value:
                cohort_rows.append((idx, cell_value))
        
        if not cohort_rows:
            raise ValueError(
                f"No cohort sections found in {self.cohort_file.name}\n"
                f"Expected rows with format like '20240317 PL_SIStag.TSC.GCaMP8 CT1 SAA'"
            )
        
        self.logger.info(f"Found {len(cohort_rows)} cohort sections")
        
        # Extract data for each cohort
        cohorts = {}
        for i, (cohort_row_idx, cohort_name) in enumerate(cohort_rows):
            # Extract cohort ID (CT1, CT2, etc.)
            cohort_id = f"CT{i+1}"
            
            # Data starts 2 rows after cohort name (skip header row)
            data_start = cohort_row_idx + 2
            
            # Find where this cohort's data ends
            if i + 1 < len(cohort_rows):
                data_end = cohort_rows[i + 1][0]
            else:
                data_end = len(df)
            
            # Extract animal data
            animals = []
            excluded_count = 0
            
            for row_idx in range(data_start, data_end):
                row = df.iloc[row_idx]
                
                # Check if this row has animal data
                animal = row[1]  # Column B (index 1) = Animal ID
                
                # Skip empty rows or header rows
                if pd.isna(animal) or str(animal).strip() == '' or animal == 'Animal':
                    continue
                
                # Get group (Column E, index 4)
                group = str(row[4]) if pd.notna(row[4]) else ''
                
                # Check if mouse should be excluded from group analysis
                # Criteria 1: Group starts with "Exclude" (quality control)
                # Criteria 2: Group is KO (PL_SIStag.Tsc2cKO.GCaMP8m) — removed from all analysis
                exclude = False
                if group.lower().startswith('exclude'):
                    exclude = True
                    excluded_count += 1
                    self.logger.info(
                        f"  Flagged {animal} for exclusion (poor quality): {group}"
                    )
                elif group.strip() == 'PL_SIStag.Tsc2cKO.GCaMP8m':
                    exclude = True
                    excluded_count += 1
                    self.logger.info(
                        f"  Flagged {animal} for exclusion (KO group): {group}"
                    )

                # Add animal
                animals.append({
                    'animal': str(animal).strip(),
                    'sex': str(row[2]).strip() if pd.notna(row[2]) else '',  # Column C
                    'subject_id': str(row[3]).strip() if pd.notna(row[3]) else '',  # Column D
                    'group': group.strip(),
                    'exclude': exclude  # NEW: Flag for group analysis filtering
                })
            
            cohorts[cohort_id] = {
                'cohort_name': cohort_name,
                'animals': animals
            }
            
            total_mice = len(animals)
            included_mice = total_mice - excluded_count
            
            self.logger.info(
                f"  {cohort_id} ({cohort_name}): {total_mice} total mice "
                f"({included_mice} for group analysis, {excluded_count} excluded)"
            )
        
        return cohorts
    
    def get_all_mice(self, cohort_data):
        """
        Get set of all mouse IDs from cohort data.
        
        Args:
            cohort_data: Parsed cohort data dict
            
        Returns:
            set: Set of all mouse IDs
        """
        all_mice = set()
        for cohort_info in cohort_data.values():
            for animal in cohort_info['animals']:
                all_mice.add(animal['animal'])
        return all_mice
    
    def get_group_mice(self, cohort_data):
        """
        Get set of mouse IDs that should be included in group analysis.
        Excludes mice flagged with exclude=True.
        
        Args:
            cohort_data: Parsed cohort data dict
            
        Returns:
            set: Set of mouse IDs for group analysis (excludes poor quality mice)
        """
        group_mice = set()
        for cohort_info in cohort_data.values():
            for animal in cohort_info['animals']:
                if not animal.get('exclude', False):
                    group_mice.add(animal['animal'])
        return group_mice
    
    def get_excluded_mice(self, cohort_data):
        """
        Get set of mouse IDs flagged for exclusion from group analysis.
        
        Args:
            cohort_data: Parsed cohort data dict
            
        Returns:
            set: Set of excluded mouse IDs
        """
        excluded_mice = set()
        for cohort_info in cohort_data.values():
            for animal in cohort_info['animals']:
                if animal.get('exclude', False):
                    excluded_mice.add(animal['animal'])
        return excluded_mice