"""
Y-min Excel Writer for Post-AR Successful Trials
Creates consolidated spreadsheet with Y-min values during 5s post-AR epoch
Format: One file with SAA and LTM sheets
"""

import pandas as pd
import numpy as np
import logging
from pathlib import Path
from openpyxl import Workbook
from openpyxl.styles import Font, Alignment, PatternFill, Border, Side
from openpyxl.utils.dataframe import dataframe_to_rows


class YminExcelWriter:
    """
    Create consolidated Y-min spreadsheet for all mice.
    
    Format:
    - One Excel file: Consolidated_Ymin_PostAR.xlsx
    - Two sheets: SAA, LTM
    - Rows: 3 per mouse for SAA (SAA1, SAA2, SAA3), 2 per mouse for LTM (LTM1, LTM2)
    - Columns: Mouse ID | Group ID | Session | CS1 | CS2 | ... | CS11
    """
    
    def __init__(self, all_results, cohort_data, config):
        """
        Initialize Y-min Excel writer.
        
        Args:
            all_results: Dict of {mouse_id: {session: results}}
            cohort_data: Cohort metadata
            config: Configuration dict
        """
        self.all_results = all_results
        self.cohort_data = cohort_data
        self.config = config
        self.logger = logging.getLogger(self.__class__.__name__)
    
    def write(self, output_dir):
        """
        Write consolidated Y-min Excel file.
        
        Args:
            output_dir: Output directory path
        """
        output_dir = Path(output_dir) / 'Consolidated_Excel'
        output_dir.mkdir(parents=True, exist_ok=True)
        
        filepath = output_dir / 'Consolidated_Ymin_PostAR.xlsx'
        
        self.logger.info("Creating consolidated Y-min (Post-AR) Excel file...")
        
        # Create workbook
        wb = Workbook()
        wb.remove(wb.active)  # Remove default sheet
        
        # Create sheets
        wb.create_sheet('SAA')
        wb.create_sheet('LTM')
        
        # Populate sheets
        self._populate_sheet(wb['SAA'], 'SAA')
        self._populate_sheet(wb['LTM'], 'LTM')
        
        # Save
        wb.save(filepath)
        self.logger.info(f"✓ Y-min Excel saved: {filepath}")
    
    def _populate_sheet(self, ws, sheet_type):
        """
        Populate a sheet with Y-min data.
        
        Args:
            ws: Worksheet object
            sheet_type: 'SAA' or 'LTM'
        """
        # Headers
        ws.cell(1, 1, 'Mouse ID')
        ws.cell(1, 2, 'Group ID')
        ws.cell(1, 3, 'Session')
        
        # Trial columns: CS1-CS11 for SAA, CS1-CS5 for LTM
        max_trials = 5 if sheet_type == 'LTM' else 11
        for trial_num in range(1, max_trials + 1):
            ws.cell(1, 3 + trial_num, f'CS{trial_num}')
        
        # Format header row
        header_fill = PatternFill(start_color='4472C4', end_color='4472C4', fill_type='solid')
        header_font = Font(bold=True, color='FFFFFF', size=11)
        header_align = Alignment(horizontal='center', vertical='center')
        
        total_cols = 3 + max_trials  # 3 info cols + CS cols
        for col_idx in range(1, total_cols + 1):
            cell = ws.cell(1, col_idx)
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = header_align
        
        # Set column widths
        ws.column_dimensions['A'].width = 12  # Mouse ID
        ws.column_dimensions['B'].width = 12  # Group ID
        ws.column_dimensions['C'].width = 10  # Session
        for col_idx in range(4, total_cols + 1):  # CS columns
            col_letter = chr(ord('A') + col_idx - 1)
            ws.column_dimensions[col_letter].width = 10
        
        # Determine sessions for this sheet
        if sheet_type == 'SAA':
            sessions = ['SAA1', 'SAA2', 'SAA3']
        else:  # LTM
            sessions = ['LTM1', 'LTM2']
        
        # Add data rows
        current_row = 2
        
        for mouse_id in sorted(self.all_results.keys()):
            mouse_sessions = self.all_results[mouse_id]
            
            # Get metadata
            metadata = self._get_mouse_metadata(mouse_id)
            if metadata is None:
                continue
            
            group = metadata.get('group', '')
            
            # Add rows for each session
            for session in sessions:
                if session not in mouse_sessions:
                    continue
                
                session_results = mouse_sessions[session]
                
                # Fill basic info
                ws.cell(current_row, 1, mouse_id)
                ws.cell(current_row, 2, group)
                ws.cell(current_row, 3, session)
                
                # Fill Y-min values for each trial
                ymin_values = self._extract_ymin_values(session_results)
                
                for trial_num, ymin_val in enumerate(ymin_values, 1):
                    if trial_num <= max_trials:  # CS1 to max_trials (5 for LTM, 11 for SAA)
                        ws.cell(current_row, 3 + trial_num, self._format_value(ymin_val))
                
                # Center align data
                for col_idx in range(1, total_cols + 1):
                    ws.cell(current_row, col_idx).alignment = Alignment(
                        horizontal='center',
                        vertical='center'
                    )
                
                current_row += 1
        
        # Add borders
        thin_border = Border(
            left=Side(style='thin'),
            right=Side(style='thin'),
            top=Side(style='thin'),
            bottom=Side(style='thin')
        )
        
        for row in ws.iter_rows(min_row=1, max_row=current_row-1, min_col=1, max_col=total_cols):
            for cell in row:
                cell.border = thin_border
    
    def _extract_ymin_values(self, session_results):
        """
        Extract Y-min values for ALL trials (CS1-CS11) from session results.
        Uses trial_classifications to determine which trials were successful.
        
        Args:
            session_results: Results dict from saa_mouse.py
            
        Returns:
            list: Y-min values for CS1-CS11 (successful → value, failed → 'NA')
        """
        # Initialize with 11 NA values (for CS1-CS11)
        ymin_values = ['NA'] * 11
        
        # Get trial classifications
        trial_classifications = session_results.get('trial_classifications', [])
        
        if not trial_classifications:
            self.logger.warning("No trial_classifications found in session_results")
            return ymin_values
        
        # Get successful trial data
        if 'snippets' not in session_results:
            return ymin_values
        
        snippets = session_results['snippets']
        
        # Use successful_full snippets (have full timeline)
        if 'successful_full' not in snippets or snippets['successful_full'] is None:
            return ymin_values
        
        successful_data = snippets['successful_full']
        successful_snippets = successful_data['snippets']
        successful_time = successful_data['time']
        cs_durations = successful_data.get('cs_durations', [])
        
        # Get metrics calculator
        from ..processing.metrics_calculator import MetricsCalculator
        fs = session_results.get('sampling_rate', 1017)
        calculator = MetricsCalculator(fs)
        
        # Map successful trials to correct CS positions
        successful_idx = 0  # Index into successful_snippets array
        
        for trial_idx in range(min(11, len(trial_classifications))):
            trial_classification = trial_classifications[trial_idx]
            
            # Check if this trial was successful (handle both dict and string formats)
            is_successful = False
            if isinstance(trial_classification, dict):
                is_successful = trial_classification.get('type') == 'successful'
            else:
                is_successful = trial_classification == 'successful'
            
            if is_successful:
                # This trial was successful, get its data
                if successful_idx < len(successful_snippets):
                    snippet = successful_snippets[successful_idx]
                    cs_duration = cs_durations[successful_idx] if successful_idx < len(cs_durations) else None
                    
                    if cs_duration is not None:
                        try:
                            ymin = calculator.calculate_ymin_post_ar(
                                snippet, successful_time, cs_duration
                            )
                            ymin_values[trial_idx] = ymin
                        except Exception as e:
                            self.logger.error(f"Error calculating Y-min for trial {trial_idx}: {e}")
                            ymin_values[trial_idx] = 'NA'
                    else:
                        ymin_values[trial_idx] = 'NA'
                    
                    successful_idx += 1  # Move to next successful trial
            # If trial was failed, ymin_values[trial_idx] stays 'NA'
        
        return ymin_values
    
    def _format_value(self, value):
        """
        Format numeric value for Excel.
        
        Args:
            value: Numeric value (float, int, or np.nan)
            
        Returns:
            Formatted value or 'NA'
        """
        if value is None:
            return 'NA'
        
        if isinstance(value, (int, float, np.number)):
            if np.isnan(value) or np.isinf(value):
                return 'NA'
            
            # Round to 4 decimal places
            return round(float(value), 4)
        
        return 'NA'
    
    def _get_mouse_metadata(self, mouse_id):
        """
        Get metadata for a mouse from cohort data.
        
        Args:
            mouse_id: Mouse ID
            
        Returns:
            Metadata dict or None
        """
        for cohort_info in self.cohort_data.values():
            for animal in cohort_info['animals']:
                if animal['animal'] == mouse_id:
                    return animal
        return None