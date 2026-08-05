"""
Excel writer for consolidated SAA analysis outputs
Creates 4 Excel files matching template structure
UPDATED VERSION: Added Post-AR epoch for successful trials
"""

import openpyxl
from pathlib import Path
import logging
import numpy as np


class ExcelWriter:
    """
    Write consolidated Excel files for SAA analysis.
    Creates 4 files: Failed/Successful × AUC/Ymax
    """
    
    def __init__(self, all_results, cohort_data, config):
        """
        Initialize Excel writer.
        
        Args:
            all_results: Dict of {mouse_id: {session: results}}
            cohort_data: Cohort metadata
            config: Configuration dict
        """
        self.all_results = all_results
        self.cohort_data = cohort_data
        self.config = config
        self.logger = logging.getLogger(self.__class__.__name__)
    
    def write_all(self, output_dir):
        """
        Write all 4 consolidated Excel files.
        
        Args:
            output_dir: Output directory path
        """
        output_dir = Path(output_dir) / 'Consolidated_Excel'
        output_dir.mkdir(parents=True, exist_ok=True)
        
        self.logger.info("Creating consolidated Excel files...")
        
        # Create each file
        self._write_excel_file(output_dir, 'SAA_Failed_Trials_AUC.xlsx', 'failed', 'auc')
        self._write_excel_file(output_dir, 'SAA_Failed_Trials_Ymax.xlsx', 'failed', 'ymax')
        self._write_excel_file(output_dir, 'SAA_Successful_Trials_AUC.xlsx', 'successful', 'auc')
        self._write_excel_file(output_dir, 'SAA_Successful_Trials_Ymax.xlsx', 'successful', 'ymax')
        
        self.logger.info(f"✓ Excel files saved to: {output_dir}")
    
    def _write_excel_file(self, output_dir, filename, trial_type, metric_type):
        """
        Create a single Excel file.
        
        Args:
            output_dir: Output directory
            filename: Output filename
            trial_type: 'failed' or 'successful'
            metric_type: 'auc' or 'ymax'
        """
        filepath = output_dir / filename
        self.logger.info(f"  Creating {filename}...")
        
        # Create workbook
        wb = openpyxl.Workbook()
        wb.remove(wb.active)  # Remove default sheet
        
        # Create sheets
        wb.create_sheet('INFO')
        wb.create_sheet('SAA')
        wb.create_sheet('LTM')
        
        # Populate INFO sheet
        self._populate_info_sheet(wb['INFO'], trial_type, metric_type)
        
        # Populate data sheets
        self._populate_data_sheet(wb['SAA'], 'SAA', trial_type, metric_type, max_trials=11)
        self._populate_data_sheet(wb['LTM'], 'LTM', trial_type, metric_type, max_trials=5)
        
        # Save
        wb.save(filepath)
        self.logger.info(f"    ✓ {filename}")
    
    def _populate_info_sheet(self, ws, trial_type, metric_type):
        """Add info/documentation to INFO sheet."""
        title = f"{'Failed' if trial_type == 'failed' else 'Successful'} Trials"
        
        ws['A1'] = f"{title} (CS duration {'>=15s, US' if trial_type == 'failed' else '<15s, no US'})"
        ws['A3'] = "Pre-CS epoch: -15s to 0s"
        
        if trial_type == 'failed':
            ws['A4'] = "CS epoch: 0s to 15s"
            ws['A5'] = "Post-CS epoch: 15s to 30s"
        else:  # successful
            ws['A4'] = "CS epoch: 0s to 5s (CS-anchored)"
            ws['A5'] = "Post-CS epoch: 0s to 15s (after avoidance response)"  # FIXED: Renamed from Post-AR
        
        ws['A7'] = "Sub-epochs (5s each):"
        ws['A8'] = "  Pre-CS: [-15,-10], [-10,-5], [-5,0]"
        ws['A9'] = "  CS: [0,5], [5,10], [10,15]"
        
        if trial_type == 'failed':
            ws['A10'] = "  Post-CS: [15,20], [20,25], [25,30]"
        else:
            ws['A10'] = "  Post-CS: [0,5], [5,10], [10,15] (relative to avoidance response)"  # FIXED: Renamed from Post-AR
    
    def _populate_data_sheet(self, ws, sheet_type, trial_type, metric_type, max_trials):
        """
        Populate a data sheet with headers and structure.
        
        Args:
            ws: Worksheet object
            sheet_type: 'SAA' or 'LTM'
            trial_type: 'failed' or 'successful'
            metric_type: 'auc' or 'ymax'
            max_trials: 11 for SAA, 5 for LTM
        """
        # Row 1: Main header
        title = 'Failed Trials' if trial_type == 'failed' else 'Successful Trials'
        ws.cell(1, 1, title)
        
        metric_label = 'AUC (5s)' if metric_type == 'auc' else 'Ymax (5s)'
        ws.cell(1, 7, metric_label)
        
        metric_label_15 = 'AUC (15s)' if metric_type == 'auc' else 'Ymax (15s)'
        col_15s = 7 + max_trials * 3 + 3  # After all trial sub-epochs + averages
        ws.cell(1, col_15s, metric_label_15)
        
        # Row 2: Column headers
        headers = ['Animal ID', 'Sex', 'Subject ID', 'Group ID', 'SAA', 'Epoch']
        for i, header in enumerate(headers, 1):
            ws.cell(2, i, header)
        
        # Trial headers (5s sub-epochs)
        col = 7
        for trial_num in range(1, max_trials + 1):
            ws.cell(2, col, f'Trial {trial_num}')
            col += 3
        
        ws.cell(2, col, 'Trial Average')
        col += 3
        
        # 15s summary headers
        for trial_num in range(1, max_trials + 1):
            ws.cell(2, col, f'Trial {trial_num}')
            col += 1
        ws.cell(2, col, 'Trial Average')
        
        # Row 3: Sub-epoch numbers (1, 2, 3 for each trial)
        col = 7
        for _ in range(max_trials + 1):  # +1 for average column
            ws.cell(3, col, 1)
            ws.cell(3, col + 1, 2)
            ws.cell(3, col + 2, 3)
            col += 3
        
        # Add data rows for each mouse
        current_row = 4
        
        for mouse_id in sorted(self.all_results.keys()):
            mouse_sessions = self.all_results[mouse_id]
            
            # Get metadata
            metadata = self._get_mouse_metadata(mouse_id)
            if metadata is None:
                continue
            
            # Filter sessions for this sheet type
            if sheet_type == 'SAA':
                sessions_to_process = ['SAA1', 'SAA2', 'SAA3']
            else:  # LTM
                sessions_to_process = ['LTM1', 'LTM2', 'LTM28D']
            
            # Add 9 rows per mouse (3 sessions × 3 epochs)
            for session in sessions_to_process:
                if session not in mouse_sessions:
                    continue
                
                session_results = mouse_sessions[session]
                
                # Determine epochs based on trial type
                # FIXED: Changed Post-AR to Post-CS (both are the same thing)
                if trial_type == 'failed':
                    epochs = ['Pre-CS', 'CS', 'Post-CS']
                else:  # successful
                    epochs = ['Pre-CS', 'CS', 'Post-CS']  # FIXED: Now uses Post-CS instead of Post-AR
                
                for epoch in epochs:
                    self._add_data_row(
                        ws, current_row, mouse_id, metadata, session, epoch,
                        trial_type, metric_type, max_trials, session_results
                    )
                    current_row += 1
    
    def _add_data_row(self, ws, row, mouse_id, metadata, session, epoch,
                      trial_type, metric_type, max_trials, session_results):
        """
        Add a single data row with ACTUAL CALCULATED METRICS.
        
        Args:
            ws: Worksheet
            row: Row number
            mouse_id: Mouse ID
            metadata: Mouse metadata dict
            session: Session name (SAA1, SAA2, etc.)
            epoch: Epoch name (Pre-CS, CS, Post-CS, Post-AR)
            trial_type: 'failed' or 'successful'
            metric_type: 'auc' or 'ymax'
            max_trials: Maximum number of trials
            session_results: Results dict from saa_mouse.py
        """
        # Metadata columns (A-F)
        ws.cell(row, 1, mouse_id)
        ws.cell(row, 2, metadata.get('sex', ''))
        ws.cell(row, 3, metadata.get('subject_id', ''))
        ws.cell(row, 4, metadata.get('group', ''))
        ws.cell(row, 5, session)
        ws.cell(row, 6, epoch)
        
        # Get metrics for this trial type
        metrics_key = 'failed' if trial_type == 'failed' else 'successful'
        
        if 'metrics' not in session_results or session_results['metrics'][metrics_key] is None:
            # No metrics calculated - fill with NA
            self._fill_row_with_na(ws, row, max_trials, start_col=7)
            return
        
        metrics_data = session_results['metrics'][metrics_key]
        
        # Trial data columns (G onwards) - 5s sub-epochs
        col = 7
        
        # For each trial in chronological order
        trial_data_list = metrics_data['trial_data']
        
        # Filter trials by type (failed or successful)
        relevant_trials = [t for t in trial_data_list if t['trial_type'] == trial_type]
        
        # Extract values for this epoch and metric type
        for trial_idx in range(max_trials):
            if trial_idx < len(relevant_trials):
                trial_metrics = relevant_trials[trial_idx]['metrics']
                
                # The epoch names in metrics data match Excel column names directly
                if epoch in trial_metrics:
                    epoch_data = trial_metrics[epoch]
                    sub_epochs = epoch_data['sub_epochs']
                    
                    # Fill 3 sub-epochs (5s each)
                    for sub_epoch_num in range(1, 4):
                        sub_key = f'sub_epoch_{sub_epoch_num}'
                        
                        if sub_key in sub_epochs:
                            value = sub_epochs[sub_key][metric_type]
                            ws.cell(row, col, self._format_value(value))
                        else:
                            ws.cell(row, col, 'NA')
                        
                        col += 1
                else:
                    # Epoch not found - fill with NA
                    ws.cell(row, col, 'NA')
                    ws.cell(row, col + 1, 'NA')
                    ws.cell(row, col + 2, 'NA')
                    col += 3
            else:
                # Trial doesn't exist - fill with NA
                ws.cell(row, col, 'NA')
                ws.cell(row, col + 1, 'NA')
                ws.cell(row, col + 2, 'NA')
                col += 3
        
        # Average columns (5s sub-epochs)
        if 'averages' in metrics_data and epoch in metrics_data['averages']:
            avg_data = metrics_data['averages'][epoch]
            sub_epochs = avg_data['sub_epochs']
            
            for sub_epoch_num in range(1, 4):
                sub_key = f'sub_epoch_{sub_epoch_num}'
                
                if sub_key in sub_epochs:
                    value = sub_epochs[sub_key][metric_type]
                    ws.cell(row, col, self._format_value(value))
                else:
                    ws.cell(row, col, 'NA')
                
                col += 1
        else:
            ws.cell(row, col, 'NA')
            ws.cell(row, col + 1, 'NA')
            ws.cell(row, col + 2, 'NA')
            col += 3
        
        # 15s summary columns (one value per trial)
        for trial_idx in range(max_trials):
            if trial_idx < len(relevant_trials):
                trial_metrics = relevant_trials[trial_idx]['metrics']
                
                if epoch in trial_metrics:
                    epoch_total = trial_metrics[epoch]['epoch_total']
                    value_key = f'{metric_type}_15s'
                    
                    if value_key in epoch_total:
                        value = epoch_total[value_key]
                        ws.cell(row, col, self._format_value(value))
                    else:
                        ws.cell(row, col, 'NA')
                else:
                    ws.cell(row, col, 'NA')
            else:
                ws.cell(row, col, 'NA')
            
            col += 1
        
        # Average 15s
        if 'averages' in metrics_data and epoch in metrics_data['averages']:
            avg_data = metrics_data['averages'][epoch]
            epoch_total = avg_data['epoch_total']
            value_key = f'{metric_type}_15s'
            
            if value_key in epoch_total:
                value = epoch_total[value_key]
                ws.cell(row, col, self._format_value(value))
            else:
                ws.cell(row, col, 'NA')
        else:
            ws.cell(row, col, 'NA')
    
    def _fill_row_with_na(self, ws, row, max_trials, start_col):
        """Fill entire row with NA values."""
        col = start_col
        
        # 5s sub-epochs (3 per trial + 3 for average)
        for _ in range(max_trials + 1):
            ws.cell(row, col, 'NA')
            ws.cell(row, col + 1, 'NA')
            ws.cell(row, col + 2, 'NA')
            col += 3
        
        # 15s summaries (1 per trial + 1 for average)
        for _ in range(max_trials + 1):
            ws.cell(row, col, 'NA')
            col += 1
    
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