"""
Shuttling Spreadsheet Writer
Creates Excel files with post-AR shuttling data
One file per mouse with tabs for each session
"""

import pandas as pd
import numpy as np
import logging
from pathlib import Path
from openpyxl import Workbook
from openpyxl.styles import Font, Alignment, PatternFill, Border, Side
from openpyxl.utils.dataframe import dataframe_to_rows


class ShuttlingSpreadsheetWriter:
    """
    Create organized Excel files for post-AR shuttling data.
    
    Format:
    - One file per mouse
    - Tabs for each session (SAA1, SAA2, SAA3, LTM1, LTM2, LTM28D, PAVLOVIAN)
    - Columns: Animal | Trial | CS_Entry | AR_Time | S1-S10 | Total
    """
    
    def __init__(self, output_dir):
        """
        Initialize spreadsheet writer.
        
        Args:
            output_dir: Directory to save Excel files
        """
        self.output_dir = Path(output_dir)
        self.logger = logging.getLogger(self.__class__.__name__)
        
        # Create output directory
        self.shuttling_dir = self.output_dir / 'PostAR_Shuttling'
        self.shuttling_dir.mkdir(parents=True, exist_ok=True)
        
        self.max_shuttles = 5  # Maximum shuttle columns (S1-S5)
    
    def create_session_dataframe(self, mouse_id, session, shuttle_data):
        """
        Create DataFrame for one session.
        
        Args:
            mouse_id: Mouse ID
            session: Session name
            shuttle_data: Dict with trial_numbers, cs_times, ar_times, shuttles
            
        Returns:
            pd.DataFrame ready for Excel
        """
        if shuttle_data is None:
            # Return empty DataFrame if no data
            return pd.DataFrame()
        
        # Extract data
        trial_numbers = shuttle_data['trial_numbers']
        cs_times = shuttle_data['cs_times']
        ar_times = shuttle_data['ar_times']
        shuttles = shuttle_data['shuttles']
        counts = shuttle_data['shuttle_counts']
        
        # Build rows
        rows = []
        
        for i in range(len(trial_numbers)):
            row = {
                'Animal': mouse_id,
                'Trial': f"CS{trial_numbers[i]}",
                'CS_Entry': cs_times[i] if cs_times[i] is not None else '',
                'AR_Time': f"{ar_times[i]:.1f}" if ar_times[i] is not None else '',
            }
            
            # Add shuttle columns (S1, S2, ..., S10)
            trial_shuttles = shuttles[i]
            for j in range(self.max_shuttles):
                if j < len(trial_shuttles):
                    row[f'S{j+1}'] = f"{trial_shuttles[j]:.1f}"
                else:
                    row[f'S{j+1}'] = ''
            
            # Add total count
            row['Total'] = counts[i]
            
            rows.append(row)
        
        # Create DataFrame
        df = pd.DataFrame(rows)
        
        return df
    
    def format_worksheet(self, ws, session_name):
        """
        Apply formatting to worksheet.
        
        Args:
            ws: openpyxl worksheet
            session_name: Name of session (for title)
        """
        # Header formatting
        header_fill = PatternFill(start_color='4472C4', end_color='4472C4', fill_type='solid')
        header_font = Font(bold=True, color='FFFFFF', size=11)
        header_align = Alignment(horizontal='center', vertical='center')
        
        # Apply to header row
        for cell in ws[1]:
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = header_align
        
        # Set column widths
        ws.column_dimensions['A'].width = 12  # Animal
        ws.column_dimensions['B'].width = 10  # Trial
        ws.column_dimensions['C'].width = 12  # CS_Entry
        ws.column_dimensions['D'].width = 12  # AR_Time
        
        # Shuttle columns
        for i in range(self.max_shuttles):
            col_letter = chr(ord('E') + i)  # E, F, G, ...
            ws.column_dimensions[col_letter].width = 8
        
        # Total column
        total_col = chr(ord('E') + self.max_shuttles)
        ws.column_dimensions[total_col].width = 10
        
        # Center align data
        data_align = Alignment(horizontal='center', vertical='center')
        for row in ws.iter_rows(min_row=2, max_row=ws.max_row):
            for cell in row:
                cell.alignment = data_align
        
        # Add borders
        thin_border = Border(
            left=Side(style='thin'),
            right=Side(style='thin'),
            top=Side(style='thin'),
            bottom=Side(style='thin')
        )
        
        for row in ws.iter_rows(min_row=1, max_row=ws.max_row):
            for cell in row:
                cell.border = thin_border
    
    def create_mouse_file(self, mouse_id, all_sessions_data):
        """
        Create Excel file for one mouse with all sessions.
        
        Args:
            mouse_id: Mouse ID
            all_sessions_data: Dict {session_name: shuttle_data}
            
        Returns:
            Path to created Excel file
        """
        # Create workbook
        wb = Workbook()
        wb.remove(wb.active)  # Remove default sheet
        
        # Session order
        session_order = ['SAA1', 'SAA2', 'SAA3', 'LTM1', 'LTM2', 'LTM28D', 'PAVLOVIAN']
        
        # Create sheet for each session
        for session in session_order:
            if session not in all_sessions_data:
                continue
            
            shuttle_data = all_sessions_data[session]
            
            # Create DataFrame
            df = self.create_session_dataframe(mouse_id, session, shuttle_data)
            
            # Skip if no data
            if df.empty:
                self.logger.debug(f"{mouse_id} - {session}: No data, skipping sheet")
                continue
            
            # Create worksheet
            ws = wb.create_sheet(title=session)
            
            # Write data
            for r_idx, row in enumerate(dataframe_to_rows(df, index=False, header=True), 1):
                for c_idx, value in enumerate(row, 1):
                    ws.cell(row=r_idx, column=c_idx, value=value)
            
            # Format worksheet
            self.format_worksheet(ws, session)
            
            self.logger.debug(f"{mouse_id} - {session}: Created sheet with {len(df)} trials")
        
        # Save file
        output_path = self.shuttling_dir / f'{mouse_id}_PostAR_Shuttling.xlsx'
        
        # Only save if we have at least one sheet
        if len(wb.sheetnames) > 0:
            wb.save(output_path)
            self.logger.info(f"Created shuttling file: {output_path}")
            return output_path
        else:
            self.logger.warning(f"No data for {mouse_id}, no file created")
            return None
    
    def update_cs_times(self, mouse_id, session, cs_onset_times, trial_indices):
        """
        Update CS entry times in existing Excel file.
        
        This is called after Excel file is created to fill in CS times from FibPho.
        
        Args:
            mouse_id: Mouse ID
            session: Session name
            cs_onset_times: All CS onset times from FibPho
            trial_indices: Indices of successful trials
        """
        try:
            excel_path = self.shuttling_dir / f'{mouse_id}_PostAR_Shuttling.xlsx'
            
            if not excel_path.exists():
                return
            
            # Read Excel file
            df_dict = pd.read_excel(excel_path, sheet_name=None)
            
            if session not in df_dict:
                return
            
            df = df_dict[session]
            
            # Update CS_Entry column
            for i, trial_idx in enumerate(trial_indices):
                if i < len(df):
                    cs_time = cs_onset_times[trial_idx]
                    df.at[i, 'CS_Entry'] = f"{cs_time:.1f}"
            
            # Write back
            with pd.ExcelWriter(excel_path, engine='openpyxl', mode='a', if_sheet_exists='replace') as writer:
                df.to_excel(writer, sheet_name=session, index=False)
            
            self.logger.debug(f"Updated CS times for {mouse_id} - {session}")
            
        except Exception as e:
            self.logger.error(f"Error updating CS times: {e}")