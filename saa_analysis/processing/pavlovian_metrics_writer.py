"""
Pavlovian Trials Metrics Excel Writer
=======================================
Creates one Excel file with per-trial AUC and Ymax for Pavlovian sessions.

Pavlovian trials are treated as failed trials (CS always 15s, no shuttling).
One row per trial, 11 trials per mouse.

Output:
  {output_dir}/Consolidated_Excel/Pavlovian_Trials_Metrics.xlsx
    - Tab 1: WT
    - Tab 2: cHET

Columns:
  Animal ID | Sex | Subject ID | Group ID | Trial # |
  Pre-CS AUC | CS AUC | Post-CS AUC |
  Pre-CS Ymax | CS Ymax | Post-CS Ymax

Epoch windows (same as failed trials):
  Pre-CS  : -15 to 0s
  CS      : 0 to 15s
  Post-CS : 15 to 30s

IMPORTANT: Standalone — does NOT modify any existing pipeline files.
"""

import numpy as np
import logging
import re
from pathlib import Path

import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side


# ── Group label helpers ───────────────────────────────────────────────────────

GROUP_LABEL = {
    'PL_SIStag.GCaMP8m':          'WT',
    'PL_SIStag.Tsc2cHET.GCaMP8m': 'cHET',
    'PL_SIStag.Tsc2cKO.GCaMP8m':  'KO',
}


def _short_group(raw_group):
    if raw_group.lower().startswith('exclude'):
        m = re.search(r'\[(.+?)\]', raw_group)
        true = m.group(1).strip() if m else raw_group
    else:
        true = raw_group
    return GROUP_LABEL.get(true, true)


# ── Main class ────────────────────────────────────────────────────────────────

class PavlovianMetricsWriter:
    """
    Write per-trial AUC and Ymax for Pavlovian sessions,
    split into WT and cHET tabs.
    """

    SESSION = 'PAVLOVIAN'

    def __init__(self):
        self.logger = logging.getLogger(self.__class__.__name__)

    # ── Public entry ──────────────────────────────────────────────────────────

    def write(self, all_results, cohort_data, output_dir):
        """
        Args:
            all_results : {mouse_id: {session: results_dict}}
            cohort_data : from CohortParser
            output_dir  : root output directory
        """
        out_dir = Path(output_dir) / 'Consolidated_Excel'
        out_dir.mkdir(parents=True, exist_ok=True)

        # Build mouse → metadata lookup
        mouse_meta = {}
        for cohort_info in cohort_data.values():
            for animal in cohort_info['animals']:
                mid = animal['animal']
                mouse_meta[mid] = {
                    'group':      _short_group(animal.get('group', '')),
                    'sex':        animal.get('sex', ''),
                    'subject_id': animal.get('subject_id', ''),
                    'excluded':   animal.get('exclude', False),
                }

        # Collect rows per group
        group_rows = {'WT': [], 'cHET': []}

        for mouse_id, mouse_results in sorted(all_results.items()):
            meta = mouse_meta.get(mouse_id, {})
            if meta.get('excluded', False):
                continue
            grp = meta.get('group', 'Unknown')
            if grp not in ('WT', 'cHET'):
                continue

            session_res = mouse_results.get(self.SESSION)
            if session_res is None:
                self.logger.debug(f"  {mouse_id}: no PAVLOVIAN session, skipping")
                continue

            rows = self._extract_rows(mouse_id, meta, session_res)
            if rows:
                group_rows[grp].extend(rows)
                self.logger.debug(
                    f"  {mouse_id} ({grp}): {len(rows)} Pavlovian trials"
                )

        # Build workbook
        wb = openpyxl.Workbook()
        wb.remove(wb.active)

        for grp in ['WT', 'cHET']:
            ws = wb.create_sheet(grp)
            self._write_tab(ws, group_rows[grp], grp)
            self.logger.info(
                f"  {grp}: {len(group_rows[grp])} Pavlovian trials written"
            )

        out_path = out_dir / 'Pavlovian_Trials_Metrics.xlsx'
        wb.save(out_path)
        self.logger.info(f"  ✓ Pavlovian metrics saved: {out_path}")

    # ── Row extraction ────────────────────────────────────────────────────────

    def _extract_rows(self, mouse_id, meta, session_res):
        """
        Extract one row per Pavlovian trial from session results.
        Reads directly from pre-calculated metrics in all_results.

        Returns list of row dicts.
        """
        rows = []

        metrics = session_res.get('metrics', {})
        failed_metrics = metrics.get('failed')

        if failed_metrics is None:
            self.logger.debug(f"  {mouse_id} PAVLOVIAN: no failed metrics found")
            return rows

        trial_data_list = failed_metrics.get('trial_data', [])

        for trial_entry in trial_data_list:
            trial_num    = trial_entry.get('trial_number', 0)
            trial_metrics = trial_entry.get('metrics', {})

            row = {
                'Animal_ID':  mouse_id,
                'Sex':        meta.get('sex', ''),
                'Subject_ID': meta.get('subject_id', ''),
                'Group_ID':   meta.get('group', ''),
                'Trial_Num':  trial_num,
            }

            # Extract AUC and Ymax for each epoch
            for epoch_key, col_prefix in [
                ('Pre-CS',  'PreCS'),
                ('CS',      'CS'),
                ('Post-CS', 'PostCS'),
            ]:
                epoch_data = trial_metrics.get(epoch_key, {})
                epoch_total = epoch_data.get('epoch_total', {})

                auc  = epoch_total.get('auc_15s',  np.nan)
                ymax = epoch_total.get('ymax_15s', np.nan)

                row[f'{col_prefix}_AUC']  = self._fmt(auc)
                row[f'{col_prefix}_Ymax'] = self._fmt(ymax)

            rows.append(row)

        return rows

    # ── Sheet writer ──────────────────────────────────────────────────────────

    def _write_tab(self, ws, rows, group):
        """Write one group tab."""

        # Styles
        hdr_color = '2E4057' if group == 'WT' else '1B4F72'
        hdr_fill  = PatternFill('solid', fgColor=hdr_color)
        hdr_font  = Font(bold=True, color='FFFFFF', size=10)
        center    = Alignment(horizontal='center', vertical='center')
        thin      = Border(
            left=Side(style='thin'),   right=Side(style='thin'),
            top=Side(style='thin'),    bottom=Side(style='thin'),
        )
        alt_fill  = PatternFill('solid', fgColor='EBF3FB')

        # Row 1: description
        n_mice   = len(set(r['Animal_ID'] for r in rows))
        n_trials = len(rows)
        desc = (
            f'{group}  |  Pavlovian Session  |  '
            f'All trials (CS = 15s, no avoidance)  |  '
            f'{n_mice} mice, {n_trials} trials total'
        )
        ws.cell(1, 1, desc).font = Font(italic=True, size=9, color='444444')
        ws.merge_cells(start_row=1, start_column=1,
                       end_row=1,   end_column=11)

        # Row 2: epoch group labels (spanning)
        epoch_labels = [
            (6,  8,  'Pre-CS  (−15 to 0s)'),
            (8,  9,  'CS  (0 to 15s)'),      # will be overridden by col headers
            (10, 11, 'Post-CS  (15 to 30s)'),
        ]
        # Simple top-label row
        for start_col, label in [
            (6,  'Pre-CS  (−15 to 0s)'),
            (8,  'CS  (0 to 15s)'),
            (10, 'Post-CS  (15 to 30s)'),
        ]:
            cell = ws.cell(2, start_col, label)
            cell.font = Font(bold=True, size=9,
                             color='FFFFFF' if group == 'WT' else 'FFFFFF')
            cell.fill = PatternFill('solid', fgColor='4472C4')
            cell.alignment = Alignment(horizontal='center', vertical='center')
            cell.border = thin
            ws.merge_cells(
                start_row=2, start_column=start_col,
                end_row=2,   end_column=start_col + 1
            )

        # Row 3: column headers
        headers = [
            'Animal ID', 'Sex', 'Subject ID', 'Group ID', 'Trial #',
            'AUC', 'Ymax',   # Pre-CS
            'AUC', 'Ymax',   # CS
            'AUC', 'Ymax',   # Post-CS
        ]
        for col, h in enumerate(headers, 1):
            cell = ws.cell(row=3, column=col, value=h)
            cell.fill = hdr_fill
            cell.font = hdr_font
            cell.alignment = Alignment(
                horizontal='center', vertical='center', wrap_text=True
            )
            cell.border = thin

        ws.row_dimensions[2].height = 18
        ws.row_dimensions[3].height = 28

        # Column widths
        col_widths = [12, 6, 12, 12, 8, 10, 10, 10, 10, 10, 10]
        for col, w in enumerate(col_widths, 1):
            ws.column_dimensions[
                openpyxl.utils.get_column_letter(col)
            ].width = w

        if not rows:
            ws.cell(4, 1, 'No data').font = Font(italic=True, color='888888')
            return

        # Sort by Animal ID then Trial #
        rows_sorted = sorted(rows, key=lambda r: (r['Animal_ID'], r['Trial_Num']))

        keys = [
            'Animal_ID', 'Sex', 'Subject_ID', 'Group_ID', 'Trial_Num',
            'PreCS_AUC', 'PreCS_Ymax',
            'CS_AUC',    'CS_Ymax',
            'PostCS_AUC', 'PostCS_Ymax',
        ]

        prev_animal = None
        shade = False

        for r_idx, row in enumerate(rows_sorted, 4):
            if row['Animal_ID'] != prev_animal:
                shade = not shade
                prev_animal = row['Animal_ID']
            for col, key in enumerate(keys, 1):
                cell = ws.cell(row=r_idx, column=col, value=row[key])
                cell.alignment = center
                cell.border = thin
                if shade:
                    cell.fill = alt_fill

        # Summary block at bottom
        summary_row = len(rows_sorted) + 5
        sum_font = Font(bold=True, size=9)

        # Headers for summary
        ws.cell(summary_row - 1, 1, 'Summary').font = Font(
            bold=True, size=9, color='2E4057'
        )

        for label, func in [
            ('Mean',   np.mean),
            ('SEM',    lambda v: np.std(v) / np.sqrt(len(v))),
            ('Median', np.median),
        ]:
            ws.cell(summary_row, 4, label).font = sum_font
            for col_offset, data_key in enumerate(
                ['PreCS_AUC', 'PreCS_Ymax',
                 'CS_AUC',    'CS_Ymax',
                 'PostCS_AUC', 'PostCS_Ymax'], 0
            ):
                vals = [
                    r[data_key] for r in rows_sorted
                    if isinstance(r[data_key], (int, float))
                    and not np.isnan(float(r[data_key]))
                ]
                val = round(float(func(vals)), 4) if vals else ''
                ws.cell(summary_row, 6 + col_offset, val).font = sum_font
            summary_row += 1

    @staticmethod
    def _fmt(value):
        """Round to 4 dp or return empty string for NaN."""
        if value is None:
            return ''
        try:
            v = float(value)
            if np.isnan(v) or np.isinf(v):
                return ''
            return round(v, 4)
        except (TypeError, ValueError):
            return ''