"""
Trial History Excel Writer
===========================
Creates two Excel files for GraphPad Prism import:
  - WT_Trial_History_Data.xlsx
  - cHET_Trial_History_Data.xlsx

Each file has 4 sheets:
  - SAA_Preceded_Failed    : trials preceded by a failed trial, SAA sessions
  - SAA_Preceded_Successful: trials preceded by a successful trial, SAA sessions
  - LTM_Preceded_Failed    : trials preceded by a failed trial, LTM sessions
  - LTM_Preceded_Successful: trials preceded by a successful trial, LTM sessions

Columns per sheet:
  Animal ID | Experiment | Current Trial Type | Peak z-score | AUC

Usage:
  from saa_analysis.processing.trial_history_excel_writer import TrialHistoryExcelWriter
  writer = TrialHistoryExcelWriter()
  writer.write(all_results, cohort_data, output_dir)

IMPORTANT: Standalone file — does NOT modify any existing pipeline files.
"""

import numpy as np
import logging
import re
from pathlib import Path

try:
    from scipy.integrate import trapezoid as trapz
except ImportError:
    from scipy.integrate import trapz

import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side


# ── Group label helpers ───────────────────────────────────────────────────────

GROUP_LABEL = {
    'PL_SIStag.GCaMP8m':          'WT',
    'PL_SIStag.Tsc2cHET.GCaMP8m': 'cHET',
    'PL_SIStag.Tsc2cKO.GCaMP8m':  'KO',
}


def _short_group(raw_group):
    """Return bare WT/cHET/KO label, stripping Exclude prefix."""
    if raw_group.lower().startswith('exclude'):
        m = re.search(r'\[(.+?)\]', raw_group)
        true = m.group(1).strip() if m else raw_group
    else:
        true = raw_group
    return GROUP_LABEL.get(true, true)


# ── Main class ────────────────────────────────────────────────────────────────

class TrialHistoryExcelWriter:
    """
    Write per-trial peak z-score and AUC organized by preceding trial type,
    split into separate Excel files per group (WT, cHET).
    """

    # CS epoch window (seconds relative to CS onset)
    CS_START = 0.0
    CS_END   = 15.0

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
        out_dir = Path(output_dir) / 'Trial_History_Excel'
        out_dir.mkdir(parents=True, exist_ok=True)

        # Build mouse → (short_group, excluded) lookup
        mouse_meta = {}
        for cohort_info in cohort_data.values():
            for animal in cohort_info['animals']:
                mid = animal['animal']
                mouse_meta[mid] = {
                    'group':    _short_group(animal.get('group', '')),
                    'excluded': animal.get('exclude', False),
                }

        # Collect all trials grouped by group → context → preceded_by
        # Structure: data[group][context][preceded_by] = [row_dict, ...]
        from collections import defaultdict
        data = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))

        for mouse_id, mouse_results in all_results.items():
            meta = mouse_meta.get(mouse_id, {})
            if meta.get('excluded', False):
                continue
            grp = meta.get('group', 'Unknown')
            if grp in ('KO', 'Unknown'):
                continue

            for context, sessions in [
                ('SAA', ['SAA1', 'SAA2', 'SAA3']),
                ('LTM', ['LTM1', 'LTM2']),
            ]:
                for session in sessions:
                    session_res = mouse_results.get(session)
                    if session_res is None:
                        continue

                    trials = self._extract_trial_rows(
                        mouse_id, session, session_res
                    )
                    for trial in trials:
                        preceded_by = trial['Preceded_By']
                        data[grp][context][preceded_by].append(trial)

        # Write one Excel file per group
        for grp in ['WT', 'cHET']:
            if grp not in data:
                self.logger.warning(f"No data for group {grp}, skipping")
                continue

            wb = openpyxl.Workbook()
            wb.remove(wb.active)

            for context in ['SAA', 'LTM']:
                for preceded_by in ['Failed', 'Successful']:
                    sheet_name = f'{context}_Preceded_{preceded_by}'
                    ws = wb.create_sheet(sheet_name)
                    rows = data[grp][context].get(preceded_by, [])
                    self._write_sheet(ws, rows, grp, context, preceded_by)
                    self.logger.debug(
                        f"  {grp} {sheet_name}: {len(rows)} trials"
                    )

            out_path = out_dir / f'{grp}_Trial_History_Data.xlsx'
            wb.save(out_path)
            self.logger.info(
                f"  ✓ Saved: {out_path.name} "
                f"(SAA: {len(data[grp]['SAA']['Failed'])} prec-failed, "
                f"{len(data[grp]['SAA']['Successful'])} prec-successful | "
                f"LTM: {len(data[grp]['LTM']['Failed'])} prec-failed, "
                f"{len(data[grp]['LTM']['Successful'])} prec-successful)"
            )

    # ── Trial extraction ──────────────────────────────────────────────────────

    def _extract_trial_rows(self, mouse_id, session, session_res):
        """
        Extract per-trial rows from one session.

        Returns list of dicts with:
          Animal_ID, Experiment, Current_Trial_Type,
          Preceded_By, Peak_Zscore, AUC
        """
        trial_classifications = session_res.get('trial_classifications', [])
        if len(trial_classifications) < 2:
            return []

        rows = []
        fs = session_res.get('sampling_rate', 1017.25)

        # ── Successful trials ─────────────────────────────────────────────
        sf = session_res.get('snippets', {}).get('successful_full')
        if sf is not None and len(sf.get('snippets', [])) > 0:
            snippets      = sf['snippets']
            cs_durations  = sf['cs_durations']
            trial_indices = sf.get('trial_indices',
                                   list(range(len(snippets))))

            # Build time vector for successful_full (-15 to +30s)
            n_total   = snippets.shape[1] if snippets.ndim == 2 else len(snippets[0])
            full_time = np.linspace(-15.0, -15.0 + n_total / fs, n_total)

            for snippet, cs_dur, t_idx in zip(
                    snippets, cs_durations, trial_indices):

                t_idx = int(t_idx)
                if t_idx == 0:
                    continue   # no preceding trial

                # Preceding trial
                prec_tc = trial_classifications[t_idx - 1]
                preceded_by = (prec_tc.get('type', 'unknown')
                               if isinstance(prec_tc, dict) else str(prec_tc))
                if preceded_by not in ('failed', 'successful'):
                    continue
                preceded_by = preceded_by.capitalize()  # 'Failed' / 'Successful'

                # CS window: 0 to actual cs_duration
                cs_end  = min(float(cs_dur), self.CS_END)
                cs_mask = (full_time >= self.CS_START) & (full_time < cs_end)
                if not np.any(cs_mask):
                    continue

                cs_sig  = snippet[cs_mask]
                cs_time = full_time[cs_mask]

                peak = float(np.max(cs_sig))
                auc  = (float(trapz(cs_sig, cs_time))
                        if len(cs_sig) > 1 else float(cs_sig[0]))

                rows.append({
                    'Animal_ID':          mouse_id,
                    'Experiment':         session,
                    'Trial_Number':       t_idx + 1,
                    'Current_Trial_Type': 'Successful',
                    'Preceded_By':        preceded_by,
                    'Peak_Zscore':        round(peak, 4),
                    'AUC':                round(auc,  4),
                })

        # ── Failed trials ─────────────────────────────────────────────────
        fd = session_res.get('snippets', {}).get('failed')
        if fd is not None and len(fd.get('snippets', [])) > 0:
            snippets      = fd['snippets']
            snippet_time  = fd['time']
            trial_indices = fd.get('trial_indices',
                                   list(range(len(snippets))))

            for snippet, t_idx in zip(snippets, trial_indices):
                t_idx = int(t_idx)
                if t_idx == 0:
                    continue

                prec_tc = trial_classifications[t_idx - 1]
                preceded_by = (prec_tc.get('type', 'unknown')
                               if isinstance(prec_tc, dict) else str(prec_tc))
                if preceded_by not in ('failed', 'successful'):
                    continue
                preceded_by = preceded_by.capitalize()

                cs_mask = ((snippet_time >= self.CS_START) &
                           (snippet_time < self.CS_END))
                if not np.any(cs_mask):
                    continue

                cs_sig  = snippet[cs_mask]
                cs_time = snippet_time[cs_mask]

                peak = float(np.max(cs_sig))
                auc  = (float(trapz(cs_sig, cs_time))
                        if len(cs_sig) > 1 else float(cs_sig[0]))

                rows.append({
                    'Animal_ID':          mouse_id,
                    'Experiment':         session,
                    'Trial_Number':       t_idx + 1,
                    'Current_Trial_Type': 'Failed',
                    'Preceded_By':        preceded_by,
                    'Peak_Zscore':        round(peak, 4),
                    'AUC':                round(auc,  4),
                })

        return rows

    # ── Sheet writer ──────────────────────────────────────────────────────────

    def _write_sheet(self, ws, rows, group, context, preceded_by):
        """Write one sheet with header + data rows."""

        # Style definitions
        hdr_color  = '2E4057' if preceded_by == 'Failed' else '1B6CA8'
        hdr_fill   = PatternFill('solid', fgColor=hdr_color)
        hdr_font   = Font(bold=True, color='FFFFFF', size=10)
        center     = Alignment(horizontal='center', vertical='center')
        thin       = Border(
            left=Side(style='thin'),   right=Side(style='thin'),
            top=Side(style='thin'),    bottom=Side(style='thin')
        )
        alt_fill   = PatternFill('solid', fgColor='EBF3FB')

        # Row 1: description
        desc = (
            f'{group}  |  {context}  |  '
            f'Trials preceded by a {preceded_by.upper()} trial  |  '
            f'n = {len(rows)} trials'
        )
        ws.cell(1, 1, desc).font = Font(italic=True, size=9, color='444444')
        ws.merge_cells(start_row=1, start_column=1,
                       end_row=1,   end_column=7)

        # Row 2: headers
        headers = [
            'Animal ID',
            'Experiment',
            'Trial Number',
            'Current Trial Type',
            'Preceded By',
            'Peak z-score\n(CS epoch)',
            'AUC\n(CS epoch)',
        ]
        for col, h in enumerate(headers, 1):
            cell = ws.cell(row=2, column=col, value=h)
            cell.fill = hdr_fill
            cell.font = hdr_font
            cell.alignment = Alignment(
                horizontal='center', vertical='center', wrap_text=True
            )
            cell.border = thin

        ws.row_dimensions[2].height = 30

        # Column widths
        for col, w in enumerate([14, 12, 14, 20, 16, 18, 14], 1):
            ws.column_dimensions[
                openpyxl.utils.get_column_letter(col)
            ].width = w

        if not rows:
            ws.cell(3, 1, 'No data').font = Font(italic=True, color='888888')
            return

        # Sort by Animal ID then Experiment for readability
        rows_sorted = sorted(rows, key=lambda r: (r['Animal_ID'], r['Experiment']))

        keys = ['Animal_ID', 'Experiment', 'Trial_Number',
                'Current_Trial_Type', 'Preceded_By', 'Peak_Zscore', 'AUC']

        prev_animal = None
        shade = False

        for r_idx, row in enumerate(rows_sorted, 3):
            if row['Animal_ID'] != prev_animal:
                shade = not shade
                prev_animal = row['Animal_ID']
            for col, key in enumerate(keys, 1):
                cell = ws.cell(row=r_idx, column=col, value=row[key])
                cell.alignment = center
                cell.border = thin
                if shade:
                    cell.fill = alt_fill

        # Summary rows at the bottom
        summary_row = len(rows_sorted) + 4
        peaks = [r['Peak_Zscore'] for r in rows_sorted
                 if isinstance(r['Peak_Zscore'], (int, float))]
        aucs  = [r['AUC'] for r in rows_sorted
                 if isinstance(r['AUC'], (int, float))]

        summary_font = Font(bold=True, size=9)
        for label, peak_val, auc_val in [
            ('Mean',   np.mean(peaks) if peaks else '',
                       np.mean(aucs)  if aucs  else ''),
            ('SEM',    np.std(peaks)/np.sqrt(len(peaks)) if peaks else '',
                       np.std(aucs)/np.sqrt(len(aucs))   if aucs  else ''),
            ('Median', np.median(peaks) if peaks else '',
                       np.median(aucs)  if aucs  else ''),
        ]:
            ws.cell(summary_row, 5, label).font = summary_font
            ws.cell(summary_row, 6,
                    round(float(peak_val), 4) if isinstance(peak_val, float) else ''
                    ).font = summary_font
            ws.cell(summary_row, 7,
                    round(float(auc_val), 4) if isinstance(auc_val, float) else ''
                    ).font = summary_font
            summary_row += 1