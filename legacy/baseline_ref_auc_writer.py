"""
Baseline Reference AUC Writer  (Task 2 — Excel)
=================================================
Same format as CS_AUC_Per_Trial_SAA.xlsx but with:
  - Pre-CS AUC window : [-1s, 0s]   (1s only, same as new reference point)
  - CS AUC            : [0, global_median] for successful / [0, 15s] for failed
  - Post-CS AUC       : [AR, AR+10s] for successful / [15s, 25s] for failed
  - Ymax              : max z-score in CS window (same window as CS AUC)

The z-score values are identical — only the Pre-CS integration window changes.

Output:
  Consolidated_Excel/CS_AUC_BaselineRef_SAA.xlsx
  Consolidated_Excel/CS_AUC_BaselineRef_LTM.xlsx

Nothing existing is modified.
"""

import numpy as np
import re
import logging
from pathlib import Path
from collections import defaultdict

try:
    from scipy.integrate import trapezoid as trapz
except ImportError:
    from scipy.integrate import trapz

import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side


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


def _fmt(v):
    if v is None or (isinstance(v, float) and (np.isnan(v) or np.isinf(v))):
        return 'N/A'
    return round(float(v), 4)


class BaselineRefAUCWriter:
    """
    Per-trial AUC and Ymax with -1s pre-CS reference window.
    """

    PRE_CS_START  = -1.0   # new reference: 1s before CS onset
    PRE_CS_END    =  0.0
    POST_CS_DUR   = 10.0   # post-CS/AR window

    def __init__(self):
        self.logger = logging.getLogger(self.__class__.__name__)

    # ── Public entry ──────────────────────────────────────────────────────────

    def write(self, all_results, cohort_data, output_dir,
              stored_tw_within=None):
        """
        Args:
            all_results      : {mouse_id: {session: results_dict}}
            cohort_data      : from CohortParser
            output_dir       : root output directory
            stored_tw_within : to get per-group global_median for successful CS window
        """
        out_dir = Path(output_dir) / 'Consolidated_Excel'
        out_dir.mkdir(parents=True, exist_ok=True)

        # Mouse → metadata
        mouse_meta = {}
        for cohort_info in cohort_data.values():
            for animal in cohort_info['animals']:
                mid = animal['animal']
                mouse_meta[mid] = {
                    'group':    _short_group(animal.get('group', '')),
                    'excluded': animal.get('exclude', False),
                }

        for context, sessions in [
            ('SAA', ['SAA1', 'SAA2', 'SAA3']),
            ('LTM', ['LTM1', 'LTM2']),
        ]:
            # Get global medians per group from stored_tw_within
            group_medians = {}
            if stored_tw_within:
                for gname, ctx_dict in stored_tw_within.items():
                    gm = ctx_dict.get(context, {}).get('global_median')
                    if gm is not None:
                        grp = _short_group(gname)
                        group_medians[grp] = float(gm)

            wb = openpyxl.Workbook()
            wb.remove(wb.active)

            for session in sessions:
                # Successful sheet
                rows_s = self._collect_rows(
                    all_results, mouse_meta, session,
                    trial_type='successful', group_medians=group_medians
                )
                ws = wb.create_sheet(session)
                self._write_sheet(ws, rows_s, session, 'successful',
                                  group_medians)

                # Failed sheet
                rows_f = self._collect_rows(
                    all_results, mouse_meta, session,
                    trial_type='failed', group_medians=group_medians
                )
                ws_f = wb.create_sheet(f'{session}_Failed')
                self._write_sheet(ws_f, rows_f, session, 'failed',
                                  group_medians)

            out_path = out_dir / f'CS_AUC_BaselineRef_{context}.xlsx'
            wb.save(out_path)
            self.logger.info(f"  ✓ Baseline-ref AUC saved: {out_path}")

    # ── Row collection ────────────────────────────────────────────────────────

    def _collect_rows(self, all_results, mouse_meta, session,
                      trial_type, group_medians):
        rows = []
        fs_default = 1017.25

        for mouse_id, mouse_results in sorted(all_results.items()):
            meta = mouse_meta.get(mouse_id, {})
            if meta.get('excluded', False):
                continue
            grp = meta.get('group', 'Unknown')
            if grp in ('KO', 'Unknown'):
                continue

            session_res = mouse_results.get(session)
            if session_res is None:
                continue

            fs = session_res.get('sampling_rate', fs_default)
            trial_classifications = session_res.get('trial_classifications', [])

            if trial_type == 'successful':
                sf = session_res.get('snippets', {}).get('successful_full')
                if sf is None or len(sf.get('snippets', [])) == 0:
                    continue

                snippets      = sf['snippets']
                cs_durations  = sf['cs_durations']
                trial_indices = sf.get('trial_indices',
                                       list(range(len(snippets))))

                n_total = snippets.shape[1] if snippets.ndim == 2 else len(snippets[0])
                full_time = np.linspace(-15.0, -15.0 + n_total / fs, n_total)

                # CS window = group global median (or per-trial cs_dur if no median)
                cs_window = group_medians.get(grp, None)

                for snippet, cs_dur, t_idx in zip(
                        snippets, cs_durations, trial_indices):
                    t_idx = int(t_idx)

                    tc = trial_classifications[t_idx] if t_idx < len(
                        trial_classifications) else {}
                    real_cs = float(cs_dur)
                    cs_end  = cs_window if cs_window else real_cs

                    # Pre-CS: -1 to 0
                    pre_auc, pre_ymax = self._epoch_metrics(
                        snippet, full_time, self.PRE_CS_START, self.PRE_CS_END
                    )
                    # CS: 0 to cs_end
                    cs_auc, cs_ymax = self._epoch_metrics(
                        snippet, full_time, 0.0, cs_end
                    )
                    # Post-CS: cs_dur to cs_dur + 10s (anchored to actual AR)
                    post_auc, post_ymin = self._epoch_metrics_ymin(
                        snippet, full_time, real_cs, real_cs + self.POST_CS_DUR
                    )

                    rows.append({
                        'Mouse_ID':    mouse_id,
                        'Group':       grp,
                        'Session':     session,
                        'Trial_Num':   t_idx + 1,
                        'Trial_Type':  'successful',
                        'Real_CS_dur': _fmt(real_cs),
                        'CS_Window':   _fmt(cs_end),
                        'PreCS_AUC':   _fmt(pre_auc),
                        'PreCS_Ymax':  _fmt(pre_ymax),
                        'CS_AUC':      _fmt(cs_auc),
                        'CS_Ymax':     _fmt(cs_ymax),
                        'PostCS_AUC':  _fmt(post_auc),
                        'PostCS_Ymin': _fmt(post_ymin),
                    })

            else:  # failed
                fd = session_res.get('snippets', {}).get('failed')
                if fd is None or len(fd.get('snippets', [])) == 0:
                    continue

                snippets      = fd['snippets']
                snippet_time  = fd['time']
                trial_indices = fd.get('trial_indices',
                                       list(range(len(snippets))))

                for snippet, t_idx in zip(snippets, trial_indices):
                    t_idx = int(t_idx)

                    pre_auc, pre_ymax = self._epoch_metrics(
                        snippet, snippet_time, self.PRE_CS_START, self.PRE_CS_END
                    )
                    cs_auc, cs_ymax = self._epoch_metrics(
                        snippet, snippet_time, 0.0, 15.0
                    )
                    post_auc, post_ymin = self._epoch_metrics_ymin(
                        snippet, snippet_time, 15.0, 15.0 + self.POST_CS_DUR
                    )

                    rows.append({
                        'Mouse_ID':    mouse_id,
                        'Group':       grp,
                        'Session':     session,
                        'Trial_Num':   t_idx + 1,
                        'Trial_Type':  'failed',
                        'Real_CS_dur': '15.0',
                        'CS_Window':   '15.0',
                        'PreCS_AUC':   _fmt(pre_auc),
                        'PreCS_Ymax':  _fmt(pre_ymax),
                        'CS_AUC':      _fmt(cs_auc),
                        'CS_Ymax':     _fmt(cs_ymax),
                        'PostCS_AUC':  _fmt(post_auc),
                        'PostCS_Ymin': _fmt(post_ymin),
                    })

        return rows

    # ── Epoch helpers ─────────────────────────────────────────────────────────

    def _epoch_metrics(self, signal, time, t_start, t_end):
        mask = (time >= t_start) & (time < t_end)
        if not np.any(mask):
            return np.nan, np.nan
        sig = signal[mask]
        t   = time[mask]
        auc  = float(trapz(sig, t)) if len(sig) > 1 else float(sig[0])
        ymax = float(np.max(sig))
        return auc, ymax

    def _epoch_metrics_ymin(self, signal, time, t_start, t_end):
        """For post-CS/AR: return AUC and Ymin (min value)."""
        mask = (time >= t_start) & (time < t_end)
        if not np.any(mask):
            return np.nan, np.nan
        sig = signal[mask]
        t   = time[mask]
        auc  = float(trapz(sig, t)) if len(sig) > 1 else float(sig[0])
        ymin = float(np.min(sig))
        return auc, ymin

    # ── Sheet writer ──────────────────────────────────────────────────────────

    def _write_sheet(self, ws, rows, session, trial_type, group_medians):
        hdr_color = '2E4057' if trial_type == 'failed' else '1B6CA8'
        hdr_fill  = PatternFill('solid', fgColor=hdr_color)
        hdr_font  = Font(bold=True, color='FFFFFF', size=10)
        center    = Alignment(horizontal='center', vertical='center')
        thin      = Border(
            left=Side(style='thin'),   right=Side(style='thin'),
            top=Side(style='thin'),    bottom=Side(style='thin'),
        )
        alt_fill = PatternFill('solid', fgColor='EBF3FB')

        # Row 1: description
        gm_str = '  |  '.join(
            f"{g}: CS window={round(v,3)}s"
            for g, v in sorted(group_medians.items())
        ) if group_medians else 'N/A'
        desc = (
            f"{session}  |  {trial_type.capitalize()} trials  |  "
            f"Pre-CS = [-1s, 0s]  |  Group medians: {gm_str}"
        )
        ws.cell(1, 1, desc).font = Font(italic=True, size=9, color='444444')
        ws.merge_cells(start_row=1, start_column=1,
                       end_row=1,   end_column=13)

        headers = [
            'Mouse ID', 'Group', 'Session', 'Trial #', 'Trial Type',
            'Real CS Duration (s)', 'CS Window (s)',
            'Pre-CS AUC\n[-1s to 0s]',
            'Pre-CS Ymax\n[-1s to 0s]',
            'CS AUC\n[0 to CS window]',
            'CS Ymax\n[0 to CS window]',
            'Post-CS AUC\n[AR, AR+10s]',
            'Post-CS Ymin\n[AR, AR+10s]',
        ]
        for col, h in enumerate(headers, 1):
            cell = ws.cell(2, col, h)
            cell.fill = hdr_fill
            cell.font = hdr_font
            cell.alignment = Alignment(
                horizontal='center', vertical='center', wrap_text=True
            )
            cell.border = thin
        ws.row_dimensions[2].height = 36

        col_widths = [12, 8, 9, 8, 12, 22, 16, 20, 20, 22, 22, 20, 22]
        for col, w in enumerate(col_widths, 1):
            ws.column_dimensions[
                openpyxl.utils.get_column_letter(col)
            ].width = w

        if not rows:
            ws.cell(3, 1, 'No data').font = Font(italic=True, color='888888')
            return

        keys = ['Mouse_ID', 'Group', 'Session', 'Trial_Num', 'Trial_Type',
                'Real_CS_dur', 'CS_Window',
                'PreCS_AUC', 'PreCS_Ymax',
                'CS_AUC', 'CS_Ymax',
                'PostCS_AUC', 'PostCS_Ymin']

        prev = None
        shade = False
        for r_idx, row in enumerate(rows, 3):
            if row['Mouse_ID'] != prev:
                shade = not shade
                prev = row['Mouse_ID']
            for col, key in enumerate(keys, 1):
                cell = ws.cell(r_idx, col, row[key])
                cell.alignment = center
                cell.border = thin
                if shade:
                    cell.fill = alt_fill