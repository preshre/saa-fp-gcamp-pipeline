"""
CS AUC Writer — Tasks 3 + 4
============================
For every mouse × session × successful trial, computes:
  - CS_AUC   : area under the globally-warped CS signal  [0, global_median]
  - Ymax1    : peak in first half  [0,              global_median/2]
  - Ymax2    : peak in second half [global_median/2, global_median]
  - Real_CS_duration : actual (un-warped) CS duration — metadata only

All metrics are computed on the globally re-warped signal so every trial's
CS region is the same length and directly comparable.

Outputs:
  Consolidated_Excel/CS_AUC_Per_Trial_SAA.xlsx   (one sheet per session)
  Consolidated_Excel/CS_AUC_Per_Trial_LTM.xlsx
"""

import numpy as np
import re
import logging
from pathlib import Path

try:
    from scipy.integrate import trapezoid as trapz
except ImportError:
    from scipy.integrate import trapz

import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side


# ── group label helpers ──────────────────────────────────────────────────────

GROUP_LABEL = {
    'PL_SIStag.GCaMP8m':          'WT',
    'PL_SIStag.Tsc2cHET.GCaMP8m': 'cHET',
    'PL_SIStag.Tsc2cKO.GCaMP8m':  'KO',
}


def _parse_group(raw_group):
    """Strip 'Exclude [...]' prefix and return (true_group_name, is_excluded)."""
    if raw_group.lower().startswith('exclude'):
        m = re.search(r'\[(.+?)\]', raw_group)
        true = m.group(1).strip() if m else raw_group
        return true, True
    return raw_group, False


def _display_group(raw_group):
    true, excl = _parse_group(raw_group)
    label = GROUP_LABEL.get(true, true)
    return label + ' (excl)' if excl else label


class CSAUCWriter:
    """
    Compute CS AUC, Ymax1, Ymax2 per trial and write to Excel.
    """

    def __init__(self):
        self.logger = logging.getLogger(self.__class__.__name__)

    # ── public entry ─────────────────────────────────────────────────────────

    def write(self, all_results, cohort_data,
              global_median_saa, global_median_ltm, output_dir):
        """
        Args:
            all_results        : {mouse_id: {session: results_dict}}
            cohort_data        : from CohortParser
            global_median_saa  : universal global median CS (s) for SAA
            global_median_ltm  : universal global median CS (s) for LTM
            output_dir         : root output directory
        """
        out_dir = Path(output_dir) / 'Consolidated_Excel'
        out_dir.mkdir(parents=True, exist_ok=True)

        # Build mouse→group lookup
        mouse_group_raw = {}
        for cohort_info in cohort_data.values():
            for animal in cohort_info['animals']:
                mouse_group_raw[animal['animal']] = animal.get('group', '')

        for context, sessions, global_median in [
            ('SAA', ['SAA1', 'SAA2', 'SAA3'], global_median_saa),
            ('LTM', ['LTM1', 'LTM2'],         global_median_ltm),
        ]:
            if global_median is None:
                self.logger.warning(
                    f"No global median for {context}, skipping AUC spreadsheet"
                )
                continue

            wb = openpyxl.Workbook()
            wb.remove(wb.active)

            # Successful trials — one sheet per session
            for session in sessions:
                rows = self._collect_session_rows(
                    all_results, mouse_group_raw,
                    session, global_median
                )
                ws = wb.create_sheet(session)
                self._write_sheet(ws, rows, global_median, is_failed=False)

            # Failed trials — one sheet per session (separate tab)
            for session in sessions:
                rows = self._collect_failed_rows(
                    all_results, mouse_group_raw, session
                )
                ws = wb.create_sheet(f'{session}_Failed')
                self._write_sheet(ws, rows, global_median=None, is_failed=True)

            out_path = out_dir / f'CS_AUC_Per_Trial_{context}.xlsx'
            wb.save(out_path)
            self.logger.info(f"  ✓ CS AUC saved: {out_path}")

    # ── per-session data collection ──────────────────────────────────────────

    def _collect_session_rows(self, all_results, mouse_group_raw,
                               session, global_median):
        """
        Return list of row-dicts for one session, all mice.
        """
        rows = []

        for mouse_id, mouse_results in sorted(all_results.items()):
            session_results = mouse_results.get(session)
            if session_results is None:
                continue

            sf = session_results.get('snippets', {}).get('successful_full')
            if sf is None or len(sf.get('snippets', [])) == 0:
                continue

            snippets        = sf['snippets']       # (n_trials, n_timepoints)
            cs_durations    = sf['cs_durations']   # (n_trials,) real CS dur
            trial_indices   = sf.get('trial_indices', list(range(len(snippets))))
            trial_classifications = session_results.get('trial_classifications', [])
            fs = session_results.get('sampling_rate', 1017.25)

            raw_group    = mouse_group_raw.get(mouse_id, '')
            display_grp  = _display_group(raw_group)

            for arr_pos, (snippet, cs_dur, trial_idx) in enumerate(
                    zip(snippets, cs_durations, trial_indices)):

                # Re-warp this single trial to global_median
                warped, wt = self._rewarp_one(
                    snippet, float(cs_dur), global_median, int(fs)
                )
                if warped is None:
                    continue

                # CS region on the warped timeline: [0, global_median]
                cs_mask  = (wt >= 0) & (wt < global_median)
                cs_sig   = warped[cs_mask]
                cs_t     = wt[cs_mask]

                if len(cs_sig) == 0:
                    continue

                mid = global_median / 2.0
                h1_mask = cs_t < mid
                h2_mask = cs_t >= mid

                auc   = float(trapz(cs_sig, cs_t)) if len(cs_sig) > 1 else float(cs_sig[0])
                ymax1 = float(np.max(cs_sig[h1_mask])) if np.any(h1_mask) else np.nan
                ymax2 = float(np.max(cs_sig[h2_mask])) if np.any(h2_mask) else np.nan

                # Trial type from classifications
                trial_type = 'unknown'
                if trial_idx < len(trial_classifications):
                    tc = trial_classifications[trial_idx]
                    trial_type = tc.get('type', 'unknown') if isinstance(tc, dict) else str(tc)

                # Ymax = max of the two half-maxima
                ymax_vals = [v for v in [ymax1, ymax2] if not np.isnan(v)]
                ymax_overall = float(max(ymax_vals)) if ymax_vals else np.nan

                # ── Pre-CS AUC: [-10s, 0s] on warped timeline ─────────────
                pre_mask = (wt >= -10.0) & (wt < 0.0)
                pre_sig  = warped[pre_mask]
                pre_t    = wt[pre_mask]
                pre_auc  = float(trapz(pre_sig, pre_t)) if len(pre_sig) > 1 else (float(pre_sig[0]) if len(pre_sig) == 1 else np.nan)

                # ── Post-CS AUC: [global_median, global_median+10s] ────────
                post_mask = (wt >= global_median) & (wt < global_median + 10.0)
                post_sig  = warped[post_mask]
                post_t    = wt[post_mask]
                post_auc  = float(trapz(post_sig, post_t)) if len(post_sig) > 1 else (float(post_sig[0]) if len(post_sig) == 1 else np.nan)
                post_ymin = float(np.min(post_sig)) if len(post_sig) > 0 else np.nan

                rows.append({
                    'Mouse_ID':         mouse_id,
                    'Group':            display_grp,
                    'Session':          session,
                    'Trial_Number':     int(trial_idx) + 1,
                    'Trial_Type':       trial_type,
                    'Real_CS_dur_s':    round(float(cs_dur), 4),
                    'Global_Median_s':  round(global_median, 4),
                    'Pre_CS_AUC':       round(pre_auc, 4) if not np.isnan(pre_auc) else 'N/A',
                    'CS_AUC':           round(auc,   4),
                    'Ymax1_first_half': round(ymax1, 4) if not np.isnan(ymax1) else 'N/A',
                    'Ymax2_second_half':round(ymax2, 4) if not np.isnan(ymax2) else 'N/A',
                    'Ymax':             round(ymax_overall, 4) if not np.isnan(ymax_overall) else 'N/A',
                    'Post_CS_AUC':      round(post_auc,  4) if not np.isnan(post_auc)  else 'N/A',
                    'Post_CS_Ymin':     round(post_ymin, 4) if not np.isnan(post_ymin) else 'N/A',
                })

        return rows

    # ── rewarp one trial ─────────────────────────────────────────────────────


    def _collect_failed_rows(self, all_results, mouse_group_raw, session):
        """
        Return list of row-dicts for failed trials in one session.
        Uses failed snippets directly (already CS-anchored, -15 to +30s).
        CS is fixed at 15s — no warping needed.

        Computes:
          Pre_CS_AUC  : AUC over [-10s, 0s]
          CS_AUC      : AUC over [0s,  15s]
          Ymax1       : max in [0s, 7.5s]
          Ymax2       : max in [7.5s, 15s]
          Ymax        : max(Ymax1, Ymax2)
          Post_CS_AUC : AUC over [15s, 25s]
          Post_CS_Ymin: min in [15s, 25s]
        """
        CS_DUR = 15.0   # fixed for all failed trials
        rows = []

        for mouse_id, mouse_results in sorted(all_results.items()):
            session_results = mouse_results.get(session)
            if session_results is None:
                continue

            failed_data = session_results.get('snippets', {}).get('failed')
            if failed_data is None or len(failed_data.get('snippets', [])) == 0:
                continue

            snippets        = failed_data['snippets']    # (n_trials, n_timepoints)
            snippet_time    = failed_data['time']        # 1-D time vector
            trial_indices   = failed_data.get('trial_indices', list(range(len(snippets))))
            trial_classifications = session_results.get('trial_classifications', [])

            raw_group   = mouse_group_raw.get(mouse_id, '')
            display_grp = _display_group(raw_group)

            for snippet, trial_idx in zip(snippets, trial_indices):
                # Pre-CS: [-10, 0s]
                pre_mask = (snippet_time >= -10.0) & (snippet_time < 0.0)
                pre_sig  = snippet[pre_mask]
                pre_t    = snippet_time[pre_mask]
                pre_auc  = float(trapz(pre_sig, pre_t)) if len(pre_sig) > 1 else (float(pre_sig[0]) if len(pre_sig) == 1 else np.nan)

                # CS: [0, 15s]
                cs_mask  = (snippet_time >= 0.0) & (snippet_time < CS_DUR)
                cs_sig   = snippet[cs_mask]
                cs_t     = snippet_time[cs_mask]
                cs_auc   = float(trapz(cs_sig, cs_t)) if len(cs_sig) > 1 else (float(cs_sig[0]) if len(cs_sig) == 1 else np.nan)

                # Ymax1/2 split at 7.5s
                h1_mask  = (cs_t < 7.5)
                h2_mask  = (cs_t >= 7.5)
                ymax1    = float(np.max(cs_sig[h1_mask])) if np.any(h1_mask) else np.nan
                ymax2    = float(np.max(cs_sig[h2_mask])) if np.any(h2_mask) else np.nan
                ymax_vals = [v for v in [ymax1, ymax2] if not np.isnan(v)]
                ymax_overall = float(max(ymax_vals)) if ymax_vals else np.nan

                # Post-CS: [15, 25s]
                post_mask = (snippet_time >= CS_DUR) & (snippet_time < CS_DUR + 10.0)
                post_sig  = snippet[post_mask]
                post_t    = snippet_time[post_mask]
                post_auc  = float(trapz(post_sig, post_t)) if len(post_sig) > 1 else (float(post_sig[0]) if len(post_sig) == 1 else np.nan)
                post_ymin = float(np.min(post_sig)) if len(post_sig) > 0 else np.nan

                # Trial type from classifications
                trial_type = 'failed'
                if int(trial_idx) < len(trial_classifications):
                    tc = trial_classifications[int(trial_idx)]
                    trial_type = tc.get('type', 'failed') if isinstance(tc, dict) else str(tc)

                rows.append({
                    'Mouse_ID':         mouse_id,
                    'Group':            display_grp,
                    'Session':          session,
                    'Trial_Number':     int(trial_idx) + 1,
                    'Trial_Type':       trial_type,
                    'Real_CS_dur_s':    CS_DUR,
                    'Global_Median_s':  'N/A (fixed 15s)',
                    'Pre_CS_AUC':       round(pre_auc,  4) if not np.isnan(pre_auc)  else 'N/A',
                    'CS_AUC':           round(cs_auc,   4) if not np.isnan(cs_auc)   else 'N/A',
                    'Ymax1_first_half': round(ymax1,    4) if not np.isnan(ymax1)    else 'N/A',
                    'Ymax2_second_half':round(ymax2,    4) if not np.isnan(ymax2)    else 'N/A',
                    'Ymax':             round(ymax_overall, 4) if not np.isnan(ymax_overall) else 'N/A',
                    'Post_CS_AUC':      round(post_auc,  4) if not np.isnan(post_auc)  else 'N/A',
                    'Post_CS_Ymin':     round(post_ymin, 4) if not np.isnan(post_ymin) else 'N/A',
                })

        return rows

    def _rewarp_one(self, snippet, cs_dur, global_median_cs, fs):
        """
        Re-warp a single successful_full snippet to global_median_cs.

        snippet  : 1-D array spanning -15s to +30s relative to CS onset
        cs_dur   : actual CS duration for this trial (s)
        Returns (warped_1d, time_vector) or (None, None).
        """
        n_pre    = int(15.0 * fs)
        n_cs_tgt = max(1, int(np.round(global_median_cs * fs)))
        n_post   = int(15.0 * fs)

        cs_start = n_pre
        cs_end   = cs_start + max(1, int(np.round(cs_dur * fs)))
        post_end = cs_end + n_post

        if cs_end > len(snippet) or post_end > len(snippet):
            return None, None

        pre_sig  = snippet[:n_pre]
        cs_sig   = snippet[cs_start:cs_end]
        post_sig = snippet[cs_end:post_end]

        if len(cs_sig) == 0:
            warped_cs = np.zeros(n_cs_tgt)
        elif len(cs_sig) == n_cs_tgt:
            warped_cs = cs_sig.copy()
        else:
            orig_t   = np.linspace(0, 1, len(cs_sig))
            target_t = np.linspace(0, 1, n_cs_tgt)
            warped_cs = np.interp(target_t, orig_t, cs_sig)

        def fit(a, n):
            return a[:n] if len(a) >= n else np.concatenate([a, np.zeros(n-len(a))])

        pre_sig  = fit(pre_sig,  n_pre)
        post_sig = fit(post_sig, n_post)

        warped = np.concatenate([pre_sig, warped_cs, post_sig])

        time_pre  = np.linspace(-15.0, 0.0,  n_pre,    endpoint=False)
        time_cs   = np.linspace(0.0,   global_median_cs, n_cs_tgt, endpoint=False)
        time_post = np.linspace(global_median_cs,
                                 global_median_cs + 15.0, n_post)
        wtime = np.concatenate([time_pre, time_cs, time_post])

        return warped, wtime

    # ── sheet writing ─────────────────────────────────────────────────────────

    def _write_sheet(self, ws, rows, global_median, is_failed=False):
        """Write one session sheet."""
        # Styling
        hdr_fill = PatternFill('solid', fgColor='4472C4')
        hdr_font = Font(bold=True, color='FFFFFF', size=10)
        center   = Alignment(horizontal='center', vertical='center')
        thin     = Border(
            left=Side(style='thin'), right=Side(style='thin'),
            top=Side(style='thin'),  bottom=Side(style='thin')
        )

        if is_failed:
            gm_label = 'CS Duration (fixed 15s)'
            ymax1_label = 'Ymax1 [0 – 7.5s]'
            ymax2_label = 'Ymax2 [7.5 – 15s]'
        else:
            gm_val = round(global_median, 3) if global_median else 'N/A'
            gm_label = f'Global Median (s) = {gm_val}'
            ymax1_label = f'Ymax1 [0 – {round(global_median/2,2)}s]' if global_median else 'Ymax1 (first half)'
            ymax2_label = f'Ymax2 [{round(global_median/2,2)} – {round(global_median,2)}s]' if global_median else 'Ymax2 (second half)'

        headers = [
            'Mouse ID', 'Group', 'Session', 'Trial #', 'Trial Type',
            'Real CS Duration (s)',
            gm_label,
            'Pre-CS AUC [-10s to 0s]',
            'CS AUC',
            ymax1_label,
            ymax2_label,
            'Ymax (max of Ymax1, Ymax2)',
            'Post-CS AUC [0 to +10s after CS end]',
            'Post-CS Ymin [0 to +10s after CS end]',
        ]

        # Header row
        for col, h in enumerate(headers, 1):
            cell = ws.cell(row=1, column=col, value=h)
            cell.fill = hdr_fill
            cell.font = hdr_font
            cell.alignment = center
            cell.border = thin

        # Column widths
        col_widths = [12, 12, 8, 9, 12, 22, 24, 24, 12, 22, 22, 24, 28, 28]
        for col, w in enumerate(col_widths, 1):
            ws.column_dimensions[
                openpyxl.utils.get_column_letter(col)
            ].width = w

        # Data rows
        keys = [
            'Mouse_ID', 'Group', 'Session', 'Trial_Number', 'Trial_Type',
            'Real_CS_dur_s', 'Global_Median_s',
            'Pre_CS_AUC',
            'CS_AUC', 'Ymax1_first_half', 'Ymax2_second_half', 'Ymax',
            'Post_CS_AUC', 'Post_CS_Ymin',
        ]

        # Alternate row shading by mouse
        prev_mouse = None
        shade = False
        alt_fill = PatternFill('solid', fgColor='EBF3FB')

        for r_idx, row in enumerate(rows, 2):
            if row['Mouse_ID'] != prev_mouse:
                shade = not shade
                prev_mouse = row['Mouse_ID']

            for col, key in enumerate(keys, 1):
                cell = ws.cell(row=r_idx, column=col, value=row[key])
                cell.alignment = center
                cell.border = thin
                if shade:
                    cell.fill = alt_fill

        # Info row at bottom
        info_row = len(rows) + 3
        if is_failed:
            note = ('Failed trials: CS always 15s (no warping). '
                    'Pre-CS AUC = [-10,0s], CS AUC = [0,15s], Post-CS = [15,25s].')
        else:
            gm_v = round(global_median, 3) if global_median else 'N/A'
            note = (f'Successful trials: CS re-warped to global_median={gm_v}s. '
                    f'Pre-CS AUC = [-10,0s], Post-CS AUC/Ymin = [AR, AR+10s].')
        ws.cell(row=info_row, column=1, value=note).font = Font(italic=True, size=9)