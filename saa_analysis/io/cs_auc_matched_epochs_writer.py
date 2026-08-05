"""
CS AUC Matched Epochs Writer
=============================
Generates two NEW Excel files for AUC comparison with matched epoch durations:

  Consolidated_Excel/CS_AUC_Matched_Epochs_SAA.xlsx
  Consolidated_Excel/CS_AUC_Matched_Epochs_LTM.xlsx

Each file has one sheet per session for successful trials, one per session
for failed trials (suffix _Failed).

────────────────────────────────────────────────────────────────────────────────
SUCCESSFUL TRIALS  — epoch duration matched per group
────────────────────────────────────────────────────────────────────────────────
  Step 1: Compute one median CS duration per display-group, pooled across
          ALL sessions in the context (SAA1+SAA2+SAA3 for SAA,
          LTM1+LTM2 for LTM).  This is the "group_median".

  Pre-CS  AUC : [-group_median, 0s]   (variable per group, same duration as CS)
  CS      AUC : warp real CS → group_median, then integrate [0, group_median]
  Post-CS AUC (matched) : [AR, AR + group_median]  (same duration as CS/Pre-CS)
  Post-CS AUC (15s)     : [AR, AR+15s] split into 3 × 5s sub-epochs

  All four AUC values are reported per trial.

────────────────────────────────────────────────────────────────────────────────
FAILED TRIALS — fixed 15s windows (unchanged from original)
────────────────────────────────────────────────────────────────────────────────
  Pre-CS  AUC : [-15s, 0s]
  CS      AUC : [0s, 15s]   (no warping — CS is always exactly 15s)
  Post-CS AUC : [15s, 30s]  (full 15s, reported as one value)

NOTE: This file is purely additive — nothing in the existing pipeline is
      modified.  The original CS_AUC_Per_Trial_*.xlsx files are untouched.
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


# ── group-label helpers (identical to cs_auc_writer.py) ─────────────────────

GROUP_LABEL = {
    'PL_SIStag.GCaMP8m':          'WT',
    'PL_SIStag.Tsc2cHET.GCaMP8m': 'cHET',
    'PL_SIStag.Tsc2cKO.GCaMP8m':  'KO',
}


def _parse_group(raw_group):
    """Return (true_group_key, is_excluded)."""
    if raw_group.lower().startswith('exclude'):
        m = re.search(r'\[(.+?)\]', raw_group)
        true = m.group(1).strip() if m else raw_group
        return true, True
    return raw_group, False


def _display_group(raw_group):
    true, excl = _parse_group(raw_group)
    label = GROUP_LABEL.get(true, true)
    return label + ' (excl)' if excl else label


def _short_group(raw_group):
    """Return bare group label without '(excl)' — used as dict key."""
    true, _ = _parse_group(raw_group)
    return GROUP_LABEL.get(true, true)


# ── main class ───────────────────────────────────────────────────────────────

class CSAUCMatchedEpochsWriter:
    """
    Write CS_AUC_Matched_Epochs_SAA.xlsx and CS_AUC_Matched_Epochs_LTM.xlsx.
    Does NOT modify any existing file.
    """

    def __init__(self):
        self.logger = logging.getLogger(self.__class__.__name__)

    # ── public entry ─────────────────────────────────────────────────────────

    def write(self, all_results, cohort_data, output_dir,
              stored_tw_within=None):
        """
        Args:
            all_results      : {mouse_id: {session: results_dict}}
            cohort_data      : from CohortParser
            output_dir       : root output directory
            stored_tw_within : {group_name: {'SAA': {'global_median': float, ...},
                                             'LTM': {'global_median': float, ...}}}
                               If provided, group_median values are read directly
                               from here (same values used in PETHs).
                               If None, falls back to computing from raw trial data.
        """
        if stored_tw_within is None:
            stored_tw_within = {}

        out_dir = Path(output_dir) / 'Consolidated_Excel'
        out_dir.mkdir(parents=True, exist_ok=True)

        # Build mouse → raw-group lookup
        mouse_group_raw = {}
        for cohort_info in cohort_data.values():
            for animal in cohort_info['animals']:
                mouse_group_raw[animal['animal']] = animal.get('group', '')

        for context, sessions in [
            ('SAA', ['SAA1', 'SAA2', 'SAA3']),
            ('LTM', ['LTM1', 'LTM2']),
        ]:
            # ── Step 1: get group medians ─────────────────────────────────
            # Priority: stored_tw_within (matches PETHs exactly)
            # Fallback: compute from raw trial durations (old behaviour)
            group_medians = self._extract_group_medians(
                stored_tw_within, context
            )
            if not group_medians:
                self.logger.info(
                    f"  {context}: stored_tw_within has no medians, "
                    f"falling back to raw computation"
                )
                group_medians = self._compute_group_medians(
                    all_results, mouse_group_raw, sessions
                )

            if not group_medians:
                self.logger.warning(
                    f"No successful-trial CS durations found for {context}, skipping"
                )
                continue

            self.logger.info(
                f"  {context} group medians (from {'PETH' if stored_tw_within else 'raw'}): "
                f"{group_medians}"
            )

            wb = openpyxl.Workbook()
            wb.remove(wb.active)

            for session in sessions:
                rows = self._collect_successful_rows(
                    all_results, mouse_group_raw,
                    session, group_medians
                )
                ws = wb.create_sheet(session)
                self._write_successful_sheet(ws, rows, group_medians)

            for session in sessions:
                rows = self._collect_failed_rows(
                    all_results, mouse_group_raw, session
                )
                ws = wb.create_sheet(f'{session}_Failed')
                self._write_failed_sheet(ws, rows)

            out_path = out_dir / f'CS_AUC_Matched_Epochs_{context}.xlsx'
            wb.save(out_path)
            self.logger.info(f"  ✓ Matched-epoch AUC saved: {out_path}")

    # ── Step 1a: read medians from stored_tw_within (matches PETHs) ──────────

    def _extract_group_medians(self, stored_tw_within, context):
        """
        Read per-group global_median directly from stored_tw_within.
        These are identical to the values used in the PETH plots.

        stored_tw_within structure:
            {group_name: {'SAA': {'global_median': float, ...},
                          'LTM': {'global_median': float, ...}}}

        Returns:
            {short_group_label: global_median_float}  or {} if not available
        """
        group_medians = {}
        for group_name, ctx_dict in stored_tw_within.items():
            ctx_data = ctx_dict.get(context, {})
            gm = ctx_data.get('global_median')
            if gm is not None:
                label = _short_group(group_name)
                group_medians[label] = float(gm)
                self.logger.debug(
                    f"    {label} ({context}): global_median={gm:.4f}s "
                    f"[from stored_tw_within]"
                )
        return group_medians

    # ── Step 1b: fallback — compute medians from raw trial durations ──────────

    def _compute_group_medians(self, all_results, mouse_group_raw, sessions):
        """
        Pool all successful-trial real CS durations per display-group across
        all sessions in the context, then take the median.

        Returns:
            dict  {group_label: median_cs_duration_seconds}
            e.g.  {'WT': 4.72, 'cHET': 3.84}
        """
        group_durations = defaultdict(list)

        for mouse_id, mouse_results in all_results.items():
            raw_group = mouse_group_raw.get(mouse_id, '')
            grp = _short_group(raw_group)

            for session in sessions:
                session_results = mouse_results.get(session)
                if session_results is None:
                    continue

                sf = session_results.get('snippets', {}).get('successful_full')
                if sf is None:
                    continue

                cs_durations = sf.get('cs_durations', [])
                for dur in cs_durations:
                    if not np.isnan(float(dur)):
                        group_durations[grp].append(float(dur))

        group_medians = {}
        for grp, durs in group_durations.items():
            if durs:
                group_medians[grp] = float(np.median(durs))
                self.logger.debug(
                    f"    {grp}: n={len(durs)} trials, "
                    f"median CS={group_medians[grp]:.4f}s"
                )

        return group_medians

    # ── successful trial rows ────────────────────────────────────────────────

    def _collect_successful_rows(self, all_results, mouse_group_raw,
                                  session, group_medians):
        """
        Build one row-dict per successful trial for this session.
        Epoch windows are determined by the mouse's group median.
        """
        rows = []

        for mouse_id, mouse_results in sorted(all_results.items()):
            session_results = mouse_results.get(session)
            if session_results is None:
                continue

            sf = session_results.get('snippets', {}).get('successful_full')
            if sf is None or len(sf.get('snippets', [])) == 0:
                continue

            snippets     = sf['snippets']      # (n_trials, n_timepoints)
            cs_durations = sf['cs_durations']  # real CS duration per trial
            trial_indices = sf.get('trial_indices', list(range(len(snippets))))
            trial_classifications = session_results.get('trial_classifications', [])
            fs = session_results.get('sampling_rate', 1017.25)

            raw_group    = mouse_group_raw.get(mouse_id, '')
            display_grp  = _display_group(raw_group)
            grp_key      = _short_group(raw_group)

            # Use this mouse's group median (fall back to pooled median)
            group_median = group_medians.get(
                grp_key,
                float(np.median(list(group_medians.values())))
            )

            for snippet, cs_dur, trial_idx in zip(
                    snippets, cs_durations, trial_indices):

                # Re-warp CS to group_median
                warped, wt = self._rewarp_one(
                    snippet, float(cs_dur), group_median, int(fs)
                )
                if warped is None:
                    continue

                # ── Pre-CS: [-group_median, 0] ────────────────────────────
                pre_auc = self._auc_window(warped, wt, -group_median, 0.0)

                # ── CS: [0, group_median] ─────────────────────────────────
                cs_auc  = self._auc_window(warped, wt, 0.0, group_median)

                # ── Post-CS matched: [group_median, 2*group_median] ───────
                #    (same duration as Pre-CS and CS)
                post_matched_auc = self._auc_window(
                    warped, wt,
                    group_median, group_median * 2
                )

                # ── Post-CS 15s in 3 × 5s sub-epochs ─────────────────────
                post_s1_auc = self._auc_window(
                    warped, wt,
                    group_median,       group_median + 5.0
                )
                post_s2_auc = self._auc_window(
                    warped, wt,
                    group_median + 5.0, group_median + 10.0
                )
                post_s3_auc = self._auc_window(
                    warped, wt,
                    group_median + 10.0, group_median + 15.0
                )

                # Trial type
                trial_type = 'successful'
                if int(trial_idx) < len(trial_classifications):
                    tc = trial_classifications[int(trial_idx)]
                    trial_type = (tc.get('type', 'successful')
                                  if isinstance(tc, dict) else str(tc))

                rows.append({
                    'Mouse_ID':             mouse_id,
                    'Group':                display_grp,
                    'Session':              session,
                    'Trial_Number':         int(trial_idx) + 1,
                    'Trial_Type':           trial_type,
                    'Real_CS_dur_s':        round(float(cs_dur), 4),
                    'Group_Median_CS_s':    round(group_median, 4),
                    'PreCS_AUC':            self._fmt(pre_auc),
                    'CS_AUC':               self._fmt(cs_auc),
                    'PostCS_Matched_AUC':   self._fmt(post_matched_auc),
                    'PostCS_Sub1_AUC':      self._fmt(post_s1_auc),
                    'PostCS_Sub2_AUC':      self._fmt(post_s2_auc),
                    'PostCS_Sub3_AUC':      self._fmt(post_s3_auc),
                })

        return rows

    # ── failed trial rows ────────────────────────────────────────────────────

    def _collect_failed_rows(self, all_results, mouse_group_raw, session):
        """
        Build one row-dict per failed trial.
        All windows fixed at 15s — no warping.
        """
        CS_DUR = 15.0
        rows = []

        for mouse_id, mouse_results in sorted(all_results.items()):
            session_results = mouse_results.get(session)
            if session_results is None:
                continue

            fd = session_results.get('snippets', {}).get('failed')
            if fd is None or len(fd.get('snippets', [])) == 0:
                continue

            snippets      = fd['snippets']
            snippet_time  = fd['time']
            trial_indices = fd.get('trial_indices', list(range(len(snippets))))
            trial_classifications = session_results.get('trial_classifications', [])

            raw_group   = mouse_group_raw.get(mouse_id, '')
            display_grp = _display_group(raw_group)

            for snippet, trial_idx in zip(snippets, trial_indices):

                pre_auc  = self._auc_window(snippet, snippet_time, -15.0, 0.0)
                cs_auc   = self._auc_window(snippet, snippet_time, 0.0,   CS_DUR)
                post_auc = self._auc_window(snippet, snippet_time,
                                            CS_DUR, CS_DUR + 15.0)

                # Trial type
                trial_type = 'failed'
                if int(trial_idx) < len(trial_classifications):
                    tc = trial_classifications[int(trial_idx)]
                    trial_type = (tc.get('type', 'failed')
                                  if isinstance(tc, dict) else str(tc))

                rows.append({
                    'Mouse_ID':     mouse_id,
                    'Group':        display_grp,
                    'Session':      session,
                    'Trial_Number': int(trial_idx) + 1,
                    'Trial_Type':   trial_type,
                    'PreCS_AUC':    self._fmt(pre_auc),
                    'CS_AUC':       self._fmt(cs_auc),
                    'PostCS_AUC':   self._fmt(post_auc),
                })

        return rows

    # ── rewarp (identical logic to cs_auc_writer._rewarp_one) ────────────────

    def _rewarp_one(self, snippet, cs_dur, target_dur, fs):
        """
        Re-warp a single successful_full snippet (-15 to +30s) so the CS
        region spans exactly target_dur seconds.

        Returns (warped_1d, time_vector) or (None, None).
        """
        n_pre    = int(15.0 * fs)
        n_cs_tgt = max(1, int(np.round(target_dur * fs)))
        n_post   = int(15.0 * fs)

        cs_start = n_pre
        cs_end   = cs_start + max(1, int(np.round(cs_dur * fs)))
        post_end = cs_end + n_post

        if cs_end > len(snippet) or post_end > len(snippet):
            return None, None

        pre_sig  = snippet[:n_pre]
        cs_sig   = snippet[cs_start:cs_end]
        post_sig = snippet[cs_end:post_end]

        # Warp CS region
        if len(cs_sig) == 0:
            warped_cs = np.zeros(n_cs_tgt)
        elif len(cs_sig) == n_cs_tgt:
            warped_cs = cs_sig.copy()
        else:
            orig_t   = np.linspace(0, 1, len(cs_sig))
            target_t = np.linspace(0, 1, n_cs_tgt)
            warped_cs = np.interp(target_t, orig_t, cs_sig)

        def _fit(a, n):
            return a[:n] if len(a) >= n else np.concatenate([a, np.zeros(n - len(a))])

        pre_sig  = _fit(pre_sig,  n_pre)
        post_sig = _fit(post_sig, n_post)

        warped = np.concatenate([pre_sig, warped_cs, post_sig])

        time_pre  = np.linspace(-15.0,      0.0,         n_pre,    endpoint=False)
        time_cs   = np.linspace(0.0,        target_dur,  n_cs_tgt, endpoint=False)
        time_post = np.linspace(target_dur, target_dur + 15.0, n_post)
        wtime = np.concatenate([time_pre, time_cs, time_post])

        return warped, wtime

    # ── AUC helper ───────────────────────────────────────────────────────────

    @staticmethod
    def _auc_window(signal, time, t_start, t_end):
        """AUC via trapezoidal integration over [t_start, t_end)."""
        mask = (time >= t_start) & (time < t_end)
        sig  = signal[mask]
        t    = time[mask]
        if len(sig) == 0:
            return np.nan
        if len(sig) == 1:
            return float(sig[0])
        return float(trapz(sig, t))

    @staticmethod
    def _fmt(v):
        """Round to 4 dp or return 'N/A'."""
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return 'N/A'
        return round(float(v), 4)

    # ── sheet writers ─────────────────────────────────────────────────────────

    def _write_successful_sheet(self, ws, rows, group_medians):
        """Write one successful-trial session sheet."""
        hdr_fill = PatternFill('solid', fgColor='4472C4')
        hdr_font = Font(bold=True, color='FFFFFF', size=10)
        center   = Alignment(horizontal='center', vertical='center')
        thin     = Border(
            left=Side(style='thin'),  right=Side(style='thin'),
            top=Side(style='thin'),   bottom=Side(style='thin')
        )

        # Group-median summary in row 1
        gm_summary = '  |  '.join(
            f"{grp} median={round(med,3)}s"
            for grp, med in sorted(group_medians.items())
        )
        ws.cell(1, 1, f'Group medians (pooled across all sessions): {gm_summary}')
        ws.cell(1, 1).font = Font(italic=True, size=9, color='444444')
        ws.merge_cells(start_row=1, start_column=1,
                       end_row=1,   end_column=13)

        headers = [
            'Mouse ID', 'Group', 'Session', 'Trial #', 'Trial Type',
            'Real CS Duration (s)',
            'Group Median CS (s)',
            'Pre-CS AUC\n[-group_median, 0s]',
            'CS AUC\n[0, group_median]  (warped)',
            'Post-CS AUC (matched)\n[AR, AR+group_median]',
            'Post-CS Sub-epoch 1\n[AR, AR+5s]',
            'Post-CS Sub-epoch 2\n[AR+5s, AR+10s]',
            'Post-CS Sub-epoch 3\n[AR+10s, AR+15s]',
        ]

        for col, h in enumerate(headers, 1):
            cell = ws.cell(row=2, column=col, value=h)
            cell.fill = hdr_fill
            cell.font = hdr_font
            cell.alignment = Alignment(
                horizontal='center', vertical='center', wrap_text=True
            )
            cell.border = thin

        ws.row_dimensions[2].height = 36

        col_widths = [12, 12, 8, 8, 12, 22, 22, 26, 26, 26, 22, 22, 22]
        for col, w in enumerate(col_widths, 1):
            ws.column_dimensions[
                openpyxl.utils.get_column_letter(col)
            ].width = w

        keys = [
            'Mouse_ID', 'Group', 'Session', 'Trial_Number', 'Trial_Type',
            'Real_CS_dur_s', 'Group_Median_CS_s',
            'PreCS_AUC', 'CS_AUC',
            'PostCS_Matched_AUC',
            'PostCS_Sub1_AUC', 'PostCS_Sub2_AUC', 'PostCS_Sub3_AUC',
        ]

        prev_mouse = None
        shade = False
        alt_fill = PatternFill('solid', fgColor='EBF3FB')

        for r_idx, row in enumerate(rows, 3):
            if row['Mouse_ID'] != prev_mouse:
                shade = not shade
                prev_mouse = row['Mouse_ID']
            for col, key in enumerate(keys, 1):
                cell = ws.cell(row=r_idx, column=col, value=row[key])
                cell.alignment = center
                cell.border = thin
                if shade:
                    cell.fill = alt_fill

        # Footer note
        note_row = len(rows) + 5
        note = (
            'Successful trials. Pre-CS and CS windows = group_median duration '
            '(matched). CS signal re-warped to group_median. '
            'Post-CS matched = same duration as CS. '
            'Post-CS sub-epochs 1/2/3 = 5s each up to AR+15s.'
        )
        ws.cell(note_row, 1, note).font = Font(italic=True, size=9)

    def _write_failed_sheet(self, ws, rows):
        """Write one failed-trial session sheet."""
        hdr_fill = PatternFill('solid', fgColor='C9322D')
        hdr_font = Font(bold=True, color='FFFFFF', size=10)
        center   = Alignment(horizontal='center', vertical='center')
        thin     = Border(
            left=Side(style='thin'),  right=Side(style='thin'),
            top=Side(style='thin'),   bottom=Side(style='thin')
        )

        headers = [
            'Mouse ID', 'Group', 'Session', 'Trial #', 'Trial Type',
            'Pre-CS AUC\n[-15s, 0s]',
            'CS AUC\n[0s, 15s]',
            'Post-CS AUC\n[15s, 30s]',
        ]

        for col, h in enumerate(headers, 1):
            cell = ws.cell(row=1, column=col, value=h)
            cell.fill = hdr_fill
            cell.font = hdr_font
            cell.alignment = Alignment(
                horizontal='center', vertical='center', wrap_text=True
            )
            cell.border = thin

        ws.row_dimensions[1].height = 36

        col_widths = [12, 12, 8, 8, 12, 22, 22, 22]
        for col, w in enumerate(col_widths, 1):
            ws.column_dimensions[
                openpyxl.utils.get_column_letter(col)
            ].width = w

        keys = [
            'Mouse_ID', 'Group', 'Session', 'Trial_Number', 'Trial_Type',
            'PreCS_AUC', 'CS_AUC', 'PostCS_AUC',
        ]

        prev_mouse = None
        shade = False
        alt_fill = PatternFill('solid', fgColor='FDECEA')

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

        note_row = len(rows) + 4
        note = (
            'Failed trials. All windows fixed: '
            'Pre-CS=[-15,0s], CS=[0,15s], Post-CS=[15,30s]. No warping.'
        )
        ws.cell(note_row, 1, note).font = Font(italic=True, size=9)