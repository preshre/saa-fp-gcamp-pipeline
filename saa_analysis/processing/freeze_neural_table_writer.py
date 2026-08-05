"""
Freeze-Neural Correlation Table Writer — Task 5
================================================
For each mouse × session, computes mean % freezing and mean dF/F (z-scored,
Savitzky-Golay smoothed) at each 1-second time bin from Pre-CS through Post-AR.

The time axis uses the globally re-warped CS reference so bins are consistent
across all mice and sessions:
  Pre-CS  : bins at -5, -4, -3, -2, -1  (5 bins, real time)
  CS      : bins at 0 … ceil(global_median)-1  (warped, same for all)
  Post-AR : bins at global_median … global_median+14  (15 bins, real time)

For the neural dF/F:
  - Uses the globally re-warped successful_full snippets (same warping as AUC)
  - Each 1-second bin: mean of all samples in that bin, averaged across trials

For the % freeze:
  - Uses freeze CSVs found in freeze_data_root (one per session, one row per mouse)
  - CS onset in freeze reference taken from timing Excel (same logic as behavior panel)
  - Pre-CS bins: index by cs_onset_excel + bin_offset
  - Post-AR bins: index by ar_onset_excel + bin_offset_from_ar

Outputs:
  Consolidated_Excel/Freeze_Neural_Correlation/Freeze_Neural_SAA.xlsx
  Consolidated_Excel/Freeze_Neural_Correlation/Freeze_Neural_LTM.xlsx

Long-format: one row per (Mouse ID, Group, Session, Time_bin_start, ...)
"""

import numpy as np
import re
import csv
import logging
from pathlib import Path

import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
import pandas as pd


# ── group label helpers ──────────────────────────────────────────────────────

GROUP_LABEL = {
    'PL_SIStag.GCaMP8m':          'WT',
    'PL_SIStag.Tsc2cHET.GCaMP8m': 'cHET',
    'PL_SIStag.Tsc2cKO.GCaMP8m':  'KO',
}


def _parse_group(raw_group):
    if raw_group.lower().startswith('exclude'):
        m = re.search(r'\[(.+?)\]', raw_group)
        true = m.group(1).strip() if m else raw_group
        return true, True
    return raw_group, False


def _display_group(raw_group):
    true, excl = _parse_group(raw_group)
    label = GROUP_LABEL.get(true, true)
    return label + ' (excl)' if excl else label


class FreezeNeuralTableWriter:
    """
    Build per-second freeze / dF/F correlation tables for SAA and LTM.
    """

    def __init__(self, freeze_data_root, output_dir):
        self.freeze_data_root = Path(freeze_data_root)
        self.output_dir       = Path(output_dir)
        self.logger           = logging.getLogger(self.__class__.__name__)

        # Caches
        self._freeze_cache = {}   # {session: {mouse_id: np.array}}
        self._excel_cache  = {}   # {excel_path|session: DataFrame}

    # ── public entry ─────────────────────────────────────────────────────────

    def write(self, all_results, cohort_data,
              global_median_saa, global_median_ltm):
        """
        Generate both SAA and LTM tables.

        Each Excel file contains two sheets:
          Sheet 1 (<context>_Successful) : successful trials, time-warped to global median
          Sheet 2 (<context>_Failed)     : failed trials, fixed 15s CS axis

        Args:
            all_results        : {mouse_id: {session: results_dict}}
            cohort_data        : from CohortParser
            global_median_saa  : universal global median CS (s) for SAA
            global_median_ltm  : universal global median CS (s) for LTM
        """
        out_dir = self.output_dir / 'Consolidated_Excel' / 'Freeze_Neural_Correlation'
        out_dir.mkdir(parents=True, exist_ok=True)

        # Build mouse→raw_group lookup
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
                    f"No global median for {context}, "
                    f"skipping freeze-neural table"
                )
                continue

            # ── Successful rows (time-warped) ─────────────────────────────
            successful_rows = []
            for session in sessions:
                self.logger.debug(
                    f"  Freeze-neural table: {context} {session} successful ..."
                )
                for mouse_id in sorted(all_results.keys()):
                    session_results = all_results[mouse_id].get(session)
                    if session_results is None:
                        continue
                    raw_group   = mouse_group_raw.get(mouse_id, '')
                    display_grp = _display_group(raw_group)
                    rows = self._compute_mouse_session_rows(
                        mouse_id, display_grp, session,
                        session_results, global_median
                    )
                    successful_rows.extend(rows)

            # ── Failed rows (fixed axis, no warping) ──────────────────────
            failed_rows = []
            for session in sessions:
                self.logger.debug(
                    f"  Freeze-neural table: {context} {session} failed ..."
                )
                for mouse_id in sorted(all_results.keys()):
                    session_results = all_results[mouse_id].get(session)
                    if session_results is None:
                        continue
                    raw_group   = mouse_group_raw.get(mouse_id, '')
                    display_grp = _display_group(raw_group)
                    rows = self._compute_mouse_session_rows_failed(
                        mouse_id, display_grp, session, session_results
                    )
                    failed_rows.extend(rows)

            if not successful_rows and not failed_rows:
                self.logger.warning(
                    f"  No rows generated for {context}, skipping"
                )
                continue

            out_path = out_dir / f'Freeze_Neural_{context}.xlsx'
            self._write_excel_two_sheets(
                out_path,
                successful_rows=successful_rows,
                failed_rows=failed_rows,
                global_median=global_median,
                context=context,
            )
            self.logger.info(
                f"  ✓ Freeze-neural table saved: {out_path} "
                f"(successful: {len(successful_rows)} rows, "
                f"failed: {len(failed_rows)} rows)"
            )

    # ── per-mouse × session ───────────────────────────────────────────────────

    def _compute_mouse_session_rows(self, mouse_id, display_grp, session,
                                     session_results, global_median):
        """
        Build table rows for one mouse × session.

        Each row = one 1-second time bin.
        Returns list of dicts.
        """
        rows = []

        # ── Neural: get successful_full snippets ──────────────────────────
        sf = session_results.get('snippets', {}).get('successful_full')
        if sf is None or len(sf.get('snippets', [])) == 0:
            return rows

        snippets        = sf['snippets']      # (n_trials, n_timepoints)
        cs_durations    = sf['cs_durations']  # (n_trials,) real CS dur
        trial_indices   = sf.get('trial_indices', list(range(len(snippets))))
        fs              = session_results.get('sampling_rate', 1017.25)

        # Re-warp each trial to global_median
        all_warped = []
        wtime      = None
        for snippet, cs_dur in zip(snippets, cs_durations):
            w, wt = self._rewarp_one(snippet, float(cs_dur), global_median, int(fs))
            if w is not None:
                all_warped.append(w)
                if wtime is None:
                    wtime = wt

        if not all_warped or wtime is None:
            return rows

        all_warped = np.array(all_warped)   # (n_valid, n_pts)
        n_trials   = len(all_warped)

        # ── Freeze: load signal + get CS onset times in freeze reference ──
        freeze_signal = self._load_freeze_signal(mouse_id, session)
        excel_entry, excel_exit = self._get_excel_times(
            mouse_id, session, len(cs_durations)
        )
        has_freeze = (
            freeze_signal is not None
            and excel_entry is not None
            and excel_exit is not None
        )

        # ── Build time bins ───────────────────────────────────────────────
        # Pre-CS: bins at integers from -5 to -1 (5 bins)
        pre_bins = list(range(-5, 0))
        # CS: bins at integers from 0 to ceil(global_median)-1
        n_cs_bins = int(np.ceil(global_median))
        cs_bins   = list(range(0, n_cs_bins))
        # Post-AR: bins from global_median to global_median+14 (15 bins)
        # We express these as offsets FROM global_median start
        post_bins = list(range(0, 15))   # offset from AR

        # Pre-CS bins (real time, no warping)
        for t in pre_bins:
            t_end = t + 1
            # Neural: mean of samples where wtime in [t, t+1)
            mask = (wtime >= t) & (wtime < t_end)
            dff_mean = float(np.mean(all_warped[:, mask])) if np.any(mask) else np.nan

            # Freeze: for each successful trial, get freeze[cs_onset + t]
            freeze_mean = np.nan
            if has_freeze:
                fvals = []
                for ti in trial_indices:
                    if ti >= len(excel_entry):
                        continue
                    cs_sec = int(np.floor(excel_entry[ti]))
                    fbin   = cs_sec + t  # absolute second in freeze CSV
                    if 0 <= fbin < len(freeze_signal) and not np.isnan(freeze_signal[fbin]):
                        fvals.append(freeze_signal[fbin])
                if fvals:
                    freeze_mean = float(np.mean(fvals))

            rows.append(self._make_row(
                mouse_id, display_grp, session,
                bin_start=t, bin_end=t_end,
                dff_mean=dff_mean, freeze_mean=freeze_mean,
                epoch='Pre-CS', n_trials=n_trials, global_median=global_median
            ))

        # CS bins (warped)
        for b in cs_bins:
            t_start = b * (global_median / n_cs_bins)
            t_end   = (b + 1) * (global_median / n_cs_bins)
            # Neural: mean of samples in warped CS bin
            mask = (wtime >= t_start) & (wtime < t_end)
            dff_mean = float(np.mean(all_warped[:, mask])) if np.any(mask) else np.nan

            # Freeze: each trial contributes its freeze value at CS onset + b
            freeze_mean = np.nan
            if has_freeze:
                fvals = []
                for ti in trial_indices:
                    if ti >= len(excel_entry):
                        continue
                    cs_sec = int(np.floor(excel_entry[ti]))
                    fbin   = cs_sec + b
                    if 0 <= fbin < len(freeze_signal) and not np.isnan(freeze_signal[fbin]):
                        fvals.append(freeze_signal[fbin])
                if fvals:
                    freeze_mean = float(np.mean(fvals))

            rows.append(self._make_row(
                mouse_id, display_grp, session,
                bin_start=round(t_start, 3), bin_end=round(t_end, 3),
                dff_mean=dff_mean, freeze_mean=freeze_mean,
                epoch='CS (warped)', n_trials=n_trials, global_median=global_median
            ))

        # Post-AR bins (real time, relative to global_median on warped axis)
        for p in post_bins:
            t_start = global_median + p
            t_end   = t_start + 1.0
            mask = (wtime >= t_start) & (wtime < t_end)
            dff_mean = float(np.mean(all_warped[:, mask])) if np.any(mask) else np.nan

            freeze_mean = np.nan
            if has_freeze:
                fvals = []
                for ti in trial_indices:
                    if ti >= len(excel_exit):
                        continue
                    ar_sec = int(np.floor(excel_exit[ti]))
                    fbin   = ar_sec + p
                    if 0 <= fbin < len(freeze_signal) and not np.isnan(freeze_signal[fbin]):
                        fvals.append(freeze_signal[fbin])
                if fvals:
                    freeze_mean = float(np.mean(fvals))

            rows.append(self._make_row(
                mouse_id, display_grp, session,
                bin_start=round(t_start, 3), bin_end=round(t_end, 3),
                dff_mean=dff_mean, freeze_mean=freeze_mean,
                epoch='Post-AR', n_trials=n_trials, global_median=global_median
            ))

        return rows

    # ── helpers ───────────────────────────────────────────────────────────────


    def _compute_mouse_session_rows_failed(self, mouse_id, display_grp,
                                            session, session_results):
        """
        Build freeze-neural correlation rows for FAILED trials.

        Fixed axis — no time warping:
          Pre-CS  : bins at -5, -4, -3, -2, -1       (5 bins, 1s each)
          CS      : bins at  0,  1, ..., 14           (15 bins, CS always 15s)
          Post-CS : bins at 15, 16, ..., 29           (15 bins)

        Neural: mean of failed snippets in each 1-second bin.
        Freeze: from freeze CSV, using CS onset times from timing Excel.

        Returns list of row dicts.
        """
        rows = []
        PRE_S  = 5
        CS_S   = 15
        POST_S = 15

        # ── Neural: get failed snippets ───────────────────────────────────
        failed_data = session_results.get('snippets', {}).get('failed')
        if failed_data is None or len(failed_data.get('snippets', [])) == 0:
            return rows

        snippets      = failed_data['snippets']      # (n_trials, n_timepoints)
        failed_time   = failed_data['time']           # CS-anchored, -15 to +30s
        trial_indices = failed_data.get(
            'trial_indices', list(range(len(snippets)))
        )
        fs = session_results.get('sampling_rate', 1017.25)
        n_trials = len(snippets)

        # ── Freeze: load signal and CS onset times ─────────────────────────
        freeze_signal = None
        excel_entry   = None

        if self.freeze_data_root is not None:
            try:
                freeze_signal = self._load_freeze_signal(mouse_id, session)
                excel_entry, _ = self._get_excel_times(
                    mouse_id, session, n_trials
                )
            except Exception as _e:
                self.logger.debug(
                    f"Freeze not loaded for {mouse_id} {session} failed: {_e}"
                )

        has_freeze = (freeze_signal is not None
                      and excel_entry is not None
                      and len(excel_entry) > 0)

        # ── Build time bins ───────────────────────────────────────────────
        # Pre-CS
        for t in range(-PRE_S, 0):
            t_end = t + 1.0
            mask = (failed_time >= t) & (failed_time < t_end)
            dff_mean = (float(np.mean(snippets[:, mask]))
                        if np.any(mask) else np.nan)

            freeze_mean = np.nan
            if has_freeze:
                fvals = []
                for ti in trial_indices:
                    if int(ti) >= len(excel_entry):
                        continue
                    cs_sec = int(np.floor(excel_entry[int(ti)]))
                    fbin   = cs_sec + t
                    if 0 <= fbin < len(freeze_signal) and                             not np.isnan(freeze_signal[fbin]):
                        fvals.append(freeze_signal[fbin])
                if fvals:
                    freeze_mean = float(np.mean(fvals))

            rows.append(self._make_row(
                mouse_id, display_grp, session,
                bin_start=float(t), bin_end=t_end,
                dff_mean=dff_mean, freeze_mean=freeze_mean,
                epoch='Pre-CS', n_trials=n_trials, global_median=CS_S
            ))

        # CS (fixed 0–15s)
        for t in range(0, CS_S):
            t_end = t + 1.0
            mask = (failed_time >= t) & (failed_time < t_end)
            dff_mean = (float(np.mean(snippets[:, mask]))
                        if np.any(mask) else np.nan)

            freeze_mean = np.nan
            if has_freeze:
                fvals = []
                for ti in trial_indices:
                    if int(ti) >= len(excel_entry):
                        continue
                    cs_sec = int(np.floor(excel_entry[int(ti)]))
                    fbin   = cs_sec + t
                    if 0 <= fbin < len(freeze_signal) and                             not np.isnan(freeze_signal[fbin]):
                        fvals.append(freeze_signal[fbin])
                if fvals:
                    freeze_mean = float(np.mean(fvals))

            rows.append(self._make_row(
                mouse_id, display_grp, session,
                bin_start=float(t), bin_end=t_end,
                dff_mean=dff_mean, freeze_mean=freeze_mean,
                epoch='CS', n_trials=n_trials, global_median=CS_S
            ))

        # Post-CS (15–30s)
        for t in range(CS_S, CS_S + POST_S):
            t_end = t + 1.0
            mask = (failed_time >= t) & (failed_time < t_end)
            dff_mean = (float(np.mean(snippets[:, mask]))
                        if np.any(mask) else np.nan)

            freeze_mean = np.nan
            if has_freeze:
                fvals = []
                for ti in trial_indices:
                    if int(ti) >= len(excel_entry):
                        continue
                    cs_sec = int(np.floor(excel_entry[int(ti)]))
                    fbin   = cs_sec + t
                    if 0 <= fbin < len(freeze_signal) and                             not np.isnan(freeze_signal[fbin]):
                        fvals.append(freeze_signal[fbin])
                if fvals:
                    freeze_mean = float(np.mean(fvals))

            rows.append(self._make_row(
                mouse_id, display_grp, session,
                bin_start=float(t), bin_end=t_end,
                dff_mean=dff_mean, freeze_mean=freeze_mean,
                epoch='Post-CS', n_trials=n_trials, global_median=CS_S
            ))

        return rows

    @staticmethod
    def _make_row(mouse_id, group, session, bin_start, bin_end,
                  dff_mean, freeze_mean, epoch, n_trials, global_median):
        return {
            'Mouse_ID':      mouse_id,
            'Group':         group,
            'Session':       session,
            'Epoch':         epoch,
            'Bin_Start_s':   bin_start,
            'Bin_End_s':     bin_end,
            'dFF_mean_zscore': round(dff_mean, 5) if not np.isnan(dff_mean) else 'N/A',
            'Freeze_mean_pct': round(freeze_mean, 3) if not np.isnan(freeze_mean) else 'N/A',
            'N_trials':      n_trials,
            'Global_Median_s': round(global_median, 3),
        }

    def _rewarp_one(self, snippet, cs_dur, global_median_cs, fs):
        """Re-warp one successful_full snippet to global_median_cs."""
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

        warped = np.concatenate([fit(pre_sig, n_pre), warped_cs, fit(post_sig, n_post)])

        tp  = np.linspace(-15.0, 0.0, n_pre, endpoint=False)
        tc  = np.linspace(0.0, global_median_cs, n_cs_tgt, endpoint=False)
        tpo = np.linspace(global_median_cs, global_median_cs + 15.0, n_post)
        return warped, np.concatenate([tp, tc, tpo])

    # ── freeze CSV loading ────────────────────────────────────────────────────

    def _load_freeze_signal(self, mouse_id, session):
        """
        Load freeze % signal for this mouse/session.
        Searches all CTn subfolders for freeze_{session}.csv.
        Returns 1-D array indexed by absolute session second, or None.
        """
        cache_key = f"{mouse_id}|{session}"
        if cache_key in self._freeze_cache:
            return self._freeze_cache[cache_key]

        csv_name = f"freeze_{session}.csv"

        for cohort_dir in sorted(self.freeze_data_root.iterdir()):
            if not cohort_dir.is_dir():
                continue
            csv_path = cohort_dir / csv_name
            if not csv_path.exists():
                continue

            signal = self._parse_freeze_csv(csv_path, mouse_id)
            if signal is not None:
                self._freeze_cache[cache_key] = signal
                return signal

        self.logger.debug(
            f"  No freeze CSV found for {mouse_id} {session}"
        )
        self._freeze_cache[cache_key] = None
        return None

    def _parse_freeze_csv(self, csv_path, mouse_id):
        """Parse freeze CSV, return row for mouse_id as numpy array."""
        try:
            with open(csv_path, 'r', newline='') as f:
                rows = list(csv.reader(f))
            if len(rows) < 4:
                return None

            # Row 1: 'Onset', 0, 1, 2, ...
            onset_row = rows[1]
            col_to_sec = {}
            for col_idx, val in enumerate(onset_row):
                try:
                    sec = int(float(val.strip()))
                    col_to_sec[col_idx] = sec
                except (ValueError, AttributeError):
                    pass

            if not col_to_sec:
                return None

            max_sec = max(col_to_sec.values())
            signal  = np.full(max_sec + 2, np.nan)

            for row in rows[3:]:
                if not row or not row[0]:
                    continue
                if str(row[0]).strip() != mouse_id:
                    continue
                for col_idx, sec in col_to_sec.items():
                    if col_idx < len(row):
                        try:
                            signal[sec] = float(str(row[col_idx]).strip())
                        except (ValueError, AttributeError):
                            pass
                return signal

            return None
        except Exception as e:
            self.logger.warning(f"  Error parsing {csv_path}: {e}")
            return None

    # ── timing Excel loading ──────────────────────────────────────────────────

    def _get_excel_times(self, mouse_id, session, n_trials_expected):
        """
        Find the timing Excel for this mouse/session and return
        (entry_times, exit_times) as lists of floats (absolute freeze seconds).
        Returns (None, None) if not found.
        """
        import openpyxl

        for cohort_dir in sorted(self.freeze_data_root.iterdir()):
            if not cohort_dir.is_dir():
                continue
            for xlsx in cohort_dir.glob('*.xlsx'):
                if xlsx.name.startswith('~$'):
                    continue
                try:
                    wb = openpyxl.load_workbook(str(xlsx), read_only=True,
                                                data_only=True)
                    has_sheet = session in wb.sheetnames
                    wb.close()
                except Exception:
                    continue
                if not has_sheet:
                    continue

                # Check if mouse_id is in this sheet
                cache_key = f"{xlsx}|{session}"
                if cache_key not in self._excel_cache:
                    try:
                        df = pd.read_excel(xlsx, sheet_name=session, header=None)
                        self._excel_cache[cache_key] = df
                    except Exception:
                        continue
                df = self._excel_cache[cache_key]

                ids = df.iloc[3:, 1].astype(str).str.strip().tolist()
                if mouse_id not in ids:
                    continue

                # Parse entry/exit columns
                header_row1 = df.iloc[1].fillna('').astype(str).tolist()
                cs1_positions = [i for i, v in enumerate(header_row1)
                                 if v.strip() == 'CS1']
                if len(cs1_positions) < 2:
                    return None, None

                n_trials = 5 if 'LTM' in session.upper() else 11
                entry_cols = list(range(cs1_positions[0],
                                        cs1_positions[0] + n_trials))
                exit_cols  = list(range(cs1_positions[1],
                                        cs1_positions[1] + n_trials))

                for row_idx in range(3, len(df)):
                    if str(df.iloc[row_idx, 1]).strip() != mouse_id:
                        continue
                    def read_cols(cols):
                        vals = []
                        for col in cols:
                            try:
                                vals.append(float(df.iloc[row_idx, col]))
                            except (ValueError, TypeError):
                                break
                        return vals
                    return read_cols(entry_cols), read_cols(exit_cols)

        return None, None

    # ── Excel output ──────────────────────────────────────────────────────────

    def _write_excel_two_sheets(self, out_path, successful_rows,
                                  failed_rows, global_median, context):
        """
        Write one Excel file with two sheets:
          {context}_Successful : time-warped successful trials
          {context}_Failed     : fixed-axis failed trials
        """
        wb = openpyxl.Workbook()
        wb.remove(wb.active)  # remove default blank sheet

        if successful_rows:
            ws_s = wb.create_sheet(f'{context}_Successful')
            self._write_sheet(ws_s, successful_rows, global_median,
                              is_failed=False)

        if failed_rows:
            ws_f = wb.create_sheet(f'{context}_Failed')
            self._write_sheet(ws_f, failed_rows, global_median=15.0,
                              is_failed=True)

        wb.save(out_path)

    def _write_sheet(self, ws, rows, global_median, is_failed=False):
        """Write rows to one worksheet."""
        hdr_fill = PatternFill('solid', fgColor='4472C4')
        hdr_font = Font(bold=True, color='FFFFFF', size=10)
        center   = Alignment(horizontal='center', vertical='center')
        thin     = Border(
            left=Side(style='thin'), right=Side(style='thin'),
            top=Side(style='thin'),  bottom=Side(style='thin')
        )

        headers = [
            'Mouse ID', 'Group', 'Session', 'Epoch',
            'Bin Start (s)', 'Bin End (s)',
            'dF/F Mean (z-score)', '% Freeze Mean',
            'N Trials', f'Global Median CS (s) = {round(global_median,3)}'
        ]

        for col, h in enumerate(headers, 1):
            cell = ws.cell(row=1, column=col, value=h)
            cell.fill = hdr_fill
            cell.font = hdr_font
            cell.alignment = center
            cell.border = thin

        # Column widths
        widths = [12, 12, 8, 14, 14, 12, 22, 16, 10, 28]
        for col, w in enumerate(widths, 1):
            ws.column_dimensions[
                openpyxl.utils.get_column_letter(col)
            ].width = w

        keys = [
            'Mouse_ID', 'Group', 'Session', 'Epoch',
            'Bin_Start_s', 'Bin_End_s',
            'dFF_mean_zscore', 'Freeze_mean_pct',
            'N_trials', 'Global_Median_s',
        ]

        # Epoch colour coding — covers both successful (warped) and failed (fixed) labels
        epoch_fill = {
            'Pre-CS':     PatternFill('solid', fgColor='EBF3FB'),
            'CS (warped)':PatternFill('solid', fgColor='FFFDE7'),
            'CS':         PatternFill('solid', fgColor='FFFDE7'),  # failed
            'Post-AR':    PatternFill('solid', fgColor='E8F5E9'),
            'Post-CS':    PatternFill('solid', fgColor='E8F5E9'),  # failed
        }

        prev_mouse = None
        shade      = False
        alt_fill   = PatternFill('solid', fgColor='F5F5F5')

        for r_idx, row in enumerate(rows, 2):
            if row['Mouse_ID'] != prev_mouse:
                shade = not shade
                prev_mouse = row['Mouse_ID']

            epoch = row.get('Epoch', '')
            row_fill = epoch_fill.get(epoch)

            for col, key in enumerate(keys, 1):
                cell = ws.cell(row=r_idx, column=col, value=row[key])
                cell.alignment = center
                cell.border = thin
                if row_fill:
                    cell.fill = row_fill
                elif shade:
                    cell.fill = alt_fill

        # Legend note
        note_row = len(rows) + 3
        note = (
            'dF/F = Savitzky-Golay smoothed z-score. '
            'Failed trials: fixed 15s CS axis. '
            'Successful trials: CS bins time-warped to global median. '
            'Pre-CS and Post-CS/AR bins are in real time. '
            'Freeze data from freeze frame CSVs (1 Hz resolution).'
        ) if is_failed else (
            'dF/F = Savitzky-Golay smoothed z-score. '
            'CS bins are globally time-warped to group median. '
            'Pre-CS and Post-AR bins are in real time. '
            'Freeze data from freeze frame CSVs (1 Hz resolution).'
        )
        ws.cell(row=note_row, column=1, value=note).font = \
            Font(italic=True, size=9)