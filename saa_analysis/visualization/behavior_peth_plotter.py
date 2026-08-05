"""
BehaviorPETHPlotter
====================
Generates a 3-panel figure for each mouse × session showing:

  Panel 1 (top)    : % Freezing  — mean ± SEM, time-warped
  Panel 2 (middle) : Neural ΔF/F — mean ± SEM, time-warped (same warp)
  Panel 3 (bottom) : Shuttling raster — one row per successful trial,
                     vertical tick at AR (always at x = median_cs)

Shared x-axis:
  [-5s ... 0]  |  [0 ... median_cs]  |  [median_cs ... median_cs+15s]
    Pre-CS           CS (warped)            Post-AR
    real time        same for all           real time

Called from saa_mouse.py after existing plots are generated.
Does NOT modify any existing outputs.

Usage from saa_mouse.py:
    from saa_analysis.visualization.behavior_peth_plotter import BehaviorPETHPlotter
    plotter = BehaviorPETHPlotter(output_dir, freeze_data_root)
    plotter.plot(
        mouse_id, session,
        cs_onset_times, ar_times, t1,
        successful_indices,
        tw_snippets, tw_time, median_cs,
        trial_classifications
    )
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
from pathlib import Path
import csv
import logging


class BehaviorPETHPlotter:
    """
    Generate 3-panel behavior + neural figure for one mouse × session.
    """

    # ── class-level constants ────────────────────────────────────────────────
    PRE_CS_SEC  = 5.0   # seconds before CS onset to show
    POST_AR_SEC = 15.0  # seconds after AR to show

    def __init__(self, output_dir, freeze_data_root):
        """
        Args:
            output_dir      : root output folder (same as rest of pipeline)
            freeze_data_root: path to "PL_SIStag.TSC.GCaMP SAA_ff Behavior" folder
                              (contains CT1, CT2, CT3, CT4 subfolders)
        """
        self.output_dir       = Path(output_dir)
        self.freeze_data_root = Path(freeze_data_root)
        self.logger           = logging.getLogger(self.__class__.__name__)

        # Cache: {mouse_id: {session: np.ndarray of % freeze per second}}
        self._freeze_cache = {}

    # ── public entry point ───────────────────────────────────────────────────

    def plot(self, mouse_id, session,
             cs_onset_times, cs_offset_times, ar_times, t1,
             successful_indices,
             tw_snippets, tw_time, median_cs,
             trial_classifications=None):
        """
        Generate and save the 3-panel figure.

        Args:
            mouse_id            : str  e.g. 'C410'
            session             : str  e.g. 'SAA1'
            cs_onset_times      : 1-D array  all CS onset times relative to t1 (seconds)
            cs_offset_times     : 1-D array  all CS offset times relative to t1 (seconds)
            ar_times            : 1-D array  AR times for successful trials only (rel. to t1)
            t1                  : float  session start time subtracted during TDT load
            successful_indices  : list/array  0-based indices into cs_onset_times
            tw_snippets         : 2-D array (n_trials × n_timepoints)  already time-warped neural
            tw_time             : 1-D array  time vector for tw_snippets
            median_cs           : float  median CS duration used for warping (seconds)
            trial_classifications: list of dicts (optional, for trial numbering)
        """
        if len(successful_indices) == 0:
            self.logger.info(f"{mouse_id} {session}: no successful trials, skipping behavior panel")
            return

        # ── TIMELINE ALIGNMENT VALIDATION ────────────────────────────────────
        # Compare TDT absolute CS onset/offset/duration/AR times against the
        # timing Excel stored alongside the freeze CSVs.  Logs PASS/FAIL per trial.
        self._validate_timeline_alignment(
            mouse_id, session,
            cs_onset_times,
            cs_offset_times,
            t1,
            ar_times=ar_times,
            successful_indices=np.array(successful_indices)
        )

        # ── load freeze data for this mouse / session ────────────────────────
        self._last_freeze_snippets = None
        self._last_freeze_time     = None

        freeze_signal = self._load_freeze_signal(mouse_id, session)
        if freeze_signal is None:
            self.logger.warning(
                f"{mouse_id} {session}: freeze data not found, skipping behavior panel"
            )
            return

        # ── extract & warp freeze snippets ───────────────────────────────────
        freeze_snippets, freeze_time = self._extract_freeze_snippets(
            freeze_signal, cs_onset_times, ar_times, t1,
            successful_indices, median_cs
        )

        if freeze_snippets is None or len(freeze_snippets) == 0:
            self.logger.warning(
                f"{mouse_id} {session}: could not extract freeze snippets, skipping"
            )
            return

        # Cache for group-level panel access
        self._last_freeze_snippets = freeze_snippets
        self._last_freeze_time     = freeze_time

        # ── re-extract neural snippets with 5s pre-CS (instead of 15s) ──────
        # tw_snippets already exist but have 15s pre-CS.
        # We slice the time window to match [-5, median_cs+15].
        neural_snippets, neural_time = self._slice_neural_to_5s(
            tw_snippets, tw_time, median_cs
        )

        # ── build figure ─────────────────────────────────────────────────────
        fig = self._build_figure(
            mouse_id, session,
            freeze_snippets, freeze_time,
            neural_snippets, neural_time,
            ar_times, cs_onset_times, t1, successful_indices,
            median_cs, trial_classifications
        )

        # ── save ─────────────────────────────────────────────────────────────
        save_dir = (self.output_dir / 'Individual_Plots' / mouse_id / 'Behavior_Panel')
        save_dir.mkdir(parents=True, exist_ok=True)
        stem = save_dir / f'{mouse_id}_{session}_Behavior_Neural_Panel'

        (save_dir / 'pngs').mkdir(parents=True, exist_ok=True)
        (save_dir / 'pdfs').mkdir(parents=True, exist_ok=True)
        fig.savefig(str(save_dir / 'pngs' / stem.name) + '.png', dpi=300, bbox_inches='tight')
        fig.savefig(str(save_dir / 'pdfs' / stem.name) + '.pdf', dpi=300, bbox_inches='tight')
        plt.close(fig)
        self.logger.info(f"Saved behavior panel: pdfs/{stem.name}.pdf")

    # ── timeline alignment validation ────────────────────────────────────────

    def _validate_timeline_alignment(self, mouse_id, session,
                                      cs_onset_times, cs_offset_times, t1,
                                      ar_times=None, successful_indices=None,
                                      tolerance_sec=2.0):
        """
        Validate that TDT timestamps align with the timing Excel stored
        alongside the freeze CSVs.  Checks four things per trial:

          1. CS onset  (TDT absolute) vs Excel 'entry'
          2. CS offset (TDT absolute) vs Excel 'exit'
          3. CS duration (offset - onset) vs Excel 'latency'  ← also validates
             trial classification (failed=15s, successful=actual latency)
          4. AR time (TDT absolute, successful trials only) vs Excel 'exit'
             (AR = CS offset for successful trials, so this cross-checks #2
             specifically for shuttling events)

        TDT absolute time = relative_time + t1
        Excel / freeze CSV reference = absolute session seconds from 0.

        Args:
            mouse_id          : str  e.g. 'C410'
            session           : str  e.g. 'SAA1'
            cs_onset_times    : 1-D array  CS onset times relative to t1 (s)
            cs_offset_times   : 1-D array  CS offset times relative to t1 (s)
            t1                : float  value subtracted from TDT epoc times
            ar_times          : 1-D array or None  AR times for successful trials
                                (relative to t1; same reference as cs_onset_times)
            successful_indices: list/array or None  0-based indices of successful trials
            tolerance_sec     : float  max acceptable difference (default 2 s)
        """
        sep = "=" * 60
        self.logger.info(sep)
        self.logger.info(f"TIMELINE ALIGNMENT CHECK | {mouse_id} | {session}")
        self.logger.info(sep)

        # ── 1. find the timing Excel ──────────────────────────────────────────
        timing_excel = self._find_timing_excel(session, mouse_id=mouse_id)
        if timing_excel is None:
            self.logger.warning(
                "  [SKIP] No timing Excel found in freeze data root — "
                "cannot validate alignment"
            )
            self.logger.info(sep)
            return

        # ── 2. read timing columns for this mouse ─────────────────────────────
        excel_data = self._read_excel_timing(timing_excel, mouse_id, session)
        if excel_data is None:
            self.logger.warning(
                f"  [SKIP] Mouse {mouse_id} not found in {timing_excel.name} "
                f"sheet '{session}' — cannot validate"
            )
            self.logger.info(sep)
            return

        excel_entry    = excel_data['entry']     # list of floats (abs seconds)
        excel_exit     = excel_data['exit']      # list of floats (abs seconds)
        excel_latency  = excel_data['latency']   # list of floats (CS duration in s)

        # ── 3. compute TDT absolute times ─────────────────────────────────────
        tdt_onset_abs  = np.array(cs_onset_times)  + t1
        tdt_offset_abs = np.array(cs_offset_times) + t1
        tdt_durations  = np.array(cs_offset_times) - np.array(cs_onset_times)

        n_excel = len(excel_entry)
        n_tdt   = len(tdt_onset_abs)

        self.logger.info(
            f"  Excel trials : {n_excel}  |  TDT trials : {n_tdt}"
        )
        if n_excel != n_tdt:
            self.logger.warning(
                f"  [WARNING] Trial counts differ (Excel={n_excel}, TDT={n_tdt}). "
                f"Comparing first {min(n_excel, n_tdt)} trials only."
            )

        n_compare  = min(n_excel, n_tdt)
        all_pass   = True
        onset_diffs, offset_diffs, dur_diffs = [], [], []

        # Build set of successful trial indices for AR annotation
        succ_set = set(successful_indices) if successful_indices is not None else set()
        # Map: original trial index → position in ar_times array
        succ_to_ar_idx = {}
        if successful_indices is not None and ar_times is not None:
            for ar_pos, trial_idx in enumerate(successful_indices):
                succ_to_ar_idx[int(trial_idx)] = ar_pos

        self.logger.info(
            f"  {'CS':<4} | {'Onset':>22} | {'Offset/AR':>22} | {'Duration':>18} | Status"
        )
        self.logger.info(
            f"  {'':4} | {'Excel':>10} {'TDT':>10} {'diff':>6} "
            f"| {'Excel':>10} {'TDT':>10} {'diff':>6} "
            f"| {'Excel':>8} {'TDT':>8} {'diff':>6} |"
        )
        self.logger.info("  " + "-" * 90)

        for i in range(n_compare):
            # onset
            e_on  = excel_entry[i]
            t_on  = float(tdt_onset_abs[i])
            d_on  = t_on - e_on
            onset_diffs.append(d_on)
            on_ok = abs(d_on) <= tolerance_sec

            # offset
            e_off = excel_exit[i]
            t_off = float(tdt_offset_abs[i])
            d_off = t_off - e_off
            offset_diffs.append(d_off)
            off_ok = abs(d_off) <= tolerance_sec

            # duration
            e_dur = excel_latency[i]
            t_dur = float(tdt_durations[i])
            d_dur = t_dur - e_dur
            dur_diffs.append(d_dur)
            dur_ok = abs(d_dur) <= tolerance_sec

            trial_pass = on_ok and off_ok and dur_ok
            if not trial_pass:
                all_pass = False

            status_str = "PASS" if trial_pass else "FAIL"

            # AR annotation for successful trials
            ar_note = ""
            if i in succ_set and i in succ_to_ar_idx:
                ar_pos = succ_to_ar_idx[i]
                ar_abs = float(ar_times[ar_pos]) + t1
                ar_diff = ar_abs - e_off   # AR should == CS offset for successful
                ar_ok = abs(ar_diff) <= tolerance_sec
                if not ar_ok:
                    all_pass = False
                    status_str = "FAIL"
                ar_note = f" | AR_abs={ar_abs:.1f}s vs exit={e_off:.1f}s diff={ar_diff:+.2f}s [{'OK' if ar_ok else 'BAD'}]"

            self.logger.info(
                f"  CS{i+1:02d} | "
                f"{e_on:10.1f} {t_on:10.1f} {d_on:+6.2f} | "
                f"{e_off:10.1f} {t_off:10.1f} {d_off:+6.2f} | "
                f"{e_dur:8.1f} {t_dur:8.1f} {d_dur:+6.2f} | "
                f"[{status_str}]{ar_note}"
            )

        # ── 4. summary ────────────────────────────────────────────────────────
        self.logger.info("  " + "-" * 90)
        if onset_diffs:
            self.logger.info(
                f"  Onset  : mean={np.mean(onset_diffs):+.2f}s  "
                f"max|diff|={np.max(np.abs(onset_diffs)):.2f}s"
            )
            self.logger.info(
                f"  Offset : mean={np.mean(offset_diffs):+.2f}s  "
                f"max|diff|={np.max(np.abs(offset_diffs)):.2f}s"
            )
            self.logger.info(
                f"  Duration: mean={np.mean(dur_diffs):+.2f}s  "
                f"max|diff|={np.max(np.abs(dur_diffs)):.2f}s  "
                f"(tolerance ±{tolerance_sec}s)"
            )
            if all_pass:
                self.logger.info(
                    "  ✓ ALL CHECKS PASSED — onset, offset, duration, and AR "
                    "times are in sync between TDT and freeze/Excel"
                )
            else:
                self.logger.error(
                    "  ✗ ALIGNMENT FAILED — one or more timestamps do NOT match. "
                    "Freeze panel figures will be INCORRECT. "
                    "Verify that TDT and freeze frame software share the same "
                    "recording start trigger, and that the correct timing Excel "
                    "is being used."
                )
        self.logger.info(sep)

    def _find_timing_excel(self, session, mouse_id=None):
        """
        Search CTn subfolders in freeze_data_root for an Excel file that
        contains the session name as a sheet AND the mouse_id in column B.

        If mouse_id is provided, the file must contain that mouse's row.
        This prevents returning CT1's Excel for a CT3 mouse just because
        both share the same session sheet name (e.g. SAA1).

        Returns Path to the matching Excel, or None.
        """
        import openpyxl
        import pandas as pd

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

                    if not has_sheet:
                        continue

                    # If mouse_id supplied, verify this Excel contains the mouse
                    if mouse_id is not None:
                        try:
                            df = pd.read_excel(xlsx, sheet_name=session,
                                               header=None, usecols=[1])
                            col_vals = df.iloc[:, 0].astype(str).str.strip().tolist()
                            if mouse_id not in col_vals:
                                self.logger.debug(
                                    f"  {xlsx.name}: sheet '{session}' found "
                                    f"but {mouse_id} not in column B — skipping"
                                )
                                continue
                        except Exception:
                            continue

                    self.logger.debug(
                        f"Found timing Excel: {xlsx.relative_to(self.freeze_data_root)}"
                    )
                    return xlsx

                except Exception as e:
                    self.logger.debug(f"Could not open {xlsx.name}: {e}")

        return None

    def _read_excel_timing(self, excel_path, mouse_id, session):
        """
        Read CS entry, exit, and latency times for mouse_id from the timing Excel.

        Sheet layout:
          Row 0  : section headers  (…, 'entry', …, 'exit', …, 'latency', …)
          Row 1  : CS1..CS11 repeated for each section
          Row 2  : empty
          Row 3+ : data  (col 1 = Animal ID)

        Returns dict {'entry': [...], 'exit': [...], 'latency': [...]}
        or None if mouse not found.
        """
        try:
            import pandas as pd
            df = pd.read_excel(excel_path, sheet_name=session, header=None)

            header_row0 = df.iloc[0].fillna('').astype(str).tolist()
            header_row1 = df.iloc[1].fillna('').astype(str).tolist()

            # Find each section start by locating 'CS1' occurrences in row 1
            # The three blocks are: entry (first CS1), exit (second CS1),
            # latency (third CS1)
            cs1_positions = [i for i, v in enumerate(header_row1) if v.strip() == 'CS1']

            if len(cs1_positions) < 3:
                self.logger.warning(
                    f"Expected 3 CS1 blocks in {excel_path.name} sheet '{session}', "
                    f"found {len(cs1_positions)}"
                )
                return None

            entry_start   = cs1_positions[0]
            exit_start    = cs1_positions[1]
            latency_start = cs1_positions[2]

            entry_cols   = list(range(entry_start,   entry_start   + 11))
            exit_cols    = list(range(exit_start,    exit_start    + 11))
            latency_cols = list(range(latency_start, latency_start + 11))

            # Find mouse row
            for row_idx in range(3, len(df)):
                animal_id = str(df.iloc[row_idx, 1]).strip()
                if animal_id != mouse_id:
                    continue

                def _read_cols(cols):
                    vals = []
                    for col in cols:
                        try:
                            v = float(df.iloc[row_idx, col])
                            vals.append(v)
                        except (ValueError, TypeError):
                            break
                    return vals

                return {
                    'entry':   _read_cols(entry_cols),
                    'exit':    _read_cols(exit_cols),
                    'latency': _read_cols(latency_cols),
                }

            return None  # mouse not found

        except Exception as e:
            self.logger.warning(
                f"Error reading timing Excel {excel_path.name}: {e}"
            )
            return None

    # ── freeze data loading ──────────────────────────────────────────────────

    def _load_freeze_signal(self, mouse_id, session):
        """
        Search all CTN subfolders for a freeze CSV containing mouse_id.
        Returns a 1-D numpy array indexed by absolute session second (0-based),
        or None if not found.

        CSV format (confirmed from data):
          Row 0 : '% freeze', ...
          Row 1 : 'Onset', 0, 1, 2, ...   ← column headers = seconds
          Row 2 : 'Duration', 1, 1, ...
          Row 3+: mouse_id, val, val, ...
        """
        cache_key = f"{mouse_id}_{session}"
        if cache_key in self._freeze_cache:
            return self._freeze_cache[cache_key]

        # map session name to CSV filename
        csv_name = f"freeze_{session}.csv"

        # scan all subfolders
        for cohort_dir in sorted(self.freeze_data_root.iterdir()):
            if not cohort_dir.is_dir():
                continue
            csv_path = cohort_dir / csv_name
            if not csv_path.exists():
                continue

            signal = self._parse_freeze_csv(csv_path, mouse_id)
            if signal is not None:
                self.logger.debug(
                    f"Found freeze data for {mouse_id} {session} in {cohort_dir.name}"
                )
                self._freeze_cache[cache_key] = signal
                return signal

        self.logger.debug(
            f"No freeze CSV found for {mouse_id} {session} in {self.freeze_data_root}"
        )
        return None

    def _parse_freeze_csv(self, csv_path, mouse_id):
        """
        Parse one freeze CSV and return the row for mouse_id as a numpy array.
        Column index = absolute session second (from row 1 header).
        Returns None if mouse_id not in this file.
        """
        try:
            with open(csv_path, 'r', newline='') as f:
                reader = csv.reader(f)
                rows = list(reader)

            if len(rows) < 4:
                return None

            # Row 1: 'Onset', 0, 1, 2, ...
            # Find column index → second mapping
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
            signal = np.full(max_sec + 2, np.nan)  # +2 for safety

            # Rows 3+ are animal data
            for row in rows[3:]:
                if not row or not row[0]:
                    continue
                row_id = str(row[0]).strip()
                if row_id != mouse_id:
                    continue
                # Found the right animal
                for col_idx, sec in col_to_sec.items():
                    if col_idx < len(row):
                        try:
                            val = float(str(row[col_idx]).strip())
                            signal[sec] = val
                        except (ValueError, AttributeError):
                            pass
                return signal

            return None  # mouse_id not in this file

        except Exception as e:
            self.logger.warning(f"Error parsing {csv_path}: {e}")
            return None

    # ── freeze snippet extraction ────────────────────────────────────────────

    def _extract_freeze_snippets(self, freeze_signal, cs_onset_times, ar_times,
                                  t1, successful_indices, median_cs):
        """
        For each successful trial extract:
          [-PRE_CS_SEC ... 0 ... cs_duration ... +POST_AR_SEC]
        where the CS portion is time-warped to median_cs.

        Returns (snippets 2-D array, time_vector) or (None, None).
        """
        n_pre    = int(self.PRE_CS_SEC)   # seconds
        n_cs_tgt = max(1, int(round(median_cs)))
        n_post   = int(self.POST_AR_SEC)

        # unified time vector (1-Hz resolution matches freeze CSV)
        time_pre  = np.arange(-n_pre, 0)
        time_cs   = np.linspace(0, median_cs, n_cs_tgt, endpoint=False)
        time_post = np.linspace(median_cs, median_cs + self.POST_AR_SEC, n_post + 1)
        unified_time = np.concatenate([time_pre, time_cs, time_post])

        snippets = []

        for idx in successful_indices:
            cs_on = cs_onset_times[idx]
            ar_t  = ar_times[np.where(successful_indices == idx)[0]]
            if len(ar_t) == 0:
                continue
            ar_t = float(ar_t[0])

            # absolute seconds in the freeze CSV
            cs_abs = cs_on + t1   # CS onset in absolute session time
            ar_abs = ar_t  + t1   # AR in absolute session time

            cs_dur_raw = ar_abs - cs_abs  # real CS duration for this trial

            # pre-CS window
            pre_start_sec = int(np.floor(cs_abs - n_pre))
            pre_end_sec   = int(np.floor(cs_abs))

            # CS window (real, variable)
            cs_start_sec = int(np.floor(cs_abs))
            cs_end_sec   = int(np.ceil(ar_abs))

            # post-AR window
            post_start_sec = cs_end_sec
            post_end_sec   = post_start_sec + n_post

            # bounds check
            sig_len = len(freeze_signal)
            if (pre_start_sec < 0 or post_end_sec >= sig_len):
                self.logger.debug(
                    f"  Trial {idx}: freeze window out of bounds "
                    f"({pre_start_sec}–{post_end_sec}), skipping"
                )
                continue

            pre_vals  = freeze_signal[pre_start_sec:pre_end_sec]
            cs_vals   = freeze_signal[cs_start_sec:cs_end_sec]
            post_vals = freeze_signal[post_start_sec:post_end_sec + 1]

            # handle NaN in freeze (treat as 0)
            pre_vals  = np.nan_to_num(pre_vals,  nan=0.0)
            cs_vals   = np.nan_to_num(cs_vals,   nan=0.0)
            post_vals = np.nan_to_num(post_vals, nan=0.0)

            # warp CS to n_cs_tgt samples
            if len(cs_vals) == 0:
                warped_cs = np.zeros(n_cs_tgt)
            elif len(cs_vals) == n_cs_tgt:
                warped_cs = cs_vals.copy()
            else:
                orig_t   = np.linspace(0, 1, len(cs_vals))
                target_t = np.linspace(0, 1, n_cs_tgt)
                warped_cs = np.interp(target_t, orig_t, cs_vals)

            # ensure correct lengths
            pre_vals  = self._pad_or_trim(pre_vals,  n_pre)
            post_vals = self._pad_or_trim(post_vals, n_post + 1)

            snippet = np.concatenate([pre_vals, warped_cs, post_vals])
            snippets.append(snippet)

        if not snippets:
            return None, None

        snippets = np.array(snippets)
        return snippets, unified_time

    @staticmethod
    def _pad_or_trim(arr, target_len):
        """Ensure array has exactly target_len elements."""
        if len(arr) >= target_len:
            return arr[:target_len]
        pad = np.zeros(target_len - len(arr))
        return np.concatenate([arr, pad])

    # ── neural slicing ───────────────────────────────────────────────────────

    def _slice_neural_to_5s(self, tw_snippets, tw_time, median_cs):
        """
        The existing tw_snippets have 15s pre-CS.
        Slice to keep only 5s pre-CS so x-axis matches freeze panel.
        """
        mask = tw_time >= -self.PRE_CS_SEC
        return tw_snippets[:, mask], tw_time[mask]

    # ── figure building ──────────────────────────────────────────────────────

    def _build_figure(self, mouse_id, session,
                      freeze_snippets, freeze_time,
                      neural_snippets, neural_time,
                      ar_times, cs_onset_times, t1, successful_indices,
                      median_cs, trial_classifications):

        n_trials = len(neural_snippets)

        # ── Global style ─────────────────────────────────────────────────────
        plt.rcParams.update({
            'font.family':       'Arial',
            'font.size':         11,
            'axes.linewidth':    1.2,
            'xtick.major.width': 1.2,
            'ytick.major.width': 1.2,
            'xtick.major.size':  4,
            'ytick.major.size':  4,
            'xtick.direction':   'out',
            'ytick.direction':   'out',
        })

        # ── Layout: 2 equal-height panels ────────────────────────────────────
        fig, (ax_freeze, ax_neural) = plt.subplots(
            2, 1,
            figsize=(9, 6),
            gridspec_kw={'height_ratios': [1, 1], 'hspace': 0.08},
            sharex=True
        )

        fig.suptitle(
            f'{mouse_id}  —  {session}  —  Successful Trials (Time-Warped)',
            fontsize=13, fontweight='bold', y=0.98
        )

        # ── Shared x limits & decorations ────────────────────────────────────
        x_min = -self.PRE_CS_SEC
        x_max = median_cs + self.POST_AR_SEC

        for ax in (ax_freeze, ax_neural):
            ax.set_xlim(x_min, x_max)
            # warped CS shading
            ax.axvspan(0, median_cs, color='#FBF887', alpha=0.35, zorder=0,
                       linewidth=0)
            # CS onset line
            ax.axvline(0,          color='#BB1F1F', linewidth=1.5, zorder=5)
            # AR / median CS line
            ax.axvline(median_cs,  color='#2CA02C', linewidth=1.5, zorder=5)
            # spines
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.spines['left'].set_linewidth(1.2)
            ax.spines['bottom'].set_linewidth(1.2)

        # ── Panel 1: % Freezing ──────────────────────────────────────────────
        f_mean = np.mean(freeze_snippets, axis=0)
        f_sem  = np.std(freeze_snippets, axis=0) / np.sqrt(n_trials)

        ax_freeze.step(freeze_time, f_mean, color='#1F77B4', linewidth=1.8,
                       where='post', zorder=10)
        ax_freeze.fill_between(freeze_time, f_mean - f_sem, f_mean + f_sem,
                               color='#1F77B4', alpha=0.18, zorder=5, step='post')
        ax_freeze.axhline(0, color='#AAAAAA', linewidth=0.8,
                          linestyle='--', zorder=1)

        ax_freeze.set_ylabel('% Freezing', fontsize=11, labelpad=6)
        ax_freeze.set_ylim(-5, 110)
        ax_freeze.set_yticks([0, 25, 50, 75, 100])

        # region labels inside top panel
        label_y = 104
        ax_freeze.text(-self.PRE_CS_SEC / 2, label_y, 'Pre-CS',
                       ha='center', va='bottom', fontsize=8,
                       color='#888888', style='italic')
        ax_freeze.text(median_cs / 2, label_y, '← warped →',
                       ha='center', va='bottom', fontsize=8,
                       color='#8B7A00', style='italic')
        ax_freeze.text(median_cs + self.POST_AR_SEC / 2, label_y, 'Post-AR',
                       ha='center', va='bottom', fontsize=8,
                       color='#888888', style='italic')

        # trial count annotation
        ax_freeze.text(0.98, 0.96, f'n = {n_trials} trials',
                       transform=ax_freeze.transAxes,
                       ha='right', va='top', fontsize=9, color='#444444')

        # ── Panel 2: Neural ΔF/F ────────────────────────────────────────────
        n_mean = np.mean(neural_snippets, axis=0)
        n_sem  = np.std(neural_snippets, axis=0) / np.sqrt(n_trials)

        ax_neural.plot(neural_time, n_mean, color='black', linewidth=1.8,
                       zorder=10)
        ax_neural.fill_between(neural_time, n_mean - n_sem, n_mean + n_sem,
                               color='black', alpha=0.15, zorder=5)
        ax_neural.axhline(0, color='#AAAAAA', linewidth=0.8,
                          linestyle='--', zorder=1)

        ax_neural.set_ylabel('ΔF/F (%)', fontsize=11, labelpad=6)
        ax_neural.yaxis.set_major_formatter(FormatStrFormatter('%.1f'))

        ax_neural.set_xlabel(
            'Time from CS Onset (s)  [CS period time-warped to median duration]',
            fontsize=10, labelpad=6
        )

        # ── Shared legend (bottom panel, top-right) ───────────────────────────
        from matplotlib.lines import Line2D
        from matplotlib.patches import Patch
        legend_handles = [
            Line2D([0], [0], color='#BB1F1F', linewidth=1.5, label='CS Onset'),
            Line2D([0], [0], color='#2CA02C', linewidth=1.5,
                   label=f'AR  (median = {median_cs:.1f}s)'),
            Patch(facecolor='#FBF887', edgecolor='none', alpha=0.7,
                  label='CS period (warped)'),
        ]
        ax_neural.legend(
            handles=legend_handles,
            loc='upper right', fontsize=8.5,
            frameon=True, framealpha=0.85, edgecolor='#CCCCCC',
            handlelength=1.4, borderpad=0.6
        )

        fig.subplots_adjust(left=0.10, right=0.97, top=0.93, bottom=0.10)
        return fig

    @staticmethod
    def _add_region_labels(ax, median_cs, pre=5.0, post=15.0):
        """Add subtle region labels above the top panel."""
        y_top = ax.get_ylim()[1] * 0.97
        ax.text(-pre / 2,   y_top, 'Pre-CS',  ha='center', va='top',
                fontsize=7, color='gray', style='italic')
        ax.text(median_cs / 2, y_top, '← warped →', ha='center', va='top',
                fontsize=7, color='#8B7A00', style='italic')
        ax.text(median_cs + post / 2, y_top, 'Post-AR', ha='center', va='top',
                fontsize=7, color='gray', style='italic')
    # ── Failed trial behavior panel (public entry) ───────────────────────────

    def plot_failed(self, mouse_id, session,
                    cs_onset_times, cs_offset_times, t1,
                    failed_indices,
                    failed_snippets, failed_time,
                    trial_classifications=None):
        """
        Generate 2-panel behavior + neural figure for FAILED trials.

        Fixed axis (no time warping):
          Pre-CS: -5 to 0s
          CS:      0 to 15s  (all failed trials have CS = 15s)
          Post-CS: 15 to 30s

        Panel 1 (top):    % Freezing mean ± SEM (step plot, blue)
        Panel 2 (bottom): Neural ΔF/F mean ± SEM (line plot, black)

        Saved as:
          Individual_Plots/{mouse_id}/Behavior_Panel/
            {mouse_id}_{session}_Behavior_Neural_Panel_Failed.pdf/.png

        Args:
            mouse_id              : str
            session               : str
            cs_onset_times        : 1-D array  all CS onset times relative to t1 (s)
            cs_offset_times       : 1-D array  all CS offset times relative to t1 (s)
            t1                    : float
            failed_indices        : list/array  0-based indices of failed trials
            failed_snippets       : 2-D array (n_failed × n_timepoints)
            failed_time           : 1-D time vector for failed_snippets
            trial_classifications : list of dicts (optional)
        """
        if len(failed_indices) == 0:
            self.logger.info(
                f"{mouse_id} {session}: no failed trials, skipping failed behavior panel"
            )
            return

        if failed_snippets is None or len(failed_snippets) == 0:
            self.logger.info(
                f"{mouse_id} {session}: no failed snippets available"
            )
            return

        # ── Get freeze data for failed trials ─────────────────────────────
        # Use TDT timestamps directly (cs_onset_times + t1 = absolute freeze-CSV
        # seconds) — same approach as successful trials. This works for all mice
        # regardless of cohort, no timing Excel needed.
        freeze_snippets_failed = None
        freeze_time_failed     = None

        if self.freeze_data_root is not None:
            try:
                freeze_signal = self._load_freeze_signal(mouse_id, session)
                if freeze_signal is not None:
                    freeze_snippets_failed, freeze_time_failed =                         self._extract_freeze_snippets_failed_tdt(
                            freeze_signal, cs_onset_times, t1, failed_indices
                        )
                    # Cache for group-level panel access
                    self._last_freeze_snippets = freeze_snippets_failed
                    self._last_freeze_time     = freeze_time_failed
            except Exception as _e:
                self.logger.debug(
                    f"Freeze data not loaded for {mouse_id} {session}: {_e}"
                )

        # Slice neural to -5 to +30s window (failed_time already spans this)
        # Just use directly — failed snippets are already CS-anchored -15 to +30s
        # We display -5 to +30s
        display_mask    = failed_time >= -5.0
        neural_time     = failed_time[display_mask]
        neural_snippets = failed_snippets[:, display_mask]

        # ── Build figure ──────────────────────────────────────────────────
        fig = self._build_figure_failed(
            mouse_id, session,
            freeze_snippets_failed, freeze_time_failed,
            neural_snippets, neural_time,
            len(failed_indices)
        )

        # ── Save ──────────────────────────────────────────────────────────
        save_dir = (self.output_dir / 'Individual_Plots'
                    / mouse_id / 'Behavior_Panel')
        save_dir.mkdir(parents=True, exist_ok=True)
        stem = save_dir / f'{mouse_id}_{session}_Behavior_Neural_Panel_Failed'

        (save_dir / 'pngs').mkdir(parents=True, exist_ok=True)
        (save_dir / 'pdfs').mkdir(parents=True, exist_ok=True)
        fig.savefig(str(save_dir / 'pngs' / stem.name) + '.png', dpi=300, bbox_inches='tight')
        fig.savefig(str(save_dir / 'pdfs' / stem.name) + '.pdf', dpi=300, bbox_inches='tight')
        plt.close(fig)
        self.logger.info(f"Saved failed behavior panel: pdfs/{stem.name}.pdf")


    def _extract_freeze_snippets_failed_tdt(self, freeze_signal,
                                             cs_onset_times, t1,
                                             failed_indices):
        """
        Extract freeze snippets for failed trials using TDT timestamps.
        Same approach as _extract_freeze_snippets (successful) — uses
        cs_onset_times + t1 to get absolute freeze-CSV seconds.

        Window: Pre-CS (-5 to 0s) | CS (0 to 15s) | Post-CS (15 to 30s)

        Args:
            freeze_signal   : 1-D array indexed by absolute session second
            cs_onset_times  : all CS onset times relative to t1 (from TDT)
            t1              : float, offset so cs_onset + t1 = freeze CSV second
            failed_indices  : 0-based indices of failed trials

        Returns (snippets 2-D array, time_vector) or (None, None).
        """
        PRE  = 5
        CS   = 15
        POST = 15

        sig_len = len(freeze_signal)

        time_vec = np.concatenate([
            np.arange(-PRE, 0),       # -5,-4,-3,-2,-1
            np.arange(0, CS),         # 0..14
            np.arange(CS, CS + POST)  # 15..29
        ]).astype(float)

        snippets = []

        for trial_idx in failed_indices:
            trial_idx = int(trial_idx)
            if trial_idx >= len(cs_onset_times):
                continue

            # Absolute second in freeze CSV — same as successful trial logic
            cs_abs = cs_onset_times[trial_idx] + t1
            cs_sec = int(np.floor(cs_abs))

            start = cs_sec - PRE
            end   = cs_sec + CS + POST

            if start < 0 or end > sig_len:
                self.logger.debug(
                    f"  Trial {trial_idx}: freeze window out of bounds "
                    f"({start}–{end}), skipping"
                )
                continue

            vals = np.nan_to_num(freeze_signal[start:end], nan=0.0)
            if len(vals) != PRE + CS + POST:
                continue

            snippets.append(vals)

        if not snippets:
            return None, None

        return np.array(snippets), time_vec

    def _extract_freeze_snippets_failed(self, freeze_signal, excel_data, failed_indices):
        """
        Extract freeze snippets for failed trials.
        Window: Pre-CS (-5 to 0s) | CS (0 to 15s) | Post-CS (15 to 30s)
        Using Excel entry times (freeze software reference).

        Returns (snippets 2-D, time_vector) or (None, None).
        """
        PRE  = 5
        CS   = 15
        POST = 15

        excel_entry = excel_data.get('entry', [])
        if not excel_entry:
            return None, None

        sig_len = len(freeze_signal)

        # Time vector: integers from -5 to 29 (35 points)
        time_vec = np.concatenate([
            np.arange(-PRE, 0),            # -5,-4,-3,-2,-1
            np.arange(0, CS),              # 0..14
            np.arange(CS, CS + POST)       # 15..29
        ]).astype(float)

        snippets = []

        for trial_idx in failed_indices:
            if int(trial_idx) >= len(excel_entry):
                continue
            cs_sec = int(np.floor(excel_entry[int(trial_idx)]))

            start = cs_sec - PRE
            end   = cs_sec + CS + POST

            if start < 0 or end > sig_len:
                continue

            vals = np.nan_to_num(freeze_signal[start:end], nan=0.0)
            if len(vals) != PRE + CS + POST:
                continue

            snippets.append(vals)

        if not snippets:
            return None, None

        return np.array(snippets), time_vec

    def _build_figure_failed(self, mouse_id, session,
                              freeze_snippets, freeze_time,
                              neural_snippets, neural_time,
                              n_trials):
        """Build 2-panel figure for failed trials."""
        plt.rcParams.update({
            'font.family':       'Arial',
            'font.size':         11,
            'axes.linewidth':    1.2,
            'xtick.major.width': 1.2,
            'ytick.major.width': 1.2,
            'xtick.major.size':  4,
            'ytick.major.size':  4,
            'xtick.direction':   'out',
            'ytick.direction':   'out',
        })

        fig, (ax_freeze, ax_neural) = plt.subplots(
            2, 1,
            figsize=(9, 6),
            gridspec_kw={'height_ratios': [1, 1], 'hspace': 0.08},
            sharex=True
        )

        fig.suptitle(
            f'{mouse_id}  —  {session}  —  Failed Trials',
            fontsize=13, fontweight='bold', y=0.98
        )

        x_min = -5.0
        x_max = 30.0

        for ax in (ax_freeze, ax_neural):
            ax.set_xlim(x_min, x_max)
            # CS period shading (0 to 15s)
            ax.axvspan(0, 15, color='#FBF887', alpha=0.35, zorder=0, linewidth=0)
            ax.axvline(0,  color='#BB1F1F', linewidth=1.5, zorder=5)  # CS onset
            ax.axvline(15, color='#444444', linewidth=1.5,             # CS offset / US
                       linestyle='--', zorder=5)
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.spines['left'].set_linewidth(1.2)
            ax.spines['bottom'].set_linewidth(1.2)

        # ── Panel 1: % Freezing ──────────────────────────────────────────
        if freeze_snippets is not None and len(freeze_snippets) > 0:
            f_mean = np.mean(freeze_snippets, axis=0)
            f_sem  = np.std(freeze_snippets, axis=0) / np.sqrt(len(freeze_snippets))
            ax_freeze.step(freeze_time, f_mean, color='#1F77B4',
                           linewidth=1.8, where='post', zorder=10)
            ax_freeze.fill_between(freeze_time, f_mean - f_sem, f_mean + f_sem,
                                   color='#1F77B4', alpha=0.18, zorder=5, step='post')
        else:
            ax_freeze.text(0.5, 0.5, 'Freeze data not available',
                           transform=ax_freeze.transAxes,
                           ha='center', va='center', color='gray')

        ax_freeze.axhline(0, color='#AAAAAA', linewidth=0.8,
                          linestyle='--', zorder=1)
        ax_freeze.set_ylabel('% Freezing', fontsize=11, labelpad=6)
        ax_freeze.set_ylim(-5, 110)
        ax_freeze.set_yticks([0, 25, 50, 75, 100])

        label_y = 104
        ax_freeze.text(-2.5, label_y, 'Pre-CS',
                       ha='center', va='bottom', fontsize=8,
                       color='#888888', style='italic')
        ax_freeze.text(7.5, label_y, 'CS  (15s)',
                       ha='center', va='bottom', fontsize=8,
                       color='#8B7A00', style='italic')
        ax_freeze.text(22.5, label_y, 'Post-CS',
                       ha='center', va='bottom', fontsize=8,
                       color='#888888', style='italic')
        ax_freeze.text(0.98, 0.96, f'n = {n_trials} trials',
                       transform=ax_freeze.transAxes,
                       ha='right', va='top', fontsize=9, color='#444444')

        # ── Panel 2: Neural ΔF/F ────────────────────────────────────────
        n_mean = np.mean(neural_snippets, axis=0)
        n_sem  = np.std(neural_snippets, axis=0) / np.sqrt(len(neural_snippets))

        ax_neural.plot(neural_time, n_mean, color='black',
                       linewidth=1.8, zorder=10)
        ax_neural.fill_between(neural_time, n_mean - n_sem, n_mean + n_sem,
                               color='black', alpha=0.15, zorder=5)
        ax_neural.axhline(0, color='#AAAAAA', linewidth=0.8,
                          linestyle='--', zorder=1)
        ax_neural.set_ylabel('ΔF/F (%)', fontsize=11, labelpad=6)
        ax_neural.yaxis.set_major_formatter(FormatStrFormatter('%.1f'))
        ax_neural.set_xlabel('Time from CS Onset (s)', fontsize=10, labelpad=6)

        from matplotlib.lines import Line2D
        from matplotlib.patches import Patch
        ax_neural.legend(
            handles=[
                Line2D([0],[0], color='#BB1F1F', lw=1.5, label='CS Onset'),
                Line2D([0],[0], color='#444444', lw=1.5,
                       linestyle='--', label='CS Offset / US (15s)'),
                Patch(facecolor='#FBF887', edgecolor='none',
                      alpha=0.7, label='CS period'),
            ],
            loc='upper right', fontsize=8.5,
            frameon=True, framealpha=0.85, edgecolor='#CCCCCC',
        )

        fig.subplots_adjust(left=0.10, right=0.97, top=0.93, bottom=0.10)
        return fig