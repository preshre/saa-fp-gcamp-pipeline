"""
Timeline Validator for SAA Fiber Photometry Pipeline
=====================================================
Runs AFTER all individual mouse analyses are complete.

For every animal × every session, compares:
  - TDT CS onset  (absolute session seconds)  vs  Freeze Excel 'entry'
  - TDT CS offset (absolute session seconds)  vs  Freeze Excel 'exit'
  - TDT CS duration (offset - onset)          vs  Freeze Excel 'latency'

Outputs:
  1. Detailed log lines (INFO/ERROR) for each trial
  2. Timeline_Validation_Report.csv  in Consolidated_Excel/

Usage (called from run_analysis.py after Step 3):
    from saa_analysis.processing.timeline_validator import TimelineValidator
    validator = TimelineValidator(freeze_data_root, output_dir)
    validator.run(all_results, cohort_data)
"""

import csv
import logging
import numpy as np
import pandas as pd
from pathlib import Path


class TimelineValidator:
    """
    Validates that TDT (neural) timestamps match freeze-frame Excel timestamps
    for every animal × session × CS trial.
    """

    TOLERANCE_SEC = 2.0  # acceptable difference between TDT and Excel (seconds)

    def __init__(self, freeze_data_root, output_dir):
        """
        Args:
            freeze_data_root : Path  root folder containing CT1, CT2 … subfolders
                               each of which has a timing Excel + freeze CSVs
            output_dir       : Path  pipeline output directory
        """
        self.freeze_data_root = Path(freeze_data_root)
        self.output_dir       = Path(output_dir)
        self.logger           = logging.getLogger(self.__class__.__name__)

        # Cache: excel_path → {session → DataFrame}  so we don't re-read files
        self._excel_cache = {}

    # ── public entry point ────────────────────────────────────────────────────

    def run(self, all_results, cohort_data):
        """
        Run validation for every mouse × session in all_results.

        Args:
            all_results  : dict  {mouse_id: {session: results_dict}}
                           results_dict must contain 'cs_onset_abs', 'cs_offset_abs'
            cohort_data  : dict  from CohortParser (used for group metadata)
        """
        sep  = "=" * 70
        sep2 = "-" * 70

        self.logger.info("")
        self.logger.info(sep)
        self.logger.info("STEP 3.5 — TIMELINE VALIDATION (Neural TDT vs Freeze Excel)")
        self.logger.info(f"Freeze data root : {self.freeze_data_root}")
        self.logger.info(f"Tolerance        : ±{self.TOLERANCE_SEC}s per trial")
        self.logger.info(sep)

        report_rows = []   # collected for CSV output
        summary = {
            'total_trials': 0,
            'passed': 0,
            'failed': 0,
            'skipped': 0,      # mouse/session not found in any Excel
        }

        for mouse_id in sorted(all_results.keys()):
            for session in sorted(all_results[mouse_id].keys()):
                result = all_results[mouse_id][session]

                # Need absolute timestamps — skip if not present
                if 'cs_onset_abs' not in result or 'cs_offset_abs' not in result:
                    self.logger.warning(
                        f"  {mouse_id} | {session} : no absolute timestamps in "
                        f"results (old pipeline run?) — skipping"
                    )
                    summary['skipped'] += 1
                    continue

                tdt_onsets  = np.array(result['cs_onset_abs'])
                tdt_offsets = np.array(result['cs_offset_abs'])
                trial_classifications = result.get('trial_classifications', [])

                rows = self._validate_one_session(
                    mouse_id, session,
                    tdt_onsets, tdt_offsets,
                    trial_classifications,
                    summary
                )
                report_rows.extend(rows)

        # ── overall summary ───────────────────────────────────────────────────
        self.logger.info(sep)
        self.logger.info("VALIDATION SUMMARY")
        self.logger.info(sep2)
        self.logger.info(
            f"  Total trials checked : {summary['total_trials']}"
        )
        self.logger.info(
            f"  PASSED               : {summary['passed']}"
        )
        self.logger.info(
            f"  FAILED               : {summary['failed']}"
        )
        self.logger.info(
            f"  Skipped (no Excel)   : {summary['skipped']}"
        )

        if summary['failed'] == 0 and summary['total_trials'] > 0:
            self.logger.info(
                "  ✓ ALL TRIALS PASSED — neural and freeze timelines are aligned"
            )
        elif summary['failed'] > 0:
            self.logger.error(
                f"  ✗ {summary['failed']} TRIALS FAILED — "
                f"neural and freeze timelines do NOT match for those trials. "
                f"Behavior panel figures for affected animals will be INCORRECT."
            )
        self.logger.info(sep)

        # ── write CSV report ──────────────────────────────────────────────────
        if report_rows:
            self._write_csv_report(report_rows)

    # ── per-session validation ────────────────────────────────────────────────

    def _validate_one_session(self, mouse_id, session,
                               tdt_onsets, tdt_offsets,
                               trial_classifications,
                               summary):
        """
        Compare TDT timestamps vs Excel for one mouse × session.
        Logs results and returns list of report row dicts.
        """
        sep2 = "-" * 70

        # Find the timing Excel that contains this mouse
        excel_path = self._find_excel_for_mouse(mouse_id, session)

        if excel_path is None:
            self.logger.warning(
                f"  {mouse_id} | {session} : no timing Excel found — skipping"
            )
            summary['skipped'] += len(tdt_onsets)
            return [{
                'mouse_id': mouse_id, 'session': session,
                'cs_trial': f'CS{i+1}', 'status': 'SKIPPED',
                'tdt_onset': f'{tdt_onsets[i]:.2f}',
                'excel_onset': 'N/A',
                'onset_diff': 'N/A',
                'tdt_offset': f'{tdt_offsets[i]:.2f}',
                'excel_offset': 'N/A',
                'offset_diff': 'N/A',
                'tdt_duration': f'{tdt_offsets[i]-tdt_onsets[i]:.2f}',
                'excel_duration': 'N/A',
                'duration_diff': 'N/A',
                'trial_type': trial_classifications[i]['type']
                              if i < len(trial_classifications) else 'unknown',
                'notes': 'No timing Excel found for this mouse/session',
            } for i in range(len(tdt_onsets))]

        # Read timing data from Excel
        excel_data = self._read_excel_timing(excel_path, mouse_id, session)

        if excel_data is None:
            self.logger.warning(
                f"  {mouse_id} | {session} : mouse not in {excel_path.name} — skipping"
            )
            summary['skipped'] += len(tdt_onsets)
            return [{
                'mouse_id': mouse_id, 'session': session,
                'cs_trial': f'CS{i+1}', 'status': 'SKIPPED',
                'tdt_onset': f'{tdt_onsets[i]:.2f}',
                'excel_onset': 'N/A',
                'onset_diff': 'N/A',
                'tdt_offset': f'{tdt_offsets[i]:.2f}',
                'excel_offset': 'N/A',
                'offset_diff': 'N/A',
                'tdt_duration': f'{tdt_offsets[i]-tdt_onsets[i]:.2f}',
                'excel_duration': 'N/A',
                'duration_diff': 'N/A',
                'trial_type': trial_classifications[i]['type']
                              if i < len(trial_classifications) else 'unknown',
                'notes': f'Mouse not found in {excel_path.name}',
            } for i in range(len(tdt_onsets))]

        excel_entry   = excel_data['entry']
        excel_exit    = excel_data['exit']
        excel_latency = excel_data['latency']

        n_tdt   = len(tdt_onsets)
        n_excel = len(excel_entry)
        n_cmp   = min(n_tdt, n_excel)

        # Header for this mouse/session block
        self.logger.info("")
        self.logger.info(
            f"  {mouse_id} | {session}  "
            f"[Excel: {excel_path.parent.name}/{excel_path.name}]"
        )
        self.logger.info(
            f"  {'CS':<5} | {'TDT_on':>8} {'XL_on':>8} {'Δon':>6} | "
            f"{'TDT_off':>8} {'XL_off':>8} {'Δoff':>6} | "
            f"{'TDT_dur':>8} {'XL_dur':>8} {'Δdur':>6} | "
            f"{'Type':<12} | Status"
        )
        self.logger.info("  " + "-" * 100)

        session_pass = True
        report_rows  = []

        for i in range(n_cmp):
            t_on  = float(tdt_onsets[i])
            e_on  = float(excel_entry[i])
            d_on  = t_on - e_on

            t_off = float(tdt_offsets[i])
            e_off = float(excel_exit[i])
            d_off = t_off - e_off

            t_dur = t_off - t_on
            e_dur = float(excel_latency[i])
            d_dur = t_dur - e_dur

            trial_type = (trial_classifications[i]['type']
                          if i < len(trial_classifications) else 'unknown')

            on_ok  = abs(d_on)  <= self.TOLERANCE_SEC
            off_ok = abs(d_off) <= self.TOLERANCE_SEC
            dur_ok = abs(d_dur) <= self.TOLERANCE_SEC
            trial_ok = on_ok and off_ok and dur_ok

            status = "PASS" if trial_ok else "FAIL"
            if not trial_ok:
                session_pass = False
                summary['failed'] += 1
            else:
                summary['passed'] += 1
            summary['total_trials'] += 1

            # Build notes for failures
            notes = []
            if not on_ok:
                notes.append(f"onset_diff={d_on:+.2f}s")
            if not off_ok:
                notes.append(f"offset_diff={d_off:+.2f}s")
            if not dur_ok:
                notes.append(f"dur_diff={d_dur:+.2f}s")
            notes_str = "; ".join(notes) if notes else "OK"

            log_fn = self.logger.error if not trial_ok else self.logger.info
            log_fn(
                f"  CS{i+1:02d}  | "
                f"{t_on:8.1f} {e_on:8.1f} {d_on:+6.2f} | "
                f"{t_off:8.1f} {e_off:8.1f} {d_off:+6.2f} | "
                f"{t_dur:8.2f} {e_dur:8.1f} {d_dur:+6.2f} | "
                f"{trial_type:<12} | [{status}]"
            )

            report_rows.append({
                'mouse_id':       mouse_id,
                'session':        session,
                'cs_trial':       f'CS{i+1}',
                'trial_type':     trial_type,
                'status':         status,
                'tdt_onset':      f'{t_on:.2f}',
                'excel_onset':    f'{e_on:.1f}',
                'onset_diff':     f'{d_on:+.2f}',
                'tdt_offset':     f'{t_off:.2f}',
                'excel_offset':   f'{e_off:.1f}',
                'offset_diff':    f'{d_off:+.2f}',
                'tdt_duration':   f'{t_dur:.2f}',
                'excel_duration': f'{e_dur:.1f}',
                'duration_diff':  f'{d_dur:+.2f}',
                'notes':          notes_str,
                'excel_file':     excel_path.name,
            })

        # Handle count mismatch
        if n_tdt != n_excel:
            self.logger.warning(
                f"  !! Trial count mismatch: TDT={n_tdt}, Excel={n_excel}. "
                f"Only first {n_cmp} trials compared."
            )

        result_str = "✓ PASS" if session_pass else "✗ FAIL"
        self.logger.info(
            f"  {result_str} — {mouse_id} | {session}  "
            f"({sum(1 for r in report_rows if r['status']=='PASS')}/{len(report_rows)} trials OK)"
        )

        return report_rows

    # ── Excel helpers ─────────────────────────────────────────────────────────

    def _find_excel_for_mouse(self, mouse_id, session):
        """
        Search all CTn subfolders for the Excel that contains mouse_id
        in the given session sheet.

        Returns Path or None.
        """
        for cohort_dir in sorted(self.freeze_data_root.iterdir()):
            if not cohort_dir.is_dir():
                continue

            for xlsx in cohort_dir.glob('*.xlsx'):
                if xlsx.name.startswith('~$'):
                    continue

                # Check sheet names without reading full file
                try:
                    import openpyxl
                    wb = openpyxl.load_workbook(
                        str(xlsx), read_only=True, data_only=True
                    )
                    has_sheet = session in wb.sheetnames
                    wb.close()
                except Exception:
                    continue

                if not has_sheet:
                    continue

                # Check if mouse_id is in Animal ID column of this sheet
                try:
                    df = pd.read_excel(xlsx, sheet_name=session,
                                       header=None, usecols=[1])
                    ids = df.iloc[3:, 0].astype(str).str.strip().tolist()
                    if mouse_id in ids:
                        return xlsx
                except Exception:
                    continue

        return None

    def _read_excel_timing(self, excel_path, mouse_id, session):
        """
        Read entry, exit, latency columns for mouse_id from timing Excel.

        Returns dict {'entry': [...], 'exit': [...], 'latency': [...]}
        or None if mouse not found.
        """
        cache_key = f"{excel_path}|{session}"
        if cache_key not in self._excel_cache:
            try:
                df = pd.read_excel(excel_path, sheet_name=session, header=None)
                self._excel_cache[cache_key] = df
            except Exception as e:
                self.logger.warning(f"Cannot read {excel_path.name}: {e}")
                return None

        df = self._excel_cache[cache_key]

        # Locate the three CS1 column blocks in row 1 (entry / exit / latency)
        header_row1 = df.iloc[1].fillna('').astype(str).tolist()
        cs1_positions = [
            i for i, v in enumerate(header_row1) if v.strip() == 'CS1'
        ]

        if len(cs1_positions) < 3:
            self.logger.warning(
                f"Expected 3 CS1 column blocks in {excel_path.name} "
                f"sheet '{session}', found {len(cs1_positions)}"
            )
            return None

        # SAA sessions have 11 trials (CS1-CS11), LTM sessions have 5 (CS1-CS5)
        n_trials = 5 if 'LTM' in session.upper() else 11

        entry_cols   = list(range(cs1_positions[0], cs1_positions[0] + n_trials))
        exit_cols    = list(range(cs1_positions[1], cs1_positions[1] + n_trials))
        latency_cols = list(range(cs1_positions[2], cs1_positions[2] + n_trials))

        for row_idx in range(3, len(df)):
            animal_id = str(df.iloc[row_idx, 1]).strip()
            if animal_id != mouse_id:
                continue

            def _read(cols):
                vals = []
                for col in cols:
                    try:
                        v = float(df.iloc[row_idx, col])
                        vals.append(v)
                    except (ValueError, TypeError):
                        break
                return vals

            return {
                'entry':   _read(entry_cols),
                'exit':    _read(exit_cols),
                'latency': _read(latency_cols),
            }

        return None

    # ── CSV report ────────────────────────────────────────────────────────────

    def _write_csv_report(self, rows):
        """Write all validation results to a CSV file."""
        out_dir = self.output_dir / 'Consolidated_Excel'
        out_dir.mkdir(parents=True, exist_ok=True)
        csv_path = out_dir / 'Timeline_Validation_Report.csv'

        fieldnames = [
            'mouse_id', 'session', 'cs_trial', 'trial_type', 'status',
            'tdt_onset', 'excel_onset', 'onset_diff',
            'tdt_offset', 'excel_offset', 'offset_diff',
            'tdt_duration', 'excel_duration', 'duration_diff',
            'notes', 'excel_file',
        ]

        with open(csv_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

        # Count pass/fail for summary line
        n_pass = sum(1 for r in rows if r['status'] == 'PASS')
        n_fail = sum(1 for r in rows if r['status'] == 'FAIL')
        n_skip = sum(1 for r in rows if r['status'] == 'SKIPPED')

        self.logger.info(
            f"  Validation report saved: {csv_path}  "
            f"({n_pass} PASS / {n_fail} FAIL / {n_skip} SKIPPED)"
        )