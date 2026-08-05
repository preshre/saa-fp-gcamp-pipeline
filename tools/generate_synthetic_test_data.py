"""
Generates a small, self-contained synthetic test dataset for one mouse,
covering all 6 sessions (SAA1-3, LTM1-2, PAVLOVIAN). Runs the REAL
SAAMouse.run_analysis() pipeline on fabricated raw signals (only
load_data/extract_timestamps are overridden) so the resulting cache
pickle is structurally guaranteed to match what a real run produces —
every downstream writer/plotter sees exactly the shape it expects.

This is what generated test_data/ in this repo. Re-run it if you
change SAAMouse's result structure and need to regenerate the fixture.

Usage:
    python tools/generate_synthetic_test_data.py [output_dir]
    # output_dir defaults to test_data/ at the repo root

Output layout (relative to output_dir):
  experiment/Test_Cohort_Analysis.xlsx
  experiment/M001_SAA1-260101-090000/dummy.tev   (empty placeholder tank)
  experiment/M001_SAA2-260101-090000/dummy.tev
  experiment/M001_SAA3-260101-090000/dummy.tev
  experiment/M001_LTM1-260101-090000/dummy.tev
  experiment/M001_LTM2-260101-090000/dummy.tev
  experiment/M001_PAVLOVIAN-260101-090000/dummy.tev
  cache/all_results.pkl
"""
import sys
import pickle
import shutil
from pathlib import Path

import numpy as np
import yaml
import openpyxl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from saa_analysis.core.saa_mouse import SAAMouse

MOUSE_ID = "M001"
SEX = "F"
SUBJECT_ID = "TEST_A1"
GROUP = "PL_SIStag.GCaMP8m"
FS = 1017.25
CS_DURATION_THRESHOLD = 14.9

SESSIONS = {
    "SAA1": 11, "SAA2": 11, "SAA3": 11,
    "LTM1": 5, "LTM2": 5,
    "PAVLOVIAN": 1,
}


def make_synthetic_session(n_trials, rng):
    """Build fabricated raw signal + CS/Shck epoc times for one session."""
    trial_gap = 45.0  # seconds between trial starts
    pre_pad = 120.0    # matches real t1 = cs_onset[0] - 120
    post_pad = 60.0

    cs_onset = pre_pad + np.arange(n_trials) * trial_gap
    # Alternate successful (short) / failed (full 15s) trials, with variety
    durations = np.array([
        (4.0 + 3.0 * rng.random()) if i % 3 != 0 else 15.0
        for i in range(n_trials)
    ])
    cs_offset = cs_onset + durations

    total_duration = cs_onset[-1] + trial_gap + post_pad
    n = int(total_duration * FS)
    t = np.arange(n) / FS

    # Fabricated dF/F-like signal: slow bleach decay + noise + small transients
    # timed near each CS onset, plus one deliberate large artifact spike so
    # the artifact-removal step has something to actually do.
    signal_raw = 100 + 8 * np.exp(-t / 400) + rng.normal(0, 0.4, n)
    control_raw = 92 + 6 * np.exp(-t / 400) + rng.normal(0, 0.4, n)
    for onset in cs_onset:
        idx = int(onset * FS)
        width = int(2 * FS)
        if idx + width < n:
            bump = 2.5 * np.exp(-((np.arange(width) - width / 3) ** 2) / (2 * (0.3 * FS) ** 2))
            signal_raw[idx:idx + width] += bump
    # one artifact ~1/3 through the session
    art_idx = n // 3
    if art_idx + 5 < n:
        signal_raw[art_idx:art_idx + 5] += 60

    us_onset = cs_offset[durations >= CS_DURATION_THRESHOLD]  # failed trials get shock

    return {
        "signal_raw": signal_raw,
        "control_raw": control_raw,
        "fs": FS,
        "cs_onset": cs_onset,       # relative-to-t1 style, t1 will be 0 here
        "cs_offset": cs_offset,
        "us_onset": us_onset,
        "t1": 0.0,
    }


class SyntheticSAAMouse(SAAMouse):
    """SAAMouse with load_data/extract_timestamps replaced by fabricated data."""

    def __init__(self, synth, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._synth = synth

    def load_data(self):
        s = self._synth
        self.t1 = s["t1"]
        self.signal_raw = s["signal_raw"]
        self.control_raw = s["control_raw"]
        self.fs = s["fs"]
        self.time = np.arange(len(self.signal_raw)) / self.fs

    def extract_timestamps(self):
        s = self._synth
        self.cs_onset = s["cs_onset"] - self.t1
        self.cs_offset = s["cs_offset"] - self.t1
        self.us_onset = s["us_onset"] - self.t1 if len(s["us_onset"]) else np.array([])


def build(out_dir: Path):
    out_dir = Path(out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    (out_dir / "experiment").mkdir(parents=True)
    (out_dir / "cache").mkdir(parents=True)
    plot_scratch = out_dir / "_scratch_plots"
    plot_scratch.mkdir(parents=True)

    # --- config (mirrors real config.yaml's read keys) ---
    config = {
        "trial_classification": {"cs_duration_threshold_sec": CS_DURATION_THRESHOLD},
        "signal": {"gcamp_stream": "_465A", "control_stream": "_405A"},
    }

    # --- cohort Excel matching CohortParser's exact expected layout ---
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.cell(row=1, column=1, value="20260101 PL_SIStag.TSC.GCaMP8 CT1 SAA")
    ws.cell(row=2, column=1, value="Animal")
    ws.cell(row=2, column=2, value="Animal")
    ws.cell(row=2, column=3, value="Sex")
    ws.cell(row=2, column=4, value="Subject ID")
    ws.cell(row=2, column=5, value="Group")
    ws.cell(row=3, column=2, value=MOUSE_ID)
    ws.cell(row=3, column=3, value=SEX)
    ws.cell(row=3, column=4, value=SUBJECT_ID)
    ws.cell(row=3, column=5, value=GROUP)
    wb.save(out_dir / "experiment" / "Test_Cohort_Analysis.xlsx")

    # --- empty placeholder TDT tank folders (FolderScanner only checks for
    #     a *.tev filename, never reads TDT binary content) ---
    for session in SESSIONS:
        tank_dir = out_dir / "experiment" / f"{MOUSE_ID}_{session}-260101-090000"
        tank_dir.mkdir(parents=True)
        (tank_dir / "dummy.tev").touch()

    # --- run the REAL pipeline on fabricated signals ---
    rng = np.random.default_rng(42)
    mouse_metadata = {
        "animal": MOUSE_ID, "sex": SEX,
        "subject_id": SUBJECT_ID, "group": GROUP,
    }
    all_results = {MOUSE_ID: {}}

    for session, n_trials in SESSIONS.items():
        synth = make_synthetic_session(n_trials, rng)
        mouse = SyntheticSAAMouse(
            synth,
            tdt_path=out_dir / "experiment" / f"{MOUSE_ID}_{session}-260101-090000",
            mouse_metadata=mouse_metadata,
            session_type=session,
            config=config,
            output_dir=plot_scratch,
        )
        result = mouse.run_analysis()
        all_results[MOUSE_ID][session] = result
        print(f"  {session}: {result['n_failed']} failed, {result['n_successful']} successful")

    with open(out_dir / "cache" / "all_results.pkl", "wb") as f:
        pickle.dump({"all_results": all_results, "global_shuttling_data": {}}, f)

    shutil.rmtree(plot_scratch, ignore_errors=True)

    print(f"\nDone. Output at {out_dir}")


if __name__ == "__main__":
    default_out = Path(__file__).resolve().parents[1] / "test_data"
    build(Path(sys.argv[1]) if len(sys.argv) > 1 else default_out)
