# SAA Fiber Photometry Analysis Pipeline

Analysis pipeline for SAA (Signaled Active Avoidance) fiber photometry
data — [[prerana-shrestha|Shrestha Lab]], Stony Brook University.

## Quick start

```bash
pip install -e .

python run_analysis.py \
  --input  /path/to/experiment/folder \
  --output /path/to/results
```

Run `python run_analysis.py --help` for the full flag list
(`--behavior-data`, `--freeze-data`, `--use-cache`, `--clear-cache`,
`--skip-group`, etc.).

## For reviewers — try it without any real data

No TDT tanks or lab access needed. [`test_data/`](test_data/) has a
small synthetic single-mouse dataset that exercises the full pipeline
end-to-end — see [`test_data/README.md`](test_data/README.md) for the
exact commands. Everything runs in under a minute.

## What it does

1. Parses cohort metadata (Excel file in the experiment folder)
2. Scans for TDT tanks and validates mouse counts (Excel vs. folders)
3. Per mouse: loads TDT data, extracts timestamps, classifies trials
   (failed vs. successful), preprocesses signals, computes metrics,
   generates plots
4. Group-level analysis: PETHs, heatmaps, overlays, Excel summaries
5. See [`docs/outputs.md`](docs/outputs.md) for the full map of every
   output file to the module that produces it, and its status
   (canonical / kept-for-future-use / archived)

## Repository layout

```
saa_analysis/
├── core/           # BaseMouse (preprocessing), SAAMouse, TrialClassifier
├── ingest/         # TDT loading, cohort parsing, folder scanning
├── processing/      # Aggregation, group analysis, Excel writers
│   └── future/      # Not in the current manuscript, kept for later use
├── io/             # Excel writers
│   └── future/      # Not in the current manuscript, kept for later use
├── visualization/   # PETH / heatmap / behavior-panel plotting
│   └── future/      # Not in the current manuscript, kept for later use
└── utils/          # Logging/path/validation helpers (currently unwired)

legacy/             # Archived — superseded or abandoned modules,
                    # logic unmodified, off the default run path
                    # (see legacy/README.md for what replaced each one)
docs/               # Methods notes, data layout, full output map
tests/              # Unit tests + a sanitized reference log
test_data/          # Synthetic 1-mouse dataset for reviewers (no
                    # real TDT tanks needed) — see test_data/README.md
```

## Configuration

`config.yaml` at the repo root. Note: only
`trial_classification.cs_duration_threshold_sec` is currently read by
the code — the rest of the file documents intended parameters but
isn't wired up yet.

## Requirements

- Python 3.8+
- TDT data access
- Cohort metadata Excel file in the experiment folder

## Troubleshooting

**"No cohort Excel file found"** — ensure exactly one `.xlsx` file
with "Cohort" or "Analysis" in its name exists in the experiment folder.

**"Mice in Excel have no TDT tanks"** — check that TDT tank folders
exist for every mouse listed in the cohort Excel, and that folder
naming follows `MouseID_SessionName-YYMMDD-HHMMSS`.

**"TDT tanks found for mice not in Excel"** — a warning, not an error;
those mice are skipped. Add them to the cohort Excel if they should be
included.

For detailed logs, check the `.log` file written to your output directory.
