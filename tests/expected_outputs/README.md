# expected_outputs/

Intended to hold one sanitized reference log from a real run, so future
runs can be diffed against known-good output as a regression check.

**Not populated yet** — no log file was included in the outputs you
uploaded during this restructure (the output zip had the Excel/plot
files but not the `.log` file `run_analysis.py` writes per run).

To add one: run the pipeline once, then before committing the log,
scrub the Google Drive path (it embeds your Stony Brook email) from
the log header — the original log lines look like:

```
Input: G:\Shared drives\...\PL_SIStag.TSC.GCaMP8 SAA
```

Replace the real path with something like `<experiment_folder>`
before committing.
