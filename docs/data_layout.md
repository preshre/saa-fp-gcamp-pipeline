# Expected data layout

Pulled directly from what `saa_analysis/ingest/` actually parses —
correct this if any of it is stale relative to your real folder
conventions.

## Experiment folder

Passed as `--input`. Must contain:

- **Exactly one** cohort metadata Excel file, matched by filename
  pattern `*Cohort*.xlsx` / `*Analysis*.xlsx` (case-insensitive) —
  see `ingest/cohort_parser.py`.
- One subfolder per TDT tank (per mouse per session).

## TDT tank folder naming

`ingest/folder_scanner.py` extracts the mouse ID and session by
splitting the folder name on `-`/`_`. Patterns it expects, e.g.:

```
B712_SAA1-250318-154704
B712-SAA1-250318
```

## TDT streams / epocs read

From `config.yaml` (`ingest/tdt_loader.py`):

| Config key | TDT name | Meaning |
|---|---|---|
| `signal.gcamp_stream` | `_465A` | GCaMP signal |
| `signal.control_stream` | `_405A` | Isosbestic control |
| `epoc_names.cs` | `CS__` | CS onset/offset (required — load fails without it) |
| `epoc_names.shock` | `Shck` | US/shock delivery |
| `epoc_names.camera` | `Cam1` | Camera sync |
| `epoc_names.port_a` | `PrtA` | Port A (shuttle box side) |
| `epoc_names.port_b` | `PrtB` | Port B (shuttle box side) |

## Optional behavioral / freeze data

- `--behavior-data`: folder of GraphicState CSV files, parsed by
  `ingest/behavioral_csv_parser.py`, enables post-AR shuttling
  analysis.
- `--freeze-data`: folder matching the freeze-scoring export layout
  (`PL_SIStag.TSC.GCaMP SAA_ff Behavior`-style), enables the
  behavior+neural 3-panel figure and timeline validation.

## Sessions / groups (from `cohort_parser.py` + manuscript context)

- Sessions: `SAA1`, `SAA2`, `SAA3` (11 CS trials each), `LTM1`, `LTM2`,
  `PAVLOVIAN` (1 CS trial)
- Groups: `PL_SIStag.GCaMP8m` (WT), `PL_SIStag.Tsc2cHET.GCaMP8m`
  (cHET); `PL_SIStag.Tsc2cKO.GCaMP8m` (KO) is parsed but excluded from
  group analysis
- Cohort Excel rows prefixed `Exclude [...]` are parsed but excluded
  from group-level analysis (still available for individual-mouse
  outputs)

## To do

- [ ] Confirm the tank-folder naming patterns above are exhaustive —
      `folder_scanner.py`'s split-on-`-`/`_` logic is somewhat
      permissive and may accept folder names it shouldn't
- [ ] Document the exact cohort Excel column layout expected by
      `cohort_parser.py::parse()`
