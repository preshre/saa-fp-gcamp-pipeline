# legacy/

Archived modules — not deleted, not on the manuscript's critical path,
kept so any of them can be pulled back out if needed. None of the logic
in these files has been edited during the restructure; they were only
moved.

| File | Status | Superseded by / reason |
|---|---|---|
| `excel_writer.py` (`ExcelWriter`) | Superseded | Its output (`SAA_Failed_Trials_AUC.xlsx`, `SAA_Failed_Trials_Ymax.xlsx`, `SAA_Successful_Trials_AUC.xlsx`, `SAA_Successful_Trials_Ymax.xlsx`) was already being manually moved into `Consolidated_Excel/Archive/` after each run — `GroupAnalyzer`'s own `CS_AUC_Ymax_*.xlsx` output is the one actually used. **Still called from `run_analysis.py` STEP 5** (import repointed to `legacy.excel_writer`) so current run output is unchanged — see the comment at that import site if you want to remove the call instead. |
| `baseline_ref_auc_writer.py` (`BaselineRefAUCWriter`) | Abandoned | Confirmed not used in the manuscript. The call to this module (previously STEP 5.5b in `run_analysis.py`) has been **removed**, so a default run no longer attempts to generate it. |
| `baseline_ref_peth_plotter.py` (`BaselineRefPETHPlotter`) | Abandoned | Same as above — paired with `baseline_ref_auc_writer.py`, same STEP 5.5b, same removal. |
| `pav_norm_auc_writer.py` (`PavNormAUCWriter`) | Abandoned | Confirmed not used in the manuscript. Was never called from `run_analysis.py` — no orchestration change needed. |
| `pav_norm_peth_plotter.py` (`PavNormPETHPlotter`) | Abandoned | Same as above — never wired into `run_analysis.py`. |
| `preprocessing.py` | Unused duplicate | Module-level functions duplicating `saa_analysis.core.base_mouse.BaseMouse`'s preprocessing chain. Only ever imported by its own package `__init__.py`, never called by any other module. `BaseMouse` is the actual implementation used by the pipeline. |

## Difference between `legacy/` and `*/future/`

- **`legacy/`** — confirmed not part of the paper, and (for the baseline-ref
  pair) removed from the run flow. Kept for reference/revert only.
- **`saa_analysis/{io,processing,visualization}/future/`** — not currently
  producing a manuscript output either, but still actively called from
  `run_analysis.py` every run, and you may use them later. See each
  `future/__init__.py` for specifics (`cs_auc_writer.py`,
  `trial_history_pca.py`, `truncated_peth_plotter.py`).
