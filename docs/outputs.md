# Output map

Every file the pipeline can produce, the module that produces it, and
its status as of this restructure (Aug 2026). "Canonical" means the
logic was left untouched during the restructure — only file location
and naming changed. Nothing in this table implies a promise about
what's actually in the submitted manuscript beyond what was confirmed
directly against uploaded output files and separately-provided xlsx
files.

## Canonical — confirmed against real output files

| Output | Module |
|---|---|
| `Consolidated_Excel/CS_AUC_Ymax_{SAA,LTM} Failed & Successful.xlsx`, `Median_CS_Duration_Per_Mouse.xlsx` | `saa_analysis/processing/group_analyzer.py` |
| `Consolidated_Excel/Consolidated_Ymin_PostAR.xlsx` | `saa_analysis/io/ymin_excel_writer.py` |
| `Consolidated_Excel/Freeze_Neural_Correlation/Freeze_Neural_{SAA,LTM}.xlsx` | `saa_analysis/processing/freeze_neural_table_writer.py` |
| `Consolidated_Excel/Timeline_Validation_Report.csv` | `saa_analysis/processing/timeline_validator.py` |
| `Consolidated_Excel/CS_AUC_Matched_Epochs_{SAA,LTM}.xlsx` | `saa_analysis/io/cs_auc_matched_epochs_writer.py` |
| `Consolidated_Excel/consolidated_AUC_{saa,ltm}_postCS_5s.xlsx` | `saa_analysis/io/cs_auc_writer_5s.py` |
| `Consolidated_Excel/Pavlovian_Trials_Metrics.xlsx` | `saa_analysis/processing/pavlovian_metrics_writer.py` |
| `Trial_History_Excel/{WT,cHET}_Trial_History_Data.xlsx` | `saa_analysis/processing/trial_history_excel_writer.py` |
| `PostAR_Shuttling/*.xlsx` | `saa_analysis/processing/shuttling_spreadsheet_writer.py` |
| `Overlay_PETHs/{within,across}_construct/` (includes `.eps` — publication-format exports) | `saa_analysis/visualization/overlay_peth_plotter.py` |
| `Group_Plots/*/PETH/`, `Individual_Plots/*/PETH/` | `saa_analysis/visualization/peth_plotter.py` |
| `Group_Plots/*/Heatmaps/`, `Individual_Plots/*/Heatmaps/` | `saa_analysis/visualization/heatmap_plotter.py` |
| `Individual_Plots/*/GlobalMedian_PETH/` | `saa_analysis/processing/per_mouse_global_peth.py` |
| `Individual_Plots/*/Behavior_Panel/` | `saa_analysis/visualization/behavior_peth_plotter.py` |
| `Group_Plots/*/Behavior_Panel/` | `saa_analysis/visualization/group_behavior_panel.py` |
| `Individual_Plots/*/Zscore/` | `saa_analysis/core/saa_mouse.py` (`SAAMouse._generate_whole_session_plot`) |

## Active, not currently in the manuscript — kept for future use

Still called from `run_analysis.py` every run; logic untouched.

| Output | Module | run_analysis.py step |
|---|---|---|
| `Consolidated_Excel/CS_AUC_Per_Trial_{SAA,LTM}.xlsx` | `saa_analysis/io/future/cs_auc_writer.py` | called from `GroupAnalyzer.run_group_analysis()` |
| `Trial_History_PCA/` | `saa_analysis/processing/future/trial_history_pca.py` | STEP 5.6 |
| `Overlay_PETHs/Truncated_CS_PostCS/` | `saa_analysis/visualization/future/truncated_peth_plotter.py` | STEP 5.5a |

## Archived — not used, removed from the run flow

Not called from `run_analysis.py`; module preserved unmodified in `legacy/`.

| Would-be output | Module | Why archived |
|---|---|---|
| `SAA_{Failed,Successful}_Trials_{AUC,Ymax}.xlsx` | `legacy/excel_writer.py` | Superseded by `group_analyzer.py`'s output. **Exception:** this one's call site was *not* removed from `run_analysis.py` (see `legacy/README.md`) — still runs by default. |
| `Overlay_PETHs/Baseline_Ref/`, `Consolidated_Excel/CS_AUC_BaselineRef_*.xlsx` | `legacy/baseline_ref_peth_plotter.py`, `legacy/baseline_ref_auc_writer.py` | Tried, confirmed not used — call removed from `run_analysis.py`. |
| `Pav_Normalized/` | `legacy/pav_norm_peth_plotter.py`, `legacy/pav_norm_auc_writer.py` | Tried, confirmed not used — was never wired into `run_analysis.py`. |
| n/a (never called) | `legacy/preprocessing.py` | Dead duplicate of `core/base_mouse.py`'s preprocessing chain. |

## Other

| Output | Module |
|---|---|
| `saa_analysis_<timestamp>.log` | `run_analysis.py` (`setup_logging`) |
| `cache/all_results.pkl` | `run_analysis.py` (`--use-cache` / `--clear-cache`) |
