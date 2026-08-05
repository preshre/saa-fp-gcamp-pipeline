#!/usr/bin/env python3
"""
SAA Fiber Photometry Analysis Pipeline
Main entry point - Complete implementation with group analysis
UPDATED: Added group analysis step
UPDATED: Added post-AR shuttling analysis support
"""

import os
import sys
import argparse
import logging
from pathlib import Path
import yaml
from datetime import datetime

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

def setup_logging(output_dir, level='INFO'):
    """Setup logging configuration"""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_file = output_dir / f'saa_analysis_{timestamp}.log'
    
    # Configure logging to write to BOTH file and console
    logging.basicConfig(
        level=logging.DEBUG,
        format='%(asctime)s | %(levelname)-8s | %(name)-20s | %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
        handlers=[
            logging.FileHandler(log_file),  # Write to file
            logging.StreamHandler()  # Also print to console
        ]
    )
    
    logger = logging.getLogger(__name__)
    logger.info(f"Log file: {log_file}")
    return logger

def parse_args():
    parser = argparse.ArgumentParser(
        description='SAA Fiber Photometry Analysis Pipeline',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument('--input', '-i', help='Path to experiment folder')
    parser.add_argument('--output', '-o', help='Path to output directory')
    parser.add_argument('--config', '-c', default='config.yaml', help='Config file')
    parser.add_argument('--log-level', default='INFO', choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'])
    parser.add_argument('--skip-group', action='store_true', help='Skip group analysis')
    parser.add_argument(
        '--use-cache', action='store_true',
        help='Load cached all_results from previous run (skips 2hr individual processing)'
    )
    parser.add_argument(
        '--clear-cache', action='store_true',
        help='Delete existing cache and rerun individual processing from scratch'
    )
    
    # NEW: Add behavioral data argument for post-AR shuttling analysis
    parser.add_argument(
        '--behavior-data',
        type=str,
        default=None,
        help='Path to behavioral data folder (GraphicState CSV files) for post-AR shuttling analysis'
    )

    # NEW: freeze / behavior panel
    parser.add_argument(
        '--freeze-data',
        type=str,
        default=None,
        help='Path to freeze data folder (PL_SIStag.TSC.GCaMP SAA_ff Behavior) '
             'for 3-panel freeze + neural + shuttling figure'
    )

    return parser.parse_args()

def main():
    args = parse_args()
    
    # Get paths (prompt if not provided)
    input_path = args.input or input("Enter experiment folder path: ").strip().strip('"')
    output_path = args.output or input("Enter output folder path: ").strip().strip('"')
    
    # Setup logging
    logger = setup_logging(output_path, args.log_level)
    logger.info("="*80)
    logger.info("SAA FIBER PHOTOMETRY ANALYSIS PIPELINE")
    logger.info("="*80)
    logger.info(f"Input: {input_path}")
    logger.info(f"Output: {output_path}")
    
    # NEW: Log behavioral data path if provided
    if args.behavior_data:
        logger.info(f"Behavioral data: {args.behavior_data}")
        logger.info("Post-AR shuttling analysis: ENABLED")
    else:
        logger.info("Post-AR shuttling analysis: DISABLED (no --behavior-data provided)")

    if args.freeze_data:
        logger.info(f"Freeze data: {args.freeze_data}")
        logger.info("Behavior + Neural 3-panel figure: ENABLED")
    else:
        logger.info("Behavior + Neural 3-panel figure: DISABLED (no --freeze-data provided)")
    
    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    logger.info(f"Config loaded from: {args.config}")
    
    # Import analysis modules
    try:
        from saa_analysis.ingest.cohort_parser import CohortParser
        from saa_analysis.ingest.folder_scanner import FolderScanner
        from saa_analysis.core.saa_mouse import SAAMouse
        # ExcelWriter's own output (SAA_*_Trials_AUC/Ymax.xlsx) is superseded by
        # GroupAnalyzer's CS_AUC_Ymax_*.xlsx and has been manually archived by
        # hand after past runs — the module now lives in legacy/. The call
        # below is kept exactly as before so this run's file output doesn't
        # change; if you no longer want these written each run, remove the
        # "Generate main consolidated Excel files" block in STEP 5 below.
        from legacy.excel_writer import ExcelWriter
        from saa_analysis.io.ymin_excel_writer import YminExcelWriter
        from saa_analysis.processing.group_analyzer import GroupAnalyzer
    except ImportError as e:
        logger.error(f"Import error: {e}")
        logger.error("Make sure all required modules are in saa_analysis/")
        return 1
    
    try:
        # ================================================================
        # STEP 1: Parse cohort file
        # ================================================================
        logger.info("\n" + "="*80)
        logger.info("STEP 1: PARSING COHORT METADATA")
        logger.info("="*80)
        
        cohort_parser = CohortParser(input_path)
        cohort_data = cohort_parser.parse()
        
        # Get mouse sets
        all_mice = cohort_parser.get_all_mice(cohort_data)
        group_mice = cohort_parser.get_group_mice(cohort_data)
        excluded_mice = cohort_parser.get_excluded_mice(cohort_data)
        
        logger.info(f"Found {len(cohort_data)} cohorts:")
        for cohort_id, cohort_info in cohort_data.items():
            logger.info(f"  {cohort_id}: {len(cohort_info['animals'])} mice")
        
        logger.info(f"Total mice: {len(all_mice)}")
        logger.info(f"  For individual analysis: {len(all_mice)}")
        logger.info(f"  For group analysis: {len(group_mice)}")
        if excluded_mice:
            logger.info(f"  Excluded from groups: {len(excluded_mice)} - {sorted(excluded_mice)}")
        
        # ================================================================
        # STEP 2: Scan for TDT tanks
        # ================================================================
        logger.info("\n" + "="*80)
        logger.info("STEP 2: SCANNING FOR TDT TANKS")
        logger.info("="*80)
        
        scanner = FolderScanner(input_path, cohort_data)
        tanks = scanner.scan()
        logger.info(f"Found {len(tanks)} TDT tanks to process")
        
        # ================================================================
        # STEP 3: Individual mouse analysis
        # ================================================================
        logger.info("\n" + "="*80)
        logger.info("STEP 3: INDIVIDUAL MOUSE ANALYSIS")
        logger.info("="*80)

        # ── Cache setup ───────────────────────────────────────────────────────
        import pickle
        from pathlib import Path as _Path
        cache_dir  = _Path(output_path) / 'cache'
        cache_file = cache_dir / 'all_results.pkl'
        cache_dir.mkdir(parents=True, exist_ok=True)

        if args.clear_cache and cache_file.exists():
            cache_file.unlink()
            logger.info("  Cache cleared.")

        all_results          = {}
        global_shuttling_data = {}
        # Bound here (not just inside the "rerun" branch below) so the final
        # summary can always reference them — previously a successful
        # --use-cache run skipped the branch that defines these, hit a
        # NameError in the summary, and exited 1 reporting "Fatal error"
        # despite having completed successfully.
        success_count = 0
        error_count   = 0

        if args.use_cache and cache_file.exists():
            logger.info(f"  Loading cached results from: {cache_file}")
            try:
                with open(cache_file, 'rb') as f:
                    cached = pickle.load(f)
                all_results           = cached.get('all_results', {})
                global_shuttling_data = cached.get('global_shuttling_data', {})
                # Reflect the cached load in the summary counters (these mice
                # were "succeeded" in the run that produced the cache).
                success_count = sum(len(v) for v in all_results.values())
                error_count   = 0
                logger.info(
                    f"  ✓ Cache loaded: {len(all_results)} mice, "
                    f"{sum(len(v) for v in all_results.values())} sessions"
                )
            except Exception as e:
                logger.warning(f"  Cache load failed ({e}), rerunning individual analysis")
                all_results = {}
        # ─────────────────────────────────────────────────────────────────────

        if not (args.use_cache and all_results):
            success_count  = 0
            error_count    = 0
            mice_instances = {}

            for i, tank_info in enumerate(tanks, 1):
                mouse_id = tank_info['mouse_id']
                session  = tank_info['session']

                logger.info(f"\n[{i}/{len(tanks)}] Processing {mouse_id} - {session}")

                try:
                    mouse = SAAMouse(
                        tdt_path=str(tank_info['tdt_path']),
                        mouse_metadata=tank_info['metadata'],
                        session_type=session,
                        config=config,
                        output_dir=output_path
                    )

                    # Enable shuttling analysis if behavioral data path provided
                    if args.behavior_data:
                        try:
                            mouse.enable_shuttling_analysis(args.behavior_data)
                        except Exception as e:
                            logger.warning(f"  Could not enable shuttling analysis: {e}")

                    # Enable freeze / behavior panel if freeze data path provided
                    if args.freeze_data:
                        try:
                            mouse.enable_freeze_analysis(args.freeze_data)
                        except Exception as e:
                            logger.warning(f"  Could not enable freeze analysis: {e}")

                    results = mouse.run_analysis()

                    # Store results
                    if mouse_id not in all_results:
                        all_results[mouse_id] = {}
                    all_results[mouse_id][session] = results

                    # Extract and store shuttling data globally
                    if args.behavior_data and hasattr(mouse, 'shuttling_data') and mouse.shuttling_data:
                        if mouse_id not in global_shuttling_data:
                            global_shuttling_data[mouse_id] = {}
                        global_shuttling_data[mouse_id][session] = mouse.shuttling_data
                        logger.debug(f"  Stored shuttling data for {mouse_id} - {session}")

                    # Store mouse instance
                    mice_instances[mouse_id] = mouse

                    success_count += 1
                    logger.info(f"  ✓ Completed {mouse_id} - {session}")

                except Exception as e:
                    error_count += 1
                    logger.error(f"  ✗ Error processing {mouse_id} - {session}: {e}", exc_info=True)
                    continue

            # ── end of for loop ───────────────────────────────────────────────
            logger.info(f"\nIndividual analysis complete: {success_count} succeeded, {error_count} failed")

            # Save cache
            try:
                with open(cache_file, 'wb') as f:
                    pickle.dump({
                        'all_results':           all_results,
                        'global_shuttling_data': global_shuttling_data,
                    }, f, protocol=pickle.HIGHEST_PROTOCOL)
                logger.info(f"  ✓ Results cached to: {cache_file}")
                logger.info(f"    (Next run: add --use-cache to skip individual processing)")
            except Exception as e:
                logger.warning(f"  Cache save failed: {e}")

        # ── end of if not use_cache ───────────────────────────────────────────
        logger.info(f"\nIndividual analysis: {len(all_results)} mice / "
                    f"{sum(len(v) for v in all_results.values())} sessions loaded")
        
        # Write post-AR shuttling Excel files (one per mouse, all sessions)
        if args.behavior_data and global_shuttling_data:
            logger.info("\nGenerating post-AR shuttling Excel files...")
            
            # Import shuttling writer
            from saa_analysis.processing.shuttling_spreadsheet_writer import ShuttlingSpreadsheetWriter
            shuttle_writer = ShuttlingSpreadsheetWriter(output_path)
            
            shuttling_files_created = 0
            for mouse_id, sessions_data in global_shuttling_data.items():
                try:
                    excel_path = shuttle_writer.create_mouse_file(mouse_id, sessions_data)
                    if excel_path:
                        shuttling_files_created += 1
                        logger.debug(f"  Created: {excel_path}")
                except Exception as e:
                    logger.error(f"  Error writing shuttling Excel for {mouse_id}: {e}")
            
            logger.info(f"  ✓ Created {shuttling_files_created} shuttling Excel files")
        
        # ================================================================
        # STEP 3.5: Timeline validation (Neural TDT vs Freeze Excel)
        # ================================================================
        if args.freeze_data:
            logger.info("\n" + "="*80)
            logger.info("STEP 3.5: TIMELINE VALIDATION")
            logger.info("="*80)
            try:
                from saa_analysis.processing.timeline_validator import TimelineValidator
                validator = TimelineValidator(
                    freeze_data_root=args.freeze_data,
                    output_dir=output_path
                )
                validator.run(all_results, cohort_data)
            except Exception as e:
                logger.error(f"Timeline validation error: {e}", exc_info=True)
                logger.warning("Continuing to group analysis...")
        else:
            logger.info("\nSkipping timeline validation (no --freeze-data provided)")

        # ================================================================
        # STEP 4: Group analysis
        # ================================================================
        group_analyzer = None  # initialised here so Step 5.5 can safely reference it
        if not args.skip_group and len(all_results) > 0:
            logger.info("\n" + "="*80)
            logger.info("STEP 4: GROUP ANALYSIS")
            logger.info("="*80)
            
            try:
                group_analyzer = GroupAnalyzer(
                    all_results=all_results,
                    cohort_data=cohort_data,
                    cohort_parser=cohort_parser,
                    config=config,
                    output_dir=output_path,
                    freeze_data_root=args.freeze_data,
                )
                
                # Get group summary
                group_summary = group_analyzer.get_group_summary()
                logger.info("Groups to analyze:")
                for group_name, info in group_summary.items():
                    logger.info(f"  {group_name}: {info['n_mice']} mice, {len(info['sessions'])} sessions")
                
                # Run group analysis
                group_plots = group_analyzer.run_group_analysis()
                
                logger.info(f"✓ Group analysis complete: {len(group_plots)} group × session combinations")
                
            except Exception as e:
                logger.error(f"Error during group analysis: {e}", exc_info=True)
                logger.warning("Continuing to Excel generation...")
        else:
            if args.skip_group:
                logger.info("\nSkipping group analysis (--skip-group flag)")
            else:
                logger.warning("\nNo results to analyze, skipping group analysis")
        
        # ================================================================
        # STEP 5: Generate consolidated Excel files
        # ================================================================
        logger.info("\n" + "="*80)
        logger.info("STEP 5: GENERATING CONSOLIDATED EXCEL FILES")
        logger.info("="*80)
        
        # Generate main consolidated Excel files (AUC, Ymax)
        excel_writer = ExcelWriter(all_results, cohort_data, config)
        excel_writer.write_all(output_path)
        
        # Generate Y-min consolidated Excel file
        logger.info("Creating Y-min (Post-AR) consolidated spreadsheet...")
        try:
            ymin_writer = YminExcelWriter(all_results, cohort_data, config)
            ymin_writer.write(output_path)
        except Exception as e:
            logger.error(f"Error creating Y-min Excel: {e}", exc_info=True)

        # Generate matched-epoch AUC Excel files
        # (Pre-CS / CS / Post-CS all matched to per-group median CS duration)
        # Uses stored_tw_within so group medians match exactly what the PETHs use
        logger.info("Creating matched-epoch AUC spreadsheets...")
        try:
            from saa_analysis.io.cs_auc_matched_epochs_writer import (
                CSAUCMatchedEpochsWriter
            )
            tw_within = getattr(group_analyzer, 'stored_tw_within', {}) \
                        if group_analyzer is not None else {}
            matched_writer = CSAUCMatchedEpochsWriter()
            matched_writer.write(all_results, cohort_data, output_path,
                                 stored_tw_within=tw_within)
        except Exception as e:
            logger.error(f"Error creating matched-epoch AUC Excel: {e}", exc_info=True)
        
        # ================================================================
        # STEP 5.5: Freeze-Neural Correlation Table (Task 5)
        # ================================================================
        if args.freeze_data and not args.skip_group and len(all_results) > 0:
            logger.info("\n" + "="*80)
            logger.info("STEP 5.5: FREEZE-NEURAL CORRELATION TABLE")
            logger.info("="*80)
            try:
                from saa_analysis.processing.freeze_neural_table_writer import (
                    FreezeNeuralTableWriter
                )
                fn_writer = FreezeNeuralTableWriter(
                    freeze_data_root=args.freeze_data,
                    output_dir=output_path
                )
                # global medians stored on group_analyzer after run_group_analysis
                fn_writer.write(
                    all_results=all_results,
                    cohort_data=cohort_data,
                    global_median_saa=getattr(group_analyzer, 'global_median_saa', None),
                    global_median_ltm=getattr(group_analyzer, 'global_median_ltm', None),
                )
                logger.info("  ✓ Freeze-neural correlation table complete")
            except Exception as e:
                logger.error(f"Freeze-neural table error: {e}", exc_info=True)
                logger.warning("Continuing to final summary...")
        else:
            if not args.freeze_data:
                logger.info("\nSkipping freeze-neural table (no --freeze-data provided)")

        # ================================================================
        # STEP 5.4b: CS AUC WITH 5s POST-CS WINDOW
        # ================================================================
        if not args.skip_group and group_analyzer is not None:
            logger.info("\n" + "="*80)
            logger.info("STEP 5.4b: CS AUC — 5s POST-CS WINDOW")
            logger.info("="*80)
            try:
                from saa_analysis.io.cs_auc_writer_5s import CSAUCWriter5s
                auc5_writer = CSAUCWriter5s()
                auc5_writer.write(
                    all_results=all_results,
                    cohort_data=cohort_data,
                    global_median_saa=getattr(group_analyzer, 'global_median_saa', None),
                    global_median_ltm=getattr(group_analyzer, 'global_median_ltm', None),
                    output_dir=output_path,
                )
                logger.info("  ✓ 5s post-CS AUC Excel complete")
            except Exception as e:
                logger.error(f"5s AUC Excel error: {e}", exc_info=True)

        # ================================================================
        # STEP 5.5a: TRUNCATED CS+PostCS PETH PLOTS (Task 1)
        # ================================================================
        if not args.skip_group and group_analyzer is not None:
            logger.info("\n" + "="*80)
            logger.info("STEP 5.5a: TRUNCATED CS+PostCS PETH PLOTS")
            logger.info("="*80)
            try:
                from saa_analysis.visualization.future.truncated_peth_plotter import (
                    TruncatedPETHPlotter
                )
                trunc_plotter = TruncatedPETHPlotter(output_dir=output_path)
                trunc_plotter.generate_all(
                    getattr(group_analyzer, 'stored_group_data', {}),
                    stored_tw_within=getattr(group_analyzer, 'stored_tw_within', {}),
                    stored_tw_across=getattr(group_analyzer, 'stored_tw_across', {}),
                )
                logger.info("  ✓ Truncated PETH plots complete")
            except Exception as e:
                logger.error(f"Truncated PETH error: {e}", exc_info=True)

        # ================================================================
        # STEP 5.5b: BASELINE REF (-1s) PETH PLOTS + AUC EXCEL — REMOVED
        # ================================================================
        # This step called BaselineRefPETHPlotter / BaselineRefAUCWriter.
        # Confirmed abandoned (tried during development, not used in the
        # manuscript) — the call was removed from the run so a default run
        # no longer attempts to generate these. The modules themselves are
        # preserved, unmodified, at legacy/baseline_ref_peth_plotter.py and
        # legacy/baseline_ref_auc_writer.py if ever needed again.

        # ================================================================
        # ================================================================
        if not args.skip_group and len(all_results) > 0:
            logger.info("\n" + "="*80)
            logger.info("STEP 5.6: TRIAL HISTORY PCA")
            logger.info("="*80)
            try:
                from saa_analysis.processing.future.trial_history_pca import TrialHistoryPCA
                pca_analyzer = TrialHistoryPCA(output_dir=output_path)
                pca_analyzer.run(all_results, cohort_data)
                logger.info("  ✓ Trial History PCA complete")
            except Exception as e:
                logger.error(f"Trial History PCA error: {e}", exc_info=True)

        # ================================================================
        # STEP 5.7: TRIAL HISTORY EXCEL (for GraphPad Prism)
        # ================================================================
        if not args.skip_group and len(all_results) > 0:
            logger.info("\n" + "="*80)
            logger.info("STEP 5.7: TRIAL HISTORY EXCEL")
            logger.info("="*80)
            try:
                from saa_analysis.processing.trial_history_excel_writer import (
                    TrialHistoryExcelWriter
                )
                th_writer = TrialHistoryExcelWriter()
                th_writer.write(all_results, cohort_data, output_path)
                logger.info("  ✓ Trial History Excel complete")
            except Exception as e:
                logger.error(f"Trial History Excel error: {e}", exc_info=True)

        # ================================================================
        # STEP 5.8: PAVLOVIAN TRIALS METRICS EXCEL
        # ================================================================
        if len(all_results) > 0:
            logger.info("\n" + "="*80)
            logger.info("STEP 5.8: PAVLOVIAN TRIALS METRICS EXCEL")
            logger.info("="*80)
            try:
                from saa_analysis.processing.pavlovian_metrics_writer import (
                    PavlovianMetricsWriter
                )
                pav_writer = PavlovianMetricsWriter()
                pav_writer.write(all_results, cohort_data, output_path)
                logger.info("  ✓ Pavlovian metrics Excel complete")
            except Exception as e:
                logger.error(f"Pavlovian metrics Excel error: {e}", exc_info=True)

        # ================================================================
        # FINAL SUMMARY
        # ================================================================
        logger.info("\n" + "="*80)
        logger.info("ANALYSIS COMPLETE!")
        logger.info("="*80)
        logger.info(f"Results saved to: {output_path}")
        logger.info(f"")
        logger.info(f"Summary:")
        logger.info(f"  Individual analysis: {success_count}/{len(tanks)} succeeded")
        logger.info(f"  Individual plots: Individual_Plots/")
        if not args.skip_group and len(all_results) > 0:
            logger.info(f"  Group plots: Group_Plots/")
        logger.info(f"  Excel files: Consolidated_Excel/")
        logger.info(f"  Median CS Excel: Consolidated_Excel/Median_CS_Duration_Per_Mouse.xlsx")
        logger.info(f"  CS AUC Excel: Consolidated_Excel/CS_AUC_Per_Trial_SAA.xlsx / LTM.xlsx")
        logger.info(f"  CS AUC (5s post): Consolidated_Excel/consolidated_AUC_saa_postCS_5s.xlsx / ltm_postCS_5s.xlsx")
        logger.info(f"  Cache: {cache_file} (reuse with --use-cache)")
        logger.info(f"  Matched-epoch AUC: Consolidated_Excel/CS_AUC_Matched_Epochs_SAA.xlsx / LTM.xlsx")
        logger.info(f"  Truncated PETHs: Overlay_PETHs/Truncated_CS_PostCS/")
        logger.info(f"  Trial History PCA: Trial_History_PCA/")
        logger.info(f"  Trial History Excel: Trial_History_Excel/WT_Trial_History_Data.xlsx / cHET_Trial_History_Data.xlsx")
        logger.info(f"  Pavlovian Metrics: Consolidated_Excel/Pavlovian_Trials_Metrics.xlsx")
        logger.info(f"  Per-mouse PETHs: Individual_Plots/{{mouse_id}}/GlobalMedian_PETH/")
        if args.freeze_data:
            logger.info(f"  Freeze-Neural table: Consolidated_Excel/Freeze_Neural_Correlation/")
        if args.behavior_data:
            logger.info(f"  Shuttling data: PostAR_Shuttling/")
        logger.info(f"  Log file: saa_analysis_{datetime.now().strftime('%Y%m%d')}*.log")
        logger.info("="*80)
        
        return 0
        
    except Exception as e:
        logger.error(f"Fatal error: {e}", exc_info=True)
        return 1

if __name__ == '__main__':
    sys.exit(main())