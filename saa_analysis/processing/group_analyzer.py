"""
Group Analyzer for SAA experiments
Generates grouped PETH and heatmap plots across multiple mice
Filters out excluded mice using cohort metadata

UPDATES:
- Added PAVLOVIAN session to group analysis
- Created separate PETH/ and Heatmaps/ subfolders for group plots
"""

import numpy as np
import logging
from pathlib import Path
from collections import defaultdict

from ..visualization.peth_plotter import PETHPlotter
from ..visualization.heatmap_plotter import HeatmapPlotter
from ..visualization.overlay_peth_plotter import OverlayPETHPlotter


class GroupAnalyzer:
    """
    Analyze and plot data grouped across multiple mice.
    Handles quality control by excluding flagged mice from group analysis.
    """
    
    def __init__(self, all_results, cohort_data, cohort_parser, config, output_dir,
                 freeze_data_root=None):
        """
        Initialize group analyzer.
        
        Args:
            all_results: Dict of {mouse_id: {session: results}}
            cohort_data: Cohort metadata from parser
            cohort_parser: CohortParser instance (for filtering)
            config: Configuration dict
            output_dir: Output directory path
        """
        self.all_results = all_results
        self.cohort_data = cohort_data
        self.cohort_parser = cohort_parser
        self.config = config
        self.output_dir       = Path(output_dir)
        self.freeze_data_root = Path(freeze_data_root) if freeze_data_root else None
        self.logger = logging.getLogger(self.__class__.__name__)
        
        # Get mice for group analysis (excludes poor quality)
        self.group_mice = cohort_parser.get_group_mice(cohort_data)
        self.excluded_mice = cohort_parser.get_excluded_mice(cohort_data)
        
        self.logger.info(
            f"Group analysis: {len(self.group_mice)} mice "
            f"({len(self.excluded_mice)} excluded)"
        )
    
    def run_group_analysis(self):
        """
        Run complete group analysis pipeline.
        
        Generates:
        - Group PETH plots (by group, session, trial type)
        - Group heatmaps (by group, session, trial type)
        
        Returns:
            dict: Summary of generated plots
        """
        self.logger.info("Starting group analysis...")
        
        # Group mice by their experimental group
        groups = self._organize_by_group()
        
        # Generate plots for each group
        plot_summary = {}
        
        # NEW: Accumulate group data for overlay plots
        # Structure: {group_name: {session: {trial_type: {'snippets_list': [...], 'time': array}}}}
        stored_group_data = {}
        
        for group_name, group_mice_ids in groups.items():
            self.logger.info(f"  Processing group: {group_name} (n={len(group_mice_ids)} mice)")
            
            # UPDATED: Include PAVLOVIAN session in group analysis
            sessions = ['SAA1', 'SAA2', 'SAA3', 'LTM1', 'LTM2', 'LTM28D', 'PAVLOVIAN']
            
            for session in sessions:
                self.logger.info(f"    Session: {session}")
                
                # Collect snippets from all mice in this group
                group_data = self._collect_group_data(group_mice_ids, session)
                
                if not group_data:
                    self.logger.debug(f"      No data for {session}, skipping")
                    continue
                
                # NEW: Store for overlay plots
                if group_name not in stored_group_data:
                    stored_group_data[group_name] = {}
                stored_group_data[group_name][session] = {}
                for trial_type, td in group_data.items():
                    if trial_type == 'successful_full':
                        # Store raw full snippets separately for re-warping
                        stored_group_data[group_name][session]['successful_full'] = {
                            'snippets_list':      td['snippets_list'],
                            'cs_durations_list':  td['cs_durations_list'],
                            'per_mouse_medians':  td['per_mouse_medians'],
                            'time':               td['time'],
                            'fs':                 td['fs'],
                        }
                        continue
                    entry = {
                        'snippets_list': td['snippets_list'],
                        'time': td['time']
                    }
                    # For time-warped, also store the group median CS duration
                    if trial_type == 'successful_tw' and td.get('median_cs_list'):
                        entry['median_cs_duration'] = float(
                            np.median(td['median_cs_list'])  # median, not mean
                        )
                    stored_group_data[group_name][session][trial_type] = entry
                
                # Log what trial types we found
                trial_types = list(group_data.keys())
                self.logger.debug(f"      Trial types with data: {', '.join(trial_types)}")
                
                # Generate plots for each trial type
                session_plots = self._generate_group_plots(
                    group_name, session, group_data
                )
                
                # Track plots
                key = f"{group_name}_{session}"
                plot_summary[key] = session_plots
        
        # ── Build group-level time-warped data with correct global medians ────
        wt_name   = 'PL_SIStag.GCaMP8m'
        chet_name = 'PL_SIStag.Tsc2cHET.GCaMP8m'

        stored_tw_within = {}
        stored_tw_across = {}

        try:
            self.logger.info("  Computing global medians and re-warping TW snippets...")
            stored_tw_within = self._build_tw_within_data(
                stored_group_data, groups
            )
            self.stored_tw_within  = stored_tw_within   # expose for external writers
            stored_tw_across = self._build_tw_across_data(
                stored_group_data, wt_name, chet_name
            )
            self.stored_tw_across  = stored_tw_across   # expose for external writers
            self.stored_group_data = stored_group_data  # expose for external writers
            self.logger.info("  ✓ Global median re-warping complete")
        except Exception as e:
            import traceback
            self.logger.error(f"  ✗ TW re-warp failed: {e}")
            self.logger.error(traceback.format_exc())

        # ── Write median CS duration Excel ───────────────────────────────────
        try:
            self._write_median_cs_excel(stored_group_data, wt_name, chet_name)
        except Exception as e:
            import traceback
            self.logger.error(f"  ✗ Median CS Excel failed: {e}")
            self.logger.error(traceback.format_exc())

        # ── Generate overlay PETH plots (all 14 plot sets) ───────────────────
        try:
            self.logger.info("  Generating overlay PETH plots...")
            overlay_plotter = OverlayPETHPlotter(output_dir=self.output_dir)
            overlay_plotter.generate_all(
                stored_group_data,
                stored_tw_within=stored_tw_within,
                stored_tw_across=stored_tw_across,
            )
            self.logger.info("  ✓ Overlay PETHs complete")
        except Exception as e:
            import traceback
            self.logger.error(f"  ✗ Overlay PETH generation failed: {e}")
            self.logger.error(traceback.format_exc())
        
        # ── Group overall plots (7 per group: SAA Overall, SAA1/2/3, LTM Overall, LTM1/2) ──
        try:
            self.logger.info("  Generating group overall PETH + heatmap plots...")
            self._generate_group_overall_plots(
                groups, stored_group_data, stored_tw_within
            )
            self.logger.info("  ✓ Group overall plots complete")
        except Exception as e:
            import traceback
            self.logger.error(f"  ✗ Group overall plots failed: {e}")
            self.logger.error(traceback.format_exc())

        # ── Group Behavior Panels ────────────────────────────────────────────
        try:
            self.logger.info("  Generating group behavior panels...")
            from ..visualization.group_behavior_panel import GroupBehaviorPanel
            gbp = GroupBehaviorPanel(
                self.output_dir,
                freeze_data_root=self.freeze_data_root
            )
            gbp.generate_all(
                all_results=self.all_results,
                cohort_data=self.cohort_data,
                stored_group_data=stored_group_data,
                stored_tw_within=stored_tw_within,
            )
            self.logger.info("  ✓ Group behavior panels complete")
        except Exception as e:
            import traceback
            self.logger.error(f"  ✗ Group behavior panels failed: {e}")
            self.logger.error(traceback.format_exc())

        # ── Universal global medians (ALL mice including excluded) ──────────
        self.logger.info("  Computing universal global medians (all mice)...")
        self.global_median_saa, self.global_median_ltm =             self._compute_universal_global_medians()

        # ── Per-mouse global median PETHs (Task 3 plots) ─────────────────────
        try:
            self.logger.info("  Generating per-mouse global median PETHs...")
            from .per_mouse_global_peth import PerMouseGlobalPETH
            per_mouse_plotter = PerMouseGlobalPETH(self.output_dir)
            per_mouse_plotter.generate_all(
                all_results=self.all_results,
                cohort_data=self.cohort_data,
                global_median_saa=self.global_median_saa,
                global_median_ltm=self.global_median_ltm,
            )
            self.logger.info("  ✓ Per-mouse global median PETHs complete")
        except Exception as e:
            import traceback
            self.logger.error(f"  ✗ Per-mouse global median PETHs failed: {e}")
            self.logger.error(traceback.format_exc())

        # ── CS AUC per trial spreadsheet (Tasks 3+4) ─────────────────────────
        try:
            self.logger.info("  Generating CS AUC per-trial spreadsheet...")
            from ..io.future.cs_auc_writer import CSAUCWriter
            auc_writer = CSAUCWriter()
            auc_writer.write(
                all_results=self.all_results,
                cohort_data=self.cohort_data,
                global_median_saa=self.global_median_saa,
                global_median_ltm=self.global_median_ltm,
                output_dir=self.output_dir,
            )
            self.logger.info("  ✓ CS AUC spreadsheet complete")
        except Exception as e:
            import traceback
            self.logger.error(f"  ✗ CS AUC spreadsheet failed: {e}")
            self.logger.error(traceback.format_exc())

        self.logger.info(f"✓ Group analysis complete")
        return plot_summary
    
    def _organize_by_group(self):
        """
        Organize mice by experimental group.
        Only includes mice in self.group_mice (excludes flagged mice).
        
        Returns:
            dict: {group_name: [list of mouse_ids]}
        """
        groups = defaultdict(list)
        
        for cohort_info in self.cohort_data.values():
            for animal in cohort_info['animals']:
                mouse_id = animal['animal']
                group = animal['group']
                
                # Skip excluded mice
                if mouse_id not in self.group_mice:
                    self.logger.debug(f"Skipping excluded mouse: {mouse_id}")
                    continue
                
                # Skip if no results for this mouse
                if mouse_id not in self.all_results:
                    continue
                
                groups[group].append(mouse_id)
        
        return dict(groups)
    
    def _determine_trial_history(self, trial_indices, trial_classifications):
        """
        Determine trial history for group heatmap markers.
        
        Args:
            trial_indices: List of trial indices (0-based)
            trial_classifications: List of all trial outcomes
            
        Returns:
            list: History for each trial ('post_failure', 'post_success', 'first_trial')
        """
        history = []
        
        for idx in trial_indices:
            if idx == 0:
                # First trial
                history.append('first_trial')
            else:
                # Check previous trial
                # trial_classifications is a list of dicts {'type': 'failed'/'successful', ...}
                prev_classification = trial_classifications[idx - 1]
                if isinstance(prev_classification, dict):
                    prev_type = prev_classification.get('type', '')
                else:
                    prev_type = str(prev_classification)
                if prev_type == 'failed':
                    history.append('post_failure')
                else:
                    history.append('post_success')
        
        return history
    
    def _collect_group_data(self, mouse_ids, session):
        """
        Collect snippets from all mice for a given session.
        UPDATED: Now includes trial history and trial indices for group heatmap markers.
        
        Args:
            mouse_ids: List of mouse IDs in this group
            session: Session name (e.g., 'SAA1', 'PAVLOVIAN')
            
        Returns:
            dict: {
                'failed': {
                    'snippets_list': [array1, array2, ...],  # One array per mouse
                    'time': time_vector,
                    'trial_info': [  # NEW: Trial metadata for markers
                        {
                            'mouse_id': 'C410',
                            'trial_indices': [0, 3, 5],  # Trial numbers for this mouse
                            'trial_history': ['first', 'post_success', 'post_failure']
                        },
                        ...
                    ]
                },
                'successful_cs': {...},
                'successful_ar': {...}
            }
        """
        group_data = {
            'failed':         {'snippets_list': [], 'time': None, 'trial_info': []},
            'successful_cs':  {'snippets_list': [], 'time': None, 'trial_info': []},
            'successful_ar':  {'snippets_list': [], 'time': None, 'trial_info': []},
            'successful_tw':  {'snippets_list': [], 'time': None,
                               'median_cs_list': [], 'trial_info': []},
            # Raw CS-anchored full snippets for group-level re-warping
            'successful_full': {'snippets_list': [],    # 2-D array per mouse
                                'cs_durations_list': [], # 1-D cs_durations per mouse
                                'per_mouse_medians': [], # per-mouse median CS duration
                                'time': None,
                                'fs':   None},
        }
        
        for mouse_id in mouse_ids:
            # Check if this mouse has data for this session
            if mouse_id not in self.all_results:
                continue
            
            if session not in self.all_results[mouse_id]:
                continue
            
            session_results = self.all_results[mouse_id][session]
            
            # Check if snippets exist
            if 'snippets' not in session_results:
                continue
            
            snippets = session_results['snippets']
            
            # Get trial classifications for history tracking
            trial_classifications = session_results.get('trial_classifications', [])
            
            # Collect failed trials
            if snippets.get('failed') is not None:
                failed_data = snippets['failed']
                if len(failed_data['snippets']) > 0:
                    group_data['failed']['snippets_list'].append(failed_data['snippets'])
                    if group_data['failed']['time'] is None:
                        group_data['failed']['time'] = failed_data['time']
                    
                    # NEW: Collect trial history
                    trial_indices = failed_data.get('trial_indices', [])
                    trial_history = self._determine_trial_history(trial_indices, trial_classifications)
                    
                    group_data['failed']['trial_info'].append({
                        'mouse_id': mouse_id,
                        'trial_indices': trial_indices,
                        'trial_history': trial_history
                    })
            
            # Collect successful CS-anchored trials
            if snippets.get('successful_cs') is not None:
                cs_data = snippets['successful_cs']
                if len(cs_data['snippets']) > 0:
                    group_data['successful_cs']['snippets_list'].append(cs_data['snippets'])
                    if group_data['successful_cs']['time'] is None:
                        group_data['successful_cs']['time'] = cs_data['time']
                    
                    # NEW: Collect trial history
                    trial_indices = cs_data.get('trial_indices', [])
                    trial_history = self._determine_trial_history(trial_indices, trial_classifications)
                    
                    group_data['successful_cs']['trial_info'].append({
                        'mouse_id': mouse_id,
                        'trial_indices': trial_indices,
                        'trial_history': trial_history
                    })
            
            # Collect successful AR-anchored trials
            if snippets.get('successful_ar') is not None:
                ar_data = snippets['successful_ar']
                if len(ar_data['snippets']) > 0:
                    group_data['successful_ar']['snippets_list'].append(ar_data['snippets'])
                    if group_data['successful_ar']['time'] is None:
                        group_data['successful_ar']['time'] = ar_data['time']
                    
                    # NEW: Collect trial history
                    trial_indices = ar_data.get('trial_indices', [])
                    trial_history = self._determine_trial_history(trial_indices, trial_classifications)
                    
                    group_data['successful_ar']['trial_info'].append({
                        'mouse_id': mouse_id,
                        'trial_indices': trial_indices,
                        'trial_history': trial_history
                    })
        
            # Collect successful TIME-WARPED trials (new)
            if snippets.get('successful_tw') is not None:
                tw_data = snippets['successful_tw']
                if len(tw_data['snippets']) > 0:
                    group_data['successful_tw']['snippets_list'].append(tw_data['snippets'])
                    # Use the first mouse's time vector (all should be same length
                    # because time-warping is per-mouse-per-session)
                    if group_data['successful_tw']['time'] is None:
                        group_data['successful_tw']['time'] = tw_data['time']
                    group_data['successful_tw']['median_cs_list'].append(
                        tw_data.get('median_cs_duration', 0.0)
                    )
                    trial_indices  = tw_data.get('trial_indices', [])
                    trial_history  = self._determine_trial_history(trial_indices, trial_classifications)
                    group_data['successful_tw']['trial_info'].append({
                        'mouse_id'     : mouse_id,
                        'trial_indices': trial_indices,
                        'trial_history': trial_history
                    })

            # ── Collect successful_full for group-level re-warping ────────────
            if snippets.get('successful_full') is not None:
                sf_data = snippets['successful_full']
                if len(sf_data['snippets']) > 0:
                    group_data['successful_full']['snippets_list'].append(
                        sf_data['snippets']
                    )
                    group_data['successful_full']['cs_durations_list'].append(
                        sf_data['cs_durations']
                    )
                    # Per-mouse median from successful_tw (already computed)
                    tw_data_for_median = snippets.get('successful_tw')
                    if tw_data_for_median is not None:
                        per_mouse_med = tw_data_for_median.get(
                            'median_cs_duration', None
                        )
                        if per_mouse_med is not None:
                            group_data['successful_full']['per_mouse_medians'].append(
                                float(per_mouse_med)
                            )
                    if group_data['successful_full']['time'] is None:
                        group_data['successful_full']['time'] = sf_data['time']
                    if group_data['successful_full']['fs'] is None:
                        group_data['successful_full']['fs'] = session_results.get(
                            'sampling_rate', 1017.25
                        )

        # Remove empty trial types (keep successful_full always for re-warping)
        sf = group_data.pop('successful_full', None)
        group_data = {k: v for k, v in group_data.items() if len(v['snippets_list']) > 0}
        if sf is not None and len(sf['snippets_list']) > 0:
            group_data['successful_full'] = sf

        return group_data
    
    def _generate_group_plots(self, group_name, session, group_data):
        """
        Generate group PETH and heatmap plots.
        UPDATED: Save to separate PETH/ and Heatmaps/ subfolders.

        Args:
            group_name: Experimental group name
            session: Session name
            group_data: Collected snippets from all mice

        Returns:
            dict: Paths to generated plots
        """
        plot_paths = {
            'peth': [],
            'heatmap': []
        }
        
        # Create plotters
        peth_plotter = PETHPlotter(output_dir=self.output_dir)
        heatmap_plotter = HeatmapPlotter(output_dir=self.output_dir)
        
        # Plot failed trials
        if 'failed' in group_data:
            failed_snippets = group_data['failed']['snippets_list']
            failed_time = group_data['failed']['time']
            
            n_mice = len(failed_snippets)
            self.logger.debug(f"      Failed trials: {n_mice} mice")
            
            # PETH
            try:
                self.logger.debug(f"        Creating failed PETH plot...")
                fig, ax = peth_plotter.plot_group_average(
                    failed_snippets,
                    failed_time,
                    group_name,
                    session,
                    'failed',
                    save=True,
                )
                plot_paths['peth'].append(f'Group_{group_name}_{session}_failed_PETH')
                self.logger.debug(f"        ✓ Failed PETH created")
            except Exception as e:
                import traceback
                self.logger.error(f"      ✗ Failed to create group PETH (failed): {e}")
                self.logger.error(f"      Traceback: {traceback.format_exc()}")
            
            # Heatmap
            try:
                self.logger.debug(f"        Creating failed heatmap...")
                fig, ax = heatmap_plotter.plot_group_heatmap(
                    failed_snippets,
                    failed_time,
                    group_name,
                    session,
                    'failed',
                    trial_info=group_data['failed'].get('trial_info', []),
                    save=True
                )
                plot_paths['heatmap'].append(f'Group_{group_name}_{session}_failed_Heatmap')
                self.logger.debug(f"        ✓ Failed heatmap created")
            except Exception as e:
                import traceback
                self.logger.error(f"      ✗ Failed to create group heatmap (failed): {e}")
                self.logger.error(f"      Traceback: {traceback.format_exc()}")
        
        # Plot successful TIME-WARPED trials only
        if 'successful_tw' in group_data:
            tw_snippets    = group_data['successful_tw']['snippets_list']
            tw_time        = group_data['successful_tw']['time']
            median_cs_list = group_data['successful_tw'].get('median_cs_list', [])

            # Use mean of per-mouse median CS durations as the group-level marker
            group_median_cs = float(np.mean(median_cs_list)) if median_cs_list else 5.0

            n_mice = len(tw_snippets)
            self.logger.debug(f"      Successful TW trials: {n_mice} mice, "
                              f"group median CS={group_median_cs:.2f}s")

            # PETH — use dedicated time-warped method
            try:
                self.logger.debug(f"        Creating successful_tw PETH plot...")
                fig, ax = peth_plotter.plot_group_average_timewarped(
                    tw_snippets,
                    tw_time,
                    group_median_cs,
                    group_name,
                    session,
                    save=True,
                )
                plot_paths['peth'].append(
                    f'Group_{group_name}_{session}_successful_tw_PETH'
                )
                self.logger.debug(f"        ✓ Successful TW PETH created")
            except Exception as e:
                import traceback
                self.logger.error(
                    f"      ✗ Failed to create group PETH (successful_tw): {e}"
                )
                self.logger.error(f"      Traceback: {traceback.format_exc()}")

            # Heatmap — uses dedicated TW method (Task 5)
            try:
                self.logger.debug(f"        Creating successful_tw heatmap...")
                fig, ax = heatmap_plotter.plot_group_heatmap_overall_timewarped(
                    tw_snippets,
                    tw_time,
                    group_median_cs,
                    group_name,
                    session,
                    trial_info=group_data['successful_tw'].get('trial_info', []),
                    save=True
                )
                plot_paths['heatmap'].append(
                    f'Group_{group_name}_{session}_successful_tw_Heatmap'
                )
                self.logger.debug(f"        ✓ Successful TW heatmap created")
            except Exception as e:
                import traceback
                self.logger.error(
                    f"      ✗ Failed to create group heatmap (successful_tw): {e}"
                )
                self.logger.error(f"      Traceback: {traceback.format_exc()}")

        return plot_paths


    # ── Time-warped group data builders ─────────────────────────────────────

    def _rewarp_group(self, stored_group_data, group_name, session,
                      global_median_cs):
        """
        Re-warp one group/session's successful_full snippets to global_median_cs.

        Returns {'snippets_list': [...], 'time': array, 'median_cs_duration': float}
        or None if no data.
        """
        from ..processing.snippet_extractor import SnippetExtractor

        sf = (stored_group_data
              .get(group_name, {})
              .get(session, {})
              .get('successful_full', {}))

        snippets_list     = sf.get('snippets_list', [])
        cs_durations_list = sf.get('cs_durations_list', [])
        fs                = sf.get('fs', 1017.25)
        time_vec          = sf.get('time', None)

        if not snippets_list:
            return None

        # Temporary extractor (signal not used — only fs matters for rewarp)
        extractor = SnippetExtractor(np.zeros(1), np.array([0.0]), fs)

        rewarped_per_mouse = []
        rewarped_time      = None

        for mouse_snips, mouse_durs in zip(snippets_list, cs_durations_list):
            if len(mouse_snips) == 0:
                continue
            warped, w_time = extractor.rewarp_to_global_median(
                mouse_snips, time_vec, mouse_durs, global_median_cs
            )
            if warped is not None:
                rewarped_per_mouse.append(warped)
                if rewarped_time is None:
                    rewarped_time = w_time

        if not rewarped_per_mouse:
            return None

        return {
            'snippets_list':     rewarped_per_mouse,
            'time':              rewarped_time,
            'median_cs_duration': global_median_cs,
        }

    def _build_tw_within_data(self, stored_group_data, groups):
        """
        Build re-warped TW data for within-group overlay plots (plots 3,4,7,8).

        For each group, compute one global median across:
          - SAA: all per-mouse medians from SAA1 + SAA2 + SAA3
          - LTM: all per-mouse medians from LTM1 + LTM2

        Returns:
            {group_name: {
                'SAA': {'global_median': float,
                        'SAA1': {'snippets_list': [...], 'time': array,
                                 'median_cs_duration': float},
                        'SAA2': {...}, 'SAA3': {...}},
                'LTM': {'global_median': float,
                        'LTM1': {...}, 'LTM2': {...}}
            }}
        """
        result = {}

        session_contexts = [
            ('SAA', ['SAA1', 'SAA2', 'SAA3']),
            ('LTM', ['LTM1', 'LTM2']),
        ]

        for group_name in groups:
            result[group_name] = {}

            for ctx_key, sessions in session_contexts:
                # Collect all per-mouse medians across sessions for this group
                all_medians = []
                for session in sessions:
                    medians = (stored_group_data
                               .get(group_name, {})
                               .get(session, {})
                               .get('successful_full', {})
                               .get('per_mouse_medians', []))
                    all_medians.extend(medians)

                if not all_medians:
                    continue

                global_median = float(np.median(all_medians))
                self.logger.info(
                    f"  Within-group TW | {group_name[:25]} | {ctx_key} | "
                    f"global median = {global_median:.3f}s "
                    f"(n={len(all_medians)} per-mouse medians: "
                    f"{[round(m,2) for m in all_medians]})"
                )

                ctx = {'global_median': global_median}

                for session in sessions:
                    rewarped = self._rewarp_group(
                        stored_group_data, group_name, session, global_median
                    )
                    if rewarped is not None:
                        ctx[session] = rewarped

                result[group_name][ctx_key] = ctx

        return result

    def _build_tw_across_data(self, stored_group_data, wt_name, chet_name):
        """
        Build re-warped TW data for across-group overlay plots (plots 10-14).

        For each session, compute global median from both WT and cHET combined.

        Returns:
            {session: {
                'global_median': float,
                wt_name:   {'snippets_list': [...], 'time': array,
                             'median_cs_duration': float},
                chet_name: {...}
            }}
        """
        result = {}
        sessions = ['SAA1', 'SAA2', 'SAA3', 'LTM1', 'LTM2']

        for session in sessions:
            all_medians = []
            for group_name in [wt_name, chet_name]:
                medians = (stored_group_data
                           .get(group_name, {})
                           .get(session, {})
                           .get('successful_full', {})
                           .get('per_mouse_medians', []))
                all_medians.extend(medians)

            if not all_medians:
                continue

            global_median = float(np.median(all_medians))
            self.logger.info(
                f"  Across-group TW  | {session} | "
                f"global median = {global_median:.3f}s "
                f"(n={len(all_medians)} per-mouse medians: "
                f"{[round(m,2) for m in all_medians]})"
            )

            ctx = {'global_median': global_median}

            for group_name in [wt_name, chet_name]:
                rewarped = self._rewarp_group(
                    stored_group_data, group_name, session, global_median
                )
                if rewarped is not None:
                    ctx[group_name] = rewarped

            result[session] = ctx

        return result

    def _write_median_cs_excel(self, stored_group_data, wt_name, chet_name):
        """
        Write per-mouse median CS duration Excel file.

        Two sheets:
          SAA: Mouse ID | Group | SAA1 | SAA2 | SAA3
          LTM: Mouse ID | Group | LTM1 | LTM2

        Also logs group medians and global medians for each context.
        """
        import openpyxl
        from openpyxl.styles import Font, PatternFill, Alignment

        out_dir = self.output_dir / 'Consolidated_Excel'
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / 'Median_CS_Duration_Per_Mouse.xlsx'

        wb = openpyxl.Workbook()
        wb.remove(wb.active)

        header_fill = PatternFill('solid', fgColor='4472C4')
        header_font = Font(bold=True, color='FFFFFF')
        center      = Alignment(horizontal='center')

        group_label = {wt_name: 'WT', chet_name: 'cHET'}

        for sheet_name, sessions in [('SAA', ['SAA1', 'SAA2', 'SAA3']),
                                      ('LTM', ['LTM1', 'LTM2'])]:
            ws = wb.create_sheet(sheet_name)

            # Header row
            headers = ['Mouse ID', 'Group', 'Status'] + sessions
            for col, h in enumerate(headers, 1):
                cell = ws.cell(row=1, column=col, value=h)
                cell.fill = header_fill
                cell.font = header_font
                cell.alignment = center

            row = 2
            # Collect values only from non-excluded mice for summary rows
            group_values = {wt_name: {s: [] for s in sessions},
                            chet_name: {s: [] for s in sessions}}

            # Build lookup: mouse_id -> (raw_group_field, true_group, is_excluded)
            mouse_info_map = {}
            for cohort_info in self.cohort_data.values():
                for animal in cohort_info['animals']:
                    mid = animal['animal']
                    raw_group = animal.get('group', '')
                    # Parse "Exclude [GroupName]" → true group name
                    if raw_group.lower().startswith('exclude'):
                        import re
                        m = re.search(r'\[(.+?)\]', raw_group)
                        true_group = m.group(1).strip() if m else raw_group
                        excluded = True
                    else:
                        true_group = raw_group
                        excluded = False
                    mouse_info_map[mid] = {
                        'true_group': true_group,
                        'excluded': excluded,
                    }

            # Iterate ALL mice in all_results
            for mouse_id, mouse_results in self.all_results.items():
                info = mouse_info_map.get(mouse_id, {})
                true_group = info.get('true_group', 'Unknown')
                excluded   = info.get('excluded', False)
                status     = 'Excluded' if excluded else 'Included'
                display_group = group_label.get(true_group, true_group)

                ws.cell(row=row, column=1, value=mouse_id)
                ws.cell(row=row, column=2, value=display_group)
                ws.cell(row=row, column=3, value=status)

                for col, session in enumerate(sessions, 4):
                    median_val = None
                    try:
                        tw = (mouse_results
                              .get(session, {})
                              .get('snippets', {})
                              .get('successful_tw'))
                        if tw is not None:
                            median_val = tw.get('median_cs_duration')
                    except (AttributeError, KeyError):
                        pass

                    cell = ws.cell(row=row, column=col)
                    if median_val is not None:
                        cell.value = round(float(median_val), 3)
                        # Only use non-excluded mice for group/global medians
                        if not excluded and true_group in group_values:
                            group_values[true_group][session].append(
                                float(median_val)
                            )
                    else:
                        cell.value = 'N/A'
                    cell.alignment = center

                # Grey out excluded mice rows
                if excluded:
                    from openpyxl.styles import PatternFill as PF
                    grey = PF('solid', fgColor='D9D9D9')
                    for c in range(1, 5 + len(sessions)):
                        ws.cell(row=row, column=c).fill = grey

                row += 1

            # Blank row then summary
            row += 1
            ws.cell(row=row, column=1, value='--- Group Median ---')
            ws.cell(row=row, column=1).font = Font(bold=True)
            row += 1

            for group_name in [wt_name, chet_name]:
                ws.cell(row=row, column=1,
                        value=f"Median ({group_label.get(group_name, group_name)})")
                ws.cell(row=row, column=2,
                        value=group_label.get(group_name, group_name))
                ws.cell(row=row, column=1).font = Font(bold=True)

                for col, session in enumerate(sessions, 3):
                    vals = group_values[group_name][session]
                    med  = round(float(np.median(vals)), 3) if vals else 'N/A'
                    ws.cell(row=row, column=col, value=med).alignment = center
                row += 1

            # Global medians
            row += 1
            ws.cell(row=row, column=1, value='--- Global Median ---')
            ws.cell(row=row, column=1).font = Font(bold=True)
            row += 1

            for ctx_label, ctx_sessions in [(sheet_name, sessions)]:
                all_vals = []
                for session in ctx_sessions:
                    for gn in [wt_name, chet_name]:
                        all_vals.extend(group_values[gn][session])
                global_med = round(float(np.median(all_vals)), 3) if all_vals else 'N/A'
                ws.cell(row=row, column=1, value=f'Global ({ctx_label})')
                ws.cell(row=row, column=1).font = Font(bold=True)
                for col in range(3, 3 + len(sessions)):
                    ws.cell(row=row, column=col, value=global_med).alignment = center
                row += 1

            # Column widths
            ws.column_dimensions['A'].width = 14
            ws.column_dimensions['B'].width = 10
            ws.column_dimensions['C'].width = 10  # Status
            for i in range(len(sessions)):
                ws.column_dimensions[chr(ord('D') + i)].width = 10

        wb.save(out_path)
        self.logger.info(f"  ✓ Median CS duration Excel saved: {out_path}")


    def _compute_universal_global_medians(self):
        """
        Compute global median CS duration across ALL mice (including excluded)
        for SAA (SAA1+SAA2+SAA3) and LTM (LTM1+LTM2) contexts.

        Uses only per-mouse successful_tw medians (already computed at
        individual-mouse level using median of that mouse's successful trials).

        Returns:
            (global_median_saa, global_median_ltm) — floats, or None if no data
        """
        saa_medians = []
        ltm_medians = []

        for mouse_id, mouse_results in self.all_results.items():
            for session in ['SAA1', 'SAA2', 'SAA3']:
                try:
                    tw = (mouse_results.get(session, {})
                          .get('snippets', {})
                          .get('successful_tw'))
                    if tw is not None:
                        m = tw.get('median_cs_duration')
                        if m is not None:
                            saa_medians.append(float(m))
                except (AttributeError, KeyError):
                    pass

            for session in ['LTM1', 'LTM2']:
                try:
                    tw = (mouse_results.get(session, {})
                          .get('snippets', {})
                          .get('successful_tw'))
                    if tw is not None:
                        m = tw.get('median_cs_duration')
                        if m is not None:
                            ltm_medians.append(float(m))
                except (AttributeError, KeyError):
                    pass

        global_saa = float(np.median(saa_medians)) if saa_medians else None
        global_ltm = float(np.median(ltm_medians)) if ltm_medians else None

        self.logger.info(
            f"  Universal global median — "
            f"SAA: {global_saa:.3f}s (n={len(saa_medians)} mouse-session values) | "
            f"LTM: {global_ltm:.3f}s (n={len(ltm_medians)} mouse-session values)"
        )
        self.logger.info(
            f"  SAA values: {[round(v,2) for v in sorted(saa_medians)]}"
        )
        self.logger.info(
            f"  LTM values: {[round(v,2) for v in sorted(ltm_medians)]}"
        )
        return global_saa, global_ltm


    def _generate_group_overall_plots(self, groups, stored_group_data,
                                       stored_tw_within):
        """
        Generate the 7 group-level plots per group (3 groups × 7 = 21 each for
        successful TW and failed):

        Successful (time-warped to global median):
          1. SAA_Overall  — SAA1+SAA2+SAA3 pooled
          2. SAA1
          3. SAA2
          4. SAA3
          5. LTM_Overall  — LTM1+LTM2 pooled
          6. LTM1
          7. LTM2

        Failed (CS-anchored, no warping):
          Same 7 structure.

        Uses:
          - stored_tw_within for rewarped successful snippets per group/session
          - stored_group_data for failed snippets per group/session
        """
        from .per_mouse_global_peth import PerMouseGlobalPETH

        peth_plotter    = PETHPlotter(output_dir=self.output_dir)
        heatmap_plotter = HeatmapPlotter(output_dir=self.output_dir)

        # Hardcoded y-axis limits for Overall pooled plots only
        # (per-session plots remain auto-scaled)
        YLIM_SAA_FAILED    = (-0.1,  1.6)
        YLIM_SAA_SUCCESS   = (-0.4,  0.8)
        YLIM_LTM_FAILED    = (-0.8,  1.2)
        YLIM_LTM_SUCCESS   = (-0.8,  0.8)

        saa_sessions = ['SAA1', 'SAA2', 'SAA3']
        ltm_sessions = ['LTM1', 'LTM2']

        for group_name in groups:
            self.logger.info(
                f"  Group overall plots: {group_name}"
            )
            short = group_name[:30]

            # ── Successful TW: SAA sessions ──────────────────────────────
            tw_ctx = (stored_tw_within.get(group_name, {})
                                      .get('SAA', {}))
            global_median_saa = tw_ctx.get('global_median')

            if global_median_saa is not None:
                # SAA Overall (pool SAA1+SAA2+SAA3)
                overall_snips     = []
                overall_trial_info = []
                for sess in saa_sessions:
                    sd = tw_ctx.get(sess, {})
                    sl = sd.get('snippets_list', [])
                    if sl:
                        overall_snips.extend(sl)
                        # trial_info for heatmap history markers
                        gdata = (stored_group_data.get(group_name, {})
                                                  .get(sess, {})
                                                  .get('successful_tw', {}))
                        overall_trial_info.extend(
                            gdata.get('trial_info', [])
                        )
                if overall_snips:
                    tw_time = tw_ctx.get('SAA1', tw_ctx.get('SAA2', tw_ctx.get('SAA3', {}))).get('time')
                    if tw_time is not None:
                        try:
                            peth_plotter.plot_group_overall_timewarped(
                                overall_snips, tw_time, global_median_saa,
                                group_name, 'SAA_Overall',
                                ylim=YLIM_SAA_SUCCESS
                            )
                            heatmap_plotter.plot_group_heatmap_overall_timewarped(
                                overall_snips, tw_time, global_median_saa,
                                group_name, 'SAA_Overall',
                                trial_info=overall_trial_info
                            )
                        except Exception as e:
                            self.logger.error(
                                f"  ✗ SAA_Overall TW plots failed for {short}: {e}"
                            )

                # SAA1, SAA2, SAA3 individually
                for sess in saa_sessions:
                    sd = tw_ctx.get(sess, {})
                    sl = sd.get('snippets_list', [])
                    tw_time = sd.get('time')
                    if not sl or tw_time is None:
                        continue
                    gdata = (stored_group_data.get(group_name, {})
                                              .get(sess, {})
                                              .get('successful_tw', {}))
                    try:
                        peth_plotter.plot_group_overall_timewarped(
                            sl, tw_time, global_median_saa,
                            group_name, sess
                        )
                        heatmap_plotter.plot_group_heatmap_overall_timewarped(
                            sl, tw_time, global_median_saa,
                            group_name, sess,
                            trial_info=gdata.get('trial_info', [])
                        )
                    except Exception as e:
                        self.logger.error(
                            f"  ✗ {sess} TW plots failed for {short}: {e}"
                        )

            # ── Successful TW: LTM sessions ──────────────────────────────
            tw_ltm_ctx = (stored_tw_within.get(group_name, {})
                                          .get('LTM', {}))
            global_median_ltm = tw_ltm_ctx.get('global_median')

            if global_median_ltm is not None:
                # LTM Overall
                overall_snips     = []
                overall_trial_info = []
                for sess in ltm_sessions:
                    sd = tw_ltm_ctx.get(sess, {})
                    sl = sd.get('snippets_list', [])
                    if sl:
                        overall_snips.extend(sl)
                        gdata = (stored_group_data.get(group_name, {})
                                                  .get(sess, {})
                                                  .get('successful_tw', {}))
                        overall_trial_info.extend(
                            gdata.get('trial_info', [])
                        )
                if overall_snips:
                    ltm_time = tw_ltm_ctx.get('LTM1', tw_ltm_ctx.get('LTM2', {})).get('time')
                    if ltm_time is not None:
                        try:
                            peth_plotter.plot_group_overall_timewarped(
                                overall_snips, ltm_time, global_median_ltm,
                                group_name, 'LTM_Overall',
                                ylim=YLIM_LTM_SUCCESS
                            )
                            heatmap_plotter.plot_group_heatmap_overall_timewarped(
                                overall_snips, ltm_time, global_median_ltm,
                                group_name, 'LTM_Overall',
                                trial_info=overall_trial_info
                            )
                        except Exception as e:
                            self.logger.error(
                                f"  ✗ LTM_Overall TW plots failed for {short}: {e}"
                            )

                for sess in ltm_sessions:
                    sd = tw_ltm_ctx.get(sess, {})
                    sl = sd.get('snippets_list', [])
                    ltm_time = sd.get('time')
                    if not sl or ltm_time is None:
                        continue
                    gdata = (stored_group_data.get(group_name, {})
                                              .get(sess, {})
                                              .get('successful_tw', {}))
                    try:
                        peth_plotter.plot_group_overall_timewarped(
                            sl, ltm_time, global_median_ltm,
                            group_name, sess
                        )
                        heatmap_plotter.plot_group_heatmap_overall_timewarped(
                            sl, ltm_time, global_median_ltm,
                            group_name, sess,
                            trial_info=gdata.get('trial_info', [])
                        )
                    except Exception as e:
                        self.logger.error(
                            f"  ✗ {sess} LTM TW plots failed for {short}: {e}"
                        )

            # ── Failed: SAA sessions ──────────────────────────────────────
            for context_label, sessions in [
                ('SAA_Overall', saa_sessions),
                ('LTM_Overall', ltm_sessions),
            ]:
                overall_snips     = []
                overall_trial_info = []
                failed_time       = None
                for sess in sessions:
                    fd = (stored_group_data.get(group_name, {})
                                          .get(sess, {})
                                          .get('failed', {}))
                    sl = fd.get('snippets_list', [])
                    if sl:
                        overall_snips.extend(sl)
                        overall_trial_info.extend(fd.get('trial_info', []))
                        if failed_time is None:
                            failed_time = fd.get('time')
                if overall_snips and failed_time is not None:
                    try:
                        peth_plotter.plot_group_overall_failed(
                            overall_snips, failed_time,
                            group_name, context_label,
                            ylim=YLIM_SAA_FAILED if 'SAA' in context_label else YLIM_LTM_FAILED
                        )
                        heatmap_plotter.plot_group_heatmap_overall_failed(
                            overall_snips, failed_time,
                            group_name, context_label,
                            trial_info=overall_trial_info
                        )
                    except Exception as e:
                        self.logger.error(
                            f"  ✗ {context_label} failed plots failed for {short}: {e}"
                        )

            # Failed: individual sessions
            for all_sessions, labels in [
                (saa_sessions, saa_sessions),
                (ltm_sessions, ltm_sessions),
            ]:
                for sess in all_sessions:
                    fd = (stored_group_data.get(group_name, {})
                                          .get(sess, {})
                                          .get('failed', {}))
                    sl = fd.get('snippets_list', [])
                    ft = fd.get('time')
                    if not sl or ft is None:
                        continue
                    try:
                        peth_plotter.plot_group_overall_failed(
                            sl, ft, group_name, sess
                        )
                        heatmap_plotter.plot_group_heatmap_overall_failed(
                            sl, ft, group_name, sess,
                            trial_info=fd.get('trial_info', [])
                        )
                    except Exception as e:
                        self.logger.error(
                            f"  ✗ {sess} failed plots failed for {short}: {e}"
                        )


    def _compute_group_ylims(self, groups, stored_group_data, stored_tw_within):
        """
        Pre-compute global y-axis limits for successful-TW and failed group PETHs
        so all group plots share the same scale for cross-group comparison.

        Returns:
            (ylim_success, ylim_failed) — each is (ymin, ymax) or None
        """
        from ..visualization.peth_plotter import PETHPlotter

        saa_sessions = ['SAA1', 'SAA2', 'SAA3']
        ltm_sessions = ['LTM1', 'LTM2']
        all_sessions = saa_sessions + ltm_sessions

        success_snips = []
        failed_snips  = []

        for group_name in groups:
            # Per-session successful TW
            for ctx_key, sessions in [('SAA', saa_sessions), ('LTM', ltm_sessions)]:
                tw_ctx = stored_tw_within.get(group_name, {}).get(ctx_key, {})
                for sess in sessions:
                    sd = tw_ctx.get(sess, {})
                    sl = sd.get('snippets_list', [])
                    if sl:
                        success_snips.append(sl)
                # Overall pooled
                overall = []
                for sess in sessions:
                    overall.extend(tw_ctx.get(sess, {}).get('snippets_list', []))
                if overall:
                    success_snips.append(overall)

            # Per-session failed
            for sess in all_sessions:
                fd = stored_group_data.get(group_name, {}).get(sess, {}).get('failed', {})
                sl = fd.get('snippets_list', [])
                if sl:
                    failed_snips.append(sl)

        ylim_success = PETHPlotter._compute_group_ylim(success_snips)
        ylim_failed  = PETHPlotter._compute_group_ylim(failed_snips)

        self.logger.info(
            f"  Group PETH y-axis limits — "
            f"successful TW: {ylim_success}, failed: {ylim_failed}"
        )
        return ylim_success, ylim_failed

    def get_group_summary(self):
        """
        Get summary statistics for each group.
        
        Returns:
            dict: Summary info for each group
        """
        groups = self._organize_by_group()
        
        summary = {}
        for group_name, mouse_ids in groups.items():
            summary[group_name] = {
                'n_mice': len(mouse_ids),
                'mouse_ids': sorted(mouse_ids),
                'sessions': self._get_available_sessions(mouse_ids)
            }
        
        return summary
    
    def _get_available_sessions(self, mouse_ids):
        """Get set of sessions available for this group."""
        sessions = set()
        for mouse_id in mouse_ids:
            if mouse_id in self.all_results:
                sessions.update(self.all_results[mouse_id].keys())
        return sorted(sessions)