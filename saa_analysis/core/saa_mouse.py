"""
SAA Mouse class - handles SAA-specific analysis
Inherits preprocessing from BaseMouse
UPDATED VERSION with:
- Savgol-filtered z-score for snippet extraction
- Whole-session z-score plot generation
- PDF + PNG output
"""

import tdt
import numpy as np
import logging
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib

from .base_mouse import BaseMouse
from .trial_classifier import TrialClassifier
from ..processing.snippet_extractor import SnippetExtractor
from ..processing.metrics_calculator import MetricsCalculator
from ..visualization.peth_plotter import PETHPlotter
from ..visualization.heatmap_plotter import HeatmapPlotter
from ..visualization.behavior_peth_plotter import BehaviorPETHPlotter
from ..processing.trial_history_analyzer import TrialHistoryAnalyzer
from ..processing.post_ar_shuttle_extractor import PostARShuttleExtractor
from ..processing.shuttling_spreadsheet_writer import ShuttlingSpreadsheetWriter

# Set matplotlib backend for non-interactive plotting
matplotlib.use('Agg')


class SAAMouse(BaseMouse):
    """
    SAA-specific mouse analysis class.
    Handles TDT data loading, trial classification, and SAA-specific processing.
    """
    
    def __init__(self, tdt_path, mouse_metadata, session_type, config, output_dir):
        """
        Initialize SAA mouse.
        
        Args:
            tdt_path: Path to TDT tank
            mouse_metadata: Dict with mouse info (animal, sex, subject_id, group)
            session_type: Session name (SAA1, SAA2, SAA3, LTM1, etc.)
            config: Configuration dictionary
            output_dir: Output directory path
        """
        super().__init__()
        
        self.tdt_path = Path(tdt_path)
        self.mouse_id = mouse_metadata['animal']
        self.sex = mouse_metadata['sex']
        self.subject_id = mouse_metadata['subject_id']
        self.group = mouse_metadata['group']
        self.session = session_type
        self.config = config
        self.output_dir = Path(output_dir)
        
        # Update logger name
        self.logger = logging.getLogger(f"SAAMouse.{self.mouse_id}")
        
        # TDT data
        self.data = None
        self.t1 = None
        
        # Timestamps
        self.cs_onset = None
        self.cs_offset = None
        self.us_onset = None
        
        # Trial classification
        self.classifier = None
        self.failed_trials = []
        self.successful_trials = []
        self.ar_times = None
        self.trial_classifications = []
        
        # Analysis results
        self.snippets = {}
        self.metrics = {}
        
        # Post-AR shuttling analysis (optional)
        self.shuttle_extractor = None
        self.shuttle_writer = None
        self.shuttling_data = None
        self.all_shuttling_data = {}

        # Freeze / behavior panel (optional)
        self.freeze_data_root = None
    
    def run_analysis(self):
        """
        Run complete analysis pipeline.
        
        Returns:
            dict: Analysis results including metrics and plot paths
        """
        self.logger.info(f"Starting analysis: {self.mouse_id} - {self.session}")
        
        # Step 1: Load TDT data
        self.logger.info("  Loading TDT data...")
        self.load_data()
        
        # Step 2: Extract timestamps from epocs
        self.logger.info("  Extracting timestamps...")
        self.extract_timestamps()
        
        # Step 3: Classify trials
        self.logger.info("  Classifying trials...")
        self.classify_trials()
        
        # Step 4: Preprocess signals
        self.logger.info("  Preprocessing signals...")
        self.preprocess_signals()
        
        # Step 5: Extract snippets (using savgol-filtered z-score!)
        self.logger.info("  Extracting snippets...")
        self.snippets = self._extract_all_snippets()
        
        # Step 6: Calculate metrics (AUC, Ymax)
        self.logger.info("  Calculating metrics...")
        self.metrics = self._calculate_all_metrics()
        
        # Step 6.5: Extract post-AR shuttles (if enabled)
        if self.shuttle_extractor is not None:
            self.logger.info("  Extracting post-AR shuttles...")
            self.extract_post_ar_shuttles()
        
        # Step 7: Generate whole-session z-score plot (NEW!)
        self.logger.info("  Generating whole-session z-score plot...")
        zscore_plot_paths = self._generate_whole_session_plot()
        
        # Step 8: Generate PETH and heatmap plots
        self.logger.info("  Generating PETH and heatmap plots...")
        plot_paths = self._generate_plots()
        
        # Add z-score plot paths
        if zscore_plot_paths:
            plot_paths['zscore'] = zscore_plot_paths
        
        self.logger.info(f"  ✓ Analysis complete: {self.mouse_id} - {self.session}")
        
        # Pavlovian baseline: mean of first 120s of savgol z-score signal
        # For PAVLOVIAN sessions this is exactly the pre-tone 120s window
        # (t1 is set to cs_onset - 120s for all sessions)
        n_120 = int(min(120.0 * self.fs, len(self.savgol_zscore)))
        pre_cs_mean_120s = float(np.mean(self.savgol_zscore[:n_120])) if n_120 > 0 else 0.0

        return {
            'mouse_id': self.mouse_id,
            'session': self.session,
            'sex': self.sex,
            'subject_id': self.subject_id,
            'group': self.group,
            'n_failed': len(self.failed_trials),
            'n_successful': len(self.successful_trials),
            'trial_classifications': self.trial_classifications,
            'snippets': self.snippets,
            'metrics': self.metrics,
            'plot_paths': plot_paths,
            # Absolute timestamps for timeline validation
            # cs_onset/offset are relative to t1; adding t1 gives absolute session seconds
            # matching the freeze CSV column indices and timing Excel values
            'cs_onset_abs': (self.cs_onset + self.t1).tolist(),
            'cs_offset_abs': (self.cs_offset + self.t1).tolist(),
            'cs_onset': self.cs_onset.tolist(),   # relative to t1 (for freeze extraction)
            'ar_times': self.ar_times.tolist() if self.ar_times is not None else [],
            'sampling_rate': self.fs,
            't1': self.t1,
            # Pavlovian normalization baseline (mean of first 120s = pre-CS signal)
            'pre_cs_mean_120s': pre_cs_mean_120s,
        }
    
    def load_data(self):
        """
        Load TDT tank data.
        Determines t1 (start time) based on session type.
        """
        # First pass - determine t1
        data_temp = tdt.read_block(str(self.tdt_path))
        
        # Check for CS epoc
        if not hasattr(data_temp.epocs, 'CS__'):
            raise ValueError(f"CS__ epoc not found in {self.tdt_path}")
        
        cs_onset_temp = data_temp.epocs.CS__.onset
        
        # Determine t1 based on session type
        if 'SAA' in self.session.upper():
            # Training sessions (SAA1, SAA2, SAA3)
            if len(cs_onset_temp) == 12:
                # 12 trials = 1 habituation + 11 real trials
                self.t1 = cs_onset_temp[1] - 120  # Start 120s before first real trial
            elif len(cs_onset_temp) == 11:
                # 11 trials = all real trials (no habituation)
                self.t1 = cs_onset_temp[0] - 120
            else:
                self.logger.warning(
                    f"Unexpected number of CS trials: {len(cs_onset_temp)}. "
                    f"Using first trial - 120s as t1"
                )
                self.t1 = cs_onset_temp[0] - 120
        else:
            # LTM sessions
            self.t1 = cs_onset_temp[0] - 120
        
        # Load data from t1
        self.logger.debug(f"Loading from t1={self.t1:.2f}s")
        self.data = tdt.read_block(str(self.tdt_path), t1=self.t1)
        
        # Extract signals
        signal_stream = self.config['signal']['gcamp_stream']
        control_stream = self.config['signal']['control_stream']
        
        self.signal_raw = self.data.streams[signal_stream].data
        self.control_raw = self.data.streams[control_stream].data
        
        # Ensure same length
        min_len = min(len(self.signal_raw), len(self.control_raw))
        self.signal_raw = self.signal_raw[:min_len]
        self.control_raw = self.control_raw[:min_len]
        
        # Get sampling frequency and create time vector
        self.fs = self.data.streams[signal_stream].fs
        self.time = np.arange(len(self.signal_raw)) / self.fs
        
        self.logger.debug(
            f"Loaded {len(self.signal_raw)} samples at {self.fs:.2f} Hz "
            f"({len(self.signal_raw)/self.fs:.2f}s)"
        )
    
    def extract_timestamps(self):
        """
        Extract timestamps from TDT epocs.
        All times are relative to t1.
        """
        # CS timestamps
        self.cs_onset = self.data.epocs.CS__.onset - self.t1
        self.cs_offset = self.data.epocs.CS__.offset - self.t1
        
        self.logger.debug(f"Found {len(self.cs_onset)} CS trials")
        
        # US (shock) timestamps - may not exist for all successful trials
        if hasattr(self.data.epocs, 'Shck'):
            self.us_onset = self.data.epocs.Shck.onset - self.t1
            self.logger.debug(f"Found {len(self.us_onset)} US (shock) events")
        else:
            self.us_onset = np.array([])
            self.logger.info("No Shck epoc found - likely all successful trials")
    
    def classify_trials(self):
        """
        Classify trials as failed or successful.
        """
        # Create classifier
        threshold = self.config['trial_classification']['cs_duration_threshold_sec']
        self.classifier = TrialClassifier(threshold_sec=threshold)
        
        # Classify all trials
        results = self.classifier.classify_all_trials(self.cs_onset, self.cs_offset)
        
        self.failed_trials = results['failed_indices']
        self.successful_trials = results['successful_indices']
        self.ar_times = results['ar_times']
        self.trial_classifications = results['classifications']
        
        self.logger.info(
            f"Classified: {len(self.failed_trials)} failed, "
            f"{len(self.successful_trials)} successful"
        )
    
    def _extract_all_snippets(self):
        """
        Extract snippets for all trial types.
        UPDATED: Uses savgol-filtered z-score for extraction.
        FIXED: Now extracts full successful snippets for metrics.
        
        Returns:
            dict: Snippets for different conditions
        """
        # Create snippet extractor using SAVGOL-FILTERED Z-SCORE (5000 frames)
        extractor = SnippetExtractor(self.savgol_zscore, self.time, self.fs, self.config)
        
        # Extract plotting snippets (CS-anchored and AR-anchored)
        snippets = extractor.extract_all_trial_types(
            self.cs_onset,
            self.failed_trials,
            self.successful_trials,
            self.ar_times
        )
        
        # FIXED: Also extract FULL successful snippets for Excel metrics
        if len(self.successful_trials) > 0:
            # Calculate CS durations (time from CS onset to AR)
            cs_durations = self.cs_offset[self.successful_trials] - self.cs_onset[self.successful_trials]
            
            snippets['successful_full'] = extractor.extract_successful_full_for_metrics(
                self.cs_onset[self.successful_trials],
                cs_durations,
                trial_indices=self.successful_trials  # CRITICAL: Pass trial indices for Y-min calculation!
            )
            self.logger.debug(f"Extracted full successful snippets for metrics (n={len(self.successful_trials)})")

            # TIME-WARPED snippets (new — pre-CS | warped CS | post-AR)
            # These are used for the new time-warped PETH and heatmap plots ONLY.
            # Excel metrics and all existing plots are NOT affected.
            if snippets.get('successful_tw') is None and len(self.ar_times) > 0:
                snippets['successful_tw'] = extractor.extract_successful_timewarped(
                    self.cs_onset[self.successful_trials],
                    self.ar_times
                )
                if snippets['successful_tw'] is not None:
                    snippets['successful_tw']['trial_indices'] = self.successful_trials
                    self.logger.debug(
                        f"Extracted time-warped snippets "
                        f"(median CS={snippets['successful_tw']['median_cs_duration']:.2f}s)"
                    )
        else:
            snippets['successful_full'] = None
            snippets['successful_tw']   = None
        
        return snippets
    
    def _calculate_all_metrics(self):
        """
        Calculate AUC and Ymax metrics for all trials.
        
        Returns:
            dict: Comprehensive metrics for Excel output
        """
        calculator = MetricsCalculator(self.fs)
        
        all_metrics = {
            'failed': None,
            'successful': None
        }
        
        # Calculate metrics for failed trials
        if self.snippets['failed'] is not None:
            failed_snippets = self.snippets['failed']['snippets']
            failed_time = self.snippets['failed']['time']
            
            failed_metrics = calculator.calculate_all_trials_metrics(
                failed_snippets,
                failed_time,
                trial_type='failed'
            )
            
            all_metrics['failed'] = calculator.format_for_excel_output(
                failed_metrics,
                [self.trial_classifications[i] for i in self.failed_trials]
            )
            
            self.logger.debug(f"Calculated metrics for {len(self.failed_trials)} failed trials")
        
        # Calculate metrics for successful trials
        # FIXED: Use 'successful_full' snippets (not 'successful_cs') which have full -15 to +30s range
        if self.snippets['successful_full'] is not None:
            successful_snippets = self.snippets['successful_full']['snippets']
            successful_time = self.snippets['successful_full']['time']
            cs_durations = self.snippets['successful_full']['cs_durations']  # AR times
            
            successful_metrics = calculator.calculate_all_trials_metrics(
                successful_snippets,
                successful_time,
                trial_type='successful',
                cs_durations=cs_durations  # FIXED: Pass CS durations to mark post-AR sub-epochs as NA
            )
            
            all_metrics['successful'] = calculator.format_for_excel_output(
                successful_metrics,
                [self.trial_classifications[i] for i in self.successful_trials]
            )
            
            self.logger.debug(f"Calculated metrics for {len(self.successful_trials)} successful trials")
        
        return all_metrics
    
    def _generate_whole_session_plot(self):
        """
        Generate whole-session z-score plot with event markers (NEW!).
        
        Uses 1000-frame savgol-filtered z-score for smooth visualization.
        Creates both PNG and PDF outputs.
        
        Returns:
            dict: Paths to saved plots {'png': path, 'pdf': path}
        """
        try:
            # Create figure
            fig, ax = plt.subplots(figsize=(12, 4))
            
            # Plot smoothed z-score (1000 frames for visualization)
            ax.plot(self.time, self.savgol_zscore_1000, 'k-', linewidth=0.5, alpha=0.8)
            
            # Calculate y-limits
            ymin = np.min(self.savgol_zscore_1000) - 2
            ymax = np.max(self.savgol_zscore_1000) + 2
            diff = ymax - ymin
            
            # FIXED: Different vertical positions for markers
            # Red (CS) at lower position
            red_y = ymax + (0.03 * diff)
            # Black (US) at middle position  
            black_y = ymax + (0.08 * diff)
            # Green (Shuttling) at upper position
            green_y = ymax + (0.13 * diff)
            
            # Add CS events (yellow bands + red horizontal lines at LOWER position)
            for i, (cs_on, cs_off) in enumerate(zip(self.cs_onset, self.cs_offset)):
                # Yellow vertical band for CS period
                ax.axvspan(cs_on, cs_off, color='#FBF887', alpha=0.3, zorder=0)
                
                # Red horizontal marker at LOWER position for CS
                ax.hlines(red_y, cs_on, cs_off, 
                         colors='#BB1F1F', linewidth=2, zorder=10)
            
            # Add US events (black horizontal markers at MIDDLE position)
            if len(self.us_onset) > 0:
                for us_on in self.us_onset:
                    ax.hlines(black_y, us_on, us_on + 2,
                             colors='#040404', linewidth=2, zorder=10)
            
            # Add Shuttling events (green horizontal markers at UPPER position)
            cs_duration = self.cs_offset - self.cs_onset
            shuttled = []
            for i in range(len(cs_duration)):
                if cs_duration[i] < 14.96:  # Successful trials
                    shuttled.append(self.cs_offset[i])
            
            if shuttled:
                shuttled = np.array(shuttled)
                for shuttle in shuttled:
                    ax.hlines(green_y, shuttle, shuttle + 2,
                             colors='#66CC66', linewidth=2, zorder=10)
            
            # Set labels and limits
            ax.set_xlabel('Time(s)', fontsize=12)
            ax.set_ylabel('Z-score', fontsize=12)
            ax.set_title(f'{self.mouse_id} - {self.session} - Z-score', 
                        fontsize=14, fontweight='bold')
            ax.set_ylim(ymin, ymax + (0.15 * diff))  # Space for upper markers
            ax.grid(False)
            
            # UPDATED: Legend placed ABOVE the axes on the left, stacked vertically
            # bbox_to_anchor=(0, 1.0) anchors to top-left corner of axes
            # loc='lower left' means legend's lower-left corner sits at that anchor
            # This places it above the plot, not overlapping the signal
            from matplotlib.lines import Line2D
            legend_elements = [
                Line2D([0], [0], color='#BB1F1F', linewidth=3, label='CS'),
                Line2D([0], [0], color='#040404', linewidth=3, label='US'),
                Line2D([0], [0], color='#66CC66', linewidth=3, label='Shuttling')
            ]
            ax.legend(handles=legend_elements,
                     bbox_to_anchor=(0, 1.0),
                     bbox_transform=ax.transAxes,
                     loc='lower left',
                     ncol=1,
                     fontsize=10,
                     frameon=False)
            
            # FIXED: Create output directory with Zscore subfolder
            plot_dir = self.output_dir / 'Individual_Plots' / self.mouse_id / 'Zscore'
            plot_dir.mkdir(parents=True, exist_ok=True)
            
            # Save as both PNG and PDF
            base_filename = f'{self.mouse_id}_{self.session}_Zscore'
            png_path = plot_dir / f'{base_filename}.png'
            pdf_path = plot_dir / f'{base_filename}.pdf'
            
            fig.savefig(png_path, dpi=300, bbox_inches='tight')
            fig.savefig(pdf_path, dpi=300, bbox_inches='tight')
            plt.close(fig)
            
            self.logger.debug(f"Saved whole-session z-score plot: {png_path.name}")
            
            return {
                'png': str(png_path.relative_to(self.output_dir)),
                'pdf': str(pdf_path.relative_to(self.output_dir))
            }
            
        except Exception as e:
            self.logger.error(f"Failed to generate whole-session plot: {e}")
            import traceback
            self.logger.error(traceback.format_exc())
            return None
    
    def _generate_plots(self):
        """
        Generate PETH and heatmap plots.
        Plotters handle both PNG and PDF output.
        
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
        if self.snippets['failed'] is not None and len(self.failed_trials) > 0:
            failed_snippets = self.snippets['failed']['snippets']
            failed_time = self.snippets['failed']['time']
            failed_trial_indices = self.snippets['failed'].get('trial_indices', None)
            
            # PETH (plotters handle PNG and PDF)
            fig, ax = peth_plotter.plot_failed_trials(
                failed_snippets,
                failed_time,
                self.mouse_id,
                self.session,
                save=True
            )
            plot_paths['peth'].append(f'{self.mouse_id}_{self.session}_Failed_PETH')
            
            # Heatmap - sorted by intensity + grouped by history versions
            # UPDATED: Uses plot_individual_heatmap_with_history for history sorting
            fig, ax = heatmap_plotter.plot_individual_heatmap_with_history(
                failed_snippets,
                failed_time,
                self.mouse_id,
                self.session,
                trial_type='failed',
                trial_indices=failed_trial_indices if failed_trial_indices is not None else list(self.failed_trials),
                trial_classifications=self.trial_classifications,
                save=True
            )
            plot_paths['heatmap'].append(f'{self.mouse_id}_{self.session}_Failed_Heatmap')
            
            self.logger.debug(f"Generated plots for {len(self.failed_trials)} failed trials")
        
        # Plot successful trials (AR-anchored)
        # ── Time-Warped plots (successful trials only) ───────────────────────
        tw_data = self.snippets.get('successful_tw')
        if tw_data is not None and len(self.successful_trials) > 0:
            tw_snippets        = tw_data['snippets']
            tw_time            = tw_data['time']
            tw_median_cs       = tw_data['median_cs_duration']
            tw_trial_indices   = tw_data.get('trial_indices', list(self.successful_trials))

            # PETH
            try:
                fig, ax = peth_plotter.plot_successful_timewarped(
                    tw_snippets,
                    tw_time,
                    tw_median_cs,
                    self.mouse_id,
                    self.session,
                    save=True
                )
                plot_paths['peth'].append(
                    f'{self.mouse_id}_{self.session}_Successful_TW_PETH'
                )
                self.logger.debug("Generated time-warped PETH")
            except Exception as e:
                self.logger.warning(f"Could not generate time-warped PETH: {e}")

            # Heatmap — uses dedicated time-warped method (Task 5)
            try:
                fig, ax = heatmap_plotter.plot_individual_heatmap_timewarped(
                    tw_snippets,
                    tw_time,
                    self.mouse_id,
                    self.session,
                    global_median_cs=tw_median_cs,
                    trial_indices=tw_trial_indices,
                    trial_classifications=self.trial_classifications,
                    save=True
                )
                plot_paths['heatmap'].append(
                    f'{self.mouse_id}_{self.session}_Successful_TW_Heatmap'
                )
                self.logger.debug("Generated time-warped heatmap")
            except Exception as e:
                self.logger.warning(f"Could not generate time-warped heatmap: {e}")

        # ── NEW: Behavior + Neural figure (successful trials, time-warped) ────
        # Only runs if --freeze-data was provided. All existing plots unaffected.
        tw_data = self.snippets.get('successful_tw')
        if (self.freeze_data_root is not None
                and tw_data is not None
                and len(self.successful_trials) > 0):
            try:
                behavior_plotter = BehaviorPETHPlotter(
                    self.output_dir, self.freeze_data_root
                )
                behavior_plotter.plot(
                    mouse_id=self.mouse_id,
                    session=self.session,
                    cs_onset_times=self.cs_onset,
                    cs_offset_times=self.cs_offset,
                    ar_times=self.ar_times,
                    t1=self.t1,
                    successful_indices=np.array(self.successful_trials),
                    tw_snippets=tw_data['snippets'],
                    tw_time=tw_data['time'],
                    median_cs=tw_data['median_cs_duration'],
                    trial_classifications=self.trial_classifications
                )
                plot_paths['behavior_panel'] = (
                    f'{self.mouse_id}_{self.session}_Behavior_Neural_Panel'
                )
                self.logger.debug("Generated behavior + neural figure (successful)")
            except Exception as e:
                self.logger.warning(f"Could not generate successful behavior panel: {e}")

        # ── NEW: Behavior + Neural figure (failed trials, fixed axis) ────────
        # Runs for ALL SAA and LTM sessions that have failed trials.
        # Freeze panel shown if --freeze-data provided; neural panel always shown.
        if (self.snippets.get('failed') is not None
                and len(self.failed_trials) > 0):
            try:
                # Pass output_dir as placeholder when freeze_data_root is None.
                # plot_failed guards internally — freeze panel gracefully shows
                # "not available" when freeze_data_root is None.
                _freeze_root = (self.freeze_data_root
                                if self.freeze_data_root is not None
                                else self.output_dir)
                behavior_plotter_f = BehaviorPETHPlotter(
                    self.output_dir, _freeze_root
                )
                # Overwrite with real value (may be None) so internal guard works
                behavior_plotter_f.freeze_data_root = self.freeze_data_root
                behavior_plotter_f.plot_failed(
                    mouse_id=self.mouse_id,
                    session=self.session,
                    cs_onset_times=self.cs_onset,
                    cs_offset_times=self.cs_offset,
                    t1=self.t1,
                    failed_indices=np.array(self.failed_trials),
                    failed_snippets=self.snippets['failed']['snippets'],
                    failed_time=self.snippets['failed']['time'],
                    trial_classifications=self.trial_classifications
                )
                plot_paths['behavior_panel_failed'] = (
                    f'{self.mouse_id}_{self.session}_Behavior_Neural_Panel_Failed'
                )
                self.logger.debug("Generated behavior + neural figure (failed)")
            except Exception as e:
                self.logger.warning(f"Could not generate failed behavior panel: {e}")

        return plot_paths

    def enable_freeze_analysis(self, freeze_data_root):
        """
        Enable freeze + behavior panel generation.

        Args:
            freeze_data_root: Path to 'PL_SIStag.TSC.GCaMP SAA_ff Behavior' folder
        """
        self.freeze_data_root = Path(freeze_data_root)
        self.logger.info(f"Freeze analysis enabled: {self.freeze_data_root}")

    def enable_shuttling_analysis(self, behavior_data_root):
        """
        Enable post-AR shuttling analysis.
        
        Args:
            behavior_data_root: Path to behavioral data folder
        """
        try:
            self.shuttle_extractor = PostARShuttleExtractor(behavior_data_root)
            self.shuttle_writer = ShuttlingSpreadsheetWriter(self.output_dir)
            self.logger.info("Post-AR shuttling analysis enabled")
        except Exception as e:
            self.logger.warning(f"Could not enable shuttling analysis: {e}")
    
    def extract_post_ar_shuttles(self):
        """
        Extract post-AR shuttling data for successful trials.
        
        Returns:
            dict: Shuttling data or None if unavailable
        """
        if self.shuttle_extractor is None:
            return None
        
        # Only process if we have successful trials
        if len(self.successful_trials) == 0:
            self.logger.debug("No successful trials, skipping shuttling analysis")
            return None
        
        try:
            # Extract shuttles
            shuttling_data = self.shuttle_extractor.extract_shuttles_for_session(
                mouse_id=self.mouse_id,
                session=self.session,
                successful_trial_indices=self.successful_trials,
                ar_times=self.ar_times,
                all_trial_classifications=self.trial_classifications
            )
            
            if shuttling_data is not None:
                # Fill in CS times from FibPho data
                shuttling_data['cs_times'] = [
                    self.cs_onset[idx] for idx in self.successful_trials
                ]
                
                self.shuttling_data = shuttling_data
                
                # IMPORTANT: Store for this session for later Excel consolidation
                self.all_shuttling_data[self.session] = shuttling_data
                
                self.logger.info(
                    f"Extracted shuttles for {len(shuttling_data['trial_numbers'])} trials"
                )
            
            return shuttling_data
            
        except Exception as e:
            self.logger.error(f"Error extracting shuttles: {e}")
            return None
    
    def write_shuttling_excel(self):
        """
        Write shuttling Excel file with all sessions for this mouse.
        Should be called after all sessions are processed.
        
        Returns:
            Path to created Excel file or None
        """
        if self.shuttle_writer is None:
            return None
        
        if not self.all_shuttling_data:
            self.logger.debug("No shuttling data to write")
            return None
        
        try:
            # Write Excel file with all sessions
            excel_path = self.shuttle_writer.create_mouse_file(
                mouse_id=self.mouse_id,
                all_sessions_data=self.all_shuttling_data
            )
            
            if excel_path:
                self.logger.info(f"Created shuttling Excel: {excel_path}")
            
            return excel_path
            
        except Exception as e:
            self.logger.error(f"Error writing shuttling Excel: {e}")
            return None