"""
Heatmap plotter for SAA fiber photometry
Creates trial-by-trial heatmaps showing signal across all trials
UPDATED: Added RdBu_r colormap, integer trial numbering, dashed event lines, PDF output
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.ticker import FormatStrFormatter
from pathlib import Path
import logging

from .plot_styles import PlotStyles


class HeatmapPlotter:
    """
    Create heatmaps for SAA experiments.
    Shows all trials with color-coded signal intensity.
    """
    
    def __init__(self, output_dir=None):
        """
        Initialize heatmap plotter.
        
        Args:
            output_dir: Directory to save plots (optional)
        """
        self.output_dir = Path(output_dir) if output_dir else None
        self.logger = logging.getLogger(self.__class__.__name__)
        
        # Setup plotting style
        PlotStyles.setup_plot_style()
    
    def _save_plot(self, fig, filepath):
        """
        Save plot as both PNG and PDF into pngs/ and pdfs/ subfolders.

        Args:
            fig: Matplotlib figure
            filepath: Path object (without extension) — parent is the target folder
        """
        filepath = Path(str(filepath))
        fname    = filepath.name
        parent   = filepath.parent

        png_dir = parent / 'pngs'
        pdf_dir = parent / 'pdfs'
        png_dir.mkdir(parents=True, exist_ok=True)
        pdf_dir.mkdir(parents=True, exist_ok=True)

        png_path = png_dir / (fname + '.png')
        pdf_path = pdf_dir / (fname + '.pdf')

        fig.savefig(str(png_path), dpi=300, bbox_inches='tight')
        fig.savefig(str(pdf_path), dpi=300, bbox_inches='tight')
        plt.close(fig)
        self.logger.debug(f"Saved: pngs/{fname}.png and pdfs/{fname}.pdf")
    
    def plot_heatmap(self, snippets, time, mouse_id, session, trial_type, 
                     cs_onset=0, cs_offset=None, us_onset=None, ar_time=None,
                     trial_indices=None, shuttle_timestamps=None, save=True):
        """
        Create heatmap showing all trials.
        UPDATED: Now accepts trial_indices to show actual trial numbers.
        UPDATED: Now accepts shuttle_timestamps to mark post-AR shuttling events.
        
        Args:
            snippets: 2D array (n_trials × n_timepoints)
            time: Time vector
            mouse_id: Mouse ID
            session: Session name
            trial_type: 'failed', 'successful_cs', or 'successful_ar'
            cs_onset: CS onset time (for marker line)
            cs_offset: CS offset time (optional, for marker line)
            us_onset: US onset time (optional, for marker line)
            ar_time: AR time (optional, for marker line)
            trial_indices: Array of actual trial numbers (e.g., [2, 6, 7, 8, 9, 10])
            shuttle_timestamps: List of shuttle timestamp lists, one per trial (optional)
            save: Whether to save plot
            
        Returns:
            tuple: (fig, ax)
        """
        n_trials = len(snippets)
        
        # Create figure
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Determine color limits (centered at 0 for diverging colormap)
        vmax = np.percentile(np.abs(snippets), 99)  # Use 99th percentile to avoid outliers
        vmin = -vmax
        
        # Create normalization (centered at 0)
        norm = TwoSlopeNorm(vmin=vmin, vcenter=0, vmax=vmax)
        
        # REVERTED: Use 'jet' colormap from old pipeline (professor's preference)
        # Old pipeline: saa_fp.py line 822, 901-902 used cmap='jet' with NaN=white
        cmap = plt.cm.jet
        cmap.set_bad(color='white')  # Set NaN values to white (from old pipeline)
        
        # Plot heatmap with jet colormap
        im = ax.imshow(
            snippets,
            aspect='auto',
            cmap=cmap,  # REVERTED: jet colormap (Blue → Cyan → Green → Yellow → Red)
            norm=norm,
            extent=[time[0], time[-1], n_trials + 0.5, 0.5],  # Trial 1 at top, numbered 1-N
            interpolation='nearest'
        )
        
        # Add colorbar with "high" and "low" labels
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('ΔF/F (%)', fontsize=12)
        cbar.ax.text(0.5, 1.05, 'high', transform=cbar.ax.transAxes, 
                    ha='center', va='bottom', fontsize=10)
        cbar.ax.text(0.5, -0.05, 'low', transform=cbar.ax.transAxes, 
                    ha='center', va='top', fontsize=10)
        
        # Add dashed vertical lines for event markers
        if cs_onset is not None:
            ax.axvline(cs_onset, color='black', linewidth=1, linestyle='--', alpha=0.8)
        
        if cs_offset is not None:
            ax.axvline(cs_offset, color='black', linewidth=1, linestyle='--', alpha=0.8)
        
        if us_onset is not None:
            ax.axvline(us_onset, color='black', linewidth=1, linestyle='--', alpha=0.8)
        
        if ar_time is not None:
            ax.axvline(ar_time, color='black', linewidth=1, linestyle='--', alpha=0.8)
        
        # Add thin solid vertical lines for post-AR shuttles (if provided)
        # shuttle_timestamps should be list of lists, one per trial
        # Each shuttle time is relative to AR (AR = 0)
        if shuttle_timestamps is not None and len(shuttle_timestamps) > 0:
            for trial_idx, trial_shuttles in enumerate(shuttle_timestamps):
                if trial_shuttles and len(trial_shuttles) > 0:
                    # Calculate y-position for this trial
                    # Trials are displayed with trial 1 at y=1, trial 2 at y=2, etc.
                    trial_y_center = trial_idx + 1  # 1-indexed
                    
                    # Draw vertical line segment for each shuttle on this trial
                    # Line spans ±0.4 around trial center (total height 0.8 of trial row)
                    for shuttle_time_relative in trial_shuttles:
                        # Draw thin black solid line for this shuttle
                        ax.plot(
                            [shuttle_time_relative, shuttle_time_relative],
                            [trial_y_center - 0.4, trial_y_center + 0.4],
                            color='black',
                            linewidth=0.8,
                            linestyle='-',
                            alpha=0.7,
                            zorder=10  # Draw on top of heatmap
                        )
        
        # Format axis
        if trial_type == 'failed':
            title = f'{mouse_id} - {session} - Failed Trials Heatmap'
            xlabel = 'Time from CS Onset (s)'
        elif trial_type == 'successful_cs':
            title = f'{mouse_id} - {session} - Successful Trials Heatmap (CS-anchored)'
            xlabel = 'Time from CS Onset (s)'
        else:  # successful_ar
            title = f'{mouse_id} - {session} - Successful Trials Heatmap (AR-anchored)'
            xlabel = 'Time from Active Response (s)'
        
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_xlabel(xlabel, fontsize=12)
        ax.set_ylabel('Trial Number', fontsize=12)
        
        # Format X-axis with single decimal
        ax.xaxis.set_major_formatter(FormatStrFormatter('%.1f'))
        
        # UPDATED: Format Y-axis with actual trial numbers if provided
        if trial_indices is not None and len(trial_indices) == n_trials:
            # Create custom y-tick labels showing "serial (#actual)"
            # For example: "1 (#2)", "2 (#6)", "3 (#7)"
            
            # Determine which trials to show based on number of trials
            if n_trials <= 10:
                # Show all trials
                tick_positions = list(range(1, n_trials + 1))
                tick_labels = [f"{i} (#{trial_indices[i-1]+1})" for i in tick_positions]
            else:
                # Show ~10 evenly spaced trials
                step = max(1, n_trials // 10)
                tick_positions = list(range(1, n_trials + 1, step))
                tick_labels = [f"{i} (#{trial_indices[i-1]+1})" for i in tick_positions]
            
            ax.set_yticks(tick_positions)
            ax.set_yticklabels(tick_labels, fontsize=9)
        else:
            # FIXED: Use integer y-axis without decimals
            if n_trials == 1:
                # Special case for single trial - force tick at 1
                ax.set_yticks([1])
                ax.set_yticklabels(['1'])
            else:
                # Use MaxNLocator for multiple trials
                ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True, nbins=min(n_trials, 10)))
        
        ax.tick_params(labelsize=10)
        
        # FIXED: Save to Heatmaps subfolder
        if save and self.output_dir:
            filename = f'{mouse_id}_{session}_{trial_type}_Heatmap'
            filepath = self.output_dir / 'Individual_Plots' / mouse_id / 'Heatmaps' / filename
            filepath.parent.mkdir(parents=True, exist_ok=True)
            self._save_plot(fig, filepath)
        
        return fig, ax
    
    def plot_failed_heatmap(self, snippets, time, mouse_id, session, trial_indices=None, save=True):
        """
        Create heatmap for failed trials.
        UPDATED: Now accepts trial_indices for actual trial numbering.
        
        Args:
            snippets: 2D array (n_trials × n_timepoints)
            time: Time vector
            mouse_id: Mouse ID
            session: Session name
            trial_indices: Array of actual trial numbers (optional)
            save: Whether to save
            
        Returns:
            tuple: (fig, ax)
        """
        return self.plot_heatmap(
            snippets, time, mouse_id, session, 'failed',
            cs_onset=0, cs_offset=15, us_onset=15,
            trial_indices=trial_indices,
            save=save
        )
    
    def plot_successful_cs_heatmap(self, snippets, time, mouse_id, session, trial_indices=None, save=True):
        """
        Create heatmap for successful trials (CS-anchored).
        UPDATED: Now accepts trial_indices for actual trial numbering.
        
        Args:
            snippets: 2D array
            time: Time vector
            mouse_id: Mouse ID
            session: Session name
            trial_indices: Array of actual trial numbers (optional)
            save: Whether to save
            
        Returns:
            tuple: (fig, ax)
        """
        return self.plot_heatmap(
            snippets, time, mouse_id, session, 'successful_cs',
            cs_onset=0, cs_offset=5,
            trial_indices=trial_indices,
            save=save
        )
    
    def plot_successful_ar_heatmap(self, snippets, time, mouse_id, session, trial_indices=None, shuttle_timestamps=None, save=True):
        """
        Create heatmap for successful trials (AR-anchored).
        UPDATED: Now accepts trial_indices for actual trial numbering.
        UPDATED: Now accepts shuttle_timestamps for post-AR shuttling markers.
        
        Args:
            snippets: 2D array
            time: Time vector (relative to AR at 0)
            mouse_id: Mouse ID
            session: Session name
            trial_indices: Array of actual trial numbers (optional)
            shuttle_timestamps: List of shuttle timestamp lists, one per trial (optional)
            save: Whether to save
            
        Returns:
            tuple: (fig, ax)
        """
        return self.plot_heatmap(
            snippets, time, mouse_id, session, 'successful_ar',
            ar_time=0,  # REVERTED: AR at relative 0
            trial_indices=trial_indices,
            shuttle_timestamps=shuttle_timestamps,
            save=save
        )
    
    def plot_sorted_heatmap(self, snippets, time, sort_metric='peak_time',
                           mouse_id='', session='', trial_type='', save=False):
        """
        Create heatmap with trials sorted by a metric.
        
        Args:
            snippets: 2D array (n_trials × n_timepoints)
            time: Time vector
            sort_metric: How to sort trials ('peak_time', 'peak_amplitude', 'auc')
            mouse_id: Mouse ID
            session: Session name
            trial_type: Trial type name
            save: Whether to save
            
        Returns:
            tuple: (fig, ax, sort_indices)
        """
        n_trials = len(snippets)
        
        # Calculate sorting metric for each trial
        if sort_metric == 'peak_time':
            # Sort by time of peak response
            sort_values = [time[np.argmax(snippet)] for snippet in snippets]
        elif sort_metric == 'peak_amplitude':
            # Sort by peak amplitude
            sort_values = [np.max(snippet) for snippet in snippets]
        elif sort_metric == 'auc':
            # Sort by area under curve
            sort_values = [np.trapz(snippet, time) for snippet in snippets]
        else:
            raise ValueError(f"Unknown sort metric: {sort_metric}")
        
        # Get sort indices
        sort_indices = np.argsort(sort_values)
        
        # Sort snippets
        snippets_sorted = snippets[sort_indices]
        
        # Create heatmap with sorted trials
        fig, ax = self.plot_heatmap(
            snippets_sorted, time, mouse_id, session, trial_type,
            save=False
        )
        
        # Update title to indicate sorting
        old_title = ax.get_title()
        ax.set_title(f'{old_title} (sorted by {sort_metric})')
        
        # FIXED: Save to Heatmaps subfolder
        if save and self.output_dir:
            filename = f'{mouse_id}_{session}_{trial_type}_Heatmap_sorted'
            filepath = self.output_dir / 'Individual_Plots' / mouse_id / 'Heatmaps' / filename
            filepath.parent.mkdir(parents=True, exist_ok=True)
            self._save_plot(fig, filepath)
        
        return fig, ax, sort_indices
    
    def plot_group_heatmap(self, all_snippets, time, group_name, session, 
                          trial_type, trial_info=None, save=True):
        """
        Create heatmap showing all trials from multiple mice.
        UPDATED: Now includes trial history markers and sorting.
        
        Args:
            all_snippets: List of snippet arrays from different mice
            time: Time vector
            group_name: Group name
            session: Session name
            trial_type: 'failed', 'successful_cs', or 'successful_ar'
            trial_info: List of dicts with trial metadata for markers (optional)
            save: Whether to save
            
        Returns:
            tuple: (fig, ax)
        """
        # Concatenate all trials
        all_trials = np.vstack(all_snippets)
        
        # Build trial labels and history from trial_info
        trial_labels = []
        trial_history_markers = []
        
        if trial_info:
            # Build labels in the SAME ORDER as np.vstack(all_snippets) creates rows
            for mouse_info in trial_info:
                mouse_id = mouse_info['mouse_id']
                trial_indices = mouse_info['trial_indices']
                trial_history = mouse_info['trial_history']
                
                # Add labels for this mouse's trials (in order they appear in snippets)
                for trial_idx, history in zip(trial_indices, trial_history):
                    # Label: "C326 (#3)" format
                    actual_trial_num = trial_idx + 1  # Convert to 1-based
                    label = f"{mouse_id} (#{actual_trial_num})"
                    trial_labels.append(label)
                    
                    # Marker: ▯ for post-success, █ for post-failure, nothing for first
                    if history == 'post_success':
                        trial_history_markers.append('▯')
                    elif history == 'post_failure':
                        trial_history_markers.append('█')
                    else:  # first_trial
                        trial_history_markers.append('')
        
        # Verify we have labels for all trials
        n_total_trials = len(all_trials)
        if len(trial_labels) != n_total_trials:
            self.logger.warning(
                f"Trial label mismatch: {len(trial_labels)} labels for {n_total_trials} trials. "
                f"This indicates a bug in group_analyzer trial_info generation."
            )
            
            # Fallback: create basic labels for missing trials  
            while len(trial_labels) < n_total_trials:
                trial_labels.append(f"Unknown Trial {len(trial_labels) + 1}")
                trial_history_markers.append('')
        
        # Calculate signal intensity for sorting
        intensities = self._calculate_signal_intensities(
            all_trials, time, trial_type
        )
        
        # Create TWO versions of the heatmap
        
        # VERSION 1: Sorted by intensity (high to low) with markers
        fig1, ax1 = self._create_sorted_group_heatmap(
            all_trials, time, intensities,
            trial_labels, trial_history_markers,
            group_name, session, trial_type,
            sort_mode='intensity'
        )
        
        # VERSION 2: Grouped by history, then sorted by intensity within groups
        fig2, ax2 = self._create_sorted_group_heatmap(
            all_trials, time, intensities,
            trial_labels, trial_history_markers,
            group_name, session, trial_type,
            sort_mode='history_then_intensity'
        )
        
        # Save both versions
        if save and self.output_dir:
            base_filename = f'Group_{group_name}_{session}_{trial_type}_Heatmap'
            base_path = self.output_dir / 'Group_Plots' / group_name / 'Heatmaps'
            base_path.mkdir(parents=True, exist_ok=True)
            
            # Save version 1
            filepath1 = base_path / f'{base_filename}_sorted_by_intensity'
            self._save_plot(fig1, filepath1)
            
            # Save version 2
            filepath2 = base_path / f'{base_filename}_grouped_by_history'
            self._save_plot(fig2, filepath2)
        
        # Return version 1 (for backwards compatibility)
        return fig1, ax1
    
    def _calculate_signal_intensities(self, snippets, time, trial_type):
        """
        Calculate signal intensity for each trial for sorting.
        
        Args:
            snippets: 2D array of trials
            time: Time vector
            trial_type: Trial type to determine which window to use
            
        Returns:
            np.array: Intensity value for each trial
        """
        intensities = []
        
        for snippet in snippets:
            if trial_type == 'failed':
                # For failed: use CS window (0 to 15s)
                mask = (time >= 0) & (time < 15)
            elif trial_type == 'successful_cs':
                # For CS-anchored successful: use CS window (0 to 5s)
                mask = (time >= 0) & (time < 5)
            elif trial_type == 'successful_ar':
                # For AR-anchored successful: use AR response window (0 to 5s)
                mask = (time >= 0) & (time < 5)
            elif trial_type == 'successful_tw':
                # For time-warped: use the warped CS region (0 to max time before post-AR)
                # The warped CS occupies 0 to median_cs — use first half of positive time
                pos_times = time[time >= 0]
                if len(pos_times) > 0:
                    mid = pos_times[len(pos_times) // 2]
                    mask = (time >= 0) & (time <= mid)
                else:
                    mask = np.ones(len(time), dtype=bool)
            else:
                # Default: use full window
                mask = np.ones(len(time), dtype=bool)
            
            window_signal = snippet[mask]
            
            # Use maximum value as intensity metric
            intensity = np.max(window_signal) if len(window_signal) > 0 else 0
            intensities.append(intensity)
        
        return np.array(intensities)
    
    def _create_sorted_group_heatmap(self, all_trials, time, intensities,
                                     trial_labels, trial_history_markers,
                                     group_name, session, trial_type,
                                     sort_mode='intensity',
                                     display_name=None,
                                     shuttle_timestamps=None):
        """
        Create a sorted group heatmap with trial history markers.
        Used for both group plots and individual mouse history plots.
        
        Args:
            all_trials: 2D array of trials
            time: Time vector
            intensities: Array of signal intensities
            trial_labels: List of trial labels ("MouseID (#N)")
            trial_history_markers: List of markers (▯, █, or '')
            group_name: Group name (used as display name if display_name not provided)
            session: Session name
            trial_type: Trial type
            sort_mode: 'intensity' or 'history_then_intensity'
            display_name: Optional override for the title prefix (e.g. mouse_id for individual plots)
            shuttle_timestamps: List of shuttle timestamp lists, one per trial (optional).
                                Each entry is a list of relative times (relative to AR=0).
                                Will be reordered to match trial sort order so ticks always
                                follow their trial row.
            
        Returns:
            tuple: (fig, ax)
        """
        n_trials = len(all_trials)
        
        # Sort trials based on mode
        if sort_mode == 'intensity':
            # Simple sort by intensity (high to low)
            sort_indices = np.argsort(intensities)[::-1]
        
        elif sort_mode == 'history_then_intensity':
            # Group by history, then sort within groups
            post_success_indices = [i for i, m in enumerate(trial_history_markers) if m == '▯']
            post_failure_indices = [i for i, m in enumerate(trial_history_markers) if m == '█']
            other_indices = [i for i, m in enumerate(trial_history_markers) if m == '']
            
            # Sort each group by intensity
            post_success_sorted = sorted(post_success_indices, 
                                        key=lambda i: intensities[i], reverse=True)
            post_failure_sorted = sorted(post_failure_indices,
                                        key=lambda i: intensities[i], reverse=True)
            other_sorted = sorted(other_indices,
                                 key=lambda i: intensities[i], reverse=True)
            
            # Combine: post-success, then post-failure, then others
            sort_indices = np.array(post_success_sorted + post_failure_sorted + other_sorted)
        
        else:
            sort_indices = np.arange(n_trials)
        
        # Reorder trial data to match sort order
        sorted_trials = all_trials[sort_indices]
        sorted_labels = [trial_labels[i] if i < len(trial_labels) else '' for i in sort_indices]
        sorted_markers = [trial_history_markers[i] if i < len(trial_history_markers) else '' for i in sort_indices]
        
        # Reorder shuttle timestamps to follow their trial (if provided)
        # This ensures shuttle ticks always sit on the correct trial row after sorting
        sorted_shuttles = None
        if shuttle_timestamps is not None and len(shuttle_timestamps) > 0:
            sorted_shuttles = [shuttle_timestamps[i] for i in sort_indices]
        
        # Create figure
        fig, ax = plt.subplots(figsize=(12, max(6, n_trials * 0.3)))
        
        # Determine color limits
        vmax = np.percentile(np.abs(sorted_trials), 99)
        vmin = -vmax
        norm = TwoSlopeNorm(vmin=vmin, vcenter=0, vmax=vmax)
        
        # Use jet colormap
        cmap = plt.cm.jet
        cmap.set_bad(color='white')
        
        # Plot heatmap
        im = ax.imshow(
            sorted_trials,
            aspect='auto',
            cmap=cmap,
            norm=norm,
            extent=[time[0], time[-1], n_trials + 0.5, 0.5],
            interpolation='nearest'
        )
        
        # Draw shuttle tick marks on their correct (sorted) row
        if sorted_shuttles is not None:
            for row_idx, trial_shuttles in enumerate(sorted_shuttles):
                if trial_shuttles and len(trial_shuttles) > 0:
                    trial_y_center = row_idx + 1  # 1-indexed row position after sorting
                    for shuttle_time in trial_shuttles:
                        ax.plot(
                            [shuttle_time, shuttle_time],
                            [trial_y_center - 0.4, trial_y_center + 0.4],
                            color='black',
                            linewidth=0.8,
                            linestyle='-',
                            alpha=0.7,
                            zorder=10
                        )
        
        # Add colorbar
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('ΔF/F (%)', fontsize=12)
        cbar.ax.text(0.5, 1.05, 'high', transform=cbar.ax.transAxes, 
                    ha='center', va='bottom', fontsize=10)
        cbar.ax.text(0.5, -0.05, 'low', transform=cbar.ax.transAxes, 
                    ha='center', va='top', fontsize=10)
        
        # Add event markers
        if trial_type == 'failed' or trial_type == 'successful_cs':
            ax.axvline(0, color='black', linewidth=1, linestyle='--', alpha=0.8)  # CS onset
        if trial_type == 'failed':
            ax.axvline(15, color='black', linewidth=1, linestyle='--', alpha=0.8)  # US onset
        if trial_type == 'successful_ar':
            ax.axvline(0, color='black', linewidth=1, linestyle='--', alpha=0.8)  # AR
        if trial_type == 'successful_tw':
            ax.axvline(0, color='black', linewidth=1, linestyle='--', alpha=0.8, label='CS Onset')
            # find approximate median_cs from time vector: last time point before post-AR
            # the post-AR region is the last 15 s — so median_cs ≈ time[-1] - 15
            approx_median_cs = time[-1] - 15.0
            if approx_median_cs > 0:
                ax.axvline(approx_median_cs, color='white', linewidth=1.5,
                           linestyle='--', alpha=0.9)
                # shade the warped CS region
                ax.axvspan(0, approx_median_cs,
                           color='yellow', alpha=0.08, zorder=0)

        # Set title
        n_mice = len(set([label.split(' ')[0] for label in sorted_labels if label]))
        sort_desc = 'by intensity' if sort_mode == 'intensity' else 'by history then intensity'
        title_prefix = display_name if display_name is not None else group_name

        if trial_type == 'failed':
            title_type = 'Failed Trials'
        elif trial_type == 'successful_cs':
            title_type = 'Successful Trials (CS-anchored)'
        elif trial_type == 'successful_tw':
            title_type = 'Successful Trials (Time-Warped)'
        else:
            title_type = 'Successful Trials (AR-anchored)'
        
        # Individual mouse plot: omit "n=X mice" count
        if display_name is not None:
            ax.set_title(
                f'{title_prefix} - {session} - {title_type}\n'
                f'Individual Heatmap ({n_trials} trials) - Sorted {sort_desc}',
                fontsize=14,
                fontweight='bold'
            )
        else:
            ax.set_title(
                f'{title_prefix} - {session} - {title_type}\n'
                f'Group Heatmap (n={n_mice} mice, {n_trials} trials) - Sorted {sort_desc}',
                fontsize=14,
                fontweight='bold'
            )
        
        # Set axis labels
        if trial_type == 'successful_ar':
            ax.set_xlabel('Time from Active Response (s)', fontsize=12)
        elif trial_type == 'successful_tw':
            ax.set_xlabel('Time from CS Onset (s)  [CS period time-warped]', fontsize=12)
        else:
            ax.set_xlabel('Time from CS Onset (s)', fontsize=12)
        
        ax.set_ylabel('Trial', fontsize=12)
        
        # Add y-tick labels with markers and trial info
        # Always show EVERY trial label - figure height scales with n_trials so there is room
        if sorted_labels:
            tick_positions = list(range(1, n_trials + 1))
            tick_labels_with_markers = [
                f"{sorted_markers[i-1]} {sorted_labels[i-1]}" if sorted_labels[i-1] else str(i)
                for i in tick_positions
            ]
            
            ax.set_yticks(tick_positions)
            ax.set_yticklabels(tick_labels_with_markers, fontsize=8)
        
        ax.tick_params(labelsize=10)
        ax.xaxis.set_major_formatter(FormatStrFormatter('%.1f'))
        
        plt.tight_layout()
        
        return fig, ax
    
    def _determine_trial_history_for_individual(self, trial_indices, trial_classifications):
        """
        Determine trial history for individual mouse heatmaps.
        Handles both dict and string classification formats.
        
        Args:
            trial_indices: Array/list of 0-based trial indices for THESE trials only
            trial_classifications: Full list of ALL trial classifications (dicts or strings)
            
        Returns:
            list: History for each trial ('post_failure', 'post_success', 'first_trial')
        """
        history = []
        for idx in trial_indices:
            if idx == 0:
                history.append('first_trial')
            else:
                prev = trial_classifications[idx - 1]
                if isinstance(prev, dict):
                    prev_type = prev.get('type', '')
                else:
                    prev_type = str(prev)
                if prev_type == 'failed':
                    history.append('post_failure')
                else:
                    history.append('post_success')
        return history

    def plot_individual_heatmap_with_history(self, snippets, time, mouse_id, session,
                                              trial_type, trial_indices,
                                              trial_classifications,
                                              shuttle_timestamps=None,
                                              save=True):
        """
        Create two history-sorted heatmaps for an individual mouse.
        Exactly mirrors the group heatmap approach:
          - Version 1: sorted by intensity (high to low)
          - Version 2: grouped by history (post-success → post-failure → first),
                       then sorted by intensity within each group
        
        Shuttle ticks move with their trial row during sorting — ticks are always
        attached to the correct trial regardless of sort order.
        
        Y-axis labels: '▯ C354 (#3)' = after a successful trial
                       '█ C354 (#5)' = after a failed trial
                       '  C354 (#1)' = first trial of session (no marker)
        
        Saves both versions to:
          Individual_Plots/<mouse_id>/Heatmaps/<mouse_id>_<session>_<trial_type>_Heatmap_sorted_by_intensity
          Individual_Plots/<mouse_id>/Heatmaps/<mouse_id>_<session>_<trial_type>_Heatmap_grouped_by_history
        
        Args:
            snippets: 2D array (n_trials × n_timepoints)
            time: Time vector
            mouse_id: Mouse ID string
            session: Session name
            trial_type: 'failed', 'successful_cs', or 'successful_ar'
            trial_indices: Array/list of 0-based trial indices for THESE trials
            trial_classifications: Full list of ALL trial classifications (dicts or strings)
            shuttle_timestamps: List of shuttle timestamp lists, one per trial (optional).
                                Each entry is a list of relative times (relative to AR=0).
                                Ticks follow their trial row during sorting.
            save: Whether to save plots
            
        Returns:
            tuple: (fig1, ax1) — the intensity-sorted version
        """
        n_trials = len(snippets)
        if n_trials == 0:
            return None, None

        # Determine history for each trial
        history = self._determine_trial_history_for_individual(
            trial_indices, trial_classifications
        )

        # Build labels and markers in the same order as snippets rows
        trial_labels = []
        trial_history_markers = []
        for trial_idx, hist in zip(trial_indices, history):
            actual_trial_num = int(trial_idx) + 1  # 0-based → 1-based
            trial_labels.append(f"{mouse_id} (#{actual_trial_num})")
            if hist == 'post_success':
                trial_history_markers.append('▯')
            elif hist == 'post_failure':
                trial_history_markers.append('█')
            else:  # first_trial
                trial_history_markers.append('')

        # Calculate signal intensities for sorting
        intensities = self._calculate_signal_intensities(snippets, time, trial_type)

        # Version 1: sorted by intensity (high to low)
        fig1, ax1 = self._create_sorted_group_heatmap(
            snippets, time, intensities,
            trial_labels, trial_history_markers,
            mouse_id, session, trial_type,
            sort_mode='intensity',
            display_name=mouse_id,
            shuttle_timestamps=shuttle_timestamps
        )

        # Version 2: grouped by history, then sorted by intensity within groups
        fig2, ax2 = self._create_sorted_group_heatmap(
            snippets, time, intensities,
            trial_labels, trial_history_markers,
            mouse_id, session, trial_type,
            sort_mode='history_then_intensity',
            display_name=mouse_id,
            shuttle_timestamps=shuttle_timestamps
        )

        # Save both versions
        if save and self.output_dir:
            base_filename = f'{mouse_id}_{session}_{trial_type}_Heatmap'
            base_path = self.output_dir / 'Individual_Plots' / mouse_id / 'Heatmaps'
            base_path.mkdir(parents=True, exist_ok=True)

            filepath1 = base_path / f'{base_filename}_sorted_by_intensity'
            self._save_plot(fig1, filepath1)

            filepath2 = base_path / f'{base_filename}_grouped_by_history'
            self._save_plot(fig2, filepath2)

        return fig1, ax1

    def plot_comparison_heatmap(self, snippets_dict, time_dict, title, save_path=None):
        """
        Plot multiple heatmaps side-by-side for comparison.
        
        Args:
            snippets_dict: Dict of {condition_name: snippets_array}
            time_dict: Dict of {condition_name: time_vector}
            title: Overall plot title
            save_path: Path to save figure (optional)
            
        Returns:
            tuple: (fig, axes)
        """
        n_conditions = len(snippets_dict)
        
        fig, axes = plt.subplots(
            1, n_conditions,
            figsize=(6 * n_conditions, 6),
            sharey=True
        )
        
        if n_conditions == 1:
            axes = [axes]
        
        # Determine common color limits
        all_snippets = np.vstack(list(snippets_dict.values()))
        vmax = np.percentile(np.abs(all_snippets), 99)
        vmin = -vmax
        norm = TwoSlopeNorm(vmin=vmin, vcenter=0, vmax=vmax)
        
        # FIXED: Create Blue → Green → Red colormap
        colors = ['#0000FF', '#00FF00', '#FF0000']
        cmap = LinearSegmentedColormap.from_list('blue_green_red', colors, N=256)
        
        for ax, (condition, snippets) in zip(axes, snippets_dict.items()):
            time = time_dict[condition]
            n_trials = len(snippets)
            
            # Plot heatmap
            im = ax.imshow(
                snippets,
                aspect='auto',
                cmap=cmap,  # FIXED: Blue-Green-Red colormap
                norm=norm,
                extent=[time[0], time[-1], n_trials + 0.5, 0.5],
                interpolation='nearest'
            )
            
            ax.set_title(f'{condition} (n={n_trials})', fontsize=12)
            ax.set_xlabel('Time (s)', fontsize=10)
            ax.xaxis.set_major_formatter(FormatStrFormatter('%.1f'))
            ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True, nbins=min(n_trials, 10)))
        
        axes[0].set_ylabel('Trial Number', fontsize=10)
        
        # Add colorbar
        cbar = fig.colorbar(im, ax=axes)
        cbar.set_label('ΔF/F (%)', fontsize=10)
        
        fig.suptitle(title, fontsize=14, fontweight='bold')
        fig.tight_layout()
        
        # Save
        if save_path:
            save_path = Path(save_path)
            # Remove extension if present (handle dots in filename correctly)
            if save_path.suffix in ['.png', '.pdf', '.jpg', '.jpeg']:
                save_path = Path(str(save_path)[:-len(save_path.suffix)])
            self._save_plot(fig, save_path)
        
        return fig, axes
    # ── Time-warped heatmap (individual mouse) ───────────────────────────────

    def plot_individual_heatmap_timewarped(self, snippets, time,
                                            mouse_id, session,
                                            global_median_cs,
                                            trial_indices=None,
                                            trial_classifications=None,
                                            save=True):
        """
        Heatmap for individual mouse successful trials using time-warped snippets.
        Each row = one trial; CS region is warped to global_median_cs.
        Two versions saved: sorted by intensity + grouped by history.

        Args:
            snippets          : 2-D array (n_trials × n_timepoints), already warped
            time              : unified time vector from rewarp
            mouse_id          : str
            session           : str
            global_median_cs  : float — x-position of AR line
            trial_indices     : list of 0-based original trial indices
            trial_classifications: full list of all trial classifications
            save              : bool

        Returns:
            tuple: (fig1, ax1)  — intensity-sorted version
        """
        n_trials = len(snippets)
        if n_trials == 0:
            return None, None

        # Build labels and history markers
        trial_labels          = []
        trial_history_markers = []

        if trial_indices is not None and trial_classifications is not None:
            history = self._determine_trial_history_for_individual(
                trial_indices, trial_classifications
            )
            for trial_idx, hist in zip(trial_indices, history):
                trial_labels.append(f"{mouse_id} (#{int(trial_idx)+1})")
                trial_history_markers.append(
                    '▯' if hist == 'post_success'
                    else ('█' if hist == 'post_failure' else '')
                )
        else:
            for i in range(n_trials):
                trial_labels.append(f"{mouse_id} (#{i+1})")
                trial_history_markers.append('')

        intensities = self._calculate_signal_intensities(
            snippets, time, 'successful_tw'
        )

        fig1, ax1 = self._create_sorted_group_heatmap(
            snippets, time, intensities,
            trial_labels, trial_history_markers,
            mouse_id, session, 'successful_tw',
            sort_mode='intensity',
            display_name=mouse_id
        )

        fig2, ax2 = self._create_sorted_group_heatmap(
            snippets, time, intensities,
            trial_labels, trial_history_markers,
            mouse_id, session, 'successful_tw',
            sort_mode='history_then_intensity',
            display_name=mouse_id
        )

        if save and self.output_dir:
            base = (self.output_dir / 'Individual_Plots'
                    / mouse_id / 'Heatmaps')
            base.mkdir(parents=True, exist_ok=True)
            stem = f'{mouse_id}_{session}_successful_tw_Heatmap'
            self._save_plot(fig1, base / f'{stem}_sorted_by_intensity')
            self._save_plot(fig2, base / f'{stem}_grouped_by_history')

        return fig1, ax1

    # ── Group heatmap: time-warped overall (pooled sessions) ─────────────────

    def plot_group_heatmap_overall_timewarped(self, snippets_list, time,
                                               global_median_cs,
                                               group_name, context_label,
                                               trial_info=None, save=True):
        """
        Group heatmap for successful trials pooled from multiple sessions,
        all rewarped to global_median_cs.

        Args:
            snippets_list    : list of 2-D arrays, one per mouse (already rewarped)
            time             : unified time vector
            global_median_cs : float — AR x-position
            group_name       : str
            context_label    : str  e.g. 'SAA_Overall'
            trial_info       : list of dicts (optional, for history markers)
            save             : bool

        Returns:
            tuple: (fig1, ax1)
        """
        all_trials            = np.vstack(snippets_list)
        trial_labels          = []
        trial_history_markers = []

        if trial_info:
            for mouse_info in trial_info:
                mid    = mouse_info['mouse_id']
                tidxs  = mouse_info['trial_indices']
                thist  = mouse_info['trial_history']
                for trial_idx, hist in zip(tidxs, thist):
                    trial_labels.append(f"{mid} (#{int(trial_idx)+1})")
                    trial_history_markers.append(
                        '▯' if hist == 'post_success'
                        else ('█' if hist == 'post_failure' else '')
                    )
        else:
            for i in range(len(all_trials)):
                trial_labels.append(f"Trial {i+1}")
                trial_history_markers.append('')

        # Pad if needed
        while len(trial_labels) < len(all_trials):
            trial_labels.append(f"Trial {len(trial_labels)+1}")
            trial_history_markers.append('')

        intensities = self._calculate_signal_intensities(
            all_trials, time, 'successful_tw'
        )

        fig1, ax1 = self._create_sorted_group_heatmap(
            all_trials, time, intensities,
            trial_labels, trial_history_markers,
            group_name, context_label, 'successful_tw',
            sort_mode='intensity'
        )

        fig2, ax2 = self._create_sorted_group_heatmap(
            all_trials, time, intensities,
            trial_labels, trial_history_markers,
            group_name, context_label, 'successful_tw',
            sort_mode='history_then_intensity'
        )

        if save and self.output_dir:
            base = (self.output_dir / 'Group_Plots'
                    / group_name / 'Heatmaps')
            base.mkdir(parents=True, exist_ok=True)
            stem = f'Group_{group_name}_{context_label}_successful_tw_Heatmap'
            self._save_plot(fig1, base / f'{stem}_sorted_by_intensity')
            self._save_plot(fig2, base / f'{stem}_grouped_by_history')

        return fig1, ax1

    # ── Group heatmap: failed overall (pooled sessions, no warping) ───────────

    def plot_group_heatmap_overall_failed(self, snippets_list, time,
                                           group_name, context_label,
                                           trial_info=None, save=True):
        """
        Group heatmap for failed trials pooled from multiple sessions.
        No time warping — standard CS-anchored axis.

        Args:
            snippets_list  : list of 2-D arrays, one per mouse
            time           : CS-anchored time vector
            group_name     : str
            context_label  : str  e.g. 'SAA_Overall'
            trial_info     : list of dicts (optional)
            save           : bool

        Returns:
            tuple: (fig1, ax1)
        """
        all_trials            = np.vstack(snippets_list)
        trial_labels          = []
        trial_history_markers = []

        if trial_info:
            for mouse_info in trial_info:
                mid   = mouse_info['mouse_id']
                tidxs = mouse_info['trial_indices']
                thist = mouse_info['trial_history']
                for trial_idx, hist in zip(tidxs, thist):
                    trial_labels.append(f"{mid} (#{int(trial_idx)+1})")
                    trial_history_markers.append(
                        '▯' if hist == 'post_success'
                        else ('█' if hist == 'post_failure' else '')
                    )
        else:
            for i in range(len(all_trials)):
                trial_labels.append(f"Trial {i+1}")
                trial_history_markers.append('')

        while len(trial_labels) < len(all_trials):
            trial_labels.append(f"Trial {len(trial_labels)+1}")
            trial_history_markers.append('')

        intensities = self._calculate_signal_intensities(
            all_trials, time, 'failed'
        )

        fig1, ax1 = self._create_sorted_group_heatmap(
            all_trials, time, intensities,
            trial_labels, trial_history_markers,
            group_name, context_label, 'failed',
            sort_mode='intensity'
        )

        fig2, ax2 = self._create_sorted_group_heatmap(
            all_trials, time, intensities,
            trial_labels, trial_history_markers,
            group_name, context_label, 'failed',
            sort_mode='history_then_intensity'
        )

        if save and self.output_dir:
            base = (self.output_dir / 'Group_Plots'
                    / group_name / 'Heatmaps')
            base.mkdir(parents=True, exist_ok=True)
            stem = f'Group_{group_name}_{context_label}_failed_Heatmap'
            self._save_plot(fig1, base / f'{stem}_sorted_by_intensity')
            self._save_plot(fig2, base / f'{stem}_grouped_by_history')

        return fig1, ax1