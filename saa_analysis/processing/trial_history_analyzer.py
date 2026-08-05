"""
Trial History Analyzer for SAA experiments
Analyzes how recent trial history (failures) predicts neural activity in subsequent trials

Professor's Hypothesis:
- Recent failures → Stronger neural activity → Better avoidance
- Animals use recent experience to adjust behavior
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import FormatStrFormatter
from pathlib import Path
import pandas as pd
import logging
from scipy import stats

from ..visualization.plot_styles import PlotStyles


class TrialHistoryAnalyzer:
    """
    Analyze relationship between trial history and neural activity intensity.
    Tests hypothesis that recent failures predict stronger neural responses.
    """
    
    def __init__(self, output_dir=None):
        """
        Initialize trial history analyzer.
        
        Args:
            output_dir: Directory to save analysis outputs
        """
        self.output_dir = Path(output_dir) if output_dir else None
        self.logger = logging.getLogger(self.__class__.__name__)
        PlotStyles.setup_plot_style()
    
    def calculate_intensity(self, snippets, time, window_start=-1.0, window_end=2.0):
        """
        Calculate neural activity intensity around AR for each trial.
        
        Uses mean ΔF/F in specified window as intensity metric.
        
        Args:
            snippets: 2D array (n_trials × n_timepoints)
            time: Time vector (relative to AR at t=0)
            window_start: Start of intensity window (default: -1s)
            window_end: End of intensity window (default: +2s)
            
        Returns:
            numpy.ndarray: Intensity value for each trial
        """
        # Find time window indices
        window_mask = (time >= window_start) & (time <= window_end)
        
        # Calculate mean ΔF/F in window for each trial
        intensities = np.mean(snippets[:, window_mask], axis=1)
        
        self.logger.debug(
            f"Calculated intensity for {len(intensities)} trials "
            f"(window: {window_start}s to {window_end}s)"
        )
        
        return intensities
    
    def determine_trial_history(self, trial_indices, trial_classifications):
        """
        Determine what happened in the trial before each successful trial.
        
        Args:
            trial_indices: Array of trial indices for successful_ar trials (0-based)
            trial_classifications: Array of all trial outcomes ('failed' or 'successful')
            
        Returns:
            list: History for each trial ('post_failure', 'post_success', 'first_trial')
        """
        history = []
        
        for idx in trial_indices:
            if idx == 0:
                # First trial - no history
                history.append('first_trial')
            else:
                # Check previous trial outcome
                # trial_classifications may be list of dicts {'type': 'failed'/'successful', ...}
                prev_outcome = trial_classifications[idx - 1]
                if isinstance(prev_outcome, dict):
                    prev_outcome = prev_outcome.get('type', '')
                if prev_outcome == 'failed':
                    history.append('post_failure')
                else:
                    history.append('post_success')
        
        self.logger.debug(
            f"Trial history: "
            f"{history.count('post_failure')} post-failure, "
            f"{history.count('post_success')} post-success, "
            f"{history.count('first_trial')} first"
        )
        
        return history
    
    def analyze_single_mouse(self, snippets, time, trial_indices, trial_classifications,
                            mouse_id, session, save=True):
        """
        Analyze trial history effects for a single mouse.
        
        Args:
            snippets: 2D array of successful_ar trials (n_trials × n_timepoints)
            time: Time vector (relative to AR at t=0)
            trial_indices: Array of actual trial numbers (0-based)
            trial_classifications: Array of all trial outcomes
            mouse_id: Mouse ID
            session: Session name
            save: Whether to save plots
            
        Returns:
            dict: Analysis results {
                'intensities': array,
                'history': list,
                'sorted_indices': array,
                'stats': dict
            }
        """
        self.logger.info(f"Analyzing trial history for {mouse_id} - {session}")
        
        # Calculate intensity for each trial
        intensities = self.calculate_intensity(snippets, time)
        
        # Determine trial history
        history = self.determine_trial_history(trial_indices, trial_classifications)
        
        # Sort by intensity (low to high)
        sorted_indices = np.argsort(intensities)
        
        # Calculate statistics
        stats_dict = self._calculate_statistics(intensities, history)
        
        # Generate visualizations
        if save and self.output_dir:
            self._plot_sorted_heatmap(
                snippets, time, intensities, history, sorted_indices,
                mouse_id, session
            )
            
            self._plot_intensity_comparison(
                intensities, history, stats_dict,
                mouse_id, session
            )
            
            self._plot_session_trajectory(
                intensities, history, trial_indices,
                mouse_id, session
            )
            
            self._save_statistics(
                intensities, history, trial_indices, stats_dict,
                mouse_id, session
            )
        
        return {
            'intensities': intensities,
            'history': history,
            'sorted_indices': sorted_indices,
            'stats': stats_dict
        }
    
    def _calculate_statistics(self, intensities, history):
        """Calculate statistics comparing post-failure vs post-success trials."""
        # Separate by history
        post_failure_mask = np.array(history) == 'post_failure'
        post_success_mask = np.array(history) == 'post_success'
        
        if not np.any(post_failure_mask) or not np.any(post_success_mask):
            self.logger.warning("Insufficient data for statistical comparison")
            return {
                'mean_post_failure': np.nan,
                'mean_post_success': np.nan,
                'sem_post_failure': np.nan,
                'sem_post_success': np.nan,
                'n_post_failure': 0,
                'n_post_success': 0,
                'p_value': np.nan,
                'effect_size': np.nan
            }
        
        post_failure_intensities = intensities[post_failure_mask]
        post_success_intensities = intensities[post_success_mask]
        
        # T-test
        t_stat, p_value = stats.ttest_ind(post_failure_intensities, post_success_intensities)
        
        # Effect size (Cohen's d)
        pooled_std = np.sqrt(
            (np.var(post_failure_intensities) + np.var(post_success_intensities)) / 2
        )
        cohens_d = (np.mean(post_failure_intensities) - np.mean(post_success_intensities)) / pooled_std
        
        return {
            'mean_post_failure': np.mean(post_failure_intensities),
            'mean_post_success': np.mean(post_success_intensities),
            'sem_post_failure': stats.sem(post_failure_intensities),
            'sem_post_success': stats.sem(post_success_intensities),
            'n_post_failure': len(post_failure_intensities),
            'n_post_success': len(post_success_intensities),
            't_statistic': t_stat,
            'p_value': p_value,
            'cohens_d': cohens_d
        }
    
    def _plot_sorted_heatmap(self, snippets, time, intensities, history, 
                            sorted_indices, mouse_id, session):
        """
        Create sorted heatmap with trial history markers.
        
        Trials sorted by intensity (low → high), with colored left margin
        showing previous trial outcome.
        """
        n_trials = len(snippets)
        
        # Sort snippets by intensity
        sorted_snippets = snippets[sorted_indices]
        sorted_history = [history[i] for i in sorted_indices]
        sorted_intensities = intensities[sorted_indices]
        
        # Create figure with extra space for history markers
        fig, (ax_hist, ax_heat) = plt.subplots(
            1, 2,
            figsize=(12, 6),
            gridspec_kw={'width_ratios': [0.5, 10], 'wspace': 0.02}
        )
        
        # Plot heatmap
        vmax = np.percentile(np.abs(sorted_snippets), 99)
        vmin = -vmax
        
        from matplotlib.colors import TwoSlopeNorm
        norm = TwoSlopeNorm(vmin=vmin, vcenter=0, vmax=vmax)
        
        im = ax_heat.imshow(
            sorted_snippets,
            aspect='auto',
            cmap='jet',
            norm=norm,
            extent=[time[0], time[-1], n_trials + 0.5, 0.5],
            interpolation='nearest'
        )
        
        # Add AR marker
        ax_heat.axvline(0, color='black', linewidth=2, linestyle='--', alpha=0.8)
        
        # Format heatmap
        ax_heat.set_xlabel('Time from Active Response (s)', fontsize=12)
        ax_heat.set_ylabel('Trial (sorted by intensity)', fontsize=12)
        ax_heat.set_title(
            f'{mouse_id} - {session} - Successful Trials\n'
            f'Sorted by Neural Activity Intensity',
            fontsize=14, fontweight='bold'
        )
        ax_heat.xaxis.set_major_formatter(FormatStrFormatter('%.1f'))
        ax_heat.yaxis.set_major_locator(plt.MaxNLocator(integer=True, nbins=10))
        
        # Colorbar
        cbar = plt.colorbar(im, ax=ax_heat)
        cbar.set_label('ΔF/F (%)', fontsize=12)
        
        # Plot history markers in left panel
        ax_hist.set_xlim(0, 1)
        ax_hist.set_ylim(0.5, n_trials + 0.5)
        
        history_colors = {
            'post_failure': '#FF4444',    # Red
            'post_success': '#44DD44',    # Green
            'first_trial': '#AAAAAA'      # Gray
        }
        
        for i, hist in enumerate(sorted_history):
            y_pos = n_trials - i  # Reverse to match heatmap orientation
            color = history_colors[hist]
            ax_hist.add_patch(Rectangle((0, y_pos - 0.4), 1, 0.8, 
                                       facecolor=color, edgecolor='none'))
        
        # Format history panel
        ax_hist.set_xlim(0, 1)
        ax_hist.set_ylim(0.5, n_trials + 0.5)
        ax_hist.set_xticks([])
        ax_hist.set_yticks([])
        ax_hist.set_ylabel('Previous Trial', fontsize=10, rotation=0, ha='right', va='center')
        ax_hist.spines['top'].set_visible(False)
        ax_hist.spines['right'].set_visible(False)
        ax_hist.spines['bottom'].set_visible(False)
        ax_hist.spines['left'].set_visible(False)
        
        # Add legend
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor='#FF4444', label='After Failed Trial'),
            Patch(facecolor='#44DD44', label='After Successful Trial'),
            Patch(facecolor='#AAAAAA', label='First Trial')
        ]
        ax_heat.legend(handles=legend_elements, loc='upper right', fontsize=9)
        
        # Add intensity annotation
        ax_heat.text(
            0.02, 0.98,
            f'Intensity Range:\n{sorted_intensities[0]:.2f} to {sorted_intensities[-1]:.2f} %',
            transform=ax_heat.transAxes,
            fontsize=9,
            verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8)
        )
        
        fig.tight_layout()
        
        # Save
        if self.output_dir:
            filepath = (
                self.output_dir / 'Individual_Plots' / mouse_id / 
                'History_Analysis' / f'{mouse_id}_{session}_sorted_heatmap'
            )
            filepath.parent.mkdir(parents=True, exist_ok=True)
            
            fig.savefig(str(filepath) + '.png', dpi=300, bbox_inches='tight')
            fig.savefig(str(filepath) + '.pdf', dpi=300, bbox_inches='tight')
            plt.close(fig)
            
            self.logger.debug(f"Saved sorted heatmap: {filepath.name}")
    
    def _plot_intensity_comparison(self, intensities, history, stats_dict, 
                                   mouse_id, session):
        """
        Create bar plot comparing intensity after failures vs successes.
        """
        fig, ax = plt.subplots(figsize=(6, 6))
        
        # Prepare data
        categories = ['After\nFailure', 'After\nSuccess']
        means = [stats_dict['mean_post_failure'], stats_dict['mean_post_success']]
        sems = [stats_dict['sem_post_failure'], stats_dict['sem_post_success']]
        ns = [stats_dict['n_post_failure'], stats_dict['n_post_success']]
        colors = ['#FF4444', '#44DD44']
        
        # Create bars
        x_pos = np.arange(len(categories))
        bars = ax.bar(x_pos, means, yerr=sems, capsize=10, 
                     color=colors, edgecolor='black', linewidth=1.5, alpha=0.7)
        
        # Add n values on bars
        for i, (bar, n) in enumerate(zip(bars, ns)):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, height + sems[i] + 0.1,
                   f'n={n}', ha='center', va='bottom', fontsize=10, fontweight='bold')
        
        # Format
        ax.set_ylabel('Neural Activity Intensity\n(Mean ΔF/F near AR, %)', fontsize=12)
        ax.set_xlabel('Previous Trial Outcome', fontsize=12)
        ax.set_title(
            f'{mouse_id} - {session}\n'
            f'Neural Activity vs Trial History',
            fontsize=14, fontweight='bold'
        )
        ax.set_xticks(x_pos)
        ax.set_xticklabels(categories, fontsize=11)
        ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
        ax.grid(axis='y', alpha=0.3)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
        # Add statistics annotation
        p_value = stats_dict['p_value']
        cohens_d = stats_dict['cohens_d']
        
        if not np.isnan(p_value):
            # Determine significance stars
            if p_value < 0.001:
                sig_stars = '***'
            elif p_value < 0.01:
                sig_stars = '**'
            elif p_value < 0.05:
                sig_stars = '*'
            else:
                sig_stars = 'n.s.'
            
            # Add significance bar
            y_max = max(means) + max(sems) + 0.3
            ax.plot([0, 1], [y_max, y_max], 'k-', linewidth=1.5)
            ax.text(0.5, y_max + 0.1, sig_stars, ha='center', va='bottom', 
                   fontsize=14, fontweight='bold')
            
            # Add p-value and effect size
            ax.text(
                0.98, 0.02,
                f'p = {p_value:.4f}\n'
                f"Cohen's d = {cohens_d:.2f}",
                transform=ax.transAxes,
                fontsize=10,
                verticalalignment='bottom',
                horizontalalignment='right',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8)
            )
        
        fig.tight_layout()
        
        # Save
        if self.output_dir:
            filepath = (
                self.output_dir / 'Individual_Plots' / mouse_id / 
                'History_Analysis' / f'{mouse_id}_{session}_intensity_comparison'
            )
            filepath.parent.mkdir(parents=True, exist_ok=True)
            
            fig.savefig(str(filepath) + '.png', dpi=300, bbox_inches='tight')
            fig.savefig(str(filepath) + '.pdf', dpi=300, bbox_inches='tight')
            plt.close(fig)
            
            self.logger.debug(f"Saved intensity comparison: {filepath.name}")
    
    def _plot_session_trajectory(self, intensities, history, trial_indices,
                                mouse_id, session):
        """
        Create line plot showing intensity trajectory across session.
        """
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Plot intensity trajectory
        ax.plot(range(1, len(intensities) + 1), intensities, 
               'o-', color='black', linewidth=2, markersize=8, 
               label='Neural Intensity', zorder=3)
        
        # Color markers by history
        history_colors = {
            'post_failure': '#FF4444',
            'post_success': '#44DD44',
            'first_trial': '#AAAAAA'
        }
        
        for i, (intensity, hist) in enumerate(zip(intensities, history)):
            ax.plot(i + 1, intensity, 'o', 
                   color=history_colors[hist], 
                   markersize=12, zorder=4, 
                   markeredgecolor='black', markeredgewidth=1.5)
        
        # Format
        ax.set_xlabel('Successful Trial Number (in session)', fontsize=12)
        ax.set_ylabel('Neural Activity Intensity (% ΔF/F)', fontsize=12)
        ax.set_title(
            f'{mouse_id} - {session}\n'
            f'Trial-by-Trial Neural Activity Trajectory',
            fontsize=14, fontweight='bold'
        )
        ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
        ax.grid(True, alpha=0.3)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
        # Legend
        from matplotlib.lines import Line2D
        legend_elements = [
            Line2D([0], [0], marker='o', color='w', markerfacecolor='#FF4444', 
                  markersize=10, markeredgecolor='black', label='After Failed Trial'),
            Line2D([0], [0], marker='o', color='w', markerfacecolor='#44DD44', 
                  markersize=10, markeredgecolor='black', label='After Successful Trial'),
            Line2D([0], [0], marker='o', color='w', markerfacecolor='#AAAAAA', 
                  markersize=10, markeredgecolor='black', label='First Trial')
        ]
        ax.legend(handles=legend_elements, loc='best', fontsize=10)
        
        fig.tight_layout()
        
        # Save
        if self.output_dir:
            filepath = (
                self.output_dir / 'Individual_Plots' / mouse_id / 
                'History_Analysis' / f'{mouse_id}_{session}_trajectory'
            )
            filepath.parent.mkdir(parents=True, exist_ok=True)
            
            fig.savefig(str(filepath) + '.png', dpi=300, bbox_inches='tight')
            fig.savefig(str(filepath) + '.pdf', dpi=300, bbox_inches='tight')
            plt.close(fig)
            
            self.logger.debug(f"Saved trajectory plot: {filepath.name}")
    
    def _save_statistics(self, intensities, history, trial_indices, stats_dict,
                        mouse_id, session):
        """
        Save detailed statistics to CSV file.
        """
        # Create trial-by-trial data
        trial_data = pd.DataFrame({
            'Trial_Number': trial_indices + 1,  # Convert to 1-based
            'Intensity': intensities,
            'Previous_Trial': history
        })
        
        # Create summary statistics
        summary_data = pd.DataFrame([{
            'Mouse_ID': mouse_id,
            'Session': session,
            'N_Post_Failure': stats_dict['n_post_failure'],
            'N_Post_Success': stats_dict['n_post_success'],
            'Mean_Post_Failure': stats_dict['mean_post_failure'],
            'Mean_Post_Success': stats_dict['mean_post_success'],
            'SEM_Post_Failure': stats_dict['sem_post_failure'],
            'SEM_Post_Success': stats_dict['sem_post_success'],
            'T_Statistic': stats_dict.get('t_statistic', np.nan),
            'P_Value': stats_dict['p_value'],
            'Cohens_D': stats_dict['cohens_d']
        }])
        
        # Save both files
        if self.output_dir:
            output_path = (
                self.output_dir / 'Individual_Plots' / mouse_id / 'History_Analysis'
            )
            output_path.mkdir(parents=True, exist_ok=True)
            
            # Trial-by-trial data
            trial_file = output_path / f'{mouse_id}_{session}_trial_data.csv'
            trial_data.to_csv(trial_file, index=False)
            
            # Summary statistics
            summary_file = output_path / f'{mouse_id}_{session}_summary_stats.csv'
            summary_data.to_csv(summary_file, index=False)
            
            self.logger.debug(f"Saved statistics: {trial_file.name}, {summary_file.name}")