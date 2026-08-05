"""
PETH (Peri-Event Time Histogram) plotter for SAA fiber photometry
Creates publication-quality PETH plots with mean ± SEM
UPDATED: Added event markers, Y-axis formatting, PDF output
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
from pathlib import Path
import logging

from .plot_styles import PlotStyles


class PETHPlotter:
    """
    Create PETH plots for SAA experiments.
    Handles failed trials (CS-anchored) and successful trials (CS/AR-anchored).
    """
    
    def __init__(self, output_dir=None):
        """
        Initialize PETH plotter.
        
        Args:
            output_dir: Directory to save plots (optional)
        """
        self.output_dir = Path(output_dir) if output_dir else None
        self.logger = logging.getLogger(self.__class__.__name__)
        
        # Setup plotting style
        PlotStyles.setup_plot_style()
    
    def _add_event_markers(self, ax, cs_onset=None, cs_offset=None, us_onset=None, ar_time=None):
        """
        Add event markers with correct colors and styles.
        
        Args:
            ax: Matplotlib axis
            cs_onset: CS onset time (red solid line)
            cs_offset: CS offset time (red dashed line)
            us_onset: US onset time (black solid line)
            ar_time: AR time (green solid line)
        """
        ymin, ymax = ax.get_ylim()
        
        # CS Period (yellow shaded band)
        if cs_onset is not None and cs_offset is not None:
            ax.axvspan(cs_onset, cs_offset, color='#FBF887', alpha=0.3, zorder=0, label='CS Period')
        
        # CS Onset (red solid vertical line)
        if cs_onset is not None:
            ax.axvline(cs_onset, color='#BB1F1F', linewidth=2, linestyle='-', zorder=5, label='CS Onset')
        
        # CS Offset (red dashed vertical line)
        if cs_offset is not None:
            ax.axvline(cs_offset, color='#BB1F1F', linewidth=2, linestyle='--', zorder=5, label='CS Offset')
        
        # US (black solid vertical line)
        if us_onset is not None:
            ax.axvline(us_onset, color='#040404', linewidth=2, linestyle='-', zorder=5, label='US')
        
        # AR/Shuttling (green solid vertical line)
        if ar_time is not None:
            ax.axvline(ar_time, color='#66CC66', linewidth=2, linestyle='-', zorder=5, label='Active Response')
    
    def _format_axis(self, ax, title, xlabel, ylabel='ΔF/F (%)'):
        """
        Format PETH axis with correct styling.
        
        Args:
            ax: Matplotlib axis
            title: Plot title
            xlabel: X-axis label
            ylabel: Y-axis label (default: ΔF/F (%))
        """
        # Set labels
        ax.set_xlabel(xlabel, fontsize=12)
        ax.set_ylabel(ylabel, fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        
        # Format Y-axis to show single decimal place (-1.0, 0.0, 1.0, 2.0)
        ax.yaxis.set_major_formatter(FormatStrFormatter('%.1f'))
        
        # Format X-axis to show single decimal place
        ax.xaxis.set_major_formatter(FormatStrFormatter('%.1f'))
        
        # Grid
        ax.grid(False)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
    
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
    
    def plot_failed_trials(self, snippets, time, mouse_id, session, save=True):
        """
        Plot PETH for failed trials (CS-anchored, full 15s CS duration).
        
        Args:
            snippets: 2D array (n_trials × n_timepoints)
            time: Time vector (relative to CS onset at t=0)
            mouse_id: Mouse ID for title/filename
            session: Session name (e.g., 'SAA1')
            save: Whether to save plot
            
        Returns:
            tuple: (fig, ax)
        """
        n_trials = len(snippets)
        
        # Calculate mean and SEM
        mean = np.mean(snippets, axis=0)
        sem = np.std(snippets, axis=0) / np.sqrt(n_trials)
        
        # Create figure
        fig, ax = plt.subplots(figsize=(8, 6))
        
        # REVERTED: Plot mean with GRAY SEM shading (professor wants it back!)
        ax.plot(time, mean, 'k-', linewidth=2, label=f'Mean ± SEM (n={n_trials})', zorder=10)
        ax.fill_between(time, mean - sem, mean + sem, color='gray', alpha=0.3, zorder=5)
        
        # Add event markers
        self._add_event_markers(ax, cs_onset=0, cs_offset=15, us_onset=15)
        
        # Format axis
        self._format_axis(
            ax,
            title=f'{mouse_id} - {session} - Failed Trials',
            xlabel='Time from CS Onset (s)'
        )
        
        # FIXED: Add legend to the RIGHT of plot area (outside axes)
        ax.legend(loc='center left', bbox_to_anchor=(1.02, 0.5), fontsize=10, frameon=False)
        
        # FIXED: Save to PETH subfolder
        if save and self.output_dir:
            filename = f'{mouse_id}_{session}_Failed_PETH'
            filepath = self.output_dir / 'Individual_Plots' / mouse_id / 'PETH' / filename
            filepath.parent.mkdir(parents=True, exist_ok=True)
            self._save_plot(fig, filepath)
        
        return fig, ax
    
    def plot_successful_cs_anchored(self, snippets, time, mouse_id, session, save=True):
        """
        Plot PETH for successful trials (CS-anchored, 0-5s only).
        
        Args:
            snippets: 2D array (n_trials × n_timepoints)
            time: Time vector (relative to CS onset at t=0)
            mouse_id: Mouse ID
            session: Session name
            save: Whether to save plot
            
        Returns:
            tuple: (fig, ax)
        """
        n_trials = len(snippets)
        
        # Calculate mean and SEM
        mean = np.mean(snippets, axis=0)
        sem = np.std(snippets, axis=0) / np.sqrt(n_trials)
        
        # Create figure
        fig, ax = plt.subplots(figsize=(8, 6))
        
        # REVERTED: Plot mean with GRAY SEM shading (professor wants it back!)
        ax.plot(time, mean, 'k-', linewidth=2, label=f'Mean ± SEM (n={n_trials})', zorder=10)
        ax.fill_between(time, mean - sem, mean + sem, color='gray', alpha=0.3, zorder=5)
        
        # Add event markers (CS onset to offset only, no US for successful)
        self._add_event_markers(ax, cs_onset=0, cs_offset=5)
        
        # Format axis
        self._format_axis(
            ax,
            title=f'{mouse_id} - {session} - Successful Trials (CS-anchored)',
            xlabel='Time from CS Onset (s)'
        )
        
        # FIXED: Add legend to the RIGHT of plot area (outside axes)
        ax.legend(loc='center left', bbox_to_anchor=(1.02, 0.5), fontsize=10, frameon=False)
        
        # FIXED: Save to PETH subfolder
        if save and self.output_dir:
            filename = f'{mouse_id}_{session}_Successful_CS_PETH'
            filepath = self.output_dir / 'Individual_Plots' / mouse_id / 'PETH' / filename
            filepath.parent.mkdir(parents=True, exist_ok=True)
            self._save_plot(fig, filepath)
        
        return fig, ax
    
    def plot_successful_ar_anchored(self, snippets, time, mouse_id, session, save=True):
        """
        Plot PETH for successful trials (AR-anchored).
        
        Args:
            snippets: 2D array (n_trials × n_timepoints)
            time: Time vector (relative to AR at t=0)
            mouse_id: Mouse ID
            session: Session name
            save: Whether to save plot
            
        Returns:
            tuple: (fig, ax)
        """
        n_trials = len(snippets)
        
        # Calculate mean and SEM
        mean = np.mean(snippets, axis=0)
        sem = np.std(snippets, axis=0) / np.sqrt(n_trials)
        
        # Create figure
        fig, ax = plt.subplots(figsize=(8, 6))
        
        # REVERTED: Plot mean with GRAY SEM shading (professor wants it back!)
        ax.plot(time, mean, 'k-', linewidth=2, label=f'Mean ± SEM (n={n_trials})', zorder=10)
        ax.fill_between(time, mean - sem, mean + sem, color='gray', alpha=0.3, zorder=5)
        
        # Add event marker at AR time (t=0) - REVERTED to relative time
        self._add_event_markers(ax, ar_time=0)
        
        # Format axis
        self._format_axis(
            ax,
            title=f'{mouse_id} - {session} - Successful Trials (AR-anchored)',
            xlabel='Time from Active Response (s)'
        )
        
        # Legend to the RIGHT of plot area
        ax.legend(loc='center left', bbox_to_anchor=(1.02, 0.5), fontsize=10, frameon=False)
        
        # FIXED: Save to PETH subfolder
        if save and self.output_dir:
            filename = f'{mouse_id}_{session}_Successful_AR_PETH'
            filepath = self.output_dir / 'Individual_Plots' / mouse_id / 'PETH' / filename
            filepath.parent.mkdir(parents=True, exist_ok=True)
            self._save_plot(fig, filepath)
        
        return fig, ax
    
    def plot_successful_timewarped(self, snippets, time, median_cs_duration,
                                    mouse_id, session, save=True):
        """
        Plot PETH for successful trials using time-warped snippets.

        Three regions on x-axis (all continuous):
          [-15, 0]               Pre-CS   — real time, shaded lightly
          [0, median_cs]         CS       — WARPED (shaded yellow), all trials same length
          [median_cs, median_cs+15] Post-AR — real time

        CS onset marker at x=0 (red solid).
        AR marker at x=median_cs (green solid).
        Hatched region labelled "Time-warped CS" so readers understand the axis.

        Args:
            snippets           : 2D array (n_trials x n_timepoints)
            time               : unified time vector from extract_successful_timewarped
            median_cs_duration : float — where AR marker sits (seconds)
            mouse_id           : str
            session            : str
            save               : bool

        Returns:
            tuple: (fig, ax)
        """
        n_trials = len(snippets)

        mean = np.mean(snippets, axis=0)
        sem  = np.std(snippets,  axis=0) / np.sqrt(n_trials)

        fig, ax = plt.subplots(figsize=(10, 6))

        # ── shading for warped CS region ──────────────────────────────────
        ax.axvspan(0, median_cs_duration,
                   color='#FBF887', alpha=0.35, zorder=0, label='CS Period (warped)')

        # ── mean ± SEM trace ──────────────────────────────────────────────
        ax.plot(time, mean, 'k-', linewidth=2,
                label=f'Mean ± SEM (n={n_trials})', zorder=10)
        ax.fill_between(time, mean - sem, mean + sem,
                        color='gray', alpha=0.3, zorder=5)

        # ── event markers ─────────────────────────────────────────────────
        ax.axvline(0, color='#BB1F1F', linewidth=2, linestyle='-',
                   zorder=6, label='CS Onset')
        ax.axvline(median_cs_duration, color='#66CC66', linewidth=2,
                   linestyle='-', zorder=6,
                   label=f'Active Response (median={median_cs_duration:.1f}s)')

        # ── warped-region annotation ──────────────────────────────────────
        ymin_ax, ymax_ax = ax.get_ylim()
        ax.text(median_cs_duration / 2, ymax_ax * 0.97,
                '← time-warped →',
                ha='center', va='top', fontsize=8,
                color='#8B7A00', style='italic')

        self._format_axis(
            ax,
            title=f'{mouse_id} - {session} - Successful Trials (Time-Warped)',
            xlabel='Time from CS Onset (s)  [CS period time-warped to median duration]'
        )

        ax.legend(loc='center left', bbox_to_anchor=(1.02, 0.5),
                  fontsize=10, frameon=False)

        if save and self.output_dir:
            filename = f'{mouse_id}_{session}_Successful_TW_PETH'
            filepath = (self.output_dir / 'Individual_Plots' / mouse_id
                        / 'PETH' / filename)
            filepath.parent.mkdir(parents=True, exist_ok=True)
            self._save_plot(fig, filepath)

        return fig, ax

    def plot_group_average_timewarped(self, all_snippets, time,
                                       median_cs_duration,
                                       group_name, session, save=True, ylim=None):
        """
        Group-level time-warped PETH (same layout as plot_successful_timewarped).

        Args:
            all_snippets       : list of 2D arrays, one per mouse
            time               : unified time vector
            median_cs_duration : float — where AR marker sits
            group_name         : str
            session            : str
            save               : bool

        Returns:
            tuple: (fig, ax)
        """
        all_trials = np.vstack(all_snippets)
        n_mice  = len(all_snippets)
        n_trials = len(all_trials)

        mean = np.mean(all_trials, axis=0)
        sem  = np.std(all_trials,  axis=0) / np.sqrt(n_trials)

        fig, ax = plt.subplots(figsize=(10, 6))

        ax.axvspan(0, median_cs_duration,
                   color='#FBF887', alpha=0.35, zorder=0, label='CS Period (warped)')

        ax.plot(time, mean, 'k-', linewidth=2,
                label=f'Group Mean ± SEM (n={n_mice} mice, {n_trials} trials)',
                zorder=10)
        ax.fill_between(time, mean - sem, mean + sem,
                        color='gray', alpha=0.3, zorder=5)

        ax.axvline(0, color='#BB1F1F', linewidth=2, linestyle='-',
                   zorder=6, label='CS Onset')
        ax.axvline(median_cs_duration, color='#66CC66', linewidth=2,
                   linestyle='-', zorder=6,
                   label=f'Active Response (median={median_cs_duration:.1f}s)')

        ymin_ax, ymax_ax = ax.get_ylim()
        ax.text(median_cs_duration / 2, ymax_ax * 0.97,
                '← time-warped →', ha='center', va='top',
                fontsize=8, color='#8B7A00', style='italic')

        self._format_axis(
            ax,
            title=f'{group_name} - {session} - Successful Trials (Time-Warped)',
            xlabel='Time from CS Onset (s)  [CS period time-warped to median duration]'
        )

        ax.legend(loc='center left', bbox_to_anchor=(1.02, 0.5),
                  fontsize=10, frameon=False)

        if ylim is not None:
            ax.set_ylim(ylim)

        if save and self.output_dir:
            filename = f'Group_{group_name}_{session}_successful_tw_PETH'
            filepath = (self.output_dir / 'Group_Plots' / group_name
                        / 'PETH' / filename)
            filepath.parent.mkdir(parents=True, exist_ok=True)
            self._save_plot(fig, filepath)

        return fig, ax

    def plot_comparison(self, snippets_dict, time_dict, title, save_path=None):
        """
        Plot comparison of multiple conditions (e.g., failed vs successful).
        
        Args:
            snippets_dict: Dict of {condition_name: snippets_array}
            time_dict: Dict of {condition_name: time_vector}
            title: Plot title
            save_path: Path to save figure (optional)
            
        Returns:
            tuple: (fig, ax)
        """
        fig, ax = plt.subplots(figsize=(10, 6))
        
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
        
        for i, (condition, snippets) in enumerate(snippets_dict.items()):
            time = time_dict[condition]
            n_trials = len(snippets)
            
            # Calculate mean and SEM
            mean = np.mean(snippets, axis=0)
            sem = np.std(snippets, axis=0) / np.sqrt(n_trials)
            
            # Plot
            color = colors[i % len(colors)]
            ax.plot(time, mean, color=color, linewidth=2, label=f'{condition} (n={n_trials})')
            ax.fill_between(time, mean - sem, mean + sem, color=color, alpha=0.2)
        
        # Format
        self._format_axis(ax, title=title, xlabel='Time (s)')
        ax.legend(loc='best', fontsize=10, frameon=False)
        
        # Save
        if save_path:
            save_path = Path(save_path)
            # Remove extension if present (handle dots in filename correctly)
            if save_path.suffix in ['.png', '.pdf', '.jpg', '.jpeg']:
                save_path = Path(str(save_path)[:-len(save_path.suffix)])
            self._save_plot(fig, save_path)
        
        return fig, ax
    

    @staticmethod
    def _compute_group_ylim(snippets_lists, margin=0.12):
        """
        Compute a shared y-axis range from a list of snippet lists.
        Each element of snippets_lists is itself a list of 2-D arrays (one per mouse).
        Returns (ymin, ymax) padded by margin fraction.
        """
        all_means, all_sems = [], []
        for sl in snippets_lists:
            if not sl:
                continue
            try:
                all_trials = np.vstack(sl)
                mean = np.mean(all_trials, axis=0)
                sem  = np.std(all_trials,  axis=0) / np.sqrt(len(all_trials))
                all_means.append(mean)
                all_sems.append(sem)
            except Exception:
                pass
        if not all_means:
            return None
        global_max = max(float(np.max(m + s)) for m, s in zip(all_means, all_sems))
        global_min = min(float(np.min(m - s)) for m, s in zip(all_means, all_sems))
        span   = global_max - global_min
        pad    = span * margin
        return (global_min - pad, global_max + pad)

    def plot_group_average(self, all_snippets, time, group_name, session, trial_type, save=True, ylim=None):
        """
        Plot group average PETH across multiple mice.
        
        Args:
            all_snippets: List of snippet arrays from different mice
            time: Time vector
            group_name: Group name (e.g., 'PL_SIStag.GCaMP8m')
            session: Session name
            trial_type: 'failed', 'successful_cs', or 'successful_ar'
            save: Whether to save plot
            
        Returns:
            tuple: (fig, ax)
        """
        # Concatenate all trials from all mice
        all_trials = np.vstack(all_snippets)
        n_mice = len(all_snippets)
        n_trials = len(all_trials)
        
        # Calculate mean and SEM
        mean = np.mean(all_trials, axis=0)
        sem = np.std(all_trials, axis=0) / np.sqrt(n_trials)
        
        # Create figure
        fig, ax = plt.subplots(figsize=(8, 6))
        
        # REVERTED: Plot mean with GRAY SEM shading (professor wants it back!)
        ax.plot(time, mean, 'k-', linewidth=2, 
               label=f'Group Mean ± SEM (n={n_mice} mice, {n_trials} trials)', 
               zorder=10)
        ax.fill_between(time, mean - sem, mean + sem, color='gray', alpha=0.3, zorder=5)
        
        # Add appropriate event markers based on trial type
        if trial_type == 'failed':
            self._add_event_markers(ax, cs_onset=0, cs_offset=15, us_onset=15)
            xlabel = 'Time from CS Onset (s)'
            title_suffix = 'Failed Trials'
        elif trial_type == 'successful_cs':
            self._add_event_markers(ax, cs_onset=0, cs_offset=5)
            xlabel = 'Time from CS Onset (s)'
            title_suffix = 'Successful Trials (CS-anchored)'
        elif trial_type == 'successful_tw':
            # caller should use plot_group_average_timewarped instead,
            # but handle gracefully if called here
            self._add_event_markers(ax, cs_onset=0)
            xlabel = 'Time from CS Onset (s) [CS warped]'
            title_suffix = 'Successful Trials (Time-Warped)'
        else:  # successful_ar
            self._add_event_markers(ax, ar_time=0)
            xlabel = 'Time from Active Response (s)'
            title_suffix = 'Successful Trials (AR-anchored)'
        
        # Format
        self._format_axis(
            ax,
            title=f'{group_name} - {session} - {title_suffix}',
            xlabel=xlabel
        )
        
        # FIXED: Add legend to the RIGHT of plot area (outside axes)
        ax.legend(loc='center left', bbox_to_anchor=(1.02, 0.5), fontsize=10, frameon=False)

        # Fixed y-axis range for cross-group comparability
        if ylim is not None:
            ax.set_ylim(ylim)

        # UPDATED: Save to PETH/ subfolder
        if save and self.output_dir:
            filename = f'Group_{group_name}_{session}_{trial_type}_PETH'
            filepath = self.output_dir / 'Group_Plots' / group_name / 'PETH' / filename
            filepath.parent.mkdir(parents=True, exist_ok=True)
            self._save_plot(fig, filepath)
        
        return fig, ax
    def plot_group_overall_timewarped(self, snippets_list, time,
                                       global_median_cs, group_name,
                                       context_label, save=True, ylim=None):
        """
        Group-level PETH pooling trials from multiple sessions (e.g. SAA Overall).
        All snippets are already re-warped to global_median_cs.

        Args:
            snippets_list    : list of 2-D arrays (one per mouse, already rewarped)
            time             : unified time vector
            global_median_cs : float — where AR marker sits
            group_name       : str  e.g. 'PL_SIStag.GCaMP8m'
            context_label    : str  e.g. 'SAA_Overall' or 'LTM_Overall'
            save             : bool

        Returns:
            tuple: (fig, ax)
        """
        all_trials = np.vstack(snippets_list)
        n_mice   = len(snippets_list)
        n_trials = len(all_trials)

        mean = np.mean(all_trials, axis=0)
        sem  = np.std(all_trials,  axis=0) / np.sqrt(n_trials)

        fig, ax = plt.subplots(figsize=(10, 6))

        ax.axvspan(0, global_median_cs, color='#FBF887', alpha=0.35,
                   zorder=0, label='CS Period (warped)')
        ax.plot(time, mean, 'k-', linewidth=2,
                label=f'Group Mean ± SEM (n={n_mice} mice, {n_trials} trials)',
                zorder=10)
        ax.fill_between(time, mean - sem, mean + sem,
                        color='gray', alpha=0.3, zorder=5)
        ax.axvline(0, color='#BB1F1F', linewidth=2, linestyle='-',
                   zorder=6, label='CS Onset')
        ax.axvline(global_median_cs, color='#66CC66', linewidth=2,
                   linestyle='-', zorder=6,
                   label=f'Active Response (global median={global_median_cs:.2f}s)')

        ymin_ax, ymax_ax = ax.get_ylim()
        ax.text(global_median_cs / 2, ymax_ax * 0.97, '← time-warped →',
                ha='center', va='top', fontsize=8,
                color='#8B7A00', style='italic')

        self._format_axis(
            ax,
            title=f'{group_name} — {context_label} — Successful Trials (Time-Warped)',
            xlabel='Time from CS Onset (s)  [CS period time-warped to global median]'
        )
        ax.legend(loc='center left', bbox_to_anchor=(1.02, 0.5),
                  fontsize=10, frameon=False)

        if ylim is not None:
            ax.set_ylim(ylim)

        if save and self.output_dir:
            filename = f'Group_{group_name}_{context_label}_Successful_TW_PETH'
            filepath = (self.output_dir / 'Group_Plots' / group_name
                        / 'PETH' / filename)
            filepath.parent.mkdir(parents=True, exist_ok=True)
            self._save_plot(fig, filepath)

        return fig, ax

    def plot_group_overall_failed(self, snippets_list, time,
                                   group_name, context_label, save=True, ylim=None):
        """
        Group-level PETH for failed trials pooled from multiple sessions.
        No time warping — fixed CS-anchored axis.

        Args:
            snippets_list  : list of 2-D arrays (one per mouse)
            time           : time vector (CS-anchored, e.g. -15 to +30s)
            group_name     : str
            context_label  : str  e.g. 'SAA_Overall' or 'LTM_Overall'
            save           : bool

        Returns:
            tuple: (fig, ax)
        """
        all_trials = np.vstack(snippets_list)
        n_mice   = len(snippets_list)
        n_trials = len(all_trials)

        mean = np.mean(all_trials, axis=0)
        sem  = np.std(all_trials,  axis=0) / np.sqrt(n_trials)

        fig, ax = plt.subplots(figsize=(10, 6))

        ax.plot(time, mean, 'k-', linewidth=2,
                label=f'Group Mean ± SEM (n={n_mice} mice, {n_trials} trials)',
                zorder=10)
        ax.fill_between(time, mean - sem, mean + sem,
                        color='gray', alpha=0.3, zorder=5)
        ax.axvline(0,  color='#BB1F1F', linewidth=2, linestyle='-',
                   zorder=6, label='CS Onset')
        ax.axvline(15, color='black',   linewidth=1, linestyle='--',
                   zorder=6, label='CS Offset / US (15s)')

        self._format_axis(
            ax,
            title=f'{group_name} — {context_label} — Failed Trials',
            xlabel='Time from CS Onset (s)'
        )
        ax.legend(loc='center left', bbox_to_anchor=(1.02, 0.5),
                  fontsize=10, frameon=False)

        if ylim is not None:
            ax.set_ylim(ylim)

        if save and self.output_dir:
            filename = f'Group_{group_name}_{context_label}_Failed_PETH'
            filepath = (self.output_dir / 'Group_Plots' / group_name
                        / 'PETH' / filename)
            filepath.parent.mkdir(parents=True, exist_ok=True)
            self._save_plot(fig, filepath)

        return fig, ax