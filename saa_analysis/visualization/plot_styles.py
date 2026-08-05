"""
Plot styling and configuration for SAA fiber photometry visualizations
Matches existing PTC plotting styles
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np


class PlotStyles:
    """
    Centralized plot styling configuration.
    Ensures consistent appearance across all plots.
    """
    
    # Color scheme (matching PTC code)
    COLORS = {
        'cs_marker': '#BB1F1F',        # Red for CS onset/offset
        'us_marker': '#040404',         # Black for US/shock
        'ar_marker': '#1F77B4',         # Blue for AR (active response)
        'cs_highlight': '#FBF887',      # Yellow highlight for CS period
        'mean_line': 'black',           # Black for mean traces
        'sem_fill': 'black',            # Black for SEM shading
        'individual_trial': '#CCCCCC',  # Gray for individual trials
    }
    
    # Heatmap settings
    HEATMAP = {
        'colormap': 'RdBu_r',           # Red-Blue reversed
        'marker_color': 'white',         # White lines for event markers
        'marker_linewidth': 2,
        'colorbar_label': 'ΔF/F (%)',
    }
    
    # Line styles
    LINES = {
        'mean_linewidth': 1.5,
        'sem_alpha': 0.3,
        'marker_linewidth': 2,
        'individual_alpha': 0.2,
    }
    
    # Font sizes
    FONTS = {
        'title': 14,
        'axis_label': 12,
        'tick_label': 10,
        'legend': 10,
    }
    
    # Figure sizes
    FIGURE_SIZES = {
        'peth_single': (8, 4),
        'peth_comparison': (12, 4),
        'heatmap_single': (8, 6),
        'heatmap_comparison': (14, 6),
    }
    
    @staticmethod
    def setup_plot_style():
        """Apply global matplotlib style settings."""
        # Use seaborn style as base
        sns.set_style("white")
        sns.set_context("paper", font_scale=1.2)
        
        # Set matplotlib parameters
        plt.rcParams['font.family'] = 'Arial'
        plt.rcParams['font.size'] = 10
        plt.rcParams['axes.linewidth'] = 1.5
        plt.rcParams['xtick.major.width'] = 1.5
        plt.rcParams['ytick.major.width'] = 1.5
        plt.rcParams['xtick.major.size'] = 5
        plt.rcParams['ytick.major.size'] = 5
    
    @staticmethod
    def format_peth_axis(ax, title='', xlabel='Time (s)', ylabel='ΔF/F (%)'):
        """
        Apply standard formatting to PETH axis.
        
        Args:
            ax: Matplotlib axis
            title: Plot title
            xlabel: X-axis label
            ylabel: Y-axis label
        """
        ax.set_title(title, fontsize=PlotStyles.FONTS['title'], fontweight='bold')
        ax.set_xlabel(xlabel, fontsize=PlotStyles.FONTS['axis_label'])
        ax.set_ylabel(ylabel, fontsize=PlotStyles.FONTS['axis_label'])
        ax.tick_params(labelsize=PlotStyles.FONTS['tick_label'])
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.axhline(0, color='gray', linestyle='--', linewidth=0.8, alpha=0.5)
    
    @staticmethod
    def add_event_markers(ax, cs_onset=0, cs_offset=None, us_onset=None, ar_time=None):
        """
        Add vertical lines and shading for behavioral events.
        
        Args:
            ax: Matplotlib axis
            cs_onset: CS onset time (usually 0)
            cs_offset: CS offset time (optional)
            us_onset: US/shock onset time (optional)
            ar_time: Active response time (optional)
        """
        ylim = ax.get_ylim()
        
        # CS onset marker
        ax.axvline(
            cs_onset, 
            color=PlotStyles.COLORS['cs_marker'],
            linewidth=PlotStyles.LINES['marker_linewidth'],
            label='CS Onset'
        )
        
        # CS period shading
        if cs_offset is not None:
            ax.axvspan(
                cs_onset, 
                cs_offset,
                alpha=0.3,
                color=PlotStyles.COLORS['cs_highlight'],
                label='CS Period'
            )
            
            # CS offset marker
            ax.axvline(
                cs_offset,
                color=PlotStyles.COLORS['cs_marker'],
                linewidth=PlotStyles.LINES['marker_linewidth'],
                linestyle='--',
                label='CS Offset'
            )
        
        # US/Shock marker
        if us_onset is not None:
            ax.axvline(
                us_onset,
                color=PlotStyles.COLORS['us_marker'],
                linewidth=PlotStyles.LINES['marker_linewidth'],
                label='US'
            )
        
        # AR marker (shuttle/escape response)
        if ar_time is not None:
            ax.axvline(
                ar_time,
                color=PlotStyles.COLORS['ar_marker'],
                linewidth=PlotStyles.LINES['marker_linewidth'],
                label='AR'
            )
        
        ax.set_ylim(ylim)
    
    @staticmethod
    def plot_mean_with_sem(ax, time, mean, sem, color=None, label='Mean'):
        """
        Plot mean trace with SEM shading.
        
        Args:
            ax: Matplotlib axis
            time: Time vector
            mean: Mean values
            sem: SEM values
            color: Line color (default black)
            label: Legend label
        """
        if color is None:
            color = PlotStyles.COLORS['mean_line']
        
        # Plot mean line
        ax.plot(
            time,
            mean,
            color=color,
            linewidth=PlotStyles.LINES['mean_linewidth'],
            label=label
        )
        
        # Add SEM shading
        ax.fill_between(
            time,
            mean - sem,
            mean + sem,
            color=color,
            alpha=PlotStyles.LINES['sem_alpha']
        )
    
    @staticmethod
    def plot_individual_trials(ax, time, snippets, color=None):
        """
        Plot individual trial traces.
        
        Args:
            ax: Matplotlib axis
            time: Time vector
            snippets: 2D array (n_trials × n_timepoints)
            color: Line color (default gray)
        """
        if color is None:
            color = PlotStyles.COLORS['individual_trial']
        
        for snippet in snippets:
            ax.plot(
                time,
                snippet,
                color=color,
                alpha=PlotStyles.LINES['individual_alpha'],
                linewidth=0.5
            )
    
    @staticmethod
    def add_legend(ax, loc='best', frameon=False):
        """
        Add formatted legend to axis.
        
        Args:
            ax: Matplotlib axis
            loc: Legend location
            frameon: Whether to draw frame around legend
        """
        ax.legend(
            loc=loc,
            fontsize=PlotStyles.FONTS['legend'],
            frameon=frameon
        )
    
    @staticmethod
    def save_figure(fig, filepath, dpi=300, transparent=False):
        """
        Save figure with standard settings.
        
        Args:
            fig: Matplotlib figure
            filepath: Output file path
            dpi: Resolution (dots per inch)
            transparent: Whether background should be transparent
        """
        fig.savefig(
            filepath,
            dpi=dpi,
            bbox_inches='tight',
            transparent=transparent
        )
    
    @staticmethod
    def create_figure(figsize=None, nrows=1, ncols=1):
        """
        Create figure with standard settings.
        
        Args:
            figsize: Figure size (width, height) in inches
            nrows: Number of subplot rows
            ncols: Number of subplot columns
            
        Returns:
            tuple: (fig, ax) or (fig, axes) if multiple subplots
        """
        if figsize is None:
            figsize = PlotStyles.FIGURE_SIZES['peth_single']
        
        fig, axes = plt.subplots(nrows, ncols, figsize=figsize)
        
        return fig, axes