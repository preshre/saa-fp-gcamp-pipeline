"""
Per-Mouse Global Median PETH Generator
=======================================
For each mouse (including excluded ones), pools all successful trials across:
  - SAA: SAA1 + SAA2 + SAA3
  - LTM: LTM1 + LTM2

Re-warps every trial's CS region to the UNIVERSAL global median CS duration,
then plots mean ± SEM PETH for that mouse.

Saved to:
  Individual_Plots/{mouse_id}/GlobalMedian_PETH/{mouse_id}_SAA_GlobalMedian_PETH.pdf/.png
  Individual_Plots/{mouse_id}/GlobalMedian_PETH/{mouse_id}_LTM_GlobalMedian_PETH.pdf/.png
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
import logging
from pathlib import Path

try:
    from scipy.integrate import trapezoid as trapz
except ImportError:
    from scipy.integrate import trapz


class PerMouseGlobalPETH:
    """
    Generate per-mouse pooled PETH warped to universal global median CS duration.
    """

    PRE_CS_SEC  = 5.0
    POST_AR_SEC = 15.0

    def __init__(self, output_dir):
        self.output_dir = Path(output_dir)
        self.logger = logging.getLogger(self.__class__.__name__)

    # ── public entry ─────────────────────────────────────────────────────────

    def generate_all(self, all_results, cohort_data,
                     global_median_saa, global_median_ltm):
        """
        Generate per-mouse global median PETHs for all mice.

        Args:
            all_results       : {mouse_id: {session: results_dict}}
            cohort_data       : from CohortParser
            global_median_saa : universal global median CS (s) for SAA
            global_median_ltm : universal global median CS (s) for LTM
        """
        # Build mouse → group label lookup (handles Exclude [...] prefix)
        mouse_group_map = self._build_group_map(cohort_data)

        n_success = 0
        n_fail    = 0

        for mouse_id, mouse_results in all_results.items():
            group_label = mouse_group_map.get(mouse_id, 'Unknown')

            for context, sessions, global_median in [
                ('SAA', ['SAA1', 'SAA2', 'SAA3'], global_median_saa),
                ('LTM', ['LTM1', 'LTM2'],         global_median_ltm),
            ]:
                if global_median is None:
                    continue

                try:
                    self._generate_one_mouse(
                        mouse_id, group_label, mouse_results,
                        context, sessions, global_median
                    )
                    n_success += 1
                except Exception as e:
                    self.logger.warning(
                        f"  {mouse_id} {context}: could not generate PETH — {e}"
                    )
                    n_fail += 1

        self.logger.info(
            f"  Per-mouse global median PETHs: "
            f"{n_success} generated, {n_fail} failed"
        )

    # ── per-mouse logic ──────────────────────────────────────────────────────

    def _generate_one_mouse(self, mouse_id, group_label, mouse_results,
                             context, sessions, global_median):
        """
        Pool successful trials from all sessions, rewarp, plot.
        """
        all_rewarped = []
        rewarped_time = None
        fs = None

        for session in sessions:
            session_results = mouse_results.get(session)
            if session_results is None:
                continue

            sf = session_results.get('snippets', {}).get('successful_full')
            if sf is None or len(sf.get('snippets', [])) == 0:
                continue

            snippets     = sf['snippets']       # (n_trials, n_timepoints)
            cs_durations = sf['cs_durations']   # (n_trials,)
            session_fs   = session_results.get('sampling_rate', 1017.25)

            if fs is None:
                fs = session_fs

            # Rewarp each trial's CS to global_median
            warped, w_time = self._rewarp_snippets(
                snippets, cs_durations, global_median, session_fs
            )
            if warped is not None:
                all_rewarped.append(warped)
                if rewarped_time is None:
                    rewarped_time = w_time

        if not all_rewarped or rewarped_time is None:
            self.logger.debug(
                f"  {mouse_id} {context}: no valid rewarped snippets, skipping"
            )
            return

        # Stack all trials across sessions
        all_snippets = np.vstack(all_rewarped)   # (total_trials, n_timepoints)
        n_trials     = len(all_snippets)

        # Slice to display window [-PRE_CS_SEC, global_median + POST_AR_SEC]
        display_mask = rewarped_time >= -self.PRE_CS_SEC
        plot_time    = rewarped_time[display_mask]
        plot_snippets = all_snippets[:, display_mask]

        mean = np.mean(plot_snippets, axis=0)
        sem  = np.std(plot_snippets, axis=0) / np.sqrt(n_trials)

        # Build figure
        fig = self._build_figure(
            mouse_id, group_label, context,
            plot_time, mean, sem, n_trials, global_median
        )

        # Save
        save_dir = (self.output_dir / 'Individual_Plots'
                    / mouse_id / 'GlobalMedian_PETH')
        save_dir.mkdir(parents=True, exist_ok=True)
        stem = save_dir / f'{mouse_id}_{context}_GlobalMedian_PETH'

        fig.savefig(str(stem) + '.pdf', dpi=300, bbox_inches='tight')
        fig.savefig(str(stem) + '.png', dpi=300, bbox_inches='tight')
        plt.close(fig)

        self.logger.debug(
            f"  {mouse_id} {context}: PETH saved "
            f"(n={n_trials} trials, global_median={global_median:.2f}s)"
        )

    # ── rewarp ───────────────────────────────────────────────────────────────

    def _rewarp_snippets(self, full_snippets, cs_durations,
                          global_median_cs, fs):
        """
        Rewarp successful_full snippets (−15 to +30s, CS-anchored)
        to a target global_median_cs.

        Returns (warped_array, time_vector) or (None, None).
        """
        n_pre    = int(15.0 * fs)
        n_cs_tgt = max(1, int(np.round(global_median_cs * fs)))
        n_post   = int(15.0 * fs)

        time_pre  = np.linspace(-15.0, 0.0,
                                 n_pre, endpoint=False)
        time_cs   = np.linspace(0.0, global_median_cs,
                                 n_cs_tgt, endpoint=False)
        time_post = np.linspace(global_median_cs,
                                 global_median_cs + 15.0, n_post)
        warped_time = np.concatenate([time_pre, time_cs, time_post])

        warped_snippets = []

        for i, (snippet, cs_dur) in enumerate(
                zip(full_snippets, cs_durations)):
            cs_start = n_pre
            cs_end   = cs_start + max(1, int(np.round(float(cs_dur) * fs)))
            post_end = cs_end + n_post

            if cs_end > len(snippet) or post_end > len(snippet):
                continue

            pre_sig  = snippet[:n_pre]
            cs_sig   = snippet[cs_start:cs_end]
            post_sig = snippet[cs_end:post_end]

            # Warp CS
            if len(cs_sig) == 0:
                warped_cs = np.zeros(n_cs_tgt)
            elif len(cs_sig) == n_cs_tgt:
                warped_cs = cs_sig.copy()
            else:
                orig_t   = np.linspace(0, 1, len(cs_sig))
                target_t = np.linspace(0, 1, n_cs_tgt)
                warped_cs = np.interp(target_t, orig_t, cs_sig)

            # Guard lengths
            pre_sig  = self._fit(pre_sig,  n_pre)
            post_sig = self._fit(post_sig, n_post)

            warped_snippets.append(
                np.concatenate([pre_sig, warped_cs, post_sig])
            )

        if not warped_snippets:
            return None, None

        return np.array(warped_snippets), warped_time

    @staticmethod
    def _fit(arr, n):
        """Trim or zero-pad to exactly n elements."""
        if len(arr) >= n:
            return arr[:n]
        return np.concatenate([arr, np.zeros(n - len(arr))])

    # ── figure ───────────────────────────────────────────────────────────────

    def _build_figure(self, mouse_id, group_label, context,
                      time, mean, sem, n_trials, global_median):
        plt.rcParams.update({
            'font.family':       'Arial',
            'font.size':         11,
            'axes.linewidth':    1.2,
            'xtick.major.width': 1.2,
            'ytick.major.width': 1.2,
            'xtick.major.size':  4,
            'ytick.major.size':  4,
            'xtick.direction':   'out',
            'ytick.direction':   'out',
        })

        fig, ax = plt.subplots(figsize=(9, 4))

        x_min = -self.PRE_CS_SEC
        x_max = global_median + self.POST_AR_SEC

        # CS shading
        ax.axvspan(0, global_median, color='#FBF887', alpha=0.35,
                   zorder=0, linewidth=0)
        # CS onset
        ax.axvline(0, color='#BB1F1F', linewidth=1.5, zorder=5)
        # AR line
        ax.axvline(global_median, color='#2CA02C', linewidth=1.5, zorder=5)
        # Zero line
        ax.axhline(0, color='#AAAAAA', linewidth=0.8,
                   linestyle='--', zorder=1)

        # Mean trace + SEM
        ax.plot(time, mean, color='black', linewidth=1.8, zorder=10)
        ax.fill_between(time, mean - sem, mean + sem,
                        color='black', alpha=0.15, zorder=5)

        ax.set_xlim(x_min, x_max)
        ax.set_ylabel('ΔF/F (%)', fontsize=11, labelpad=6)
        ax.set_xlabel(
            f'Time from CS Onset (s)  '
            f'[CS warped to global median = {global_median:.2f}s]',
            fontsize=10, labelpad=6
        )
        ax.yaxis.set_major_formatter(FormatStrFormatter('%.1f'))
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

        # Region labels
        label_y = ax.get_ylim()[1]
        ax.text(-self.PRE_CS_SEC / 2, label_y, 'Pre-CS',
                ha='center', va='bottom', fontsize=8,
                color='#888888', style='italic')
        ax.text(global_median / 2, label_y, '← warped →',
                ha='center', va='bottom', fontsize=8,
                color='#8B7A00', style='italic')
        ax.text(global_median + self.POST_AR_SEC / 2, label_y, 'Post-AR',
                ha='center', va='bottom', fontsize=8,
                color='#888888', style='italic')

        ax.set_title(
            f'{mouse_id}  ({group_label})  —  {context} Successful Trials\n'
            f'All sessions pooled  |  n = {n_trials} trials  |  '
            f'global median CS = {global_median:.2f}s',
            fontsize=12, fontweight='bold'
        )

        # Legend
        from matplotlib.lines import Line2D
        from matplotlib.patches import Patch
        ax.legend(
            handles=[
                Line2D([0],[0], color='#BB1F1F', lw=1.5, label='CS Onset'),
                Line2D([0],[0], color='#2CA02C', lw=1.5,
                       label=f'AR (global median={global_median:.2f}s)'),
                Patch(facecolor='#FBF887', edgecolor='none',
                      alpha=0.7, label='CS period (warped)'),
            ],
            loc='upper right', fontsize=8.5,
            frameon=True, framealpha=0.85, edgecolor='#CCCCCC',
        )

        fig.subplots_adjust(left=0.10, right=0.97, top=0.85, bottom=0.14)
        return fig

    # ── helper ───────────────────────────────────────────────────────────────

    @staticmethod
    def _build_group_map(cohort_data):
        """
        Build {mouse_id: display_group_label} for all mice including excluded.
        Strips "Exclude [...]" prefix and maps to WT/cHET/KO labels.
        """
        import re
        GROUP_LABEL = {
            'PL_SIStag.GCaMP8m':          'WT',
            'PL_SIStag.Tsc2cHET.GCaMP8m': 'cHET',
            'PL_SIStag.Tsc2cKO.GCaMP8m':  'KO',
        }
        result = {}
        for cohort_info in cohort_data.values():
            for animal in cohort_info['animals']:
                mid = animal['animal']
                raw = animal.get('group', '')
                if raw.lower().startswith('exclude'):
                    m = re.search(r'\[(.+?)\]', raw)
                    true = m.group(1).strip() if m else raw
                    label = GROUP_LABEL.get(true, true) + ' (excl)'
                else:
                    label = GROUP_LABEL.get(raw, raw)
                result[mid] = label
        return result