"""
Overlay PETH Plotter for SAA Fiber Photometry Analysis
Generates overlaid PETH plots as requested by Prof. Prerana Shrestha.

Produces 14 plot sets saved to Overlay_PETHs/ folder:

Within-group (sessions overlaid, 1 group per plot):
  1.  PL_SIStag.GCaMP8m          SAA Failed:      SAA1 vs SAA2 vs SAA3
  2.  PL_SIStag.Tsc2cHET.GCaMP8m SAA Failed:      SAA1 vs SAA2 vs SAA3
  3.  PL_SIStag.GCaMP8m          SAA Successful:  SAA1 vs SAA2 vs SAA3 (CS + AR + TW)
  4.  PL_SIStag.Tsc2cHET.GCaMP8m SAA Successful:  SAA1 vs SAA2 vs SAA3 (CS + AR + TW)
  5.  PL_SIStag.GCaMP8m          LTM Failed:      LTM1 vs LTM2
  6.  PL_SIStag.Tsc2cHET.GCaMP8m LTM Failed:      LTM1 vs LTM2
  7.  PL_SIStag.GCaMP8m          LTM Successful:  LTM1 vs LTM2 (CS + AR + TW)
  8.  PL_SIStag.Tsc2cHET.GCaMP8m LTM Successful:  LTM1 vs LTM2 (CS + AR + TW)

Across-group (WT vs cHET, 1 session per plot):
  9.  PAVLOVIAN: WT vs cHET
  10. SAA1:      WT vs cHET (failed + CS + AR + TW)
  11. SAA2:      WT vs cHET (failed + CS + AR + TW)
  12. SAA3:      WT vs cHET (failed + CS + AR + TW)
  13. LTM1:      WT vs cHET (failed + CS + AR + TW)
  14. LTM2:      WT vs cHET (failed + CS + AR + TW)

Color codes (per Prof. Shrestha spec):
  Within SAA:  SAA1=#010F1A (solid), SAA2=#0C78C7 (dashed), SAA3=#099C33 (dotted)
  Within LTM:  LTM1=#010F1A (solid), LTM2=#099C33 (dashed)
  Across:      WT=#010A03 (solid),   cHET=#8C0608 (dashed)
  SEM shading: same color at 10% opacity
  Time-warped: yellow CS shading, per-line AR marker (dotted, same color).
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import logging
from pathlib import Path


# ── Color + style specs ──────────────────────────────────────────────────────

SAA_SESSIONS = {
    'SAA1': {'color': '#010F1A', 'linestyle': '-',  'linewidth': 2.0},
    'SAA2': {'color': '#0C78C7', 'linestyle': '--', 'linewidth': 2.0},
    'SAA3': {'color': '#099C33', 'linestyle': ':',  'linewidth': 2.5},
}

LTM_SESSIONS = {
    'LTM1': {'color': '#010F1A', 'linestyle': '-',  'linewidth': 2.0},
    'LTM2': {'color': '#099C33', 'linestyle': '--', 'linewidth': 2.0},
}

ACROSS_GROUPS = {
    'WT':   {'color': '#010A03', 'linestyle': '-',  'linewidth': 2.0},
    'cHET': {'color': '#8C0608', 'linestyle': '--', 'linewidth': 2.0},
}

GROUP_SHORT = {
    'PL_SIStag.GCaMP8m':          'WT',
    'PL_SIStag.Tsc2cHET.GCaMP8m': 'cHET',
    'PL_SIStag.Tsc2cKO.GCaMP8m':  'KO',
}

TRIAL_LABELS = {
    'failed':        'Failed Trials',
    'successful_cs': 'Successful Trials (CS-anchored)',
    'successful_ar': 'Successful Trials (AR-anchored)',
    'successful_tw': 'Successful Trials (Time-Warped)',
}

XLABEL = {
    'failed':        'Time from CS Onset (s)',
    'successful_cs': 'Time from CS Onset (s)',
    'successful_ar': 'Time from Active Response (s)',
    'successful_tw': 'Time from CS Onset (s)  [CS period time-warped to median duration]',
}


def _hex_to_rgb(hex_color):
    """Convert #RRGGBB to (r, g, b) floats 0-1."""
    h = hex_color.lstrip('#')
    return tuple(int(h[i:i+2], 16) / 255.0 for i in (0, 2, 4))


def _compute_stats(snippets_list):
    """
    Compute group mean and SEM from a list of per-mouse snippet arrays.

    Args:
        snippets_list: list of 2-D arrays, each shape (n_trials, n_timepoints)

    Returns:
        mean (1-D), sem (1-D), N_mice (int), n_trials (int)
        or (None, None, 0, 0) if no data.

    Convention (per Prof. Shrestha):
        N = number of animals (mice)
        n = total number of trials across all mice
    """
    valid = [s for s in snippets_list if len(s) > 0]
    if not valid:
        return None, None, 0, 0
    mouse_means = [np.mean(s, axis=0) for s in valid]
    arr = np.array(mouse_means)
    mean = np.mean(arr, axis=0)
    sem  = np.std(arr, axis=0, ddof=0) / np.sqrt(len(arr))
    N_mice   = len(valid)
    n_trials = sum(len(s) for s in valid)
    return mean, sem, N_mice, n_trials


class OverlayPETHPlotter:
    """
    Generates all overlay PETH plots including time-warped versions.
    Called once after group analysis has finished.
    """

    def __init__(self, output_dir):
        self.output_dir = Path(output_dir)
        self.overlay_dir = self.output_dir / 'Overlay_PETHs'
        self.within_dir  = self.overlay_dir / 'within_construct'
        self.across_dir  = self.overlay_dir / 'across_construct'
        for d in [self.within_dir / 'pngs', self.within_dir / 'pdfs',
                  self.across_dir / 'pngs', self.across_dir / 'pdfs']:
            d.mkdir(parents=True, exist_ok=True)
        self.logger = logging.getLogger(self.__class__.__name__)

    # ── Public entry point ───────────────────────────────────────────────────

    def generate_all(self, stored_group_data,
                     stored_tw_within=None, stored_tw_across=None):
        """
        Generate all overlay plot sets.

        Args:
            stored_group_data : {group_name: {session: {trial_type: {...}}}}
            stored_tw_within  : pre-warped TW data for within-group plots
                                (from GroupAnalyzer._build_tw_within_data)
            stored_tw_across  : pre-warped TW data for across-group plots
                                (from GroupAnalyzer._build_tw_across_data)
        """
        self.logger.info("Generating overlay PETH plots...")

        wt_name   = 'PL_SIStag.GCaMP8m'
        chet_name = 'PL_SIStag.Tsc2cHET.GCaMP8m'

        # ── Within-group overlays ────────────────────────────────────────────

        # SAA Failed: SAA1 vs SAA2 vs SAA3  (no warping needed)
        for gname in [wt_name, chet_name]:
            self._within_group(
                stored_group_data, gname,
                sessions=['SAA1', 'SAA2', 'SAA3'],
                session_styles=SAA_SESSIONS,
                trial_type='failed',
                filename=f"Overlay_{self._safe(gname)}_SAA_Failed_Trials"
            )

        # SAA Successful: CS-anchored and AR-anchored (no warping)
        for gname in [wt_name, chet_name]:
            for tt in ['successful_cs', 'successful_ar']:
                self._within_group(
                    stored_group_data, gname,
                    sessions=['SAA1', 'SAA2', 'SAA3'],
                    session_styles=SAA_SESSIONS,
                    trial_type=tt,
                    filename=f"Overlay_{self._safe(gname)}_SAA_{self._tt_tag(tt)}"
                )

        # SAA Successful Time-Warped: uses global median from stored_tw_within
        for gname in [wt_name, chet_name]:
            self._within_group_tw(
                stored_tw_within, gname,
                session_group_key='SAA',
                sessions=['SAA1', 'SAA2', 'SAA3'],
                session_styles=SAA_SESSIONS,
                filename=f"Overlay_{self._safe(gname)}_SAA_{self._tt_tag('successful_tw')}"
            )

        # LTM Failed: LTM1 vs LTM2  (no warping needed)
        for gname in [wt_name, chet_name]:
            self._within_group(
                stored_group_data, gname,
                sessions=['LTM1', 'LTM2'],
                session_styles=LTM_SESSIONS,
                trial_type='failed',
                filename=f"Overlay_{self._safe(gname)}_LTM_Failed_Trials"
            )

        # LTM Successful: CS-anchored and AR-anchored (no warping)
        for gname in [wt_name, chet_name]:
            for tt in ['successful_cs', 'successful_ar']:
                self._within_group(
                    stored_group_data, gname,
                    sessions=['LTM1', 'LTM2'],
                    session_styles=LTM_SESSIONS,
                    trial_type=tt,
                    filename=f"Overlay_{self._safe(gname)}_LTM_{self._tt_tag(tt)}"
                )

        # LTM Successful Time-Warped: uses global median from stored_tw_within
        for gname in [wt_name, chet_name]:
            self._within_group_tw(
                stored_tw_within, gname,
                session_group_key='LTM',
                sessions=['LTM1', 'LTM2'],
                session_styles=LTM_SESSIONS,
                filename=f"Overlay_{self._safe(gname)}_LTM_{self._tt_tag('successful_tw')}"
            )

        # ── Across-group overlays (WT vs cHET) ──────────────────────────────

        # PAVLOVIAN (failed only — no TW for Pavlovian)
        self._across_group(
            stored_group_data, wt_name, chet_name,
            session='PAVLOVIAN',
            trial_type='failed',
            filename="Overlay_PAVLOVIAN_WT_vs_cHET_Failed_Trials"
        )

        # SAA1, SAA2, SAA3 — failed + CS + AR (no warping)
        for session in ['SAA1', 'SAA2', 'SAA3']:
            for tt in ['failed', 'successful_cs', 'successful_ar']:
                self._across_group(
                    stored_group_data, wt_name, chet_name,
                    session=session, trial_type=tt,
                    filename=f"Overlay_{session}_WT_vs_cHET_{self._tt_tag(tt)}"
                )

        # SAA1, SAA2, SAA3 — Time-Warped with global median
        for session in ['SAA1', 'SAA2', 'SAA3']:
            self._across_group_tw(
                stored_tw_across, wt_name, chet_name,
                session=session,
                filename=f"Overlay_{session}_WT_vs_cHET_{self._tt_tag('successful_tw')}"
            )

        # LTM1, LTM2 — failed + CS + AR (no warping)
        for session in ['LTM1', 'LTM2']:
            for tt in ['failed', 'successful_cs', 'successful_ar']:
                self._across_group(
                    stored_group_data, wt_name, chet_name,
                    session=session, trial_type=tt,
                    filename=f"Overlay_{session}_WT_vs_cHET_{self._tt_tag(tt)}"
                )

        # LTM1, LTM2 — Time-Warped with global median
        for session in ['LTM1', 'LTM2']:
            self._across_group_tw(
                stored_tw_across, wt_name, chet_name,
                session=session,
                filename=f"Overlay_{session}_WT_vs_cHET_{self._tt_tag('successful_tw')}"
            )

        self.logger.info(f"✓ Overlay PETHs saved to: {self.overlay_dir}")

    # ── Within-group plot ────────────────────────────────────────────────────

    def _within_group(self, stored_group_data, group_name, sessions,
                      session_styles, trial_type, filename):
        """
        Overlay multiple sessions for a single group.
        For successful_tw: each session line carries its own median_cs_duration
        which marks where the AR sits on the x-axis for that session.
        """
        short = GROUP_SHORT.get(group_name, group_name)
        lines = []

        for session in sessions:
            data = self._get_data(stored_group_data, group_name, session, trial_type)
            if data is None:
                self.logger.debug(
                    f"  No data: {group_name} {session} {trial_type}, skipping line"
                )
                continue

            mean, sem, N_mice, n_trials, time, median_cs = data
            style = session_styles.get(
                session, {'color': '#000000', 'linestyle': '-', 'linewidth': 2.0}
            )

            lines.append({
                'mean':      mean,
                'sem':       sem,
                'time':      time,
                'N':         N_mice,
                'n':         n_trials,
                'label':     session,
                'color':     style['color'],
                'linestyle': style['linestyle'],
                'linewidth': style['linewidth'],
                'median_cs': median_cs,
            })

        if not lines:
            self.logger.debug(f"  No lines to plot for {filename}, skipping")
            return

        title_group = f"{short} ({group_name})"
        title  = f"{title_group}\n{TRIAL_LABELS.get(trial_type, trial_type)}"
        xlabel = XLABEL.get(trial_type, 'Time (s)')

        self._render_and_save(lines, title, xlabel, filename,
                              is_timewarped=(trial_type == 'successful_tw'),
                              within=True)

    # ── Across-group plot ────────────────────────────────────────────────────

    def _across_group(self, stored_group_data, wt_name, chet_name,
                      session, trial_type, filename):
        """
        Overlay WT vs cHET for a single session and trial type.
        For successful_tw: each group line carries its own median_cs_duration.
        """
        lines = []

        for gname, short_key in [(wt_name, 'WT'), (chet_name, 'cHET')]:
            data = self._get_data(stored_group_data, gname, session, trial_type)
            if data is None:
                self.logger.debug(
                    f"  No data: {gname} {session} {trial_type}, skipping line"
                )
                continue

            mean, sem, N_mice, n_trials, time, median_cs = data
            style = ACROSS_GROUPS[short_key]

            lines.append({
                'mean':      mean,
                'sem':       sem,
                'time':      time,
                'N':         N_mice,
                'n':         n_trials,
                'label':     short_key,
                'color':     style['color'],
                'linestyle': style['linestyle'],
                'linewidth': style['linewidth'],
                'median_cs': median_cs,
            })

        if not lines:
            self.logger.debug(f"  No lines to plot for {filename}, skipping")
            return

        title  = f"{session} — WT vs cHET\n{TRIAL_LABELS.get(trial_type, trial_type)}"
        xlabel = XLABEL.get(trial_type, 'Time (s)')

        self._render_and_save(lines, title, xlabel, filename,
                              is_timewarped=(trial_type == 'successful_tw'),
                              within=False)


    # ── Within-group Time-Warped plot ────────────────────────────────────────

    def _within_group_tw(self, stored_tw_within, group_name,
                         session_group_key, sessions, session_styles, filename):
        """
        Overlay sessions for one group using pre-computed global-median TW data.
        All session lines share the same x-axis (same global_median_cs).
        """
        if stored_tw_within is None:
            self.logger.debug(f"  No TW-within data, skipping {filename}")
            return

        ctx = stored_tw_within.get(group_name, {}).get(session_group_key, {})
        if not ctx:
            self.logger.debug(f"  No within-TW context for {group_name} {session_group_key}")
            return

        global_median = ctx.get('global_median')
        short  = GROUP_SHORT.get(group_name, group_name)
        lines  = []

        for session in sessions:
            session_data = ctx.get(session, {})
            snippets_list = session_data.get('snippets_list', [])
            time          = session_data.get('time', None)
            if not snippets_list or time is None:
                continue

            mean, sem, N_mice, n_trials = _compute_stats(snippets_list)
            if mean is None:
                continue

            style = session_styles.get(
                session, {'color': '#000000', 'linestyle': '-', 'linewidth': 2.0}
            )
            lines.append({
                'mean':      mean,   'sem':       sem,
                'time':      time,   'N':         N_mice,
                'n':         n_trials,
                'label':     session,
                'color':     style['color'],
                'linestyle': style['linestyle'],
                'linewidth': style['linewidth'],
                'median_cs': global_median,   # same for all — single AR line
            })

        if not lines:
            self.logger.debug(f"  No lines for {filename}")
            return

        title = (f"{short} ({group_name})\n"
                 f"{TRIAL_LABELS['successful_tw']}  "
                 f"[global median CS = {global_median:.2f}s]")
        self._render_and_save(lines, title, XLABEL['successful_tw'],
                              filename, is_timewarped=True, within=True)

    # ── Across-group Time-Warped plot ────────────────────────────────────────

    def _across_group_tw(self, stored_tw_across, wt_name, chet_name,
                         session, filename):
        """
        Overlay WT vs cHET for one session using pre-computed global-median TW data.
        Both group lines share the same x-axis (same global_median_cs).
        """
        if stored_tw_across is None:
            self.logger.debug(f"  No TW-across data, skipping {filename}")
            return

        ctx = stored_tw_across.get(session, {})
        if not ctx:
            self.logger.debug(f"  No across-TW context for {session}")
            return

        global_median = ctx.get('global_median')
        lines = []

        for gname, short_key in [(wt_name, 'WT'), (chet_name, 'cHET')]:
            gdata         = ctx.get(gname, {})
            snippets_list = gdata.get('snippets_list', [])
            time          = gdata.get('time', None)
            if not snippets_list or time is None:
                continue

            mean, sem, N_mice, n_trials = _compute_stats(snippets_list)
            if mean is None:
                continue

            style = ACROSS_GROUPS[short_key]
            lines.append({
                'mean':      mean,   'sem':       sem,
                'time':      time,   'N':         N_mice,
                'n':         n_trials,
                'label':     short_key,
                'color':     style['color'],
                'linestyle': style['linestyle'],
                'linewidth': style['linewidth'],
                'median_cs': global_median,   # same for both groups
            })

        if not lines:
            self.logger.debug(f"  No lines for {filename}")
            return

        title = (f"{session}  —  WT vs cHET\n"
                 f"{TRIAL_LABELS['successful_tw']}  "
                 f"[global median CS = {global_median:.2f}s]")
        self._render_and_save(lines, title, XLABEL['successful_tw'],
                              filename, is_timewarped=True, within=False)

    # ── Core rendering ───────────────────────────────────────────────────────

    def _render_and_save(self, lines, title, xlabel, filename,
                         is_timewarped=False, within=True):
        """
        Draw overlaid mean +/- SEM lines and save as PDF + PNG.

        For time-warped plots:
          - Yellow shading over warped CS region (0 to mean of all median_cs values).
          - Per-line dotted vertical AR marker at each line's median_cs, same color.
          - Small italic annotation inside the CS region.

        Legend sits above the top-right corner of the axes box.
        """
        fig, ax = plt.subplots(figsize=(8, 5))

        # ── Time-warped CS shading (behind all traces) ───────────────────────
        ref_cs = None
        if is_timewarped:
            median_cs_values = [
                line['median_cs'] for line in lines
                if line.get('median_cs') is not None
            ]
            if median_cs_values:
                ref_cs = float(np.median(median_cs_values))
                ax.axvspan(0, ref_cs, color='#FBF887', alpha=0.25, zorder=0)

        # ── Plot each line ───────────────────────────────────────────────────
        for line in lines:
            mean      = line['mean']
            sem       = line['sem']
            time      = line['time']
            color_hex = line['color']
            ls        = line['linestyle']
            lw        = line['linewidth']
            label     = f"{line['label']} (n={line['n']}, N={line['N']})"

            ax.plot(time, mean, color=color_hex, linestyle=ls,
                    linewidth=lw, label=label, zorder=10)

            r, g, b = _hex_to_rgb(color_hex)
            ax.fill_between(time, mean - sem, mean + sem,
                            color=(r, g, b, 0.10), zorder=5)

            # Per-line AR marker for time-warped plots
            if is_timewarped and line.get('median_cs') is not None:
                ax.axvline(
                    line['median_cs'],
                    color=color_hex,
                    linewidth=1.0,
                    linestyle=':',
                    alpha=0.75,
                    zorder=8
                )

        # ── Reference lines ──────────────────────────────────────────────────
        ax.axhline(0, color='gray', linewidth=0.6, linestyle='-', alpha=0.4)
        ax.axvline(0, color='gray', linewidth=0.6, linestyle='--', alpha=0.4)

        # ── Time-warped annotation ───────────────────────────────────────────
        if is_timewarped and ref_cs is not None:
            ymin_ax, ymax_ax = ax.get_ylim()
            ax.text(
                ref_cs / 2, ymax_ax * 0.95,
                '← time-warped →',
                ha='center', va='top', fontsize=7,
                color='#8B7A00', style='italic', zorder=11
            )

        # ── Axis formatting ──────────────────────────────────────────────────
        ax.set_xlabel(xlabel, fontsize=11)
        ax.set_ylabel('ΔF/F (%)', fontsize=12)
        ax.set_title(title, fontsize=12, fontweight='bold')

        ax.legend(fontsize=10,
                  frameon=False,
                  loc='lower right',
                  bbox_to_anchor=(1.0, 1.0),
                  bbox_transform=ax.transAxes,
                  borderaxespad=0)

        ax.grid(False)
        plt.subplots_adjust(top=0.78, bottom=0.13, left=0.11, right=0.97)

        base_dir = self.within_dir if within else self.across_dir
        for ext, sub in [('png', 'pngs'), ('pdf', 'pdfs')]:
            path = base_dir / sub / f'{filename}.{ext}'
            try:
                fig.savefig(str(path), dpi=300, bbox_inches='tight')
                self.logger.debug(
                    f"  Saved: {'within' if within else 'across'}/{sub}/{path.name}"
                )
            except Exception as e:
                self.logger.error(f"  Failed to save {path.name}: {e}")

        plt.close(fig)

    # ── Helpers ──────────────────────────────────────────────────────────────

    def _get_data(self, stored_group_data, group_name, session, trial_type):
        """
        Retrieve and compute mean/SEM/N/n/time/median_cs for one combination.

        Returns:
            (mean, sem, N_mice, n_trials, time, median_cs) or None if missing.
            median_cs is None for non-time-warped trial types.
        """
        try:
            td = stored_group_data[group_name][session][trial_type]
            snippets_list = td.get('snippets_list', [])
            time          = td.get('time', None)
            if not snippets_list or time is None:
                return None
            mean, sem, N_mice, n_trials = _compute_stats(snippets_list)
            if mean is None:
                return None
            median_cs = td.get('median_cs_duration', None)
            return mean, sem, N_mice, n_trials, time, median_cs
        except KeyError:
            return None

    @staticmethod
    def _safe(name):
        """Make a group name filesystem-safe."""
        return name.replace(' ', '_')

    @staticmethod
    def _tt_tag(trial_type):
        """Short filesystem-safe tag for trial type."""
        return {
            'failed':        'Failed_Trials',
            'successful_cs': 'Successful_CS_Trials',
            'successful_ar': 'Successful_AR_Trials',
            'successful_tw': 'Successful_TW_Trials',
        }.get(trial_type, trial_type)