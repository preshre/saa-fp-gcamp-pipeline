"""
Group Behavior Panel Generator
================================
For each group × session × trial type (successful / failed), generates a
2-panel figure pooling ALL animals in that group:

  Top panel    : mean ± SEM % Freezing (step plot, blue)
  Bottom panel : mean ± SEM ΔF/F z-score (line, black)

Successful trials: time-warped axis  (pre-CS 5s | warped CS | post-AR 15s)
Failed trials:     fixed axis        (pre-CS 5s | CS 15s    | post-CS 15s)

Saved to:
  Group_Plots/{group_name}/Behavior_Panel/
    pngs/{group_name}_{session}_{Successful|Failed}_Group_Behavior_Panel.png
    pdfs/{group_name}_{session}_{Successful|Failed}_Group_Behavior_Panel.pdf
"""

import numpy as np
import logging
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


# ── group label ──────────────────────────────────────────────────────────────

GROUP_SHORT = {
    'PL_SIStag.GCaMP8m':          'WT',
    'PL_SIStag.Tsc2cHET.GCaMP8m': 'cHET',
}


class GroupBehaviorPanel:
    """
    Generate group-level freeze + neural behavior panels.
    """

    PRE_CS_SEC  = 5.0
    POST_AR_SEC = 15.0

    def __init__(self, output_dir, freeze_data_root=None):
        self.output_dir      = Path(output_dir)
        self.freeze_data_root = Path(freeze_data_root) if freeze_data_root else None
        self.logger           = logging.getLogger(self.__class__.__name__)

    # ── public entry ─────────────────────────────────────────────────────────

    def generate_all(self, all_results, cohort_data, stored_group_data,
                     stored_tw_within):
        """
        Generate group behavior panels for all groups × sessions × trial types.

        Args:
            all_results       : {mouse_id: {session: results_dict}}
            cohort_data       : from CohortParser
            stored_group_data : from GroupAnalyzer (for TW snippets + failed)
            stored_tw_within  : from GroupAnalyzer._build_tw_within_data
        """
        # Build mouse → group map
        mouse_group = {}
        for cohort_info in cohort_data.values():
            for animal in cohort_info['animals']:
                mouse_group[animal['animal']] = animal.get('group', '')

        # Collect unique non-excluded groups
        groups = sorted({
            g for g in mouse_group.values()
            if not g.lower().startswith('exclude')
            and g != 'PL_SIStag.Tsc2cKO.GCaMP8m'
        })

        saa_sessions = ['SAA1', 'SAA2', 'SAA3']
        ltm_sessions = ['LTM1', 'LTM2']

        for group_name in groups:
            short = GROUP_SHORT.get(group_name, group_name)
            self.logger.info(f"  Group behavior panels: {short}")

            for ctx_key, sessions in [('SAA', saa_sessions),
                                       ('LTM', ltm_sessions)]:

                tw_ctx = stored_tw_within.get(group_name, {}).get(ctx_key, {})
                global_median = tw_ctx.get('global_median')

                # ── Per-session panels ────────────────────────────────────
                for session in sessions:
                    # Successful (time-warped)
                    if global_median is not None:
                        try:
                            self._generate_successful(
                                all_results, mouse_group,
                                group_name, session,
                                stored_tw_within, ctx_key, global_median
                            )
                        except Exception as e:
                            self.logger.error(
                                f"  ✗ {short} {session} successful panel: {e}"
                            )

                    # Failed (fixed axis)
                    try:
                        self._generate_failed(
                            all_results, mouse_group,
                            group_name, session
                        )
                    except Exception as e:
                        self.logger.error(
                            f"  ✗ {short} {session} failed panel: {e}"
                        )

                # ── Overall pooled panels (all sessions in this context) ──
                # Successful overall
                if global_median is not None:
                    try:
                        self._generate_successful_overall(
                            all_results, mouse_group,
                            group_name, sessions, ctx_key,
                            stored_tw_within, global_median
                        )
                    except Exception as e:
                        self.logger.error(
                            f"  ✗ {short} {ctx_key} overall successful panel: {e}"
                        )

                # Failed overall
                try:
                    self._generate_failed_overall(
                        all_results, mouse_group,
                        group_name, sessions, ctx_key
                    )
                except Exception as e:
                    self.logger.error(
                        f"  ✗ {short} {ctx_key} overall failed panel: {e}"
                    )

    # ── successful panel ─────────────────────────────────────────────────────

    def _generate_successful(self, all_results, mouse_group,
                              group_name, session,
                              stored_tw_within, ctx_key, global_median):
        """
        Pool successful freeze + neural snippets across all mice in group.
        Neural: from stored_tw_within (already re-warped to global_median).
        Freeze: extracted directly from freeze CSV using TDT timestamps
                (cs_onset_abs, cs_offset_abs, t1 from all_results) — same
                approach as failed trials, no timing Excel dependency.
        """
        # ── Neural: from stored_tw_within ────────────────────────────────────
        tw_ctx    = stored_tw_within.get(group_name, {}).get(ctx_key, {})
        sess_data = tw_ctx.get(session, {})
        neural_list = sess_data.get('snippets_list', [])
        neural_time = sess_data.get('time', None)

        if not neural_list or neural_time is None:
            self.logger.debug(
                f"  No TW neural snippets for {group_name} {session}"
            )
            return

        neural_all = np.vstack(neural_list)

        # Slice to display window [-PRE_CS_SEC, global_median + POST_AR_SEC]
        disp_mask   = neural_time >= -self.PRE_CS_SEC
        neural_t    = neural_time[disp_mask]
        neural_disp = neural_all[:, disp_mask]
        n_trials    = len(neural_disp)

        # ── Freeze: exact same approach as behavior_peth_plotter.plot() ─────
        # Use cs_onset (relative) + t1, same as individual panel
        freeze_all      = []
        freeze_time_ref = None

        for mouse_id, mouse_results in all_results.items():
            if mouse_group.get(mouse_id, '') != group_name:
                continue
            session_res = mouse_results.get(session)
            if session_res is None:
                continue

            # Same inputs that behavior_peth_plotter.plot() receives
            cs_onset_times   = np.array(session_res.get('cs_onset', []))
            ar_times_all     = np.array(session_res.get('ar_times', []))
            t1               = session_res.get('t1', 0.0)
            tw_data          = session_res.get('snippets', {}).get('successful_tw')

            if (len(cs_onset_times) == 0 or len(ar_times_all) == 0
                    or tw_data is None):
                continue

            successful_indices = np.array(tw_data.get('trial_indices', []))
            if len(successful_indices) == 0:
                continue

            # NOTE: We use global_median (not per-mouse median_cs) so that all
            # freeze snippets are warped to the same CS length.  This is essential
            # for np.vstack() to succeed when pooling across mice.  The neural
            # snippets in stored_tw_within are already re-warped to global_median
            # for the same reason.  Per-mouse median_cs is NOT used here because
            # it produces variable-length arrays that silently break vstack.
            freeze_signal = self._load_freeze_signal(mouse_id, session)
            if freeze_signal is None:
                self.logger.debug(f"  No freeze CSV for {mouse_id} {session}")
                continue

            snips, ftime = self._extract_successful_freeze_snippets(
                freeze_signal,
                cs_onset_times,
                ar_times_all,
                t1,
                successful_indices,
                global_median   # ← was per-mouse median_cs; caused vstack shape mismatch
            )
            if snips is not None and len(snips) > 0:
                freeze_all.append(snips)
                if freeze_time_ref is None:
                    freeze_time_ref = ftime

        has_freeze = len(freeze_all) > 0 and freeze_time_ref is not None
        freeze_pooled = None
        if has_freeze:
            try:
                freeze_pooled = np.vstack(freeze_all)
            except ValueError:
                has_freeze = False

        fig = self._build_figure_successful(
            group_name, session,
            neural_t, neural_disp,
            freeze_pooled if has_freeze else None,
            freeze_time_ref if has_freeze else None,
            global_median, n_trials
        )
        self._save(fig, group_name, session, 'Successful')


    # ── freeze helpers (mirrors behavior_peth_plotter logic) ─────────────────

    def _load_freeze_signal(self, mouse_id, session):
        """
        Search freeze_data_root for freeze_{session}.csv, find mouse row,
        return 1-D array indexed by absolute session second.
        """
        import csv as csv_mod
        if self.freeze_data_root is None:
            return None

        csv_name = f'freeze_{session}.csv'
        for cohort_dir in sorted(self.freeze_data_root.iterdir()):
            if not cohort_dir.is_dir():
                continue
            csv_path = cohort_dir / csv_name
            if not csv_path.exists():
                continue
            try:
                with open(csv_path, 'r', newline='') as f:
                    rows = list(csv_mod.reader(f))
                if len(rows) < 4:
                    continue

                # Row 1: Onset → col_to_sec mapping
                col_to_sec = {}
                for col_idx, val in enumerate(rows[1]):
                    try:
                        col_to_sec[col_idx] = int(float(val.strip()))
                    except (ValueError, AttributeError):
                        pass
                if not col_to_sec:
                    continue

                max_sec = max(col_to_sec.values())
                signal  = np.full(max_sec + 2, np.nan)

                for row in rows[3:]:
                    if not row or str(row[0]).strip() != mouse_id:
                        continue
                    for col_idx, sec in col_to_sec.items():
                        if col_idx < len(row):
                            try:
                                signal[sec] = float(str(row[col_idx]).strip())
                            except (ValueError, AttributeError):
                                pass
                    return signal
            except Exception as e:
                self.logger.debug(f"  Error parsing {csv_path}: {e}")
        return None

    def _extract_successful_freeze_snippets(self, freeze_signal,
                                             cs_onset_times, ar_times,
                                             t1, successful_indices, median_cs):
        """
        Exact copy of behavior_peth_plotter._extract_freeze_snippets.
        Uses cs_onset (relative) + t1 = absolute freeze-CSV second.
        """
        n_pre    = int(self.PRE_CS_SEC)
        n_cs_tgt = max(1, int(round(median_cs)))
        n_post   = int(self.POST_AR_SEC)

        time_pre  = np.arange(-n_pre, 0, dtype=float)
        time_cs   = np.linspace(0, median_cs, n_cs_tgt, endpoint=False)
        time_post = np.linspace(median_cs, median_cs + self.POST_AR_SEC, n_post + 1)
        unified_time = np.concatenate([time_pre, time_cs, time_post])

        snippets = []
        sig_len  = len(freeze_signal)

        for idx in successful_indices:
            idx    = int(idx)
            cs_on  = float(cs_onset_times[idx])
            # ar_times is positionally aligned with successful_indices
            pos    = np.where(successful_indices == idx)[0]
            if len(pos) == 0:
                continue
            ar_t   = float(ar_times[pos[0]])

            cs_abs = cs_on + t1
            ar_abs = ar_t  + t1

            pre_start_sec  = int(np.floor(cs_abs - n_pre))
            pre_end_sec    = int(np.floor(cs_abs))
            cs_start_sec   = pre_end_sec
            cs_end_sec     = int(np.ceil(ar_abs))
            post_end_sec   = cs_end_sec + n_post

            if pre_start_sec < 0 or post_end_sec >= sig_len:
                continue

            pre_vals  = np.nan_to_num(freeze_signal[pre_start_sec:pre_end_sec],   nan=0.0)
            cs_vals   = np.nan_to_num(freeze_signal[cs_start_sec:cs_end_sec],     nan=0.0)
            post_vals = np.nan_to_num(freeze_signal[cs_end_sec:post_end_sec + 1], nan=0.0)

            if len(cs_vals) == 0:
                warped_cs = np.zeros(n_cs_tgt)
            elif len(cs_vals) == n_cs_tgt:
                warped_cs = cs_vals.copy()
            else:
                warped_cs = np.interp(
                    np.linspace(0, 1, n_cs_tgt),
                    np.linspace(0, 1, len(cs_vals)),
                    cs_vals
                )

            def fit(a, n):
                return a[:n] if len(a) >= n else np.concatenate([a, np.zeros(n-len(a))])

            pre_vals  = fit(pre_vals,  n_pre)
            post_vals = fit(post_vals, n_post + 1)
            snippets.append(np.concatenate([pre_vals, warped_cs, post_vals]))

        if not snippets:
            return None, None
        return np.array(snippets), unified_time

    def _build_figure_successful(self, group_name, session,
                                  neural_time, neural_snippets,
                                  freeze_snippets, freeze_time,
                                  global_median, n_trials):
        plt.rcParams.update({
            'font.family': 'Arial', 'font.size': 11,
            'axes.linewidth': 1.2, 'xtick.direction': 'out',
            'ytick.direction': 'out',
        })

        fig, (ax_freeze, ax_neural) = plt.subplots(
            2, 1, figsize=(9, 6),
            gridspec_kw={'height_ratios': [1, 1], 'hspace': 0.08},
            sharex=True
        )

        short = GROUP_SHORT.get(group_name, group_name)
        fig.suptitle(
            f'{short}  —  {session}  —  Successful Trials (Time-Warped)  '
            f'[Group, n = {n_trials} trials]',
            fontsize=13, fontweight='bold', y=0.98
        )

        x_min = -self.PRE_CS_SEC
        x_max = global_median + self.POST_AR_SEC

        for ax in (ax_freeze, ax_neural):
            ax.set_xlim(x_min, x_max)
            ax.axvspan(0, global_median, color='#FBF887', alpha=0.35,
                       zorder=0, linewidth=0)
            ax.axvline(0,            color='#BB1F1F', linewidth=1.5, zorder=5)
            ax.axvline(global_median, color='#2CA02C', linewidth=1.5, zorder=5)
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)

        # Freeze panel
        if freeze_snippets is not None and freeze_time is not None:
            f_mean = np.mean(freeze_snippets, axis=0)
            f_sem  = np.std(freeze_snippets,  axis=0) / np.sqrt(len(freeze_snippets))
            ax_freeze.step(freeze_time, f_mean, color='#1F77B4',
                           linewidth=1.8, where='post', zorder=10)
            ax_freeze.fill_between(freeze_time, f_mean - f_sem, f_mean + f_sem,
                                   color='#1F77B4', alpha=0.18, zorder=5, step='post')
        else:
            ax_freeze.text(0.5, 0.5, 'Freeze data not available',
                           transform=ax_freeze.transAxes,
                           ha='center', va='center', color='gray')

        ax_freeze.axhline(0, color='#AAAAAA', linewidth=0.8,
                          linestyle='--', zorder=1)
        ax_freeze.set_ylabel('% Freezing', fontsize=11, labelpad=6)
        ax_freeze.set_ylim(-5, 110)
        ax_freeze.set_yticks([0, 25, 50, 75, 100])

        lbl_y = 104
        ax_freeze.text(-self.PRE_CS_SEC / 2, lbl_y, 'Pre-CS',
                       ha='center', va='bottom', fontsize=8,
                       color='#888888', style='italic')
        ax_freeze.text(global_median / 2, lbl_y, '← warped →',
                       ha='center', va='bottom', fontsize=8,
                       color='#8B7A00', style='italic')
        ax_freeze.text(global_median + self.POST_AR_SEC / 2, lbl_y, 'Post-AR',
                       ha='center', va='bottom', fontsize=8,
                       color='#888888', style='italic')
        ax_freeze.text(0.98, 0.96, f'n = {n_trials} trials',
                       transform=ax_freeze.transAxes,
                       ha='right', va='top', fontsize=9, color='#444444')

        # Neural panel
        n_mean = np.mean(neural_snippets, axis=0)
        n_sem  = np.std(neural_snippets,  axis=0) / np.sqrt(len(neural_snippets))
        ax_neural.plot(neural_time, n_mean, color='black', linewidth=1.8, zorder=10)
        ax_neural.fill_between(neural_time, n_mean - n_sem, n_mean + n_sem,
                               color='black', alpha=0.15, zorder=5)
        ax_neural.axhline(0, color='#AAAAAA', linewidth=0.8,
                          linestyle='--', zorder=1)
        ax_neural.set_ylabel('ΔF/F (%)', fontsize=11, labelpad=6)
        ax_neural.yaxis.set_major_formatter(FormatStrFormatter('%.1f'))
        ax_neural.set_xlabel(
            'Time from CS Onset (s)  [CS period time-warped to median duration]',
            fontsize=10, labelpad=6
        )

        ax_neural.legend(
            handles=[
                Line2D([0],[0], color='#BB1F1F', lw=1.5, label='CS Onset'),
                Line2D([0],[0], color='#2CA02C', lw=1.5,
                       label=f'AR  (median = {global_median:.1f}s)'),
                Patch(facecolor='#FBF887', edgecolor='none',
                      alpha=0.7, label='CS period (warped)'),
            ],
            loc='upper right', fontsize=8.5,
            frameon=True, framealpha=0.85, edgecolor='#CCCCCC',
        )

        fig.subplots_adjust(left=0.10, right=0.97, top=0.93, bottom=0.10)
        return fig

    # ── failed panel ─────────────────────────────────────────────────────────

    def _generate_failed(self, all_results, mouse_group,
                          group_name, session):
        """
        Pool failed freeze + neural snippets across all mice in group.
        """
        neural_list  = []
        freeze_list  = []
        neural_t_ref = None
        freeze_t_ref = None

        for mouse_id, mouse_results in all_results.items():
            if mouse_group.get(mouse_id, '') != group_name:
                continue
            session_res = mouse_results.get(session)
            if session_res is None:
                continue

            # Neural
            failed_data = session_res.get('snippets', {}).get('failed')
            if failed_data and len(failed_data.get('snippets', [])) > 0:
                snips = failed_data['snippets']
                ftime = failed_data['time']
                # Slice to -5 to +30s
                disp_mask = ftime >= -5.0
                neural_list.append(snips[:, disp_mask])
                if neural_t_ref is None:
                    neural_t_ref = ftime[disp_mask]

            # Freeze — load directly from CSV using TDT timestamps
            cs_onset_abs = session_res.get('cs_onset_abs')
            t1           = session_res.get('t1')
            failed_data  = session_res.get('snippets', {}).get('failed', {})
            f_indices    = failed_data.get('trial_indices', [])

            if cs_onset_abs is not None and t1 is not None and len(f_indices) > 0:
                freeze_signal = self._load_freeze_signal(mouse_id, session)
                if freeze_signal is not None:
                    f_snips, f_time = self._extract_failed_freeze_snippets(
                        freeze_signal, np.array(cs_onset_abs), f_indices
                    )
                    if f_snips is not None and len(f_snips) > 0:
                        freeze_list.append(f_snips)
                        if freeze_t_ref is None:
                            freeze_t_ref = f_time

        if not neural_list:
            self.logger.debug(
                f"  No failed neural snippets for {group_name} {session}"
            )
            return

        try:
            neural_all = np.vstack(neural_list)
        except ValueError:
            return

        n_trials = len(neural_all)

        has_freeze = len(freeze_list) > 0 and freeze_t_ref is not None
        if has_freeze:
            try:
                freeze_pooled = np.vstack(freeze_list)
            except ValueError:
                has_freeze = False

        fig = self._build_figure_failed(
            group_name, session,
            neural_t_ref, neural_all,
            freeze_pooled if has_freeze else None,
            freeze_t_ref  if has_freeze else None,
            n_trials
        )

        self._save(fig, group_name, session, 'Failed')


    def _extract_failed_freeze_snippets(self, freeze_signal,
                                         cs_onset_abs, failed_indices):
        """
        Extract freeze snippets for failed trials using TDT timestamps.
        Fixed window: pre-CS (-5 to 0s) | CS (0 to 15s) | post-CS (15 to 30s)
        """
        PRE = 5; CS = 15; POST = 15
        sig_len  = len(freeze_signal)
        time_vec = np.arange(-PRE, CS + POST, dtype=float)
        snippets = []
        for idx in failed_indices:
            idx    = int(idx)
            if idx >= len(cs_onset_abs):
                continue
            cs_sec = int(np.floor(float(cs_onset_abs[idx])))
            start  = cs_sec - PRE
            end    = cs_sec + CS + POST
            if start < 0 or end > sig_len:
                continue
            vals = np.nan_to_num(freeze_signal[start:end], nan=0.0)
            if len(vals) != PRE + CS + POST:
                continue
            snippets.append(vals)
        if not snippets:
            return None, None
        return np.array(snippets), time_vec

    def _build_figure_failed(self, group_name, session,
                              neural_time, neural_snippets,
                              freeze_snippets, freeze_time,
                              n_trials):
        plt.rcParams.update({
            'font.family': 'Arial', 'font.size': 11,
            'axes.linewidth': 1.2, 'xtick.direction': 'out',
            'ytick.direction': 'out',
        })

        fig, (ax_freeze, ax_neural) = plt.subplots(
            2, 1, figsize=(9, 6),
            gridspec_kw={'height_ratios': [1, 1], 'hspace': 0.08},
            sharex=True
        )

        short = GROUP_SHORT.get(group_name, group_name)
        fig.suptitle(
            f'{short}  —  {session}  —  Failed Trials  '
            f'[Group, n = {n_trials} trials]',
            fontsize=13, fontweight='bold', y=0.98
        )

        x_min, x_max = -5.0, 30.0

        for ax in (ax_freeze, ax_neural):
            ax.set_xlim(x_min, x_max)
            ax.axvspan(0, 15, color='#FBF887', alpha=0.35, zorder=0, linewidth=0)
            ax.axvline(0,  color='#BB1F1F', linewidth=1.5, zorder=5)
            ax.axvline(15, color='#444444', linewidth=1.5,
                       linestyle='--', zorder=5)
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)

        # Freeze panel
        if freeze_snippets is not None and freeze_time is not None:
            f_mean = np.mean(freeze_snippets, axis=0)
            f_sem  = np.std(freeze_snippets,  axis=0) / np.sqrt(len(freeze_snippets))
            ax_freeze.step(freeze_time, f_mean, color='#1F77B4',
                           linewidth=1.8, where='post', zorder=10)
            ax_freeze.fill_between(freeze_time, f_mean - f_sem, f_mean + f_sem,
                                   color='#1F77B4', alpha=0.18, zorder=5, step='post')
        else:
            ax_freeze.text(0.5, 0.5, 'Freeze data not available',
                           transform=ax_freeze.transAxes,
                           ha='center', va='center', color='gray')

        ax_freeze.axhline(0, color='#AAAAAA', linewidth=0.8,
                          linestyle='--', zorder=1)
        ax_freeze.set_ylabel('% Freezing', fontsize=11, labelpad=6)
        ax_freeze.set_ylim(-5, 110)
        ax_freeze.set_yticks([0, 25, 50, 75, 100])

        lbl_y = 104
        ax_freeze.text(-2.5,  lbl_y, 'Pre-CS',
                       ha='center', va='bottom', fontsize=8,
                       color='#888888', style='italic')
        ax_freeze.text(7.5,   lbl_y, 'CS  (15s)',
                       ha='center', va='bottom', fontsize=8,
                       color='#8B7A00', style='italic')
        ax_freeze.text(22.5,  lbl_y, 'Post-CS',
                       ha='center', va='bottom', fontsize=8,
                       color='#888888', style='italic')
        ax_freeze.text(0.98, 0.96, f'n = {n_trials} trials',
                       transform=ax_freeze.transAxes,
                       ha='right', va='top', fontsize=9, color='#444444')

        # Neural panel
        n_mean = np.mean(neural_snippets, axis=0)
        n_sem  = np.std(neural_snippets,  axis=0) / np.sqrt(len(neural_snippets))
        ax_neural.plot(neural_time, n_mean, color='black', linewidth=1.8, zorder=10)
        ax_neural.fill_between(neural_time, n_mean - n_sem, n_mean + n_sem,
                               color='black', alpha=0.15, zorder=5)
        ax_neural.axhline(0, color='#AAAAAA', linewidth=0.8,
                          linestyle='--', zorder=1)
        ax_neural.set_ylabel('ΔF/F (%)', fontsize=11, labelpad=6)
        ax_neural.yaxis.set_major_formatter(FormatStrFormatter('%.1f'))
        ax_neural.set_xlabel('Time from CS Onset (s)', fontsize=10, labelpad=6)

        ax_neural.legend(
            handles=[
                Line2D([0],[0], color='#BB1F1F', lw=1.5, label='CS Onset'),
                Line2D([0],[0], color='#444444', lw=1.5,
                       linestyle='--', label='CS Offset / US (15s)'),
                Patch(facecolor='#FBF887', edgecolor='none',
                      alpha=0.7, label='CS period'),
            ],
            loc='upper right', fontsize=8.5,
            frameon=True, framealpha=0.85, edgecolor='#CCCCCC',
        )

        fig.subplots_adjust(left=0.10, right=0.97, top=0.93, bottom=0.10)
        return fig

    # ── overall pooled panels (all sessions in context) ──────────────────────

    def _generate_successful_overall(self, all_results, mouse_group,
                                      group_name, sessions, ctx_key,
                                      stored_tw_within, global_median):
        """
        Pool successful freeze + neural snippets across ALL sessions in ctx_key
        (e.g. SAA1+SAA2+SAA3 or LTM1+LTM2) for one group.

        Neural  : pulled from stored_tw_within for each session, vstacked.
        Freeze  : re-extracted from CSVs for every session, vstacked.
        Saved as e.g. WT_SAA_Overall_Successful_Group_Behavior_Panel.pdf
        """
        neural_list     = []
        freeze_list     = []
        neural_time_ref = None
        freeze_time_ref = None

        tw_ctx = stored_tw_within.get(group_name, {}).get(ctx_key, {})

        for session in sessions:
            # ── Neural ───────────────────────────────────────────────────
            sess_data   = tw_ctx.get(session, {})
            neural_snip = sess_data.get('snippets_list', [])
            neural_time = sess_data.get('time', None)

            if neural_snip and neural_time is not None:
                all_sess = np.vstack(neural_snip)
                disp_mask = neural_time >= -self.PRE_CS_SEC
                neural_list.append(all_sess[:, disp_mask])
                if neural_time_ref is None:
                    neural_time_ref = neural_time[disp_mask]

            # ── Freeze ───────────────────────────────────────────────────
            for mouse_id, mouse_results in all_results.items():
                if mouse_group.get(mouse_id, '') != group_name:
                    continue
                session_res = mouse_results.get(session)
                if session_res is None:
                    continue

                cs_onset_times   = np.array(session_res.get('cs_onset', []))
                ar_times_all     = np.array(session_res.get('ar_times', []))
                t1               = session_res.get('t1', 0.0)
                tw_data          = session_res.get('snippets', {}).get('successful_tw')

                if (len(cs_onset_times) == 0 or len(ar_times_all) == 0
                        or tw_data is None):
                    continue

                successful_indices = np.array(tw_data.get('trial_indices', []))
                if len(successful_indices) == 0:
                    continue

                freeze_signal = self._load_freeze_signal(mouse_id, session)
                if freeze_signal is None:
                    continue

                snips, ftime = self._extract_successful_freeze_snippets(
                    freeze_signal, cs_onset_times, ar_times_all,
                    t1, successful_indices,
                    global_median   # uniform warp target across all mice/sessions
                )
                if snips is not None and len(snips) > 0:
                    freeze_list.append(snips)
                    if freeze_time_ref is None:
                        freeze_time_ref = ftime

        if not neural_list:
            self.logger.debug(
                f"  No TW neural snippets for {group_name} {ctx_key} overall"
            )
            return

        try:
            neural_all = np.vstack(neural_list)
        except ValueError as e:
            self.logger.warning(
                f"  {group_name} {ctx_key} overall successful: "
                f"neural vstack failed — {e}"
            )
            return

        n_trials = len(neural_all)

        has_freeze    = len(freeze_list) > 0 and freeze_time_ref is not None
        freeze_pooled = None
        if has_freeze:
            try:
                freeze_pooled = np.vstack(freeze_list)
            except ValueError:
                has_freeze = False

        fig = self._build_figure_successful(
            group_name, f'{ctx_key} Overall',
            neural_time_ref, neural_all,
            freeze_pooled if has_freeze else None,
            freeze_time_ref if has_freeze else None,
            global_median, n_trials
        )
        self._save(fig, group_name, f'{ctx_key}_Overall', 'Successful')

    def _generate_failed_overall(self, all_results, mouse_group,
                                  group_name, sessions, ctx_key):
        """
        Pool failed freeze + neural snippets across ALL sessions in ctx_key
        (e.g. SAA1+SAA2+SAA3 or LTM1+LTM2) for one group.
        Saved as e.g. WT_SAA_Overall_Failed_Group_Behavior_Panel.pdf
        """
        neural_list  = []
        freeze_list  = []
        neural_t_ref = None
        freeze_t_ref = None

        for session in sessions:
            for mouse_id, mouse_results in all_results.items():
                if mouse_group.get(mouse_id, '') != group_name:
                    continue
                session_res = mouse_results.get(session)
                if session_res is None:
                    continue

                # Neural
                failed_data = session_res.get('snippets', {}).get('failed')
                if failed_data and len(failed_data.get('snippets', [])) > 0:
                    snips = failed_data['snippets']
                    ftime = failed_data['time']
                    disp_mask = ftime >= -5.0
                    neural_list.append(snips[:, disp_mask])
                    if neural_t_ref is None:
                        neural_t_ref = ftime[disp_mask]

                # Freeze
                cs_onset_abs = session_res.get('cs_onset_abs')
                t1           = session_res.get('t1')
                fd           = session_res.get('snippets', {}).get('failed', {})
                f_indices    = fd.get('trial_indices', [])

                if cs_onset_abs is not None and t1 is not None and len(f_indices) > 0:
                    freeze_signal = self._load_freeze_signal(mouse_id, session)
                    if freeze_signal is not None:
                        f_snips, f_time = self._extract_failed_freeze_snippets(
                            freeze_signal, np.array(cs_onset_abs), f_indices
                        )
                        if f_snips is not None and len(f_snips) > 0:
                            freeze_list.append(f_snips)
                            if freeze_t_ref is None:
                                freeze_t_ref = f_time

        if not neural_list:
            self.logger.debug(
                f"  No failed neural snippets for {group_name} {ctx_key} overall"
            )
            return

        try:
            neural_all = np.vstack(neural_list)
        except ValueError as e:
            self.logger.warning(
                f"  {group_name} {ctx_key} overall failed: "
                f"neural vstack failed — {e}"
            )
            return

        n_trials = len(neural_all)

        has_freeze    = len(freeze_list) > 0 and freeze_t_ref is not None
        freeze_pooled = None
        if has_freeze:
            try:
                freeze_pooled = np.vstack(freeze_list)
            except ValueError:
                has_freeze = False

        fig = self._build_figure_failed(
            group_name, f'{ctx_key} Overall',
            neural_t_ref, neural_all,
            freeze_pooled if has_freeze else None,
            freeze_t_ref  if has_freeze else None,
            n_trials
        )
        self._save(fig, group_name, f'{ctx_key}_Overall', 'Failed')

    # ── save ─────────────────────────────────────────────────────────────────

    def _save(self, fig, group_name, session, trial_label):
        """Save to Group_Plots/{group}/Behavior_Panel/pngs and /pdfs."""
        save_dir = (self.output_dir / 'Group_Plots'
                    / group_name / 'Behavior_Panel')
        short    = GROUP_SHORT.get(group_name, group_name)
        fname    = f'{short}_{session}_{trial_label}_Group_Behavior_Panel'

        png_dir = save_dir / 'pngs'
        pdf_dir = save_dir / 'pdfs'
        png_dir.mkdir(parents=True, exist_ok=True)
        pdf_dir.mkdir(parents=True, exist_ok=True)

        fig.savefig(str(png_dir / fname) + '.png', dpi=300, bbox_inches='tight')
        fig.savefig(str(pdf_dir / fname) + '.pdf', dpi=300, bbox_inches='tight')
        plt.close(fig)
        self.logger.info(f"  Saved group panel: {short}/{session}/{trial_label}")