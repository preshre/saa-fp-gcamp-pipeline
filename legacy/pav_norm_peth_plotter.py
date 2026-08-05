"""
Pavlovian-Normalized PETH Plotter
===================================
For each mouse, computes a Pavlovian baseline = mean z-score over the first
120 seconds of the PAVLOVIAN session (pre-tone period, since t1 = cs_onset-120s).
This value is subtracted from every snippet for that mouse across all sessions,
so that y=0 represents the mouse's true resting baseline rather than the
session mean.

Mice without a PAVLOVIAN session are skipped entirely.

Generates (all in Pav_Normalized/ folder, nothing existing is touched):

Individual plots (per mouse × session):
  Pav_Normalized/Individual_Plots/{mouse_id}/PETH/
    {mouse_id}_{session}_Failed_PavNorm_PETH.pdf/.png
    {mouse_id}_{session}_Successful_TW_PavNorm_PETH.pdf/.png

Group plots (per group × session):
  Pav_Normalized/Group_Plots/{group_name}/PETH/
    Group_{group}_{session}_Failed_PavNorm_PETH.pdf/.png
    Group_{group}_{session}_Successful_TW_PavNorm_PETH.pdf/.png

Overlay plots (sessions overlaid per group, WT vs cHET per session):
  Pav_Normalized/Overlay_PETHs/within_construct/{pngs,pdfs}/
  Pav_Normalized/Overlay_PETHs/across_construct/{pngs,pdfs}/
"""

import re
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
import logging
from pathlib import Path

# ── Style constants (matching overlay_peth_plotter.py exactly) ───────────────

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
GROUP_LABEL = {
    'PL_SIStag.GCaMP8m':          'WT',
    'PL_SIStag.Tsc2cHET.GCaMP8m': 'cHET',
    'PL_SIStag.Tsc2cKO.GCaMP8m':  'KO',
}


def _short_group(raw_group):
    if raw_group.lower().startswith('exclude'):
        m = re.search(r'\[(.+?)\]', raw_group)
        true = m.group(1).strip() if m else raw_group
    else:
        true = raw_group
    return GROUP_LABEL.get(true, true)


def _hex_to_rgb(h):
    h = h.lstrip('#')
    return tuple(int(h[i:i+2], 16) / 255.0 for i in (0, 2, 4))


def _group_stats(snippets_list):
    """Mean-of-means convention: N = mice, n = total trials."""
    valid = [s for s in snippets_list if s is not None and len(s) > 0]
    if not valid:
        return None, None, 0, 0
    mouse_means = [np.mean(s, axis=0) for s in valid]
    arr  = np.array(mouse_means)
    mean = np.mean(arr, axis=0)
    sem  = np.std(arr, axis=0, ddof=0) / np.sqrt(len(arr))
    return mean, sem, len(valid), sum(len(s) for s in valid)


def _rewarp(snippet, cs_dur, target_dur, fs):
    """
    Rewarp successful_full snippet (-15 to +30s) so CS spans target_dur.
    Returns rewarped 1D array or None.
    """
    n_pre    = int(15.0 * fs)
    n_cs_tgt = max(1, int(np.round(target_dur * fs)))
    n_post   = int(15.0 * fs)

    cs_start = n_pre
    cs_end   = cs_start + max(1, int(np.round(float(cs_dur) * fs)))
    post_end = cs_end + n_post

    if cs_end > len(snippet) or post_end > len(snippet):
        return None

    pre_sig  = snippet[:n_pre]
    cs_sig   = snippet[cs_start:cs_end]
    post_sig = snippet[cs_end:post_end]

    if len(cs_sig) == 0:
        warped_cs = np.zeros(n_cs_tgt)
    elif len(cs_sig) == n_cs_tgt:
        warped_cs = cs_sig.copy()
    else:
        warped_cs = np.interp(
            np.linspace(0, 1, n_cs_tgt),
            np.linspace(0, 1, len(cs_sig)),
            cs_sig
        )

    def _fit(a, n):
        return a[:n] if len(a) >= n else np.concatenate([a, np.zeros(n - len(a))])

    return np.concatenate([_fit(pre_sig, n_pre), warped_cs, _fit(post_sig, n_post)])


def _make_tw_time(target_dur, fs):
    n_pre    = int(15.0 * fs)
    n_cs_tgt = max(1, int(np.round(target_dur * fs)))
    n_post   = int(15.0 * fs)
    return np.concatenate([
        np.linspace(-15.0, 0.0,          n_pre,    endpoint=False),
        np.linspace(0.0,   target_dur,   n_cs_tgt, endpoint=False),
        np.linspace(target_dur, target_dur + 15.0, n_post),
    ])


class PavNormPETHPlotter:
    """
    Generate Pavlovian-normalized PETH plots.
    Call generate_all() — it handles individual, group, and overlay plots.
    """

    def __init__(self, output_dir):
        self.output_dir  = Path(output_dir)
        self.base        = self.output_dir / 'Pav_Normalized'
        self.indiv_base  = self.base / 'Individual_Plots'
        self.group_base  = self.base / 'Group_Plots'
        self.overlay_base = self.base / 'Overlay_PETHs'
        self.within_dir  = self.overlay_base / 'within_construct'
        self.across_dir  = self.overlay_base / 'across_construct'
        for d in [
            self.within_dir / 'pngs', self.within_dir / 'pdfs',
            self.across_dir / 'pngs', self.across_dir / 'pdfs',
        ]:
            d.mkdir(parents=True, exist_ok=True)
        self.logger = logging.getLogger(self.__class__.__name__)

    # ── Public entry ──────────────────────────────────────────────────────────

    def generate_all(self, all_results, cohort_data, stored_tw_within=None):
        """
        Args:
            all_results      : {mouse_id: {session: results_dict}}
            cohort_data      : from CohortParser
            stored_tw_within : {group_name: {ctx: {'global_median': float, ...}}}
                               used only to get global_median per group/context
        """
        self.logger.info("Generating Pavlovian-normalized PETH plots...")

        # ── Step 1: compute per-mouse Pavlovian offsets ───────────────────────
        pav_offsets = self._compute_pav_offsets(all_results)
        if not pav_offsets:
            self.logger.warning("No Pavlovian offsets found — skipping Pav-norm plots")
            return
        self.logger.info(
            f"  Pavlovian offsets computed for {len(pav_offsets)} mice"
        )

        # ── Step 2: build mouse metadata ─────────────────────────────────────
        mouse_meta = {}
        for cohort_info in cohort_data.values():
            for animal in cohort_info['animals']:
                mid = animal['animal']
                mouse_meta[mid] = {
                    'group':    _short_group(animal.get('group', '')),
                    'excluded': animal.get('exclude', False),
                    'raw_group': animal.get('group', ''),
                }

        wt_name   = 'PL_SIStag.GCaMP8m'
        chet_name = 'PL_SIStag.Tsc2cHET.GCaMP8m'

        # ── Step 3: individual plots ──────────────────────────────────────────
        n_indiv = 0
        for mouse_id, mouse_results in sorted(all_results.items()):
            if mouse_id not in pav_offsets:
                continue
            meta = mouse_meta.get(mouse_id, {})
            if meta.get('excluded', False):
                continue
            offset = pav_offsets[mouse_id]

            for ctx, sessions, global_median in self._ctx_sessions(
                    stored_tw_within, mouse_meta.get(mouse_id, {}).get('raw_group', '')):
                for session in sessions:
                    session_res = mouse_results.get(session)
                    if session_res is None:
                        continue

                    # Failed individual
                    self._plot_individual_failed(
                        mouse_id, session, session_res, offset
                    )

                    # Successful TW individual
                    self._plot_individual_tw(
                        mouse_id, session, session_res, offset,
                        global_median
                    )
                    n_indiv += 1

        self.logger.info(f"  Individual plots: {n_indiv} sessions processed")

        # ── Step 4: group + overlay plots ────────────────────────────────────
        for ctx, sessions, ctx_styles in [
            ('SAA', ['SAA1','SAA2','SAA3'], SAA_SESSIONS),
            ('LTM', ['LTM1','LTM2'],        LTM_SESSIONS),
        ]:
            for group_name in [wt_name, chet_name]:
                short = GROUP_LABEL.get(group_name, group_name)
                gm = self._get_global_median(stored_tw_within, group_name, ctx)

                # Collect normalized snippets per session
                failed_by_session = {}
                tw_by_session     = {}
                tw_time_ref       = None

                for session in sessions:
                    f_snips, f_time, t_snips, t_time = self._collect_session_snippets(
                        all_results, mouse_meta, pav_offsets,
                        group_name, session, gm
                    )
                    if f_snips:
                        failed_by_session[session] = (f_snips, f_time)
                    if t_snips:
                        tw_by_session[session] = t_snips
                        if tw_time_ref is None and t_time is not None:
                            tw_time_ref = t_time

                # Group plots (per session)
                for session in sessions:
                    if session in failed_by_session:
                        snips, t = failed_by_session[session]
                        self._plot_group_failed(group_name, short, session, snips, t)
                    if session in tw_by_session and tw_time_ref is not None:
                        snips = tw_by_session[session]
                        self._plot_group_tw(
                            group_name, short, session,
                            snips, tw_time_ref, gm
                        )

                # Overlay: within-group (sessions on same plot)
                self._overlay_within_failed(
                    group_name, short, ctx,
                    failed_by_session, ctx_styles
                )
                if tw_time_ref is not None:
                    self._overlay_within_tw(
                        group_name, short, ctx,
                        tw_by_session, tw_time_ref, ctx_styles, gm
                    )

            # Overlay: across-group (WT vs cHET per session)
            for session in sessions:
                self._overlay_across_failed(
                    all_results, mouse_meta, pav_offsets,
                    wt_name, chet_name, session
                )
                gm_wt   = self._get_global_median(stored_tw_within, wt_name, ctx)
                gm_chet = self._get_global_median(stored_tw_within, chet_name, ctx)
                gm_across = np.mean([g for g in [gm_wt, gm_chet] if g])
                self._overlay_across_tw(
                    all_results, mouse_meta, pav_offsets,
                    wt_name, chet_name, session, gm_wt, gm_chet, gm_across
                )

        self.logger.info(f"  ✓ Pav-normalized plots saved to: {self.base}")

    # ── Offset computation ────────────────────────────────────────────────────

    def _compute_pav_offsets(self, all_results):
        """
        For each mouse, read pre_cs_mean_120s from the PAVLOVIAN session.
        Returns {mouse_id: offset_float}.
        """
        offsets = {}
        for mouse_id, mouse_results in all_results.items():
            pav_res = mouse_results.get('PAVLOVIAN')
            if pav_res is None:
                self.logger.debug(f"  {mouse_id}: no PAVLOVIAN session, skipped")
                continue
            val = pav_res.get('pre_cs_mean_120s')
            if val is None:
                self.logger.warning(
                    f"  {mouse_id}: PAVLOVIAN session missing pre_cs_mean_120s key"
                )
                continue
            offsets[mouse_id] = float(val)
            self.logger.debug(f"  {mouse_id}: Pav offset = {val:.4f}")
        return offsets

    def _collect_session_snippets(self, all_results, mouse_meta, pav_offsets,
                                   group_name, session, global_median):
        """
        Collect Pav-normalized snippets for one group × session.
        Returns (failed_list, failed_time, tw_list, tw_time).
        """
        short = GROUP_LABEL.get(group_name, group_name)
        failed_snips = []
        failed_time  = None
        tw_snips     = []
        tw_time      = None
        fs_default   = 1017.25

        for mouse_id, mouse_results in sorted(all_results.items()):
            meta = mouse_meta.get(mouse_id, {})
            if meta.get('excluded', False):
                continue
            if GROUP_LABEL.get(meta.get('raw_group', ''), '') != short:
                if _short_group(meta.get('raw_group','')) != short:
                    continue
            if mouse_id not in pav_offsets:
                continue

            session_res = mouse_results.get(session)
            if session_res is None:
                continue

            offset = pav_offsets[mouse_id]
            fs     = session_res.get('sampling_rate', fs_default)
            snips  = session_res.get('snippets', {})

            # Failed
            fd = snips.get('failed')
            if fd is not None and len(fd.get('snippets', [])) > 0:
                arr = fd['snippets'] - offset   # subtract scalar from 2D array
                failed_snips.append(arr)
                if failed_time is None:
                    failed_time = fd['time']

            # Successful TW (rebuild from successful_full + warp)
            sf = snips.get('successful_full')
            if (sf is not None and len(sf.get('snippets', [])) > 0
                    and global_median is not None):
                cs_durations = sf['cs_durations']
                rewarped = []
                for snippet, cs_dur in zip(sf['snippets'], cs_durations):
                    w = _rewarp(snippet - offset, float(cs_dur), global_median, fs)
                    if w is not None:
                        rewarped.append(w)
                if rewarped:
                    tw_snips.append(np.array(rewarped))
                    if tw_time is None:
                        tw_time = _make_tw_time(global_median, fs)

        return failed_snips, failed_time, tw_snips, tw_time

    # ── Context/session helper ────────────────────────────────────────────────

    def _ctx_sessions(self, stored_tw_within, raw_group):
        """Yield (ctx, sessions, global_median) for each context."""
        grp = _short_group(raw_group)
        # Find the full group name from stored_tw_within
        gname = None
        if stored_tw_within:
            for k in stored_tw_within:
                if GROUP_LABEL.get(k, k) == grp:
                    gname = k
                    break
        for ctx, sessions in [('SAA', ['SAA1','SAA2','SAA3']),
                               ('LTM', ['LTM1','LTM2'])]:
            gm = None
            if stored_tw_within and gname:
                gm = stored_tw_within.get(gname, {}).get(ctx, {}).get('global_median')
            yield ctx, sessions, gm

    def _get_global_median(self, stored_tw_within, group_name, ctx):
        if stored_tw_within is None:
            return None
        return stored_tw_within.get(group_name, {}).get(ctx, {}).get('global_median')

    # ── Individual: failed ────────────────────────────────────────────────────

    def _plot_individual_failed(self, mouse_id, session, session_res, offset):
        snips = session_res.get('snippets', {}).get('failed')
        if snips is None or len(snips.get('snippets', [])) == 0:
            return
        arr  = snips['snippets'] - offset
        time = snips['time']

        mean = np.mean(arr, axis=0)
        sem  = np.std(arr,  axis=0) / np.sqrt(len(arr))
        n    = len(arr)

        fig, ax = plt.subplots(figsize=(8, 5))
        ax.axvspan(0, 15, color='#FBF887', alpha=0.35, zorder=0, label='CS Period')
        ax.plot(time, mean, 'k-', linewidth=2,
                label=f'Mean ± SEM (n={n} trials)', zorder=10)
        ax.fill_between(time, mean-sem, mean+sem, color='gray', alpha=0.3)
        ax.axhline(0, color='gray', lw=0.8, ls='-', alpha=0.4)
        ax.axvline(0, color='#BB1F1F', lw=1.5, label='CS Onset', zorder=6)
        ax.axvline(15, color='#040404', lw=1.5, ls='--', label='US (15s)', zorder=6)
        self._format(ax,
                     f'{mouse_id} — {session} — Failed Trials\n'
                     f'(Pav-normalized, offset={offset:.3f})',
                     'Time from CS Onset (s)')
        ax.legend(loc='center left', bbox_to_anchor=(1.02, 0.5),
                  fontsize=9, frameon=False)
        plt.tight_layout()
        self._save_indiv(fig, mouse_id,
                         f'{mouse_id}_{session}_Failed_PavNorm_PETH')

    # ── Individual: successful TW ─────────────────────────────────────────────

    def _plot_individual_tw(self, mouse_id, session, session_res,
                             offset, global_median):
        snips = session_res.get('snippets', {}).get('successful_tw')
        if snips is None or len(snips.get('snippets', [])) == 0:
            return
        arr  = snips['snippets'] - offset
        time = snips['time']
        gm   = snips.get('median_cs_duration', global_median)
        if gm is None:
            return

        mean = np.mean(arr, axis=0)
        sem  = np.std(arr,  axis=0) / np.sqrt(len(arr))
        n    = len(arr)

        fig, ax = plt.subplots(figsize=(10, 5))
        ax.axvspan(0, gm, color='#FBF887', alpha=0.35, zorder=0,
                   label='CS Period (warped)')
        ax.plot(time, mean, 'k-', linewidth=2,
                label=f'Mean ± SEM (n={n} trials)', zorder=10)
        ax.fill_between(time, mean-sem, mean+sem, color='gray', alpha=0.3)
        ax.axhline(0, color='gray', lw=0.8, ls='-', alpha=0.4)
        ax.axvline(0, color='#BB1F1F', lw=1.5, label='CS Onset', zorder=6)
        ax.axvline(gm, color='#66CC66', lw=1.5,
                   label=f'AR (median={gm:.1f}s)', zorder=6)
        ymax = ax.get_ylim()[1]
        ax.text(gm / 2, ymax * 0.95, '← time-warped →',
                ha='center', va='top', fontsize=7,
                color='#8B7A00', style='italic')
        self._format(ax,
                     f'{mouse_id} — {session} — Successful Trials (TW)\n'
                     f'(Pav-normalized, offset={offset:.3f})',
                     'Time from CS Onset (s) [CS time-warped to median]')
        ax.legend(loc='center left', bbox_to_anchor=(1.02, 0.5),
                  fontsize=9, frameon=False)
        plt.tight_layout()
        self._save_indiv(fig, mouse_id,
                         f'{mouse_id}_{session}_Successful_TW_PavNorm_PETH')

    # ── Group: failed ─────────────────────────────────────────────────────────

    def _plot_group_failed(self, group_name, short, session, snips_list, time):
        mean, sem, N, n = _group_stats(snips_list)
        if mean is None:
            return

        fig, ax = plt.subplots(figsize=(8, 5))
        ax.axvspan(0, 15, color='#FBF887', alpha=0.35, zorder=0)
        ax.plot(time, mean, 'k-', linewidth=2,
                label=f'Group Mean ± SEM (n={N} mice, {n} trials)', zorder=10)
        ax.fill_between(time, mean-sem, mean+sem, color='gray', alpha=0.3)
        ax.axhline(0, color='gray', lw=0.8, ls='-', alpha=0.4)
        ax.axvline(0, color='#BB1F1F', lw=1.5, label='CS Onset', zorder=6)
        ax.axvline(15, color='#040404', lw=1.5, ls='--', label='US (15s)', zorder=6)
        self._format(ax,
                     f'{short} — {session} — Failed Trials (Pav-Normalized)',
                     'Time from CS Onset (s)')
        ax.legend(loc='center left', bbox_to_anchor=(1.02, 0.5),
                  fontsize=10, frameon=False)
        plt.tight_layout()
        self._save_group(fig, group_name,
                         f'Group_{group_name}_{session}_Failed_PavNorm_PETH')

    # ── Group: successful TW ──────────────────────────────────────────────────

    def _plot_group_tw(self, group_name, short, session,
                       snips_list, time, global_median):
        mean, sem, N, n = _group_stats(snips_list)
        if mean is None or global_median is None:
            return

        fig, ax = plt.subplots(figsize=(10, 5))
        ax.axvspan(0, global_median, color='#FBF887', alpha=0.35, zorder=0,
                   label='CS Period (warped)')
        ax.plot(time, mean, 'k-', linewidth=2,
                label=f'Group Mean ± SEM (n={N} mice, {n} trials)', zorder=10)
        ax.fill_between(time, mean-sem, mean+sem, color='gray', alpha=0.3)
        ax.axhline(0, color='gray', lw=0.8, ls='-', alpha=0.4)
        ax.axvline(0, color='#BB1F1F', lw=1.5, label='CS Onset', zorder=6)
        ax.axvline(global_median, color='#66CC66', lw=1.5,
                   label=f'AR (median={global_median:.1f}s)', zorder=6)
        ymax = ax.get_ylim()[1]
        ax.text(global_median / 2, ymax * 0.95, '← time-warped →',
                ha='center', va='top', fontsize=7,
                color='#8B7A00', style='italic')
        self._format(ax,
                     f'{short} — {session} — Successful Trials TW (Pav-Normalized)',
                     'Time from CS Onset (s) [CS time-warped to median]')
        ax.legend(loc='center left', bbox_to_anchor=(1.02, 0.5),
                  fontsize=10, frameon=False)
        plt.tight_layout()
        self._save_group(fig, group_name,
                         f'Group_{group_name}_{session}_Successful_TW_PavNorm_PETH')

    # ── Overlay: within-group failed ─────────────────────────────────────────

    def _overlay_within_failed(self, group_name, short, ctx,
                                failed_by_session, styles):
        lines = []
        for session, (snips, time) in failed_by_session.items():
            mean, sem, N, n = _group_stats(snips)
            if mean is None:
                continue
            s = styles.get(session, {'color':'#000','linestyle':'-','linewidth':2})
            lines.append(dict(mean=mean, sem=sem, time=time, N=N, n=n,
                              label=session, color=s['color'],
                              linestyle=s['linestyle'], linewidth=s['linewidth']))
        if not lines:
            return
        title = f"{short}\nFailed Trials — {ctx} Sessions (Pav-Normalized)"
        fname = f"PavNorm_{group_name.replace(' ','_')}_{ctx}_Failed_Overlay"
        self._render_overlay(lines, title, 'Time from CS Onset (s)',
                             fname, within=True, is_tw=False, cs_end=15.0)

    # ── Overlay: within-group TW ──────────────────────────────────────────────

    def _overlay_within_tw(self, group_name, short, ctx,
                            tw_by_session, time, styles, global_median):
        lines = []
        for session, snips in tw_by_session.items():
            mean, sem, N, n = _group_stats(snips)
            if mean is None:
                continue
            s = styles.get(session, {'color':'#000','linestyle':'-','linewidth':2})
            lines.append(dict(mean=mean, sem=sem, time=time, N=N, n=n,
                              label=session, color=s['color'],
                              linestyle=s['linestyle'], linewidth=s['linewidth'],
                              ar_line=global_median))
        if not lines:
            return
        gm_str = f'{global_median:.2f}s' if global_median else 'N/A'
        title  = (f"{short}\nSuccessful TW — {ctx} Sessions (Pav-Normalized)\n"
                  f"global median = {gm_str}")
        fname  = f"PavNorm_{group_name.replace(' ','_')}_{ctx}_Successful_TW_Overlay"
        self._render_overlay(lines, title,
                             'Time from CS Onset (s) [CS time-warped to median]',
                             fname, within=True, is_tw=True,
                             cs_end=global_median or 5.0)

    # ── Overlay: across-group failed ──────────────────────────────────────────

    def _overlay_across_failed(self, all_results, mouse_meta, pav_offsets,
                                wt_name, chet_name, session):
        lines = []
        for group_name, key in [(wt_name,'WT'), (chet_name,'cHET')]:
            # Determine context from session name
            ctx = 'SAA' if 'SAA' in session else 'LTM'
            snips, time, _, _ = self._collect_session_snippets(
                all_results, mouse_meta, pav_offsets,
                group_name, session, None
            )
            mean, sem, N, n = _group_stats(snips)
            if mean is None:
                continue
            s = ACROSS_GROUPS[key]
            lines.append(dict(mean=mean, sem=sem, time=time, N=N, n=n,
                              label=key, color=s['color'],
                              linestyle=s['linestyle'], linewidth=s['linewidth']))
        if not lines:
            return
        title = f"{session} — WT vs cHET — Failed Trials (Pav-Normalized)"
        fname = f"PavNorm_{session}_WT_vs_cHET_Failed"
        self._render_overlay(lines, title, 'Time from CS Onset (s)',
                             fname, within=False, is_tw=False, cs_end=15.0)

    # ── Overlay: across-group TW ──────────────────────────────────────────────

    def _overlay_across_tw(self, all_results, mouse_meta, pav_offsets,
                            wt_name, chet_name, session,
                            gm_wt, gm_chet, gm_across):
        lines = []
        time_ref = None
        for group_name, key, gm in [(wt_name,'WT',gm_wt), (chet_name,'cHET',gm_chet)]:
            if gm is None:
                continue
            _, _, tw_snips, tw_time = self._collect_session_snippets(
                all_results, mouse_meta, pav_offsets,
                group_name, session, gm
            )
            mean, sem, N, n = _group_stats(tw_snips)
            if mean is None:
                continue
            if time_ref is None:
                time_ref = tw_time
            s = ACROSS_GROUPS[key]
            lines.append(dict(mean=mean, sem=sem, time=time_ref, N=N, n=n,
                              label=key, color=s['color'],
                              linestyle=s['linestyle'], linewidth=s['linewidth'],
                              ar_line=gm))
        if not lines or time_ref is None:
            return
        gm_str = f'{gm_across:.2f}s' if gm_across else 'N/A'
        title  = (f"{session} — WT vs cHET — Successful TW (Pav-Normalized)\n"
                  f"global median ≈ {gm_str}")
        fname  = f"PavNorm_{session}_WT_vs_cHET_Successful_TW"
        self._render_overlay(lines, title,
                             'Time from CS Onset (s) [CS time-warped to median]',
                             fname, within=False, is_tw=True,
                             cs_end=gm_across or 5.0)

    # ── Core overlay renderer ─────────────────────────────────────────────────

    def _render_overlay(self, lines, title, xlabel, filename,
                        within, is_tw, cs_end):
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.axvspan(0, cs_end, color='#FBF887', alpha=0.25, zorder=0)

        for line in lines:
            r, g, b = _hex_to_rgb(line['color'])
            label   = f"{line['label']} (n={line['n']}, N={line['N']})"
            ax.plot(line['time'], line['mean'],
                    color=line['color'], linestyle=line['linestyle'],
                    linewidth=line['linewidth'], label=label, zorder=10)
            ax.fill_between(line['time'],
                            line['mean'] - line['sem'],
                            line['mean'] + line['sem'],
                            color=(r, g, b, 0.10), zorder=5)
            if is_tw and line.get('ar_line') is not None:
                ax.axvline(line['ar_line'], color=line['color'],
                           lw=1.0, ls=':', alpha=0.75, zorder=8)

        ax.axhline(0, color='gray', lw=0.6, ls='-', alpha=0.4)
        ax.axvline(0, color='gray', lw=0.8, ls='--', alpha=0.5)

        if is_tw:
            ar_vals = [l['ar_line'] for l in lines if l.get('ar_line')]
            if ar_vals:
                ref  = float(np.median(ar_vals))
                ymax = ax.get_ylim()[1]
                ax.text(ref / 2, ymax * 0.95, '← time-warped →',
                        ha='center', va='top', fontsize=7,
                        color='#8B7A00', style='italic', zorder=11)

        self._format(ax, title, xlabel)
        ax.legend(fontsize=9, frameon=False, loc='lower right',
                  bbox_to_anchor=(1.0, 1.0), bbox_transform=ax.transAxes,
                  borderaxespad=0)
        ax.grid(False)
        plt.subplots_adjust(top=0.82, bottom=0.13, left=0.11, right=0.97)

        base = self.within_dir if within else self.across_dir
        self._save_file(fig, base, filename)

    # ── Formatting and saving ─────────────────────────────────────────────────

    def _format(self, ax, title, xlabel):
        ax.set_xlabel(xlabel, fontsize=12)
        ax.set_ylabel('Z-score (Pav-normalized)', fontsize=12)
        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.yaxis.set_major_formatter(FormatStrFormatter('%.1f'))
        ax.xaxis.set_major_formatter(FormatStrFormatter('%.1f'))
        ax.grid(False)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    def _save_indiv(self, fig, mouse_id, filename):
        d = self.indiv_base / mouse_id / 'PETH'
        self._save_file(fig, d, filename)

    def _save_group(self, fig, group_name, filename):
        d = self.group_base / group_name / 'PETH'
        self._save_file(fig, d, filename)

    def _save_file(self, fig, base_dir, filename):
        for sub, ext in [('pngs','png'), ('pdfs','pdf')]:
            path = Path(base_dir) / sub / f'{filename}.{ext}'
            path.parent.mkdir(parents=True, exist_ok=True)
            try:
                fig.savefig(str(path), dpi=300, bbox_inches='tight')
            except Exception as e:
                self.logger.error(f"Failed to save {path.name}: {e}")
        plt.close(fig)