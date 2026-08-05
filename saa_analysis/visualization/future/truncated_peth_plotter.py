"""
Truncated CS + Post-CS PETH Plotter  (Task 1)
===============================================
For BOTH failed and successful trials, shows only:
  2s of CS  +  10s of Post-CS/Post-AR  →  x-axis [0, 12s]

Generates TWO types of plots:

1. Individual plots  (one per group × session × trial type)
   Saved to: Overlay_PETHs/Truncated_CS_PostCS/Individual/{pngs,pdfs}/
   Style matches existing peth_plotter.py (black mean, gray SEM)

2. Overlay plots  (sessions overlaid per group, WT vs cHET per session)
   Saved to: Overlay_PETHs/Truncated_CS_PostCS/within_construct/{pngs,pdfs}/
             Overlay_PETHs/Truncated_CS_PostCS/across_construct/{pngs,pdfs}/
   Style matches existing overlay_peth_plotter.py (colored lines per session/group)

Nothing existing is modified.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import logging
from pathlib import Path

# ── Constants ────────────────────────────────────────────────────────────────

CS_SHOW      = 2.0   # seconds of CS to show
POST_WINDOW  = 10.0  # seconds of post-CS/post-AR to show
X_MAX        = CS_SHOW + POST_WINDOW   # = 12.0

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


def _hex_to_rgb(h):
    h = h.lstrip('#')
    return tuple(int(h[i:i+2], 16) / 255.0 for i in (0, 2, 4))


def _stats(snippets_list):
    """Compute mean and SEM across mice (mean-of-means convention)."""
    valid = [s for s in snippets_list if len(s) > 0]
    if not valid:
        return None, None, 0, 0
    mouse_means = [np.mean(s, axis=0) for s in valid]
    arr  = np.array(mouse_means)
    mean = np.mean(arr, axis=0)
    sem  = np.std(arr,  axis=0, ddof=0) / np.sqrt(len(arr))
    return mean, sem, len(valid), sum(len(s) for s in valid)


class TruncatedPETHPlotter:

    def __init__(self, output_dir):
        self.output_dir = Path(output_dir)
        self.base       = self.output_dir / 'Overlay_PETHs' / 'Truncated_CS_PostCS'
        self.indiv_dir  = self.base / 'Individual'
        self.within_dir = self.base / 'within_construct'
        self.across_dir = self.base / 'across_construct'
        for d in [
            self.indiv_dir  / 'pngs', self.indiv_dir  / 'pdfs',
            self.within_dir / 'pngs', self.within_dir / 'pdfs',
            self.across_dir / 'pngs', self.across_dir / 'pdfs',
        ]:
            d.mkdir(parents=True, exist_ok=True)
        self.logger = logging.getLogger(self.__class__.__name__)

    # ── Public entry ──────────────────────────────────────────────────────────

    def generate_all(self, stored_group_data,
                     stored_tw_within=None, stored_tw_across=None):
        self.logger.info(
            f"Generating truncated (2s CS + 10s Post) PETH plots..."
        )
        wt   = 'PL_SIStag.GCaMP8m'
        chet = 'PL_SIStag.Tsc2cHET.GCaMP8m'

        # ── Individual plots ─────────────────────────────────────────────────
        for gname in [wt, chet]:
            short = GROUP_SHORT.get(gname, gname)
            for ctx, sessions, ctx_styles in [
                ('SAA', ['SAA1','SAA2','SAA3'], SAA_SESSIONS),
                ('LTM', ['LTM1','LTM2'],        LTM_SESSIONS),
            ]:
                for session in sessions:
                    # Failed individual
                    self._individual_failed(
                        stored_group_data, gname, session, short
                    )
                    # Successful TW individual
                    self._individual_tw(
                        stored_tw_within, gname, ctx, session, short
                    )

        # ── Overlay: within-group (sessions on same plot) ────────────────────
        for gname in [wt, chet]:
            self._overlay_failed(
                stored_group_data, gname,
                ['SAA1','SAA2','SAA3'], SAA_SESSIONS,
                f"Truncated_{self._safe(gname)}_SAA_Failed_Overlay"
            )
            self._overlay_tw(
                stored_tw_within, gname, 'SAA',
                ['SAA1','SAA2','SAA3'], SAA_SESSIONS,
                f"Truncated_{self._safe(gname)}_SAA_Successful_TW_Overlay"
            )
            self._overlay_failed(
                stored_group_data, gname,
                ['LTM1','LTM2'], LTM_SESSIONS,
                f"Truncated_{self._safe(gname)}_LTM_Failed_Overlay"
            )
            self._overlay_tw(
                stored_tw_within, gname, 'LTM',
                ['LTM1','LTM2'], LTM_SESSIONS,
                f"Truncated_{self._safe(gname)}_LTM_Successful_TW_Overlay"
            )

        # ── Overlay: across-group (WT vs cHET per session) ───────────────────
        for session in ['SAA1','SAA2','SAA3','LTM1','LTM2']:
            self._across_failed(
                stored_group_data, wt, chet, session,
                f"Truncated_{session}_WT_vs_cHET_Failed"
            )
            self._across_tw(
                stored_tw_across, wt, chet, session,
                f"Truncated_{session}_WT_vs_cHET_Successful_TW"
            )

        self.logger.info(f"  ✓ Truncated PETHs saved to: {self.base}")

    # ── Individual: failed ────────────────────────────────────────────────────

    def _individual_failed(self, stored_group_data, gname, session, short):
        try:
            td = stored_group_data[gname][session]['failed']
        except KeyError:
            return
        sl = td.get('snippets_list', [])
        t  = td.get('time', None)
        if not sl or t is None:
            return
        mean, sem, N, n = _stats(sl)
        if mean is None:
            return
        title = f"{short} — {session} — Failed Trials\n(2s CS + 10s Post-CS)"
        fname = f"Truncated_{self._safe(gname)}_{session}_Failed"
        self._render_individual(mean, sem, t, title,
                                'Time from CS Onset (s)',
                                fname, cs_end=CS_SHOW, is_tw=False)

    # ── Individual: successful TW ─────────────────────────────────────────────

    def _individual_tw(self, stored_tw_within, gname, ctx, session, short):
        if stored_tw_within is None:
            return
        ctx_data = stored_tw_within.get(gname, {}).get(ctx, {})
        gm = ctx_data.get('global_median')
        if gm is None:
            return
        sd = ctx_data.get(session, {})
        sl = sd.get('snippets_list', [])
        t  = sd.get('time', None)
        if not sl or t is None:
            return
        mean, sem, N, n = _stats(sl)
        if mean is None:
            return
        title = (f"{short} — {session} — Successful Trials (Time-Warped)\n"
                 f"(2s CS + 10s Post-AR | global median = {gm:.2f}s)")
        fname = f"Truncated_{self._safe(gname)}_{session}_Successful_TW"
        self._render_individual(mean, sem, t, title,
                                'Time from CS Onset (s) [CS time-warped to median]',
                                fname, cs_end=CS_SHOW, is_tw=True, ar_line=gm)

    # ── Overlay: failed (sessions on same plot, 1 group) ─────────────────────

    def _overlay_failed(self, stored_group_data, gname,
                        sessions, styles, filename):
        short = GROUP_SHORT.get(gname, gname)
        lines = []
        for session in sessions:
            try:
                td = stored_group_data[gname][session]['failed']
            except KeyError:
                continue
            sl = td.get('snippets_list', [])
            t  = td.get('time', None)
            if not sl or t is None:
                continue
            mean, sem, N, n = _stats(sl)
            if mean is None:
                continue
            s = styles.get(session, {'color':'#000','linestyle':'-','linewidth':2})
            lines.append(dict(mean=mean, sem=sem, time=t, N=N, n=n,
                              label=session, color=s['color'],
                              linestyle=s['linestyle'], linewidth=s['linewidth'],
                              ar_line=None))
        if not lines:
            return
        title = f"{short} — Failed Trials (2s CS + 10s Post-CS)"
        self._render_overlay(lines, title, 'Time from CS Onset (s)',
                             filename, within=True, cs_end=CS_SHOW, is_tw=False)

    # ── Overlay: successful TW (sessions on same plot, 1 group) ──────────────

    def _overlay_tw(self, stored_tw_within, gname, ctx_key,
                    sessions, styles, filename):
        if stored_tw_within is None:
            return
        ctx = stored_tw_within.get(gname, {}).get(ctx_key, {})
        gm  = ctx.get('global_median')
        if gm is None:
            return
        short = GROUP_SHORT.get(gname, gname)
        lines = []
        for session in sessions:
            sd = ctx.get(session, {})
            sl = sd.get('snippets_list', [])
            t  = sd.get('time', None)
            if not sl or t is None:
                continue
            mean, sem, N, n = _stats(sl)
            if mean is None:
                continue
            s = styles.get(session, {'color':'#000','linestyle':'-','linewidth':2})
            lines.append(dict(mean=mean, sem=sem, time=t, N=N, n=n,
                              label=session, color=s['color'],
                              linestyle=s['linestyle'], linewidth=s['linewidth'],
                              ar_line=gm))
        if not lines:
            return
        title = (f"{short} — Successful Trials Time-Warped\n"
                 f"(2s CS + 10s Post-AR | global median = {gm:.2f}s)")
        self._render_overlay(lines, title,
                             'Time from CS Onset (s) [CS time-warped to median]',
                             filename, within=True, cs_end=CS_SHOW, is_tw=True)

    # ── Across: failed (WT vs cHET, 1 session) ────────────────────────────────

    def _across_failed(self, stored_group_data, wt, chet, session, filename):
        lines = []
        for gname, key in [(wt,'WT'), (chet,'cHET')]:
            try:
                td = stored_group_data[gname][session]['failed']
            except KeyError:
                continue
            sl = td.get('snippets_list', [])
            t  = td.get('time', None)
            if not sl or t is None:
                continue
            mean, sem, N, n = _stats(sl)
            if mean is None:
                continue
            s = ACROSS_GROUPS[key]
            lines.append(dict(mean=mean, sem=sem, time=t, N=N, n=n,
                              label=key, color=s['color'],
                              linestyle=s['linestyle'], linewidth=s['linewidth'],
                              ar_line=None))
        if not lines:
            return
        title = f"{session} — WT vs cHET — Failed Trials (2s CS + 10s Post-CS)"
        self._render_overlay(lines, title, 'Time from CS Onset (s)',
                             filename, within=False, cs_end=CS_SHOW, is_tw=False)

    # ── Across: successful TW (WT vs cHET, 1 session) ─────────────────────────

    def _across_tw(self, stored_tw_across, wt, chet, session, filename):
        if stored_tw_across is None:
            return
        ctx = stored_tw_across.get(session, {})
        gm  = ctx.get('global_median')
        if gm is None:
            return
        lines = []
        for gname, key in [(wt,'WT'), (chet,'cHET')]:
            gd = ctx.get(gname, {})
            sl = gd.get('snippets_list', [])
            t  = gd.get('time', None)
            if not sl or t is None:
                continue
            mean, sem, N, n = _stats(sl)
            if mean is None:
                continue
            s = ACROSS_GROUPS[key]
            lines.append(dict(mean=mean, sem=sem, time=t, N=N, n=n,
                              label=key, color=s['color'],
                              linestyle=s['linestyle'], linewidth=s['linewidth'],
                              ar_line=gm))
        if not lines:
            return
        title = (f"{session} — WT vs cHET — Successful Trials (Time-Warped)\n"
                 f"(2s CS + 10s Post-AR | global median = {gm:.2f}s)")
        self._render_overlay(lines, title,
                             'Time from CS Onset (s) [CS time-warped to median]',
                             filename, within=False, cs_end=CS_SHOW, is_tw=True)

    # ── Core renderers ────────────────────────────────────────────────────────

    def _render_individual(self, mean, sem, time, title, xlabel,
                           filename, cs_end, is_tw, ar_line=None):
        """Individual plot: black mean, gray SEM, x=[0, X_MAX]."""
        mask   = (time >= 0) & (time <= X_MAX)
        t_plot = time[mask]
        m_plot = mean[mask]
        s_plot = sem[mask]
        if len(t_plot) == 0:
            return

        fig, ax = plt.subplots(figsize=(8, 5))

        # CS shading (first cs_end seconds)
        ax.axvspan(0, min(cs_end, X_MAX), color='#FBF887',
                   alpha=0.35, zorder=0, label='CS Period')

        ax.plot(t_plot, m_plot, 'k-', linewidth=2,
                label=f'Group Mean ± SEM', zorder=10)
        ax.fill_between(t_plot, m_plot - s_plot, m_plot + s_plot,
                        color='gray', alpha=0.3, zorder=5)

        ax.axhline(0, color='gray', linewidth=0.6, linestyle='-', alpha=0.4)
        ax.axvline(0, color='#BB1F1F', linewidth=1.5, zorder=6, label='CS Onset')

        if is_tw and ar_line is not None:
            ax.axvline(ar_line, color='#66CC66', linewidth=1.5,
                       linestyle='-', zorder=6,
                       label=f'AR (median={ar_line:.1f}s)')

        ax.set_xlim(0, X_MAX)
        ax.set_xlabel(xlabel, fontsize=11)
        ax.set_ylabel('Z-score', fontsize=12)
        ax.set_title(title, fontsize=11, fontweight='bold')
        ax.legend(loc='center left', bbox_to_anchor=(1.02, 0.5),
                  fontsize=9, frameon=False)
        ax.grid(False)
        plt.tight_layout()

        self._save(fig, self.indiv_dir, filename)

    def _render_overlay(self, lines, title, xlabel, filename,
                        within, cs_end, is_tw):
        """Overlay plot: colored lines per session/group, x=[0, X_MAX]."""
        fig, ax = plt.subplots(figsize=(8, 5))

        ax.axvspan(0, min(cs_end, X_MAX), color='#FBF887',
                   alpha=0.25, zorder=0)

        for line in lines:
            mask   = (line['time'] >= 0) & (line['time'] <= X_MAX)
            t_plot = line['time'][mask]
            m_plot = line['mean'][mask]
            s_plot = line['sem'][mask]
            if len(t_plot) == 0:
                continue

            r, g, b = _hex_to_rgb(line['color'])
            label   = f"{line['label']} (n={line['n']}, N={line['N']})"

            ax.plot(t_plot, m_plot,
                    color=line['color'], linestyle=line['linestyle'],
                    linewidth=line['linewidth'], label=label, zorder=10)
            ax.fill_between(t_plot, m_plot - s_plot, m_plot + s_plot,
                            color=(r, g, b, 0.10), zorder=5)

            if is_tw and line.get('ar_line') is not None:
                ax.axvline(line['ar_line'], color=line['color'],
                           linewidth=1.0, linestyle=':', alpha=0.75, zorder=8)

        ax.axhline(0, color='gray', linewidth=0.6, linestyle='-', alpha=0.4)
        ax.axvline(0, color='gray', linewidth=0.8, linestyle='--', alpha=0.5)

        if is_tw:
            ar_vals = [l['ar_line'] for l in lines if l.get('ar_line')]
            if ar_vals:
                ref = float(np.median(ar_vals))
                ymax = ax.get_ylim()[1]
                ax.text(ref / 2, ymax * 0.95, '← time-warped →',
                        ha='center', va='top', fontsize=7,
                        color='#8B7A00', style='italic', zorder=11)

        ax.set_xlim(0, X_MAX)
        ax.set_xlabel(xlabel, fontsize=11)
        ax.set_ylabel('Z-score', fontsize=12)
        ax.set_title(title, fontsize=11, fontweight='bold')
        ax.legend(fontsize=9, frameon=False, loc='lower right',
                  bbox_to_anchor=(1.0, 1.0), bbox_transform=ax.transAxes,
                  borderaxespad=0)
        ax.grid(False)
        plt.subplots_adjust(top=0.82, bottom=0.13, left=0.11, right=0.97)

        base = self.within_dir if within else self.across_dir
        self._save(fig, base, filename)

    def _save(self, fig, base_dir, filename):
        for ext, sub in [('png','pngs'), ('pdf','pdfs')]:
            path = base_dir / sub / f'{filename}.{ext}'
            try:
                fig.savefig(str(path), dpi=300, bbox_inches='tight')
            except Exception as e:
                self.logger.error(f"Failed to save {path.name}: {e}")
        plt.close(fig)

    @staticmethod
    def _safe(name):
        return name.replace(' ', '_')