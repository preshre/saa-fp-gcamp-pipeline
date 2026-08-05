"""
Trial History PCA Analysis
===========================
Investigates whether the preceding trial type (failed vs. successful)
influences neural signal intensity during the CS epoch, using PCA to
visualize clustering and PERMANOVA to formally test separation.

For each group × context combination:
  - Pools all trials across mice (excluding QC-flagged mice)
  - Assigns preceding trial label to each trial (N-1)
  - Extracts per-trial features: CS peak z-score, CS AUC
  - Runs PCA on the 2D feature space
  - Colors points by preceding trial type
  - Runs PERMANOVA to test whether clusters are statistically separated
  - Saves PCA scatter plot + summary stats Excel

Outputs saved to:
  {output_dir}/Trial_History_PCA/
    WT_SAA_TrialHistory_PCA.pdf/.png
    cHET_SAA_TrialHistory_PCA.pdf/.png
    WT_LTM_TrialHistory_PCA.pdf/.png
    cHET_LTM_TrialHistory_PCA.pdf/.png
    Combined_SAA_TrialHistory_PCA.pdf/.png
    Combined_LTM_TrialHistory_PCA.pdf/.png
    Trial_History_PCA_Stats.xlsx

IMPORTANT: This file is standalone — it does NOT modify any existing
pipeline files. Call it from run_analysis.py after group analysis.
"""

import numpy as np
import logging
import re
from pathlib import Path
from collections import defaultdict

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

try:
    from scipy.integrate import trapezoid as trapz
except ImportError:
    from scipy.integrate import trapz

from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side

# ── Group label helpers (mirrors cs_auc_writer.py) ───────────────────────────

GROUP_LABEL = {
    'PL_SIStag.GCaMP8m':          'WT',
    'PL_SIStag.Tsc2cHET.GCaMP8m': 'cHET',
    'PL_SIStag.Tsc2cKO.GCaMP8m':  'KO',
}

COLORS = {
    'failed':     '#E07B39',   # orange — preceding trial was failed
    'successful': '#4A90D9',   # blue   — preceding trial was successful
}

MARKERS = {
    'WT':   'o',
    'cHET': 's',
}


def _short_group(raw_group):
    """Return bare WT/cHET/KO label, stripping Exclude prefix."""
    if raw_group.lower().startswith('exclude'):
        m = re.search(r'\[(.+?)\]', raw_group)
        true = m.group(1).strip() if m else raw_group
    else:
        true = raw_group
    return GROUP_LABEL.get(true, true)


# ── Main class ────────────────────────────────────────────────────────────────

class TrialHistoryPCA:
    """
    Compute and visualize PCA of CS-epoch neural features,
    colored by preceding trial type.
    """

    # CS window for feature extraction (seconds, relative to CS onset)
    CS_START = 0.0
    CS_END   = 15.0   # use full CS window; for successful trials clips at cs_duration

    def __init__(self, output_dir):
        self.output_dir = Path(output_dir) / 'Trial_History_PCA'
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.logger = logging.getLogger(self.__class__.__name__)

    # ── Public entry ──────────────────────────────────────────────────────────

    def run(self, all_results, cohort_data):
        """
        Args:
            all_results : {mouse_id: {session: results_dict}}
            cohort_data : from CohortParser
        """
        # Build mouse → (short_group, excluded) lookup
        mouse_meta = {}
        for cohort_info in cohort_data.values():
            for animal in cohort_info['animals']:
                mid = animal['animal']
                mouse_meta[mid] = {
                    'group':    _short_group(animal.get('group', '')),
                    'excluded': animal.get('exclude', False),
                }

        all_stats = []   # collected for Excel output

        for context, sessions in [
            ('SAA', ['SAA1', 'SAA2', 'SAA3']),
            ('LTM', ['LTM1', 'LTM2']),
        ]:
            # Collect features per group
            group_data = defaultdict(list)   # group_label → list of trial dicts

            for mouse_id, mouse_results in all_results.items():
                meta = mouse_meta.get(mouse_id, {})
                if meta.get('excluded', False):
                    continue
                grp = meta.get('group', 'Unknown')
                if grp in ('KO', 'Unknown'):
                    continue

                for session in sessions:
                    session_res = mouse_results.get(session)
                    if session_res is None:
                        continue

                    trials = self._extract_trial_features(
                        mouse_id, grp, session, session_res
                    )
                    group_data[grp].extend(trials)

            if not group_data:
                self.logger.warning(f"No data for {context}, skipping PCA")
                continue

            # ── Per-group plots ───────────────────────────────────────────
            for grp, trials in group_data.items():
                if len(trials) < 10:
                    self.logger.warning(
                        f"  {grp} {context}: only {len(trials)} trials, skipping"
                    )
                    continue
                stats = self._run_pca_and_plot(
                    trials, grp, context,
                    title=f'{grp}  —  {context}  —  Trial History PCA',
                    filename=f'{grp}_{context}_TrialHistory_PCA',
                )
                stats['Group'] = grp
                stats['Context'] = context
                all_stats.append(stats)
                self.logger.info(
                    f"  ✓ {grp} {context}: n={stats['n_total']} trials "
                    f"({stats['n_preceded_failed']} prec-failed, "
                    f"{stats['n_preceded_successful']} prec-successful), "
                    f"PERMANOVA p={stats['permanova_p']:.4f}"
                )

            # ── Combined plot (both groups, different marker shapes) ───────
            all_trials = []
            for trials in group_data.values():
                all_trials.extend(trials)

            if len(all_trials) >= 10:
                stats_combined = self._run_pca_and_plot(
                    all_trials, 'Combined', context,
                    title=f'WT + cHET  —  {context}  —  Trial History PCA',
                    filename=f'Combined_{context}_TrialHistory_PCA',
                    combined=True,
                )
                stats_combined['Group'] = 'Combined'
                stats_combined['Context'] = context
                all_stats.append(stats_combined)

        # ── Write summary stats Excel ─────────────────────────────────────
        if all_stats:
            self._write_stats_excel(all_stats)
            self.logger.info("  ✓ Trial History PCA complete")

    # ── Feature extraction ────────────────────────────────────────────────────

    def _extract_trial_features(self, mouse_id, group, session, session_res):
        """
        Extract per-trial features from a single session.

        Features per trial:
          - peak_zscore : max z-score during CS epoch
          - cs_auc      : AUC during CS epoch (trapezoidal)
          - preceding   : type of the immediately preceding trial ('failed'/'successful')
          - trial_type  : type of this trial
          - mouse_id, group, session for bookkeeping

        First trial of each session is skipped (no preceding trial).

        Returns:
            list of dicts
        """
        trial_classifications = session_res.get('trial_classifications', [])
        if len(trial_classifications) < 2:
            return []

        trials_out = []

        # ── Successful trials ─────────────────────────────────────────────
        sf = session_res.get('snippets', {}).get('successful_full')
        if sf is not None and len(sf.get('snippets', [])) > 0:
            snippets     = sf['snippets']
            cs_durations = sf['cs_durations']
            trial_indices = sf.get('trial_indices',
                                   list(range(len(snippets))))

            # Build full time vector for successful_full (-15 to +30s)
            fs = session_res.get('sampling_rate', 1017.25)
            n_total = snippets.shape[1] if snippets.ndim == 2 else len(snippets[0])
            full_time = np.linspace(-15.0, -15.0 + n_total / fs, n_total)

            for snippet, cs_dur, t_idx in zip(
                    snippets, cs_durations, trial_indices):

                t_idx = int(t_idx)
                if t_idx == 0:
                    continue   # no preceding trial

                # Preceding trial type
                prec_tc = trial_classifications[t_idx - 1]
                preceding = (prec_tc.get('type', 'unknown')
                             if isinstance(prec_tc, dict) else str(prec_tc))
                if preceding not in ('failed', 'successful'):
                    continue

                # CS window: 0 to cs_duration (actual avoidance time)
                cs_end = min(float(cs_dur), self.CS_END)
                cs_mask = (full_time >= self.CS_START) & (full_time < cs_end)
                if not np.any(cs_mask):
                    continue

                cs_sig  = snippet[cs_mask]
                cs_time = full_time[cs_mask]

                peak = float(np.max(cs_sig))
                auc  = float(trapz(cs_sig, cs_time))

                trials_out.append({
                    'mouse_id':   mouse_id,
                    'group':      group,
                    'session':    session,
                    'trial_idx':  t_idx,
                    'trial_type': 'successful',
                    'preceding':  preceding,
                    'peak':       peak,
                    'auc':        auc,
                })

        # ── Failed trials ─────────────────────────────────────────────────
        fd = session_res.get('snippets', {}).get('failed')
        if fd is not None and len(fd.get('snippets', [])) > 0:
            snippets     = fd['snippets']
            snippet_time = fd['time']    # e.g. -15 to +30s
            trial_indices = fd.get('trial_indices',
                                   list(range(len(snippets))))

            for snippet, t_idx in zip(snippets, trial_indices):
                t_idx = int(t_idx)
                if t_idx == 0:
                    continue

                prec_tc = trial_classifications[t_idx - 1]
                preceding = (prec_tc.get('type', 'unknown')
                             if isinstance(prec_tc, dict) else str(prec_tc))
                if preceding not in ('failed', 'successful'):
                    continue

                cs_mask = ((snippet_time >= self.CS_START) &
                           (snippet_time < self.CS_END))
                if not np.any(cs_mask):
                    continue

                cs_sig  = snippet[cs_mask]
                cs_time = snippet_time[cs_mask]

                peak = float(np.max(cs_sig))
                auc  = float(trapz(cs_sig, cs_time))

                trials_out.append({
                    'mouse_id':   mouse_id,
                    'group':      group,
                    'session':    session,
                    'trial_idx':  t_idx,
                    'trial_type': 'failed',
                    'preceding':  preceding,
                    'peak':       peak,
                    'auc':        auc,
                })

        return trials_out

    # ── PCA + plot ────────────────────────────────────────────────────────────

    def _run_pca_and_plot(self, trials, group, context,
                          title, filename, combined=False):
        """
        Run PCA on (peak, AUC) features, color by preceding trial type.
        Run PERMANOVA for separation test.
        Save PDF + PNG.

        Returns stats dict.
        """
        # ── Assemble feature matrix ───────────────────────────────────────
        peaks      = np.array([t['peak']      for t in trials])
        aucs       = np.array([t['auc']       for t in trials])
        preceding  = np.array([t['preceding'] for t in trials])
        groups_arr = np.array([t['group']     for t in trials])

        # Remove NaN / Inf
        valid = np.isfinite(peaks) & np.isfinite(aucs)
        peaks     = peaks[valid]
        aucs      = aucs[valid]
        preceding = preceding[valid]
        groups_arr = groups_arr[valid]

        X = np.column_stack([peaks, aucs])

        # Standardize
        scaler = StandardScaler()
        X_sc   = scaler.fit_transform(X)

        # PCA
        pca = PCA(n_components=2)
        X_pca = pca.fit_transform(X_sc)

        # ── PERMANOVA (simplified: F-statistic from between/within SS) ────
        # Uses the Pseudo-F statistic approach on Euclidean distances
        perm_p, pseudo_f = self._permanova(X_sc, preceding, n_perm=999)

        # ── Count groups ─────────────────────────────────────────────────
        mask_f = preceding == 'failed'
        mask_s = preceding == 'successful'
        n_f    = int(np.sum(mask_f))
        n_s    = int(np.sum(mask_s))

        # ── Figure ───────────────────────────────────────────────────────
        plt.rcParams.update({
            'font.family':    'Arial',
            'font.size':      11,
            'axes.linewidth': 1.2,
        })

        fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

        # --- Panel 1: PCA scatter ---
        ax = axes[0]
        for prec_label, mask in [('Preceded by Failed', mask_f),
                                  ('Preceded by Successful', mask_s)]:
            color = COLORS['failed'] if 'Failed' in prec_label else COLORS['successful']
            if combined:
                for grp_label in ['WT', 'cHET']:
                    gmask = mask & (groups_arr == grp_label)
                    marker = MARKERS.get(grp_label, 'o')
                    ax.scatter(X_pca[gmask, 0], X_pca[gmask, 1],
                               c=color, marker=marker, alpha=0.55,
                               s=40, linewidths=0.3, edgecolors='white',
                               label=f'{prec_label} ({grp_label})',
                               zorder=3)
            else:
                ax.scatter(X_pca[mask, 0], X_pca[mask, 1],
                           c=color, alpha=0.55, s=45,
                           linewidths=0.3, edgecolors='white',
                           label=prec_label, zorder=3)

        ax.axhline(0, color='#AAAAAA', lw=0.8, ls='--')
        ax.axvline(0, color='#AAAAAA', lw=0.8, ls='--')

        var1 = pca.explained_variance_ratio_[0] * 100
        var2 = pca.explained_variance_ratio_[1] * 100
        ax.set_xlabel(f'PC1 ({var1:.1f}% variance)', fontsize=11)
        ax.set_ylabel(f'PC2 ({var2:.1f}% variance)', fontsize=11)
        ax.set_title('PCA — CS Epoch Features', fontsize=12, fontweight='bold')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

        # PERMANOVA annotation
        sig_str = ('***' if perm_p < 0.001 else
                   '**'  if perm_p < 0.01  else
                   '*'   if perm_p < 0.05  else 'n.s.')
        ax.text(0.97, 0.03,
                f'PERMANOVA\nPseudo-F = {pseudo_f:.2f}\np = {perm_p:.4f}  {sig_str}',
                transform=ax.transAxes, ha='right', va='bottom',
                fontsize=9, color='#333333',
                bbox=dict(boxstyle='round,pad=0.4', facecolor='#F5F5F5',
                          edgecolor='#CCCCCC', alpha=0.9))

        ax.legend(fontsize=8.5, frameon=True,
                  framealpha=0.85, edgecolor='#CCCCCC')

        # --- Panel 2: Feature space (raw peak vs AUC) ---
        ax2 = axes[1]
        for prec_label, mask in [('Preceded by Failed', mask_f),
                                  ('Preceded by Successful', mask_s)]:
            color = COLORS['failed'] if 'Failed' in prec_label else COLORS['successful']
            ax2.scatter(peaks[mask], aucs[mask],
                        c=color, alpha=0.5, s=40,
                        linewidths=0.3, edgecolors='white',
                        label=prec_label, zorder=3)

        ax2.set_xlabel('Peak z-score (CS epoch)', fontsize=11)
        ax2.set_ylabel('AUC (CS epoch)', fontsize=11)
        ax2.set_title('Raw Feature Space', fontsize=12, fontweight='bold')
        ax2.spines['top'].set_visible(False)
        ax2.spines['right'].set_visible(False)
        ax2.axhline(0, color='#AAAAAA', lw=0.8, ls='--')
        ax2.axvline(0, color='#AAAAAA', lw=0.8, ls='--')
        ax2.legend(fontsize=8.5, frameon=True,
                   framealpha=0.85, edgecolor='#CCCCCC')

        # Mean markers
        for mask, color in [(mask_f, COLORS['failed']),
                             (mask_s, COLORS['successful'])]:
            if np.any(mask):
                ax2.scatter(np.mean(peaks[mask]), np.mean(aucs[mask]),
                            c=color, s=150, marker='D',
                            edgecolors='black', linewidths=1.2,
                            zorder=5)

        # Overall title
        fig.suptitle(
            f'{title}\n'
            f'n = {len(peaks)} trials  |  '
            f'Preceded-failed: {n_f}  |  Preceded-successful: {n_s}',
            fontsize=12, fontweight='bold', y=1.01
        )

        fig.tight_layout()

        stem = self.output_dir / filename
        fig.savefig(str(stem) + '.pdf', dpi=300, bbox_inches='tight')
        fig.savefig(str(stem) + '.png', dpi=300, bbox_inches='tight')
        plt.close(fig)

        return {
            'n_total':              len(peaks),
            'n_preceded_failed':    n_f,
            'n_preceded_successful': n_s,
            'mean_peak_prec_failed':     round(float(np.mean(peaks[mask_f])), 4) if n_f else np.nan,
            'mean_peak_prec_successful': round(float(np.mean(peaks[mask_s])), 4) if n_s else np.nan,
            'mean_auc_prec_failed':      round(float(np.mean(aucs[mask_f])), 4) if n_f else np.nan,
            'mean_auc_prec_successful':  round(float(np.mean(aucs[mask_s])), 4) if n_s else np.nan,
            'pc1_var_pct':   round(var1, 2),
            'pc2_var_pct':   round(var2, 2),
            'pseudo_f':      round(pseudo_f, 4),
            'permanova_p':   round(perm_p, 4),
        }

    # ── PERMANOVA ─────────────────────────────────────────────────────────────

    @staticmethod
    def _permanova(X, labels, n_perm=999):
        """
        Simple PERMANOVA on Euclidean distances.
        Tests whether group centroids differ more than expected by chance.

        Returns (p_value, pseudo_F).
        """
        def pseudo_f_stat(X, labels):
            groups    = np.unique(labels)
            grand_mean = X.mean(axis=0)
            n_total   = len(X)

            ss_total = np.sum((X - grand_mean) ** 2)
            ss_within = 0.0
            for g in groups:
                Xg = X[labels == g]
                if len(Xg) == 0:
                    continue
                ss_within += np.sum((Xg - Xg.mean(axis=0)) ** 2)

            ss_between = ss_total - ss_within
            n_groups   = len(groups)
            df_between = n_groups - 1
            df_within  = n_total - n_groups

            if df_between == 0 or df_within == 0 or ss_within == 0:
                return 0.0

            return (ss_between / df_between) / (ss_within / df_within)

        observed_f = pseudo_f_stat(X, labels)

        rng = np.random.default_rng(42)
        count_ge = 0
        for _ in range(n_perm):
            perm_labels = rng.permutation(labels)
            if pseudo_f_stat(X, perm_labels) >= observed_f:
                count_ge += 1

        p_value = (count_ge + 1) / (n_perm + 1)
        return p_value, observed_f

    # ── Excel stats writer ────────────────────────────────────────────────────

    def _write_stats_excel(self, all_stats):
        """Write summary statistics to Excel."""
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = 'PCA_Stats'

        hdr_fill  = PatternFill('solid', fgColor='2E4057')
        hdr_font  = Font(bold=True, color='FFFFFF', size=10)
        center    = Alignment(horizontal='center', vertical='center')
        thin      = Border(
            left=Side(style='thin'),   right=Side(style='thin'),
            top=Side(style='thin'),    bottom=Side(style='thin')
        )

        headers = [
            'Group', 'Context',
            'N Total', 'N Prec-Failed', 'N Prec-Successful',
            'Mean Peak (prec-failed)', 'Mean Peak (prec-successful)',
            'Mean AUC (prec-failed)',  'Mean AUC (prec-successful)',
            'PC1 Variance %', 'PC2 Variance %',
            'Pseudo-F', 'PERMANOVA p-value', 'Significance'
        ]

        for col, h in enumerate(headers, 1):
            cell = ws.cell(row=1, column=col, value=h)
            cell.fill = hdr_fill
            cell.font = hdr_font
            cell.alignment = Alignment(
                horizontal='center', vertical='center', wrap_text=True
            )
            cell.border = thin

        ws.row_dimensions[1].height = 32

        col_widths = [10, 8, 8, 14, 18, 24, 28, 22, 26, 16, 16, 12, 20, 14]
        for col, w in enumerate(col_widths, 1):
            ws.column_dimensions[
                openpyxl.utils.get_column_letter(col)
            ].width = w

        alt_fill = PatternFill('solid', fgColor='EBF3FB')

        for r_idx, s in enumerate(all_stats, 2):
            p = s['permanova_p']
            sig = ('***' if p < 0.001 else
                   '**'  if p < 0.01  else
                   '*'   if p < 0.05  else 'n.s.')
            row_vals = [
                s['Group'], s['Context'],
                s['n_total'], s['n_preceded_failed'], s['n_preceded_successful'],
                s['mean_peak_prec_failed'], s['mean_peak_prec_successful'],
                s['mean_auc_prec_failed'],  s['mean_auc_prec_successful'],
                s['pc1_var_pct'], s['pc2_var_pct'],
                s['pseudo_f'], s['permanova_p'], sig
            ]
            shade = r_idx % 2 == 0
            for col, val in enumerate(row_vals, 1):
                cell = ws.cell(row=r_idx, column=col, value=val)
                cell.alignment = center
                cell.border = thin
                if shade:
                    cell.fill = alt_fill

        # Notes
        note_row = len(all_stats) + 4
        notes = [
            'PERMANOVA: permutation test (999 permutations) on Euclidean distances in standardized feature space.',
            'Features: CS-epoch peak z-score + CS-epoch AUC. First trial of each session excluded (no preceding trial).',
            'Preceding trial = the immediately preceding trial (N-1) within the same session.',
            'Excluded mice (QC-flagged) and KO group are not included.',
        ]
        for i, note in enumerate(notes):
            ws.cell(note_row + i, 1, note).font = Font(italic=True, size=9)

        wb.save(self.output_dir / 'Trial_History_PCA_Stats.xlsx')