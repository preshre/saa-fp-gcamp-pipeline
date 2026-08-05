"""
Pavlovian-Normalized AUC / Ymax Excel Writer
=============================================
Same format as CS_AUC_Per_Trial_SAA.xlsx / LTM.xlsx but using
Pavlovian-normalized z-scores (per-mouse Pavlovian pre-CS mean subtracted).

Output:
  Pav_Normalized/PavNorm_CS_AUC_SAA.xlsx
  Pav_Normalized/PavNorm_CS_AUC_LTM.xlsx

Sheets per file:
  {session}         — successful trials (one row per trial)
  {session}_Failed  — failed trials (one row per trial)

Columns match CS_AUC_Per_Trial_SAA.xlsx exactly so the professor can use
the same GraphPad Prism templates.
"""

import re
import numpy as np
import logging
from pathlib import Path

try:
    from scipy.integrate import trapezoid as trapz
except ImportError:
    from scipy.integrate import trapz

import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side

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


def _fmt(v):
    if v is None or (isinstance(v, float) and (np.isnan(v) or np.isinf(v))):
        return 'N/A'
    return round(float(v), 4)


def _rewarp(snippet, cs_dur, target_dur, fs):
    """Rewarp successful_full snippet to target_dur. Returns array or None."""
    n_pre    = int(15.0 * fs)
    n_cs_tgt = max(1, int(np.round(target_dur * fs)))
    n_post   = int(15.0 * fs)
    cs_start = n_pre
    cs_end   = cs_start + max(1, int(np.round(float(cs_dur) * fs)))
    post_end = cs_end + n_post
    if cs_end > len(snippet) or post_end > len(snippet):
        return None, None
    pre_sig  = snippet[:n_pre]
    cs_sig   = snippet[cs_start:cs_end]
    post_sig = snippet[cs_end:post_end]
    if len(cs_sig) == 0:
        warped_cs = np.zeros(n_cs_tgt)
    else:
        warped_cs = np.interp(
            np.linspace(0, 1, n_cs_tgt),
            np.linspace(0, 1, len(cs_sig)), cs_sig
        )
    def _fit(a, n):
        return a[:n] if len(a) >= n else np.concatenate([a, np.zeros(n - len(a))])
    warped = np.concatenate([_fit(pre_sig, n_pre), warped_cs, _fit(post_sig, n_post)])
    wt = np.concatenate([
        np.linspace(-15.0, 0.0,         n_pre,    endpoint=False),
        np.linspace(0.0,   target_dur,  n_cs_tgt, endpoint=False),
        np.linspace(target_dur, target_dur + 15.0, n_post),
    ])
    return warped, wt


class PavNormAUCWriter:

    def __init__(self):
        self.logger = logging.getLogger(self.__class__.__name__)

    def write(self, all_results, cohort_data, output_dir,
              stored_tw_within=None):
        """
        Args:
            all_results      : {mouse_id: {session: results_dict}}
            cohort_data      : from CohortParser
            output_dir       : root output directory
            stored_tw_within : for global_median per group/context
        """
        out_dir = Path(output_dir) / 'Pav_Normalized'
        out_dir.mkdir(parents=True, exist_ok=True)

        # Mouse metadata
        mouse_meta = {}
        for cohort_info in cohort_data.values():
            for animal in cohort_info['animals']:
                mid = animal['animal']
                mouse_meta[mid] = {
                    'group':    _short_group(animal.get('group', '')),
                    'excluded': animal.get('exclude', False),
                    'raw_group': animal.get('group', ''),
                }

        # Per-mouse Pav offsets
        pav_offsets = {}
        for mouse_id, mouse_results in all_results.items():
            pav_res = mouse_results.get('PAVLOVIAN')
            if pav_res is None:
                continue
            val = pav_res.get('pre_cs_mean_120s')
            if val is not None:
                pav_offsets[mouse_id] = float(val)

        if not pav_offsets:
            self.logger.warning("No Pavlovian offsets found — skipping AUC Excel")
            return

        for context, sessions in [
            ('SAA', ['SAA1', 'SAA2', 'SAA3']),
            ('LTM', ['LTM1', 'LTM2']),
        ]:
            # Get global medians per group
            group_medians = {}
            if stored_tw_within:
                for gname, ctx_dict in stored_tw_within.items():
                    gm = ctx_dict.get(context, {}).get('global_median')
                    if gm is not None:
                        group_medians[_short_group(gname)] = float(gm)

            wb = openpyxl.Workbook()
            wb.remove(wb.active)

            for session in sessions:
                # Successful sheet
                rows_s = self._collect_successful(
                    all_results, mouse_meta, pav_offsets,
                    session, group_medians
                )
                ws = wb.create_sheet(session)
                self._write_sheet(
                    ws, rows_s, session, 'successful', group_medians
                )

                # Failed sheet
                rows_f = self._collect_failed(
                    all_results, mouse_meta, pav_offsets, session
                )
                ws_f = wb.create_sheet(f'{session}_Failed')
                self._write_sheet(
                    ws_f, rows_f, session, 'failed', {}
                )

            out_path = out_dir / f'PavNorm_CS_AUC_{context}.xlsx'
            wb.save(out_path)
            self.logger.info(f"  ✓ PavNorm AUC saved: {out_path}")

    # ── Row collectors ────────────────────────────────────────────────────────

    def _collect_successful(self, all_results, mouse_meta, pav_offsets,
                             session, group_medians):
        rows = []
        fs_default = 1017.25

        for mouse_id, mouse_results in sorted(all_results.items()):
            meta = mouse_meta.get(mouse_id, {})
            if meta.get('excluded', False):
                continue
            grp = meta.get('group', 'Unknown')
            if grp in ('KO', 'Unknown'):
                continue
            if mouse_id not in pav_offsets:
                continue

            session_res = mouse_results.get(session)
            if session_res is None:
                continue

            offset = pav_offsets[mouse_id]
            fs     = session_res.get('sampling_rate', fs_default)
            gm     = group_medians.get(grp)

            sf = session_res.get('snippets', {}).get('successful_full')
            if sf is None or len(sf.get('snippets', [])) == 0:
                continue

            tc_list = session_res.get('trial_classifications', [])

            for i, (snippet, cs_dur) in enumerate(
                    zip(sf['snippets'], sf['cs_durations'])):

                trial_idx = sf.get('trial_indices', list(range(len(sf['snippets']))))[i]
                real_cs   = float(cs_dur)
                target    = gm if gm else real_cs

                # Apply Pav offset
                norm_snippet = snippet - offset

                warped, wt = _rewarp(norm_snippet, real_cs, target, fs)
                if warped is None:
                    continue

                # Pre-CS AUC [-10, 0]
                pre_mask = (wt >= -10.0) & (wt < 0.0)
                pre_auc  = _fmt(trapz(warped[pre_mask], wt[pre_mask])
                                if pre_mask.any() else np.nan)

                # CS AUC [0, target]
                cs_mask = (wt >= 0.0) & (wt < target)
                cs_sig  = warped[cs_mask]
                cs_t    = wt[cs_mask]
                cs_auc  = _fmt(trapz(cs_sig, cs_t) if cs_mask.any() else np.nan)

                # Ymax1 first half, Ymax2 second half
                mid = target / 2.0
                m1  = (wt >= 0.0)  & (wt < mid)
                m2  = (wt >= mid)  & (wt < target)
                ymax1 = _fmt(float(np.max(warped[m1])) if m1.any() else np.nan)
                ymax2 = _fmt(float(np.max(warped[m2])) if m2.any() else np.nan)
                ymax  = _fmt(max(
                    (v for v in [
                        float(np.max(warped[m1])) if m1.any() else np.nan,
                        float(np.max(warped[m2])) if m2.any() else np.nan,
                    ] if not np.isnan(v)),
                    default=np.nan
                ))

                # Post-CS AUC [target, target+10]
                post_mask = (wt >= target) & (wt < target + 10.0)
                post_auc  = _fmt(trapz(warped[post_mask], wt[post_mask])
                                 if post_mask.any() else np.nan)

                # Post-CS Ymin
                ymin = _fmt(float(np.min(warped[post_mask]))
                            if post_mask.any() else np.nan)

                rows.append({
                    'Mouse_ID':    mouse_id,
                    'Group':       grp,
                    'Session':     session,
                    'Trial_Num':   int(trial_idx) + 1,
                    'Trial_Type':  'successful',
                    'Real_CS_dur': _fmt(real_cs),
                    'Global_Med':  _fmt(target),
                    'Pav_Offset':  round(offset, 4),
                    'Pre_CS_AUC':  pre_auc,
                    'CS_AUC':      cs_auc,
                    'Ymax1':       ymax1,
                    'Ymax2':       ymax2,
                    'Ymax':        ymax,
                    'PostCS_AUC':  post_auc,
                    'PostCS_Ymin': ymin,
                })

        return rows

    def _collect_failed(self, all_results, mouse_meta,
                         pav_offsets, session):
        rows = []

        for mouse_id, mouse_results in sorted(all_results.items()):
            meta = mouse_meta.get(mouse_id, {})
            if meta.get('excluded', False):
                continue
            grp = meta.get('group', 'Unknown')
            if grp in ('KO', 'Unknown'):
                continue
            if mouse_id not in pav_offsets:
                continue

            session_res = mouse_results.get(session)
            if session_res is None:
                continue

            offset = pav_offsets[mouse_id]

            fd = session_res.get('snippets', {}).get('failed')
            if fd is None or len(fd.get('snippets', [])) == 0:
                continue

            snippets      = fd['snippets']
            snippet_time  = fd['time']
            trial_indices = fd.get('trial_indices',
                                   list(range(len(snippets))))

            for snippet, t_idx in zip(snippets, trial_indices):
                norm = snippet - offset

                # Pre-CS [-10, 0]
                pre_m   = (snippet_time >= -10.0) & (snippet_time < 0.0)
                pre_auc = _fmt(trapz(norm[pre_m], snippet_time[pre_m])
                               if pre_m.any() else np.nan)

                # CS [0, 15]
                cs_m  = (snippet_time >= 0.0) & (snippet_time < 15.0)
                cs_auc = _fmt(trapz(norm[cs_m], snippet_time[cs_m])
                              if cs_m.any() else np.nan)

                # Ymax1 [0, 7.5], Ymax2 [7.5, 15]
                m1 = (snippet_time >= 0.0)  & (snippet_time < 7.5)
                m2 = (snippet_time >= 7.5)  & (snippet_time < 15.0)
                y1 = _fmt(float(np.max(norm[m1])) if m1.any() else np.nan)
                y2 = _fmt(float(np.max(norm[m2])) if m2.any() else np.nan)
                ymax = _fmt(max(
                    (v for v in [
                        float(np.max(norm[m1])) if m1.any() else np.nan,
                        float(np.max(norm[m2])) if m2.any() else np.nan,
                    ] if not np.isnan(v)),
                    default=np.nan
                ))

                # Post-CS [15, 25]
                post_m   = (snippet_time >= 15.0) & (snippet_time < 25.0)
                post_auc = _fmt(trapz(norm[post_m], snippet_time[post_m])
                                if post_m.any() else np.nan)
                ymin     = _fmt(float(np.min(norm[post_m]))
                                if post_m.any() else np.nan)

                rows.append({
                    'Mouse_ID':    mouse_id,
                    'Group':       grp,
                    'Session':     session,
                    'Trial_Num':   int(t_idx) + 1,
                    'Trial_Type':  'failed',
                    'Real_CS_dur': '15.0',
                    'Global_Med':  'N/A',
                    'Pav_Offset':  round(offset, 4),
                    'Pre_CS_AUC':  pre_auc,
                    'CS_AUC':      cs_auc,
                    'Ymax1':       y1,
                    'Ymax2':       y2,
                    'Ymax':        ymax,
                    'PostCS_AUC':  post_auc,
                    'PostCS_Ymin': ymin,
                })

        return rows

    # ── Sheet writer ──────────────────────────────────────────────────────────

    def _write_sheet(self, ws, rows, session, trial_type, group_medians):
        hdr_color = '2E4057' if trial_type == 'failed' else '1B6CA8'
        hdr_fill  = PatternFill('solid', fgColor=hdr_color)
        hdr_font  = Font(bold=True, color='FFFFFF', size=10)
        center    = Alignment(horizontal='center', vertical='center')
        thin      = Border(
            left=Side(style='thin'),   right=Side(style='thin'),
            top=Side(style='thin'),    bottom=Side(style='thin'),
        )
        alt_fill = PatternFill('solid', fgColor='EBF3FB')

        # Row 1: description
        gm_str = '  |  '.join(
            f"{g}: {round(v,3)}s" for g, v in sorted(group_medians.items())
        ) if group_medians else 'N/A'
        desc = (
            f"{session}  |  {trial_type.capitalize()} trials  |  "
            f"Pav-normalized (pre-tone 120s baseline subtracted per mouse)  |  "
            f"Group medians: {gm_str}"
        )
        ws.cell(1, 1, desc).font = Font(italic=True, size=9, color='444444')
        ws.merge_cells(start_row=1, start_column=1,
                       end_row=1,   end_column=15)

        headers = [
            'Mouse ID', 'Group', 'Session', 'Trial #', 'Trial Type',
            'Real CS Duration (s)', 'Global Median (s)',
            'Pav Offset\n(subtracted)',
            'Pre-CS AUC\n[-10s to 0s]',
            'CS AUC\n[0 to global_median]',
            'Ymax1\n[0 to median/2]',
            'Ymax2\n[median/2 to median]',
            'Ymax\n(max of Ymax1,2)',
            'Post-CS AUC\n[+10s after CS]',
            'Post-CS Ymin\n[+10s after CS]',
        ]
        for col, h in enumerate(headers, 1):
            cell = ws.cell(2, col, h)
            cell.fill = hdr_fill
            cell.font = hdr_font
            cell.alignment = Alignment(
                horizontal='center', vertical='center', wrap_text=True
            )
            cell.border = thin
        ws.row_dimensions[2].height = 40

        col_widths = [12, 8, 9, 8, 12, 22, 18, 16, 20, 24, 16, 20, 18, 20, 20]
        for col, w in enumerate(col_widths, 1):
            ws.column_dimensions[
                openpyxl.utils.get_column_letter(col)
            ].width = w

        if not rows:
            ws.cell(3, 1, 'No data').font = Font(italic=True, color='888888')
            return

        keys = [
            'Mouse_ID', 'Group', 'Session', 'Trial_Num', 'Trial_Type',
            'Real_CS_dur', 'Global_Med', 'Pav_Offset',
            'Pre_CS_AUC', 'CS_AUC', 'Ymax1', 'Ymax2', 'Ymax',
            'PostCS_AUC', 'PostCS_Ymin',
        ]
        prev = None
        shade = False
        for r_idx, row in enumerate(rows, 3):
            if row['Mouse_ID'] != prev:
                shade = not shade
                prev = row['Mouse_ID']
            for col, key in enumerate(keys, 1):
                cell = ws.cell(r_idx, col, row[key])
                cell.alignment = center
                cell.border = thin
                if shade:
                    cell.fill = alt_fill