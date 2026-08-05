"""
Snippet extraction for SAA fiber photometry analysis
Extracts signal snippets around behavioral events
"""

import numpy as np
import logging


class SnippetExtractor:
    """
    Extract signal snippets around trigger events.
    Handles different trial types (failed, successful CS-anchored, successful AR-anchored).
    """
    
    def __init__(self, signal, time, fs, config=None):
        """
        Initialize snippet extractor.
        
        Args:
            signal: Full signal array (dF/F or z-score)
            time: Time vector (seconds)
            fs: Sampling frequency (Hz)
            config: Optional configuration dict
        """
        self.signal = signal
        self.time = time
        self.fs = fs
        self.config = config or {}
        self.logger = logging.getLogger(self.__class__.__name__)
    
    def extract_snippet(self, trigger_times, pre_time, post_time):
        """
        Extract snippets around trigger times.
        
        Args:
            trigger_times: Array of trigger times (seconds)
            pre_time: Time before trigger (seconds)
            post_time: Time after trigger (seconds)
            
        Returns:
            tuple: (snippets, snippet_time)
                snippets: 2D array (n_trials × n_timepoints)
                snippet_time: Time vector for snippets (relative to trigger)
        """
        # Calculate snippet parameters
        pre_samples = int(pre_time * self.fs)
        post_samples = int(post_time * self.fs)
        snippet_length = pre_samples + post_samples
        
        snippets = []
        
        for trigger_time in trigger_times:
            # Convert trigger time to index
            trigger_idx = int(trigger_time * self.fs)
            
            # Extract snippet
            start_idx = trigger_idx - pre_samples
            end_idx = trigger_idx + post_samples
            
            # Check bounds
            if start_idx < 0:
                self.logger.warning(
                    f"Snippet at {trigger_time:.2f}s starts before signal start, skipping"
                )
                continue
            
            if end_idx > len(self.signal):
                self.logger.warning(
                    f"Snippet at {trigger_time:.2f}s extends beyond signal end, skipping"
                )
                continue
            
            snippet = self.signal[start_idx:end_idx]
            
            # Verify length
            if len(snippet) != snippet_length:
                self.logger.warning(
                    f"Snippet length mismatch at {trigger_time:.2f}s "
                    f"(expected {snippet_length}, got {len(snippet)}), skipping"
                )
                continue
            
            snippets.append(snippet)
        
        if not snippets:
            self.logger.warning("No valid snippets extracted")
            return np.array([]), np.array([])
        
        # Convert to array
        snippets = np.array(snippets)
        
        # Create time vector (relative to trigger at t=0)
        snippet_time = np.linspace(-pre_time, post_time, snippet_length)
        
        self.logger.debug(
            f"Extracted {len(snippets)} snippets "
            f"({pre_time}s pre to {post_time}s post)"
        )
        
        return snippets, snippet_time
    
    def extract_failed_trials(self, cs_onset_times):
        """
        Extract snippets for failed trials (CS-anchored).
        
        Failed trials: CS = 15s (full duration)
        Windows: Pre-CS (-15 to 0), CS (0 to 15), Post-CS (15 to 30)
        
        Args:
            cs_onset_times: Array of CS onset times for failed trials
            
        Returns:
            dict: {
                'snippets': 2D array,
                'time': time vector,
                'pre_cs': Pre-CS epoch data,
                'cs': CS epoch data,
                'post_cs': Post-CS epoch data
            }
        """
        # Extract full snippet (-15 to +30 relative to CS onset)
        snippets, snippet_time = self.extract_snippet(
            cs_onset_times,
            pre_time=15,
            post_time=30
        )
        
        if len(snippets) == 0:
            return None
        
        # Split into epochs
        pre_cs_mask = (snippet_time >= -15) & (snippet_time < 0)
        cs_mask = (snippet_time >= 0) & (snippet_time < 15)
        post_cs_mask = (snippet_time >= 15) & (snippet_time <= 30)
        
        return {
            'snippets': snippets,
            'time': snippet_time,
            'pre_cs': snippets[:, pre_cs_mask],
            'cs': snippets[:, cs_mask],
            'post_cs': snippets[:, post_cs_mask],
            'n_trials': len(snippets)
        }
    
    def extract_successful_cs_anchored(self, cs_onset_times):
        """
        Extract snippets for successful trials (CS-anchored).
        
        Successful trials: CS < 15s (variable duration)
        Windows: Pre-CS (-15 to 0), CS (0 to 5 ONLY for PETH)
        
        Args:
            cs_onset_times: Array of CS onset times for successful trials
            
        Returns:
            dict: Snippet data for CS-anchored analysis
        """
        # Extract snippet (-15 to +5 relative to CS onset)
        snippets, snippet_time = self.extract_snippet(
            cs_onset_times,
            pre_time=15,
            post_time=5
        )
        
        if len(snippets) == 0:
            return None
        
        # Split into epochs
        pre_cs_mask = (snippet_time >= -15) & (snippet_time < 0)
        cs_mask = (snippet_time >= 0) & (snippet_time <= 5)
        
        return {
            'snippets': snippets,
            'time': snippet_time,
            'pre_cs': snippets[:, pre_cs_mask],
            'cs': snippets[:, cs_mask],
            'n_trials': len(snippets)
        }
    
    def extract_successful_ar_anchored(self, ar_times, cs_onset_times=None):
        """
        Extract snippets for successful trials (AR-anchored).

        AR (active response) is when mouse shuttles = CS offset time
        Windows: Pre-AR (-5 to 0), Post-AR (0 to 15)

        UPDATED: If cs_onset_times is provided, baseline-corrects each snippet
        using the pre-CS window (cs_onset - 15s to cs_onset) so that y=0.0
        matches the CS-anchored PETH baseline — as requested by Prof. Shrestha.
        This only affects PETH plotting; Excel metrics are calculated separately
        from the uncorrected 'successful_full' snippets and are NOT affected.

        Args:
            ar_times: Array of AR times (shuttle times) for successful trials
            cs_onset_times: Optional array of CS onset times for the same trials.
                            If provided, pre-CS baseline correction is applied.

        Returns:
            dict: Snippet data for AR-anchored analysis
        """
        # Extract snippet (-5 to +15 relative to AR)
        snippets, snippet_time = self.extract_snippet(
            ar_times,
            pre_time=5,
            post_time=15
        )

        if len(snippets) == 0:
            return None

        # ── Pre-CS baseline correction (PETH plotting only) ──────────────────
        # For each trial: compute mean of signal in the 15s before CS onset,
        # then subtract it from the AR-anchored snippet.
        # This makes y=0.0 in AR-anchored PETHs correspond to the same
        # pre-CS baseline as the CS-anchored PETHs.
        if cs_onset_times is not None and len(cs_onset_times) == len(ar_times):
            pre_cs_window_sec = 5.0   # 5s before CS onset = same quiet window Prof. Shrestha specifies
            pre_cs_samples = int(pre_cs_window_sec * self.fs)
            corrected_snippets = snippets.copy()

            valid_count = 0
            for i, cs_on in enumerate(cs_onset_times):
                cs_idx = int(cs_on * self.fs)
                baseline_start = cs_idx - pre_cs_samples
                baseline_end   = cs_idx

                if baseline_start < 0 or baseline_end > len(self.signal):
                    self.logger.warning(
                        f"Pre-CS baseline window out of bounds for trial {i} "
                        f"(cs_onset={cs_on:.2f}s), skipping baseline correction for this trial"
                    )
                    continue

                baseline_mean = np.mean(self.signal[baseline_start:baseline_end])
                corrected_snippets[i] = snippets[i] - baseline_mean
                valid_count += 1

            snippets = corrected_snippets
            self.logger.debug(
                f"Applied pre-CS baseline correction to {valid_count}/{len(ar_times)} "
                f"AR-anchored snippets (window: -{pre_cs_window_sec}s to 0 re CS onset)"
            )
        # ─────────────────────────────────────────────────────────────────────

        # Split into epochs
        pre_ar_mask  = (snippet_time >= -5) & (snippet_time < 0)
        post_ar_mask = (snippet_time >= 0)  & (snippet_time <= 15)

        return {
            'snippets': snippets,
            'time': snippet_time,
            'pre_ar':  snippets[:, pre_ar_mask],
            'post_ar': snippets[:, post_ar_mask],
            'n_trials': len(snippets)
        }
    
    def extract_successful_full_for_metrics(self, cs_onset_times, cs_durations, trial_indices=None):
        """
        Extract FULL snippets for successful trials for EXCEL METRICS calculation.
        
        Unlike CS-anchored snippets (for plotting), this extracts the SAME timeline
        as failed trials (-15 to +30s) so we can calculate all 3 epochs for Excel:
        - Pre-CS: -15 to 0s
        - CS: 0 to 15s (some sub-epochs may be NA after shuttling)
        - Post-CS: 15 to 30s (measured from CS onset, NOT from AR)
        
        Args:
            cs_onset_times: Array of CS onset times for successful trials
            cs_durations: Array of CS durations (time until shuttling)
            trial_indices: Array of original trial indices (0-based from experiment)
            
        Returns:
            dict: Full snippet data for metrics calculation with CS durations
        """
        # Extract FULL snippet (-15 to +30 relative to CS onset) - SAME AS FAILED!
        snippets, snippet_time = self.extract_snippet(
            cs_onset_times,
            pre_time=15,
            post_time=30  # FULL 30s post-CS, same as failed trials
        )
        
        if len(snippets) == 0:
            return None
        
        return {
            'snippets': snippets,
            'time': snippet_time,
            'cs_durations': cs_durations,  # Need this to mark post-shuttling CS sub-epochs as NA
            'trial_indices': trial_indices,  # CRITICAL: Add trial indices for Y-min calculation!
            'n_trials': len(snippets)
        }
    
    def extract_all_trial_types(self, cs_onset, failed_indices, successful_indices, ar_times):
        """
        Extract snippets for all trial types.
        UPDATED: Now also returns trial_indices for actual trial numbering.
        
        Args:
            cs_onset: Array of all CS onset times
            failed_indices: Indices of failed trials
            successful_indices: Indices of successful trials
            ar_times: Array of AR times for successful trials
            
        Returns:
            dict: All snippet data {
                'failed': {..., 'trial_indices': array},
                'successful_cs': {..., 'trial_indices': array},
                'successful_ar': {..., 'trial_indices': array}
            }
        """
        results = {}
        
        # Failed trials
        if len(failed_indices) > 0:
            failed_cs_onset = cs_onset[failed_indices]
            results['failed'] = self.extract_failed_trials(failed_cs_onset)
            # Add trial indices (0-based indices from experiment)
            if results['failed'] is not None:
                results['failed']['trial_indices'] = failed_indices
            self.logger.info(f"Extracted {len(failed_indices)} failed trial snippets")
        else:
            results['failed'] = None
            self.logger.info("No failed trials to extract")
        
        # Successful trials - CS-anchored (for PLOTTING only, -15 to +5s)
        if len(successful_indices) > 0:
            successful_cs_onset = cs_onset[successful_indices]
            results['successful_cs'] = self.extract_successful_cs_anchored(successful_cs_onset)
            # Add trial indices (0-based indices from experiment)
            if results['successful_cs'] is not None:
                results['successful_cs']['trial_indices'] = successful_indices
            self.logger.info(f"Extracted {len(successful_indices)} successful CS-anchored snippets")
        else:
            results['successful_cs'] = None
            self.logger.info("No successful trials to extract (CS-anchored)")
        
        # Successful trials - AR-anchored (for PLOTTING only, -5 to +15s)
        # UPDATED: pass cs_onset_times so pre-CS baseline correction is applied,
        # making y=0.0 match the CS-anchored PETH baseline (Prof. Shrestha request).
        if len(ar_times) > 0:
            cs_onset_for_successful = cs_onset[successful_indices] if len(successful_indices) > 0 else None
            results['successful_ar'] = self.extract_successful_ar_anchored(
                ar_times,
                cs_onset_times=cs_onset_for_successful
            )
            # Add trial indices (0-based indices from experiment)
            if results['successful_ar'] is not None:
                results['successful_ar']['trial_indices'] = successful_indices
            self.logger.info(f"Extracted {len(ar_times)} successful AR-anchored snippets")
        else:
            results['successful_ar'] = None
            self.logger.info("No AR times to extract")
        
        # Successful trials - TIME-WARPED (new — pre-CS | warped CS | post-AR)
        if len(ar_times) > 0 and len(successful_indices) > 0:
            results['successful_tw'] = self.extract_successful_timewarped(
                cs_onset[successful_indices],
                ar_times
            )
            if results['successful_tw'] is not None:
                results['successful_tw']['trial_indices'] = successful_indices
            self.logger.info(f"Extracted {len(ar_times)} time-warped snippets")
        else:
            results['successful_tw'] = None

        return results
    
    def extract_successful_full_for_metrics_v2(self, cs_onset_times, cs_durations, trial_indices=None):
        """
        Extract FULL snippets for successful trials for EXCEL METRICS calculation.
        
        Unlike CS-anchored snippets (for plotting), this extracts the FULL timeline
        (-15 to +30s) so we can calculate all 3 epochs for Excel:
        - Pre-CS: -15 to 0s (always 3 sub-epochs with values)
        - CS: 0 to 15s (3 sub-epochs, but some may be NA after AR)
        - Post-CS: AR to AR+15s (always 3 sub-epochs with values)
        
        Example: If AR happens at 9s:
        - Pre-CS: -15 to 0s  ✅
        - CS: 0 to 15s (sub-epochs 1&2 have values, sub-epoch 3 is NA)
        - Post-CS: 9 to 24s  ✅
        
        Args:
            cs_onset_times: Array of CS onset times for successful trials
            cs_durations: Array of CS durations (time until AR/shuttling)
            trial_indices: Array of original trial indices (0-based from experiment)
            
        Returns:
            dict: Full snippet data for metrics calculation
        """
        # Extract FULL snippet (-15 to +30 relative to CS onset)
        # Same as failed trials to ensure we capture Post-CS even for late ARs!
        snippets, snippet_time = self.extract_snippet(
            cs_onset_times,
            pre_time=15,
            post_time=30  # Must be 30s to capture AR+15s for ARs happening ~14s
        )
        
        if len(snippets) == 0:
            return None
        
        return {
            'snippets': snippets,
            'time': snippet_time,
            'cs_durations': cs_durations,  # Need this to determine where CS ends and Post-CS begins
            'trial_indices': trial_indices,  # CRITICAL: Add trial indices for Y-min calculation!
            'n_trials': len(snippets)
        }
    
    def extract_successful_timewarped(self, cs_onset_times, ar_times):
        """
        Extract time-warped snippets for successful trials.

        Each snippet has three regions:
          1. Pre-CS  : -15s to CS onset (real time, fixed 15s)
          2. CS      : CS onset to AR   (WARPED to median CS duration)
          3. Post-AR : AR to AR+15s     (real time, fixed 15s)

        The CS period is linearly interpolated (stretched or compressed) so
        every trial's CS has the same length — the per-mouse-per-session median
        CS duration.  Pre-CS and post-AR are untouched real-time signal.

        Baseline correction: the mean of the 5s immediately before each CS
        onset is subtracted from the whole snippet, so y=0 is the same quiet
        reference as in all other PETH plots.

        Args:
            cs_onset_times : array of CS onset times (seconds) for successful trials
            ar_times        : array of AR times (= CS offset times) for the same trials

        Returns:
            dict or None: {
                'snippets'         : 2D array (n_trials x n_timepoints),
                'time'             : unified time vector,
                'median_cs_duration': float — where the AR marker sits on x-axis,
                'cs_durations'     : 1D array — real CS duration per trial,
                'n_trials'         : int
            }
        """
        if len(cs_onset_times) == 0 or len(ar_times) == 0:
            return None

        # ── compute median CS duration (the warp target length) ───────────
        cs_durations = ar_times - cs_onset_times
        median_cs    = float(np.median(cs_durations))
        self.logger.info(
            f"Time-warp: median CS duration = {median_cs:.3f}s "
            f"(range {cs_durations.min():.2f}–{cs_durations.max():.2f}s)"
        )

        # ── fixed sample counts ───────────────────────────────────────────
        n_pre    = int(15.0 * self.fs)          # 15 s pre-CS
        n_cs_tgt = max(1, int(median_cs * self.fs))  # warped CS
        n_post   = int(15.0 * self.fs)          # 15 s post-AR
        pre_cs_baseline_samples = int(5.0 * self.fs)  # baseline window

        # ── unified time vector ───────────────────────────────────────────
        time_pre  = np.linspace(-15.0, 0.0,                   n_pre,    endpoint=False)
        time_cs   = np.linspace(0.0,   median_cs,             n_cs_tgt, endpoint=False)
        time_post = np.linspace(median_cs, median_cs + 15.0,  n_post)
        snippet_time = np.concatenate([time_pre, time_cs, time_post])

        snippets = []

        for i, (cs_on, ar_t) in enumerate(zip(cs_onset_times, ar_times)):
            cs_idx  = int(cs_on * self.fs)
            ar_idx  = int(ar_t  * self.fs)
            pre_start = cs_idx - n_pre
            post_end  = ar_idx + n_post

            # bounds check
            if pre_start < 0:
                self.logger.warning(
                    f"Trial {i}: pre-CS window starts before signal ({pre_start}), skipping"
                )
                continue
            if post_end > len(self.signal):
                self.logger.warning(
                    f"Trial {i}: post-AR window exceeds signal length, skipping"
                )
                continue

            # extract the three raw regions
            pre_cs_signal  = self.signal[pre_start : cs_idx]          # fixed 15 s
            cs_signal_raw  = self.signal[cs_idx    : ar_idx]          # variable
            post_ar_signal = self.signal[ar_idx    : ar_idx + n_post] # fixed 15 s

            # warp CS region to n_cs_tgt samples via linear interpolation
            if len(cs_signal_raw) == 0:
                warped_cs = np.zeros(n_cs_tgt)
            elif len(cs_signal_raw) == n_cs_tgt:
                warped_cs = cs_signal_raw.copy()
            else:
                orig_t   = np.linspace(0.0, 1.0, len(cs_signal_raw))
                target_t = np.linspace(0.0, 1.0, n_cs_tgt)
                warped_cs = np.interp(target_t, orig_t, cs_signal_raw)

            # concatenate into one snippet
            snippet = np.concatenate([pre_cs_signal, warped_cs, post_ar_signal])

            # baseline correction: subtract mean of 5 s before CS onset
            bl_start = cs_idx - pre_cs_baseline_samples
            bl_end   = cs_idx
            if bl_start >= 0:
                baseline_mean = np.mean(self.signal[bl_start:bl_end])
                snippet = snippet - baseline_mean

            snippets.append(snippet)

        if not snippets:
            self.logger.warning("No valid time-warped snippets extracted")
            return None

        snippets = np.array(snippets)

        self.logger.info(
            f"Extracted {len(snippets)} time-warped snippets "
            f"(pre={n_pre} + cs={n_cs_tgt} + post={n_post} samples)"
        )

        return {
            'snippets'          : snippets,
            'time'              : snippet_time,
            'median_cs_duration': median_cs,
            'cs_durations'      : cs_durations,
            'n_trials'          : len(snippets)
        }


    def rewarp_to_global_median(self, full_snippets, snippet_time,
                                 cs_durations, global_median_cs):
        """
        Re-warp successful_full snippets (CS-anchored, -15 to +30s) to a
        specified global median CS duration for group-level time-warped plots.

        All mice/sessions being compared on one plot are warped to the SAME
        global_median_cs so their x-axes are directly comparable.

        Args:
            full_snippets    : 2-D array (n_trials x n_timepoints)
                               CS-anchored at t=0, spanning -15s to +30s
            snippet_time     : 1-D time vector for full_snippets (not used
                               for indexing — indices are derived from fs)
            cs_durations     : 1-D array of actual CS duration per trial (s)
            global_median_cs : target warp duration (seconds)

        Returns:
            warped_snippets  : 2-D array (n_valid x n_total_pts), uniform shape
            warped_time      : 1-D unified time vector
            or (None, None) if no valid snippets produced
        """
        n_pre    = int(15.0 * self.fs)
        n_cs_tgt = max(1, int(np.round(global_median_cs * self.fs)))
        n_post   = int(15.0 * self.fs)

        time_pre  = np.linspace(-15.0, 0.0,
                                 n_pre,    endpoint=False)
        time_cs   = np.linspace(0.0,   global_median_cs,
                                 n_cs_tgt, endpoint=False)
        time_post = np.linspace(global_median_cs,
                                 global_median_cs + 15.0, n_post)
        warped_time = np.concatenate([time_pre, time_cs, time_post])

        warped_snippets = []

        for i, (snippet, cs_dur) in enumerate(zip(full_snippets, cs_durations)):
            cs_start = n_pre
            cs_end   = cs_start + int(np.round(float(cs_dur) * self.fs))
            post_end = cs_end + n_post

            if cs_end > len(snippet) or post_end > len(snippet):
                self.logger.warning(
                    f"rewarp trial {i}: snippet too short "
                    f"(len={len(snippet)}, cs_end={cs_end}, "
                    f"post_end={post_end}) — skipping"
                )
                continue

            pre_sig  = snippet[:n_pre]
            cs_sig   = snippet[cs_start:cs_end]
            post_sig = snippet[cs_end:post_end]

            # Warp CS region to n_cs_tgt samples
            if len(cs_sig) == 0:
                warped_cs = np.zeros(n_cs_tgt)
            elif len(cs_sig) == n_cs_tgt:
                warped_cs = cs_sig.copy()
            else:
                orig_t   = np.linspace(0, 1, len(cs_sig))
                target_t = np.linspace(0, 1, n_cs_tgt)
                warped_cs = np.interp(target_t, orig_t, cs_sig)

            # Guard against rounding edge-cases
            pre_sig  = self._pad_or_trim_1d(pre_sig,  n_pre)
            post_sig = self._pad_or_trim_1d(post_sig, n_post)

            warped_snippets.append(
                np.concatenate([pre_sig, warped_cs, post_sig])
            )

        if not warped_snippets:
            self.logger.warning(
                "rewarp_to_global_median: no valid snippets produced"
            )
            return None, None

        self.logger.debug(
            f"Re-warped {len(warped_snippets)}/{len(full_snippets)} snippets "
            f"to global_median={global_median_cs:.3f}s "
            f"(n_pre={n_pre}, n_cs_tgt={n_cs_tgt}, n_post={n_post})"
        )
        return np.array(warped_snippets), warped_time

    @staticmethod
    def _pad_or_trim_1d(arr, target_len):
        """Pad with zeros or trim to exactly target_len elements."""
        if len(arr) >= target_len:
            return arr[:target_len]
        return np.concatenate([arr, np.zeros(target_len - len(arr))])
    def baseline_correct_snippets(self, snippets, baseline_start, baseline_end, snippet_time):
        """
        Apply baseline correction to snippets.
        
        Args:
            snippets: 2D array of snippets
            baseline_start: Baseline start time (relative to trigger)
            baseline_end: Baseline end time (relative to trigger)
            snippet_time: Time vector for snippets
            
        Returns:
            numpy.ndarray: Baseline-corrected snippets
        """
        # Find baseline indices
        baseline_mask = (snippet_time >= baseline_start) & (snippet_time <= baseline_end)
        
        # Calculate baseline for each snippet
        baselines = np.mean(snippets[:, baseline_mask], axis=1, keepdims=True)
        
        # Subtract baseline
        snippets_corrected = snippets - baselines
        
        return snippets_corrected