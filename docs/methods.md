# Methods

This file is meant to mirror the fiber photometry methods section of
the manuscript, with pointers to exactly which module implements each
step — useful for reviewers checking a described method against code,
and for you when the methods text and code drift.

**Not filled in yet.** Below is the parameter/step skeleton pulled
from the code so you have a starting point; replace the prose with
what's actually written in the manuscript draft, and correct anything
below that doesn't match.

## Signal preprocessing (`saa_analysis/core/base_mouse.py`)

1. Butterworth lowpass filter, 2nd order, 4 Hz cutoff
2. Photobleaching correction — double exponential fit, subtracted
3. Motion correction — linear regression of signal onto isosbestic
   control, dF/F computed from the residual
4. Artifact removal — points with |z| > 10 (on the signal's own
   z-score) interpolated across
5. Z-score normalization
6. Savitzky-Golay smoothing, window length 1001 frames, polyorder 3

Note: as of this restructure, step 4 (artifact removal) runs *before*
step 5 (z-scoring) — earlier code computed z-score/smoothed traces
first and discarded the cleaned signal afterward, so artifact removal
had no effect on the traces analyzed downstream. See the comment in
`base_mouse.py::preprocess_signals` for detail.

## Trial classification (`saa_analysis/core/trial_classifier.py`)

CS duration threshold: 14.9s (`config.yaml:
trial_classification.cs_duration_threshold_sec`).
- Duration ≥ threshold → failed trial (shock delivered)
- Duration < threshold → successful trial (avoidance response;
  AR time = CS offset)

## Time warping (successful trials)

Successful-trial CS epochs are warped (linear interpolation) to a
target duration — either the group's median CS duration ("within
construct") or a shared cross-group median ("across construct"),
depending on the writer/plotter. See `saa_analysis/processing/
group_analyzer.py` for where these targets are computed.

## Statistics

SEM is **not** computed with one formula across the whole pipeline —
different modules use different definitions (population vs. sample
std). This was a deliberate decision during the restructure to match
whatever each module's output already fed into the manuscript, rather
than unify and risk shifting numbers. See each module for its exact
formula if you need to state it precisely in the methods text.

## To do

- [ ] Replace this skeleton with the actual manuscript methods text
- [ ] Confirm the artifact threshold (|z| > 10) and smoothing window
      values match what's stated in the draft
- [ ] State which SEM formula is used for which reported statistic
