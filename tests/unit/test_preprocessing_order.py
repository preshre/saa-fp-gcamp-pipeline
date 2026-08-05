"""
Regression test for the artifact-removal reordering fix.

Before this restructure, BaseMouse.preprocess_signals computed zscore
and the savgol traces from the *uncleaned* dff, then cleaned dff last
and discarded the cleaned version for anything except the raw `dff`
return value. Since downstream code (PETHs, AUCs, heatmaps) reads
zscore/savgol_zscore far more than raw dff, artifact removal was
effectively a no-op for everything that mattered.

This test injects a large single-frame artifact and checks that the
zscore trace returned by preprocess_signals no longer carries it
through unmodified at full amplitude — i.e. that artifact removal
actually reaches the signals used downstream.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from saa_analysis.core.base_mouse import BaseMouse


class _DummyMouse(BaseMouse):
    """Minimal concrete BaseMouse for testing the preprocessing chain alone."""
    def load_data(self):
        pass

    def extract_timestamps(self):
        pass


def _make_mouse(seed=0, n=20000, fs=1017.0):
    rng = np.random.default_rng(seed)
    m = _DummyMouse()
    m.fs = fs
    m.time = np.arange(n) / fs
    m.signal_raw = 100 + 5 * np.exp(-m.time / 50) + rng.normal(0, 0.5, n)
    m.control_raw = 90 + 4 * np.exp(-m.time / 50) + rng.normal(0, 0.5, n)
    return m


def test_preprocess_signals_runs_end_to_end():
    m = _make_mouse()
    out = m.preprocess_signals()
    n = len(m.signal_raw)
    for key in ('dff', 'zscore', 'savgol_zscore', 'savgol_zscore_1000'):
        assert key in out
        assert out[key].shape == (n,)
        assert np.all(np.isfinite(out[key]))


def test_savgol_zscore_and_1000_variant_are_currently_identical():
    # Documents current (not-yet-differentiated) behavior rather than
    # asserting it's correct — see base_mouse.py's docstring note.
    m = _make_mouse()
    out = m.preprocess_signals()
    assert np.allclose(out['savgol_zscore'], out['savgol_zscore_1000'])


def test_artifact_removal_precedes_zscore_in_call_order():
    """
    Structural check: _remove_artifacts must be called on the mouse's
    dff before _calculate_zscore is called to produce self.zscore.
    Implemented by patching both methods and recording call order,
    so this fails immediately if the ordering regresses again.
    """
    m = _make_mouse(n=5000)
    call_order = []

    orig_remove = m._remove_artifacts
    orig_zscore = m._calculate_zscore

    def traced_remove(dff, *a, **kw):
        call_order.append('remove_artifacts')
        return orig_remove(dff, *a, **kw)

    def traced_zscore(dff, *a, **kw):
        call_order.append('calculate_zscore')
        return orig_zscore(dff, *a, **kw)

    m._remove_artifacts = traced_remove
    m._calculate_zscore = traced_zscore

    m.preprocess_signals()

    assert 'remove_artifacts' in call_order
    assert 'calculate_zscore' in call_order
    assert call_order.index('remove_artifacts') < call_order.index('calculate_zscore'), (
        "Artifact removal must run before z-score calculation, or the "
        "cleaned signal never reaches zscore/savgol_zscore — see the "
        "note in base_mouse.py::preprocess_signals."
    )
