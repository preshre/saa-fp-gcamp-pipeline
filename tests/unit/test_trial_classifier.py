"""
Unit tests for saa_analysis.core.trial_classifier.TrialClassifier.

These test the classification rule as implemented, not as a
regression baseline against real data (see tests/expected_outputs/
for that gap — no reference log was available at restructure time).
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from saa_analysis.core.trial_classifier import TrialClassifier


def test_classify_trial_below_threshold_is_successful():
    clf = TrialClassifier(threshold_sec=14.9)
    result = clf.classify_trial(cs_onset=0.0, cs_offset=10.0)
    assert result['type'] == 'successful'
    assert result['ar_time'] == pytest.approx(10.0)


def test_classify_trial_at_threshold_is_failed():
    # duration >= threshold => failed (strict >= per the docstring)
    clf = TrialClassifier(threshold_sec=14.9)
    result = clf.classify_trial(cs_onset=0.0, cs_offset=14.9)
    assert result['type'] == 'failed'
    assert result['ar_time'] is None


def test_classify_trial_above_threshold_is_failed():
    clf = TrialClassifier(threshold_sec=14.9)
    result = clf.classify_trial(cs_onset=0.0, cs_offset=15.0)
    assert result['type'] == 'failed'


def test_classify_all_trials_mismatched_lengths_raises():
    clf = TrialClassifier()
    with pytest.raises(ValueError):
        clf.classify_all_trials(
            cs_onset_times=np.array([0.0, 1.0]),
            cs_offset_times=np.array([5.0]),
        )


def test_classify_all_trials_counts():
    clf = TrialClassifier(threshold_sec=14.9)
    onsets = np.array([0.0, 20.0, 40.0])
    offsets = np.array([10.0, 35.0, 55.0])  # durations: 10 (success), 15 (failed), 15 (failed)
    result = clf.classify_all_trials(onsets, offsets)
    assert result['failed_indices'] == [1, 2]
    assert result['successful_indices'] == [0]
    assert len(result['ar_times']) == 1
    assert result['ar_times'][0] == pytest.approx(10.0)
