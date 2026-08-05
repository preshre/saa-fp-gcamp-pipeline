"""
Analyses not currently used to produce a manuscript output, but still
maintained and still invoked from run_analysis.py, kept for possible
future use rather than archived.

- trial_history_pca.py (TrialHistoryPCA): PCA over trial-history-tagged
  neural features. Still run as STEP 5.6 of run_analysis.py; its output
  (Trial_History_PCA/) was not among the confirmed paper-critical files
  as of this restructure.
"""

from .trial_history_pca import TrialHistoryPCA

__all__ = [
    'TrialHistoryPCA',
]
