"""
Plotters not currently used to produce a manuscript figure, but still
maintained and still invoked from run_analysis.py, kept for possible
future use rather than archived.

- truncated_peth_plotter.py (TruncatedPETHPlotter): CS+PostCS truncated
  PETH plots. Still run as STEP 5.5a of run_analysis.py; its output
  (Overlay_PETHs/Truncated_CS_PostCS/) was not among the confirmed
  paper-critical files as of this restructure.
"""

from .truncated_peth_plotter import TruncatedPETHPlotter

__all__ = [
    'TruncatedPETHPlotter',
]
