"""
Writers not currently used to produce a manuscript output, but still
maintained and still called from the active pipeline (GroupAnalyzer),
kept for possible future use rather than archived.

- cs_auc_writer.py (CSAUCWriter): a plain per-trial CS AUC spreadsheet.
  Still invoked from GroupAnalyzer.run_group_analysis(); its output was
  not among the confirmed paper-critical files as of this restructure.
"""

from .cs_auc_writer import CSAUCWriter

__all__ = [
    'CSAUCWriter',
]
