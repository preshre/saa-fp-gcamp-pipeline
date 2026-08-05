"""
Excel-output modules used in the manuscript pipeline.

TDTLoader/CohortParser/FolderScanner moved to saa_analysis.ingest.
ExcelWriter (the original consolidated AUC/Ymax writer) is superseded by
GroupAnalyzer's own Excel output and has moved to legacy/excel_writer.py.

io.future holds writers not currently used in the manuscript but kept
active for later use — see io/future/__init__.py.
"""

from .ymin_excel_writer import YminExcelWriter
from .cs_auc_matched_epochs_writer import CSAUCMatchedEpochsWriter
from .cs_auc_writer_5s import CSAUCWriter5s

__all__ = [
    'YminExcelWriter',
    'CSAUCMatchedEpochsWriter',
    'CSAUCWriter5s',
]
