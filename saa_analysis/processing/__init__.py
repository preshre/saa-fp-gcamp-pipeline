"""
Signal-processing, aggregation, and Excel/plot-orchestration modules.

Note: processing/preprocessing.py (module-level functions duplicating
BaseMouse's preprocessing chain) was never imported by anything except
its own package __init__ and has moved to legacy/preprocessing.py.
BaseMouse (saa_analysis.core.base_mouse) is the actual preprocessing
implementation used by the pipeline.

processing.future holds analyses not currently used in the manuscript
but kept active for later use — see processing/future/__init__.py.
"""

from .snippet_extractor import SnippetExtractor
from .metrics_calculator import MetricsCalculator
from .group_analyzer import GroupAnalyzer
from .per_mouse_global_peth import PerMouseGlobalPETH
from .freeze_neural_table_writer import FreezeNeuralTableWriter
from .pavlovian_metrics_writer import PavlovianMetricsWriter
from .trial_history_excel_writer import TrialHistoryExcelWriter
from .trial_history_analyzer import TrialHistoryAnalyzer
from .shuttling_spreadsheet_writer import ShuttlingSpreadsheetWriter
from .post_ar_shuttle_extractor import PostARShuttleExtractor
from .timeline_validator import TimelineValidator

__all__ = [
    'SnippetExtractor',
    'MetricsCalculator',
    'GroupAnalyzer',
    'PerMouseGlobalPETH',
    'FreezeNeuralTableWriter',
    'PavlovianMetricsWriter',
    'TrialHistoryExcelWriter',
    'TrialHistoryAnalyzer',
    'ShuttlingSpreadsheetWriter',
    'PostARShuttleExtractor',
    'TimelineValidator',
]
