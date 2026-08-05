"""
Utility modules for SAA analysis: logging, path handling, validation.

NOTE: as of this restructure, nothing in the active pipeline imports
from this package — run_analysis.py implements its own setup_logging()
inline, and TDTLoader implements its own stream/epoc validation. These
modules are kept (unmodified, still importable) in case you want to
wire them in later; they are not currently dead weight in the sense of
being broken, just unused.
"""

from .logging_config import setup_logging, get_logger
from .path_utils import sanitize_path, ensure_directory
from .validators import (
    validate_epocs,
    validate_streams,
    validate_mouse_counts,
    validate_timestamps
)

__all__ = [
    'setup_logging',
    'get_logger',
    'sanitize_path',
    'ensure_directory',
    'validate_epocs',
    'validate_streams',
    'validate_mouse_counts',
    'validate_timestamps'
]
