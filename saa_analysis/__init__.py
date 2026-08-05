"""
SAA Fiber Photometry Analysis Package
Analysis pipeline for Signaled Active Avoidance experiments

Author: Shrestha Lab, Stony Brook University
"""

__version__ = '1.0.0'
__author__ = 'Shrestha Lab'

from . import core
from . import ingest
from . import io
from . import processing
from . import visualization
from . import utils

__all__ = [
    'core',
    'ingest',
    'io',
    'processing',
    'visualization',
    'utils',
]
