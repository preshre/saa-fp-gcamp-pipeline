"""
Core analysis modules for SAA fiber photometry
Contains base classes and SAA-specific analysis
"""

from .base_mouse import BaseMouse
from .trial_classifier import TrialClassifier
from .saa_mouse import SAAMouse

__all__ = [
    'BaseMouse',
    'TrialClassifier',
    'SAAMouse'
]