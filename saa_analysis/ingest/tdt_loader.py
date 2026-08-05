"""
TDT data loader utilities
Helper functions for loading and validating TDT tank data
"""

import tdt
import numpy as np
import logging
from pathlib import Path


class TDTLoader:
    """
    Utility class for loading TDT tank data.
    Provides validation and helper methods.
    """
    
    def __init__(self):
        """Initialize TDT loader."""
        self.logger = logging.getLogger(self.__class__.__name__)
    
    def load_tank(self, tdt_path, t1=None, t2=None):
        """
        Load TDT tank with optional time range.
        
        Args:
            tdt_path: Path to TDT tank directory
            t1: Start time (seconds), optional
            t2: End time (seconds), optional
            
        Returns:
            TDT data structure
            
        Raises:
            FileNotFoundError: If tank not found
            ValueError: If required streams/epocs missing
        """
        tdt_path = Path(tdt_path)
        
        if not tdt_path.exists():
            raise FileNotFoundError(f"TDT tank not found: {tdt_path}")
        
        self.logger.debug(f"Loading TDT tank: {tdt_path.name}")
        
        # Load data
        if t1 is not None and t2 is not None:
            data = tdt.read_block(str(tdt_path), t1=t1, t2=t2)
        elif t1 is not None:
            data = tdt.read_block(str(tdt_path), t1=t1)
        else:
            data = tdt.read_block(str(tdt_path))
        
        self.logger.debug(f"Loaded tank: {len(data.streams)} streams, {len(data.epocs)} epocs")
        
        return data
    
    def validate_streams(self, data, required_streams):
        """
        Validate that required streams exist in TDT data.
        
        Args:
            data: TDT data structure
            required_streams: List of required stream names
            
        Raises:
            ValueError: If required stream is missing
        """
        for stream_name in required_streams:
            if not hasattr(data.streams, stream_name):
                available = list(data.streams.keys()) if hasattr(data, 'streams') else []
                raise ValueError(
                    f"Required stream '{stream_name}' not found in TDT data.\n"
                    f"Available streams: {available}"
                )
        
        self.logger.debug(f"✓ All required streams present: {required_streams}")
    
    def validate_epocs(self, data, required_epocs, optional_epocs=None):
        """
        Validate that required epocs exist in TDT data.
        
        Args:
            data: TDT data structure
            required_epocs: List of required epoc names
            optional_epocs: List of optional epoc names (just warn if missing)
            
        Raises:
            ValueError: If required epoc is missing
        """
        if optional_epocs is None:
            optional_epocs = []
        
        # Check required epocs
        for epoc_name in required_epocs:
            if not hasattr(data.epocs, epoc_name):
                available = list(data.epocs.keys()) if hasattr(data, 'epocs') else []
                raise ValueError(
                    f"Required epoc '{epoc_name}' not found in TDT data.\n"
                    f"Available epocs: {available}"
                )
        
        self.logger.debug(f"✓ All required epocs present: {required_epocs}")
        
        # Check optional epocs (just warn)
        for epoc_name in optional_epocs:
            if not hasattr(data.epocs, epoc_name):
                self.logger.warning(f"Optional epoc '{epoc_name}' not found")
    
    def get_stream_info(self, data, stream_name):
        """
        Get information about a stream.
        
        Args:
            data: TDT data structure
            stream_name: Name of stream
            
        Returns:
            dict: Stream info (fs, n_samples, duration)
        """
        if not hasattr(data.streams, stream_name):
            return None
        
        stream = data.streams[stream_name]
        
        info = {
            'name': stream_name,
            'fs': stream.fs,
            'n_samples': len(stream.data),
            'duration': len(stream.data) / stream.fs,
            'start_time': stream.start_time if hasattr(stream, 'start_time') else 0
        }
        
        return info
    
    def get_epoc_info(self, data, epoc_name):
        """
        Get information about an epoc.
        
        Args:
            data: TDT data structure
            epoc_name: Name of epoc
            
        Returns:
            dict: Epoc info (n_events, onset times, offset times)
        """
        if not hasattr(data.epocs, epoc_name):
            return None
        
        epoc = data.epocs[epoc_name]
        
        info = {
            'name': epoc_name,
            'n_events': len(epoc.onset),
            'onset': epoc.onset,
            'offset': epoc.offset if hasattr(epoc, 'offset') else None,
            'data': epoc.data if hasattr(epoc, 'data') else None
        }
        
        return info
    
    def extract_signals(self, data, signal_stream, control_stream):
        """
        Extract and align signal and control streams.
        
        Args:
            data: TDT data structure
            signal_stream: Name of GCaMP signal stream
            control_stream: Name of isosbestic control stream
            
        Returns:
            tuple: (signal, control, fs, time)
        """
        # Validate streams exist
        self.validate_streams(data, [signal_stream, control_stream])
        
        # Get signals
        signal = data.streams[signal_stream].data
        control = data.streams[control_stream].data
        fs = data.streams[signal_stream].fs
        
        # Ensure same length
        min_len = min(len(signal), len(control))
        signal = signal[:min_len]
        control = control[:min_len]
        
        # Create time vector
        time = np.arange(len(signal)) / fs
        
        self.logger.debug(
            f"Extracted signals: {len(signal)} samples at {fs:.2f} Hz ({len(signal)/fs:.2f}s)"
        )
        
        return signal, control, fs, time
    
    def calculate_t1_for_session(self, tdt_path, session_type, cs_buffer=120):
        """
        Calculate appropriate t1 (start time) for a session.
        
        Args:
            tdt_path: Path to TDT tank
            session_type: Session type (SAA1, SAA2, LTM1, etc.)
            cs_buffer: Time before first CS to include (seconds)
            
        Returns:
            float: Calculated t1 value
        """
        # Load data to get CS onset times
        data_temp = self.load_tank(tdt_path)
        
        if not hasattr(data_temp.epocs, 'CS__'):
            raise ValueError("CS__ epoc not found")
        
        cs_onset = data_temp.epocs.CS__.onset
        
        # Determine t1 based on session type
        if 'SAA' in session_type.upper():
            # Training sessions
            if len(cs_onset) == 12:
                # 12 trials = 1 habituation + 11 real trials
                t1 = cs_onset[1] - cs_buffer
            elif len(cs_onset) == 11:
                # 11 trials = all real trials
                t1 = cs_onset[0] - cs_buffer
            else:
                self.logger.warning(
                    f"Unexpected CS count: {len(cs_onset)} for {session_type}"
                )
                t1 = cs_onset[0] - cs_buffer
        else:
            # LTM sessions
            t1 = cs_onset[0] - cs_buffer
        
        self.logger.debug(f"Calculated t1 = {t1:.2f}s for {session_type}")
        
        return t1