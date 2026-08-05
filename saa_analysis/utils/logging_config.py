"""
Logging configuration for SAA Fiber Photometry Analysis
Centralized logging setup with file and console handlers
"""

import logging
import sys
from pathlib import Path
from datetime import datetime


def setup_logging(output_dir, level='INFO', log_to_file=True):
    """
    Setup logging configuration with file and console handlers.
    
    Args:
        output_dir: Directory to save log file
        level: Logging level ('DEBUG', 'INFO', 'WARNING', 'ERROR')
        log_to_file: Whether to log to file (default True)
        
    Returns:
        logging.Logger: Configured root logger
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Create formatter
    formatter = logging.Formatter(
        fmt='%(asctime)s | %(levelname)-8s | %(name)-25s | %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # Get root logger
    logger = logging.getLogger()
    logger.setLevel(getattr(logging, level.upper()))
    
    # Remove any existing handlers
    logger.handlers = []
    
    # Console handler (always add)
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)  # Console shows INFO and above
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # File handler (optional)
    if log_to_file:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        log_file = output_dir / f'saa_analysis_{timestamp}.log'
        
        file_handler = logging.FileHandler(log_file, mode='w')
        file_handler.setLevel(getattr(logging, level.upper()))
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
        
        logger.info(f"Log file created: {log_file}")
    
    return logger


def get_logger(name):
    """
    Get a logger with the specified name.
    
    Args:
        name: Logger name (typically __name__ from calling module)
        
    Returns:
        logging.Logger: Logger instance
    """
    return logging.getLogger(name)


def set_log_level(level):
    """
    Change the log level for all handlers.
    
    Args:
        level: New logging level ('DEBUG', 'INFO', 'WARNING', 'ERROR')
    """
    logger = logging.getLogger()
    logger.setLevel(getattr(logging, level.upper()))
    
    for handler in logger.handlers:
        handler.setLevel(getattr(logging, level.upper()))
    
    logger.info(f"Log level changed to: {level}")


def add_file_handler(output_dir, filename=None, level='DEBUG'):
    """
    Add an additional file handler to the logger.
    
    Args:
        output_dir: Directory to save log file
        filename: Log filename (if None, generates timestamp-based name)
        level: Logging level for this handler
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    if filename is None:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f'saa_analysis_{timestamp}.log'
    
    log_file = output_dir / filename
    
    # Create handler
    file_handler = logging.FileHandler(log_file, mode='w')
    file_handler.setLevel(getattr(logging, level.upper()))
    
    # Create formatter
    formatter = logging.Formatter(
        fmt='%(asctime)s | %(levelname)-8s | %(name)-25s | %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    file_handler.setFormatter(formatter)
    
    # Add to root logger
    logger = logging.getLogger()
    logger.addHandler(file_handler)
    
    logger.info(f"Added file handler: {log_file}")


def log_system_info():
    """Log system information for debugging."""
    import platform
    import sys
    
    logger = logging.getLogger(__name__)
    
    logger.info("="*80)
    logger.info("SYSTEM INFORMATION")
    logger.info("="*80)
    logger.info(f"Python version: {sys.version}")
    logger.info(f"Platform: {platform.platform()}")
    logger.info(f"Processor: {platform.processor()}")
    logger.info(f"Machine: {platform.machine()}")
    logger.info("="*80)


def log_package_versions():
    """Log versions of key packages."""
    import importlib
    
    logger = logging.getLogger(__name__)
    
    packages = [
        'numpy', 'pandas', 'scipy', 'matplotlib', 
        'seaborn', 'tdt', 'openpyxl', 'yaml'
    ]
    
    logger.info("="*80)
    logger.info("PACKAGE VERSIONS")
    logger.info("="*80)
    
    for package_name in packages:
        try:
            package = importlib.import_module(package_name)
            version = getattr(package, '__version__', 'unknown')
            logger.info(f"{package_name}: {version}")
        except ImportError:
            logger.warning(f"{package_name}: NOT INSTALLED")
    
    logger.info("="*80)


class LogContext:
    """
    Context manager for temporary log level changes.
    
    Usage:
        with LogContext('DEBUG'):
            # Code here runs with DEBUG logging
            pass
        # Log level returns to previous setting
    """
    
    def __init__(self, level):
        """
        Initialize context manager.
        
        Args:
            level: Temporary log level
        """
        self.level = level
        self.original_level = None
    
    def __enter__(self):
        """Enter context - set new log level."""
        logger = logging.getLogger()
        self.original_level = logger.level
        logger.setLevel(getattr(logging, self.level.upper()))
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Exit context - restore original log level."""
        logger = logging.getLogger()
        logger.setLevel(self.original_level)


def log_function_call(func):
    """
    Decorator to log function calls with arguments.
    
    Usage:
        @log_function_call
        def my_function(arg1, arg2):
            pass
    """
    import functools
    
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        logger = logging.getLogger(func.__module__)
        
        # Log function call
        args_repr = [repr(a) for a in args]
        kwargs_repr = [f"{k}={v!r}" for k, v in kwargs.items()]
        signature = ", ".join(args_repr + kwargs_repr)
        
        logger.debug(f"Calling {func.__name__}({signature})")
        
        try:
            result = func(*args, **kwargs)
            logger.debug(f"{func.__name__} completed successfully")
            return result
        except Exception as e:
            logger.error(f"{func.__name__} raised {type(e).__name__}: {e}")
            raise
    
    return wrapper


def log_execution_time(func):
    """
    Decorator to log function execution time.
    
    Usage:
        @log_execution_time
        def my_function():
            pass
    """
    import functools
    import time
    
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        logger = logging.getLogger(func.__module__)
        
        start_time = time.time()
        result = func(*args, **kwargs)
        end_time = time.time()
        
        elapsed = end_time - start_time
        logger.info(f"{func.__name__} took {elapsed:.2f} seconds")
        
        return result
    
    return wrapper


# Module-level convenience functions
def debug(msg, *args, **kwargs):
    """Log a debug message."""
    logging.debug(msg, *args, **kwargs)


def info(msg, *args, **kwargs):
    """Log an info message."""
    logging.info(msg, *args, **kwargs)


def warning(msg, *args, **kwargs):
    """Log a warning message."""
    logging.warning(msg, *args, **kwargs)


def error(msg, *args, **kwargs):
    """Log an error message."""
    logging.error(msg, *args, **kwargs)


def critical(msg, *args, **kwargs):
    """Log a critical message."""
    logging.critical(msg, *args, **kwargs)