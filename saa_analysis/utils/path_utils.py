"""
Path utilities for SAA Fiber Photometry Analysis
Handles Windows long paths, path sanitization, and directory operations
"""

import os
import sys
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


def sanitize_path(path_str):
    """
    Sanitize path string by removing quotes and extra whitespace.
    
    Args:
        path_str: Raw path string (may have quotes, whitespace)
        
    Returns:
        str: Cleaned path string
        
    Examples:
        >>> sanitize_path('"C:/My Path/file.txt"')
        'C:/My Path/file.txt'
        >>> sanitize_path('  /path/to/file  ')
        '/path/to/file'
    """
    if path_str is None:
        return None
    
    # Strip whitespace
    path_str = str(path_str).strip()
    
    # Remove surrounding quotes (single or double)
    path_str = path_str.strip('"').strip("'")
    
    # Strip again in case quotes had whitespace
    path_str = path_str.strip()
    
    return path_str


def resolve_long_path(path_str):
    """
    Resolve Windows long path issues by adding \\\\?\\ prefix if needed.
    
    Args:
        path_str: Path string
        
    Returns:
        str: Resolved path string
        
    Note:
        Windows has a 260 character path limit (MAX_PATH) unless the
        \\\\?\\ prefix is used. This function automatically adds it
        for long paths on Windows.
    """
    path_str = sanitize_path(path_str)
    
    if path_str is None:
        return None
    
    # Only for Windows
    if sys.platform != 'win32':
        return path_str
    
    # Check if path is already in UNC format
    if path_str.startswith('\\\\?\\'):
        return path_str
    
    # Check if path is longer than 260 characters
    if len(path_str) > 260:
        # Convert to absolute path
        abs_path = str(Path(path_str).resolve())
        
        # Add \\?\ prefix
        if not abs_path.startswith('\\\\?\\'):
            abs_path = f'\\\\?\\{abs_path}'
        
        logger.debug(f"Converted long path: {path_str[:50]}... -> {abs_path[:50]}...")
        return abs_path
    
    return path_str


def ensure_directory(path, create=True):
    """
    Ensure directory exists, optionally creating it.
    
    Args:
        path: Directory path
        create: Whether to create directory if it doesn't exist (default True)
        
    Returns:
        Path: Path object pointing to directory
        
    Raises:
        FileNotFoundError: If directory doesn't exist and create=False
    """
    path = Path(path)
    
    if not path.exists():
        if create:
            path.mkdir(parents=True, exist_ok=True)
            logger.debug(f"Created directory: {path}")
        else:
            raise FileNotFoundError(f"Directory does not exist: {path}")
    
    if not path.is_dir():
        raise NotADirectoryError(f"Path exists but is not a directory: {path}")
    
    return path


def ensure_parent_directory(filepath, create=True):
    """
    Ensure parent directory of a file exists.
    
    Args:
        filepath: File path
        create: Whether to create parent directory if it doesn't exist
        
    Returns:
        Path: Path object pointing to parent directory
    """
    filepath = Path(filepath)
    parent = filepath.parent
    
    return ensure_directory(parent, create=create)


def get_file_size(filepath, human_readable=True):
    """
    Get size of a file.
    
    Args:
        filepath: Path to file
        human_readable: If True, return human-readable string (e.g., "1.5 MB")
                       If False, return size in bytes
        
    Returns:
        str or int: File size
    """
    filepath = Path(filepath)
    
    if not filepath.exists():
        raise FileNotFoundError(f"File not found: {filepath}")
    
    size_bytes = filepath.stat().st_size
    
    if not human_readable:
        return size_bytes
    
    # Convert to human-readable format
    for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
        if size_bytes < 1024.0:
            return f"{size_bytes:.1f} {unit}"
        size_bytes /= 1024.0
    
    return f"{size_bytes:.1f} PB"


def get_directory_size(dirpath, human_readable=True):
    """
    Get total size of all files in a directory (recursive).
    
    Args:
        dirpath: Path to directory
        human_readable: If True, return human-readable string
        
    Returns:
        str or int: Total size
    """
    dirpath = Path(dirpath)
    
    if not dirpath.is_dir():
        raise NotADirectoryError(f"Not a directory: {dirpath}")
    
    total_size = 0
    for item in dirpath.rglob('*'):
        if item.is_file():
            total_size += item.stat().st_size
    
    if not human_readable:
        return total_size
    
    # Convert to human-readable format
    size_bytes = total_size
    for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
        if size_bytes < 1024.0:
            return f"{size_bytes:.1f} {unit}"
        size_bytes /= 1024.0
    
    return f"{size_bytes:.1f} PB"


def list_files(directory, pattern='*', recursive=True):
    """
    List files in directory matching pattern.
    
    Args:
        directory: Directory to search
        pattern: Glob pattern (e.g., '*.txt', '*.tev')
        recursive: Whether to search recursively
        
    Returns:
        list: List of Path objects
    """
    directory = Path(directory)
    
    if not directory.is_dir():
        raise NotADirectoryError(f"Not a directory: {directory}")
    
    if recursive:
        files = list(directory.rglob(pattern))
    else:
        files = list(directory.glob(pattern))
    
    return files


def find_files_by_extension(directory, extensions, recursive=True):
    """
    Find all files with specified extensions.
    
    Args:
        directory: Directory to search
        extensions: List of extensions (e.g., ['.txt', '.csv'])
                   or single extension string
        recursive: Whether to search recursively
        
    Returns:
        list: List of Path objects
    """
    if isinstance(extensions, str):
        extensions = [extensions]
    
    # Ensure extensions start with dot
    extensions = [ext if ext.startswith('.') else f'.{ext}' for ext in extensions]
    
    directory = Path(directory)
    files = []
    
    for ext in extensions:
        pattern = f'*{ext}'
        files.extend(list_files(directory, pattern, recursive))
    
    return files


def create_output_structure(base_dir, subdirs=None):
    """
    Create standard output directory structure.
    
    Args:
        base_dir: Base output directory
        subdirs: List of subdirectories to create
                If None, creates standard structure
        
    Returns:
        dict: Dictionary mapping subdirectory names to Path objects
    """
    base_dir = Path(base_dir)
    
    if subdirs is None:
        subdirs = [
            'Individual_Plots',
            'Group_Plots',
            'Consolidated_Excel',
            'QC_Plots',
            'Logs'
        ]
    
    structure = {'base': base_dir}
    
    for subdir in subdirs:
        path = base_dir / subdir
        ensure_directory(path, create=True)
        structure[subdir] = path
    
    logger.info(f"Created output structure in: {base_dir}")
    
    return structure


def safe_filename(filename, replace_char='_'):
    """
    Make filename safe by removing/replacing invalid characters.
    
    Args:
        filename: Original filename
        replace_char: Character to use as replacement (default '_')
        
    Returns:
        str: Safe filename
    """
    # Invalid characters for Windows filenames
    invalid_chars = '<>:"/\\|?*'
    
    safe_name = filename
    for char in invalid_chars:
        safe_name = safe_name.replace(char, replace_char)
    
    # Remove leading/trailing spaces and dots
    safe_name = safe_name.strip('. ')
    
    return safe_name


def increment_filename(filepath, separator='_'):
    """
    Increment filename if it already exists (e.g., file_1.txt, file_2.txt).
    
    Args:
        filepath: Original file path
        separator: Separator to use before number (default '_')
        
    Returns:
        Path: New unique file path
    """
    filepath = Path(filepath)
    
    if not filepath.exists():
        return filepath
    
    # Split filename and extension
    stem = filepath.stem
    suffix = filepath.suffix
    parent = filepath.parent
    
    # Find next available number
    counter = 1
    while True:
        new_name = f"{stem}{separator}{counter}{suffix}"
        new_path = parent / new_name
        
        if not new_path.exists():
            return new_path
        
        counter += 1


def get_relative_path(path, base_path):
    """
    Get relative path from base path.
    
    Args:
        path: Target path
        base_path: Base path
        
    Returns:
        Path: Relative path
    """
    path = Path(path).resolve()
    base_path = Path(base_path).resolve()
    
    try:
        return path.relative_to(base_path)
    except ValueError:
        # Paths are on different drives or not related
        return path


def is_subdirectory(child, parent):
    """
    Check if child is a subdirectory of parent.
    
    Args:
        child: Potential child directory
        parent: Potential parent directory
        
    Returns:
        bool: True if child is subdirectory of parent
    """
    child = Path(child).resolve()
    parent = Path(parent).resolve()
    
    try:
        child.relative_to(parent)
        return True
    except ValueError:
        return False


def copy_file(source, destination, overwrite=False):
    """
    Copy file to destination.
    
    Args:
        source: Source file path
        destination: Destination file path
        overwrite: Whether to overwrite if destination exists
        
    Returns:
        Path: Destination path
    """
    import shutil
    
    source = Path(source)
    destination = Path(destination)
    
    if not source.exists():
        raise FileNotFoundError(f"Source file not found: {source}")
    
    if destination.exists() and not overwrite:
        raise FileExistsError(f"Destination already exists: {destination}")
    
    # Ensure parent directory exists
    ensure_parent_directory(destination)
    
    # Copy file
    shutil.copy2(source, destination)
    logger.debug(f"Copied: {source} -> {destination}")
    
    return destination