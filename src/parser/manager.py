"""
Parser manager for handling multiple languages.
"""

import os
import logging
from pathlib import Path
from typing import List, Optional, Set

from ..config import get_config
from .models import ParsedFile
from .typescript_parser import TypeScriptParser
from .python_parser import PythonParser

logger = logging.getLogger(__name__)


class ParserManager:
    """
    Manages parsing for multiple languages.
    """
    
    def __init__(self, base_path: Optional[str] = None):
        """Initialize the parser manager."""
        self.base_path = Path(base_path) if base_path else Path.cwd()
        self.ts_parser = TypeScriptParser(str(self.base_path))
        self.py_parser = PythonParser(str(self.base_path))
        
    def parse_file(self, file_path: str) -> Optional[ParsedFile]:
        """Parse a file using the appropriate parser."""
        file_path = str(file_path)
        
        if file_path.endswith(".py"):
            return self.py_parser.parse_file(file_path)
        elif file_path.endswith((".ts", ".tsx", ".js", ".jsx")):
            return self.ts_parser.parse_file(file_path)
            
        return None
        
    def scan_directory(self, directory: Optional[str] = None) -> List[ParsedFile]:
        """
        Scan a directory and parse all supported files.
        """
        config = get_config()
        scan_dir = Path(directory or config.codebase.path or self.base_path)
        
        if not scan_dir.exists():
            logger.error(f"Directory not found: {scan_dir}")
            return []
            
        parsed_files = []
        exclude_dirs = set(config.codebase.exclude_dirs)
        extensions = set(config.codebase.extensions)
        
        # Ensure we look for .py if it's not in extensions yet (handled by config update later)
        # But if user puts .py in config, it will be here.
        # We can also force it if we want to be safe.
        
        for root, dirs, files in os.walk(scan_dir):
            dirs[:] = [d for d in dirs if d not in exclude_dirs]
            
            for file in files:
                # Check extension against supported list (should be in config)
                if any(file.endswith(ext) for ext in extensions):
                    file_path = os.path.join(root, file)
                    parsed = self.parse_file(file_path)
                    if parsed:
                        parsed_files.append(parsed)
        
        logger.info(f"Parsed {len(parsed_files)} files from {scan_dir}")
        return parsed_files
