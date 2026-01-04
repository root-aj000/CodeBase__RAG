"""
Shared data models for code parsing.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional

@dataclass
class ParsedFile:
    """Represents a parsed source file."""
    file_path: str
    relative_path: str
    content: str
    language: str  # "typescript", "python", etc.
    tree: Any = None  # tree-sitter Tree
    
    # Generic lists of extracted symbols
    imports: List[Dict[str, Any]] = field(default_factory=list)
    exports: List[Dict[str, Any]] = field(default_factory=list)
    functions: List[Dict[str, Any]] = field(default_factory=list)
    classes: List[Dict[str, Any]] = field(default_factory=list)
    
    # TS/JS specific
    interfaces: List[Dict[str, Any]] = field(default_factory=list)
    types: List[Dict[str, Any]] = field(default_factory=list)
    components: List[Dict[str, Any]] = field(default_factory=list)
