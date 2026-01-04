"""
Python parser using tree-sitter.
Extracts AST information for semantic analysis.
"""

import os
from pathlib import Path
from typing import List, Optional, Dict, Any
import logging

try:
    import tree_sitter_python as ts_python
    from tree_sitter import Language, Parser, Node
    TREE_SITTER_AVAILABLE = True
except ImportError:
    TREE_SITTER_AVAILABLE = False

from ..config import get_config
from .models import ParsedFile

logger = logging.getLogger(__name__)


class PythonParser:
    """
    Parser for Python files using tree-sitter.
    
    Supports:
    - .py (Python)
    """
    
    def __init__(self, base_path: Optional[str] = None):
        """Initialize the parser with optional base path for relative paths."""
        self.base_path = Path(base_path) if base_path else Path.cwd()
        self._parser: Optional[Parser] = None
        self._language: Optional[Language] = None
        self._initialized = False
        
        if TREE_SITTER_AVAILABLE:
            self._init_parser()
    
    def _init_parser(self) -> None:
        """Initialize tree-sitter parser for Python."""
        try:
            self._language = Language(ts_python.language())
            self._parser = Parser()
            self._parser.language = self._language
            
            self._initialized = True
            logger.info("Python tree-sitter parser initialized")
            
        except Exception as e:
            logger.error(f"Failed to initialize Python parser: {e}")
            self._initialized = False
    
    def parse_file(self, file_path: str) -> Optional[ParsedFile]:
        """Parse a single Python file."""
        path = Path(file_path)
        
        if not path.exists():
            return None
            
        try:
            content = path.read_text(encoding="utf-8")
        except Exception as e:
            logger.error(f"Failed to read file {file_path}: {e}")
            return None
        
        # Calculate relative path
        try:
            relative_path = str(path.relative_to(self.base_path))
        except ValueError:
            relative_path = str(path)
        
        parsed = ParsedFile(
            file_path=str(path.absolute()),
            relative_path=relative_path.replace("\\", "/"),
            content=content,
            language="python",
        )
        
        if self._initialized and self._parser:
            try:
                tree = self._parser.parse(content.encode("utf-8"))
                parsed.tree = tree
                
                self._extract_imports(parsed, tree.root_node, content)
                self._extract_functions(parsed, tree.root_node, content)
                self._extract_classes(parsed, tree.root_node, content)
                
            except Exception as e:
                logger.error(f"Tree-sitter parsing failed for {file_path}: {e}")
        else:
            # TODO: Implement regex fallback
            pass
            
        return parsed

    def _get_node_text(self, node: Node, content: str) -> str:
        """Extract text content from a tree-sitter node."""
        return content[node.start_byte:node.end_byte]

    def _extract_imports(self, parsed: ParsedFile, root: Node, content: str) -> None:
        """Extract import statements."""
        def traverse(node: Node):
            if node.type == "import_statement":
                # import x, y
                text = self._get_node_text(node, content)
                parsed.imports.append({
                    "text": text,
                    "start_line": node.start_point[0] + 1,
                    "end_line": node.end_point[0] + 1,
                    # Simplification: treat the whole line as one import source for now
                    "source": text, 
                })
            elif node.type == "import_from_statement":
                # from x import y
                module_name = None
                for child in node.children:
                    if child.type == "dotted_name":
                        module_name = self._get_node_text(child, content)
                        break
                
                parsed.imports.append({
                    "text": self._get_node_text(node, content),
                    "start_line": node.start_point[0] + 1,
                    "end_line": node.end_point[0] + 1,
                    "source": module_name,
                })

            for child in node.children:
                traverse(child)
        
        traverse(root)

    def _extract_functions(self, parsed: ParsedFile, root: Node, content: str) -> None:
        """Extract functions."""
        def traverse(node: Node, parent_class: Optional[str] = None):
            if node.type == "function_definition":
                func_info = self._parse_function_node(node, content, parent_class)
                if func_info:
                    parsed.functions.append(func_info)
            
            if node.type == "class_definition":
                class_name = None
                for child in node.children:
                    if child.type == "identifier":
                        class_name = self._get_node_text(child, content)
                        break
                for child in node.children:
                    traverse(child, class_name)
            else:
                for child in node.children:
                    traverse(child, parent_class)
        
        traverse(root)

    def _parse_function_node(self, node: Node, content: str, parent_class: Optional[str] = None) -> Dict[str, Any]:
        """Parse function node."""
        name = None
        params = []
        return_type = None
        
        for child in node.children:
            if child.type == "identifier":
                name = self._get_node_text(child, content)
            elif child.type == "parameters":
                for param in child.children:
                    if param.type == "identifier" or param.type == "typed_parameter" or param.type == "default_parameter":
                        params.append({"text": self._get_node_text(param, content)})
            elif child.type == "type":
                return_type = self._get_node_text(child, content)
                
        return {
            "name": name,
            "text": self._get_node_text(node, content),
            "start_line": node.start_point[0] + 1,
            "end_line": node.end_point[0] + 1,
            "parent_class": parent_class,
            "parameters": params,
            "return_type": return_type,
            "is_async": "async" in self._get_node_text(node, content).split("def")[0], # Rough check
            "is_exported": not name.startswith("_") if name else True, # Python convention
        }

    def _extract_classes(self, parsed: ParsedFile, root: Node, content: str) -> None:
        """Extract classes."""
        def traverse(node: Node):
            if node.type == "class_definition":
                class_info = {
                    "name": None,
                    "text": self._get_node_text(node, content),
                    "start_line": node.start_point[0] + 1,
                    "end_line": node.end_point[0] + 1,
                    "extends": None,
                    "methods": [],
                }
                
                for child in node.children:
                    if child.type == "identifier":
                        class_info["name"] = self._get_node_text(child, content)
                    elif child.type == "argument_list":
                        # Inheritance
                        class_info["extends"] = self._get_node_text(child, content)
                    elif child.type == "block":
                        self._extract_class_methods(class_info, child, content)
                
                parsed.classes.append(class_info)
            
            for child in node.children:
                traverse(child)
        
        traverse(root)

    def _extract_class_methods(self, class_info: Dict, block_node: Node, content: str) -> None:
        """Extract methods from class block."""
        for child in block_node.children:
            if child.type == "function_definition":
                method_info = self._parse_function_node(child, content, class_info["name"])
                class_info["methods"].append(method_info)
