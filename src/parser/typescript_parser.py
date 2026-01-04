"""
TypeScript/JavaScript parser using tree-sitter.
Extracts AST information for semantic analysis.
"""

import os
from pathlib import Path
from typing import List, Optional, Dict, Any, Set
from dataclasses import dataclass, field
import logging

try:
    import tree_sitter_typescript as ts_typescript
    import tree_sitter_javascript as ts_javascript
    from tree_sitter import Language, Parser, Node
    TREE_SITTER_AVAILABLE = True
except ImportError:
    TREE_SITTER_AVAILABLE = False

from ..config import get_config
from .models import ParsedFile

logger = logging.getLogger(__name__)


class TypeScriptParser:
    """
    Parser for TypeScript and JavaScript files using tree-sitter.
    
    Supports:
    - .ts, .tsx (TypeScript)
    - .js, .jsx (JavaScript)
    """
    
    def __init__(self, base_path: Optional[str] = None):
        """Initialize the parser with optional base path for relative paths."""
        self.base_path = Path(base_path) if base_path else Path.cwd()
        self._parsers: Dict[str, Parser] = {}
        self._languages: Dict[str, Language] = {}
        self._initialized = False
        
        if TREE_SITTER_AVAILABLE:
            self._init_parsers()
    
    def _init_parsers(self) -> None:
        """Initialize tree-sitter parsers for each language."""
        try:
            # TypeScript
            self._languages["typescript"] = Language(ts_typescript.language_typescript())
            self._languages["tsx"] = Language(ts_typescript.language_tsx())
            
            # JavaScript
            self._languages["javascript"] = Language(ts_javascript.language())
            self._languages["jsx"] = Language(ts_javascript.language())  # Same as JS
            
            # Create parsers
            for lang_name, language in self._languages.items():
                parser = Parser()
                parser.language = language
                self._parsers[lang_name] = parser
            
            self._initialized = True
            logger.info("Tree-sitter parsers initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize tree-sitter parsers: {e}")
            self._initialized = False
    
    def _get_language(self, file_path: str) -> Optional[str]:
        """Determine the language based on file extension."""
        ext = Path(file_path).suffix.lower()
        mapping = {
            ".ts": "typescript",
            ".tsx": "tsx",
            ".js": "javascript",
            ".jsx": "jsx",
        }
        return mapping.get(ext)
    
    def parse_file(self, file_path: str) -> Optional[ParsedFile]:
        """
        Parse a single TypeScript/JavaScript file.
        
        Args:
            file_path: Path to the file to parse
            
        Returns:
            ParsedFile object or None if parsing failed
        """
        path = Path(file_path)
        
        if not path.exists():
            logger.warning(f"File not found: {file_path}")
            return None
        
        language = self._get_language(file_path)
        if not language:
            logger.warning(f"Unsupported file type: {file_path}")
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
        
        # Create parsed file object
        parsed = ParsedFile(
            file_path=str(path.absolute()),
            relative_path=relative_path.replace("\\", "/"),
            content=content,
            language=language,
        )
        
        # Parse with tree-sitter if available
        if self._initialized and language in self._parsers:
            try:
                parser = self._parsers[language]
                tree = parser.parse(content.encode("utf-8"))
                parsed.tree = tree
                
                # Extract information from AST
                self._extract_imports(parsed, tree.root_node, content)
                self._extract_exports(parsed, tree.root_node, content)
                self._extract_functions(parsed, tree.root_node, content)
                self._extract_classes(parsed, tree.root_node, content)
                self._extract_interfaces(parsed, tree.root_node, content)
                self._extract_types(parsed, tree.root_node, content)
                self._detect_react_components(parsed)
                
            except Exception as e:
                logger.error(f"Tree-sitter parsing failed for {file_path}: {e}")
        else:
            # Fallback: Basic regex-based extraction
            self._fallback_extraction(parsed)
        
        return parsed
    
    def _get_node_text(self, node: Node, content: str) -> str:
        """Extract text content from a tree-sitter node."""
        return content[node.start_byte:node.end_byte]
    
    def _extract_imports(self, parsed: ParsedFile, root: Node, content: str) -> None:
        """Extract import statements."""
        import_types = ["import_statement", "import_require_clause"]
        
        def traverse(node: Node):
            if node.type in import_types:
                import_info = {
                    "text": self._get_node_text(node, content),
                    "start_line": node.start_point[0] + 1,
                    "end_line": node.end_point[0] + 1,
                    "source": None,
                    "specifiers": [],
                }
                
                # Find the source module
                for child in node.children:
                    if child.type == "string":
                        import_info["source"] = self._get_node_text(child, content).strip("'\"")
                    elif child.type == "import_clause":
                        for spec in child.children:
                            if spec.type == "identifier":
                                import_info["specifiers"].append({
                                    "type": "default",
                                    "name": self._get_node_text(spec, content)
                                })
                            elif spec.type == "named_imports":
                                for named in spec.children:
                                    if named.type == "import_specifier":
                                        import_info["specifiers"].append({
                                            "type": "named",
                                            "name": self._get_node_text(named, content)
                                        })
                
                parsed.imports.append(import_info)
            
            for child in node.children:
                traverse(child)
        
        traverse(root)
    
    def _extract_exports(self, parsed: ParsedFile, root: Node, content: str) -> None:
        """Extract export statements."""
        export_types = ["export_statement", "export_clause"]
        
        def traverse(node: Node):
            if node.type in export_types:
                export_info = {
                    "text": self._get_node_text(node, content),
                    "start_line": node.start_point[0] + 1,
                    "end_line": node.end_point[0] + 1,
                    "is_default": "default" in self._get_node_text(node, content),
                    "names": [],
                }
                
                # Extract exported names
                for child in node.children:
                    if child.type == "identifier":
                        export_info["names"].append(self._get_node_text(child, content))
                    elif child.type == "export_clause":
                        for spec in child.children:
                            if spec.type == "export_specifier":
                                export_info["names"].append(self._get_node_text(spec, content))
                
                parsed.exports.append(export_info)
            
            for child in node.children:
                traverse(child)
        
        traverse(root)
    
    def _extract_functions(self, parsed: ParsedFile, root: Node, content: str) -> None:
        """Extract function declarations."""
        func_types = [
            "function_declaration",
            "arrow_function",
            "function_expression",
            "method_definition",
            "function_signature",
        ]
        
        def traverse(node: Node, parent_class: Optional[str] = None):
            if node.type in func_types:
                func_info = self._parse_function_node(node, content, parent_class)
                if func_info and func_info.get("name"):
                    parsed.functions.append(func_info)
            
            # Track class context
            if node.type == "class_declaration":
                class_name = None
                for child in node.children:
                    if child.type == "identifier" or child.type == "type_identifier":
                        class_name = self._get_node_text(child, content)
                        break
                for child in node.children:
                    traverse(child, class_name)
            else:
                for child in node.children:
                    traverse(child, parent_class)
        
        traverse(root)
    
    def _parse_function_node(self, node: Node, content: str, parent_class: Optional[str] = None) -> Dict[str, Any]:
        """Parse a function node into a dictionary."""
        func_info = {
            "name": None,
            "text": self._get_node_text(node, content),
            "start_line": node.start_point[0] + 1,
            "end_line": node.end_point[0] + 1,
            "parent_class": parent_class,
            "parameters": [],
            "return_type": None,
            "is_async": False,
            "is_exported": False,
        }
        
        # Check for async
        full_text = self._get_node_text(node, content)
        if "async" in full_text[:50]:
            func_info["is_async"] = True
        
        # Extract function name and parameters
        for child in node.children:
            if child.type == "identifier":
                func_info["name"] = self._get_node_text(child, content)
            elif child.type == "property_identifier":
                func_info["name"] = self._get_node_text(child, content)
            elif child.type == "formal_parameters" or child.type == "parameter_list":
                func_info["parameters"] = self._extract_parameters(child, content)
            elif child.type == "type_annotation":
                func_info["return_type"] = self._get_node_text(child, content).strip(": ")
        
        # Handle variable declarations with arrow functions
        if not func_info["name"] and node.parent:
            parent = node.parent
            if parent.type == "variable_declarator":
                for sibling in parent.children:
                    if sibling.type == "identifier":
                        func_info["name"] = self._get_node_text(sibling, content)
                        break
        
        return func_info
    
    def _extract_parameters(self, node: Node, content: str) -> List[Dict[str, str]]:
        """Extract function parameters."""
        params = []
        for child in node.children:
            if child.type in ["identifier", "required_parameter", "optional_parameter", "rest_parameter"]:
                param_text = self._get_node_text(child, content)
                params.append({"text": param_text})
        return params
    
    def _extract_classes(self, parsed: ParsedFile, root: Node, content: str) -> None:
        """Extract class declarations."""
        def traverse(node: Node):
            if node.type == "class_declaration":
                class_info = {
                    "name": None,
                    "text": self._get_node_text(node, content),
                    "start_line": node.start_point[0] + 1,
                    "end_line": node.end_point[0] + 1,
                    "extends": None,
                    "implements": [],
                    "methods": [],
                    "properties": [],
                }
                
                for child in node.children:
                    if child.type == "identifier" or child.type == "type_identifier":
                        if class_info["name"] is None:
                            class_info["name"] = self._get_node_text(child, content)
                    elif child.type == "extends_clause":
                        for ext_child in child.children:
                            if ext_child.type == "identifier":
                                class_info["extends"] = self._get_node_text(ext_child, content)
                    elif child.type == "implements_clause":
                        for impl_child in child.children:
                            if impl_child.type == "type_identifier":
                                class_info["implements"].append(
                                    self._get_node_text(impl_child, content)
                                )
                    elif child.type == "class_body":
                        self._extract_class_members(class_info, child, content)
                
                parsed.classes.append(class_info)
            
            for child in node.children:
                traverse(child)
        
        traverse(root)
    
    def _extract_class_members(self, class_info: Dict, body_node: Node, content: str) -> None:
        """Extract methods and properties from class body."""
        for child in body_node.children:
            if child.type == "method_definition":
                method_info = self._parse_function_node(child, content, class_info["name"])
                class_info["methods"].append(method_info)
            elif child.type in ["public_field_definition", "property_definition"]:
                prop_info = {
                    "name": None,
                    "text": self._get_node_text(child, content),
                    "start_line": child.start_point[0] + 1,
                }
                for prop_child in child.children:
                    if prop_child.type == "property_identifier":
                        prop_info["name"] = self._get_node_text(prop_child, content)
                class_info["properties"].append(prop_info)
    
    def _extract_interfaces(self, parsed: ParsedFile, root: Node, content: str) -> None:
        """Extract interface declarations (TypeScript only)."""
        def traverse(node: Node):
            if node.type == "interface_declaration":
                iface_info = {
                    "name": None,
                    "text": self._get_node_text(node, content),
                    "start_line": node.start_point[0] + 1,
                    "end_line": node.end_point[0] + 1,
                    "extends": [],
                    "properties": [],
                }
                
                for child in node.children:
                    if child.type == "type_identifier":
                        if iface_info["name"] is None:
                            iface_info["name"] = self._get_node_text(child, content)
                    elif child.type == "extends_type_clause":
                        for ext in child.children:
                            if ext.type == "type_identifier":
                                iface_info["extends"].append(self._get_node_text(ext, content))
                    elif child.type == "object_type" or child.type == "interface_body":
                        for prop in child.children:
                            if prop.type == "property_signature":
                                iface_info["properties"].append({
                                    "text": self._get_node_text(prop, content),
                                    "start_line": prop.start_point[0] + 1,
                                })
                
                parsed.interfaces.append(iface_info)
            
            for child in node.children:
                traverse(child)
        
        traverse(root)
    
    def _extract_types(self, parsed: ParsedFile, root: Node, content: str) -> None:
        """Extract type alias declarations."""
        def traverse(node: Node):
            if node.type == "type_alias_declaration":
                type_info = {
                    "name": None,
                    "text": self._get_node_text(node, content),
                    "start_line": node.start_point[0] + 1,
                    "end_line": node.end_point[0] + 1,
                }
                
                for child in node.children:
                    if child.type == "type_identifier":
                        type_info["name"] = self._get_node_text(child, content)
                        break
                
                parsed.types.append(type_info)
            
            for child in node.children:
                traverse(child)
        
        traverse(root)
    
    def _detect_react_components(self, parsed: ParsedFile) -> None:
        """Detect React components (functional and class-based)."""
        # Check for React imports
        has_react = any(
            imp.get("source", "").startswith("react") 
            for imp in parsed.imports
        )
        
        if not has_react and parsed.language not in ["tsx", "jsx"]:
            return
        
        # Functional components: Functions that start with uppercase and return JSX
        for func in parsed.functions:
            name = func.get("name", "")
            if name and name[0].isupper():
                text = func.get("text", "")
                # Simple heuristic: check for JSX patterns
                if "<" in text and ">" in text and ("return" in text or "=>" in text):
                    parsed.components.append({
                        "type": "functional",
                        "name": name,
                        "start_line": func["start_line"],
                        "end_line": func["end_line"],
                        "text": text,
                    })
        
        # Class components
        for cls in parsed.classes:
            if cls.get("extends") in ["Component", "React.Component", "PureComponent", "React.PureComponent"]:
                parsed.components.append({
                    "type": "class",
                    "name": cls["name"],
                    "start_line": cls["start_line"],
                    "end_line": cls["end_line"],
                    "text": cls["text"],
                })
    
    def _fallback_extraction(self, parsed: ParsedFile) -> None:
        """Fallback extraction using regex when tree-sitter is not available."""
        import re
        content = parsed.content
        
        # Simple import extraction
        import_pattern = r'^import\s+.*?[\'"](.+?)[\'"];?\s*$'
        for match in re.finditer(import_pattern, content, re.MULTILINE):
            parsed.imports.append({
                "text": match.group(0),
                "source": match.group(1),
                "start_line": content[:match.start()].count("\n") + 1,
            })
        
        # Simple function extraction
        func_pattern = r'(?:export\s+)?(?:async\s+)?function\s+(\w+)\s*\([^)]*\)'
        for match in re.finditer(func_pattern, content):
            parsed.functions.append({
                "name": match.group(1),
                "text": match.group(0),
                "start_line": content[:match.start()].count("\n") + 1,
                "end_line": content[:match.start()].count("\n") + 1,
            })
        
        # Arrow function pattern
        arrow_pattern = r'(?:export\s+)?(?:const|let|var)\s+(\w+)\s*=\s*(?:async\s+)?\([^)]*\)\s*=>'
        for match in re.finditer(arrow_pattern, content):
            parsed.functions.append({
                "name": match.group(1),
                "text": match.group(0),
                "start_line": content[:match.start()].count("\n") + 1,
                "end_line": content[:match.start()].count("\n") + 1,
            })
        
        # Simple class extraction
        class_pattern = r'(?:export\s+)?class\s+(\w+)(?:\s+extends\s+(\w+))?'
        for match in re.finditer(class_pattern, content):
            parsed.classes.append({
                "name": match.group(1),
                "extends": match.group(2),
                "text": match.group(0),
                "start_line": content[:match.start()].count("\n") + 1,
                "end_line": content[:match.start()].count("\n") + 1,
            })
    
    def scan_directory(self, directory: Optional[str] = None) -> List[ParsedFile]:
        """
        Scan a directory and parse all TypeScript/JavaScript files.
        
        Args:
            directory: Directory to scan (defaults to config codebase path)
            
        Returns:
            List of ParsedFile objects
        """
        config = get_config()
        scan_dir = Path(directory or config.codebase.path or self.base_path)
        
        if not scan_dir.exists():
            logger.error(f"Directory not found: {scan_dir}")
            return []
        
        self.base_path = scan_dir
        parsed_files = []
        exclude_dirs = set(config.codebase.exclude_dirs)
        extensions = set(config.codebase.extensions)
        
        for root, dirs, files in os.walk(scan_dir):
            # Filter out excluded directories
            dirs[:] = [d for d in dirs if d not in exclude_dirs]
            
            for file in files:
                if any(file.endswith(ext) for ext in extensions):
                    file_path = os.path.join(root, file)
                    parsed = self.parse_file(file_path)
                    if parsed:
                        parsed_files.append(parsed)
        
        logger.info(f"Parsed {len(parsed_files)} files from {scan_dir}")
        return parsed_files
