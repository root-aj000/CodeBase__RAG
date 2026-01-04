# Code Context for: "where is python logic "

*Generated: 2026-01-01 13:38:06*

## Summary

Found **15** relevant code sections across **3** files:

- 9 method(s)
- 5 class(s)
- 1 code(s)

## File Structure

```
📄 __main__.py
📁 parser/
  📄 manager.py
  📄 python_parser.py
```

## Relevant Code

### 1. `parser/python_parser.py` (Lines 169-203) | **Symbol**: `PythonParser` (class)
*Relevance: 0.05% | Source: keyword*

```typescript
r" or param.type == "typed_parameter" or param.type == "default_parameter":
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
```

### 2. `parser/python_parser.py` (Lines 66-108) | **Symbol**: `PythonParser` (class)
*Relevance: 0.04% | Source: keyword*

```typescript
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
```

### 3. `parser/python_parser.py` (Lines 56-97) | **Symbol**: `parse_file` (method)
*Relevance: 0.03% | Source: keyword*

```typescript
import os
from pathlib import Path
from typing import List, Optional, Dict, Any
import logging
import tree_sitter_python as ts_python
from tree_sitter import Language, Parser, Node
from ..config import get_config
from .models import ParsedFile


// File: parser/python_parser.py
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
```

### 4. `parser/python_parser.py` (Lines 199-220) | **Symbol**: `PythonParser` (class)
*Relevance: 0.02% | Source: keyword*

```typescript
e.children:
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
```

### 5. `parser/python_parser.py` (Lines 215-220) | **Symbol**: `_extract_class_methods` (method)
*Relevance: 0.02% | Source: keyword*

```typescript
import os
from pathlib import Path
from typing import List, Optional, Dict, Any
import logging
import tree_sitter_python as ts_python
from tree_sitter import Language, Parser, Node
from ..config import get_config
from .models import ParsedFile


// File: parser/python_parser.py
def _extract_class_methods(self, class_info: Dict, block_node: Node, content: str) -> None:
        """Extract methods from class block."""
        for child in block_node.children:
            if child.type == "function_definition":
                method_info = self._parse_function_node(child, content, class_info["name"])
                class_info["methods"].append(method_info)
```

### 6. `parser/python_parser.py` (Lines 186-213) | **Symbol**: `_extract_classes` (method)
*Relevance: 0.02% | Source: keyword*

```typescript
import os
from pathlib import Path
from typing import List, Optional, Dict, Any
import logging
import tree_sitter_python as ts_python
from tree_sitter import Language, Parser, Node
from ..config import get_config
from .models import ParsedFile


// File: parser/python_parser.py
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
```

### 7. `parser/python_parser.py` (Lines 158-184) | **Symbol**: `_parse_function_node` (method)
*Relevance: 0.02% | Source: keyword*

```typescript
import os
from pathlib import Path
from typing import List, Optional, Dict, Any
import logging
import tree_sitter_python as ts_python
from tree_sitter import Language, Parser, Node
from ..config import get_config
from .models import ParsedFile


// File: parser/python_parser.py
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
```

### 8. `parser/python_parser.py` (Lines 136-156) | **Symbol**: `_extract_functions` (method)
*Relevance: 0.02% | Source: keyword*

```typescript
import os
from pathlib import Path
from typing import List, Optional, Dict, Any
import logging
import tree_sitter_python as ts_python
from tree_sitter import Language, Parser, Node
from ..config import get_config
from .models import ParsedFile


// File: parser/python_parser.py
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
```

### 9. `parser/python_parser.py` (Lines 24-72) | **Symbol**: `PythonParser` (class)
*Relevance: 0.02% | Source: keyword*

```typescript
import os
from pathlib import Path
from typing import List, Optional, Dict, Any
import logging
import tree_sitter_python as ts_python
from tree_sitter import Language, Parser, Node
from ..config import get_config
from .models import ParsedFile


// File: parser/python_parser.py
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
```

### 10. `parser/python_parser.py` (Lines 103-134) | **Symbol**: `_extract_imports` (method)
*Relevance: 0.02% | Source: keyword*

```typescript
import os
from pathlib import Path
from typing import List, Optional, Dict, Any
import logging
import tree_sitter_python as ts_python
from tree_sitter import Language, Parser, Node
from ..config import get_config
from .models import ParsedFile


// File: parser/python_parser.py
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
```

### 11. `__main__.py` (Lines 1-10)
*Relevance: 0.02% | Source: semantic*

```typescript
"""
Entry point for running the CLI as a module.
Usage: python -m src.cli <command>
"""

from .cli import main

if __name__ == "__main__":
    main()
```

### 12. `parser/python_parser.py` (Lines 42-54) | **Symbol**: `_init_parser` (method)
*Relevance: 0.02% | Source: keyword*

```typescript
import os
from pathlib import Path
from typing import List, Optional, Dict, Any
import logging
import tree_sitter_python as ts_python
from tree_sitter import Language, Parser, Node
from ..config import get_config
from .models import ParsedFile


// File: parser/python_parser.py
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
```

### 13. `parser/manager.py` (Lines 18-59) | **Symbol**: `ParserManager` (class)
*Relevance: 0.01% | Source: keyword*

```typescript
import os
import logging
from pathlib import Path
from typing import List, Optional, Set
from ..config import get_config
from .models import ParsedFile
from .typescript_parser import TypeScriptParser
from .python_parser import PythonParser


// File: parser/manager.py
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
```

### 14. `parser/python_parser.py` (Lines 99-101) | **Symbol**: `_get_node_text` (method)
*Relevance: 0.01% | Source: keyword*

```typescript
import os
from pathlib import Path
from typing import List, Optional, Dict, Any
import logging
import tree_sitter_python as ts_python
from tree_sitter import Language, Parser, Node
from ..config import get_config
from .models import ParsedFile


// File: parser/python_parser.py
def _get_node_text(self, node: Node, content: str) -> str:
        """Extract text content from a tree-sitter node."""
        return content[node.start_byte:node.end_byte]
```

### 15. `parser/python_parser.py` (Lines 32-40) | **Symbol**: `__init__` (method)
*Relevance: 0.01% | Source: keyword*

```typescript
import os
from pathlib import Path
from typing import List, Optional, Dict, Any
import logging
import tree_sitter_python as ts_python
from tree_sitter import Language, Parser, Node
from ..config import get_config
from .models import ParsedFile


// File: parser/python_parser.py
def __init__(self, base_path: Optional[str] = None):
        """Initialize the parser with optional base path for relative paths."""
        self.base_path = Path(base_path) if base_path else Path.cwd()
        self._parser: Optional[Parser] = None
        self._language: Optional[Language] = None
        self._initialized = False
        
        if TREE_SITTER_AVAILABLE:
            self._init_parser()
```


---

## Instructions for LLM

When working with this code context:

1. **File Locations**: Each code block includes the exact file path and line numbers. Use these for precise modifications.

2. **Dependencies**: Consider the dependency relationships shown. Changes to shared modules may affect multiple files.

3. **Full Code Blocks**: The code shown is complete - you can safely reference line numbers and make targeted edits.

4. **Priority Order**: Results are ordered by relevance. Earlier results are more likely to be directly relevant to your query.

5. **Context Scope**: This is a subset of the codebase. If you need additional context, ask for specific files or symbols.
