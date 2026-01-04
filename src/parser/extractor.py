"""
Symbol extractor for TypeScript/JavaScript code.
Extracts functions, classes, interfaces, and other code symbols with rich metadata.
"""

from enum import Enum
from typing import List, Optional, Dict, Any
from dataclasses import dataclass, field
import logging

from .models import ParsedFile

logger = logging.getLogger(__name__)


class SymbolType(Enum):
    """Types of code symbols."""
    FUNCTION = "function"
    CLASS = "class"
    METHOD = "method"
    INTERFACE = "interface"
    TYPE = "type"
    COMPONENT = "component"
    VARIABLE = "variable"
    EXPORT = "export"


@dataclass
class CodeSymbol:
    """Represents an extracted code symbol with metadata."""
    name: str
    symbol_type: SymbolType
    file_path: str
    relative_path: str
    start_line: int
    end_line: int
    code: str
    
    # Optional metadata
    parent_name: Optional[str] = None  # For methods, the class name
    parameters: List[Dict[str, str]] = field(default_factory=list)
    return_type: Optional[str] = None
    extends: Optional[str] = None
    implements: List[str] = field(default_factory=list)
    is_async: bool = False
    is_exported: bool = False
    is_default_export: bool = False
    docstring: Optional[str] = None
    
    # Context for embedding
    context: str = ""  # Includes imports and surrounding context
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for storage."""
        return {
            "name": self.name,
            "symbol_type": self.symbol_type.value,
            "file_path": self.file_path,
            "relative_path": self.relative_path,
            "start_line": self.start_line,
            "end_line": self.end_line,
            "code": self.code,
            "parent_name": self.parent_name,
            "parameters": self.parameters,
            "return_type": self.return_type,
            "extends": self.extends,
            "implements": self.implements,
            "is_async": self.is_async,
            "is_exported": self.is_exported,
            "is_default_export": self.is_default_export,
            "docstring": self.docstring,
            "context": self.context,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CodeSymbol":
        """Create from dictionary."""
        data["symbol_type"] = SymbolType(data["symbol_type"])
        return cls(**data)
    
    @property
    def full_name(self) -> str:
        """Get fully qualified name."""
        if self.parent_name:
            return f"{self.parent_name}.{self.name}"
        return self.name
    
    @property
    def signature(self) -> str:
        """Get function/method signature."""
        if self.symbol_type in [SymbolType.FUNCTION, SymbolType.METHOD]:
            params = ", ".join(p.get("text", "") for p in self.parameters)
            async_prefix = "async " if self.is_async else ""
            return_suffix = f": {self.return_type}" if self.return_type else ""
            return f"{async_prefix}{self.name}({params}){return_suffix}"
        return self.name


class SymbolExtractor:
    """
    Extracts code symbols from parsed files with rich metadata.
    """
    
    def __init__(self):
        """Initialize the symbol extractor."""
        self.symbols: List[CodeSymbol] = []
    
    def extract_from_parsed_file(self, parsed: ParsedFile) -> List[CodeSymbol]:
        """
        Extract all symbols from a parsed file.
        
        Args:
            parsed: ParsedFile object from TypeScriptParser
            
        Returns:
            List of CodeSymbol objects
        """
        symbols = []
        
        # Build imports context for all symbols
        imports_context = self._build_imports_context(parsed)
        
        # Extract functions
        for func in parsed.functions:
            symbol = self._extract_function_symbol(func, parsed, imports_context)
            if symbol:
                symbols.append(symbol)
        
        # Extract classes (the class itself, not individual methods)
        for cls in parsed.classes:
            symbol = self._extract_class_symbol(cls, parsed, imports_context)
            if symbol:
                symbols.append(symbol)
            
            # Also extract methods as separate symbols
            for method in cls.get("methods", []):
                method_symbol = self._extract_method_symbol(method, cls, parsed, imports_context)
                if method_symbol:
                    symbols.append(method_symbol)
        
        # Extract interfaces
        for iface in parsed.interfaces:
            symbol = self._extract_interface_symbol(iface, parsed, imports_context)
            if symbol:
                symbols.append(symbol)
        
        # Extract type aliases
        for type_def in parsed.types:
            symbol = self._extract_type_symbol(type_def, parsed, imports_context)
            if symbol:
                symbols.append(symbol)
        
        # Extract React components (if not already captured as functions)
        for comp in parsed.components:
            # Check if already extracted as function
            existing_names = {s.name for s in symbols}
            if comp.get("name") not in existing_names:
                symbol = self._extract_component_symbol(comp, parsed, imports_context)
                if symbol:
                    symbols.append(symbol)
        
        return symbols
    
    def _build_imports_context(self, parsed: ParsedFile) -> str:
        """Build imports context string."""
        import_lines = []
        for imp in parsed.imports:
            import_lines.append(imp.get("text", ""))
        
        if import_lines:
            return "\n".join(import_lines) + "\n\n"
        return ""
    
    def _extract_function_symbol(
        self, 
        func: Dict[str, Any], 
        parsed: ParsedFile,
        imports_context: str
    ) -> Optional[CodeSymbol]:
        """Extract a function as a symbol."""
        name = func.get("name")
        if not name:
            return None
        
        # Skip if this is a class method (will be handled separately)
        if func.get("parent_class"):
            return None
        
        code = func.get("text", "")
        
        # Try to get full function body if we only have the signature
        if code and not code.rstrip().endswith("}"):
            code = self._extract_full_code_block(
                parsed.content,
                func.get("start_line", 1) - 1,
                func.get("end_line", func.get("start_line", 1)) - 1
            )
        
        symbol = CodeSymbol(
            name=name,
            symbol_type=SymbolType.FUNCTION,
            file_path=parsed.file_path,
            relative_path=parsed.relative_path,
            start_line=func.get("start_line", 1),
            end_line=func.get("end_line", func.get("start_line", 1)),
            code=code,
            parameters=func.get("parameters", []),
            return_type=func.get("return_type"),
            is_async=func.get("is_async", False),
            is_exported=func.get("is_exported", False),
            context=imports_context,
        )
        
        # Try to extract docstring/comments
        symbol.docstring = self._extract_docstring(parsed.content, symbol.start_line)
        
        return symbol
    
    def _extract_class_symbol(
        self,
        cls: Dict[str, Any],
        parsed: ParsedFile,
        imports_context: str
    ) -> Optional[CodeSymbol]:
        """Extract a class as a symbol."""
        name = cls.get("name")
        if not name:
            return None
        
        code = cls.get("text", "")
        
        # Get full class body
        if code:
            code = self._extract_full_code_block(
                parsed.content,
                cls.get("start_line", 1) - 1,
                cls.get("end_line", cls.get("start_line", 1)) - 1
            )
        
        symbol = CodeSymbol(
            name=name,
            symbol_type=SymbolType.CLASS,
            file_path=parsed.file_path,
            relative_path=parsed.relative_path,
            start_line=cls.get("start_line", 1),
            end_line=cls.get("end_line", cls.get("start_line", 1)),
            code=code,
            extends=cls.get("extends"),
            implements=cls.get("implements", []),
            context=imports_context,
        )
        
        symbol.docstring = self._extract_docstring(parsed.content, symbol.start_line)
        
        return symbol
    
    def _extract_method_symbol(
        self,
        method: Dict[str, Any],
        parent_class: Dict[str, Any],
        parsed: ParsedFile,
        imports_context: str
    ) -> Optional[CodeSymbol]:
        """Extract a class method as a symbol."""
        name = method.get("name")
        class_name = parent_class.get("name")
        
        if not name or not class_name:
            return None
        
        code = method.get("text", "")
        
        symbol = CodeSymbol(
            name=name,
            symbol_type=SymbolType.METHOD,
            file_path=parsed.file_path,
            relative_path=parsed.relative_path,
            start_line=method.get("start_line", 1),
            end_line=method.get("end_line", method.get("start_line", 1)),
            code=code,
            parent_name=class_name,
            parameters=method.get("parameters", []),
            return_type=method.get("return_type"),
            is_async=method.get("is_async", False),
            context=imports_context,
        )
        
        return symbol
    
    def _extract_interface_symbol(
        self,
        iface: Dict[str, Any],
        parsed: ParsedFile,
        imports_context: str
    ) -> Optional[CodeSymbol]:
        """Extract an interface as a symbol."""
        name = iface.get("name")
        if not name:
            return None
        
        code = iface.get("text", "")
        
        symbol = CodeSymbol(
            name=name,
            symbol_type=SymbolType.INTERFACE,
            file_path=parsed.file_path,
            relative_path=parsed.relative_path,
            start_line=iface.get("start_line", 1),
            end_line=iface.get("end_line", iface.get("start_line", 1)),
            code=code,
            extends=iface.get("extends")[0] if iface.get("extends") else None,
            context=imports_context,
        )
        
        return symbol
    
    def _extract_type_symbol(
        self,
        type_def: Dict[str, Any],
        parsed: ParsedFile,
        imports_context: str
    ) -> Optional[CodeSymbol]:
        """Extract a type alias as a symbol."""
        name = type_def.get("name")
        if not name:
            return None
        
        code = type_def.get("text", "")
        
        symbol = CodeSymbol(
            name=name,
            symbol_type=SymbolType.TYPE,
            file_path=parsed.file_path,
            relative_path=parsed.relative_path,
            start_line=type_def.get("start_line", 1),
            end_line=type_def.get("end_line", type_def.get("start_line", 1)),
            code=code,
            context=imports_context,
        )
        
        return symbol
    
    def _extract_component_symbol(
        self,
        comp: Dict[str, Any],
        parsed: ParsedFile,
        imports_context: str
    ) -> Optional[CodeSymbol]:
        """Extract a React component as a symbol."""
        name = comp.get("name")
        if not name:
            return None
        
        code = comp.get("text", "")
        
        symbol = CodeSymbol(
            name=name,
            symbol_type=SymbolType.COMPONENT,
            file_path=parsed.file_path,
            relative_path=parsed.relative_path,
            start_line=comp.get("start_line", 1),
            end_line=comp.get("end_line", comp.get("start_line", 1)),
            code=code,
            context=imports_context,
        )
        
        return symbol
    
    def _extract_full_code_block(
        self, 
        content: str, 
        start_line: int, 
        end_line: int
    ) -> str:
        """Extract full code block from content."""
        lines = content.split("\n")
        
        if start_line < 0:
            start_line = 0
        if end_line >= len(lines):
            end_line = len(lines) - 1
        
        # Try to find the actual end of the block by counting braces
        brace_count = 0
        in_string = False
        string_char = None
        actual_end = end_line
        
        for i in range(start_line, len(lines)):
            line = lines[i]
            j = 0
            while j < len(line):
                char = line[j]
                
                # Handle strings
                if char in ['"', "'", "`"] and (j == 0 or line[j-1] != "\\"):
                    if not in_string:
                        in_string = True
                        string_char = char
                    elif char == string_char:
                        in_string = False
                        string_char = None
                
                if not in_string:
                    if char == "{":
                        brace_count += 1
                    elif char == "}":
                        brace_count -= 1
                        if brace_count == 0:
                            actual_end = i
                            break
                
                j += 1
            
            if brace_count == 0 and actual_end >= start_line:
                break
        
        return "\n".join(lines[start_line:actual_end + 1])
    
    def _extract_docstring(self, content: str, start_line: int) -> Optional[str]:
        """Extract JSDoc or comment above a symbol."""
        lines = content.split("\n")
        
        if start_line <= 0:
            return None
        
        # Look for comments in the lines above
        comment_lines = []
        in_block_comment = False
        
        for i in range(start_line - 2, max(-1, start_line - 20), -1):
            line = lines[i].strip()
            
            # Block comment end (going backwards)
            if line.endswith("*/"):
                in_block_comment = True
                comment_lines.insert(0, line)
            elif in_block_comment:
                comment_lines.insert(0, line)
                if line.startswith("/*") or line.startswith("/**"):
                    break
            elif line.startswith("//"):
                comment_lines.insert(0, line)
            elif line == "":
                if comment_lines:
                    break
            else:
                break
        
        if comment_lines:
            return "\n".join(comment_lines)
        return None
    
    def extract_all(self, parsed_files: List[ParsedFile]) -> List[CodeSymbol]:
        """
        Extract symbols from multiple parsed files.
        
        Args:
            parsed_files: List of ParsedFile objects
            
        Returns:
            List of all CodeSymbol objects
        """
        all_symbols = []
        
        for parsed in parsed_files:
            symbols = self.extract_from_parsed_file(parsed)
            all_symbols.extend(symbols)
        
        self.symbols = all_symbols
        logger.info(f"Extracted {len(all_symbols)} symbols from {len(parsed_files)} files")
        
        return all_symbols
