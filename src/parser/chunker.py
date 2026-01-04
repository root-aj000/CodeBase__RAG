"""
Intelligent code chunking for embedding generation.
Chunks code at semantic boundaries while preserving context.
"""

from typing import List, Optional, Dict, Any
from dataclasses import dataclass, field
import logging
import re

from ..config import get_config
from .typescript_parser import ParsedFile
from .extractor import CodeSymbol, SymbolType

logger = logging.getLogger(__name__)


@dataclass
class CodeChunk:
    """Represents a chunk of code ready for embedding."""
    chunk_id: str
    content: str  # The actual code content
    file_path: str
    relative_path: str
    start_line: int
    end_line: int
    
    # Metadata for search and retrieval
    chunk_type: str  # "symbol", "file_section", "full_file"
    symbol_name: Optional[str] = None
    symbol_type: Optional[str] = None
    parent_name: Optional[str] = None
    
    # Context (imports, etc.)
    context: str = ""
    
    # Additional metadata
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    @property
    def full_content(self) -> str:
        """Get content with context prepended."""
        if self.context:
            return f"{self.context}\n// File: {self.relative_path}\n{self.content}"
        return f"// File: {self.relative_path}\n{self.content}"
    
    @property
    def token_estimate(self) -> int:
        """Rough token count estimate (4 chars per token)."""
        return len(self.full_content) // 4
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for storage."""
        return {
            "chunk_id": self.chunk_id,
            "content": self.content,
            "file_path": self.file_path,
            "relative_path": self.relative_path,
            "start_line": self.start_line,
            "end_line": self.end_line,
            "chunk_type": self.chunk_type,
            "symbol_name": self.symbol_name,
            "symbol_type": self.symbol_type,
            "parent_name": self.parent_name,
            "context": self.context,
            "metadata": self.metadata,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CodeChunk":
        """Create from dictionary."""
        return cls(**data)


class CodeChunker:
    """
    Intelligent code chunker that creates semantically meaningful chunks.
    
    Strategies:
    1. Symbol-based: Each function/class/interface becomes a chunk
    2. Size-based: Split large symbols into overlapping chunks
    3. File-based: Small files become single chunks
    """
    
    def __init__(self, config=None):
        """Initialize the chunker with configuration."""
        self.config = config or get_config()
        self.max_tokens = self.config.chunking.max_chunk_tokens
        self.overlap_tokens = self.config.chunking.overlap_tokens
        self.min_tokens = self.config.chunking.min_chunk_tokens
    
    def chunk_symbol(self, symbol: CodeSymbol) -> List[CodeChunk]:
        """
        Create chunks from a code symbol.
        
        Args:
            symbol: CodeSymbol to chunk
            
        Returns:
            List of CodeChunk objects (usually 1, but may be more for large symbols)
        """
        chunks = []
        code = symbol.code
        token_estimate = len(code) // 4
        
        if token_estimate <= self.max_tokens:
            # Single chunk for the entire symbol
            chunk = CodeChunk(
                chunk_id=self._generate_chunk_id(symbol.relative_path, symbol.start_line),
                content=code,
                file_path=symbol.file_path,
                relative_path=symbol.relative_path,
                start_line=symbol.start_line,
                end_line=symbol.end_line,
                chunk_type="symbol",
                symbol_name=symbol.name,
                symbol_type=symbol.symbol_type.value,
                parent_name=symbol.parent_name,
                context=symbol.context,
                metadata={
                    "is_async": symbol.is_async,
                    "is_exported": symbol.is_exported,
                    "extends": symbol.extends,
                    "implements": symbol.implements,
                    "signature": symbol.signature,
                    "docstring": symbol.docstring,
                },
            )
            chunks.append(chunk)
        else:
            # Split large symbol into overlapping chunks
            chunks.extend(self._split_large_code(
                code=code,
                file_path=symbol.file_path,
                relative_path=symbol.relative_path,
                start_line=symbol.start_line,
                context=symbol.context,
                symbol_name=symbol.name,
                symbol_type=symbol.symbol_type.value,
            ))
        
        return chunks
    
    def chunk_file(self, parsed: ParsedFile, symbols: List[CodeSymbol] = None) -> List[CodeChunk]:
        """
        Create chunks from a parsed file.
        
        If symbols are provided, chunks each symbol.
        For very small files, creates a single chunk.
        
        Args:
            parsed: ParsedFile object
            symbols: Optional list of symbols extracted from the file
            
        Returns:
            List of CodeChunk objects
        """
        chunks = []
        
        # For very small files, create a single chunk
        file_tokens = len(parsed.content) // 4
        if file_tokens <= self.max_tokens:
            chunk = CodeChunk(
                chunk_id=self._generate_chunk_id(parsed.relative_path, 1),
                content=parsed.content,
                file_path=parsed.file_path,
                relative_path=parsed.relative_path,
                start_line=1,
                end_line=parsed.content.count("\n") + 1,
                chunk_type="full_file",
                metadata={
                    "language": parsed.language,
                    "imports_count": len(parsed.imports),
                    "functions_count": len(parsed.functions),
                    "classes_count": len(parsed.classes),
                },
            )
            chunks.append(chunk)
            return chunks
        
        # If we have symbols, chunk each symbol
        if symbols:
            for symbol in symbols:
                if symbol.file_path == parsed.file_path:
                    symbol_chunks = self.chunk_symbol(symbol)
                    chunks.extend(symbol_chunks)
        
        # If no symbols or very few chunks, fall back to sliding window
        if not chunks or len(chunks) < 2:
            chunks = self._sliding_window_chunks(parsed)
        
        return chunks
    
    def _split_large_code(
        self,
        code: str,
        file_path: str,
        relative_path: str,
        start_line: int,
        context: str = "",
        symbol_name: str = None,
        symbol_type: str = None,
    ) -> List[CodeChunk]:
        """Split large code blocks into overlapping chunks."""
        chunks = []
        lines = code.split("\n")
        
        # Calculate chars per chunk based on token estimates
        chars_per_chunk = self.max_tokens * 4
        overlap_chars = self.overlap_tokens * 4
        
        current_pos = 0
        chunk_index = 0
        
        while current_pos < len(code):
            # Find end position for this chunk
            end_pos = current_pos + chars_per_chunk
            
            # Try to end at a line boundary
            if end_pos < len(code):
                # Find the nearest newline
                newline_pos = code.rfind("\n", current_pos, end_pos)
                if newline_pos > current_pos:
                    end_pos = newline_pos + 1
            else:
                end_pos = len(code)
            
            chunk_content = code[current_pos:end_pos]
            
            # Calculate line numbers
            lines_before = code[:current_pos].count("\n")
            lines_in_chunk = chunk_content.count("\n")
            
            chunk = CodeChunk(
                chunk_id=self._generate_chunk_id(relative_path, start_line + lines_before, chunk_index),
                content=chunk_content,
                file_path=file_path,
                relative_path=relative_path,
                start_line=start_line + lines_before,
                end_line=start_line + lines_before + lines_in_chunk,
                chunk_type="symbol_part",
                symbol_name=symbol_name,
                symbol_type=symbol_type,
                context=context if chunk_index == 0 else "",  # Only first chunk gets context
                metadata={"part_index": chunk_index},
            )
            chunks.append(chunk)
            
            # Move position, accounting for overlap
            stride = max(1, end_pos - current_pos - overlap_chars)
            current_pos += stride
            chunk_index += 1
            
            # If we reached the end, stop
            if end_pos >= len(code):
                break
        
        return chunks
    
    def _sliding_window_chunks(self, parsed: ParsedFile) -> List[CodeChunk]:
        """Create overlapping chunks using a sliding window approach."""
        chunks = []
        content = parsed.content
        lines = content.split("\n")
        
        # Calculate lines per chunk
        chars_per_chunk = self.max_tokens * 4
        overlap_chars = self.overlap_tokens * 4
        
        # Build imports context
        imports_context = "\n".join(
            imp.get("text", "") for imp in parsed.imports
        )
        
        current_pos = 0
        chunk_index = 0
        
        while current_pos < len(content):
            end_pos = min(current_pos + chars_per_chunk, len(content))
            
            # Try to end at a line boundary
            if end_pos < len(content):
                newline_pos = content.rfind("\n", current_pos, end_pos)
                if newline_pos > current_pos:
                    end_pos = newline_pos + 1
            
            chunk_content = content[current_pos:end_pos]
            
            # Skip very small chunks
            if len(chunk_content) // 4 < self.min_tokens:
                # If we are at the end, just stop
                if end_pos >= len(content):
                    break
                current_pos = end_pos
                continue
            
            lines_before = content[:current_pos].count("\n")
            lines_in_chunk = chunk_content.count("\n")
            
            chunk = CodeChunk(
                chunk_id=self._generate_chunk_id(parsed.relative_path, lines_before + 1, chunk_index),
                content=chunk_content,
                file_path=parsed.file_path,
                relative_path=parsed.relative_path,
                start_line=lines_before + 1,
                end_line=lines_before + lines_in_chunk + 1,
                chunk_type="file_section",
                context=imports_context if chunk_index == 0 else "",
                metadata={"language": parsed.language, "part_index": chunk_index},
            )
            chunks.append(chunk)
            
            # Move position with minimum stride
            stride = max(1, end_pos - current_pos - overlap_chars)
            current_pos += stride
            chunk_index += 1
            
            # If we reached the end, stop
            if end_pos >= len(content):
                break
        
        return chunks
    
    def _generate_chunk_id(self, relative_path: str, start_line: int, part_index: int = 0) -> str:
        """Generate a unique chunk ID."""
        # Clean the path for use in ID
        clean_path = relative_path.replace("/", "_").replace("\\", "_").replace(".", "_")
        if part_index > 0:
            return f"{clean_path}_{start_line}_{part_index}"
        return f"{clean_path}_{start_line}"
    
    def chunk_all(
        self, 
        parsed_files: List[ParsedFile], 
        symbols: List[CodeSymbol] = None
    ) -> List[CodeChunk]:
        """
        Create chunks from multiple parsed files.
        
        Optimized for large codebases with fast symbol indexing.
        
        Args:
            parsed_files: List of ParsedFile objects
            symbols: Optional list of all symbols
            
        Returns:
            List of all CodeChunk objects
        """
        all_chunks = []
        
        # Build symbol index once (O(n) instead of O(n²))
        symbols_by_file = {}
        if symbols:
            for symbol in symbols:
                file_key = symbol.file_path
                if file_key not in symbols_by_file:
                    symbols_by_file[file_key] = []
                symbols_by_file[file_key].append(symbol)
        
        # Process all files
        for parsed in parsed_files:
            file_symbols = symbols_by_file.get(parsed.file_path, [])
            chunks = self.chunk_file(parsed, file_symbols)
            all_chunks.extend(chunks)
        
        logger.info(f"Created {len(all_chunks)} chunks from {len(parsed_files)} files")
        
        return all_chunks
    
    def chunk_all_with_progress(
        self, 
        parsed_files: List[ParsedFile], 
        symbols: List[CodeSymbol] = None
    ):
        """
        Create chunks with progress updates.
        
        Yields (current_index, total_files, chunks_so_far) for progress tracking.
        Final yield contains all chunks.
        
        Args:
            parsed_files: List of ParsedFile objects
            symbols: Optional list of all symbols
            
        Yields:
            Tuple of (current_index, total_files, all_chunks)
        """
        all_chunks = []
        total = len(parsed_files)
        
        # Build symbol index once
        symbols_by_file = {}
        if symbols:
            for symbol in symbols:
                file_key = symbol.file_path
                if file_key not in symbols_by_file:
                    symbols_by_file[file_key] = []
                symbols_by_file[file_key].append(symbol)
        
        # Process all files with progress
        for i, parsed in enumerate(parsed_files):
            file_symbols = symbols_by_file.get(parsed.file_path, [])
            chunks = self.chunk_file(parsed, file_symbols)
            all_chunks.extend(chunks)
            
            # Yield progress every 10 files (more frequent updates)
            if i % 10 == 0 or i == total - 1:
                yield (i + 1, total, all_chunks)
        
        logger.info(f"Created {len(all_chunks)} chunks from {len(parsed_files)} files")

