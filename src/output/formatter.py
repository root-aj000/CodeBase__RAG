"""
Output formatter for LLM-ready context generation.
Formats search results into markdown or JSON optimized for LLM consumption.
"""

import json
import logging
from typing import List, Dict, Any, Optional
from pathlib import Path
from datetime import datetime

from ..config import get_config
from ..query.search_engine import SearchResult
from ..storage.graph_store import GraphStore

logger = logging.getLogger(__name__)


class OutputFormatter:
    """
    Formats search results for LLM consumption.
    
    Formats:
    - Markdown: Human-readable with code blocks
    - JSON: Structured data for programmatic use
    
    Features:
    - Context window optimization
    - Priority-based content ordering
    - Full code block extraction
    - Dependency information
    """
    
    def __init__(self, graph_store: GraphStore = None, config=None):
        """Initialize the formatter."""
        self.config = config or get_config()
        self.graph_store = graph_store or GraphStore(config=self.config)
        self.max_tokens = self.config.output.max_context_tokens
        self.include_structure = self.config.output.include_structure
        self.include_deps = self.config.output.include_deps_graph
    
    def format_markdown(
        self,
        query: str,
        results: List[SearchResult],
        include_summary: bool = True,
        include_deps: bool = None,
    ) -> str:
        """
        Format results as markdown for LLM.
        
        Args:
            query: Original search query
            results: List of SearchResult objects
            include_summary: Whether to include a summary section
            include_deps: Whether to include dependency information
            
        Returns:
            Formatted markdown string
        """
        include_deps = include_deps if include_deps is not None else self.include_deps
        
        sections = []
        
        # Header
        sections.append(f"# Code Context for: \"{query}\"\n")
        sections.append(f"*Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*\n")
        
        # Summary section
        if include_summary:
            sections.append(self._format_summary(results))
        
        # File structure overview
        if self.include_structure:
            sections.append(self._format_file_structure(results))
        
        # Main content - code blocks
        sections.append("## Relevant Code\n")
        
        # Track token usage
        current_tokens = sum(len(s) // 4 for s in sections)
        
        for i, result in enumerate(results):
            code_section = self._format_code_result(result, i + 1)
            code_tokens = len(code_section) // 4
            
            # Check if we have room
            if current_tokens + code_tokens > self.max_tokens:
                sections.append(f"\n*... {len(results) - i} more results truncated due to context limit ...*\n")
                break
            
            sections.append(code_section)
            current_tokens += code_tokens
        
        # Dependency graph section
        if include_deps:
            deps_section = self._format_dependencies(results)
            if deps_section:
                deps_tokens = len(deps_section) // 4
                if current_tokens + deps_tokens <= self.max_tokens:
                    sections.append(deps_section)
        
        # Footer with instructions
        sections.append(self._format_instructions(query))
        
        return "\n".join(sections)
    
    def format_json(
        self,
        query: str,
        results: List[SearchResult],
    ) -> Dict[str, Any]:
        """
        Format results as structured JSON.
        
        Args:
            query: Original search query
            results: List of SearchResult objects
            
        Returns:
            Structured dictionary
        """
        # Group results by file
        files = {}
        for result in results:
            file_key = result.relative_path
            if file_key not in files:
                files[file_key] = {
                    "file_path": result.file_path,
                    "relative_path": result.relative_path,
                    "symbols": [],
                }
            
            files[file_key]["symbols"].append({
                "name": result.symbol_name,
                "type": result.symbol_type,
                "start_line": result.start_line,
                "end_line": result.end_line,
                "code": self._extract_pure_code(result.content),
                "score": result.score,
                "source": result.source,
            })
        
        # Get dependencies
        dependencies = {}
        if self.include_deps:
            for file_path in files.keys():
                deps = self.graph_store.get_dependencies(file_path, depth=1)
                if deps:
                    dependencies[file_path] = [d["target"] for d in deps]
        
        return {
            "query": query,
            "generated_at": datetime.now().isoformat(),
            "total_results": len(results),
            "total_files": len(files),
            "files": list(files.values()),
            "dependencies": dependencies,
            "token_estimate": sum(
                len(r.content) // 4 for r in results
            ),
        }
    
    def _format_summary(self, results: List[SearchResult]) -> str:
        """Format a summary section."""
        lines = ["## Summary\n"]
        
        # Count by type
        type_counts = {}
        file_count = len(set(r.relative_path for r in results))
        
        for r in results:
            t = r.symbol_type or "code"
            type_counts[t] = type_counts.get(t, 0) + 1
        
        lines.append(f"Found **{len(results)}** relevant code sections across **{file_count}** files:\n")
        
        for t, count in sorted(type_counts.items(), key=lambda x: x[1], reverse=True):
            lines.append(f"- {count} {t}(s)")
        
        lines.append("")
        return "\n".join(lines)
    
    def _format_file_structure(self, results: List[SearchResult]) -> str:
        """Format file structure overview."""
        lines = ["## File Structure\n"]
        lines.append("```")
        
        # Get unique files and organize by directory
        files = sorted(set(r.relative_path for r in results))
        
        # Simple tree representation
        prev_parts = []
        for file_path in files:
            parts = file_path.split("/")
            
            # Find common prefix
            common = 0
            for i, (a, b) in enumerate(zip(prev_parts, parts)):
                if a == b:
                    common = i + 1
                else:
                    break
            
            # Print new parts
            for i, part in enumerate(parts[common:], common):
                indent = "  " * i
                if i == len(parts) - 1:
                    lines.append(f"{indent}📄 {part}")
                else:
                    lines.append(f"{indent}📁 {part}/")
            
            prev_parts = parts
        
        lines.append("```\n")
        return "\n".join(lines)
    
    def _format_code_result(self, result: SearchResult, index: int) -> str:
        """Format a single code result."""
        lines = []
        
        # Header
        symbol_info = ""
        if result.symbol_name:
            symbol_info = f" | **Symbol**: `{result.symbol_name}`"
            if result.symbol_type:
                symbol_info += f" ({result.symbol_type})"
        
        lines.append(f"### {index}. `{result.relative_path}` (Lines {result.start_line}-{result.end_line}){symbol_info}")
        lines.append(f"*Relevance: {result.score:.2%} | Source: {result.source}*\n")
        
        # Code block
        language = self._detect_language(result.relative_path)
        code = self._extract_pure_code(result.content)
        
        lines.append(f"```{language}")
        lines.append(code)
        lines.append("```\n")
        
        return "\n".join(lines)
    
    def _format_dependencies(self, results: List[SearchResult]) -> str:
        """Format dependency information."""
        if not self.graph_store._initialized:
            self.graph_store.initialize()
        
        lines = ["## Dependencies\n"]
        
        # Get unique files
        files = sorted(set(r.relative_path for r in results))
        
        has_deps = False
        for file_path in files:
            deps = self.graph_store.get_dependencies(file_path, depth=1)
            dependents = self.graph_store.get_dependents(file_path, depth=1)
            
            if deps or dependents:
                has_deps = True
                lines.append(f"### `{file_path}`")
                
                if deps:
                    lines.append("**Imports from:**")
                    for dep in deps[:5]:  # Limit to 5
                        lines.append(f"- `{dep['target']}`")
                
                if dependents:
                    lines.append("**Imported by:**")
                    for dep in dependents[:5]:
                        lines.append(f"- `{dep['source']}`")
                
                lines.append("")
        
        if not has_deps:
            return ""
        
        return "\n".join(lines)
    
    def _format_instructions(self, query: str) -> str:
        """Format instructions for the LLM."""
        return """
---

## Instructions for LLM

When working with this code context:

1. **File Locations**: Each code block includes the exact file path and line numbers. Use these for precise modifications.

2. **Dependencies**: Consider the dependency relationships shown. Changes to shared modules may affect multiple files.

3. **Full Code Blocks**: The code shown is complete - you can safely reference line numbers and make targeted edits.

4. **Priority Order**: Results are ordered by relevance. Earlier results are more likely to be directly relevant to your query.

5. **Context Scope**: This is a subset of the codebase. If you need additional context, ask for specific files or symbols.
"""
    
    def _extract_pure_code(self, content: str) -> str:
        """Extract code without the file header comment."""
        lines = content.split("\n")
        
        # Skip leading comments about file path
        start_idx = 0
        for i, line in enumerate(lines):
            if line.strip().startswith("// File:") or line.strip().startswith("// Import"):
                start_idx = i + 1
            elif line.strip():
                break
        
        return "\n".join(lines[start_idx:]).strip()
    
    def _detect_language(self, file_path: str) -> str:
        """Detect language from file extension."""
        ext = Path(file_path).suffix.lower()
        mapping = {
            ".ts": "typescript",
            ".tsx": "tsx",
            ".js": "javascript",
            ".jsx": "jsx",
            ".json": "json",
            ".css": "css",
            ".scss": "scss",
            ".html": "html",
        }
        return mapping.get(ext, "typescript")
    
    def estimate_tokens(self, results: List[SearchResult]) -> int:
        """Estimate token count for results."""
        total = 0
        for result in results:
            total += len(result.content) // 4
        return total
