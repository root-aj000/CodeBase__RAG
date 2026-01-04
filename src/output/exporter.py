"""
File exporter for saving formatted output.
"""

import json
import logging
from pathlib import Path
from typing import List, Optional, Dict, Any

from ..config import get_config
from ..query.search_engine import SearchResult
from .formatter import OutputFormatter

logger = logging.getLogger(__name__)


class Exporter:
    """
    Exports formatted results to files.
    
    Supports:
    - Markdown files
    - JSON files
    - Automatic naming based on query
    """
    
    def __init__(self, formatter: OutputFormatter = None, config=None):
        """Initialize the exporter."""
        self.config = config or get_config()
        self.formatter = formatter or OutputFormatter(config=self.config)
    
    def export_markdown(
        self,
        query: str,
        results: List[SearchResult],
        output_path: Optional[str] = None,
        include_deps: bool = True,
    ) -> str:
        """
        Export results as markdown file.
        
        Args:
            query: Original search query
            results: List of SearchResult objects
            output_path: Output file path (auto-generated if not provided)
            include_deps: Whether to include dependency information
            
        Returns:
            Path to the created file
        """
        # Generate output path if not provided
        if not output_path:
            output_path = self._generate_path(query, "md")
        
        # Format content
        content = self.formatter.format_markdown(
            query=query,
            results=results,
            include_deps=include_deps,
        )
        
        # Write file
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)
        
        logger.info(f"Exported markdown to {path}")
        return str(path)
    
    def export_json(
        self,
        query: str,
        results: List[SearchResult],
        output_path: Optional[str] = None,
    ) -> str:
        """
        Export results as JSON file.
        
        Args:
            query: Original search query
            results: List of SearchResult objects
            output_path: Output file path (auto-generated if not provided)
            
        Returns:
            Path to the created file
        """
        # Generate output path if not provided
        if not output_path:
            output_path = self._generate_path(query, "json")
        
        # Format content
        data = self.formatter.format_json(
            query=query,
            results=results,
        )
        
        # Write file
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Exported JSON to {path}")
        return str(path)
    
    def export(
        self,
        query: str,
        results: List[SearchResult],
        output_path: Optional[str] = None,
        format: str = None,
    ) -> str:
        """
        Export results in the specified format.
        
        Args:
            query: Original search query
            results: List of SearchResult objects
            output_path: Output file path
            format: Output format (markdown, json, or auto-detect from path)
            
        Returns:
            Path to the created file
        """
        # Auto-detect format from path or config
        if format is None:
            if output_path:
                if output_path.endswith(".json"):
                    format = "json"
                else:
                    format = "markdown"
            else:
                format = self.config.output.default_format
        
        if format == "json":
            return self.export_json(query, results, output_path)
        else:
            return self.export_markdown(query, results, output_path)
    
    def _generate_path(self, query: str, extension: str) -> str:
        """Generate output file path from query."""
        import re
        from datetime import datetime
        
        # Clean query for filename
        clean = re.sub(r'[^\w\s-]', '', query.lower())
        clean = re.sub(r'\s+', '_', clean)
        clean = clean[:50]  # Limit length
        
        # Add timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        filename = f"context_{clean}_{timestamp}.{extension}"
        
        # Store in output directory
        output_dir = Path(self.config.storage.persist_directory) / "output"
        output_dir.mkdir(parents=True, exist_ok=True)
        
        return str(output_dir / filename)
    
    def export_for_clipboard(
        self,
        query: str,
        results: List[SearchResult],
        max_tokens: int = None,
    ) -> str:
        """
        Format results for clipboard copying.
        
        Optimizes for direct pasting into LLM chat.
        
        Args:
            query: Original search query
            results: List of SearchResult objects
            max_tokens: Maximum token limit
            
        Returns:
            Formatted string ready for clipboard
        """
        # Use a smaller context window for clipboard
        original_max = self.formatter.max_tokens
        if max_tokens:
            self.formatter.max_tokens = max_tokens
        
        content = self.formatter.format_markdown(
            query=query,
            results=results,
            include_summary=False,  # More compact
        )
        
        # Restore original
        self.formatter.max_tokens = original_max
        
        return content
