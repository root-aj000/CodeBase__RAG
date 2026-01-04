# Code Context for: "change language"

*Generated: 2026-01-01 13:25:12*

## Summary

Found **15** relevant code sections across **10** files:

- 8 code(s)
- 5 class(s)
- 1 method(s)
- 1 function(s)

## File Structure

```
📄 __init__.py
📄 __main__.py
📄 config.py
📁 embeddings/
  📄 __init__.py
📁 graph/
  📄 __init__.py
📁 output/
  📄 __init__.py
📁 parser/
  📄 __init__.py
  📄 extractor.py
📁 query/
  📄 __init__.py
📁 storage/
  📄 __init__.py
```

## Relevant Code

### 1. `graph/__init__.py` (Lines 1-8)
*Relevance: 53.24% | Source: semantic*

```typescript
"""Graph module for dependency analysis."""

from .dependency_analyzer import DependencyAnalyzer

__all__ = [
    "DependencyAnalyzer",
]
```

### 2. `query/__init__.py` (Lines 1-10)
*Relevance: 52.94% | Source: semantic*

```typescript
"""Query module for semantic code search."""

from .search_engine import SearchEngine
from .ranker import ResultRanker

__all__ = [
    "SearchEngine",
    "ResultRanker",
]
```

### 3. `output/__init__.py` (Lines 1-10)
*Relevance: 52.68% | Source: semantic*

```typescript
"""Output module for LLM-ready output generation."""

from .formatter import OutputFormatter
from .exporter import Exporter

__all__ = [
    "OutputFormatter",
    "Exporter",
]
```

### 4. `storage/__init__.py` (Lines 1-10)
*Relevance: 52.61% | Source: semantic*

```typescript
"""Storage module for vector and graph storage."""

from .chroma_store import ChromaStore
from .graph_store import GraphStore

__all__ = [
    "ChromaStore",
    "GraphStore",
]
```

### 5. `__main__.py` (Lines 1-10)
*Relevance: 52.54% | Source: semantic*

```typescript
"""
Entry point for running the CLI as a module.
Usage: python -m src.cli <command>
"""

from .cli import main

if __name__ == "__main__":
    main()
```

### 6. `__init__.py` (Lines 1-10)
*Relevance: 52.13% | Source: semantic*

```typescript
"""
Codebase RAG - Advanced RAG System for Large TypeScript Codebases

A local RAG system optimized for 4000+ file TypeScript/Next.js projects
that provides highly accurate code retrieval for LLM consumption.
"""

__version__ = "1.0.0"
__author__ = "Codebase RAG"
```

### 7. `parser/extractor.py` (Lines 104-106) | **Symbol**: `__init__` (method)
*Relevance: 52.09% | Source: semantic*

```typescript
from enum import Enum
from typing import List, Optional, Dict, Any
from dataclasses import dataclass, field
import logging
from .models import ParsedFile


// File: parser/extractor.py
def __init__(self):
        """Initialize the symbol extractor."""
        self.symbols: List[CodeSymbol] = []
```

### 8. `config.py` (Lines 55-60) | **Symbol**: `OutputConfig` (class)
*Relevance: 51.98% | Source: semantic*

```typescript
import os
from pathlib import Path
from typing import List, Optional
import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings


// File: config.py
class OutputConfig(BaseModel):
    """Output formatting configuration."""
    default_format: str = "markdown"
    max_context_tokens: int = 8000
    include_structure: bool = True
    include_deps_graph: bool = True
```

### 9. `config.py` (Lines 47-52) | **Symbol**: `SearchConfig` (class)
*Relevance: 51.97% | Source: semantic*

```typescript
import os
from pathlib import Path
from typing import List, Optional
import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings


// File: config.py
class SearchConfig(BaseModel):
    """Search configuration."""
    top_k: int = 10
    min_score: float = 0.3
    include_dependencies: bool = True
    max_dependency_depth: int = 2
```

### 10. `embeddings/__init__.py` (Lines 1-10)
*Relevance: 51.84% | Source: semantic*

```typescript
"""Embedding module for code embedding generation."""

from .codebert import CodeBERTEmbedder
from .cache import EmbeddingCache

__all__ = [
    "CodeBERTEmbedder",
    "EmbeddingCache",
]
```

### 11. `config.py` (Lines 33-37) | **Symbol**: `StorageConfig` (class)
*Relevance: 51.80% | Source: semantic*

```typescript
import os
from pathlib import Path
from typing import List, Optional
import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings


// File: config.py
class StorageConfig(BaseModel):
    """ChromaDB storage configuration."""
    persist_directory: str = "./chroma_db"
    collection_name: str = "codebase_chunks"
    distance_fn: str = "cosine"
```

### 12. `config.py` (Lines 111-114) | **Symbol**: `set_config` (function)
*Relevance: 51.79% | Source: semantic*

```typescript
import os
from pathlib import Path
from typing import List, Optional
import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings


// File: config.py
def set_config(config: Config) -> None:
    """Set the global configuration instance."""
    global _config
    _config = config
```

### 13. `config.py` (Lines 24-30) | **Symbol**: `EmbeddingsConfig` (class)
*Relevance: 51.72% | Source: semantic*

```typescript
import os
from pathlib import Path
from typing import List, Optional
import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings


// File: config.py
class EmbeddingsConfig(BaseModel):
    """Embedding model configuration."""
    model_name: str = "microsoft/codebert-base"
    model_dir: str = "./models"
    batch_size: int = 8
    max_length: int = 512
    device: str = "cpu"
```

### 14. `parser/__init__.py` (Lines 1-16)
*Relevance: 51.63% | Source: semantic*

```typescript
"""Parser module for TypeScript/JavaScript code analysis."""

from .typescript_parser import TypeScriptParser, ParsedFile
from .extractor import SymbolExtractor, CodeSymbol, SymbolType
from .chunker import CodeChunker, CodeChunk

__all__ = [
    "TypeScriptParser",
    "ParsedFile",
    "SymbolExtractor", 
    "CodeSymbol",
    "SymbolType",
    "CodeChunker",
    "CodeChunk",
]
```

### 15. `config.py` (Lines 40-44) | **Symbol**: `ChunkingConfig` (class)
*Relevance: 51.51% | Source: semantic*

```typescript
import os
from pathlib import Path
from typing import List, Optional
import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings


// File: config.py
class ChunkingConfig(BaseModel):
    """Code chunking configuration."""
    max_chunk_tokens: int = 400
    overlap_tokens: int = 50
    min_chunk_tokens: int = 20
```


---

## Instructions for LLM

When working with this code context:

1. **File Locations**: Each code block includes the exact file path and line numbers. Use these for precise modifications.

2. **Dependencies**: Consider the dependency relationships shown. Changes to shared modules may affect multiple files.

3. **Full Code Blocks**: The code shown is complete - you can safely reference line numbers and make targeted edits.

4. **Priority Order**: Results are ordered by relevance. Earlier results are more likely to be directly relevant to your query.

5. **Context Scope**: This is a subset of the codebase. If you need additional context, ask for specific files or symbols.
