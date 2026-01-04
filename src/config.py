"""
Configuration management for Codebase RAG.
Uses Pydantic for type-safe configuration with YAML file support.
"""

import os
from pathlib import Path
from typing import List, Optional
import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings


class CodebaseConfig(BaseModel):
    """Codebase scanning configuration."""
    path: str = ""
    extensions: List[str] = Field(default_factory=lambda: [".ts", ".tsx", ".js", ".jsx", ".py"])
    exclude_dirs: List[str] = Field(default_factory=lambda: [
        "node_modules", ".git", ".next", "dist", "build", 
        "coverage", ".turbo", ".cache", "venv" ,".\venv", "__pycache__", ""
    ])


class EmbeddingsConfig(BaseModel):
    """Embedding model configuration."""
    model_name: str = "microsoft/codebert-base"
    model_dir: str = "./models"
    batch_size: int = 8
    max_length: int = 512
    device: str = "cpu"


class StorageConfig(BaseModel):
    """ChromaDB storage configuration."""
    persist_directory: str = "./chroma_db"
    collection_name: str = "codebase_chunks"
    distance_fn: str = "cosine"


class ChunkingConfig(BaseModel):
    """Code chunking configuration."""
    max_chunk_tokens: int = 400
    overlap_tokens: int = 50
    min_chunk_tokens: int = 20


class RerankingConfig(BaseModel):
    """Reranker configuration."""
    enabled: bool = True
    model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    top_n: int = 10


class SearchConfig(BaseModel):
    """Search configuration."""
    top_k: int = 10
    min_score: float = 0.3
    include_dependencies: bool = True
    max_dependency_depth: int = 2
    reranking: RerankingConfig = Field(default_factory=RerankingConfig)


class OutputConfig(BaseModel):
    """Output formatting configuration."""
    default_format: str = "markdown"
    max_context_tokens: int = 8000
    include_structure: bool = True
    include_deps_graph: bool = True


class Config(BaseModel):
    """Main configuration container."""
    codebase: CodebaseConfig = Field(default_factory=CodebaseConfig)
    embeddings: EmbeddingsConfig = Field(default_factory=EmbeddingsConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)
    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    search: SearchConfig = Field(default_factory=SearchConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)
    
    @classmethod
    def load(cls, config_path: Optional[str] = None) -> "Config":
        """Load configuration from YAML file."""
        if config_path is None:
            # Look for config.yaml in current directory or project root
            possible_paths = [
                Path("config.yaml"),
                Path(__file__).parent.parent / "config.yaml",
            ]
            for path in possible_paths:
                if path.exists():
                    config_path = str(path)
                    break
        
        if config_path and Path(config_path).exists():
            with open(config_path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            return cls(**data)
        
        return cls()
    
    def save(self, config_path: str) -> None:
        """Save configuration to YAML file."""
        with open(config_path, "w", encoding="utf-8") as f:
            yaml.dump(self.model_dump(), f, default_flow_style=False)


# Global config instance
_config: Optional[Config] = None


def get_config() -> Config:
    """Get the global configuration instance."""
    global _config
    if _config is None:
        _config = Config.load()
    return _config


def set_config(config: Config) -> None:
    """Set the global configuration instance."""
    global _config
    _config = config


def load_config(config_path: Optional[str] = None) -> Config:
    """Load and set the global configuration."""
    config = Config.load(config_path)
    set_config(config)
    return config
