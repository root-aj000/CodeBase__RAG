"""
Embedding cache for incremental indexing.
Stores embeddings with content hashes to skip unchanged files.
"""

import os
import json
import logging
from typing import Dict, Optional, Any, List, Tuple
from pathlib import Path
import hashlib

import numpy as np

from ..config import get_config

logger = logging.getLogger(__name__)


class EmbeddingCache:
    """
    Cache for storing embeddings with content hashes.
    
    Features:
    - Hash-based cache keys
    - Skip unchanged files on re-indexing
    - Persistent storage
    - Automatic invalidation
    """
    
    def __init__(self, cache_dir: Optional[str] = None):
        """Initialize the cache with optional custom directory."""
        config = get_config()
        
        if cache_dir:
            self.cache_dir = Path(cache_dir)
        else:
            # Store cache alongside ChromaDB
            self.cache_dir = Path(config.storage.persist_directory) / "embedding_cache"
        
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        
        # In-memory cache index
        self._index: Dict[str, Dict[str, Any]] = {}
        self._embeddings: Dict[str, np.ndarray] = {}
        
        # Load existing cache
        self._load_index()
    
    def _get_content_hash(self, content: str) -> str:
        """Generate a hash of the content."""
        return hashlib.sha256(content.encode("utf-8")).hexdigest()[:16]
    
    def _get_cache_key(self, file_path: str, start_line: int = 0) -> str:
        """Generate a cache key from file path and location."""
        # Normalize path
        normalized_path = Path(file_path).as_posix()
        return f"{normalized_path}:{start_line}"
    
    def _load_index(self) -> None:
        """Load cache index from disk."""
        index_path = self.cache_dir / "index.json"
        
        if index_path.exists():
            try:
                with open(index_path, "r", encoding="utf-8") as f:
                    self._index = json.load(f)
                logger.info(f"Loaded cache index with {len(self._index)} entries")
            except Exception as e:
                logger.warning(f"Failed to load cache index: {e}")
                self._index = {}
    
    def _save_index(self) -> None:
        """Save cache index to disk."""
        index_path = self.cache_dir / "index.json"
        
        try:
            with open(index_path, "w", encoding="utf-8") as f:
                json.dump(self._index, f, indent=2)
        except Exception as e:
            logger.error(f"Failed to save cache index: {e}")
    
    def _get_embedding_path(self, cache_key: str) -> Path:
        """Get the path for storing an embedding."""
        # Create a safe filename from the key
        safe_key = hashlib.md5(cache_key.encode()).hexdigest()
        return self.cache_dir / "embeddings" / f"{safe_key}.npy"
    
    def get(
        self, 
        file_path: str, 
        content: str, 
        start_line: int = 0
    ) -> Optional[np.ndarray]:
        """
        Get cached embedding if content hasn't changed.
        
        Args:
            file_path: Path to the source file
            content: Current content of the chunk
            start_line: Starting line of the chunk
            
        Returns:
            Cached embedding or None if not found/invalid
        """
        cache_key = self._get_cache_key(file_path, start_line)
        content_hash = self._get_content_hash(content)
        
        # Check index
        if cache_key not in self._index:
            return None
        
        entry = self._index[cache_key]
        
        # Check if content has changed
        if entry.get("hash") != content_hash:
            logger.debug(f"Cache miss (hash mismatch): {cache_key}")
            return None
        
        # Check in-memory cache first
        if cache_key in self._embeddings:
            return self._embeddings[cache_key]
        
        # Load from disk
        embedding_path = self._get_embedding_path(cache_key)
        if embedding_path.exists():
            try:
                embedding = np.load(embedding_path)
                self._embeddings[cache_key] = embedding
                return embedding
            except Exception as e:
                logger.warning(f"Failed to load cached embedding: {e}")
                return None
        
        return None
    
    def put(
        self, 
        file_path: str, 
        content: str, 
        embedding: np.ndarray,
        start_line: int = 0,
        metadata: Dict[str, Any] = None
    ) -> None:
        """
        Store an embedding in the cache.
        
        Args:
            file_path: Path to the source file
            content: Content of the chunk
            embedding: Embedding to cache
            start_line: Starting line of the chunk
            metadata: Optional additional metadata
        """
        cache_key = self._get_cache_key(file_path, start_line)
        content_hash = self._get_content_hash(content)
        
        # Update index
        self._index[cache_key] = {
            "hash": content_hash,
            "file_path": file_path,
            "start_line": start_line,
            "metadata": metadata or {},
        }
        
        # Store in memory
        self._embeddings[cache_key] = embedding
        
        # Store on disk
        embedding_path = self._get_embedding_path(cache_key)
        embedding_path.parent.mkdir(parents=True, exist_ok=True)
        
        try:
            np.save(embedding_path, embedding)
        except Exception as e:
            logger.error(f"Failed to save embedding to disk: {e}")
    
    def invalidate(self, file_path: str) -> int:
        """
        Invalidate all cached embeddings for a file.
        
        Args:
            file_path: Path to the file to invalidate
            
        Returns:
            Number of entries invalidated
        """
        normalized_path = Path(file_path).as_posix()
        keys_to_remove = []
        
        for key in self._index:
            if key.startswith(normalized_path):
                keys_to_remove.append(key)
        
        for key in keys_to_remove:
            # Remove from index
            del self._index[key]
            
            # Remove from memory
            self._embeddings.pop(key, None)
            
            # Remove from disk
            embedding_path = self._get_embedding_path(key)
            try:
                if embedding_path.exists():
                    embedding_path.unlink()
            except Exception as e:
                logger.warning(f"Failed to delete cached embedding: {e}")
        
        return len(keys_to_remove)
    
    def get_cached_files(self) -> List[str]:
        """Get list of all cached file paths."""
        files = set()
        for key in self._index:
            file_path = key.rsplit(":", 1)[0]
            files.add(file_path)
        return list(files)
    
    def get_stats(self) -> Dict[str, Any]:
        """Get cache statistics."""
        total_entries = len(self._index)
        files = len(self.get_cached_files())
        
        # Calculate disk usage
        disk_usage = 0
        embeddings_dir = self.cache_dir / "embeddings"
        if embeddings_dir.exists():
            for f in embeddings_dir.iterdir():
                if f.is_file():
                    disk_usage += f.stat().st_size
        
        return {
            "total_entries": total_entries,
            "cached_files": files,
            "in_memory_entries": len(self._embeddings),
            "disk_usage_bytes": disk_usage,
            "disk_usage_mb": round(disk_usage / (1024 * 1024), 2),
        }
    
    def clear(self) -> None:
        """Clear all cached embeddings."""
        self._index = {}
        self._embeddings = {}
        
        # Remove all files
        embeddings_dir = self.cache_dir / "embeddings"
        if embeddings_dir.exists():
            for f in embeddings_dir.iterdir():
                try:
                    f.unlink()
                except:
                    pass
        
        # Save empty index
        self._save_index()
        
        logger.info("Cache cleared")
    
    def save(self) -> None:
        """Save cache to disk."""
        self._save_index()
        logger.info(f"Saved cache with {len(self._index)} entries")
    
    def filter_unchanged(
        self, 
        chunks_with_content: List[Tuple[Any, str]]
    ) -> Tuple[List[Any], List[Tuple[Any, np.ndarray]]]:
        """
        Filter chunks, returning those that need embedding and cached ones.
        
        Args:
            chunks_with_content: List of (chunk, content) tuples
            
        Returns:
            Tuple of (chunks_to_embed, cached_chunks_with_embeddings)
        """
        to_embed = []
        cached = []
        
        for chunk, content in chunks_with_content:
            cached_embedding = self.get(
                chunk.file_path, 
                content, 
                chunk.start_line
            )
            
            if cached_embedding is not None:
                cached.append((chunk, cached_embedding))
            else:
                to_embed.append(chunk)
        
        logger.info(f"Cache: {len(cached)} hits, {len(to_embed)} misses")
        
        return to_embed, cached
