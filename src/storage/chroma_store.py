"""
ChromaDB vector storage for code embeddings.
Handles document storage, similarity search, and metadata filtering.
"""

import logging
from typing import List, Optional, Dict, Any, Tuple
from pathlib import Path
import json

import numpy as np

from ..config import get_config
from ..parser.chunker import CodeChunk

logger = logging.getLogger(__name__)


class ChromaStore:
    """
    Vector storage using ChromaDB.
    
    Features:
    - Persistent storage
    - Similarity search with filtering
    - Metadata-based queries
    - Upsert support for incremental updates
    """
    
    def __init__(self, config=None):
        """Initialize ChromaDB storage."""
        self.config = config or get_config()
        self.persist_dir = Path(self.config.storage.persist_directory)
        self.collection_name = self.config.storage.collection_name
        
        self._client = None
        self._collection = None
        self._initialized = False
    
    def initialize(self) -> bool:
        """
        Initialize ChromaDB client and collection.
        
        Returns:
            True if successful, False otherwise
        """
        if self._initialized:
            return True
        
        try:
            import chromadb
            from chromadb.config import Settings
            
            # Create persist directory
            self.persist_dir.mkdir(parents=True, exist_ok=True)
            
            # Initialize client with persistence
            self._client = chromadb.PersistentClient(
                path=str(self.persist_dir),
                settings=Settings(
                    anonymized_telemetry=False,
                    allow_reset=True,
                ),
            )
            
            # Get or create collection
            distance_fn = self.config.storage.distance_fn
            if distance_fn == "cosine":
                space = "cosine"
            elif distance_fn == "ip":
                space = "ip"
            else:
                space = "l2"
            
            self._collection = self._client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": space},
            )
            
            self._initialized = True
            logger.info(f"ChromaDB initialized at {self.persist_dir}")
            logger.info(f"Collection '{self.collection_name}' has {self._collection.count()} documents")
            
            return True
            
        except Exception as e:
            logger.error(f"Failed to initialize ChromaDB: {e}")
            return False
    
    def add_chunks(
        self, 
        chunks: List[CodeChunk], 
        embeddings: List[np.ndarray],
        show_progress: bool = False
    ) -> int:
        """
        Add code chunks with their embeddings to the collection.
        
        Args:
            chunks: List of CodeChunk objects
            embeddings: List of embedding arrays
            show_progress: Whether to show progress
            
        Returns:
            Number of chunks added
        """
        if not self._initialized:
            if not self.initialize():
                return 0
        
        if not chunks or len(chunks) != len(embeddings):
            logger.warning("Invalid chunks or embeddings")
            return 0
        
        # Prepare data for ChromaDB
        ids = []
        documents = []
        metadatas = []
        embedding_list = []
        
        for chunk, embedding in zip(chunks, embeddings):
            ids.append(chunk.chunk_id)
            documents.append(chunk.full_content)
            
            # Prepare metadata (ChromaDB has type restrictions)
            metadata = {
                "file_path": chunk.file_path,
                "relative_path": chunk.relative_path,
                "start_line": chunk.start_line,
                "end_line": chunk.end_line,
                "chunk_type": chunk.chunk_type,
                "symbol_name": chunk.symbol_name or "",
                "symbol_type": chunk.symbol_type or "",
                "parent_name": chunk.parent_name or "",
            }
            
            # Add custom metadata (flatten and stringify complex types)
            for key, value in chunk.metadata.items():
                if isinstance(value, (str, int, float, bool)):
                    metadata[f"meta_{key}"] = value
                elif isinstance(value, list):
                    metadata[f"meta_{key}"] = json.dumps(value)
            
            metadatas.append(metadata)
            embedding_list.append(embedding.tolist())
        
        try:
            # Upsert to handle updates
            self._collection.upsert(
                ids=ids,
                embeddings=embedding_list,
                documents=documents,
                metadatas=metadatas,
            )
            
            logger.info(f"Added/updated {len(chunks)} chunks to ChromaDB")
            return len(chunks)
            
        except Exception as e:
            logger.error(f"Failed to add chunks to ChromaDB: {e}")
            return 0
    
    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = None,
        min_score: float = None,
        filters: Dict[str, Any] = None,
    ) -> List[Dict[str, Any]]:
        """
        Search for similar code chunks.
        
        Args:
            query_embedding: Query embedding array
            top_k: Number of results to return
            min_score: Minimum similarity score (0-1)
            filters: Metadata filters
            
        Returns:
            List of results with chunk data and scores
        """
        if not self._initialized:
            if not self.initialize():
                return []
        
        config = self.config.search
        top_k = top_k or config.top_k
        min_score = min_score if min_score is not None else config.min_score
        
        # Build where clause from filters
        where = None
        if filters:
            where = self._build_where_clause(filters)
        
        try:
            results = self._collection.query(
                query_embeddings=[query_embedding.tolist()],
                n_results=top_k,
                where=where,
                include=["embeddings", "documents", "metadatas", "distances"],
            )
            
            # Process results
            processed = []
            
            if not results["ids"] or not results["ids"][0]:
                return []
            
            for i, doc_id in enumerate(results["ids"][0]):
                # ChromaDB returns distances, convert to similarity
                distance = results["distances"][0][i] if results["distances"] else 0
                
                # For cosine distance, similarity = 1 - distance
                # For L2, we normalize differently
                if self.config.storage.distance_fn == "cosine":
                    similarity = 1 - distance
                else:
                    similarity = 1 / (1 + distance)
                
                # Apply minimum score filter
                if similarity < min_score:
                    continue
                
                result = {
                    "chunk_id": doc_id,
                    "content": results["documents"][0][i] if results["documents"] else "",
                    "metadata": results["metadatas"][0][i] if results["metadatas"] else {},
                    "similarity": round(similarity, 4),
                    "distance": round(distance, 4),
                }
                
                processed.append(result)
            
            return processed
            
        except Exception as e:
            logger.error(f"Search failed: {e}")
            return []
    
    def _build_where_clause(self, filters: Dict[str, Any]) -> Dict:
        """Build ChromaDB where clause from filters."""
        conditions = []
        
        for key, value in filters.items():
            if isinstance(value, list):
                conditions.append({key: {"$in": value}})
            elif isinstance(value, str) and value.startswith("!"):
                conditions.append({key: {"$ne": value[1:]}})
            else:
                conditions.append({key: {"$eq": value}})
        
        if len(conditions) == 1:
            return conditions[0]
        elif len(conditions) > 1:
            return {"$and": conditions}
        return None
    
    def get_by_file(self, file_path: str) -> List[Dict[str, Any]]:
        """Get all chunks for a specific file."""
        if not self._initialized:
            if not self.initialize():
                return []
        
        try:
            results = self._collection.get(
                where={"file_path": {"$eq": file_path}},
                include=["documents", "metadatas"],
            )
            
            chunks = []
            for i, doc_id in enumerate(results["ids"]):
                chunks.append({
                    "chunk_id": doc_id,
                    "content": results["documents"][i] if results["documents"] else "",
                    "metadata": results["metadatas"][i] if results["metadatas"] else {},
                })
            
            return chunks
            
        except Exception as e:
            logger.error(f"Failed to get chunks by file: {e}")
            return []
    
    def delete_by_file(self, file_path: str) -> int:
        """Delete all chunks for a specific file."""
        if not self._initialized:
            if not self.initialize():
                return 0
        
        try:
            # Get IDs first
            results = self._collection.get(
                where={"file_path": {"$eq": file_path}},
                include=[],
            )
            
            if results["ids"]:
                self._collection.delete(ids=results["ids"])
                logger.info(f"Deleted {len(results['ids'])} chunks for {file_path}")
                return len(results["ids"])
            
            return 0
            
        except Exception as e:
            logger.error(f"Failed to delete chunks: {e}")
            return 0
    
    def get_stats(self) -> Dict[str, Any]:
        """Get collection statistics."""
        if not self._initialized:
            if not self.initialize():
                return {}
        
        try:
            count = self._collection.count()
            
            # Get unique files
            results = self._collection.get(include=["metadatas"])
            unique_files = set()
            for meta in results["metadatas"]:
                if meta and "relative_path" in meta:
                    unique_files.add(meta["relative_path"])
            
            return {
                "total_chunks": count,
                "unique_files": len(unique_files),
                "collection_name": self.collection_name,
                "persist_directory": str(self.persist_dir),
            }
            
        except Exception as e:
            logger.error(f"Failed to get stats: {e}")
            return {}
    
    def clear(self) -> bool:
        """Clear all data from the collection."""
        if not self._initialized:
            if not self.initialize():
                return False
        
        try:
            # Delete and recreate collection
            self._client.delete_collection(self.collection_name)
            self._collection = self._client.create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": self.config.storage.distance_fn},
            )
            logger.info("Collection cleared")
            return True
            
        except Exception as e:
            logger.error(f"Failed to clear collection: {e}")
            return False
    
    def list_files(self) -> List[str]:
        """List all indexed files."""
        if not self._initialized:
            if not self.initialize():
                return []
        
        try:
            results = self._collection.get(include=["metadatas"])
            files = set()
            for meta in results["metadatas"]:
                if meta and "relative_path" in meta:
                    files.add(meta["relative_path"])
            return sorted(list(files))
            
        except Exception as e:
            logger.error(f"Failed to list files: {e}")
            return []
