"""
Multi-strategy search engine for code retrieval.
Combines semantic search, graph-based context, and keyword matching.
"""

import logging
from typing import List, Optional, Dict, Any, Set
import re

from ..config import get_config
from ..embeddings.codebert import CodeBERTEmbedder
from ..storage.chroma_store import ChromaStore
from ..storage.graph_store import GraphStore
from .ranker import ResultRanker
from .reranker import Reranker

logger = logging.getLogger(__name__)


class SearchResult:
    """Represents a single search result."""
    
    def __init__(
        self,
        chunk_id: str,
        content: str,
        file_path: str,
        relative_path: str,
        start_line: int,
        end_line: int,
        score: float,
        symbol_name: str = "",
        symbol_type: str = "",
        source: str = "semantic",  # semantic, graph, keyword
        metadata: Dict[str, Any] = None,
    ):
        self.chunk_id = chunk_id
        self.content = content
        self.file_path = file_path
        self.relative_path = relative_path
        self.start_line = start_line
        self.end_line = end_line
        self.score = score
        self.symbol_name = symbol_name
        self.symbol_type = symbol_type
        self.source = source
        self.metadata = metadata or {}
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "chunk_id": self.chunk_id,
            "content": self.content,
            "file_path": self.file_path,
            "relative_path": self.relative_path,
            "start_line": self.start_line,
            "end_line": self.end_line,
            "score": self.score,
            "symbol_name": self.symbol_name,
            "symbol_type": self.symbol_type,
            "source": self.source,
            "metadata": self.metadata,
        }


class SearchEngine:
    """
    Multi-strategy code search engine.
    
    Strategies:
    1. Semantic Search: Vector similarity using embeddings
    2. Graph Search: Follow dependencies for related context
    3. Keyword Search: Exact text matching as fallback
    4. Hybrid: Combine all strategies with weighted scoring
    """
    
    def __init__(
        self,
        embedder: CodeBERTEmbedder = None,
        vector_store: ChromaStore = None,
        graph_store: GraphStore = None,
        config=None,
    ):
        """Initialize the search engine."""
        self.config = config or get_config()
        self.embedder = embedder or CodeBERTEmbedder(config=self.config)
        self.vector_store = vector_store or ChromaStore(config=self.config)
        self.graph_store = graph_store or GraphStore(config=self.config)
        self.ranker = ResultRanker(config=self.config)
        self.reranker = Reranker(config=self.config)
        
        self._initialized = False
    
    def initialize(self) -> bool:
        """Initialize all components."""
        if self._initialized:
            return True
        
        success = True
        
        if not self.embedder._initialized:
            success = success and self.embedder.initialize()
        
        if not self.vector_store._initialized:
            success = success and self.vector_store.initialize()
        
        if not self.graph_store._initialized:
            success = success and self.graph_store.initialize()

        # Initialize reranker if enabled (it handles its own enabled check)
        self.reranker.initialize()
        
        self._initialized = success
        return success
    
    def search(
        self,
        query: str,
        top_k: int = None,
        strategy: str = "hybrid",  # semantic, graph, keyword, hybrid
        filters: Dict[str, Any] = None,
        include_dependencies: bool = None,
        dependency_depth: int = None,
    ) -> List[SearchResult]:
        """
        Search for code related to the query.
        
        Args:
            query: Natural language search query
            top_k: Number of results to return
            strategy: Search strategy to use
            filters: Metadata filters (e.g., symbol_type, file pattern)
            include_dependencies: Whether to include dependency context
            dependency_depth: How deep to traverse dependencies
            
        Returns:
            List of SearchResult objects
        """
        if not self._initialized:
            if not self.initialize():
                return []
        
        config = self.config.search
        top_k = top_k or config.top_k
        include_dependencies = include_dependencies if include_dependencies is not None else config.include_dependencies
        dependency_depth = dependency_depth or config.max_dependency_depth
        
        results = []
        
        # Fetch more candidates if reranking is enabled
        fetch_k = top_k * 3 if config.reranking.enabled else top_k
        
        if strategy in ["semantic", "hybrid"]:
            semantic_results = self._semantic_search(query, fetch_k, filters)
            results.extend(semantic_results)
        
        if strategy in ["keyword", "hybrid"]:
            keyword_results = self._keyword_search(query, fetch_k, filters)
            results.extend(keyword_results)
        
        # Deduplicate
        results = self._deduplicate_results(results)
        
        # Rerank if enabled and working
        if config.reranking.enabled and self.reranker._initialized:
            contents = [r.content for r in results]
            if contents:
                ranked_indices = self.reranker.rank(query, contents)
                
                reranked_results = []
                for idx, score in ranked_indices:
                    res = results[idx]
                    res.score = score
                    reranked_results.append(res)
                results = reranked_results
        else:
            # Fallback to simple ranking
            results = self.ranker.rank(results, query)
        
        # Slice to top_k
        results = results[:top_k]
        
        # Add dependency context if enabled (post-ranking to avoid polluting ranking with weak deps)
        if include_dependencies and results:
            results = self._add_dependency_context(results, dependency_depth)
        
        return results
    
    def _semantic_search(
        self,
        query: str,
        top_k: int,
        filters: Dict[str, Any] = None,
    ) -> List[SearchResult]:
        """Perform semantic search using embeddings."""
        # Generate query embedding
        query_embedding = self.embedder.embed_query(query)
        if query_embedding is None:
            logger.warning("Failed to generate query embedding")
            return []
        
        # Search vector store
        results = self.vector_store.search(
            query_embedding=query_embedding,
            top_k=top_k,
            filters=filters,
        )
        
        # Convert to SearchResult objects
        search_results = []
        for r in results:
            meta = r.get("metadata", {})
            search_results.append(SearchResult(
                chunk_id=r.get("chunk_id", ""),
                content=r.get("content", ""),
                file_path=meta.get("file_path", ""),
                relative_path=meta.get("relative_path", ""),
                start_line=meta.get("start_line", 0),
                end_line=meta.get("end_line", 0),
                score=r.get("similarity", 0),
                symbol_name=meta.get("symbol_name", ""),
                symbol_type=meta.get("symbol_type", ""),
                source="semantic",
                metadata=meta,
            ))
        
        return search_results
    
    def _keyword_search(
        self,
        query: str,
        top_k: int,
        filters: Dict[str, Any] = None,
    ) -> List[SearchResult]:
        """Perform keyword-based search."""
        # Extract keywords from query
        keywords = self._extract_keywords(query)
        
        if not keywords:
            return []
        
        # Get all documents with potential matches
        # This is a simple implementation - could be improved with inverted index
        all_chunks = self.vector_store._collection.get(
            include=["documents", "metadatas"],
            where=filters,
        )
        
        if not all_chunks["ids"]:
            return []
        
        results = []
        
        for i, (doc_id, content, meta) in enumerate(zip(
            all_chunks["ids"],
            all_chunks["documents"],
            all_chunks["metadatas"],
        )):
            # Count keyword matches
            score = self._calculate_keyword_score(content, keywords)
            
            if score > 0:
                results.append(SearchResult(
                    chunk_id=doc_id,
                    content=content,
                    file_path=meta.get("file_path", ""),
                    relative_path=meta.get("relative_path", ""),
                    start_line=meta.get("start_line", 0),
                    end_line=meta.get("end_line", 0),
                    score=score,
                    symbol_name=meta.get("symbol_name", ""),
                    symbol_type=meta.get("symbol_type", ""),
                    source="keyword",
                    metadata=meta,
                ))
        
        # Sort by score and limit
        results.sort(key=lambda x: x.score, reverse=True)
        return results[:top_k]
    
    def _extract_keywords(self, query: str) -> List[str]:
        """Extract meaningful keywords from a query."""
        # Simple tokenization
        words = re.findall(r'\b\w+\b', query.lower())
        
        # Filter out common stop words
        stop_words = {
            "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
            "have", "has", "had", "do", "does", "did", "will", "would", "could",
            "should", "may", "might", "must", "and", "or", "but", "if", "then",
            "else", "when", "where", "how", "what", "which", "who", "whom",
            "this", "that", "these", "those", "i", "you", "he", "she", "it",
            "we", "they", "me", "him", "her", "us", "them", "my", "your",
            "his", "its", "our", "their", "to", "of", "in", "for", "on", "with",
            "at", "by", "from", "up", "about", "into", "through", "during",
            "before", "after", "above", "below", "between", "under", "again",
            "can", "want", "need", "find", "get", "change", "modify", "update",
        }
        
        keywords = [w for w in words if w not in stop_words and len(w) > 2]
        
        return keywords
    
    def _calculate_keyword_score(self, content: str, keywords: List[str]) -> float:
        """Calculate a score based on keyword matches."""
        content_lower = content.lower()
        score = 0.0
        
        for keyword in keywords:
            # Count occurrences
            count = content_lower.count(keyword)
            
            if count > 0:
                # TF-like scoring
                score += 1 + (0.5 * min(count - 1, 5))
                
                # Bonus for exact word boundary matches
                pattern = r'\b' + re.escape(keyword) + r'\b'
                exact_matches = len(re.findall(pattern, content_lower))
                score += exact_matches * 0.5
        
        # Normalize by number of keywords
        if keywords:
            score /= len(keywords)
        
        return round(score, 4)
    
    def _deduplicate_results(self, results: List[SearchResult]) -> List[SearchResult]:
        """Remove duplicate results, keeping the highest score."""
        seen = {}
        
        for result in results:
            key = (result.relative_path, result.start_line)
            
            if key not in seen or result.score > seen[key].score:
                seen[key] = result
        
        return list(seen.values())
    
    def _add_dependency_context(
        self,
        results: List[SearchResult],
        depth: int,
    ) -> List[SearchResult]:
        """Add dependency context to results."""
        # Get unique files from results
        result_files = {r.relative_path for r in results}
        
        # Find related files through dependency graph
        related_files = self.graph_store.get_related_files(
            list(result_files), 
            max_depth=depth
        )
        
        # Get chunks for related files not already in results
        new_files = set(related_files) - result_files
        
        for file_path in list(new_files)[:5]:  # Limit to 5 additional files
            file_chunks = self.vector_store.get_by_file(file_path)
            
            for chunk in file_chunks:
                meta = chunk.get("metadata", {})
                results.append(SearchResult(
                    chunk_id=chunk.get("chunk_id", ""),
                    content=chunk.get("content", ""),
                    file_path=meta.get("file_path", ""),
                    relative_path=file_path,
                    start_line=meta.get("start_line", 0),
                    end_line=meta.get("end_line", 0),
                    score=0.3,  # Lower score for context
                    symbol_name=meta.get("symbol_name", ""),
                    symbol_type=meta.get("symbol_type", ""),
                    source="graph",
                    metadata=meta,
                ))
        
        return results
    
    def search_by_symbol(
        self,
        symbol_name: str,
        symbol_type: str = None,
    ) -> List[SearchResult]:
        """Search for a specific symbol by name."""
        filters = {"symbol_name": symbol_name}
        if symbol_type:
            filters["symbol_type"] = symbol_type
        
        return self.search(
            query=symbol_name,
            strategy="hybrid",
            filters=filters,
        )
    
    def search_by_file(self, file_path: str) -> List[SearchResult]:
        """Get all indexed content for a file."""
        chunks = self.vector_store.get_by_file(file_path)
        
        results = []
        for chunk in chunks:
            meta = chunk.get("metadata", {})
            results.append(SearchResult(
                chunk_id=chunk.get("chunk_id", ""),
                content=chunk.get("content", ""),
                file_path=meta.get("file_path", ""),
                relative_path=meta.get("relative_path", file_path),
                start_line=meta.get("start_line", 0),
                end_line=meta.get("end_line", 0),
                score=1.0,
                symbol_name=meta.get("symbol_name", ""),
                symbol_type=meta.get("symbol_type", ""),
                source="direct",
                metadata=meta,
            ))
        
        results.sort(key=lambda x: x.start_line)
        return results
