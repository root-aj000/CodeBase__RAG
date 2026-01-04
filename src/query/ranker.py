"""
Result ranking and scoring for search results.
Combines multiple signals for optimal ranking.
"""

import logging
from typing import List, Dict, Any
import re

from ..config import get_config

logger = logging.getLogger(__name__)


class ResultRanker:
    """
    Ranks search results using multiple signals.
    
    Signals:
    - Semantic similarity score
    - Keyword match score
    - Symbol type relevance
    - File importance (centrality)
    - Recency (if available)
    """
    
    def __init__(self, config=None):
        """Initialize the ranker."""
        self.config = config or get_config()
        
        # Weights for different signals
        self.weights = {
            "semantic": 0.5,
            "keyword": 0.2,
            "symbol_type": 0.15,
            "query_match": 0.15,
        }
        
        # Symbol type relevance for different query intents
        self.symbol_relevance = {
            "function": ["function", "method", "component"],
            "class": ["class", "interface", "type"],
            "api": ["function", "method", "class"],
            "component": ["component", "function"],
            "type": ["type", "interface", "class"],
        }
    
    def rank(
        self, 
        results: List[Any],  # List of SearchResult
        query: str,
    ) -> List[Any]:
        """
        Rank search results.
        
        Args:
            results: List of SearchResult objects
            query: Original search query
            
        Returns:
            Sorted list of SearchResult objects
        """
        if not results:
            return []
        
        # Extract query intent
        query_intent = self._extract_intent(query)
        query_keywords = self._extract_keywords(query)
        
        # Score each result
        scored_results = []
        
        for result in results:
            score = self._calculate_score(result, query_intent, query_keywords)
            result.score = score
            scored_results.append(result)
        
        # Sort by score descending
        scored_results.sort(key=lambda x: x.score, reverse=True)
        
        return scored_results
    
    def _calculate_score(
        self,
        result: Any,
        query_intent: Dict[str, Any],
        query_keywords: List[str],
    ) -> float:
        """Calculate combined score for a result."""
        scores = {}
        
        # Base semantic/source score
        if result.source == "semantic":
            scores["semantic"] = result.score
        elif result.source == "keyword":
            scores["keyword"] = min(result.score / 3, 1.0)  # Normalize
        elif result.source == "graph":
            scores["semantic"] = result.score * 0.6  # Lower weight for graph context
        else:
            scores["semantic"] = result.score
        
        # Symbol type relevance
        symbol_type = result.symbol_type
        intent_type = query_intent.get("type")
        
        if intent_type and intent_type in self.symbol_relevance:
            relevant_types = self.symbol_relevance[intent_type]
            if symbol_type in relevant_types:
                scores["symbol_type"] = 1.0
            else:
                scores["symbol_type"] = 0.3
        else:
            scores["symbol_type"] = 0.5
        
        # Query keyword match in symbol name
        symbol_name = result.symbol_name.lower() if result.symbol_name else ""
        relative_path = result.relative_path.lower()
        
        keyword_matches = 0
        for keyword in query_keywords:
            if keyword in symbol_name:
                keyword_matches += 2
            elif keyword in relative_path:
                keyword_matches += 1
        
        if query_keywords:
            scores["query_match"] = min(keyword_matches / len(query_keywords), 1.0)
        else:
            scores["query_match"] = 0.0
        
        # Calculate weighted score
        final_score = 0.0
        for signal, weight in self.weights.items():
            final_score += scores.get(signal, 0) * weight
        
        return round(final_score, 4)
    
    def _extract_intent(self, query: str) -> Dict[str, Any]:
        """Extract intent from query."""
        query_lower = query.lower()
        
        intent = {
            "type": None,
            "action": None,
        }
        
        # Detect type intent
        type_patterns = {
            "function": ["function", "method", "func", "handler", "callback"],
            "class": ["class", "model", "entity", "service"],
            "component": ["component", "react", "ui", "view", "page"],
            "api": ["api", "endpoint", "route", "controller"],
            "type": ["type", "interface", "typedef", "schema"],
        }
        
        for intent_type, patterns in type_patterns.items():
            if any(p in query_lower for p in patterns):
                intent["type"] = intent_type
                break
        
        # Detect action intent
        action_patterns = {
            "find": ["find", "search", "locate", "where", "show"],
            "change": ["change", "modify", "update", "edit", "refactor"],
            "understand": ["how", "what", "explain", "understand"],
            "add": ["add", "create", "new", "implement"],
            "remove": ["remove", "delete", "drop"],
            "fix": ["fix", "bug", "error", "issue"],
        }
        
        for action, patterns in action_patterns.items():
            if any(p in query_lower for p in patterns):
                intent["action"] = action
                break
        
        return intent
    
    def _extract_keywords(self, query: str) -> List[str]:
        """Extract meaningful keywords from query."""
        words = re.findall(r'\b\w+\b', query.lower())
        
        stop_words = {
            "the", "a", "an", "is", "are", "was", "be", "been",
            "have", "has", "had", "do", "does", "did", "will", "would",
            "and", "or", "but", "if", "then", "else", "when", "where",
            "how", "what", "which", "who", "this", "that", "these",
            "i", "you", "me", "my", "your", "to", "of", "in", "for",
            "on", "with", "at", "by", "from", "can", "want", "need",
            "find", "get", "change", "modify", "show", "all",
        }
        
        keywords = [w for w in words if w not in stop_words and len(w) > 2]
        
        return keywords
    
    def rerank_for_diversity(
        self,
        results: List[Any],
        max_per_file: int = 3,
    ) -> List[Any]:
        """
        Rerank to ensure diversity in results.
        
        Limits results per file to avoid overwhelming context from a single file.
        """
        file_counts = {}
        diverse_results = []
        remaining = []
        
        for result in results:
            file_path = result.relative_path
            count = file_counts.get(file_path, 0)
            
            if count < max_per_file:
                diverse_results.append(result)
                file_counts[file_path] = count + 1
            else:
                remaining.append(result)
        
        # Add remaining results at the end
        diverse_results.extend(remaining)
        
        return diverse_results
