"""
Cross-Encoder Reranker for advanced search relevance.
Uses a transformer model to re-score query-document pairs.
"""

import logging
from typing import List, Tuple, Any
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from ..config import get_config

logger = logging.getLogger(__name__)


class Reranker:
    """
    Reranks search results using a Cross-Encoder model.
    """
    
    def __init__(self, config=None):
        """Initialize the reranker."""
        self.config = config or get_config()
        self.rerank_config = self.config.search.reranking
        self.model_name = self.rerank_config.model_name
        # Use simple fallback if device config is missing/complex, but prefer config
        self.device = self.config.embeddings.device if hasattr(self.config, 'embeddings') else "cpu"
        
        self.model = None
        self.tokenizer = None
        self._initialized = False
        
    def initialize(self) -> bool:
        """Load the model and tokenizer."""
        if self._initialized:
            return True
            
        if not self.rerank_config.enabled:
            return False
            
        try:
            logger.info(f"Loading reranker model: {self.model_name}")
            
            # Load tokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_name,
                # Use the same model directory as embeddings to keep things local
                cache_dir=self.config.embeddings.model_dir
            )
            
            # Load model
            self.model = AutoModelForSequenceClassification.from_pretrained(
                self.model_name,
                cache_dir=self.config.embeddings.model_dir
            )
            
            self.model.to(self.device).eval()
            self._initialized = True
            logger.info(f"Reranker loaded on {self.device}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to load reranker: {e}")
            return False
            
    def rank(self, query: str, contents: List[str]) -> List[Tuple[int, float]]:
        """
        Rank a list of contents against a query.
        
        Args:
            query: The search query
            contents: List of text contents (documents)
            
        Returns:
            List of (original_index, score) tuples, sorted by score descending
        """
        if not contents:
            return []
            
        if not self._initialized:
            if not self.initialize():
                # Return original order with default score
                return [(i, 0.0) for i in range(len(contents))]
        
        # Prepare pairs
        pairs = [[query, content[:1000]] for content in contents] # Truncate content specifically for preparation logic
        
        try:
            with torch.no_grad():
                # Tokenize
                inputs = self.tokenizer(
                    pairs, 
                    padding=True, 
                    truncation=True, 
                    return_tensors='pt',
                    max_length=512
                )
                
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                
                # Inference
                scores = self.model(**inputs).logits.squeeze(-1)
                scores = torch.sigmoid(scores)
                scores = scores.cpu().tolist()
                
                # Handle single result case
                if isinstance(scores, float):
                    scores = [scores]
                    
            # Sort indices by score
            scored = list(enumerate(scores))
            scored.sort(key=lambda x: x[1], reverse=True)
            
            return scored
            
        except Exception as e:
            logger.error(f"Reranking failed: {e}")
            return [(i, 0.0) for i in range(len(contents))]
