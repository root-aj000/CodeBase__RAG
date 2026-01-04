"""
CodeBERT embedding generator for code semantic search.
Optimized for CPU inference with batching support.
"""

import logging
from typing import List, Optional, Union
import numpy as np
from tqdm import tqdm

from ..config import get_config
from ..parser.chunker import CodeChunk

logger = logging.getLogger(__name__)


class CodeBERTEmbedder:
    """
    Code embedding generator using CodeBERT model.
    
    Optimized for CPU inference with:
    - Batch processing for efficiency
    - Mean pooling for sequence embeddings
    - Progress tracking for large codebases
    """
    
    def __init__(self, config=None):
        """Initialize the embedder with configuration."""
        self.config = config or get_config()
        self.model_name = self.config.embeddings.model_name
        self.model_dir = self.config.embeddings.model_dir
        self.batch_size = self.config.embeddings.batch_size
        self.max_length = self.config.embeddings.max_length
        self.device = self.config.embeddings.device
        
        self.model = None
        self.tokenizer = None
        self._initialized = False
    
    def initialize(self) -> bool:
        """
        Load the model and tokenizer.
        
        Returns:
            True if initialization successful, False otherwise
        """
        if self._initialized:
            return True
        
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer
            
            logger.info(f"Loading model: {self.model_name}")
            
            # Load tokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_name,
                cache_dir=self.model_dir
            )
            
            # Load model
            self.model = AutoModel.from_pretrained(
                self.model_name,
                cache_dir=self.model_dir
            )
            
            # Move to device and set to eval mode
            self.model = self.model.to(self.device)
            self.model.eval()
            
            # Enable inference optimizations
            if hasattr(torch, 'inference_mode'):
                self._inference_context = torch.inference_mode
            else:
                self._inference_context = torch.no_grad
            
            self._initialized = True
            logger.info(f"Model loaded successfully on {self.device}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to initialize embedder: {e}")
            return False
    
    def embed_text(self, text: str) -> Optional[np.ndarray]:
        """
        Generate embedding for a single text.
        
        Args:
            text: Text to embed
            
        Returns:
            Numpy array of embedding or None if failed
        """
        embeddings = self.embed_texts([text])
        if embeddings is not None and len(embeddings) > 0:
            return embeddings[0]
        return None
    
    def embed_texts(self, texts: List[str], show_progress: bool = False) -> Optional[np.ndarray]:
        """
        Generate embeddings for multiple texts with batching.
        
        Args:
            texts: List of texts to embed
            show_progress: Whether to show progress bar
            
        Returns:
            Numpy array of shape (n_texts, embedding_dim) or None if failed
        """
        if not self._initialized:
            if not self.initialize():
                return None
        
        if not texts:
            return np.array([])
        
        import torch
        
        all_embeddings = []
        
        # Process in batches
        iterator = range(0, len(texts), self.batch_size)
        if show_progress:
            iterator = tqdm(iterator, desc="Generating embeddings", unit="batch")
        
        with self._inference_context():
            for i in iterator:
                batch_texts = texts[i:i + self.batch_size]
                
                # Tokenize
                encoded = self.tokenizer(
                    batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                
                # Move to device
                encoded = {k: v.to(self.device) for k, v in encoded.items()}
                
                # Forward pass
                outputs = self.model(**encoded)
                
                # Mean pooling over sequence dimension
                embeddings = self._mean_pooling(
                    outputs.last_hidden_state, 
                    encoded["attention_mask"]
                )
                
                # Normalize embeddings
                embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)
                
                all_embeddings.append(embeddings.cpu().numpy())
        
        return np.vstack(all_embeddings)
    
    def _mean_pooling(self, token_embeddings, attention_mask):
        """Apply mean pooling to token embeddings."""
        import torch
        
        # Expand attention mask
        input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        
        # Sum embeddings where attention mask is 1
        sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, dim=1)
        
        # Sum attention mask
        sum_mask = torch.clamp(input_mask_expanded.sum(dim=1), min=1e-9)
        
        return sum_embeddings / sum_mask
    
    def embed_chunks(
        self, 
        chunks: List[CodeChunk], 
        show_progress: bool = True
    ) -> Optional[List[tuple]]:
        """
        Generate embeddings for code chunks.
        
        Args:
            chunks: List of CodeChunk objects
            show_progress: Whether to show progress bar
            
        Returns:
            List of (chunk, embedding) tuples or None if failed
        """
        if not chunks:
            return []
        
        # Extract content from chunks
        texts = [chunk.full_content for chunk in chunks]
        
        # Generate embeddings
        embeddings = self.embed_texts(texts, show_progress=show_progress)
        
        if embeddings is None:
            return None
        
        # Pair chunks with embeddings
        return list(zip(chunks, embeddings))
    
    def embed_query(self, query: str) -> Optional[np.ndarray]:
        """
        Generate embedding for a search query.
        
        Applies the same preprocessing as documents for consistency.
        
        Args:
            query: Search query text
            
        Returns:
            Query embedding or None if failed
        """
        # Optionally add query prefix for better retrieval
        # Some models benefit from this
        query_text = f"query: {query}"
        
        return self.embed_text(query_text)
    
    @property
    def embedding_dim(self) -> int:
        """Get the embedding dimension."""
        if self._initialized and self.model is not None:
            return self.model.config.hidden_size
        # Default for CodeBERT
        return 768
    
    def cleanup(self) -> None:
        """Free model resources."""
        if self.model is not None:
            del self.model
            self.model = None
        if self.tokenizer is not None:
            del self.tokenizer
            self.tokenizer = None
        self._initialized = False
        
        # Try to free GPU memory if using CUDA
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except:
            pass
        
        logger.info("Embedder resources cleaned up")
