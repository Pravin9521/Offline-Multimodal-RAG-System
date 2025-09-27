"""
Text Embeddings Module
Generates embeddings for text using sentence-transformers.
"""

import numpy as np
from sentence_transformers import SentenceTransformer

from config.config import TEXT_EMBEDDING_MODEL, QUANTIZATION_ENABLED

class TextEmbedder:
    def __init__(self, model_name: str = None):
        """
        Initialize the text embedder.

        Args:
            model_name: Name of the sentence-transformers model.
                        Defaults to config.TEXT_EMBEDDING_MODEL.
        """
        if model_name is None:
            model_name = TEXT_EMBEDDING_MODEL
        self.model = SentenceTransformer(model_name)

        # Apply quantization if enabled (for SentenceTransformers, use device='cpu' and optimize)
        if QUANTIZATION_ENABLED:
            # SentenceTransformers doesn't have direct quantization, but we can set to CPU and use half precision if available
            self.model.to('cpu')

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """
        Generate embeddings for a list of texts.
        
        Args:
            texts: List of text strings.
        
        Returns:
            Numpy array of embeddings (shape: [len(texts), embedding_dim]).
        """
        embeddings = self.model.encode(texts, convert_to_numpy=True)
        return embeddings
