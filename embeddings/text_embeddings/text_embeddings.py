"""
Text Embeddings Module
Converts text into embeddings for retrieval and RAG.
"""

from typing import List
import os
import numpy as np

# Optional: Using OpenAI or any embedding provider
# For now, we will use a dummy embedding for testing

class TextEmbeddings:
    def __init__(self, embedding_dim: int = 768):
        """
        Initialize embedding generator
        :param embedding_dim: size of embedding vector
        """
        self.embedding_dim = embedding_dim

    def embed_text(self, text: str) -> np.ndarray:
        """
        Convert single text to vector embedding
        For now, returns a random vector for demo
        """
        # Replace with real embedding model later
        np.random.seed(hash(text) % (2**32))
        return np.random.rand(self.embedding_dim)

    def embed_texts(self, texts: List[str]) -> List[np.ndarray]:
        """
        Convert a list of texts to embeddings
        """
        return [self.embed_text(t) for t in texts]

# === Example Usage ===
if __name__ == "__main__":
    sample_texts = ["Hello world", "This is a test"]
    embedder = TextEmbeddings()
    embeddings = embedder.embed_texts(sample_texts)
    for text, vec in zip(sample_texts, embeddings):
        print(f"Text: {text}, Embedding shape: {vec.shape}")
