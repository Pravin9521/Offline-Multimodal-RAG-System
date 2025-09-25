"""
Retriever Module with Chunking and Persistent Embeddings
Finds relevant documents for a query using embeddings.
"""

from typing import List, Tuple
import numpy as np
import os
import pickle
from pathlib import Path
from src.embeddings.text_embeddings import TextEmbeddings

class Retriever:
    def __init__(self, embedding_dim: int = 768, chunk_size: int = 500, persist_dir: Path = Path("data/embeddings")):
        """
        Initialize retriever with embedding model and storage.
        :param embedding_dim: size of embeddings
        :param chunk_size: number of words per chunk
        :param persist_dir: directory to store embeddings
        """
        self.embedder = TextEmbeddings(embedding_dim)
        self.chunk_size = chunk_size
        self.documents = []      # list of text chunks
        self.doc_embeddings = [] # list of embedding vectors
        self.persist_dir = persist_dir
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.embedding_file = self.persist_dir / "doc_embeddings.pkl"

        # Load existing embeddings if available
        if self.embedding_file.exists():
            self._load_embeddings()

    def _chunk_text(self, text: str) -> List[str]:
        """Split text into chunks of approx chunk_size words"""
        words = text.split()
        return [" ".join(words[i:i+self.chunk_size]) for i in range(0, len(words), self.chunk_size)]

    def add_documents(self, texts: List[str]):
        """Add documents to retriever with chunking and save embeddings."""
        chunks = []
        for text in texts:
            chunks.extend(self._chunk_text(text))

        self.documents.extend(chunks)
        new_embeddings = self.embedder.embed_texts(chunks)
        self.doc_embeddings.extend(new_embeddings)

        # Save embeddings
        self._save_embeddings()

    def _cosine_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        if np.linalg.norm(vec1) == 0 or np.linalg.norm(vec2) == 0:
            return 0.0
        return float(np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2)))

    def retrieve(self, query: str, top_k: int = 5) -> List[Tuple[str, float]]:
        """Retrieve top_k most similar document chunks."""
        query_vec = self.embedder.embed_text(query)
        similarities = [self._cosine_similarity(query_vec, doc_vec) for doc_vec in self.doc_embeddings]
        top_indices = np.argsort(similarities)[::-1][:top_k]
        return [(self.documents[i], similarities[i]) for i in top_indices]

    def _save_embeddings(self):
        with open(self.embedding_file, "wb") as f:
            pickle.dump({"documents": self.documents, "doc_embeddings": self.doc_embeddings}, f)

    def _load_embeddings(self):
        with open(self.embedding_file, "rb") as f:
            data = pickle.load(f)
            self.documents = data["documents"]
            self.doc_embeddings = data["doc_embeddings"]

# === Example Usage ===
if __name__ == "__main__":
    docs = ["This is a test document about AI.", "RAG systems combine retrieval and generation.", "Another AI document here."]
    retriever = Retriever()
    retriever.add_documents(docs)

    query = "Tell me about AI and retrieval"
    results = retriever.retrieve(query, top_k=3)
    for text, score in results:
        print(f"Similarity: {score:.4f}, Text: {text[:100]}...")
