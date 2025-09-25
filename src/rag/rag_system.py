"""
RAG System
Combines document ingestion, embeddings, and retrieval.
"""

from pathlib import Path
from src.ingestion.pdf_doc_loader import PDFLoader
from src.retrieval.retriever import Retriever

class RAGSystem:
    def __init__(self):
        self.loader = PDFLoader()     # Loads PDFs
        self.retriever = Retriever()  # Handles embeddings and retrieval

    def ingest_pdfs(self):
        """
        Load PDFs and add to retriever
        """
        pdf_texts = self.loader.load_pdfs()
        self.retriever.add_texts(list(pdf_texts.values()))
        print(f"Ingested {len(pdf_texts)} PDF documents.")

    def query(self, question: str, top_k: int = 5):
        """
        Query the RAG system for most relevant documents
        """
        results = self.retriever.similarity_search(question, top_k=top_k)
        return results

# === Example Usage ===
if __name__ == "__main__":
    rag = RAGSystem()
    rag.ingest_pdfs()
    question = "What is AI?"
    answers = rag.query(question, top_k=3)
    for text, score in answers:
        print(f"Text: {text[:100]}..., Similarity: {score:.4f}")
