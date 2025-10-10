"""
RAG System
Combines document ingestion, embeddings, and retrieval.
"""

import json
from pathlib import Path
import fitz
from src.ingestion import PDFLoader, DocLoader, TxtLoader, ImageLoader, AudioLoader
from src.retrieval.retriever import MultiModalRetriever
from src.rag.llm_generator import LLMGenerator
from config.config import DATA_DIR, PROCESSED_DIR, TOP_K
from src.utils.helpers import logger

class RAGSystem:
    def __init__(self):
        pdf_dir = DATA_DIR / "docs"
        self.loader = PDFLoader(pdf_dir=pdf_dir)     # Loads PDFs
        self.retriever = MultiModalRetriever()  # Handles embeddings and retrieval
        self.generator = LLMGenerator()  # For answer generation

    def ingest_pdfs(self):
        """
        Load PDFs and add to retriever, using cache if available
        """
        processed_pdf_dir = PROCESSED_DIR / "pdf"
        processed_pdf_dir.mkdir(parents=True, exist_ok=True)

        pdf_texts = {}
        pdf_files = list((DATA_DIR / "docs").glob("*.pdf"))
        for pdf_path in pdf_files:
            cache_file = processed_pdf_dir / f"{pdf_path.stem}.json"
            if cache_file.exists():
                # Load from cache
                with open(cache_file, "r") as f:
                    data = json.load(f)
                pdf_texts[data["filename"]] = data["text"]
                logger.info(f"Loaded from cache: {data['filename']}")
            else:
                # Process and cache
                try:
                    doc = fitz.open(pdf_path)
                    text = ""
                    for page in doc:
                        text += page.get_text()
                    pdf_texts[pdf_path.name] = text.strip()
                    data = {"text": text.strip(), "filename": pdf_path.name, "type": "pdf"}
                    with open(cache_file, "w") as f:
                        json.dump(data, f)
                    logger.info(f"Processed and cached PDF: {pdf_path.name}")
                    doc.close()
                except Exception as e:
                    logger.error(f"Error processing {pdf_path.name}: {e}")

        if pdf_texts:
            texts_list = list(pdf_texts.values())
            metadatas = [{"filename": filename, "type": "pdf"} for filename in pdf_texts.keys()]
            self.retriever.add_texts(texts_list, metadatas)
            logger.info(f"Ingested {len(pdf_texts)} PDF documents.")

    def ingest_docs(self):
        """
        Load DOC/DOCX and add to retriever
        """
        processed_doc_dir = PROCESSED_DIR / "doc"
        processed_doc_dir.mkdir(parents=True, exist_ok=True)

        doc_loader = DocLoader()
        doc_texts = doc_loader.load_docs()
        for filename, text in doc_texts.items():
            # Cache processed data
            cache_file = processed_doc_dir / f"{Path(filename).stem}.json"
            data = {"text": text, "filename": filename, "type": "doc"}
            with open(cache_file, "w") as f:
                json.dump(data, f)
            logger.info(f"Cached DOC: {filename}")

        texts_list = list(doc_texts.values())
        metadatas = [{"filename": filename, "type": "doc"} for filename in doc_texts.keys()]
        self.retriever.add_texts(texts_list, metadatas)
        logger.info(f"Ingested {len(doc_texts)} DOC documents.")

    def ingest_txts(self):
        """
        Load TXT and add to retriever
        """
        processed_txt_dir = PROCESSED_DIR / "txt"
        processed_txt_dir.mkdir(parents=True, exist_ok=True)

        txt_loader = TxtLoader()
        txt_texts = txt_loader.load_txts()
        for filename, text in txt_texts.items():
            # Cache processed data
            cache_file = processed_txt_dir / f"{Path(filename).stem}.json"
            data = {"text": text, "filename": filename, "type": "txt"}
            with open(cache_file, "w") as f:
                json.dump(data, f)
            logger.info(f"Cached TXT: {filename}")

        texts_list = list(txt_texts.values())
        metadatas = [{"filename": filename, "type": "txt"} for filename in txt_texts.keys()]
        self.retriever.add_texts(texts_list, metadatas)
        logger.info(f"Ingested {len(txt_texts)} TXT documents.")

    def ingest_images(self):
        """
        Load images, perform OCR, and add to retriever
        """
        image_loader = ImageLoader()
        image_results = image_loader.load_images()
        texts_list = [result['text'] for result in image_results.values()]
        metadatas = [{"filename": filename, "type": "image", "metadata": result['metadata']} for filename, result in image_results.items()]
        self.retriever.add_texts(texts_list, metadatas)
        # Also add images to image index
        image_paths = list(image_results.keys())
        self.retriever.add_images(image_paths, metadatas)
        print(f"Ingested {len(image_results)} images.")

    def ingest_audio(self):
        """
        Load audio, transcribe, and add to retriever
        """
        audio_loader = AudioLoader()
        audio_results = audio_loader.load_audio()
        texts_list = [result['text'] for result in audio_results.values()]
        metadatas = [{"filename": filename, "type": "audio", "metadata": result['metadata']} for filename, result in audio_results.items()]
        self.retriever.add_texts(texts_list, metadatas)
        # Also add audios to audio index
        audio_paths = list(audio_results.keys())
        self.retriever.add_audios(audio_paths, metadatas)
        print(f"Ingested {len(audio_results)} audio files.")

    def query(self, question: str, top_k: int = None):
        """
        Query the RAG system for most relevant documents
        """
        if top_k is None:
            top_k = TOP_K
        results = self.retriever.similarity_search(question, top_k=top_k)
        return results

    def generate_response(self, question: str, top_k: int = None) -> tuple[str, list]:
        """
        Generate a response using retrieved contexts.
        
        Args:
            question: The query question.
            top_k: Number of contexts to use.
        
        Returns:
            (generated_answer, retrieved_results)
        """
        if top_k is None:
            top_k = TOP_K
        
        results = self.query(question, top_k=top_k)
        
        if not results:
            return "No relevant information found to answer your question.", []
        
        # Build prompt with contexts
        contexts = []
        for content, metadata, score in results:
            content_type = metadata.get('type', 'text')
            if content_type == 'image':
                contexts.append(f"[Image {content_type.upper()}]: {content} (from {metadata.get('filename', 'unknown')})")
            elif content_type == 'audio':
                contexts.append(f"[Audio {content_type.upper()}]: {content} (from {metadata.get('filename', 'unknown')})")
            else:
                contexts.append(f"[{content_type.upper()}]: {content} (from {metadata.get('filename', 'unknown')})")
        
        context_str = "\n\n".join(contexts)
        prompt = f"Based on the following contexts, answer the question: {question}\n\nContexts:\n{context_str}\n\nAnswer:"
        
        # Generate answer
        answer = self.generator.generate_answer(prompt, max_length=300)
        
        return answer, results

# === Example Usage ===
if __name__ == "__main__":
    rag = RAGSystem()
    rag.ingest_pdfs()
    question = "What is AI?"
    answers = rag.query(question, top_k=3)
    for content, metadata, score in answers:
        print(f"Content: {content[:100]}..., Type: {metadata.get('type', 'unknown')}, Similarity: {score:.4f}")
