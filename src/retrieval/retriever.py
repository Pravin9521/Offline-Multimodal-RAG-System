"""
Multimodal Retrieval Module
Handles vector storage and similarity search for text, image, audio using FAISS.
"""

import os
import pickle
from pathlib import Path
import numpy as np
import faiss

from src.embeddings import TextEmbedder, ImageEmbedder, AudioEmbedder
from src.rag.llm_generator import LLMGenerator
from config.config import INDEX_DIR, TOP_K, TEXT_EMBEDDING_MODELS, IMAGE_EMBEDDING_MODELS, AUDIO_EMBEDDING_MODELS, EMBEDDING_MODEL_CHOICES

class MultiModalRetriever:
    def __init__(self, text_embedder: TextEmbedder = None, image_embedder = None, audio_embedder = None, index_dir: Path = None):
        """
        Initialize the multimodal retriever with separate indices for text, image, audio.
        
        Args:
            text_embedder: TextEmbedder instance.
            image_embedder: ImageEmbedder instance.
            audio_embedder: AudioEmbedder instance.
            index_dir: Directory to save/load FAISS indices. Defaults to config.INDEX_DIR.
        """
        if text_embedder is None:
            text_model = TEXT_EMBEDDING_MODELS[EMBEDDING_MODEL_CHOICES["text"]]
            text_embedder = TextEmbedder(model_name=text_model)
        self.text_embedder = text_embedder

        if image_embedder is None:
            from src.embeddings import ImageEmbedder
            image_model = IMAGE_EMBEDDING_MODELS[EMBEDDING_MODEL_CHOICES["image"]]
            image_embedder = ImageEmbedder(model_name=image_model)
        self.image_embedder = image_embedder

        if audio_embedder is None:
            from src.embeddings import AudioEmbedder
            audio_model = AUDIO_EMBEDDING_MODELS[EMBEDDING_MODEL_CHOICES["audio"]]
            audio_embedder = AudioEmbedder(model_name=audio_model)
        self.audio_embedder = audio_embedder

        if index_dir is None:
            index_dir = INDEX_DIR
        self.index_dir = index_dir

        # Separate indices and data
        self.text_index = None
        self.image_index = None
        self.audio_index = None
        self.texts = []
        self.images = []  # list of image paths or embeddings
        self.audios = []  # list of audio paths or embeddings
        self.text_metadatas = []
        self.image_metadatas = []
        self.audio_metadatas = []

        # Load existing indices
        self._load_indices()

    def add_texts(self, texts: list[str], metadatas: list[dict] = None):
        """
        Add texts to the text index.
        """
        if metadatas is None:
            metadatas = [{}] * len(texts)

        embeddings = self.text_embedder.embed_texts(texts)

        if self.text_index is None:
            dim = embeddings.shape[1]
            self.text_index = faiss.IndexFlatIP(dim)

        faiss.normalize_L2(embeddings)
        self.text_index.add(embeddings)
        self.texts.extend(texts)
        self.text_metadatas.extend(metadatas)

        self._save_indices()

    def add_images(self, image_paths: list[str], metadatas: list[dict] = None):
        """
        Add images to the image index.
        """
        if metadatas is None:
            metadatas = [{}] * len(image_paths)

        embeddings = self.image_embedder.embed_images(image_paths)

        if self.image_index is None:
            dim = embeddings.shape[1]
            self.image_index = faiss.IndexFlatIP(dim)

        faiss.normalize_L2(embeddings)
        self.image_index.add(embeddings)
        self.images.extend(image_paths)
        self.image_metadatas.extend(metadatas)

        self._save_indices()

    def add_audios(self, audio_paths: list[str], metadatas: list[dict] = None):
        """
        Add audios to the audio index.
        """
        if metadatas is None:
            metadatas = [{}] * len(audio_paths)

        embeddings = self.audio_embedder.embed_audios(audio_paths)

        if self.audio_index is None:
            dim = embeddings.shape[1]
            self.audio_index = faiss.IndexFlatIP(dim)

        faiss.normalize_L2(embeddings)
        self.audio_index.add(embeddings)
        self.audios.extend(audio_paths)
        self.audio_metadatas.extend(metadatas)

        self._save_indices()

    def similarity_search(self, query: str, top_k: int = None, expand: bool = True) -> list[tuple[str, dict, float]]:
        """
        Search across all modalities and return fused results with optional query expansion and RRF re-ranking.
        
        Returns:
            List of (content, metadata, score) tuples.
        """
        if top_k is None:
            top_k = TOP_K

        if expand:
            # Perform searches with original and expanded queries
            original_results = self._perform_search(query, top_k * 2)  # Get more for fusion
            expanded_query = self.expand_query(query)
            expanded_results = self._perform_search(expanded_query, top_k * 2)

            # Fuse with RRF
            fused_results = self._rrf_fusion([original_results, expanded_results], top_k, k=60)
            return fused_results
        else:
            # Single search without expansion
            return self._perform_search(query, top_k)

    def expand_query(self, query: str) -> str:
        """
        Expand the query using LLM to generate related terms.

        Args:
            query: Original query string.

        Returns:
            Expanded query string.
        """
        llm = LLMGenerator()
        prompt = f"Expand the following query with related keywords and synonyms to improve search results: '{query}'. Provide a comma-separated list of expanded terms."
        expanded = llm.generate_answer(prompt, max_length=100)
        # Simple parsing: assume LLM returns comma-separated
        expanded_terms = [term.strip() for term in expanded.split(',') if term.strip()]
        expanded_query = query + " " + " ".join(expanded_terms)
        return expanded_query

    def _perform_search(self, search_query: str, top_k: int) -> list[tuple[str, dict, float]]:
        """
        Perform multi-modal search with a given query and return sorted results by score.
        
        Args:
            search_query: The query to search with.
            top_k: Number of results to return per search.
            
        Returns:
            List of (content, metadata, score) sorted by score descending.
        """
        results = []

        # Search text index
        if self.text_index and self.text_index.ntotal > 0:
            query_emb = self.text_embedder.embed_texts([search_query])
            faiss.normalize_L2(query_emb)
            scores, indices = self.text_index.search(query_emb, top_k)
            for score, idx in zip(scores[0], indices[0]):
                if idx != -1:
                    # Add type to metadata if not present
                    meta = self.text_metadatas[idx].copy()
                    if 'type' not in meta:
                        meta['type'] = 'text'
                    results.append((self.texts[idx], meta, float(score)))

        # Search image index using text query (CLIP can handle text)
        if self.image_index and self.image_index.ntotal > 0:
            query_emb = self.image_embedder.embed_texts([search_query])  # Assuming CLIP has text embedding
            faiss.normalize_L2(query_emb)
            scores, indices = self.image_index.search(query_emb, top_k)
            for score, idx in zip(scores[0], indices[0]):
                if idx != -1:
                    # Add type to metadata if not present
                    meta = self.image_metadatas[idx].copy()
                    if 'type' not in meta:
                        meta['type'] = 'image'
                    results.append((f"Image: {self.images[idx]}", meta, float(score)))

        # For audio, since Wav2Vec2 is audio-only, we can't directly query with text.
        # For now, skip or use transcription if available in metadata
        # TODO: Implement audio query if needed

        # Sort by score descending
        results.sort(key=lambda x: x[2], reverse=True)
        return results[:top_k]

    def _rrf_fusion(self, result_lists: list[list[tuple[str, dict, float]]], top_k: int, k: int = 60) -> list[tuple[str, dict, float]]:
        """
        Fuse multiple ranked lists using Reciprocal Rank Fusion (RRF).
        
        Args:
            result_lists: List of result lists, each containing (content, metadata, score).
            top_k: Number of results to return.
            k: RRF parameter, typically 60.
            
        Returns:
            Fused results sorted by RRF score descending.
        """
        from collections import defaultdict
        
        rrf_scores = defaultdict(float)
        item_map = {}
        
        for result_list in result_lists:
            for rank, (content, metadata, score) in enumerate(result_list):
                # Create unique key from filename and type
                filename = metadata.get('filename', 'unknown')
                item_type = metadata.get('type', 'unknown')
                key = f"{filename}_{item_type}"
                
                # RRF score: 1 / (k + rank)
                rrf_scores[key] += 1 / (k + rank)
                
                # Store the item details (use the first occurrence)
                if key not in item_map:
                    item_map[key] = (content, metadata, score)
        
        # Sort by RRF score descending
        sorted_keys = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)
        
        # Return top_k with RRF score as the new score
        fused_results = []
        for key in sorted_keys[:top_k]:
            content, metadata, _ = item_map[key]
            fused_results.append((content, metadata, rrf_scores[key]))
        
        return fused_results

    def _save_indices(self):
        """Save all indices and metadata."""
        os.makedirs(self.index_dir, exist_ok=True)

        if self.text_index:
            faiss.write_index(self.text_index, str(self.index_dir / "text_index"))
            with open(self.index_dir / "text_data.pkl", "wb") as f:
                pickle.dump((self.texts, self.text_metadatas), f)

        if self.image_index:
            faiss.write_index(self.image_index, str(self.index_dir / "image_index"))
            with open(self.index_dir / "image_data.pkl", "wb") as f:
                pickle.dump((self.images, self.image_metadatas), f)

        if self.audio_index:
            faiss.write_index(self.audio_index, str(self.index_dir / "audio_index"))
            with open(self.index_dir / "audio_data.pkl", "wb") as f:
                pickle.dump((self.audios, self.audio_metadatas), f)

    def _load_indices(self):
        """Load all indices and metadata."""
        text_index_path = self.index_dir / "text_index"
        if text_index_path.exists():
            self.text_index = faiss.read_index(str(text_index_path))
            data_path = self.index_dir / "text_data.pkl"
            if data_path.exists():
                with open(data_path, "rb") as f:
                    self.texts, self.text_metadatas = pickle.load(f)

        image_index_path = self.index_dir / "image_index"
        if image_index_path.exists():
            self.image_index = faiss.read_index(str(image_index_path))
            data_path = self.index_dir / "image_data.pkl"
            if data_path.exists():
                with open(data_path, "rb") as f:
                    self.images, self.image_metadatas = pickle.load(f)

        audio_index_path = self.index_dir / "audio_index"
        if audio_index_path.exists():
            self.audio_index = faiss.read_index(str(audio_index_path))
            data_path = self.index_dir / "audio_data.pkl"
            if data_path.exists():
                with open(data_path, "rb") as f:
                    self.audios, self.audio_metadatas = pickle.load(f)
