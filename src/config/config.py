"""
Configuration file for Offline Multimodal RAG System.
Defines paths, model names, and system-wide settings.
"""

from pathlib import Path

# === Directories ===
BASE_DIR = Path(__file__).resolve().parent.parent  # Project root
DATA_DIR = BASE_DIR / "data"                       # Where raw data is stored
EMBEDDINGS_DIR = BASE_DIR / "embeddings"          # Where embeddings will be saved
INDEX_DIR = BASE_DIR / "index"                    # FAISS or vector index storage

# === Model Settings ===
TEXT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
IMAGE_EMBEDDING_MODEL = "clip-ViT-B-32"
AUDIO_EMBEDDING_MODEL = "facebook/wav2vec2-base-960h"

# === Retrieval Settings ===
TOP_K = 5   # Number of results to retrieve

# === Other Settings ===
LOG_LEVEL = "INFO"  # Options: DEBUG, INFO, WARNING, ERROR
