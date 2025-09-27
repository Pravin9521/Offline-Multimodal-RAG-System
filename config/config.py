"""
Configuration file for Offline Multimodal RAG System.
Defines paths, model names, and system-wide settings.
"""

from pathlib import Path

# === Directories ===
BASE_DIR = Path(__file__).resolve().parent.parent  # Project root
DATA_DIR = BASE_DIR / "data"                       # Where raw data is stored
PROCESSED_DIR = BASE_DIR / "processed"             # Where processed text/audio is stored
EMBEDDINGS_DIR = BASE_DIR / "embeddings"          # Where embeddings will be saved
INDEX_DIR = BASE_DIR / "index"                    # FAISS or vector index storage

# === Model Settings ===
# Available models for selection
TEXT_EMBEDDING_MODELS = {
    "default": "sentence-transformers/all-MiniLM-L6-v2",
    "large": "sentence-transformers/all-mpnet-base-v2"
}
IMAGE_EMBEDDING_MODELS = {
    "default": "openai/clip-vit-base-patch32",
    "large": "openai/clip-vit-large-patch14"
}
AUDIO_EMBEDDING_MODELS = {
    "default": "facebook/wav2vec2-base-960h",
    "large": "facebook/wav2vec2-large-960h"
}
LLM_MODELS = {
    "default": "gpt2",
    "medium": "gpt2-medium"
}

# Current model choices (can be changed at runtime)
EMBEDDING_MODEL_CHOICES = {
    "text": "default",
    "image": "default",
    "audio": "default",
    "llm": "default"
}

# Legacy single model vars (for backward compatibility)
TEXT_EMBEDDING_MODEL = TEXT_EMBEDDING_MODELS[EMBEDDING_MODEL_CHOICES["text"]]
IMAGE_EMBEDDING_MODEL = IMAGE_EMBEDDING_MODELS[EMBEDDING_MODEL_CHOICES["image"]]
AUDIO_EMBEDDING_MODEL = AUDIO_EMBEDDING_MODELS[EMBEDDING_MODEL_CHOICES["audio"]]
LLM_MODEL = LLM_MODELS[EMBEDDING_MODEL_CHOICES["llm"]]

# === Retrieval Settings ===
TOP_K = 5   # Number of results to retrieve

# === Upload Settings ===
BATCH_SIZE = 10  # Max files per upload
FILE_SIZE_LIMITS = {
    'pdf': 50 * 1024 * 1024,    # 50MB
    'doc': 50 * 1024 * 1024,    # 50MB
    'docx': 50 * 1024 * 1024,   # 50MB
    'txt': 10 * 1024 * 1024,    # 10MB
    'jpg': 10 * 1024 * 1024,    # 10MB
    'jpeg': 10 * 1024 * 1024,   # 10MB
    'png': 10 * 1024 * 1024,    # 10MB
    'mp3': 100 * 1024 * 1024,   # 100MB
    'wav': 100 * 1024 * 1024,   # 100MB
    'flac': 100 * 1024 * 1024,  # 100MB
}  # File size limits in bytes

# === Other Settings ===
LOG_LEVEL = "INFO"  # Options: DEBUG, INFO, WARNING, ERROR

# === Optimization Settings ===
QUANTIZATION_ENABLED = False  # Enable model quantization for faster inference (CPU/GPU)
