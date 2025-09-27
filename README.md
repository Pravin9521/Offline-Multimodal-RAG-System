# Offline Multimodal RAG System

An offline Retrieval-Augmented Generation (RAG) system that supports text (PDF/DOCX), images (with OCR), and audio (with transcription) files. Uses local models for embedding, retrieval, and generation without internet dependency after setup.

## Features

- **Multimodal Ingestion**: Process PDFs, DOCX, images (JPEG/PNG via OCR), and audio (MP3/WAV via Whisper transcription).
- **Vector Embeddings**: Separate FAISS indices for text (Sentence Transformers), images (CLIP), and audio (Wav2Vec2).
- **Retrieval**: Multimodal similarity search with query expansion (LLM-based) and RRF re-ranking.
- **Generation**: Local GPT-2 for answer synthesis from retrieved contexts.
- **Web Interface**: Flask app for file uploads, model selection, querying, and file previews.
- **Offline Operation**: All models downloaded locally; no API calls.
- **Configurable**: Select embedding models via UI; supports batch processing and logging.

## Setup

### Prerequisites

- Python 3.11+
- Windows/Linux/macOS
- GPU optional (CPU fallback supported)

### Installation

1. **Clone Repository**:

   ```
   git clone <repo-url>
   cd Offline-Multimodal-RAG-System
   ```

2. **Create Virtual Environment**:

   ```
   python -m venv venv
   source venv/bin/activate  # Linux/macOS
   # or
   venv\Scripts\activate  # Windows
   ```

3. **Install Dependencies**:

   ```
   pip install -r requirements.txt
   ```

   Key dependencies:

   - `PyMuPDF`, `python-docx` for documents
   - `pytesseract`, `Pillow` for OCR
   - `openai-whisper` for audio transcription
   - `transformers`, `torch`, `sentence-transformers` for embeddings/LLM
   - `faiss-cpu` for vector search
   - `flask` for web interface

4. **Install Tesseract (for OCR)**:

   - **Windows**: Download from [UB Mannheim](https://github.com/UB-Mannheim/tesseract/wiki) and add to PATH.
   - **Linux**: `sudo apt install tesseract-ocr`
   - **macOS**: `brew install tesseract`

5. **Download Models** (Offline Setup):
   Models are auto-downloaded on first run, but for fully offline:

   - Run `python src/rag/llm_generator.py` (downloads GPT-2)
   - Run ingestion scripts to trigger embedding model downloads:
     - Text: `all-MiniLM-L6-v2`
     - Image: `openai/clip-vit-base-patch32`
     - Audio: `facebook/wav2vec2-base-960h`

   Models saved in `models/` directory.

### Directory Structure

```
Offline-Multimodal-RAG-System/
├── config/          # Configuration (models, paths)
├── data/            # Sample files (PDFs, images, audio)
├── index/           # FAISS indices
├── models/          # Downloaded models
├── processed/       # Extracted texts/transcriptions
├── src/
│   ├── embeddings/  # Embedders (text, image, audio)
│   ├── ingestion/   # Loaders (PDF, image, audio)
│   ├── interface/   # Flask web app and templates
│   ├── rag/         # RAG system and LLM generator
│   └── retrieval/   # MultiModalRetriever
├── tests/           # Unit tests
├── requirements.txt
├── Dockerfile
└── README.md
```

## Usage

### 1. Ingest Files (CLI)

Process files into embeddings:

```python
from src.rag.rag_system import RAGSystem

rag = RAGSystem()

# Ingest documents
rag.ingest_docs(["data/sample.pdf", "data/sample.docx"])

# Ingest images
rag.ingest_images(["data/sample.jpg"])

# Ingest audio
rag.ingest_audio(["data/sample.mp3"])

# Query
results = rag.query("What is machine learning?", top_k=5)
print(results)
```

- Outputs: Embeddings saved to `index/`; processed content to `processed/`.

### 2. Web Interface

1. **Start Server**:

   ```
   python src/interface/app.py
   ```

   Access at `http://localhost:5000`.

2. **Upload Files**:

   - Select up to 10 files (PDF/DOCX/JPG/PNG/MP3/WAV).
   - Choose embedding models from dropdowns (text/image/audio).
   - Upload → Files processed asynchronously with progress bar.

3. **View Files**:

   - Click "View Uploaded Files" to see list with previews (images/audio players).

4. **Query**:
   - Enter query (e.g., "Summarize the document").
   - View retrieved chunks (with metadata: type, filename) and generated answer.
   - Results highlighted for relevance.

### 3. Model Selection

- **Text**: `all-MiniLM-L6-v2` (default, fast) or `all-mpnet-base-v2` (accurate).
- **Image**: `openai/clip-vit-base-patch32` (default).
- **Audio**: `facebook/wav2vec2-base-960h` (default).
- Changes applied on-the-fly; restart for new indices.

### 4. Offline Querying

After ingestion, query without re-uploading:

- Retrieval uses query expansion (LLM synonyms) and RRF re-ranking for better results.
- Generation uses local GPT-2.

## Multimodal Examples

### Example 1: Document + Image Query

- Upload: `report.pdf` (text) + `chart.jpg` (image with OCR).
- Query: "What are the sales figures?"
- Retrieval: Fuses text chunks from PDF and OCR text from image.
- Answer: "Sales increased by 20% in Q3 (from chart and report)."

### Example 2: Audio Transcription + Text

- Upload: `interview.mp3` (transcribed to text) + `notes.txt`.
- Query: "Key points from interview?"
- Retrieval: Searches transcribed audio text + notes.
- Answer: Synthesizes highlights.

### Example 3: Pure Multimodal

- Upload: Image of a cat + audio description.
- Query: "Describe the animal."
- Retrieval: CLIP matches image embedding; Wav2Vec2 transcription for audio.
- Answer: "The image shows a cat; audio describes a furry pet."

## Testing

Run unit tests:

```
python -m pytest tests/ -v
```

- Covers loaders (PDF/DOCX, image OCR, audio transcription).
- Embedders (text, image, audio).
- Covers edge cases (empty dirs, invalid files).

## Performance & Optimization

- **Ingestion Time**: ~1-5s per page/file (CPU); faster with GPU.
- **Retrieval**: <100ms for 1000+ documents.
- **Benchmark Script**: Run `python benchmark.py` for timings.
- **Quantization**: Enable in config for faster inference (reduces model size by 4x).
- **Batch Processing**: Supports multiple files; processes in parallel where possible.

## Troubleshooting

- **Tesseract Not Found**: Ensure in PATH; test with `tesseract --version`.
- **Model Download Fails**: Check internet; models cached in `models/`.
- **Out of Memory**: Use smaller models (e.g., MiniLM); enable quantization.
- **Audio Issues**: Ensure FFmpeg installed for Whisper.
- **Logs**: Check `rag_system.log` for errors (LOG_LEVEL=DEBUG in config).

## Docker Deployment

Build and run:

```
docker build -t multimodal-rag .
docker run -p 5000:5000 multimodal-rag
```

- Includes all dependencies; mounts `./data` for uploads.
- Fully offline after build.

## Contributing

- Fork, PR with tests.
- Follow PEP8; add to TODO.md for new features.

## License

MIT License. See LICENSE for details.

---

For issues, contact [your-email].
