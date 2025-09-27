# Use Python 3.11 slim image
FROM python:3.11-slim

# Set working directory
WORKDIR /app

# Install system dependencies for multimodal processing
RUN apt-get update && apt-get install -y \
    tesseract-ocr \
    libtesseract-dev \
    ffmpeg \
    libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first for better caching
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy the application code
COPY . .

# Create necessary directories
RUN mkdir -p \
    data/audio data/docs data/images \
    processed/audio_text processed/ocr processed/text processed/pdf processed/doc processed/txt \
    index \
    embeddings/text_embeddings embeddings/image_embeddings embeddings/audio_embeddings \
    models

# Expose port
EXPOSE 5000

# Run the Flask app
CMD ["python", "src/interface/app.py"]
