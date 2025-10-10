"""
Audio Embeddings Module
Generates embeddings for audio using Wav2Vec2.
"""

import numpy as np
import torch
import librosa
from transformers import Wav2Vec2Processor, Wav2Vec2Model

from config.config import AUDIO_EMBEDDING_MODEL, QUANTIZATION_ENABLED

class AudioEmbedder:
    def __init__(self, model_name: str = None):
        """
        Initialize the audio embedder.

        Args:
            model_name: Name of the Wav2Vec2 model.
                        Defaults to config.AUDIO_EMBEDDING_MODEL.
        """
        if model_name is None:
            model_name = AUDIO_EMBEDDING_MODEL
        self.processor = Wav2Vec2Processor.from_pretrained(model_name)
        self.model = Wav2Vec2Model.from_pretrained(model_name)

        # Apply quantization if enabled
        if QUANTIZATION_ENABLED:
            self.model = torch.quantization.quantize_dynamic(
                self.model, {torch.nn.Linear}, dtype=torch.qint8
            )

    def embed_audio(self, audio_paths: list[str]) -> np.ndarray:
        """
        Generate embeddings for a list of audio paths.

        Args:
            audio_paths: List of paths to audio files.

        Returns:
            Numpy array of embeddings (shape: [len(audio_paths), embedding_dim]).
        """
        if not audio_paths:
            return np.array([]).reshape(0, 768)  # Wav2Vec2 hidden size

        embeddings = []
        for path in audio_paths:
            # Load audio
            audio, sr = librosa.load(path, sr=16000)  # Wav2Vec2 expects 16kHz

            # Process
            inputs = self.processor(audio, sampling_rate=16000, return_tensors="pt", padding=True)

            with torch.no_grad():
                outputs = self.model(**inputs)
                # Use mean pooling of the last hidden state
                emb = outputs.last_hidden_state.mean(dim=1).squeeze().numpy()
                embeddings.append(emb)

        return np.array(embeddings)
