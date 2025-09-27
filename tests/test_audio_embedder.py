import sys
from pathlib import Path
import unittest
import tempfile
import numpy as np
import wave

# Add src folder to sys.path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from embeddings.audio_embeddings import AudioEmbedder

class TestAudioEmbedder(unittest.TestCase):
    def setUp(self):
        self.model_name = "facebook/wav2vec2-base-960h"  # Use the configured model

    def test_embed_non_existent_audio(self):
        embedder = AudioEmbedder(model_name=self.model_name)
        with self.assertRaises(FileNotFoundError):
            embedder.embed_audio(["non_existent.wav"])

    def test_embed_empty_list(self):
        embedder = AudioEmbedder(model_name=self.model_name)
        embeddings = embedder.embed_audio([])
        self.assertEqual(embeddings.shape, (0, 768))  # Wav2Vec2 base hidden size

    def test_embed_valid_audio(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            # Create a simple WAV file with some audio data
            wav_path = Path(temp_dir) / "test.wav"
            with wave.open(str(wav_path), 'wb') as wav_file:
                wav_file.setnchannels(1)  # Mono
                wav_file.setsampwidth(2)  # 16-bit
                wav_file.setframerate(16000)  # 16kHz
                # Create a simple sine wave
                duration = 1.0  # 1 second
                frequency = 440  # A4 note
                samples = np.sin(2 * np.pi * frequency * np.linspace(0, duration, int(16000 * duration)))
                samples = (samples * 32767).astype(np.int16)  # Convert to 16-bit
                wav_file.writeframes(samples.tobytes())

            embedder = AudioEmbedder(model_name=self.model_name)
            embeddings = embedder.embed_audio([str(wav_path)])
            self.assertEqual(embeddings.shape, (1, 768))  # One audio, 768 dim for base model
            self.assertIsInstance(embeddings, np.ndarray)
            self.assertFalse(np.all(embeddings == 0))  # Not all zeros

if __name__ == "__main__":
    unittest.main()
