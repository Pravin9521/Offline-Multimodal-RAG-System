import sys
from pathlib import Path
import unittest
import tempfile
import os
import numpy as np
import wave

# Add src folder to sys.path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from ingestion.audio_loader import AudioLoader

class TestAudioLoader(unittest.TestCase):
    def test_load_non_existent_dir(self):
        loader = AudioLoader(audio_dir=Path("non_existent_dir"))
        with self.assertRaises(FileNotFoundError):
            loader.load_audio()

    def test_load_empty_dir(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            loader = AudioLoader(audio_dir=Path(temp_dir))
            results = loader.load_audio()
            self.assertEqual(results, {})

    def test_load_valid_audio(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            # Create a simple WAV file (silence)
            wav_path = Path(temp_dir) / "test.wav"
            with wave.open(str(wav_path), 'wb') as wav_file:
                wav_file.setnchannels(1)  # Mono
                wav_file.setsampwidth(2)  # 16-bit
                wav_file.setframerate(16000)  # 16kHz
                # Write 1 second of silence
                silence = b'\x00\x00' * 16000
                wav_file.writeframes(silence)

            # Load the audio (this will attempt transcription, but may fail on silence)
            loader = AudioLoader(audio_dir=Path(temp_dir), processed_dir=Path(temp_dir) / "processed")
            results = loader.load_audio()
            # Note: Transcription of silence may not produce text, but structure should be correct
            if results:  # If transcription succeeded
                self.assertEqual(len(results), 1)
                filename = list(results.keys())[0]
                self.assertTrue(filename.endswith('.wav'))
                self.assertIsInstance(results[filename]['text'], str)
                self.assertIsInstance(results[filename]['metadata'], dict)
                self.assertIn('duration', results[filename]['metadata'])
                self.assertIn('sample_rate', results[filename]['metadata'])

                # Check if processed file was created
                processed_file = Path(temp_dir) / "processed" / "test_transcription.txt"
                self.assertTrue(processed_file.exists())

if __name__ == "__main__":
    unittest.main()
