"""
Audio Loader
Loads audio files, transcribes them to text using Whisper, and extracts metadata.
"""

from pathlib import Path
import whisper
import librosa
import json

from config.config import DATA_DIR, PROCESSED_DIR

class AudioLoader:
    def __init__(self, audio_dir: Path = None, processed_dir: Path = None):
        """
        Initialize the Audio loader.

        Args:
            audio_dir: Path to the directory containing audio files.
                       Defaults to config.DATA_DIR / "audio".
            processed_dir: Path to save processed transcription text.
                           Defaults to config.PROCESSED_DIR / "audio_text".
        """
        if audio_dir is None:
            self.audio_dir = DATA_DIR / "audio"
        else:
            self.audio_dir = audio_dir

        if processed_dir is None:
            self.processed_dir = PROCESSED_DIR / "audio_text"
        else:
            self.processed_dir = processed_dir

        self.processed_dir.mkdir(parents=True, exist_ok=True)

        # Load Whisper model (base model for offline use)
        self.model = whisper.load_model("base")

    def load_audio(self) -> dict[str, dict]:
        """
        Load all audio files from the directory, transcribe, and extract metadata.

        Returns:
            Dictionary mapping filename to dict with 'text' and 'metadata'.

        Raises:
            FileNotFoundError: If the audio directory does not exist.
        """
        if not self.audio_dir.exists():
            raise FileNotFoundError(f"Audio directory not found: {self.audio_dir}")

        audio_files = list(self.audio_dir.glob("*.mp3")) + list(self.audio_dir.glob("*.wav")) + list(self.audio_dir.glob("*.flac"))
        if not audio_files:
            print(f"No audio files found in {self.audio_dir}")
            return {}

        results = {}
        for audio_path in audio_files:
            try:
                # Transcribe using Whisper
                result = self.model.transcribe(str(audio_path))
                text = result["text"]

                # Extract metadata using librosa
                y, sr = librosa.load(audio_path, sr=None)
                duration = librosa.get_duration(y=y, sr=sr)
                metadata = {
                    'duration': duration,
                    'sample_rate': sr,
                    'channels': 1 if y.ndim == 1 else y.shape[0]
                }

                # Save processed text
                text_file = self.processed_dir / f"{audio_path.stem}_transcription.txt"
                with open(text_file, 'w', encoding='utf-8') as f:
                    f.write(text.strip())

                results[audio_path.name] = {
                    'text': text.strip(),
                    'metadata': metadata
                }

                print(f"Loaded and transcribed: {audio_path.name}")
            except Exception as e:
                print(f"Error loading {audio_path.name}: {e}")

        return results
