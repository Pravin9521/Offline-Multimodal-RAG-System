"""
Image Loader
Loads images, performs OCR to extract text, and extracts metadata.
"""

from pathlib import Path
import pytesseract
from PIL import Image
import json

from config.config import DATA_DIR, PROCESSED_DIR

class ImageLoader:
    def __init__(self, image_dir: Path = None, processed_dir: Path = None):
        """
        Initialize the Image loader.

        Args:
            image_dir: Path to the directory containing image files.
                       Defaults to config.DATA_DIR / "images".
            processed_dir: Path to save processed OCR text.
                           Defaults to config.PROCESSED_DIR / "ocr".
        """
        if image_dir is None:
            self.image_dir = DATA_DIR / "images"
        else:
            self.image_dir = image_dir

        if processed_dir is None:
            self.processed_dir = PROCESSED_DIR / "ocr"
        else:
            self.processed_dir = processed_dir

        self.processed_dir.mkdir(parents=True, exist_ok=True)

    def load_images(self) -> dict[str, dict]:
        """
        Load all image files from the directory, perform OCR, and extract metadata.

        Returns:
            Dictionary mapping filename to dict with 'text' and 'metadata'.

        Raises:
            FileNotFoundError: If the image directory does not exist.
        """
        if not self.image_dir.exists():
            raise FileNotFoundError(f"Image directory not found: {self.image_dir}")

        image_files = list(self.image_dir.glob("*.jpg")) + list(self.image_dir.glob("*.jpeg")) + list(self.image_dir.glob("*.png"))
        if not image_files:
            print(f"No image files found in {self.image_dir}")
            return {}

        results = {}
        for image_path in image_files:
            try:
                # Open image
                img = Image.open(image_path)

                # Perform OCR
                text = pytesseract.image_to_string(img)

                # Extract metadata (EXIF)
                metadata = {}
                if hasattr(img, '_getexif') and img._getexif() is not None:
                    exif = img._getexif()
                    metadata = {str(k): str(v) for k, v in exif.items()}

                # Save processed text
                text_file = self.processed_dir / f"{image_path.stem}_ocr.txt"
                with open(text_file, 'w', encoding='utf-8') as f:
                    f.write(text.strip())

                results[image_path.name] = {
                    'text': text.strip(),
                    'metadata': metadata
                }

                print(f"Loaded and OCR'd: {image_path.name}")
            except Exception as e:
                print(f"Error loading {image_path.name}: {e}")

        return results
