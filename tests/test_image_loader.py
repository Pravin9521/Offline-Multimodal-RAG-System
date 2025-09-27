import sys
from pathlib import Path
import unittest
import tempfile
import os
from PIL import Image, ImageDraw, ImageFont
import pytesseract

# Add src folder to sys.path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from ingestion.image_loader import ImageLoader

class TestImageLoader(unittest.TestCase):
    def setUp(self):
        try:
            pytesseract.get_tesseract_version()
            self.tesseract_available = True
        except Exception:
            self.tesseract_available = False

    def test_load_non_existent_dir(self):
        loader = ImageLoader(image_dir=Path("non_existent_dir"))
        with self.assertRaises(FileNotFoundError):
            loader.load_images()

    def test_load_empty_dir(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            loader = ImageLoader(image_dir=Path(temp_dir))
            results = loader.load_images()
            self.assertEqual(results, {})

    def test_load_valid_image(self):
        if not self.tesseract_available:
            self.skipTest("Tesseract not available")
        with tempfile.TemporaryDirectory() as temp_dir:
            # Create a simple test image with text
            img_path = Path(temp_dir) / "test.png"
            img = Image.new('RGB', (200, 100), color='white')
            draw = ImageDraw.Draw(img)
            # Use default font
            draw.text((10, 30), "Test OCR text", fill='black')
            img.save(str(img_path))

            # Load the image
            loader = ImageLoader(image_dir=Path(temp_dir), processed_dir=Path(temp_dir) / "processed")
            results = loader.load_images()
            self.assertEqual(len(results), 1)
            filename = list(results.keys())[0]
            self.assertTrue(filename.endswith('.png'))
            self.assertIn("Test OCR text", results[filename]['text'])
            self.assertIsInstance(results[filename]['metadata'], dict)

            # Check if processed file was created
            processed_file = Path(temp_dir) / "processed" / "test_ocr.txt"
            self.assertTrue(processed_file.exists())

if __name__ == "__main__":
    unittest.main()
