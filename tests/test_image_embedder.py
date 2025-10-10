import sys
from pathlib import Path
import unittest
import tempfile
import numpy as np
from PIL import Image

# Add src folder to sys.path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from embeddings.image_embeddings import ImageEmbedder

class TestImageEmbedder(unittest.TestCase):
    def setUp(self):
        self.model_name = "openai/clip-vit-base-patch32"  # Use a smaller model for testing if needed

    def test_embed_non_existent_image(self):
        embedder = ImageEmbedder(model_name=self.model_name)
        with self.assertRaises(FileNotFoundError):
            embedder.embed_images(["non_existent.jpg"])

    def test_embed_empty_list(self):
        embedder = ImageEmbedder(model_name=self.model_name)
        embeddings = embedder.embed_images([])
        self.assertEqual(embeddings.shape, (0, 512))  # CLIP base dim is 512

    def test_embed_valid_image(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            # Create a simple test image
            img_path = Path(temp_dir) / "test.jpg"
            img = Image.new('RGB', (224, 224), color='red')  # CLIP input size
            img.save(str(img_path))

            embedder = ImageEmbedder(model_name=self.model_name)
            embeddings = embedder.embed_images([str(img_path)])
            self.assertEqual(embeddings.shape, (1, 512))  # One image, 512 dim
            self.assertIsInstance(embeddings, np.ndarray)
            self.assertFalse(np.all(embeddings == 0))  # Not all zeros

    def test_embed_texts(self):
        embedder = ImageEmbedder(model_name=self.model_name)
        texts = ["a photo of a cat", "a dog running"]
        embeddings = embedder.embed_texts(texts)
        self.assertEqual(embeddings.shape, (2, 512))  # Two texts, 512 dim
        self.assertIsInstance(embeddings, np.ndarray)
        self.assertFalse(np.all(embeddings == 0))  # Not all zeros

if __name__ == "__main__":
    unittest.main()
