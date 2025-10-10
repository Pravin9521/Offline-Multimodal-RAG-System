"""
Image Embeddings Module
Generates embeddings for images using CLIP.
"""

import numpy as np
import torch
from PIL import Image
from transformers import CLIPProcessor, CLIPModel

from config.config import IMAGE_EMBEDDING_MODEL, QUANTIZATION_ENABLED

class ImageEmbedder:
    def __init__(self, model_name: str = None):
        """
        Initialize the image embedder.

        Args:
            model_name: Name of the CLIP model.
                        Defaults to config.IMAGE_EMBEDDING_MODEL.
        """
        if model_name is None:
            model_name = IMAGE_EMBEDDING_MODEL
        self.model = CLIPModel.from_pretrained(model_name)
        self.processor = CLIPProcessor.from_pretrained(model_name)

        # Apply quantization if enabled
        if QUANTIZATION_ENABLED:
            self.model = torch.quantization.quantize_dynamic(
                self.model, {torch.nn.Linear}, dtype=torch.qint8
            )

    def embed_images(self, image_paths: list[str]) -> np.ndarray:
        """
        Generate embeddings for a list of image paths.

        Args:
            image_paths: List of paths to image files.

        Returns:
            Numpy array of embeddings (shape: [len(image_paths), embedding_dim]).
        """
        if not image_paths:
            return np.array([]).reshape(0, 512)  # CLIP projection dim

        images = []
        for path in image_paths:
            img = Image.open(path).convert("RGB")
            images.append(img)

        inputs = self.processor(images=images, return_tensors="pt")
        with torch.no_grad():
            embeddings = self.model.get_image_features(**inputs)
        return embeddings.numpy()

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """
        Generate embeddings for a list of texts using CLIP text encoder.

        Args:
            texts: List of text strings.

        Returns:
            Numpy array of embeddings (shape: [len(texts), embedding_dim]).
        """
        inputs = self.processor(text=texts, return_tensors="pt", padding=True)
        with torch.no_grad():
            embeddings = self.model.get_text_features(**inputs)
        return embeddings.numpy()
