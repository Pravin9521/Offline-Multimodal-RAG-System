"""
LLM Generator Module
Handles text generation using a local LLM (e.g., GPT2) for answer synthesis.
"""

import torch
from transformers import pipeline
from config.config import LLM_MODEL, QUANTIZATION_ENABLED

class LLMGenerator:
    def __init__(self, model_name: str = None):
        """
        Initialize the LLM generator.

        Args:
            model_name: HuggingFace model name. Defaults to config.LLM_MODEL.
        """
        if model_name is None:
            model_name = LLM_MODEL
        self.generator = pipeline("text-generation", model=model_name, device=-1)  # CPU for offline

        # Apply quantization if enabled
        if QUANTIZATION_ENABLED:
            # Quantize the model for faster inference
            model = self.generator.model
            model = torch.quantization.quantize_dynamic(
                model, {torch.nn.Linear}, dtype=torch.qint8
            )
            self.generator.model = model

    def generate_answer(self, prompt: str, max_length: int = 200) -> str:
        """
        Generate an answer based on the prompt.
        
        Args:
            prompt: Input prompt with contexts and question.
            max_length: Max tokens for generation.
        
        Returns:
            Generated answer string.
        """
        try:
            outputs = self.generator(prompt, max_length=max_length, num_return_sequences=1, do_sample=True, temperature=0.7)
            answer = outputs[0]["generated_text"]
            # Remove the prompt from the answer
            if answer.startswith(prompt):
                answer = answer[len(prompt):].strip()
            return answer
        except Exception as e:
            return f"Error generating answer: {str(e)}"
