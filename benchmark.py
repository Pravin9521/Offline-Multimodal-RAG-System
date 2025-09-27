#!/usr/bin/env python3
"""
Benchmark script for Offline Multimodal RAG System.
Measures ingestion time, retrieval latency, and generation time.
"""

import time
import os
from pathlib import Path
from src.rag.rag_system import RAGSystem
from src.rag.llm_generator import LLMGenerator

def benchmark_ingestion():
    """Benchmark file ingestion times."""
    rag = RAGSystem()
    
    # Sample files (assume data/ has samples)
    pdf_files = ["data/sample.pdf"] if os.path.exists("data/sample.pdf") else []
    docx_files = ["data/sample.docx"] if os.path.exists("data/sample.docx") else []
    image_files = ["data/sample.jpg"] if os.path.exists("data/sample.jpg") else []
    audio_files = ["data/sample.mp3"] if os.path.exists("data/sample.mp3") else []
    
    times = {}
    
    if pdf_files:
        start = time.time()
        rag.ingest_docs(pdf_files)
        times["PDF Ingestion"] = time.time() - start
    
    if docx_files:
        start = time.time()
        rag.ingest_docs(docx_files)
        times["DOCX Ingestion"] = time.time() - start
    
    if image_files:
        start = time.time()
        rag.ingest_images(image_files)
        times["Image Ingestion"] = time.time() - start
    
    if audio_files:
        start = time.time()
        rag.ingest_audio(audio_files)
        times["Audio Ingestion"] = time.time() - start
    
    print("Ingestion Benchmarks:")
    for task, t in times.items():
        print(f"  {task}: {t:.2f}s")
    
    return times

def benchmark_retrieval(num_queries=10):
    """Benchmark retrieval latency."""
    rag = RAGSystem()
    queries = [
        "What is machine learning?",
        "Describe the image.",
        "Summarize the audio.",
        "Key points from document."
    ] * (num_queries // 4 + 1)
    
    times = []
    for query in queries[:num_queries]:
        start = time.time()
        results = rag.query(query, top_k=5)
        latency = time.time() - start
        times.append(latency)
    
    avg_latency = sum(times) / len(times)
    print(f"Retrieval Benchmarks ({num_queries} queries):")
    print(f"  Average Latency: {avg_latency:.3f}s")
    print(f"  Min/Max: {min(times):.3f}s / {max(times):.3f}s")
    
    return avg_latency

def benchmark_generation(num_prompts=5):
    """Benchmark LLM generation time."""
    llm = LLMGenerator()
    prompts = [
        "Explain machine learning in simple terms.",
        "What is RAG?",
        "Describe multimodal AI."
    ] * (num_prompts // 3 + 1)
    
    times = []
    for prompt in prompts[:num_prompts]:
        start = time.time()
        answer = llm.generate_answer(prompt, max_length=100)
        latency = time.time() - start
        times.append(latency)
    
    avg_latency = sum(times) / len(times)
    print(f"Generation Benchmarks ({num_prompts} prompts):")
    print(f"  Average Latency: {avg_latency:.3f}s")
    print(f"  Min/Max: {min(times):.3f}s / {max(times):.3f}s")
    
    return avg_latency

if __name__ == "__main__":
    print("Running Offline Multimodal RAG System Benchmarks...")
    print("=" * 50)
    
    ingestion_times = benchmark_ingestion()
    retrieval_latency = benchmark_retrieval(20)
    generation_latency = benchmark_generation(10)
    
    print("\nSummary:")
    print(f"  Ingestion: {sum(ingestion_times.values()):.2f}s total (if samples present)")
    print(f"  Retrieval: {retrieval_latency:.3f}s avg")
    print(f"  Generation: {generation_latency:.3f}s avg")
    print(f"  End-to-End Query: ~{retrieval_latency + generation_latency:.3f}s")
    
    # Note: Run with sample files in data/ for accurate ingestion benchmarks.
    # Quantization can reduce times by 2-4x on supported hardware.
