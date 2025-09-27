"""
Utility functions for the Offline Multimodal RAG System.
Includes logging setup and other helpers.
"""

import logging
from config.config import LOG_LEVEL

def setup_logging():
    """
    Set up logging configuration based on LOG_LEVEL from config.
    """
    level = getattr(logging, LOG_LEVEL.upper(), logging.INFO)
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(),  # Console output
            logging.FileHandler('rag_system.log', mode='a')  # File output
        ]
    )
    logger = logging.getLogger('rag_system')
    return logger

# Global logger instance
logger = setup_logging()
