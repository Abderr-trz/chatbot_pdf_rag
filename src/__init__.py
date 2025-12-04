"""
Package source pour le chatbot RAG PDF.
"""

from .pdf_loader import PDFLoader
from .text_processor import TextProcessor
from .embeddings_manager import EmbeddingsManager
from .vector_store import VectorStore
from .chatbot import RAGChatbot

__all__ = [
    'PDFLoader',
    'TextProcessor',
    'EmbeddingsManager',
    'VectorStore',
    'RAGChatbot'
]

__version__ = '1.0.0'
