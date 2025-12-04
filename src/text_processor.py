"""
Module pour découper le texte en chunks.
"""

from typing import List
from langchain_text_splitters import RecursiveCharacterTextSplitter

class TextProcessor:
    """Classe pour traiter et découper le texte."""
    
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        """
        Initialise le processeur de texte.
        
        Args:
            chunk_size: Taille maximale de chaque chunk
            chunk_overlap: Chevauchement entre chunks
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ".", " ", ""],
            is_separator_regex=False
        )
    
    def split_text(self, text: str) -> List[str]:
        """
        Divise le texte en chunks.
        
        Args:
            text: Texte à diviser
            
        Returns:
            Liste de chunks de texte
        """
        if not text or not text.strip():
            return []
        
        chunks = self.text_splitter.split_text(text)
        
        cleaned_chunks = [
            chunk.strip() 
            for chunk in chunks 
            if len(chunk.strip()) > 50
        ]
        
        return cleaned_chunks
    
    def create_documents_with_metadata(
        self, 
        text: str, 
        metadata: dict
    ) -> List[dict]:
        """
        Crée des documents avec métadonnées.
        
        Args:
            text: Texte source
            metadata: Métadonnées du document
            
        Returns:
            Liste de documents structurés
        """
        chunks = self.split_text(text)
        
        documents = []
        for i, chunk in enumerate(chunks):
            doc = {
                "content": chunk,
                "metadata": {
                    **metadata,
                    "chunk_id": i,
                    "chunk_index": i,
                    "total_chunks": len(chunks),
                    "chunk_size": len(chunk),
                    "chunk_start": text.find(chunk)
                }
            }
            documents.append(doc)
        
        return documents
    
    def get_chunk_statistics(self, text: str) -> dict:
        """
        Analyse statistique du chunking.
        
        Returns:
            Dictionnaire avec statistiques
        """
        chunks = self.split_text(text)
        
        if not chunks:
            return {}
        
        chunk_lengths = [len(chunk) for chunk in chunks]
        
        stats = {
            "total_chunks": len(chunks),
            "avg_chunk_length": sum(chunk_lengths) / len(chunks),
            "min_chunk_length": min(chunk_lengths),
            "max_chunk_length": max(chunk_lengths),
            "total_characters": sum(chunk_lengths)
        }
        
        return stats
