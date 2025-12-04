"""
Module pour créer et gérer les embeddings.
"""

from typing import List
from langchain_ollama import OllamaEmbeddings

class EmbeddingsManager:
    """Classe pour gérer la création d'embeddings."""
    
    def __init__(self, model_name: str = "nomic-embed-text"):
        """
        Initialise le gestionnaire d'embeddings avec Ollama.
        
        Args:
            model_name: Nom du modèle Ollama
        """
        self.model_name = model_name
        
        try:
            self.embeddings = OllamaEmbeddings(
                model=model_name,
                base_url="http://localhost:11434"
            )
            self.dimension = 768
            print(f"✅ Embeddings initialisés: {model_name}")
        except Exception as e:
            print(f"❌ Erreur d'initialisation: {e}")
            raise
    
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """
        Crée des embeddings pour une liste de documents.
        
        Args:
            texts: Liste de chunks de texte
            
        Returns:
            Liste de vecteurs embeddings
        """
        if not texts:
            return []
        
        try:
            prefixed_texts = [f"search_document: {text}" for text in texts]
            embeddings = self.embeddings.embed_documents(prefixed_texts)
            return embeddings
        except Exception as e:
            print(f"❌ Erreur lors de la génération d'embeddings: {e}")
            return []
    
    def embed_query(self, text: str) -> List[float]:
        """
        Crée un embedding pour une requête utilisateur.
        
        Args:
            text: Question de l'utilisateur
            
        Returns:
            Vecteur embedding de la requête
        """
        if not text or not text.strip():
            raise ValueError("La requête ne peut pas être vide")
        
        try:
            prefixed_text = f"search_query: {text}"
            embedding = self.embeddings.embed_query(prefixed_text)
            return embedding
        except Exception as e:
            print(f"❌ Erreur lors de l'embedding de la requête: {e}")
            raise
