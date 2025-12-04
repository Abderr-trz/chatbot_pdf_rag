"""
Module pour le reranking des résultats de recherche.
Utilise BM25 pour un reranking hybride (dense + sparse).
"""

from typing import List, Tuple, Dict
from rank_bm25 import BM25Okapi
from langchain_core.documents import Document
import numpy as np

class HybridReranker:
    """Classe pour reranker les résultats avec BM25 + embeddings."""

    def __init__(self, alpha: float = 0.5):
        """
        Initialise le reranker.
        
        Args:
            alpha: Poids du score dense (1-alpha pour BM25)
        """
        self.alpha = alpha

    def rerank(
        self, 
        query: str,
        documents_with_scores: List[Tuple[Document, float]],
        top_k: int = None
    ) -> List[Tuple[Document, float]]:
        """
        Rerank les documents avec score hybride.
        
        Args:
            query: Requête utilisateur
            documents_with_scores: Liste de (Document, dense_score)
            top_k: Nombre de documents à retourner
            
        Returns:
            Liste rerankée de (Document, hybrid_score)
        """
        if not documents_with_scores:
            return []

        documents = [doc for doc, _ in documents_with_scores]
        dense_scores = np.array([score for _, score in documents_with_scores])

        # Normaliser scores denses (0-1)
        if dense_scores.max() > 0:
            dense_scores_norm = (dense_scores - dense_scores.min()) / (dense_scores.max() - dense_scores.min() + 1e-10)
        else:
            dense_scores_norm = dense_scores

        # Calculer scores BM25 on the fly pour le sous-ensemble de documents
        doc_texts = [doc.page_content for doc in documents]
        tokenized_corpus = [doc.lower().split() for doc in doc_texts]
        
        if not tokenized_corpus or not any(tokenized_corpus):
            # Retourne les scores originaux si le corpus est vide
            reranked = list(zip(documents, dense_scores_norm))
            reranked.sort(key=lambda x: x[1], reverse=True)
            if top_k:
                reranked = reranked[:top_k]
            return reranked

        bm25 = BM25Okapi(tokenized_corpus)
        query_tokens = query.lower().split()
        bm25_scores = bm25.get_scores(query_tokens)
        
        # Normaliser scores BM25 (0-1)
        if bm25_scores.max() > 0:
            bm25_scores_norm = (bm25_scores - bm25_scores.min()) / (bm25_scores.max() - bm25_scores.min() + 1e-10)
        else:
            bm25_scores_norm = bm25_scores
        
        # Score hybride
        hybrid_scores = self.alpha * dense_scores_norm + (1 - self.alpha) * bm25_scores_norm
        
        # Créer liste avec scores hybrides et trier
        reranked = list(zip(documents, hybrid_scores))
        reranked.sort(key=lambda x: x[1], reverse=True)
        
        if top_k:
            reranked = reranked[:top_k]
        
        return reranked
    
    def explain_scores(
        self,
        query: str,
        document: Document,
        dense_score: float
    ) -> Dict:
        """
        Explique les scores de reranking pour un document.
        NOTE: BM25 score is not calculated here for performance.
        
        Returns:
            Dictionnaire avec détails des scores
        """
        return {
            "dense_score": float(dense_score),
            "bm25_score": 0.0,
            "hybrid_score": float(dense_score),
            "alpha": self.alpha
        }


class SemanticReranker:
    """Reranker basé uniquement sur la sémantique (cross-encoder)."""
    
    def __init__(self):
        """Initialise le reranker sémantique."""
        # Placeholder pour futur cross-encoder model
        pass
    
    def rerank(
        self,
        query: str,
        documents_with_scores: List[Tuple[Document, float]],
        top_k: int = None
    ) -> List[Tuple[Document, float]]:
        """
        Rerank avec cross-encoder (à implémenter).
        Pour l'instant retourne l'ordre original.
        """
        if top_k:
            return documents_with_scores[:top_k]
        return documents_with_scores
