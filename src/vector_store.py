"""
Module pour gérer la base de données vectorielle.
"""

from typing import List, Dict, Tuple
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document

class VectorStore:
    """Classe pour gérer le stockage et la recherche vectorielle."""
    
    def __init__(
        self, 
        embeddings_manager,
        collection_name: str = "pdf_documents",
        persist_directory: str = "./vectorstore"
    ):
        self.embeddings_manager = embeddings_manager
        self.collection_name = collection_name
        self.persist_directory = persist_directory
        self.vectorstore = None
        
        print(f"📦 Vector Store: {collection_name}")
    
    def create_from_texts(
        self, 
        texts: List[str], 
        metadatas: List[dict] = None
    ):
        print(f"🔄 Création de la vector store avec {len(texts)} documents...")
        
        documents = [
            Document(page_content=text, metadata=meta or {})
            for text, meta in zip(texts, metadatas or [{}] * len(texts))
        ]
        
        try:
            self.vectorstore = Chroma.from_documents(
                documents=documents,
                embedding=self.embeddings_manager.embeddings,
                collection_name=self.collection_name,
                persist_directory=self.persist_directory
            )
            
            print(f"✅ Vector store créée ({len(texts)} chunks)")
        except Exception as e:
            print(f"❌ Erreur lors de la création: {e}")
            raise
    
    def load_existing(self):
        try:
            self.vectorstore = Chroma(
                collection_name=self.collection_name,
                embedding_function=self.embeddings_manager.embeddings,
                persist_directory=self.persist_directory
            )
            
            print(f"✅ Vector store chargée")
            
        except Exception as e:
            print(f"❌ Erreur lors du chargement: {e}")
            raise
    
    def similarity_search(
        self, 
        query: str, 
        k: int = 4,
        filter_metadata: Dict = None
    ) -> List[Tuple[Document, float]]:
        if self.vectorstore is None:
            raise ValueError("Vector store non initialisée")
        
        try:
            results = self.vectorstore.similarity_search_with_score(
                query=query,
                k=k,
                filter=filter_metadata
            )
            
            results_sorted = sorted(results, key=lambda x: x[1], reverse=True)
            return results_sorted
        except Exception as e:
            print(f"❌ Erreur lors de la recherche: {e}")
            return []
    
    def add_documents(
        self, 
        texts: List[str], 
        metadatas: List[dict] = None
    ):
        if self.vectorstore is None:
            raise ValueError("Vector store non initialisée")
        
        documents = [
            Document(page_content=text, metadata=meta or {})
            for text, meta in zip(texts, metadatas or [{}] * len(texts))
        ]
        
        try:
            self.vectorstore.add_documents(documents)
            print(f"✅ {len(texts)} nouveaux documents ajoutés")
        except Exception as e:
            print(f"❌ Erreur lors de l'ajout: {e}")
            raise
    
    def delete_collection(self):
        if self.vectorstore:
            self.vectorstore.delete_collection()
            print(f"🗑️ Collection {self.collection_name} supprimée")
