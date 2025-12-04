"""
Module principal du chatbot RAG avec fonctionnalités avancées.
"""

from typing import List, Dict
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document
import time

# Import des composants modulaires
from src.reranker import HybridReranker
from src.response_cache import ResponseCache
from src.conversation_memory import ConversationMemory
from src.analytics import RAGAnalytics

class RAGChatbot:
    """Classe principale du chatbot RAG avec cache, reranking et analytics."""
    
    def __init__(
        self, 
        vector_store,
        model_name: str = "llama3.2",
        temperature: float = 0.3,
        top_k_retrieval: int = 4,
        use_reranker: bool = True,
        use_cache: bool = True,
        use_memory: bool = True,
        use_analytics: bool = True
    ):
        """
        Initialise le chatbot RAG.
        
        Args:
            vector_store: Instance de VectorStore
            model_name: Modèle Ollama à utiliser
            temperature: Température du LLM (0-1)
            top_k_retrieval: Nombre de chunks à récupérer
            use_reranker: Activer le reranking hybride
            use_cache: Activer le cache de réponses
            use_memory: Activer la mémoire conversationnelle
            use_analytics: Activer les analytics
        """
        self.vector_store = vector_store
        self.top_k = top_k_retrieval
        
        try:
            self.llm = ChatOllama(
                model=model_name,
                temperature=temperature,
                base_url="http://localhost:11434"
            )
            print(f"🤖 Chatbot RAG initialisé avec {model_name}")
        except Exception as e:
            print(f"❌ Erreur d'initialisation du LLM: {e}")
            raise
        
        # Initialiser composants optionnels
        self.reranker = HybridReranker(alpha=0.6) if use_reranker else None
        self.cache = ResponseCache(max_age_minutes=60) if use_cache else None
        self.memory = ConversationMemory(max_history=10) if use_memory else None
        self.analytics = RAGAnalytics() if use_analytics else None
        self.corpus_version = 0
        
        # Prompt amélioré
        self.prompt_template = ChatPromptTemplate.from_messages([
            ("system", """Tu es un assistant IA expert dans l'analyse de documents, spécialisé dans la fourniture de réponses précises et contextualisées.

DIRECTIVES ESSENTIELLES:
1. 📌 Base-toi UNIQUEMENT sur le contexte fourni ci-dessous
2. 🚫 Si l'information n'existe PAS dans le contexte, réponds: "Cette information n'est pas disponible dans les documents fournis"
3. 📚 Cite TOUJOURS les sources (page, document) pour chaque affirmation
4. ✅ Sois précis, factuel et concis
5. 🎯 Structure ta réponse avec des points clés si approprié
6. 💡 Si pertinent, fais des connexions entre différentes parties du contexte
7. ⚠️ Ne jamais inventer, extrapoler ou utiliser des connaissances externes

{conversation_history}

Contexte extrait des documents:
{context}
"""),
            ("human", "{question}")
        ])
        
        self.rag_chain = self.prompt_template | self.llm

    def increment_corpus_version(self):
        """Incrémente la version du corpus pour invalider le cache."""
        self.corpus_version += 1
        print(f"🔄 Version du corpus incrémentée à {self.corpus_version}")
    

    def _format_context(self, documents: List[tuple]) -> str:
        """
        Formate les documents récupérés en contexte.
        
        Args:
            documents: Liste de (Document, score)
            
        Returns:
            Contexte formaté
        """
        context_parts = []
        
        for i, (doc, score) in enumerate(documents, 1):
            source = doc.metadata.get('source', 'Document inconnu')
            page = doc.metadata.get('page', '?')
            
            context_part = f"""
[Extrait {i}] - Pertinence: {score:.2f}
Source: {source} (Page {page})
---
{doc.page_content}
---
"""
            context_parts.append(context_part)
        
        return "\n\n".join(context_parts)
    
    def ask(
        self, 
        question: str,
        return_sources: bool = True,
        min_similarity: float = 0.3,
        use_conversation_context: bool = True
    ) -> Dict:
        """
        Pose une question et obtient une réponse RAG.
        
        Args:
            question: Question de l'utilisateur
            return_sources: Inclure les sources
            min_similarity: Seuil minimum de similarité
            use_conversation_context: Utiliser l'historique
            
        Returns:
            Dictionnaire avec réponse et sources
        """
        start_time = time.time()
        
        if not question or not question.strip():
            return {
                "answer": "Veuillez poser une question valide.",
                "sources": [],
                "confidence": 0.0,
                "from_cache": False
            }
        
        print(f"\n🔍 Question: {question}")
        
        # Vérifier le cache
        from_cache = False
        if self.cache:
            # Générer hash du contexte basé sur la version du corpus
            context_hash = str(self.corpus_version)
            
            cached_response = self.cache.get(question, context_hash)
            if cached_response:
                response_time = time.time() - start_time
                
                # Logger dans analytics
                if self.analytics:
                    self.analytics.log_query(
                        question=question,
                        response_time=response_time,
                        confidence=cached_response.get("confidence", 0),
                        num_sources=len(cached_response.get("sources", [])),
                        from_cache=True
                    )
                
                cached_response["from_cache"] = True
                return cached_response
        
        # Recherche de documents pertinents
        print(f"📚 Recherche des {self.top_k} passages les plus pertinents...")
        
        try:
            relevant_docs = self.vector_store.similarity_search(
                query=question,
                k=self.top_k * 2 if self.reranker else self.top_k
            )
            
            # Reranking hybride
            if self.reranker:
                relevant_docs = self.reranker.rerank(
                    query=question,
                    documents_with_scores=relevant_docs,
                    top_k=self.top_k
                )
                print(f"🔄 Reranking appliqué")
            
            # Filtrer par similarité
            filtered_docs = [
                (doc, score) for doc, score in relevant_docs
                if score >= min_similarity
            ]
            
            if not filtered_docs:
                result = {
                    "answer": "Je n'ai pas trouvé d'information pertinente dans les documents pour répondre à cette question.",
                    "sources": [],
                    "confidence": 0.0,
                    "from_cache": False
                }
                
                response_time = time.time() - start_time
                if self.analytics:
                    self.analytics.log_query(
                        question=question,
                        response_time=response_time,
                        confidence=0.0,
                        num_sources=0,
                        from_cache=False
                    )
                
                return result
            
            print(f"✅ {len(filtered_docs)} passages pertinents trouvés")
            
            # Préparer contexte
            context = self._format_context(filtered_docs)
            
            # Ajouter historique conversationnel
            conversation_history = ""
            if self.memory and use_conversation_context:
                conversation_history = self.memory.get_context_string(n_exchanges=2)
            
            # Générer réponse
            print("🤖 Génération de la réponse...")
            
            response = self.rag_chain.invoke({
                "context": context,
                "question": question,
                "conversation_history": conversation_history
            })
            
            answer_text = response.content if hasattr(response, 'content') else str(response)
            
            # Calculer confiance
            confidence = sum(score for _, score in filtered_docs) / len(filtered_docs)
            
            # Préparer sources
            sources = []
            if return_sources:
                for doc, score in filtered_docs:
                    source_info = {
                        "content": doc.page_content[:300] + "..." if len(doc.page_content) > 300 else doc.page_content,
                        "metadata": doc.metadata,
                        "similarity_score": float(score)
                    }
                    sources.append(source_info)
            
            result = {
                "answer": answer_text,
                "sources": sources,
                "confidence": float(confidence),
                "num_sources": len(filtered_docs),
                "from_cache": False
            }
            
            response_time = time.time() - start_time
            
            # Sauvegarder dans cache
            if self.cache:
                self.cache.set(question, result, context_hash)
            
            # Sauvegarder dans mémoire
            if self.memory:
                self.memory.add_message("user", question)
                self.memory.add_message("assistant", answer_text, {
                    "confidence": confidence,
                    "num_sources": len(filtered_docs)
                })
            
            # Logger dans analytics
            if self.analytics:
                self.analytics.log_query(
                    question=question,
                    response_time=response_time,
                    confidence=confidence,
                    num_sources=len(filtered_docs),
                    from_cache=False
                )
            
            print(f"✅ Réponse générée en {response_time:.2f}s (confiance: {confidence:.2f})")
            
            return result
        
        except Exception as e:
            print(f"❌ Erreur lors du traitement: {e}")
            return {
                "answer": f"Erreur lors du traitement de la question: {str(e)}",
                "sources": [],
                "confidence": 0.0,
                "from_cache": False
            }
    
    def get_conversation_history(self) -> List[Dict]:
        """Retourne l'historique de conversation."""
        if self.memory:
            return self.memory.get_history()
        return []
    
    def clear_conversation_history(self):
        """Efface l'historique de conversation."""
        if self.memory:
            self.memory.clear()
            print("🗑️ Historique de conversation effacé")
    
    def get_cache_statistics(self) -> Dict:
        """Retourne les statistiques du cache."""
        if self.cache:
            return self.cache.get_statistics()
        return {}
    
    def get_analytics_report(self) -> str:
        """Génère un rapport d'analytics."""
        if self.analytics:
            return self.analytics.generate_report()
        return "Analytics non activées"
    
    def export_conversation(self, filepath: str):
        """Exporte l'historique de conversation."""
        if self.memory:
            self.memory.export_to_file(filepath)
