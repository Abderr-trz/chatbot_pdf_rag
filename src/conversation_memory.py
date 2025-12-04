"""
Module pour gérer l'historique des conversations.
"""

from typing import List, Dict, Optional
from datetime import datetime
import json
import os

class ConversationMemory:
    """Classe pour gérer l'historique des conversations."""
    
    def __init__(self, max_history: int = 10, persist_path: str = None):
        """
        Initialise la mémoire de conversation.
        
        Args:
            max_history: Nombre maximum de messages à garder
            persist_path: Chemin pour sauvegarder l'historique
        """
        self.max_history = max_history
        self.persist_path = persist_path
        self.messages: List[Dict] = []
        self.metadata = {
            "created_at": datetime.now().isoformat(),
            "total_interactions": 0
        }
        
        if persist_path and os.path.exists(persist_path):
            self.load()
    
    def add_message(self, role: str, content: str, metadata: Dict = None):
        """
        Ajoute un message à l'historique.
        
        Args:
            role: 'user' ou 'assistant'
            content: Contenu du message
            metadata: Métadonnées additionnelles
        """
        message = {
            "role": role,
            "content": content,
            "timestamp": datetime.now().isoformat(),
            "metadata": metadata or {}
        }
        
        self.messages.append(message)
        
        # Limiter l'historique
        if len(self.messages) > self.max_history * 2:  # *2 car user+assistant
            self.messages = self.messages[-(self.max_history * 2):]
        
        if role == "user":
            self.metadata["total_interactions"] += 1
        
        if self.persist_path:
            self.save()
    
    def get_history(self, n_messages: int = None) -> List[Dict]:
        """
        Récupère l'historique des messages.
        
        Args:
            n_messages: Nombre de messages à récupérer (None = tous)
            
        Returns:
            Liste des messages
        """
        if n_messages:
            return self.messages[-n_messages:]
        return self.messages
    
    def get_context_string(self, n_exchanges: int = 3) -> str:
        """
        Génère un string de contexte pour le LLM.
        
        Args:
            n_exchanges: Nombre d'échanges (user+assistant) à inclure
            
        Returns:
            Contexte formaté
        """
        recent_messages = self.messages[-(n_exchanges * 2):]
        
        if not recent_messages:
            return ""
        
        context_parts = ["Historique de la conversation:"]
        
        for msg in recent_messages:
            role_label = "Utilisateur" if msg["role"] == "user" else "Assistant"
            context_parts.append(f"{role_label}: {msg['content']}")
        
        return "\n".join(context_parts)
    
    def clear(self):
        """Efface l'historique."""
        self.messages = []
        self.metadata["total_interactions"] = 0
        
        if self.persist_path:
            self.save()
    
    def save(self):
        """Sauvegarde l'historique sur disque."""
        if not self.persist_path:
            return
        
        data = {
            "messages": self.messages,
            "metadata": self.metadata
        }
        
        os.makedirs(os.path.dirname(self.persist_path), exist_ok=True)
        
        with open(self.persist_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    
    def load(self):
        """Charge l'historique depuis le disque."""
        if not self.persist_path or not os.path.exists(self.persist_path):
            return
        
        try:
            with open(self.persist_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            self.messages = data.get("messages", [])
            self.metadata = data.get("metadata", self.metadata)
            
            print(f"✅ Historique chargé: {len(self.messages)} messages")
        except Exception as e:
            print(f"❌ Erreur de chargement: {e}")
    
    def export_to_file(self, filepath: str):
        """
        Exporte l'historique dans un fichier lisible.
        
        Args:
            filepath: Chemin du fichier d'export
        """
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(f"=== Historique de Conversation ===\n")
            f.write(f"Créé: {self.metadata['created_at']}\n")
            f.write(f"Total interactions: {self.metadata['total_interactions']}\n")
            f.write(f"Total messages: {len(self.messages)}\n")
            f.write("\n" + "="*50 + "\n\n")
            
            for i, msg in enumerate(self.messages, 1):
                role_label = "👤 Utilisateur" if msg["role"] == "user" else "🤖 Assistant"
                timestamp = msg.get("timestamp", "N/A")
                
                f.write(f"[{i}] {role_label} - {timestamp}\n")
                f.write(f"{msg['content']}\n")
                f.write("\n" + "-"*50 + "\n\n")
        
        print(f"✅ Historique exporté vers: {filepath}")
    
    def get_statistics(self) -> Dict:
        """
        Retourne des statistiques sur la conversation.
        
        Returns:
            Dictionnaire avec statistiques
        """
        if not self.messages:
            return {
                "total_messages": 0,
                "user_messages": 0,
                "assistant_messages": 0,
                "avg_user_length": 0,
                "avg_assistant_length": 0
            }
        
        user_messages = [m for m in self.messages if m["role"] == "user"]
        assistant_messages = [m for m in self.messages if m["role"] == "assistant"]
        
        user_lengths = [len(m["content"]) for m in user_messages]
        assistant_lengths = [len(m["content"]) for m in assistant_messages]
        
        return {
            "total_messages": len(self.messages),
            "user_messages": len(user_messages),
            "assistant_messages": len(assistant_messages),
            "avg_user_length": sum(user_lengths) / len(user_lengths) if user_lengths else 0,
            "avg_assistant_length": sum(assistant_lengths) / len(assistant_lengths) if assistant_lengths else 0,
            "total_interactions": self.metadata["total_interactions"],
            "created_at": self.metadata["created_at"]
        }
