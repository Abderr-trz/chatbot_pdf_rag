"""
Module pour mettre en cache les réponses et optimiser les performances.
"""

from typing import Dict, Optional, Tuple
from datetime import datetime, timedelta
import hashlib
import json
import os

class ResponseCache:
    """Classe pour cacher les réponses du chatbot."""
    
    def __init__(
        self, 
        cache_dir: str = "./cache",
        max_age_minutes: int = 60,
        max_entries: int = 100
    ):
        """
        Initialise le cache de réponses.
        
        Args:
            cache_dir: Répertoire pour stocker le cache
            max_age_minutes: Durée de validité du cache (minutes)
            max_age_entries: Nombre maximum d'entrées en cache
        """
        self.cache_dir = cache_dir
        self.max_age = timedelta(minutes=max_age_minutes)
        self.max_entries = max_entries
        self.cache: Dict[str, Dict] = {}
        self.hits = 0
        self.misses = 0
        
        os.makedirs(cache_dir, exist_ok=True)
        self._load_cache()
    
    def _generate_key(self, question: str, context_hash: str = "") -> str:
        """
        Génère une clé unique pour la question.
        
        Args:
            question: Question de l'utilisateur
            context_hash: Hash du contexte/documents
            
        Returns:
            Clé de cache
        """
        combined = f"{question.lower().strip()}:{context_hash}"
        return hashlib.md5(combined.encode()).hexdigest()
    
    def get(
        self, 
        question: str, 
        context_hash: str = ""
    ) -> Optional[Dict]:
        """
        Récupère une réponse du cache.
        
        Args:
            question: Question de l'utilisateur
            context_hash: Hash du contexte
            
        Returns:
            Réponse cachée ou None
        """
        key = self._generate_key(question, context_hash)
        
        if key not in self.cache:
            self.misses += 1
            return None
        
        entry = self.cache[key]
        
        # Vérifier l'expiration
        cached_time = datetime.fromisoformat(entry["timestamp"])
        if datetime.now() - cached_time > self.max_age:
            del self.cache[key]
            self.misses += 1
            return None
        
        self.hits += 1
        print(f"💾 Cache HIT (hit rate: {self.get_hit_rate():.1%})")
        
        return entry["response"]
    
    def set(
        self, 
        question: str, 
        response: Dict,
        context_hash: str = ""
    ):
        """
        Ajoute une réponse au cache.
        
        Args:
            question: Question de l'utilisateur
            response: Réponse du chatbot
            context_hash: Hash du contexte
        """
        key = self._generate_key(question, context_hash)
        
        # Limiter la taille du cache
        if len(self.cache) >= self.max_entries:
            # Supprimer l'entrée la plus ancienne
            oldest_key = min(
                self.cache.keys(),
                key=lambda k: self.cache[k]["timestamp"]
            )
            del self.cache[oldest_key]
        
        self.cache[key] = {
            "question": question,
            "response": response,
            "context_hash": context_hash,
            "timestamp": datetime.now().isoformat()
        }
        
        self._save_cache()
    
    def clear(self):
        """Vide le cache."""
        self.cache = {}
        self.hits = 0
        self.misses = 0
        self._save_cache()
        print("🗑️ Cache vidé")
    
    def get_hit_rate(self) -> float:
        """
        Calcule le taux de hit du cache.
        
        Returns:
            Taux de hit (0-1)
        """
        total = self.hits + self.misses
        if total == 0:
            return 0.0
        return self.hits / total
    
    def get_statistics(self) -> Dict:
        """
        Retourne les statistiques du cache.
        
        Returns:
            Dictionnaire avec stats
        """
        return {
            "total_entries": len(self.cache),
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": self.get_hit_rate(),
            "max_entries": self.max_entries,
            "max_age_minutes": self.max_age.total_seconds() / 60
        }
    
    def _save_cache(self):
        """Sauvegarde le cache sur disque."""
        cache_file = os.path.join(self.cache_dir, "response_cache.json")
        
        try:
            with open(cache_file, 'w', encoding='utf-8') as f:
                json.dump({
                    "cache": self.cache,
                    "stats": {
                        "hits": self.hits,
                        "misses": self.misses
                    }
                }, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"⚠️ Erreur de sauvegarde du cache: {e}")
    
    def _load_cache(self):
        """Charge le cache depuis le disque."""
        cache_file = os.path.join(self.cache_dir, "response_cache.json")
        
        if not os.path.exists(cache_file):
            return
        
        try:
            with open(cache_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            self.cache = data.get("cache", {})
            stats = data.get("stats", {})
            self.hits = stats.get("hits", 0)
            self.misses = stats.get("misses", 0)
            
            # Nettoyer les entrées expirées
            expired_keys = []
            for key, entry in self.cache.items():
                cached_time = datetime.fromisoformat(entry["timestamp"])
                if datetime.now() - cached_time > self.max_age:
                    expired_keys.append(key)
            
            for key in expired_keys:
                del self.cache[key]
            
            print(f"💾 Cache chargé: {len(self.cache)} entrées")
        except Exception as e:
            print(f"⚠️ Erreur de chargement du cache: {e}")
    
    def generate_context_hash(self, documents: list) -> str:
        """
        Génère un hash pour le contexte de documents.
        
        Args:
            documents: Liste de documents/sources
            
        Returns:
            Hash du contexte
        """
        # Créer un hash basé sur les IDs/noms des documents
        doc_ids = sorted([
            str(doc.metadata.get("source", "")) 
            for doc in documents
        ])
        combined = "".join(doc_ids)
        return hashlib.md5(combined.encode()).hexdigest()[:8]
