"""
Module pour analyser et visualiser les performances du RAG.
"""

from typing import Dict, List
from datetime import datetime
import json
import os

class RAGAnalytics:
    """Classe pour tracker les métriques du système RAG."""
    
    def __init__(self, persist_path: str = "./data/analytics.json"):
        """
        Initialise le système d'analytics.
        
        Args:
            persist_path: Chemin pour sauvegarder les métriques
        """
        self.persist_path = persist_path
        self.queries: List[Dict] = []
        self.metrics = {
            "total_queries": 0,
            "avg_response_time": 0,
            "avg_confidence": 0,
            "avg_sources_used": 0,
            "total_cache_hits": 0,
            "total_cache_misses": 0
        }
        
        os.makedirs(os.path.dirname(persist_path), exist_ok=True)
        self._load()
    
    def log_query(
        self,
        question: str,
        response_time: float,
        confidence: float,
        num_sources: int,
        from_cache: bool = False,
        metadata: Dict = None
    ):
        """
        Enregistre une requête et ses métriques.
        
        Args:
            question: Question posée
            response_time: Temps de réponse (secondes)
            confidence: Score de confiance (0-1)
            num_sources: Nombre de sources utilisées
            from_cache: Si la réponse vient du cache
            metadata: Métadonnées additionnelles
        """
        query_log = {
            "timestamp": datetime.now().isoformat(),
            "question": question,
            "response_time": response_time,
            "confidence": confidence,
            "num_sources": num_sources,
            "from_cache": from_cache,
            "metadata": metadata or {}
        }
        
        self.queries.append(query_log)
        
        # Mettre à jour métriques
        self.metrics["total_queries"] += 1
        
        if from_cache:
            self.metrics["total_cache_hits"] += 1
        else:
            self.metrics["total_cache_misses"] += 1
        
        # Recalculer moyennes
        self._update_averages()
        
        # Limiter historique à 1000 dernières requêtes
        if len(self.queries) > 1000:
            self.queries = self.queries[-1000:]
        
        self._save()
    
    def _update_averages(self):
        """Recalcule les moyennes."""
        if not self.queries:
            return
        
        recent = self.queries[-100:]  # Dernières 100 requêtes
        
        self.metrics["avg_response_time"] = sum(q["response_time"] for q in recent) / len(recent)
        self.metrics["avg_confidence"] = sum(q["confidence"] for q in recent) / len(recent)
        self.metrics["avg_sources_used"] = sum(q["num_sources"] for q in recent) / len(recent)
    
    def get_metrics(self) -> Dict:
        """
        Retourne les métriques actuelles.
        
        Returns:
            Dictionnaire de métriques
        """
        cache_total = self.metrics["total_cache_hits"] + self.metrics["total_cache_misses"]
        cache_hit_rate = self.metrics["total_cache_hits"] / cache_total if cache_total > 0 else 0
        
        return {
            **self.metrics,
            "cache_hit_rate": cache_hit_rate,
            "total_queries_logged": len(self.queries)
        }
    
    def get_recent_queries(self, n: int = 10) -> List[Dict]:
        """
        Retourne les N dernières requêtes.
        
        Args:
            n: Nombre de requêtes à retourner
            
        Returns:
            Liste de requêtes
        """
        return self.queries[-n:]
    
    def get_slow_queries(self, threshold: float = 5.0) -> List[Dict]:
        """
        Identifie les requêtes lentes.
        
        Args:
            threshold: Seuil en secondes
            
        Returns:
            Liste de requêtes lentes
        """
        return [
            q for q in self.queries
            if q["response_time"] > threshold
        ]
    
    def get_low_confidence_queries(self, threshold: float = 0.5) -> List[Dict]:
        """
        Identifie les requêtes avec faible confiance.
        
        Args:
            threshold: Seuil de confiance
            
        Returns:
            Liste de requêtes à faible confiance
        """
        return [
            q for q in self.queries
            if q["confidence"] < threshold
        ]
    
    def get_hourly_distribution(self) -> Dict[str, int]:
        """
        Distribution des requêtes par heure.
        
        Returns:
            Dictionnaire {heure: nombre_requêtes}
        """
        distribution = {}
        
        for query in self.queries:
            try:
                dt = datetime.fromisoformat(query["timestamp"])
                hour = dt.strftime("%H:00")
                distribution[hour] = distribution.get(hour, 0) + 1
            except:
                continue
        
        return distribution
    
    def get_performance_trend(self, window: int = 50) -> Dict:
        """
        Analyse la tendance des performances.
        
        Args:
            window: Taille de la fenêtre glissante
            
        Returns:
            Dict avec tendances
        """
        if len(self.queries) < window:
            return {"trend": "insufficient_data"}
        
        recent = self.queries[-window:]
        older = self.queries[-2*window:-window] if len(self.queries) >= 2*window else self.queries[:-window]
        
        recent_avg_time = sum(q["response_time"] for q in recent) / len(recent)
        older_avg_time = sum(q["response_time"] for q in older) / len(older) if older else recent_avg_time
        
        recent_avg_conf = sum(q["confidence"] for q in recent) / len(recent)
        older_avg_conf = sum(q["confidence"] for q in older) / len(older) if older else recent_avg_conf
        
        time_trend = "improving" if recent_avg_time < older_avg_time else "degrading"
        conf_trend = "improving" if recent_avg_conf > older_avg_conf else "degrading"
        
        return {
            "response_time_trend": time_trend,
            "confidence_trend": conf_trend,
            "recent_avg_response_time": recent_avg_time,
            "older_avg_response_time": older_avg_time,
            "recent_avg_confidence": recent_avg_conf,
            "older_avg_confidence": older_avg_conf
        }
    
    def generate_report(self) -> str:
        """
        Génère un rapport texte des analytics.
        
        Returns:
            Rapport formaté
        """
        metrics = self.get_metrics()
        trend = self.get_performance_trend()
        
        report = f"""
=== RAPPORT D'ANALYTICS RAG ===
Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

📊 MÉTRIQUES GLOBALES:
- Total requêtes: {metrics['total_queries']}
- Temps de réponse moyen: {metrics['avg_response_time']:.2f}s
- Confiance moyenne: {metrics['avg_confidence']:.2%}
- Sources moyennes: {metrics['avg_sources_used']:.1f}
- Taux de cache: {metrics['cache_hit_rate']:.1%}

📈 TENDANCES:
- Performance: {trend.get('response_time_trend', 'N/A')}
- Confiance: {trend.get('confidence_trend', 'N/A')}

⚠️ REQUÊTES LENTES (>5s): {len(self.get_slow_queries())}
⚠️ REQUÊTES FAIBLE CONFIANCE (<50%): {len(self.get_low_confidence_queries())}

================================
"""
        return report
    
    def _save(self):
        """Sauvegarde les analytics."""
        try:
            data = {
                "queries": self.queries,
                "metrics": self.metrics,
                "generated_at": datetime.now().isoformat()
            }
            
            with open(self.persist_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"⚠️ Erreur sauvegarde analytics: {e}")
    
    def _load(self):
        """Charge les analytics."""
        if not os.path.exists(self.persist_path):
            return
        
        try:
            with open(self.persist_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            self.queries = data.get("queries", [])
            self.metrics = data.get("metrics", self.metrics)
            
            print(f"📊 Analytics chargées: {len(self.queries)} requêtes")
        except Exception as e:
            print(f"⚠️ Erreur chargement analytics: {e}")
    
    def clear(self):
        """Réinitialise les analytics."""
        self.queries = []
        self.metrics = {
            "total_queries": 0,
            "avg_response_time": 0,
            "avg_confidence": 0,
            "avg_sources_used": 0,
            "total_cache_hits": 0,
            "total_cache_misses": 0
        }
        self._save()
        print("📊 Analytics réinitialisées")
