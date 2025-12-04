"""
Client pour interagir avec l'API d'Ollama.
"""

import httpx
from typing import List, Dict, Optional

class OllamaClient:
    """
    Un client simple pour interagir avec l'API d'Ollama.
    """
    def __init__(self, host: str = "http://localhost:11434"):
        """
        Initialise le client.

        Args:
            host: L'URL de l'hôte de l'API d'Ollama.
        """
        self.host = host
        self.base_url = f"{self.host}/api"

    def is_running(self) -> bool:
        """
        Vérifie si le service Ollama est en cours d'exécution.
        """
        try:
            with httpx.stream("GET", self.host, timeout=1.0) as response:
                return response.status_code == 200
        except (httpx.ConnectError, httpx.TimeoutException):
            return False

    def list_models(self) -> Optional[Dict[str, List[str]]]:
        """
        Récupère la liste des modèles locaux d'Ollama et les classe par type.

        Returns:
            Un dictionnaire avec les clés 'embedding_models' et 'chat_models',
            ou None si une erreur se produit.
        """
        if not self.is_running():
            return None
        
        try:
            response = httpx.get(f"{self.base_url}/tags", timeout=5.0)
            response.raise_for_status()
            
            models_data = response.json()
            
            all_models = [model['name'] for model in models_data.get('models', [])]
            
            embedding_models = [m for m in all_models if "embed" in m.lower()]
            chat_models = [m for m in all_models if "embed" not in m.lower()]
            
            return {
                "embedding_models": sorted(embedding_models),
                "chat_models": sorted(chat_models)
            }
            
        except (httpx.RequestError, httpx.HTTPStatusError) as e:
            print(f"Erreur lors de la récupération des modèles Ollama: {e}")
            return None

if __name__ == '__main__':
    # Test rapide du client
    client = OllamaClient()
    
    if client.is_running():
        print("✅ Ollama est en cours d'exécution.")
        models = client.list_models()
        if models:
            print("\n--- Modèles de Chat ---")
            for model in models['chat_models']:
                print(f"- {model}")
            
            print("\n--- Modèles d'Embedding ---")
            for model in models['embedding_models']:
                print(f"- {model}")
    else:
        print("❌ Ollama ne semble pas être lancé.")
