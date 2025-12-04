#!/bin/bash
# Script pour installer et configurer Ollama

echo "🚀 Installation d'Ollama et des modèles..."

# Télécharger et installer Ollama
curl -fsSL https://ollama.com/install.sh | sh

# Démarrer le service Ollama
ollama serve &

# Attendre que le service démarre
sleep 5

# Télécharger le modèle LLM (Llama 3.2 - 3GB)
echo "📥 Téléchargement de Llama 3.2..."
ollama pull llama3.2

# Télécharger le modèle d'embeddings (274MB)
echo "📥 Téléchargement de nomic-embed-text..."
ollama pull nomic-embed-text

echo "✅ Installation terminée!"
echo "Modèles disponibles:"
ollama list
