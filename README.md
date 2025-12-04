# 🤖 Chatbot PDF RAG - Ollama & LangChain

Ce projet est une application de chatbot RAG (Retrieval-Augmented Generation) complète et performante, construite avec Streamlit, LangChain et Ollama. Elle vous permet de discuter avec vos documents PDF en utilisant la puissance des grands modèles de langage (LLMs) qui tournent localement sur votre machine.

L'application est 100% gratuite, open-source et respectueuse de votre vie privée, car toutes les données et les modèles restent sur votre machine.

![Aperçu de l'application](https://i.imgur.com/your-screenshot.png) <!-- Remplacer par une vraie capture d'écran si possible -->

## ✨ Fonctionnalités

*   **Interface Web Intuitive**: Une interface utilisateur simple et réactive grâce à [Streamlit](https://streamlit.io/).
*   **Support Multi-PDF**: Uploadez un ou plusieurs documents PDF pour créer une base de connaissances.
*   **Modèles Locaux avec Ollama**: Utilise [Ollama](https://ollama.com/) pour faire tourner les LLMs et les modèles d'embedding localement.
*   **Sélection Dynamique des Modèles**: Détecte automatiquement les modèles installés dans votre instance Ollama et vous permet de les sélectionner via l'interface.
*   **RAG Avancé**:
    *   **Recherche Hybride**: Combine la recherche vectorielle (dense) avec la recherche par mots-clés BM25 (sparse) pour une meilleure pertinence des résultats, grâce à un **reranker** performant.
    *   **Citation des Sources**: Chaque réponse est accompagnée des extraits de texte source utilisés, avec le nom du document et le numéro de page.
    *   **Score de Confiance**: Une estimation de la pertinence des sources est affichée pour chaque réponse.
*   **Performances Optimisées**:
    *   **Cache de Réponses**: Les questions déjà posées sur un même jeu de documents retournent une réponse instantanée.
    *   **Initialisation Efficace**: Le coûteux processus d'indexation pour le reranker n'est effectué qu'une seule fois lors de l'ajout de documents.
*   **Mémoire Conversationnelle**: Le chatbot se souvient des derniers échanges pour des conversations plus fluides.
*   **Paramètres Ajustables**: Contrôlez le nombre de sources à récupérer (`top_k`) et le seuil de similarité directement depuis l'interface.

## 🛠️ Prérequis

Avant de commencer, assurez-vous d'avoir installé les éléments suivants :

1.  **Python**: Version 3.9 ou supérieure.
2.  **Ollama**: Suivez les instructions d'installation sur [ollama.com](https://ollama.com/).

## 🚀 Installation et Lancement

### 1. Cloner le Projet

```bash
git clone https://github.com/your-repo/pdf_bot.git
cd pdf_bot
```

### 2. Installer les Dépendances Python

Il est recommandé d'utiliser un environnement virtuel :

```bash
python -m venv venv
source venv/bin/activate  # Sur Windows: venv\Scripts\activate
```

Installez ensuite les paquets nécessaires :

```bash
pip install -r requirements.txt
```

### 3. Télécharger les Modèles Ollama

Cette application nécessite au minimum un modèle de chat et un modèle d'embedding. Nous recommandons les suivants pour commencer :

```bash
# Modèle de chat (rapide et performant)
ollama pull llama3.2

# Modèle d'embedding
ollama pull nomic-embed-text
```

Vous pouvez bien sûr utiliser d'autres modèles. L'application les détectera automatiquement s'ils sont présents dans Ollama.

### 4. Lancer l'Application

Une fois les dépendances et les modèles prêts, lancez l'application Streamlit :

```bash
streamlit run app.py
```

Ouvrez votre navigateur et allez à l'adresse `http://localhost:8501`.

## 📖 Comment Utiliser l'Application

1.  **Configurer les Modèles**: Dans la barre latérale, vérifiez que les modèles de chat et d'embedding que vous souhaitez utiliser sont sélectionnés.
2.  **Uploader des PDFs**: Faites glisser ou sélectionnez un ou plusieurs fichiers PDF dans la zone d'upload.
3.  **Attendre le Traitement**: L'application va traiter chaque document, le découper en morceaux (chunks), générer les embeddings et les indexer. Ce processus peut prendre un moment pour les gros documents.
4.  **Poser des Questions**: Une fois le traitement terminé, la zone de chat s'active. Posez vos questions en rapport avec le contenu des documents.
5.  **Explorer les Réponses**: Examinez la réponse du chatbot et déroulez la section "Sources" pour vérifier la provenance de l'information.
6.  **Ajuster les Paramètres**: Si les réponses ne sont pas assez pertinentes, essayez d'ajuster les sliders "Nombre de sources" ou "Seuil de similarité" dans la barre latérale.

## 📂 Structure du Projet

```
C:.
├───app.py                  # Point d'entrée de l'application Streamlit
├───requirements.txt        # Dépendances Python
├───README.md               # Ce fichier
├───data/
│   └───pdfs/               # Stockage des PDFs uploadés
├───src/
│   ├───chatbot.py          # Logique principale du RAG
│   ├───pdf_loader.py       # Extraction de texte depuis les PDFs
│   ├───text_processor.py   # Découpage du texte en chunks
│   ├───embeddings_manager.py # Gestion des modèles d'embedding
│   ├───vector_store.py     # Abstraction pour ChromaDB
│   ├───reranker.py         # Logique de reranking hybride
│   ├───response_cache.py   # Système de cache
│   ├───conversation_memory.py # Gestion de l'historique
│   ├───analytics.py        # Suivi des performances (métriques)
│   └───ollama_client.py    # Client pour l'API d'Ollama
└───vectorstore/            # Base de données vectorielle ChromaDB
```

---
*Projet finalisé et amélioré par l'assistant Gemini.*