"""
Application Streamlit pour le Chatbot RAG.
"""

import streamlit as st
import os
from src.pdf_loader import PDFLoader
from src.text_processor import TextProcessor
from src.embeddings_manager import EmbeddingsManager
from src.vector_store import VectorStore
from src.chatbot import RAGChatbot
from src.ollama_client import OllamaClient

# --- Configuration de la Page ---
st.set_page_config(
    page_title="Chatbot PDF RAG - Gratuit",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Styles CSS ---
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1E88E5;
        text-align: center;
        margin-bottom: 1rem;
    }
</style>
""", unsafe_allow_html=True)

# --- Initialisation de l'état de session ---
def init_session_state():
    """Initialise les variables de l'état de session."""
    session_defaults = {
        "messages": [],
        "chatbot": None,
        "processed_files": [],
        "embeddings_manager": None,
        "ollama_models": {"chat_models": [], "embedding_models": []},
        "selected_chat_model": None,
        "selected_embedding_model": None
    }
    for key, value in session_defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

# --- Fonctions de base ---

@st.cache_resource
def get_ollama_client():
    """Retourne une instance du client Ollama."""
    return OllamaClient()

@st.cache_data
def get_ollama_models(_client):
    """Récupère les modèles Ollama et les met en cache."""
    return _client.list_models()

def initialize_embeddings(model_name: str):
    """Initialise le gestionnaire d'embeddings."""
    if st.session_state.embeddings_manager is None:
        with st.spinner(f"🔄 Initialisation du modèle d'embeddings ({model_name})..."):
            try:
                st.session_state.embeddings_manager = EmbeddingsManager(model_name=model_name)
                st.success(f"✅ Modèle d'embeddings ({model_name}) chargé.")
            except Exception as e:
                st.error(f"❌ Erreur d'initialisation: {e}")
                st.error(f"Assurez-vous que Ollama est lancé et que le modèle '{model_name}' est installé.")
                st.stop()

def process_pdf(uploaded_file, chat_model_name: str, embedding_model_name: str):
    """Traite un fichier PDF uploadé."""
    pdf_dir = "data/pdfs"
    os.makedirs(pdf_dir, exist_ok=True)
    pdf_path = os.path.join(pdf_dir, uploaded_file.name)

    with open(pdf_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    with st.spinner(f"📄 Traitement de {uploaded_file.name}..."):
        try:
            # 1. Initialiser les embeddings si ce n'est pas déjà fait
            if st.session_state.embeddings_manager is None:
                initialize_embeddings(embedding_model_name)

            # 2. Charger et découper le PDF
            loader = PDFLoader(pdf_path)
            pages = loader.load_with_metadata()
            if not pages:
                st.error(f"❌ Impossible d'extraire du contenu de {uploaded_file.name}")
                return

            processor = TextProcessor(chunk_size=1000, chunk_overlap=200)
            all_chunks, all_metadatas = [], []
            for page in pages:
                page_chunks = processor.split_text(page['text'])
                for i, chunk in enumerate(page_chunks):
                    all_chunks.append(chunk)
                    metadata = page['metadata'].copy()
                    metadata.update({"chunk": i, "total_chunks_in_page": len(page_chunks)})
                    all_metadatas.append(metadata)

            if not all_chunks:
                st.error(f"❌ Impossible d'extraire des chunks valides de {uploaded_file.name}")
                return

            # 3. Créer ou mettre à jour le VectorStore et le Chatbot
            if st.session_state.chatbot is None:
                vector_store = VectorStore(
                    embeddings_manager=st.session_state.embeddings_manager,
                    collection_name="pdf_chatbot",
                    persist_directory="./vectorstore"
                )
                vector_store.create_from_texts(all_chunks, all_metadatas)
                st.session_state.chatbot = RAGChatbot(
                    vector_store=vector_store,
                    model_name=chat_model_name,
                    temperature=0.3
                )
            else:
                st.session_state.chatbot.vector_store.add_documents(all_chunks, all_metadatas)
                st.session_state.chatbot.increment_corpus_version()



            st.session_state.processed_files.append(uploaded_file.name)
            st.success(f"✅ {uploaded_file.name} traité avec succès!")
            st.info(f"📊 {len(all_chunks)} chunks créés et indexés sur {len(pages)} pages.")

        except Exception as e:
            st.error(f"❌ Erreur lors du traitement: {str(e)}")

# --- Interface Principale ---
def main():
    """Fonction principale de l'application."""
    
    init_session_state()
    
    st.markdown('<h1 class="main-header">🤖 Chatbot PDF RAG</h1>', unsafe_allow_html=True)
    st.markdown('<p style="text-align: center; color: #666;">Version 100% Gratuite avec Ollama + LangChain</p>', unsafe_allow_html=True)

    ollama_client = get_ollama_client()
    if not ollama_client.is_running():
        st.error("❌ Ollama n'est pas détecté. Veuillez le lancer pour continuer.")
        st.stop()
    
    st.session_state.ollama_models = get_ollama_models(ollama_client)

    # --- Sidebar ---
    with st.sidebar:
        st.header("⚙️ Configuration")

        # Sélection des modèles
        chat_models = st.session_state.ollama_models.get('chat_models', [])
        embed_models = st.session_state.ollama_models.get('embedding_models', [])

        # Essayer de trouver des index par défaut
        default_chat_index = chat_models.index("llama3.2") if "llama3.2" in chat_models else 0
        default_embed_index = embed_models.index("nomic-embed-text") if "nomic-embed-text" in embed_models else 0
        
        st.session_state.selected_chat_model = st.selectbox(
            "Choisissez un modèle de chat", chat_models, 
            index=default_chat_index,
            help="Le modèle de langage qui générera les réponses."
        )
        
        st.session_state.selected_embedding_model = st.selectbox(
            "Choisissez un modèle d'embedding", embed_models, 
            index=default_embed_index,
            help="Le modèle qui vectorisera le contenu des documents."
        )

        st.markdown("---")
        st.header("📁 Gestion des Documents")
        
        uploaded_files = st.file_uploader(
            "Choisissez vos PDFs", type=['pdf'], accept_multiple_files=True,
            help="Uploadez un ou plusieurs documents PDF pour les analyser."
        )
        
        if uploaded_files:
            for uploaded_file in uploaded_files:
                if uploaded_file.name not in st.session_state.processed_files:
                    process_pdf(
                        uploaded_file,
                        st.session_state.selected_chat_model,
                        st.session_state.selected_embedding_model
                    )

        if st.session_state.processed_files:
            st.markdown("---")
            st.subheader("📚 Documents Chargés")
            with st.expander(f"{len(st.session_state.processed_files)} document(s) chargé(s)"):
                for filename in st.session_state.processed_files:
                    st.success(f"• {filename}")
        
        st.markdown("---")
        if st.button("🔄 Réinitialiser la Session", type="secondary"):
            st.session_state.clear()
            st.rerun()
            
    # --- Zone de Chat ---
    if not st.session_state.chatbot:
        st.info("👈 **Commencez par uploader un ou plusieurs PDFs pour activer le chat.**")
    else:
        # Affichage de l'historique
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
                if message["role"] == "assistant" and "sources" in message:
                    with st.expander("📚 Voir les sources"):
                        for i, source in enumerate(message["sources"], 1):
                            st.markdown(f"**Source {i}** - Similarité: {source['similarity_score']:.2f}")
                            st.markdown(f"*{source['metadata'].get('source')} (Page {source['metadata'].get('page', '?')})*")
                            st.code(source['content'], language='text')

        # Input utilisateur
        if prompt := st.chat_input("Posez votre question sur les documents..."):
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)

            with st.chat_message("assistant"):
                with st.spinner("🤔 Réflexion en cours..."):
                    # Récupérer les paramètres du RAG
                    top_k = st.session_state.get('top_k', 4)
                    min_similarity = st.session_state.get('min_similarity', 0.3)
                    
                    st.session_state.chatbot.top_k = top_k
                    result = st.session_state.chatbot.ask(
                        question=prompt, return_sources=True, min_similarity=min_similarity
                    )
                    
                    st.markdown(result["answer"])
                    
                    # Affichage de la confiance et des sources
                    confidence = result.get("confidence", 0.0)
                    if confidence > 0.7: st.success(f"🎯 Confiance: {confidence:.0%}")
                    elif confidence > 0.5: st.info(f"📊 Confiance: {confidence:.0%}")
                    else: st.warning(f"⚠️ Confiance: {confidence:.0%}")

                    if result["sources"]:
                        with st.expander(f"📚 {len(result['sources'])} source(s) utilisée(s)"):
                            for i, source in enumerate(result["sources"], 1):
                                st.markdown(f"**Source {i}** - Similarité: {source['similarity_score']:.2f}")
                                st.markdown(f"*{source['metadata'].get('source')} (Page {source['metadata'].get('page', '?')})*")
                                st.code(source['content'], language='text')

            st.session_state.messages.append({
                "role": "assistant",
                "content": result["answer"],
                "sources": result["sources"]
            })

    # Déplacer les sliders de paramètres en dehors du chat actif
    if st.session_state.chatbot:
        st.sidebar.markdown("---")
        st.sidebar.subheader("⚙️ Paramètres de Recherche")
        st.session_state.top_k = st.sidebar.slider(
            "Nombre de sources", min_value=1, max_value=10, value=st.session_state.get('top_k', 4),
            help="Nombre de passages à récupérer."
        )
        st.session_state.min_similarity = st.sidebar.slider(
            "Seuil de similarité", min_value=0.0, max_value=1.0, value=st.session_state.get('min_similarity', 0.3), step=0.05,
            help="Score minimum de pertinence pour une source."
        )

if __name__ == "__main__":
    main()