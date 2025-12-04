from langchain_ollama import ChatOllama, OllamaEmbeddings

# Test du LLM
try:
    llm = ChatOllama(model="llama3.2")
    response = llm.invoke("Dis bonjour")
    print(f"✅ LLM fonctionne : {response.content}")
except Exception as e:
    print(f"❌ Erreur LLM : {e}")

# Test des embeddings
try:
    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    test_embed = embeddings.embed_query("test")
    print(f"✅ Embeddings fonctionnent : {len(test_embed)} dimensions")
except Exception as e:
    print(f"❌ Erreur Embeddings : {e}")
