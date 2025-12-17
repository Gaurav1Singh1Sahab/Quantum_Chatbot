

import streamlit as st
import os
from vectorstore.embedder_and_rag_pipeline import load_vectorstore, load_embedding_model, load_llm, rag_query, hybrid_query
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.llms import Ollama

# ENV
CHROMA_DB_DIR = os.getenv("CHROMA_DB_DIR")
EMBED_MODEL = os.getenv("EMBED_MODEL")
LLM_MODEL = os.getenv("LLM_MODEL")
OLLAMA_URL = os.getenv("OLLAMA_BASE_URL")

# Load embedding model
embedding_model = load_embedding_model()

# Load vectorstore from persistent DB
vectorstore = load_vectorstore(embedding_model)

# Build retriever
retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

# Load LLM
llm = load_llm()

# st.set_page_config(page_title="Quantum ChatBot", layout="wide")
# st.title("⚡ Quantum RAG ChatBot")

# user_query = st.text_input("Ask Question:", placeholder="Example: What is Quantum Teleportation?")
# submit = st.button("Run Query")

# if submit and user_query.strip():
#     with st.spinner("Fetching answer..."):
#         try:
#             answer = rag_query(user_query, retriever, llm)
#             st.success("Answer:")
#             st.write(answer)
#         except Exception as e:
#             st.error(str(e))

 #---- Init history ----
if "messages" not in st.session_state:
    st.session_state.messages = []

st.title("⚡ Quantum RAG ChatBot")

# ---- Display chat history ----
for msg in st.session_state.messages:
    if msg["role"] == "user":
        st.chat_message("user").write(msg["content"])
    else:
        st.chat_message("assistant").write(msg["content"])

# ---- Chat input ----
user_query = st.chat_input("Ask something...")

if user_query:

    # Store + display user message
    st.session_state.messages.append({"role": "user", "content": user_query})
    st.chat_message("user").write(user_query)

    with st.spinner("Thinking..."):
        answer = hybrid_query(user_query, retriever, llm)

    # Store + display bot answer
    st.session_state.messages.append({"role": "assistant", "content": answer})
    st.chat_message("assistant").write(answer)


