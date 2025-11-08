import streamlit as st
from src.rag_engine import RAGEngine
import ollama

st.set_page_config(page_title="RAG KG", layout="wide")
st.title("RAG Multimodal sur Graphe de Connaissances")

engine = RAGEngine()

query = st.text_area("Pose ta question", placeholder="Qui est l'auteur de Transformers ?")
image = st.file_uploader("Ou pose une question sur une image", type=["png", "jpg"])

if query:
    with st.spinner("Recherche RAG..."):
        answer = engine.generate_response(query)
    st.success("Réponse générée")
    st.write(answer)

if image:
    with st.spinner("Analyse de l'image..."):
        response = ollama.generate(model="llava:7b", prompt="Décris cette image en détail.", images=[image.getvalue()])
    st.image(image, width=300)
    st.write("Description : " + response["response"])