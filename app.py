# app.py
import streamlit as st
from src.rag_engine import RAGEngine
from PIL import Image
import base64
from io import BytesIO

st.set_page_config(page_title="RAG KG", layout="wide", page_icon="magnifying glass")
st.title("RAG Multimodal sur Graphe de Connaissances")
st.caption("Texte + Image → Réponses sourcées via Neo4j + Chroma + Ollama")

engine = RAGEngine()

# === Sidebar ===
with st.sidebar:
    st.header("Modèles utilisés")
    st.code("gemma:2b\nnomic-embed-text\nllava-phi3", language="text")
    st.divider()
    st.caption("100% local • 0 cloud • Open Source")

# === Onglets ===
tab1, tab2 = st.tabs(["Recherche Texte", "Recherche Image"])

with tab1:
    query = st.text_area(
        "Pose ta question",
        placeholder="Qui est l'auteur de Transformers ?",
        height=100
    )
    if query:
        with st.spinner("Recherche RAG en cours..."):
            answer = engine.generate_response(query)
        st.success("Réponse générée")
        st.markdown(answer)

with tab2:
    image_file = st.file_uploader(
        "Ou pose une question sur une image",
        type=["png", "jpg", "jpeg"],
        help="Télécharge une image (schéma, capture, etc.)"
    )
    if image_file:
        # Afficher l'image
        image = Image.open(image_file)
        st.image(image, width=400, caption="Image analysée")

        with st.spinner("Analyse avec llava-phi3..."):
            img_bytes = image_file.getvalue()
            description = engine.describe_image(img_bytes)

        st.subheader("Description IA")
        st.write(description)

        # Option : recherche RAG à partir de l'image
        if st.button("Lancer une recherche RAG sur cette image"):
            with st.spinner("Recherche RAG..."):
                answer = engine.generate_response(description[:500])
            st.success("Réponse RAG")
            st.write(answer)