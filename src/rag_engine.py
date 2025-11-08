# src/rag_engine.py
from pydantic import BaseModel
from typing import List, Optional, Tuple
import ollama
from neo4j import GraphDatabase
import chromadb
import spacy
from PIL import Image
import base64
from io import BytesIO

class ChunkResult(BaseModel):
    id: str
    document: str
    metadata: dict

class RAGEngine:
    def __init__(self):
        self.driver = GraphDatabase.driver(
            "bolt://localhost:7687",
            auth=("neo4j", "kenrag2025")
        )
        self.collection = chromadb.PersistentClient(path="vector_db").get_collection("kg_chunks")
        self.nlp = spacy.load("en_core_web_sm")  # Chargé une fois

    def hybrid_search(self, query: str, top_k: int = 3) -> Tuple[List[str], str]:
        """Recherche vectorielle + Graphe Neo4j"""
        # 1. Recherche vectorielle
        try:
            results = self.collection.query(query_texts=[query], n_results=top_k)
            chunks = results["documents"][0]
        except:
            chunks = []

        # 2. Expansion via graphe
        doc = self.nlp(query)
        entities = [ent.text.strip() for ent in doc.ents if ent.text.strip()]

        graph_context = ""
        with self.driver.session() as session:
            for ent in entities:
                cypher = """
                MATCH (e:Entity {name: $name})-[]-(related)
                RETURN related.name AS name, related.type AS type
                LIMIT 5
                """
                res = session.run(cypher, name=ent)
                related = ", ".join([f"{r['name']} ({r['type']})" for r in res])
                if related:
                    graph_context += f"Lié à '{ent}' : {related}\n"

        return chunks, graph_context

    def generate_response(self, query: str) -> str:
        """Génération RAG avec Gemma"""
        chunks, graph = self.hybrid_search(query)
        context = "\n\n".join(chunks) if chunks else "Aucun contexte trouvé."
        if graph:
            context += "\n\nConnaissances liées :\n" + graph

        prompt = f"""
        Tu es un assistant expert en IA et recherche scientifique.
        Utilise **uniquement** le contexte ci-dessous pour répondre.

        Contexte :
        {context}

        Question : {query}

        Réponse claire, concise et sourcée :
        """

        try:
            result = ollama.generate(model="gemma:2b", prompt=prompt)
            return result.get("response", "Réponse non disponible.")
        except Exception as e:
            return f"Erreur génération : {e}"

    def describe_image(self, image_bytes: bytes) -> str:
        """Analyse d'image avec llava-phi3 (léger)"""
        try:
            # Convertir en base64
            img = Image.open(BytesIO(image_bytes)).convert("RGB")
            buffered = BytesIO()
            img.save(buffered, format="PNG")
            img_b64 = base64.b64encode(buffered.getvalue()).decode()

            # LLaVA léger
            response = ollama.generate(
                model="llava-phi3",  # ← MODÈLE RÉEL ET LÉGER
                prompt="Décris cette image en détail. Identifie les entités (personnes, objets, concepts) et relations pour un graphe de connaissances.",
                images=[img_b64],
                options={
                    "num_ctx": 2048,
                    "temperature": 0.3,
                    "num_predict": 250
                }
            )
            return response.get("response", "Description non disponible.")
        except Exception as e:
            return f"Erreur analyse image : {e}\nVérifiez : `ollama pull llava-phi3`"