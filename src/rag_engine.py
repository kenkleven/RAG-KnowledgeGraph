# src/rag_engine.py
from pydantic import BaseModel
from typing import List, Optional
import ollama
from neo4j import GraphDatabase
import chromadb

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

    def hybrid_search(self, query: str, top_k: int = 3) -> tuple[list[str], str]:
        # Vectoriel
        results = self.collection.query(query_texts=[query], n_results=top_k)
        chunks = results["documents"][0]

        # Graphe
        import spacy
        nlp = spacy.load("en_core_web_sm")
        doc = nlp(query)
        entities = [ent.text for ent in doc.ents]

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
        chunks, graph = self.hybrid_search(query)
        context = "\n\n".join(chunks)
        if graph:
            context += "\n\nConnaissances liées :\n" + graph

        prompt = f"""
        Tu es un assistant expert. Utilise uniquement le contexte ci-dessous pour répondre.

        Contexte :
        {context}

        Question : {query}

        Réponse claire et sourcée :
        """

        try:
            result = ollama.generate(model="gemma:2b", prompt=prompt)
            return result.get("response", "Réponse non disponible.")
        except Exception as e:
            return f"Erreur génération : {e}"