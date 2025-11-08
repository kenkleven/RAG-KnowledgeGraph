# src/ingestion.py
import os
from pathlib import Path
import spacy
import ollama
from neo4j import GraphDatabase
import chromadb
from chromadb.utils import embedding_functions
from PIL import Image
import base64
from io import BytesIO

# ==================== CONFIG ====================
DATA_DIR = Path("data")
IMG_DIR = DATA_DIR / "images"
PROCESSED_DIR = Path("processed")
CHROMA_PATH = "vector_db"
COLLECTION_NAME = "kg_chunks"

NEO4J_URI = "bolt://localhost:7687"
NEO4J_USER = "neo4j"
NEO4J_PASS = "kenrag2025"

CHUNK_SIZE = 500
OVERLAP = 100

# ================================================
nlp = spacy.load("en_core_web_sm")
driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASS))

# ChromaDB
client = chromadb.PersistentClient(path=CHROMA_PATH)
embedding_fn = embedding_functions.OllamaEmbeddingFunction(
    model_name="nomic-embed-text",
    url="http://localhost:11434"
)
collection = client.get_or_create_collection(
    name=COLLECTION_NAME,
    embedding_function=embedding_fn
)

# Dossiers
DATA_DIR.mkdir(exist_ok=True)
IMG_DIR.mkdir(exist_ok=True)
PROCESSED_DIR.mkdir(exist_ok=True)

# ================================================
def extract_entities(text: str):
    """Extrait entités avec spaCy."""
    doc = nlp(text)
    return [(ent.text.strip(), ent.label_) for ent in doc.ents if ent.text.strip()]

def chunk_text(text: str):
    """Découpe en chunks avec overlap."""
    words = text.split()
    chunks = []
    i = 0
    while i < len(words):
        chunk = " ".join(words[i:i + CHUNK_SIZE])
        chunks.append(chunk)
        i += CHUNK_SIZE - OVERLAP
    return chunks

def ingest_text_file(file_path: Path):
    """Ingestion d'un fichier texte."""
    print(f"Ingestion texte : {file_path.name}")
    text = file_path.read_text(encoding="utf-8", errors="ignore")
    chunks = chunk_text(text)

    for i, chunk in enumerate(chunks):
        doc_id = f"txt_{file_path.stem}_chunk_{i}"
        metadata = {
            "source": str(file_path),
            "type": "text",
            "chunk_id": i
        }

        # Embedding
        try:
            embedding = ollama.embeddings(model="nomic-embed-text", prompt=chunk)["embedding"]
        except:
            continue

        # Chroma
        collection.add(
            ids=[doc_id],
            documents=[chunk],
            embeddings=[embedding],
            metadatas=[metadata]
        )

        # Neo4j
        entities = extract_entities(chunk)
        with driver.session() as session:
            for ent, label in entities:
                session.run(
                    "MERGE (e:Entity {name: $name, type: $type, source: $source})",
                    name=ent, type=label, source=str(file_path)
                )
            # Relations entre entités consécutives
            for j in range(len(entities) - 1):
                e1, t1 = entities[j]
                e2, t2 = entities[j + 1]
                session.run(
                    """
                    MATCH (a:Entity {name: $e1}), (b:Entity {name: $e2})
                    MERGE (a)-[:RELATED_TO]->(b)
                    """,
                    e1=e1, e2=e2
                )

def ingest_image_file(image_path: Path):
    print(f"Ingestion image : {image_path.name}")
    try:
        img = Image.open(image_path).convert("RGB")
        buffered = BytesIO()
        img.save(buffered, format="PNG")
        img_b64 = base64.b64encode(buffered.getvalue()).decode()

        # Description avec llava-phi3 (vrai nom)
        response = ollama.generate(
            model="llava-phi3",  # ← NOM CORRECT
            prompt="Décris cette image en détail. Identifie les entités (nœuds) et relations (arêtes) pour un graphe de connaissances.",
            images=[img_b64],
            options={
                "num_ctx": 2048,     # Contexte réduit
                "temperature": 0.3,  # Précision
                "num_predict": 200   # Réponse courte
            }
        )
        description = response.get("response", "Image non décrite.").strip()

        # Fallback si description courte
        if len(description) < 50:
            description = f"Image {image_path.name} : diagramme technique représentant des concepts en IA et apprentissage automatique."

        # Embedding du texte de description
        embedding = ollama.embeddings(model="nomic-embed-text", prompt=description)["embedding"]
        doc_id = f"img_{image_path.stem}"

        # Chroma
        collection.add(
            ids=[doc_id],
            documents=[description],
            embeddings=[embedding],
            metadatas=[{
                "source": str(image_path),
                "type": "image",
                "original_file": image_path.name,
                "description_preview": description[:100] + "..."
            }]
        )

        # Neo4j
        entities = extract_entities(description)
        with driver.session() as session:
            for ent, label in entities:
                session.run(
                    "MERGE (e:Entity {name: $name, type: $type, source: $source, image: $img})",
                    name=ent, type=label, source=str(image_path), img=image_path.name
                )
            for j in range(len(entities) - 1):
                e1, _ = entities[j]
                e2, _ = entities[j + 1]
                session.run(
                    "MATCH (a:Entity {name: $e1}), (b:Entity {name: $e2}) MERGE (a)-[:DEPICTED_WITH]->(b)",
                    e1=e1, e2=e2
                )
        print(f"  → Description : {description[:100]}...")
    except Exception as e:
        print(f"  → Erreur : {e}")
# ================================================
def main():
    print("Démarrage de l'ingestion...\n")

    # Texte
    print("1. Ingestion des fichiers texte...")
    for txt_file in DATA_DIR.glob("*.txt"):
        if txt_file.name.startswith("attention_") or "gpt4" in txt_file.name or "llama2" in txt_file.name:
            ingest_text_file(txt_file)

    # Images
    print("\n2. Ingestion des images...")
    for img_file in IMG_DIR.glob("*.*"):
        if img_file.suffix.lower() in [".png", ".jpg", ".jpeg"]:
            ingest_image_file(img_file)

    print("\nINGESTION TERMINÉE !")
    print(f"→ ChromaDB : {CHROMA_PATH}")
    print(f"→ Neo4j : bolt://localhost:7687")
    print(f"→ Lancez : streamlit run app.py")

if __name__ == "__main__":
    main()