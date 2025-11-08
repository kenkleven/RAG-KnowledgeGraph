# RAG Multimodal + Graphe de Connaissances

**Pose des questions à des PDF, images, ou rapports – 100 % local.**

## Fonctionnalités
- RAG avec Gemma
- Graphe Neo4j
- LLaVA pour images
- Recherche hybride
- Données incluses

## Lancement

```powershell
# 1. Télécharger données
python download_sample_data.py

# 2. Démarrer Ollama + Neo4j
ollama serve
# → Neo4j Desktop → Start

# 3. Ingestion
python src/ingestion.py

# 4. Lancer
streamlit run app.py