# Chatbot RAG Archéologie Tunisienne

Chatbot RAG (Retrieval-Augmented Generation) qui répond aux questions sur les principaux sites archéologiques tunisiens. ChromaDB pour la recherche vectorielle, embeddings sentence-transformers, LLM Ollama (défaut `qwen2:0.5b`).

## Démarrage rapide

1. Clonez / dézippez le projet.
2. Ouvrez PowerShell dans le dossier du projet, puis autorisez l’exécution de scripts pour la session :
   ```powershell
   Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
   ```
3. Créez et activez un environnement virtuel :
   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   ```
4. Installez les dépendances :
   ```powershell
   pip install -r requirements.txt
   ```
5. (Optionnel) Téléchargez un autre modèle Ollama si vous avez plus de RAM, ex. `ollama pull phi3:mini` ou `ollama pull llama3.2:3b`, puis définissez `OLLAMA_MODEL` avant de lancer.
6. Lancez l’app Streamlit :
   ```powershell
   streamlit run app.py
   ```

## Fonctionnement

- `data/` : JSON sources et index ChromaDB persistant (`data/chroma_db`).
- `src/chroma_manager.py` : wrapper ChromaDB (cosine, persistance, populate-if-empty).
- `src/embedding.py` : embeddings sentence-transformers (`all-MiniLM-L6-v2`).
- `src/rag_pipeline.py` : retrieval + prompt + post-traitement ; seuil 0.55, température 0.1.
- `app.py` : UI Streamlit avec slider n_results, confiance, extraits de sources.

## Scripts utiles

- `ingest.py` : construit ChromaDB depuis `data/chunks.json` (auto si vide au premier lancement).
- `rag.py` : chat en ligne de commande.
- `export_chroma.py` : zip de ChromaDB pour partage.
- `src/preprocessing.py` : régénère `data/processed/chunks.json` depuis les docs bruts si vous mettez à jour les sources.

## Évaluation (optionnel)

Pour scorer les réponses avec le jeu de questions fourni :
```powershell
.\venv\Scripts\python.exe evaluation.py
```
Produit `evaluation_results.csv` avec scores et réponses.

## Notes

- Ollama doit être installé et lancé localement ; modèle par défaut léger pour petites configurations.
- Si l’index vectoriel est vide, l’app le remplit depuis `data/chunks.json` au premier run.
- Pour changer de modèle, définissez `OLLAMA_MODEL` avant Streamlit (ex. `set OLLAMA_MODEL=phi3:mini`).
