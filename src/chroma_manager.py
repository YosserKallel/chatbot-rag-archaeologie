import chromadb
import json
import numpy as np
import os
from typing import List, Dict
import uuid


class VectorDatabase:
    def __init__(self, persist_directory="./data/chroma_db"):
        self.persist_directory = persist_directory
        self.client = chromadb.PersistentClient(path=persist_directory)
        self.collection_name = "tunisian_archaeology"
        print(f"🗄️  Initialisation de ChromaDB dans {persist_directory}")

    def create_collection(self):
        try:
            self.collection = self.client.get_collection(self.collection_name)
            print(f"📂 Collection '{self.collection_name}' récupérée")
        except:
            self.collection = self.client.create_collection(
                name=self.collection_name,
                metadata={
                    "description": "Sites archéologiques tunisiens",
                    "hnsw:space": "cosine",
                },
            )
            print(f"🆕 Collection '{self.collection_name}' créée")
        return self.collection

    def add_documents(self, chunks: List[Dict], embeddings: np.ndarray = None):
        if not hasattr(self, "collection"):
            self.create_collection()

        ids = []
        documents = []
        metadatas = []

        for chunk in chunks:
            chunk_id = str(uuid.uuid4())
            ids.append(chunk_id)
            documents.append(chunk["text"])
            metadatas.append(chunk["metadata"])

        print(f"📤 Ajout de {len(chunks)} documents à ChromaDB...")

        if embeddings is not None:
            self.collection.add(
                ids=ids,
                embeddings=embeddings.tolist(),
                metadatas=metadatas,
                documents=documents,
            )
        else:
            self.collection.add(
                ids=ids,
                metadatas=metadatas,
                documents=documents,
            )

        print("✅ Documents ajoutés avec succès")

    def search(self, query: str, n_results: int = 3, filters: Dict = None):
        if not hasattr(self, "collection"):
            self.create_collection()

        print(f"🔍 Recherche pour: '{query}'")

        results = self.collection.query(
            query_texts=[query],
            n_results=n_results,
            where=filters,
            include=["documents", "metadatas", "distances"],
        )

        formatted_results = []
        if results["documents"]:
            for i in range(len(results["documents"][0])):
                distance = results["distances"][0][i]
                score = max(0.0, min(1.0, 1 - distance))
                formatted_results.append(
                    {
                        "text": results["documents"][0][i],
                        "metadata": results["metadatas"][0][i],
                        "distance": distance,
                        "score": score,
                    }
                )

        return formatted_results

    def get_collection_info(self):
        if hasattr(self, "collection"):
            count = self.collection.count()
            print(f"📊 Collection '{self.collection_name}': {count} documents")
            return count
        return 0

    def populate_if_empty(self, chunks_path: str | None = None) -> int:
        if not hasattr(self, "collection"):
            self.create_collection()

        current_count = self.get_collection_info()
        if current_count > 0:
            return current_count

        candidate_paths = [
            chunks_path,
            "data/processed/chunks.json",
            "data/chunks.json",
        ]
        chunk_file = next((p for p in candidate_paths if p and os.path.exists(p)), None)

        if not chunk_file:
            raise FileNotFoundError(
                "Aucun fichier de chunks trouvé (data/processed/chunks.json ou data/chunks.json)"
            )

        print(f"📄 Chargement des chunks depuis {chunk_file}...")
        with open(chunk_file, "r", encoding="utf-8") as f:
            chunks = json.load(f)

        try:
            from embedding import EmbeddingGenerator
        except ImportError:
            from .embedding import EmbeddingGenerator

        embedder = EmbeddingGenerator()
        texts = [chunk["text"] for chunk in chunks]
        embeddings = embedder.generate_embeddings(texts)

        self.add_documents(chunks, embeddings)
        return self.get_collection_info()


def build_vector_database():
    with open("data/processed/chunks.json", "r", encoding="utf-8") as f:
        chunks = json.load(f)

    print(f"📄 Chargement de {len(chunks)} chunks")

    from embedding import EmbeddingGenerator

    embedder = EmbeddingGenerator()
    texts = [chunk["text"] for chunk in chunks]
    embeddings = embedder.generate_embeddings(texts)

    db = VectorDatabase()
    db.add_documents(chunks, embeddings)

    count = db.get_collection_info()

    test_query = "Quels sont les sites archéologiques en Tunisie ?"
    results = db.search(test_query, n_results=2)

    print("\n🧪 Test de recherche:")
    print(f"Query: {test_query}")
    for i, res in enumerate(results, 1):
        print(f"\nRésultat {i}:")
        print(f"Score: {res['score']:.3f}")
        print(f"Site: {res['metadata']['site_archaeologique']}")
        print(f"Texte: {res['text'][:150]}...")

    return db


if __name__ == "__main__":
    build_vector_database()