from sentence_transformers import SentenceTransformer
import numpy as np
from typing import List
import warnings
warnings.filterwarnings('ignore')

class EmbeddingGenerator:
    def __init__(self, model_name='all-MiniLM-L6-v2'):
        print(f"🔄 Chargement du modèle {model_name}...")
        self.model = SentenceTransformer(model_name)
        print("✅ Modèle chargé avec succès")
    
    def generate_embeddings(self, texts: List[str]) -> np.ndarray:
        print(f"🔤 Génération des embeddings pour {len(texts)} textes...")
        
        embeddings = self.model.encode(
            texts,
            convert_to_tensor=False,
            show_progress_bar=True,
            normalize_embeddings=True
        )
        
        print(f"✅ Embeddings générés: shape {embeddings.shape}")
        return embeddings
    
    def test_model(self):
        test_texts = ["Carthage est un site archéologique", "Dougga est une ville romaine"]
        embeddings = self.generate_embeddings(test_texts)
        similarity = np.dot(embeddings[0], embeddings[1])
        print(f"📊 Similarité entre les textes: {similarity:.4f}")
        
        return embeddings

if __name__ == "__main__":
    embedder = EmbeddingGenerator()
    embedder.test_model()