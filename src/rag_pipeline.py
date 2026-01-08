from langchain_community.llms import Ollama
from typing import List, Dict, Optional
import warnings
import os
from langdetect import detect, DetectorFactory
DetectorFactory.seed = 0
warnings.filterwarnings('ignore')

class ArchaeologyChatbot:
    def __init__(self, chroma_db):
        self.db = chroma_db
        self.min_score = 0.55

        model_name = os.getenv("OLLAMA_MODEL", "qwen2:0.5b")
        print(f"🔄 Chargement du modèle Ollama: {model_name} ...")
        self.llm = Ollama(
            model=model_name,
            temperature=0.1,
            top_p=0.9,
            num_ctx=512
        )
        print(f"✅ Modèle {model_name} chargé")
    
    def retrieve_context(self, query: str, n_results: int = 3) -> List[Dict]:
        results = self.db.search(query, n_results=n_results)

        filtered = [r for r in results if r['score'] >= self.min_score]

        if not filtered:
            print(f"⚠️  Aucun résultat avec score >= {self.min_score} — retour du meilleur résultat")
            return results[:1] if results else []

        return filtered
    
    def format_prompt(self, query: str, context_results: List[Dict]) -> str:
        """Formate le prompt avec le contexte"""

        context_parts = []
        for i, res in enumerate(context_results, 1):
            source = res['metadata'].get('source', 'Document')
            site = res['metadata']['site_archaeologique']
            title = res['metadata'].get('parent_title', f'Document sur {site}')
            context_parts.append(f"[Document {i}: {title}]\nSource: {source}\nSite: {site}\nContenu: {res['text']}")
        
        context_text = "\n\n" + "---\n".join(context_parts) + "\n\n"

        prompt = f"""Tu es un expert en archéologie tunisienne. Réponds en français en utilisant UNIQUEMENT les informations des documents fournis.

     DOCUMENTS DISPONIBLES:
     {context_text}

     QUESTION: {query}

     INSTRUCTIONS STRICTES:
     1. Utilise EXCLUSIVEMENT les informations des documents ci-dessus.
     2. Donne une réponse complète (120-180 mots) en 2-3 paragraphes, sans ellipses ni texte tronqué, sans répétitions.
         - Inclure: période, dates clés, fonctions/monuments majeurs, capacité si mentionnée, classement UNESCO si présent.
         - Reste factuel et synthétique, sans phrases vagues, sans inventer.
     3. Formate ta réponse EXACTEMENT comme suit (ne change pas ce format):

     **Réponse** : [texte clair et structuré en paragraphes courts]

     **Sources** :
     - [Titre du document 1] (source: [source], site: [site archéologique])
     - [Titre du document 2] (source: [source], site: [site archéologique])
     - [Titre du document N] (source: [source], site: [site archéologique])

     4. Dans le texte de la réponse, cite les sources entre parenthèses après chaque information : (Document X).
     5. N'utilise pas "..." ni de phrases incomplètes. Si une info manque, laisse-la de côté.
     6. Si aucun document ne contient la réponse, écris exactement : "Je ne dispose pas d'information fiable sur ce point."
     7. Ne répète pas plusieurs fois la même phrase ou le même paragraphe.

     MAINTENANT, GÉNÈRE TA RÉPONSE:
     """
        
        return prompt
    
    def detect_language(self, text):
        try:
            lang = detect(text[:500])
            if lang == 'fr':
                return 'fr'
            elif lang == 'ar':
                return 'ar'
            else:
                return 'en'
        except:
            return 'en'
    
    def generate_response(self, query: str, n_results: int = 3) -> Dict:
        print(f"\n💭 Question: {query}")

        print("🔍 Recherche du contexte...")
        context_results = self.retrieve_context(query, n_results=n_results)
        
        if not context_results:
            return {
                "response": "Je ne dispose pas d'information fiable sur ce point.",
                "sources": [],
                "confidence": 0.0
            }

        prompt = self.format_prompt(query, context_results)

        print("🤖 Génération de la réponse...")
        try:
            response = self.llm.invoke(prompt)
        except ValueError as e:
            msg = str(e)
            return {
                "response": (
                    "Je ne peux pas générer de réponse car le modèle Ollama a échoué. "
                    "Essayez un modèle plus léger via la variable OLLAMA_MODEL (ex: qwen2:0.5b, phi3:mini) "
                    "puis relancez Streamlit. Détail: " + msg
                ),
                "sources": [],
                "confidence": 0.0,
            }
        except Exception as e:
            return {
                "response": f"Erreur lors de la génération: {e}",
                "sources": [],
                "confidence": 0.0,
            }

        sources = []
        for res in context_results:
            sources.append({
                "title": res['metadata'].get('parent_title', 'Document'),
                "site": res['metadata']['site_archaeologique'],
                "source": res['metadata'].get('source', ''),
                "score": res['score'],
                "excerpt": res['text'][:400] + ("..." if len(res['text']) > 400 else ""),
                "text": res['text'],
            })

        scores = [max(0.0, min(1.0, r['score'])) for r in context_results]
        base_confidence = sum(scores) / len(scores)

        if len(context_results) >= 4:
            confidence = min(0.95, base_confidence + 0.3)
        elif len(context_results) >= 2:
            confidence = min(0.90, base_confidence + 0.2)
        else:
            confidence = base_confidence

        confidence = round(max(0.0, min(1.0, confidence)), 2)

        resp_text = response.strip()
        placeholder = "[Titre du document"
        short_answer = len(resp_text) < 100
        has_ellipsis = "..." in resp_text

        def dedup_sentences(text: str) -> str:
            sentences = text.replace("\n", " ").split(".")
            seen = set()
            cleaned = []
            for s in sentences:
                s_clean = s.strip()
                if not s_clean:
                    continue
                key = s_clean.lower()
                if key in seen:
                    continue
                seen.add(key)
                cleaned.append(s_clean)
            return ". ".join(cleaned) + ("." if cleaned else "")

        resp_text = dedup_sentences(resp_text)

        if placeholder in resp_text or resp_text.lower().startswith("sources") or short_answer or has_ellipsis:
            if sources:
                top_sources = sources[:2]
                snippets = []
                for s in top_sources:
                    full_text = s.get("text", s.get("excerpt", ""))
                    snippet = full_text[:800] + ("..." if len(full_text) > 800 else "")
                    snippets.append(f"Site {s['site']}: {snippet}")

                resp_text = (
                    "**Réponse** : "
                    + " \n\n".join(snippets)
                    + "\n\n**Sources** :\n"
                    + "\n".join(
                        f"- {s['title']} (source: {s['source']}, site: {s['site']})" for s in sources
                    )
                )
            else:
                resp_text = "Je ne dispose pas d'information fiable sur ce point."

        return {
            "response": resp_text,
            "sources": sources,
            "confidence": confidence,
            "num_sources": len(sources)
        }
    
    def chat_loop(self):
        print("\n" + "="*50)
        print("🤖 CHATBOT ARCHÉOLOGIE TUNISIENNE")
        print("="*50)
        print("Tapez 'quit' pour quitter")
        print("-"*50)
        
        while True:
            try:
                query = input("\n❓ Votre question: ").strip()
                
                if query.lower() in ['quit', 'exit', 'q']:
                    print("👋 Au revoir !")
                    break
                
                if not query:
                    continue
                
                result = self.generate_response(query)
                
                print("\n" + "="*50)
                print("📜 RÉPONSE:")
                print("="*50)
                print(result['response'])
                
                print("\n📚 SOURCES (confiance: {:.1%}):".format(result['confidence']))
                for i, source in enumerate(result['sources'], 1):
                    print(f"{i}. {source['title']} - {source['site']} (score: {source['score']:.3f})")
                
                print("="*50)
                
            except KeyboardInterrupt:
                print("\n\n👋 Interruption - Au revoir !")
                break
            except Exception as e:
                print(f"❌ Erreur: {e}")
                continue

def test_chatbot():
    from chroma_manager import VectorDatabase
    
    print("🧪 Test du chatbot RAG...")
    db = VectorDatabase()
    db.create_collection()
    chatbot = ArchaeologyChatbot(db)
    test_questions = [
        "Qu'est-ce que Carthage ?",
        "Quelle est la capacité de l'amphithéâtre d'El Jem ?",
        "Quels sont les monuments principaux de Dougga ?"
    ]
    
    for question in test_questions:
        print(f"\n{'='*60}")
        print(f"QUESTION: {question}")
        print('='*60)
        
        result = chatbot.generate_response(question)
        
        print(f"\nRÉPONSE:")
        print(result['response'])
        print(f"\nConfiance: {result['confidence']:.1%}")
        print(f"Sources utilisées: {result['num_sources']}")
        
        for source in result['sources']:
            print(f"  - {source['title']} ({source['score']:.3f})")
    
    return chatbot

if __name__ == "__main__":
    from chroma_manager import VectorDatabase
    db = VectorDatabase()
    db.create_collection()
    chatbot = ArchaeologyChatbot(db)
    chatbot.chat_loop()