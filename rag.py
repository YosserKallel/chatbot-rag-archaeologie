from src.chroma_manager import VectorDatabase
from src.rag_pipeline import ArchaeologyChatbot



def main():
    db = VectorDatabase()
    db.create_collection()
    db.populate_if_empty()
    bot = ArchaeologyChatbot(db)
    bot.chat_loop()

if __name__ == "__main__":
    main()
