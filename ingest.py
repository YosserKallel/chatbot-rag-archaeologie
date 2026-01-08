from src.chroma_manager import VectorDatabase

def main():
    db = VectorDatabase()
    db.create_collection()
    before = db.get_collection_info()
    print(f"Count before: {before}")
    after = db.populate_if_empty()
    print(f"Count after: {after}")

if __name__ == "__main__":
    main()
