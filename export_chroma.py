import shutil
from pathlib import Path

def main():
    src = Path("data/chroma_db")
    if not src.exists():
        raise SystemExit("data/chroma_db not found. Run ingest.py first.")
    dest = src.parent / "chroma_db_export"
    zip_path = shutil.make_archive(str(dest), "zip", root_dir=src)
    print(f"Exported to {zip_path}")

if __name__ == "__main__":
    main()
