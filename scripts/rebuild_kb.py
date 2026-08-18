from core.rag import TalentKnowledgeBase
from core.database import SessionLocal
from langchain_huggingface import HuggingFaceEmbeddings
import logging

logging.basicConfig(level=logging.INFO)

def rebuild():
    print("🔄 Rebuilding talent knowledge base embeddings...")
    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2",
        model_kwargs={"local_files_only": True}
    )
    kb = TalentKnowledgeBase(embeddings=embeddings)
    db = SessionLocal()
    
    try:
        kb.rebuild_all(db)
        print("✅ Embeddings rebuilt successfully.")
    except Exception as e:
        print(f"❌ Rebuild failed: {e}")
    finally:
        db.close()

if __name__ == "__main__":
    rebuild()
