from core.rag import TalentKnowledgeBase
from core.database import SessionLocal, init_db
from langchain_huggingface import HuggingFaceEmbeddings
import logging

logging.basicConfig(level=logging.INFO)

def test_kb():
    print("🚀 Initializing KB...")
    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2",
        model_kwargs={"local_files_only": True}
    )
    kb = TalentKnowledgeBase(embeddings=embeddings)
    db = SessionLocal()
    
    query = "python developer"
    print(f"🔍 Searching for: '{query}'")
    
    try:
        profiles, scores, latency = kb.hybrid_search(query, db)
        print(f"✅ Search complete in {latency:.2f}ms")
        print(f"📦 Results found: {len(profiles)}")
        for p in profiles:
            print(f"  - {p.name} (Score: {p.total_score})")
            
        print("\n🧪 Testing NL query...")
        answer, _ = kb.natural_language_query(query, db)
        print(f"💬 Answer: {answer}")
        
    except Exception as e:
        print(f"❌ KB Test Failed: {e}")
        import traceback
        traceback.print_exc()
    finally:
        db.close()

if __name__ == "__main__":
    test_kb()
