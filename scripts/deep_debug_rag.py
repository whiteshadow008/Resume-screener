from core.rag import TalentKnowledgeBase
from core.database import SessionLocal
from langchain_huggingface import HuggingFaceEmbeddings
import logging
import sys

# Configure logging to console
logging.basicConfig(level=logging.INFO, stream=sys.stdout)
logger = logging.getLogger("debug")

def debug_search():
    try:
        print("🛠️ Initializing embeddings...")
        embeddings = HuggingFaceEmbeddings(
            model_name="all-MiniLM-L6-v2",
            model_kwargs={"local_files_only": True}
        )
        print("🛠️ Initializing Knowledge Base...")
        kb = TalentKnowledgeBase(embeddings=embeddings)
        db = SessionLocal()
        
        query = "python developer"
        print(f"🔍 TRIGGERING HYBRID SEARCH: '{query}'")
        
        # This is where we think it crashes
        profiles, scores, latency = kb.hybrid_search(query, db)
        
        print(f"✅ SUCCESS! Found {len(profiles)} matches.")
        
    except Exception as e:
        print(f"❌ CAUGHT EXCEPTION: {e}")
        import traceback
        traceback.print_exc()
    except BaseException as e:
        print(f"💀 CAUGHT BASE EXCEPTION (CRITICAL): {e}")
    finally:
        print("🔚 Debug script finished.")

if __name__ == "__main__":
    debug_search()
