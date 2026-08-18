
import logging
import asyncio
from core.database import SessionLocal, RawResume
from core.parser import HybridResumeParser
from core.enrichment import EnrichmentEngine
from core.skill_analyzer import SkillAnalyzer
from core.rag import TalentKnowledgeBase
from core.matching import MatchingEngine
from core.orchestrator import PipelineOrchestrator

logging.basicConfig(level=logging.INFO)

async def test_single():
    db = SessionLocal()
    raw = db.query(RawResume).first()
    if not raw:
        print("No resumes found.")
        return

    parser = HybridResumeParser()
    enricher = EnrichmentEngine()
    analyzer = SkillAnalyzer()
    kb = TalentKnowledgeBase()
    matcher = MatchingEngine()
    
    orchestrator = PipelineOrchestrator(parser, enricher, analyzer, kb, matcher)
    
    record = {
        "student_id": raw.student_id,
        "resume_text": raw.resume_text
    }
    
    print(f"Testing pipeline for {raw.student_id}...")
    orchestrator.process_resumes_batch([record])
    print("Test complete.")

if __name__ == "__main__":
    asyncio.run(test_single())
