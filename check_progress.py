from core.database import SessionLocal, PipelineLog, RawResume, Student
from sqlalchemy import func

def check_progress():
    db = SessionLocal()
    try:
        total_ingested = db.query(RawResume).count()
        ingested = db.query(RawResume).filter(RawResume.status == 'ingested').count()
        completed = db.query(RawResume).filter(RawResume.status == 'completed').count()
        failed = db.query(RawResume).filter(RawResume.status == 'failed').count()
        processing = db.query(RawResume).filter(RawResume.status == 'processing').count()
        
        print(f"Total: {total_ingested}")
        print(f"Status - Ingested: {ingested}")
        print(f"Status - Processing: {processing}")
        print(f"Status - Completed: {completed}")
        print(f"Status - Failed: {failed}")
        
        recent_errors = db.query(PipelineLog).order_by(PipelineLog.timestamp.desc()).limit(5).all()
        if recent_errors:
            print("\nRecent Errors:")
            for err in recent_errors:
                print(f"[{err.phase}] student:{err.student_id[:8]} -> {err.error_message}")
                
    finally:
        db.close()

if __name__ == "__main__":
    check_progress()
