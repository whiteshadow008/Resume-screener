
import sqlite3
from core.ingestion import IngestionEngine

def re_ingest_all():
    db_path = "talent_intelligence.db"
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    
    # Empty everything so we start from scratch with the new IngestionEngine logic
    # (which now extracts hidden links!)
    tables = [
        'raw_resumes', 'skills', 'projects', 'internships', 
        'github_activity', 'candidate_scores', 'candidate_pipeline', 
        'students', 'pipeline_logs', 'pipeline_metrics'
    ]
    for table in tables:
        try:
            cur.execute(f"DELETE FROM {table}")
        except:
            pass
            
    conn.commit()
    conn.close()

    print("Database wiped. Re-ingesting resumes...")
    # Now run ingestion
    ingestor = IngestionEngine()
    
    # We will just process the uploads directory
    try:
        import os
        if os.path.exists("./uploads"):
            records = ingestor.process_batch("./uploads", source_type="re_ingest")
            
            # Save raw resumes back to db
            conn = sqlite3.connect(db_path)
            cur = conn.cursor()
            for r in records:
                cur.execute(
                    "INSERT INTO raw_resumes (student_id, file_name, file_type, source, resume_text, file_size, status) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (r["student_id"], r["file_name"], r["file_type"], r["source"], r["resume_text"], r["file_size"], "ingested")
                )
            conn.commit()
            print(f"Successfully re-ingested {len(records)} resumes with new extraction logic!")
    except Exception as e:
        print("Re-ingestion error:", e)

if __name__ == "__main__":
    re_ingest_all()
