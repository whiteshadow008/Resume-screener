from core.database import SessionLocal, Student, User, RawResume, JobDescription
from sqlalchemy import text

def verify_empty():
    db = SessionLocal()
    print("📋 Checking database status...")
    
    tables = ["students", "users", "raw_resumes", "job_descriptions", "skills", "projects", "internships"]
    for t in tables:
        count = db.execute(text(f"SELECT COUNT(*) FROM {t}")).scalar()
        status = "✅ EMPTY" if count == 0 else f"❌ {count} records found"
        print(f"  {t:18}: {status}")
    
    import os
    upload_count = len(os.listdir("./uploads")) if os.path.exists("./uploads") else 0
    print(f"  uploads folder   : {'✅ EMPTY' if upload_count == 0 else f'❌ {upload_count} files found'}")
    
    db.close()

if __name__ == "__main__":
    verify_empty()
