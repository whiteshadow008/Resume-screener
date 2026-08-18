from core.database import SessionLocal, PipelineLog, RawResume, Student
from sqlalchemy import func
import sys

with open("report.txt", "w") as f:
    db = SessionLocal()
    try:
        f.write("--- STATUS COUNTS ---\n")
        counts = db.query(RawResume.status, func.count(RawResume.student_id)).group_by(RawResume.status).all()
        for s, c in counts:
            f.write(f"{s}: {c}\n")
            
        f.write("\n--- RECENT ERRORS (Last 50) ---\n")
        logs = db.query(PipelineLog).order_by(PipelineLog.timestamp.desc()).limit(50).all()
        for l in logs:
            f.write(f"{l.timestamp} | {l.phase} | {l.student_id[:8]} | {l.error_message}\n")
            
        f.write(f"\nTOTAL STUDENTS: {db.query(Student).count()}\n")
    finally:
        db.close()
