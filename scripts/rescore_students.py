from core.database import SessionLocal, Student
from core.matching import MatchingEngine
from dotenv import load_dotenv
import json
import os

load_dotenv()

def rescore_all():
    db = SessionLocal()
    matcher = MatchingEngine()
    students = db.query(Student).all()
    print(f"Rescoring {len(students)} students...")
    
    for s in students:
        # Construct profile for scoring
        profile = {
            "raw_text": s.raw_text,
            "skills_json": s.skills_json,
            "github_data": s.github_data,
            "linkedin_data": s.linkedin_data,
            "internships": [{"role": i.role, "company": i.company} for i in s.internships]
        }
        
        baseline = matcher.calculate_baseline_scores(profile)
        s.ats_score = baseline["ats_score"]
        s.git_score = baseline["git_score"]
        s.linkedin_score = baseline["li_score"]
        s.total_score = baseline["total_score"]
        s.scores_breakdown = baseline
        
    db.commit()
    db.close()
    print("Rescoring complete.")

if __name__ == "__main__":
    rescore_all()
