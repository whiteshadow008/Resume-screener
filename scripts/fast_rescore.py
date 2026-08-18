from core.database import SessionLocal, Student
from core.matching import MatchingEngine
import json
import numpy as np
import traceback

def fast_rescore():
    db = SessionLocal()
    matcher = MatchingEngine()
    students = db.query(Student).all()
    print(f"🚀 Fast rescoring {len(students)} students using centralized MatchingEngine...")
    
    for s in students:
        try:
            # Build profile for matcher with strict types
            profile = {
                "raw_text":      str(s.raw_text or ""),
                "skills_json":   s.skills_json or [],
                "github_data":   s.github_data or {},
                "linkedin_data": s.linkedin_data or {},
                "github_link":   str(s.github_link or ""),
                "linkedin_link": str(s.linkedin_link or ""),
                "internships":   [{"role": str(i.role or ""), "company": str(i.company or "")} for i in s.internships],
            }
            
            scores = matcher.calculate_baseline_scores(profile)
            
            s.ats_score       = scores["ats_score"]
            s.git_score       = scores["git_score"]
            s.linkedin_score   = scores["li_score"]
            s.total_score     = scores["total_score"]
            s.scores_breakdown = scores
            
            print(f"  ✓ {s.name}: {s.total_score}%")
        except Exception as e:
            print(f"  ✗ Failed to score {s.name}: {e}")
            # print(traceback.format_exc())
        
    db.commit()
    db.close()
    print("✅ Fast rescoring complete.")

if __name__ == "__main__":
    fast_rescore()
