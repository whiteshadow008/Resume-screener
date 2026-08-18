
import sqlite3

def reset_and_clean_db():
    db_path = "talent_intelligence.db"
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    
    # Reset EVERYTHING in raw_resumes to 'ingested' so the new logic runs on everything.
    cur.execute("UPDATE raw_resumes SET status = 'ingested'")
    print(f"Reset {cur.rowcount} resumes in raw_resumes to 'ingested'.")

    # Wipe Student related tables so we get fresh data and avoid conflicts/old bad names
    # Cascade should handle associations if FKs are set, but for SQLite we do it manually.
    for table in ['skills', 'projects', 'internships', 'github_activity', 'candidate_scores', 'candidate_pipeline', 'students', 'pipeline_logs', 'pipeline_metrics']:
        try:
            cur.execute(f"DELETE FROM {table}")
            print(f"Wiped {table} table.")
        except Exception as e:
            print(f"Could not wipe {table}: {e}")

    conn.commit()
    conn.close()
    print("Database cleanup complete.")

if __name__ == "__main__":
    reset_and_clean_db()
