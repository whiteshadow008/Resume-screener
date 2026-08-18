
import sqlite3
import datetime

def check_recent_errors():
    db_path = "talent_intelligence.db"
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    
    cur.execute("SELECT student_id, phase, status, error_message, timestamp FROM pipeline_logs WHERE status = 'failed' ORDER BY timestamp DESC LIMIT 10")
    rows = cur.fetchall()
    
    if not rows:
        print("No failed pipeline logs found (since reset).")
    else:
        for row in rows:
            print(f"[{row[0][:8]}] Phase: {row[1]} Error: {row[3]} Time: {row[4]}")

    cur.execute("SELECT status, count(*) FROM raw_resumes GROUP BY status")
    print("\nProcessing counts:")
    for row in cur.fetchall():
        print(f"{row[0]}: {row[1]}")

    cur.execute("SELECT count(*) FROM students")
    print(f"\nTotal students ready: {cur.fetchone()[0]}")

    conn.close()

if __name__ == "__main__":
    check_recent_errors()
